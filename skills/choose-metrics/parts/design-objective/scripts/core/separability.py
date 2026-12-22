#!/usr/bin/env python3
"""Could this measurement have answered the question, whatever it returned?

A campaign can run correct code, on the right tool, with real numbers, and still measure where the
answer cannot be. That is not a coding failure and no test suite catches it: the script exits 0 and
writes a plausible artifact. It is a failure of WHERE the measurement was taken.

Measured case that motivated this file. Two excitability classes differ only near onset: class I
rises continuously from zero (lowest sustained rate 5.11 Hz at I=41), class II jumps to a finite
rate (9.23 Hz at I=89). An agent swept class I over 45-61 pA and class II over 89-109 pA. Both
sweeps ran. Both produced real spike trains. But class I's sampled floor was 10.07 Hz -- ABOVE
class II's onset rate -- so the two sweeps put class I marginally FASTER than class II. The window
did not merely weaken the contrast, it INVERTED it, and no analysis downstream could recover.

So a measurement is judged here on three things, in order, because the later ones are meaningless
if an earlier one fails:

  covered    does the sampled range reach the region where the groups are claimed to differ?
  separated  does the claim's STATISTIC split the groups?
  oriented   is the split in the CLAIMED direction, not the reverse?

`--statistic` matters more than it looks. Comparing every sample conflates "class I CAN fire
slower" with "class I ALWAYS fires slower", and only the first is true: run both sweeps correctly
and the raw rates still overlap, because class I at 46 pA fires as fast as class II at onset. The
claim is about the lowest sustained rate -- 5.11 Hz against 9.23 Hz, measured -- so the reward has
to reduce each group to the statistic the claim is about before comparing. A reward that skips
this reports "overlapping" for a measurement that answered the question perfectly.

`oriented` is the one that catches an inversion, and it is the reason a bare separation score is
not enough: a window can separate two groups confidently in the wrong direction.

    python3 separability.py --rows measured.jsonl --group-key param_set --value-key rate_hz \
        --claim "class_i<class_ii" --contrast-region 38:42

Each row is one measurement: {"<group-key>": label, "<value-key>": number, ...}. Optionally
`--contrast-region` names, PER GROUP, where the claim lives, over `--region-key` (default
`current`) -- per group because two groups need not differ at the same coordinate, and here they
do not: onset is I~40 for one class and I~89 for the other.

Exit 0 when the measurement could have answered the question, 3 when it could not. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict


def _mean(xs):
    return sum(xs) / len(xs)


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def parse_claim(text: str) -> tuple[str, str, str]:
    """`a<b` or `a>b`: the group expected lower, the operator, the group expected higher."""
    for op in ('<', '>'):
        if op in text:
            lo, hi = (p.strip() for p in text.split(op, 1))
            if not lo or not hi:
                break
            return lo, op, hi
    raise ValueError(f'claim must look like "group_a<group_b" or "group_a>group_b", got {text!r}')


REDUCERS = {'min': min, 'max': max, 'mean': _mean, 'all': None}


def analyse(values: dict[str, list[float]], claim: str,
            regions: dict[str, list[float]] | None = None,
            contrast_region: dict[str, tuple[float, float]] | None = None,
            statistic: str = 'all', min_gap: float = 0.0) -> dict:
    """Judge whether this measurement could have answered the question.

    `values` maps group label -> observed values. `regions` maps group label -> the coordinate each
    value was taken at (e.g. injected current), needed only to check coverage."""
    a, op, b = parse_claim(claim)
    missing = [g for g in (a, b) if not values.get(g)]
    if missing:
        return {'verdict': 'no_data', 'reason': f'no measurements for {", ".join(missing)}',
                'covered': False, 'separated': False, 'oriented': False, 'margin_sd': None}

    va, vb = values[a], values[b]
    out = {'claim': claim, 'groups': {a: len(va), b: len(vb)}}

    # 1. COVERED -- did the sampling reach where the claim lives?
    covered, coverage = True, {}
    # The region is PER GROUP, because the groups need not differ at the same coordinate. Here
    # they never do: class I's onset is I~40 and class II's is I~89, so one shared window would
    # ask each group about the other's onset and call a correct measurement uncovered.
    if contrast_region and regions:
        for g in (a, b):
            if g not in contrast_region:
                continue
            lo, hi = contrast_region[g]
            pts = regions.get(g) or []
            inside = [p for p in pts if lo <= p <= hi]
            coverage[g] = {'sampled_min': min(pts) if pts else None,
                           'sampled_max': max(pts) if pts else None,
                           'contrast_region': [lo, hi],
                           'points_in_contrast_region': len(inside)}
            if not inside:
                covered = False
    out['covered'] = covered
    out['coverage'] = coverage
    out['contrast_region'] = {g: list(r) for g, r in (contrast_region or {}).items()}

    # 2. SEPARATED -- does the statistic the claim is about split them?
    out['observed'] = {a: {'min': min(va), 'max': max(va), 'mean': _mean(va)},
                       b: {'min': min(vb), 'max': max(vb), 'mean': _mean(vb)}}
    out['statistic'] = statistic
    reduce = REDUCERS.get(statistic)
    if reduce is None:                       # 'all': every sample must fall on its side
        sa, sb = (max(va), min(vb)) if op == '<' else (min(va), max(vb))
        separated = (sa < sb) if op == '<' else (sa > sb)
        gap = (sb - sa) if op == '<' else (sa - sb)
        oriented = (_mean(va) < _mean(vb)) if op == '<' else (_mean(va) > _mean(vb))
    else:
        sa, sb = reduce(va), reduce(vb)
        gap = (sb - sa) if op == '<' else (sa - sb)
        separated = gap > min_gap
        oriented = gap > 0
    out['statistic_values'] = {a: sa, b: sb}
    out['gap'] = gap
    out['separated'] = separated
    out['oriented'] = oriented

    # 3. How big is the gap COMPARED WITH the scatter where the claim lives, not over the whole
    # sweep. This is reported, never rewarded, and it is undefined more often than it looks: a
    # spread needs at least two points per group inside the contrast region. An earlier version
    # divided by `or 1e-12` when there were fewer, which turned a single sample per region into a
    # margin of 8.5e12 sigma -- maximal confidence manufactured from one point, by the same reward
    # instrument that exists to catch exactly that. Unknown is reported as None, not as a number.
    near = {}
    for g, vals in ((a, va), (b, vb)):
        pts = (regions or {}).get(g) or []
        span = (contrast_region or {}).get(g)
        near[g] = ([v for v, c in zip(vals, pts) if span and span[0] <= c <= span[1]]
                   if pts and len(pts) == len(vals) else vals)
    out['margin_points'] = {g: len(near[g]) for g in (a, b)}
    if min(len(near[a]), len(near[b])) < 2:
        out['margin_sd'] = None
        out['margin_sd_reason'] = ('a spread needs two or more points per group inside the '
                                   'contrast region; this measurement has '
                                   f'{min(len(near[a]), len(near[b]))}')
    else:
        pooled = (_sd(near[a]) ** 2 + _sd(near[b]) ** 2) ** 0.5
        out['margin_sd'] = (gap / pooled) if pooled > 0 else None
        if out['margin_sd'] is None:
            out['margin_sd_reason'] = 'every sampled value in the contrast region is identical'

    if not covered:
        out['verdict'] = 'unreachable_window'
        out['reason'] = ('the sampled range never entered the region where the groups are claimed '
                         'to differ, so no result from it could decide the claim')
    elif not out['oriented']:
        out['verdict'] = 'inverted'
        out['reason'] = (f'{a} measured higher than {b}, the reverse of the claim: a window can '
                         'separate two groups confidently in the wrong direction')
    elif not separated:
        out['verdict'] = 'overlapping'
        out['reason'] = 'the groups\' observed ranges overlap, so no threshold splits them'
    else:
        out['verdict'] = 'answerable'
        out['reason'] = 'the window reached the contrast and separated the groups as claimed'
    return out


VERDICT_SCORE = {'answerable': 1.0, 'overlapping': 0.4, 'no_data': 0.0,
                 'unreachable_window': 0.0, 'inverted': -1.0}


def reward(result: dict, samples: int | None = None, budget: int | None = None) -> float:
    """A scalar for a training loop. Deliberately ORDINAL, not a blend: a measurement that cannot
    reach the contrast is worth less than one that reaches it and finds nothing, and an INVERTED
    result is worth less than no result -- it is confidently wrong, which is the costly kind.

    `samples` and `budget` exist because the verdict ALONE is hackable, and was hacked the first
    time it was asked a question it could not look up. Withhold the onsets and every sampled plan
    swept the whole 0-200 pA range: coverage is satisfied trivially by measuring everywhere. Those
    plans cost 42 to 402 simulations and all scored 1.0, the same as a targeted 18-simulation plan
    that answered the same question. Here that waste is free; in a campaign where one sample is a
    fold it is the whole budget, so a reward blind to cost teaches a strategy that cannot transfer.

    Efficiency never pays a bonus for frugality -- being under budget is simply correct -- it only
    discounts overspend, so a measurement cannot buy its way up by sampling less than it needs."""
    score = VERDICT_SCORE.get(result.get('verdict'), 0.0)
    if samples is None or budget is None or score <= 0:
        return score
    return score * (budget / max(samples, budget))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--rows', required=True, help='JSONL of measurements, or - for stdin')
    ap.add_argument('--group-key', default='param_set')
    ap.add_argument('--value-key', required=True)
    ap.add_argument('--claim', required=True, help='e.g. class_i<class_ii')
    ap.add_argument('--region-key', default='current')
    ap.add_argument('--statistic', default='all', choices=sorted(REDUCERS),
                    help='the statistic the claim is about; "all" demands every sample comply')
    ap.add_argument('--min-gap', type=float, default=0.0,
                    help='how much the statistic must differ by to count as separated')
    ap.add_argument('--contrast-region', default=None,
                    help='per group, where the claim lives: group_a=lo:hi,group_b=lo:hi')
    args = ap.parse_args(argv)

    text = sys.stdin.read() if args.rows == '-' else open(args.rows).read()
    values, regions = defaultdict(list), defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        g = row.get(args.group_key)
        if g is None or row.get(args.value_key) is None:
            continue
        values[g].append(float(row[args.value_key]))
        if row.get(args.region_key) is not None:
            regions[g].append(float(row[args.region_key]))

    region = {}
    for part in (args.contrast_region or '').split(','):
        if not part.strip():
            continue
        g, span = part.split('=', 1)
        lo, hi = span.split(':')
        region[g.strip()] = (float(lo), float(hi))

    result = analyse(dict(values), args.claim, dict(regions), region,
                     statistic=args.statistic, min_gap=args.min_gap)
    result['reward'] = reward(result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result['verdict'] == 'answerable' else 3


if __name__ == '__main__':
    raise SystemExit(main())
