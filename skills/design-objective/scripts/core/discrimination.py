#!/usr/bin/env python3
"""Does a metric discriminate your designs, or is it reporting its own noise?

A campaign ranks designs on numbers. Before trusting a ranking -- and long before training
anything against it -- each number has to clear one bar: its spread ACROSS designs must exceed
its spread across REPLICATES of the same design. A metric that fails that bar is a thermometer
in a sealed room. Ranking on it produces a confident order over nothing.

This happens quietly and costs whole campaigns. A folding-model interface score can look
healthy in absolute terms (0.80, "high confidence") while varying by 0.005 across the very axis
the campaign is trying to separate -- which is smaller than its seed-to-seed variation. The
ranking is then pure noise, and nothing downstream can recover.

    python3 discrimination.py --rows metrics.jsonl --design-key design --replicate-key seed
    python3 discrimination.py --rows metrics.jsonl --design-key design \
        --replicate-key target --primary iptm --min-ratio 2.0

Each row is one measurement: {"<design-key>": id, "<replicate-key>": label, "<metric>": value}.
Rows sharing a design id are replicates of one design.

Reports, per metric:
  between_sd   spread of per-design means          (the signal you hope to rank on)
  within_sd    spread within a design, pooled      (the noise floor)
  ratio        between_sd / within_sd              (>1 before it can rank anything)
  icc          between-design share of variance    (0 = all noise, 1 = all signal)
  snr_top      best design's lead over the runner-up, in within_sd units

Exit 0 if every requested metric clears --min-ratio, else 3. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# Spread below this fraction of a metric's own magnitude is floating-point noise, not variation.
# Well above double precision (~1e-16) so accumulated round-off counts as noise too, and far
# below any real measurement, so a genuinely tiny but real signal is not suppressed.
DEGENERATE = 1e-9


def analyse_metric(by_design: dict[str, list[float]]) -> dict:
    """One metric. `by_design` maps a design id to its replicate measurements."""
    multi = {d: v for d, v in by_design.items() if len(v) >= 2}
    means = {d: _mean(v) for d, v in by_design.items()}

    # Pooled within-design SD: the noise floor. Needs at least one replicated design.
    ss, df = 0.0, 0
    for v in multi.values():
        m = _mean(v)
        ss += sum((x - m) ** 2 for x in v)
        df += len(v) - 1
    within = math.sqrt(ss / df) if df else None
    between = _sd(list(means.values()))

    ordered = sorted(means.items(), key=lambda kv: -kv[1])
    out = {
        'n_designs': len(by_design),
        'n_replicated_designs': len(multi),
        'between_sd': round(between, 6),
        'within_sd': None if within is None else round(within, 6),
        'range': round(max(means.values()) - min(means.values()), 6) if means else 0.0,
        'best': ordered[0][0] if ordered else None,
    }
    if within is None:
        out['verdict'] = ('NO REPLICATES: cannot separate signal from noise. Re-run at least one '
                          'design under a second seed before ranking on this metric.')
        return out
    if within == 0.0:
        out.update(ratio=None, icc=None,
                   verdict='within_sd is exactly 0 -- replicates are identical. Check that the '
                           'replicate key varies something real (a seed, a model, a sample).')
        return out

    # A metric that does not vary AT ALL still produces a finite ratio, because both spreads
    # are floating-point noise and noise divided by noise is an ordinary-looking number. Found
    # on a testbed where a metric was identically zero in both groups and scored 2.06 -- enough
    # to clear a --min-ratio of 2.0 and be ranked on. Exact-zero checking misses this, because
    # the spreads are around 1e-17 rather than 0. The guard has to be relative to the metric's
    # own magnitude: a spread that small against values that size is not a measurement.
    scale = max((abs(x) for v in by_design.values() for x in v), default=0.0)
    if max(between, within) <= DEGENERATE * max(scale, 1.0):
        out.update(ratio=None, icc=None,
                   verdict=f'CONSTANT: this metric does not vary (spread <= {DEGENERATE:g} x its '
                           f'own scale of {scale:g}). Any ratio here divides one floating-point '
                           f'noise floor by another; it cannot rank anything.')
        return out

    out['ratio'] = round(between / within, 3)
    vb = max(between ** 2 - within ** 2, 0.0)          # unbiased-ish between-design variance
    out['icc'] = round(vb / (vb + within ** 2), 3) if (vb + within ** 2) else 0.0
    out['snr_top'] = (round((ordered[0][1] - ordered[1][1]) / within, 2)
                      if len(ordered) >= 2 else None)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--rows', required=True, help='JSONL, one measurement per line')
    p.add_argument('--design-key', required=True)
    p.add_argument('--replicate-key', required=True,
                   help='what varies between replicates of one design (seed, model, target)')
    p.add_argument('--primary', default='', help='comma-separated metrics that MUST clear the bar')
    p.add_argument('--min-ratio', type=float, default=1.0,
                   help='between_sd/within_sd a metric must reach (default 1.0: bare parity)')
    a = p.parse_args()

    rows = []
    with open(a.rows) as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f'FATAL: {a.rows}:{n} is not JSON: {exc}', file=sys.stderr)
                return 2
    if not rows:
        print('FATAL: no rows', file=sys.stderr)
        return 2
    if a.design_key not in rows[0]:
        print(f'FATAL: --design-key {a.design_key!r} not in the first row: '
              f'{sorted(rows[0])}', file=sys.stderr)
        return 2

    metrics = sorted({k for r in rows for k, v in r.items()
                      if k not in (a.design_key, a.replicate_key)
                      and isinstance(v, (int, float)) and not isinstance(v, bool)})
    if not metrics:
        print('FATAL: no numeric metric columns found', file=sys.stderr)
        return 2

    report = {}
    for m in metrics:
        by_design: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            if isinstance(r.get(m), (int, float)) and not isinstance(r[m], bool):
                by_design[str(r[a.design_key])].append(float(r[m]))
        report[m] = analyse_metric(by_design) if by_design else {'verdict': 'no values'}

    primary = [m.strip() for m in a.primary.split(',') if m.strip()]
    failed = []
    for m, s in report.items():
        ratio = s.get('ratio')
        if ratio is None:
            s.setdefault('verdict', 'indeterminate')
        elif ratio < a.min_ratio:
            s['verdict'] = (f'NOISE: spread across designs ({s["between_sd"]}) does not clear '
                            f'{a.min_ratio}x the replicate noise ({s["within_sd"]}). Ranking on '
                            'this metric orders noise. Do not use it as a reward.')
        else:
            s['verdict'] = 'discriminates'
        if m in primary and (ratio is None or ratio < a.min_ratio):
            failed.append(m)

    print(json.dumps({'min_ratio': a.min_ratio, 'metrics': report,
                      'failed_primary': failed}, indent=2))
    if failed:
        print(f'\nFAIL: primary metric(s) {failed} do not discriminate. '
              'Fix the objective before ranking or training on it.', file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
