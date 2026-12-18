#!/usr/bin/env python3
"""Does a verifier's warrant carry to THIS case, and which kind of similarity decides?

Field-agnostic. A verifier is almost never validated on the case you are about to use it on.
It was validated somewhere else, and the standard move is to assume the warrant travels because
the new case "looks similar". This script refuses to assume that and makes it a measurement.

The trap it exists to catch: similarity is not one thing. Two cases can be near-identical on
every axis you thought to measure and still disagree about whether a verifier works. If that
happens, no amount of similarity licenses transfer, and the honest output is "re-check it here".

So the question is not "how similar is the new case?" but the prior one:

    WHICH axis of similarity, if any, actually predicts whether this verifier works?

That has an answer in recorded outcomes. Group reference cases by distance along a candidate
axis and look at whether verifier performance agrees within the near group. An axis EARNS the
right to license transfer only if:

  * cases near each other on it AGREE about the verifier  (low near-divergence), and
  * cases far apart on it DISAGREE                         (the axis actually separates).

Both clauses matter, and the second is the one usually skipped. An axis on which every case
agrees regardless of distance has explained nothing -- it is uninformative, not predictive, and
treating it as predictive is how a verifier gets trusted everywhere on the strength of one
validation. An axis whose near neighbours disagree is worse: it is actively misleading, because
it is the axis a human would have eyeballed.

This is the same between-group / within-group test as `design-objective`'s discrimination gate,
pointed at a different quantity: there the measurement is a design's score and the axis is what
we hoped would separate designs; here the measurement is the VERIFIER'S performance and the axis
is what we hoped would separate cases. A verifier whose performance does not separate along any
axis is the exact analogue of a metric that cannot tell two designs apart.

    python3 transfer.py --cases registry.json [--query CASE_ID] [--verifier NAME]

Input JSON:

    {"axes":  {"<axis>": {"near": 0.2, "distances": {"<idA>|<idB>": 0.0, ...}}},
     "cases": [{"id": "...", "outcome": "<label>"} | {"id": "...",
                "performance": {"<verifier>": 0.0..1.0}}, ...]}

Distances are supplied by an adapter, because what "distance" means is field knowledge and this
file has none. Keys are unordered pairs: either `A|B` or `B|A` is read. A missing pair is not
assumed to be far -- it is simply unknown, and unknown pairs are excluded from the counts rather
than silently filling the near group with everything.

Exit 0 if some axis governs AND transfer to --query is licensed, 3 if not, 2 on bad input.
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys

# A near group must agree this closely before it can license anything. For a categorical
# outcome, divergence is the fraction of near pairs that disagree outright, so 0.20 means
# at most one near pair in five may be a surprise.
NEAR_MAX_DIVERGENCE = 0.20

# How much more the far group must diverge than the near group before the axis is credited
# with separating. Without this an axis that simply reflects a uniform outcome passes.
MIN_SEPARATION = 0.15

# Below this many pairs in a group, the comparison is not worth reporting as a finding.
MIN_PAIRS = 3

# How many reference cases must sit in the query's neighbourhood before agreement among them
# counts as a licence rather than a coincidence. Two concordant references is the commonest way
# a verifier gets promoted on nothing, so below this the band is capped at `extrapolated`.
MIN_REFERENCES = 3

VERDICT_NOTE = {
    'governs': 'near cases agree and far cases differ -- this axis may license transfer',
    'uninformative': 'near and far agree alike; the axis separates nothing and licenses nothing',
    'does_not_govern': 'cases NEAR each other on this axis disagree -- actively misleading',
    'insufficient_pairs': 'too few known pairs in one group to judge',
}

# What transfer is allowed to do to a provenance role, by band. Parallel to verifier-provenance's
# ROLE table and consumed the same way: the stricter of the two caps wins.
TRANSFER_ROLE = {
    'licensed': 'reward_or_veto',
    'extrapolated': 'rank_within_tier',
    'contested_neighbourhood': 'tiebreak_only',
    'no_reference': 'report_only',
    'no_governing_axis': 'report_only',
}


def _pair(dists, a, b):
    """Distance between two cases, or None if this pair was never measured."""
    return dists.get(f'{a}|{b}', dists.get(f'{b}|{a}'))


def _divergence(case_a, case_b, verifier):
    """How much two cases disagree about the verifier, on a 0..1 scale.

    Categorical outcomes disagree or they do not. Numeric performance disagrees by its
    absolute difference, which is why performance is expected on a 0..1 scale -- an AUC, a
    precision, a correlation. Returns None when either case is silent, so an absent record
    never reads as agreement.
    """
    if verifier is not None:
        pa = (case_a.get('performance') or {}).get(verifier)
        pb = (case_b.get('performance') or {}).get(verifier)
        if pa is None or pb is None:
            return None
        return abs(float(pa) - float(pb))
    oa, ob = case_a.get('outcome'), case_b.get('outcome')
    if oa is None or ob is None:
        return None
    return 0.0 if oa == ob else 1.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def assess_axis(name, axis, cases, verifier, near_max, min_sep, min_pairs):
    """Decide whether one axis has earned the right to license transfer."""
    dists = axis.get('distances') or {}
    near_cut = axis.get('near')
    if near_cut is None:
        return {'axis': name, 'verdict': 'insufficient_pairs',
                'reason': "no 'near' threshold given for this axis"}

    near, far, unknown_dist, unknown_div = [], [], 0, 0
    ids = [c['id'] for c in cases]
    by_id = {c['id']: c for c in cases}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d = _pair(dists, a, b)
            if d is None:
                unknown_dist += 1
                continue
            div = _divergence(by_id[a], by_id[b], verifier)
            if div is None:
                unknown_div += 1
                continue
            (near if float(d) <= float(near_cut) else far).append((div, a, b))

    near_div, far_div = _mean([x[0] for x in near]), _mean([x[0] for x in far])
    out = {
        'axis': name, 'near_threshold': near_cut,
        'n_near': len(near), 'n_far': len(far),
        'pairs_without_distance': unknown_dist, 'pairs_without_measurement': unknown_div,
        'near_divergence': None if near_div is None else round(near_div, 4),
        'far_divergence': None if far_div is None else round(far_div, 4),
        # The near pairs that disagree are the whole finding when an axis fails: they name the
        # cases a human would have called interchangeable and the verifier did not.
        'disagreeing_near_pairs': sorted(f'{a}|{b}' for div, a, b in near if div > near_max),
    }

    # Order matters. A near group that DISAGREES is conclusive on its own -- it needs no far
    # group at all, because cases this axis calls interchangeable already contradict each other.
    # Checking sample size first would report `insufficient_pairs` for exactly the registries
    # where every case sits at distance zero, which is the most important failure to catch.
    if len(near) >= min_pairs and near_div > near_max:
        out['verdict'] = 'does_not_govern'
    elif len(near) < min_pairs or len(far) < min_pairs:
        out['verdict'] = 'insufficient_pairs'
    elif (far_div - near_div) < min_sep:
        out['verdict'] = 'uninformative'
    else:
        out['verdict'] = 'governs'
    out['separation'] = None if (near_div is None or far_div is None) else round(far_div - near_div, 4)
    out['note'] = VERDICT_NOTE[out['verdict']]
    return out


def assess_query(query, axes_result, axes, cases, verifier, near_max,
                 min_refs=MIN_REFERENCES):
    """Given a governing axis, decide what the query case's neighbours license."""
    by_id = {c['id']: c for c in cases}
    if query not in by_id:
        return {'query': query, 'band': 'no_reference',
                'permitted_role': TRANSFER_ROLE['no_reference'],
                'reason': f'{query} is not in the registry'}

    governing = [a for a in axes_result if a['verdict'] == 'governs']
    if not governing:
        return {'query': query, 'band': 'no_governing_axis', 'neighbours': [],
                'permitted_role': TRANSFER_ROLE['no_governing_axis'],
                'reason': 'no axis separates verifier performance, so no similarity '
                          'licenses transfer; the verifier must be re-checked on this case'}

    # If several axes govern, the strictest neighbourhood is the honest one: a case must be
    # near on EVERY governing axis to count as a neighbour, because each one earned its say.
    neighbours = None
    for ax in governing:
        dists = axes[ax['axis']].get('distances') or {}
        near_here = {
            o for o in by_id
            if o != query and (_pair(dists, query, o) is not None)
            and float(_pair(dists, query, o)) <= float(ax['near_threshold'])
        }
        neighbours = near_here if neighbours is None else (neighbours & near_here)

    neighbours = sorted(neighbours or ())
    out = {'query': query, 'governing_axes': [a['axis'] for a in governing],
           'neighbours': neighbours}
    if not neighbours:
        out['band'] = 'no_reference'
        out['reason'] = ('no reference case is near this one on every governing axis; '
                         'any number reported here is an extrapolation')
        out['permitted_role'] = TRANSFER_ROLE['no_reference']
        return out

    divs = [(_divergence(by_id[query], by_id[n], verifier), n) for n in neighbours]
    known = [(d, n) for d, n in divs if d is not None]
    if not known:
        # Neighbours exist but the query itself has no recorded measurement: this is the
        # prospective case, which is the normal one. Agreement AMONG the neighbours is then
        # what licenses the transfer.
        agree = []
        for i, a in enumerate(neighbours):
            for b in neighbours[i + 1:]:
                d = _divergence(by_id[a], by_id[b], verifier)
                if d is not None:
                    agree.append(d)
        spread = _mean(agree)
        measured = [n for n in neighbours
                    if _divergence(by_id[n], by_id[n], verifier) is not None]
        if spread is None and not measured:
            out['band'] = 'no_reference'
            out['reason'] = 'neighbours carry no recorded measurement for this verifier'
        elif spread is None:
            out['band'] = 'extrapolated'
            out['reason'] = (f'{len(measured)} reference case(s) in the neighbourhood, too few '
                             f'to check for self-consistency (need {min_refs})')
        elif spread > near_max:
            out['band'] = 'contested_neighbourhood'
            out['reason'] = f'neighbours disagree among themselves (divergence {spread:.3f})'
        elif len(neighbours) < min_refs:
            out['band'] = 'extrapolated'
            out['reason'] = (f'only {len(neighbours)} reference case(s) in the neighbourhood '
                             f'(need {min_refs}); they agree (divergence {spread:.3f}), but '
                             f'that few concordant references is not a licence')
        else:
            out['band'] = 'licensed'
            out['reason'] = (f'{len(neighbours)} neighbour(s) on every governing axis agree '
                             f'(divergence {spread:.3f})')
        out['neighbour_divergence'] = None if spread is None else round(spread, 4)
    else:
        spread = _mean([d for d, _ in known])
        out['neighbour_divergence'] = round(spread, 4)
        if spread > near_max:
            out['band'] = 'contested_neighbourhood'
        else:
            out['band'] = 'licensed' if len(neighbours) >= min_refs else 'extrapolated'
        out['reason'] = (f'query vs neighbours divergence {spread:.3f} '
                         f'({"within" if spread <= near_max else "above"} {near_max}) '
                         f'on {len(neighbours)} reference case(s)')
    out['permitted_role'] = TRANSFER_ROLE[out['band']]
    return out


def analyse(spec, verifier=None, query=None, near_max=NEAR_MAX_DIVERGENCE,
            min_sep=MIN_SEPARATION, min_pairs=MIN_PAIRS, min_refs=MIN_REFERENCES):
    cases, axes = spec['cases'], spec.get('axes') or {}
    axes_result = [assess_axis(n, a, cases, verifier, near_max, min_sep, min_pairs)
                   for n, a in sorted(axes.items())]
    out = {'verifier': verifier or '(categorical outcome)', 'n_cases': len(cases),
           'axes': axes_result,
           'governing_axes': [a['axis'] for a in axes_result if a['verdict'] == 'governs'],
           'misleading_axes': [a['axis'] for a in axes_result
                               if a['verdict'] == 'does_not_govern']}
    if query is not None:
        out['transfer'] = assess_query(query, axes_result, axes, cases, verifier, near_max,
                                       min_refs)
    return out


def render(res):
    lines = [f"verifier: {res['verifier']}   cases: {res['n_cases']}", '']
    lines.append(f"{'axis':<24}{'verdict':<20}{'near':>7}{'far':>8}{'sep':>8}  pairs")
    for a in res['axes']:
        def _f(x):
            return '  --  ' if x is None else f'{x:.3f}'
        lines.append(f"{a['axis']:<24}{a['verdict']:<20}{_f(a.get('near_divergence')):>7}"
                     f"{_f(a.get('far_divergence')):>8}{_f(a.get('separation')):>8}"
                     f"  {a.get('n_near', 0)}/{a.get('n_far', 0)}")
        if a.get('disagreeing_near_pairs'):
            lines.append(f"{'':<24}near pairs that disagree: "
                         f"{', '.join(a['disagreeing_near_pairs'])}")
    t = res.get('transfer')
    if t:
        # An adapter may have renamed these into its own field's language before rendering,
        # so read either spelling rather than making every adapter keep a shim.
        case = t.get('query', t.get('case', '?'))
        refs = t.get('neighbours', t.get('reference_binders')) or []
        lines += ['', f"transfer to {case}: {t['band']}"]
        lines.append(f"  {t['reason']}")
        if refs:
            lines.append(f"  neighbours: {', '.join(refs)}")
        if t.get('permitted_role'):
            lines.append(f"  permitted role: {t['permitted_role']}")
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--cases', required=True, help='registry JSON (axes + cases)')
    p.add_argument('--verifier', help='score numeric performance[VERIFIER]; '
                                      'omit to use the categorical outcome field')
    p.add_argument('--query', help='case id to decide transfer for')
    p.add_argument('--near-max-divergence', type=float, default=NEAR_MAX_DIVERGENCE)
    p.add_argument('--min-separation', type=float, default=MIN_SEPARATION)
    p.add_argument('--min-pairs', type=int, default=MIN_PAIRS)
    p.add_argument('--min-references', type=int, default=MIN_REFERENCES)
    p.add_argument('--json', action='store_true')
    a = p.parse_args(argv)

    try:
        with open(a.cases) as fh:
            spec = json.load(fh)
        res = analyse(spec, a.verifier, a.query, a.near_max_divergence,
                      a.min_separation, a.min_pairs, a.min_references)
    except (OSError, ValueError, KeyError) as exc:
        print(f'cannot read {a.cases}: {exc}', file=sys.stderr)
        return 2

    print(json.dumps(res, indent=2) if a.json else render(res))
    if not res['governing_axes']:
        return 3
    if res.get('transfer') and res['transfer']['band'] != 'licensed':
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
