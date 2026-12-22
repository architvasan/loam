#!/usr/bin/env python3
"""Choose the SET of metrics that evaluates a hypothesis, and say what the set is worth.

Field-agnostic, stdlib only. No discipline's vocabulary belongs in this file.

Ranking metrics one at a time answers the wrong question. What gets spent on is a set, and a
set has properties none of its members have: it can be missing something the hypothesis
requires, it can cost less than the sum of its parts when its members share a computation, and
it can look like three independent confirmations when it is one computation read three ways.

So this does four things a per-metric ranking cannot:

  completeness   a metric marked NECESSARY is admitted whatever its scores, and a set missing
                 one is reported incomplete rather than ranked. Necessity is a constraint, not
                 an objective -- putting it on an axis would let a high score trade it away,
                 which is what 'necessary' denies.
  the front      the discretionary remainder is ordered by non-dominated layer over the primary
                 axes, with the demoted axis breaking ties inside a layer and never deciding
                 one.
  real cost      metrics sharing upstream computation are charged once, because they cost one
                 run between them. Summing per metric makes a cheap set look expensive and
                 quietly pushes the answer toward thin sets.
  real support   the same sharing means their agreement is not corroboration. The set reports
                 how many INDEPENDENT pieces of evidence it rests on alongside how many metrics
                 it contains, and those two numbers are allowed to differ a lot. Nothing is
                 excluded for redundancy -- adding a second reading of a computation you are
                 already paying for is free and often sensible. It simply does not count twice.

    python3 selection.py --hypothesis-file h.txt --candidates c.json [--source-cost s.json]

Exit 0 if the set is complete and non-empty, 3 if it is incomplete or everything was excluded,
2 on bad input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pareto  # noqa: E402
import records  # noqa: E402


def analyse(hypothesis: str, candidates: list[dict], source_cost: dict | None = None,
            necessary: list[str] | None = None) -> tuple[dict, int]:
    """The whole selection. Returns (report, exit code)."""
    source_cost = source_cost or {}
    asked_necessary = set(necessary or [])

    # Separated before anything reads a field. A model that returns a bare metric NAME where a
    # record belongs used to take the thread down here, on `.get`, one line before the function
    # whose whole job is to say what is wrong with a record. The agent then saw an
    # AttributeError about str, which names nothing it can fix.
    admitted, excluded = [], []
    well_formed = []
    for i, c in enumerate(candidates):
        if isinstance(c, dict):
            well_formed.append(c)
        else:
            excluded.append({'id': f'candidate[{i}]', 'necessary': False,
                             'problems': [f'not an object with the required fields, but a '
                                          f'{type(c).__name__}']})

    # A record may declare its own necessity; the caller may also name ids. Both are honoured,
    # because the caller knows the hypothesis and the record knows the literature.
    for c in well_formed:
        if c.get('necessary'):
            asked_necessary.add(c['id'])

    for c in well_formed:
        problems = records.structural_problems(c, hypothesis)
        if problems:
            excluded.append({'id': c.get('id', '(no id)'), 'problems': problems,
                             'necessary': c.get('id') in asked_necessary})
        else:
            admitted.append(records.weigh_evidence(c))

    groups = records.source_groups(admitted)
    group_of = {cid: key for key, ids in groups.items() for cid in ids}

    necessary_admitted = [c for c in admitted if c['id'] in asked_necessary]
    discretionary = [c for c in admitted if c['id'] not in asked_necessary]

    ranked = (pareto.rank(discretionary, records.PRIMARY, within_layer=records.WITHIN_LAYER)
              if discretionary else [])
    front = [c for c in ranked if c['layer'] == 0]

    # Necessary metrics are not ranked against the rest -- they are in the set by definition --
    # but they are shown with a layer of None so nobody reads their absence from the front as a
    # judgement about them.
    selected = [{**c, 'layer': None, 'confidence': None, 'admitted_as': 'necessary'}
                for c in necessary_admitted]
    selected += [{**c, 'admitted_as': 'front'} for c in front]

    missing_necessary = sorted(asked_necessary - {c['id'] for c in admitted})
    sources = sorted({s for c in selected
                      for s in ([c['computed_from']] if isinstance(c['computed_from'], str)
                                else list(c['computed_from'] or []))})
    independent = sorted({group_of[c['id']] for c in selected if c['id'] in group_of})

    report = {
        'n_candidates': len(candidates),
        'n_admitted': len(admitted),
        'excluded': excluded,
        'necessary': {
            'required': sorted(asked_necessary),
            'present': sorted(c['id'] for c in necessary_admitted),
            'missing': missing_necessary,
        },
        'complete': not missing_necessary and bool(selected),
        'selected': selected,
        'ranked': ranked,
        'source_groups': groups,
        'set': {
            'n_metrics': len(selected),
            # The number that keeps a set of readings of one computation from looking like a
            # consensus. Allowed to be much smaller than n_metrics; that is the finding.
            'independent_evidence': len(independent),
            'sources': sources,
            'cost': round(sum(source_cost.get(s, 1.0) for s in sources), 4),
            'cost_note': 'shared upstream computation charged once; unpriced sources count 1.0',
        },
        'caveats': [pareto.INDEPENDENCE_CAVEAT],
    }
    if len(selected) > 1 and report['set']['independent_evidence'] <= 1:
        report['caveats'].append(
            f'all {len(selected)} selected metrics share upstream computation, so their '
            'agreement is shared ancestry rather than corroboration'
        )

    rc = 0 if report['complete'] else 3
    return report, rc


def render(report: dict) -> str:
    lines = [f"candidates: {report['n_candidates']}   admitted: {report['n_admitted']}   "
             f"excluded: {len(report['excluded'])}", '']
    if report['selected']:
        width = max(6, *(len(c['id']) for c in report['selected']))
        lines.append(f"{'metric':<{width}}  {'as':<10}{'layer':>6}{'conf':>7}  "
                     f"{'rel':>5}{'subj':>6}{'disc':>6}{'feas':>6}")
        for c in report['selected']:
            s = c['scores']
            layer = '--' if c['layer'] is None else str(c['layer'])
            conf = '  --' if c['confidence'] is None else f"{c['confidence']:.2f}"
            lines.append(
                f"{c['id']:<{width}}  {c['admitted_as']:<10}{layer:>6}{conf:>7}  "
                f"{s['relevance']['mu']:>5.2f}{s['subject_similarity']['mu']:>6.2f}"
                f"{s['discrimination']['mu']:>6.2f}{s['feasibility']['mu']:>6.2f}")
    else:
        lines.append('no metric was admitted')

    st = report['set']
    lines += ['', f"set: {st['n_metrics']} metric(s), {st['independent_evidence']} independent "
                  f"piece(s) of evidence, cost {st['cost']}"]
    if st['sources']:
        lines.append(f"  sources: {', '.join(st['sources'])}")
    nec = report['necessary']
    if nec['required']:
        lines.append(f"  necessary: {len(nec['present'])}/{len(nec['required'])} present"
                     + (f" -- MISSING {', '.join(nec['missing'])}" if nec['missing'] else ''))
    lines.append(f"  complete: {report['complete']}")

    if report['excluded']:
        lines += ['', 'excluded (structural check):']
        for e in report['excluded']:
            flag = ' [NECESSARY]' if e['necessary'] else ''
            lines.append(f"  {e['id']}{flag}: {'; '.join(e['problems'])}")
    for c in report['caveats']:
        lines.append(f"\ncaveat: {c}")
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--hypothesis-file', required=True, help='free text, read verbatim')
    p.add_argument('--candidates', required=True, help='JSON list of candidate metric records')
    p.add_argument('--source-cost', help='JSON {source: cost}; unpriced sources count 1.0')
    p.add_argument('--necessary', default='', help='comma-separated ids that must be present')
    p.add_argument('--json', action='store_true')
    a = p.parse_args(argv)

    try:
        hypothesis = Path(a.hypothesis_file).read_text()
        candidates = json.loads(Path(a.candidates).read_text())
        if isinstance(candidates, dict):
            candidates = candidates.get('candidates', [])
        cost = json.loads(Path(a.source_cost).read_text()) if a.source_cost else {}
        report, rc = analyse(hypothesis, candidates, cost,
                             [x for x in a.necessary.split(',') if x])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'cannot read inputs: {exc}', file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2) if a.json else render(report))
    return rc


if __name__ == '__main__':
    sys.exit(main())
