#!/usr/bin/env python3
"""What justifies trusting a verifier, and what is it therefore allowed to decide?

Field-agnostic. No verifier in an open scientific problem can be proven correct, so asking
"is this metric right?" has no answer and stalls there. A different question does have one:
**has anyone ever checked it against something outside itself, what did they compare, and does
our use case fall inside what they checked?** That is recorded in the literature, and it
separates metrics that look identical in a results table.

The trust band is DERIVED from recorded evidence, never written by the agent being graded.
An agent fills in checks -- what was compared, to what, on how many items, with what result,
and where it is published. This script computes the band from those fields and refuses any
record whose evidence does not support it. That is the whole mechanism: a judgement an
optimiser can produce becomes a form an auditor can read.

    python3 provenance.py --records verifiers.json [--min-n 30] [--require corroborated:iptm]

Bands, in descending order of what they permit:

  corroborated          checked against experiment or an independent computation, measuring
                        THE PROPERTY THE OBJECTIVE IS ABOUT, inside our regime, peer reviewed
  corroborated_elsewhere checked well, but for a different property or a different regime
  contested             checks exist and disagree, or report near-chance performance here
  unchecked             used widely, never checked against anything outside its own family
  refuted_here          published to fail in exactly our regime

Permitted role follows from the band, and this is the point of the whole file: a metric that
has only ever been checked for a different property MAY NOT become a reward, however good its
numbers look, because optimising it optimises the thing that was checked, not the thing wanted.

Exit 0 if every --require holds, 3 if one fails, 2 on bad input. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys

# A check is only independent if its reference has different failure modes from the verifier.
# Comparing one folding model's confidence to another folding model's output is circular: both
# inherit the same training distribution and the same blind spots, so agreement is not evidence.
INDEPENDENT = ('experiment', 'orthogonal_computation')
CIRCULAR = ('same_family_model', 'none')

# Where the script can judge magnitude itself, so the agent cannot call a coin flip a validation.
# Below these, performance is indistinguishable from chance for ranking purposes.
NEAR_CHANCE = {'auc': 0.60, 'spearman': 0.30, 'pearson': 0.30, 'r2': 0.10}

ROLE = {
    'corroborated':           'reward_or_veto',
    'corroborated_elsewhere': 'rank_within_tier',
    'contested':              'tiebreak_only',
    'unchecked':              'report_only',
    'refuted_here':           'excluded',
}

ROLE_NOTE = {
    'reward_or_veto':   'may gate a round or train a policy',
    'rank_within_tier': 'may order designs already past a gate; MUST NOT be a reward -- it was '
                        'checked for a different property or regime, so optimising it optimises '
                        'what was checked, not what is wanted',
    'tiebreak_only':    'may break ties between otherwise equal designs; never decides alone',
    'report_only':      'record it, quote it, rank nothing by it; popularity is not evidence',
    'excluded':         'do not compute it for this objective',
}

REQUIRED_CHECK_FIELDS = ('against', 'property', 'property_matches_objective', 'regime',
                         'regime_includes_use_case', 'n', 'statistic', 'value',
                         'citation', 'peer_reviewed')


def _enough(check: dict, min_n: int) -> bool:
    """Is the validation set big enough to count? `n: null` records a paper that reported a
    correlation without its sample size, which cannot clear a floor and must not look as if it
    did."""
    n = check.get('n')
    return isinstance(n, int) and n >= min_n


def _show_n(check: dict) -> str:
    n = check.get('n')
    return f'n={n}' if isinstance(n, int) and n > 0 else 'n not reported'


def _near_chance(check: dict) -> bool | None:
    """Is this result indistinguishable from chance? None when the script cannot tell."""
    statistic, value = check.get('statistic'), check.get('value')
    floor = NEAR_CHANCE.get(statistic)
    if floor is None or not isinstance(value, (int, float)):
        return check.get('near_chance')        # the agent must say so for other statistics
    return abs(value) <= floor


def assess(name: str, verifier: dict, min_n: int) -> dict:
    """Derive the band for one verifier from its recorded checks. The agent supplies evidence;
    every conclusion below is computed from it."""
    checks = verifier.get('checks', [])
    out: dict = {'measures': verifier.get('measures', ''), 'n_checks': len(checks),
                 'basis': [], 'known_failures': verifier.get('known_failures', [])}

    missing = [f'check[{i}] is missing {sorted(set(REQUIRED_CHECK_FIELDS) - set(c))}'
               for i, c in enumerate(checks) if set(REQUIRED_CHECK_FIELDS) - set(c)]
    if missing:
        out.update(band='invalid', problems=missing,
                   reason='a check that does not record what was compared cannot support anything')
        return out

    independent = [c for c in checks if c['against'] in INDEPENDENT]
    circular = [c for c in checks if c['against'] in CIRCULAR]

    # Of the independent checks, which ones actually bear on OUR question, and which of those
    # came back at chance? Both are needed before any band can be decided: a near-chance result
    # refutes only when nothing supports the metric on the same question, and merely CONTESTS it
    # when something does. Deciding refutation first, as an earlier version did, reported genuine
    # scientific disagreement as a settled negative.
    adverse = [c for c in independent
               if c['regime_includes_use_case'] and c['property_matches_objective']
               and _near_chance(c) is True]
    on_point = [c for c in independent
                if c['property_matches_objective'] and c['regime_includes_use_case']
                and _enough(c, min_n) and c['peer_reviewed'] and _near_chance(c) is not True]
    off_point = [c for c in independent if c not in on_point]

    # 1. No independent check at all. Being cited a thousand times is not being checked once.
    if not independent:
        out['band'] = 'unchecked'
        out['basis'] = ([f'{len(circular)} check(s) against {sorted({c["against"] for c in circular})} '
                         '-- same failure modes as the verifier, so agreement is not evidence']
                        if circular else ['no external check recorded'])
        out['reason'] = ('never compared with anything that could disagree for an independent '
                         'reason. It may well be right; nothing here shows it.')
        return out

    # 2. Something checked this question and supports the metric. If something else checked the
    #    same question and disagrees, that is contested, not corroborated and not refuted.
    if on_point:
        disagree = adverse
        out['band'] = 'contested' if disagree else 'corroborated'
        out['basis'] = [f'{c["statistic"]}={c["value"]} on {_show_n(c)} vs {c["against"]}, measuring '
                        f'the objective property in our regime ({c["citation"]})' for c in on_point]
        if disagree:
            out['basis'] += [f'CONTRADICTED BY {c["statistic"]}={c["value"]} on {_show_n(c)} '
                             f'({c["citation"]})' for c in disagree]
            out['reason'] = 'independent checks on this use case disagree with each other'
        else:
            out['reason'] = 'checked against something that could have disagreed, and it did not'
        return out

    # 3. Nothing supports it on this question, and something adverse looked here. A peer-reviewed
    #    near-chance result on our exact use case is the most informative result there is, and the
    #    easiest to leave out of a results table. An unreviewed one is a warning, not a verdict.
    if adverse:
        reviewed = [c for c in adverse if c['peer_reviewed']]
        out['band'] = 'refuted_here' if reviewed else 'contested'
        out['basis'] = [f'{c["statistic"]}={c["value"]} on {_show_n(c)} IN OUR REGIME measuring the '
                        f'objective property'
                        + ('' if c['peer_reviewed'] else ', not peer reviewed')
                        + f' ({c["citation"]})' for c in adverse]
        out['reason'] = (
            'published at or near chance on this exact use case, with nothing on point to weigh '
            'against it. Computing it here adds a confident number and no information.'
            if reviewed else
            'the only independent checks on this exact use case report near-chance performance, '
            'and are not peer reviewed. Nothing on point supports it.')
        return out

    # 4. Checked, sometimes beautifully, but not for this. The most dangerous band, because the
    #    reported numbers are strong and are about a different question.
    out['band'] = 'corroborated_elsewhere'
    for c in off_point:
        why = []
        if not c['property_matches_objective']:
            why.append(f'measures {c["property"]!r}, not the objective property')
        if not c['regime_includes_use_case']:
            why.append(f'validated on {c["regime"]!r}, which excludes our use case')
        if not _enough(c, min_n):
            why.append(f'{_show_n(c)}, below the floor of {min_n}')
        if not c['peer_reviewed']:
            why.append('not peer reviewed')
        if _near_chance(c) is True:
            why.append('near chance')
        out['basis'].append(f'{c["statistic"]}={c["value"]} on {_show_n(c)} ({c["citation"]}): '
                            + '; '.join(why))
    out['reason'] = ('the published checks are real and do not transfer. Using it as a reward '
                     'optimises the property that was checked, not the one the objective names.')
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--records', required=True, help='JSON {objective: {...}, verifiers: {...}}')
    p.add_argument('--min-n', type=int, default=30,
                   help='smallest validation set that counts as a check (default 30)')
    p.add_argument('--require', default='',
                   help='comma-separated band:verifier pairs that must hold, e.g. '
                        'corroborated:ddg,rank_within_tier:iptm')
    a = p.parse_args(argv)

    try:
        doc = json.loads(open(a.records).read())
        objective, verifiers = doc['objective'], doc['verifiers']
    except (OSError, ValueError, KeyError) as exc:
        print(f'FATAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    if not isinstance(verifiers, dict) or not verifiers:
        print('FATAL: no verifiers', file=sys.stderr)
        return 2

    report = {}
    for name, verifier in verifiers.items():
        assessed = assess(name, verifier, a.min_n)
        assessed['permitted_role'] = ROLE.get(assessed['band'], 'excluded')
        assessed['role_means'] = ROLE_NOTE[assessed['permitted_role']]
        report[name] = assessed

    failed = []
    for pair in (x.strip() for x in a.require.split(',') if x.strip()):
        want, _, who = pair.partition(':')
        got = report.get(who, {})
        if got.get('band') != want and got.get('permitted_role') != want:
            failed.append({'required': pair, 'actual_band': got.get('band', 'no such verifier'),
                           'actual_role': got.get('permitted_role', '-')})

    rewards = [n for n, v in report.items() if v['permitted_role'] == 'reward_or_veto']
    print(json.dumps({
        'objective': objective, 'min_n': a.min_n, 'verifiers': report,
        'may_be_a_reward': rewards,
        'summary': ('NO verifier here is warranted as a reward. Any reward built from these '
                    'optimises something nobody has checked for this purpose.' if not rewards
                    else f'warranted as reward or veto: {rewards}'),
        'failed_requirements': failed,
    }, indent=2))
    return 3 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
