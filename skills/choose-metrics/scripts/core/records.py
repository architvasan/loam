#!/usr/bin/env python3
"""What a proposed metric has to carry before it is allowed into a ranking.

Field-agnostic, stdlib only. No vocabulary from any discipline appears here or should.

A record is a claim that some quantity is worth measuring to test a particular hypothesis. The
claim is cheap to make and expensive to check, and under optimisation pressure an agent will
make it for anything it can name. So this module refuses records rather than grading arguments:
the checks are STRUCTURAL and shallow by design, and none of them ask whether the reasoning is
good. They ask whether there is any.

Three of them do the work:

  a real citation          a metric with no paper behind it is the agent's own invention
                           wearing the costume of a finding.
  a basis on every axis    a score with no stated basis is a number the agent chose. The basis
                           is not checked for quality -- only for existing, which is enough to
                           make it reviewable by a person.
  a verbatim hypothesis    the cheap trick that makes "specific to THIS hypothesis" machine-
  span                     checkable without a schema. The quoted span either appears in the
                           hypothesis text or it does not. An agent proposing a generically
                           good metric cannot quote the clause it addresses, because there
                           isn't one.

The last is why free-text hypotheses and a checked derivation can coexist. Nothing here knows
what the hypothesis MEANS; it knows the agent had to point at a piece of it.

Evidence tiers shrink a score rather than veto it. A discrimination figure corroborated against
experiment is believed; one resting on agreement between models of the same family is pulled
toward no-information and widened, because such agreement measures shared training distribution
rather than correctness. The vocabulary mirrors `verifier-provenance`, which is the source of
truth for it -- a record flows from there to here without translation.
"""

from __future__ import annotations

import re

# The four criteria, in the order they were specified. The split is the whole ranking policy:
# PRIMARY axes decide dominance, WITHIN_LAYER only breaks ties. Demoting an objective by
# leaving it out of dominance is exact; demoting it with a weight is a number someone picked.
PRIMARY = ('relevance', 'subject_similarity', 'discrimination')
WITHIN_LAYER = ('feasibility',)
AXES = PRIMARY + WITHIN_LAYER

REQUIRED = ('id', 'citation', 'against', 'property', 'computed_from', 'scores',
            'hypothesis_span')

# Mirrors verifier-provenance. `experiment` and `orthogonal_computation` have failure modes
# independent of the thing being checked; the other two do not.
AGAINST = ('experiment', 'orthogonal_computation', 'same_family_model', 'none')

# How much a reported figure is believed, by what it was checked against. These are shrinkage
# weights, not multipliers on the score: at w=1 the figure stands, at w=0 it is replaced by
# no-information. Chosen, not derived -- they are the one asserted constant in this module and
# they are here, named, rather than buried in an expression.
EVIDENCE_WEIGHT = {
    'experiment': 1.0,
    'orthogonal_computation': 0.7,
    'same_family_model': 0.3,
    'none': 0.1,
}

# Shrinkage target: the score that carries no information either way on a 0..1 scale.
UNINFORMATIVE = 0.5

# How much uncertainty fully-discounted evidence adds. A quarter of the scale is wide enough
# that a `none`-tier figure cannot look confident, and narrow enough not to swamp a real one.
MAX_ADDED_SIGMA = 0.25

# Citations that are placeholders rather than references. An agent asked for a citation will
# supply one of these before it supplies nothing.
PLACEHOLDER = re.compile(
    r'^\s*(|n/?a|none|tbd|todo|unknown|placeholder|doi:\s*|https?://\s*|\?+|-+|\.+)\s*$',
    re.IGNORECASE)


def _norm(text: str) -> str:
    """Collapse internal whitespace so a quote that was re-wrapped still matches.

    Deliberately NOT lower-casing and NOT stripping punctuation: a span that differs in a word
    is a different span, and loosening this is how the verbatim check stops being a check.
    """
    return re.sub(r'\s+', ' ', text or '').strip()


def structural_problems(cand: dict, hypothesis: str) -> list[str]:
    """Every structural reason this record may not enter a ranking. Empty list means admitted.

    Returns all problems rather than the first, because an agent fixing them one round-trip at
    a time is an agent burning rounds.
    """
    problems = []

    missing = [f for f in REQUIRED if f not in cand or cand[f] in (None, '', [], {})]
    if missing:
        problems.append(f'missing required field(s): {", ".join(sorted(missing))}')

    citation = cand.get('citation')
    if isinstance(citation, str) and PLACEHOLDER.match(citation):
        problems.append(f'citation {citation!r} is a placeholder, not a reference')

    against = cand.get('against')
    if against is not None and against not in AGAINST:
        problems.append(f'against={against!r} is not one of {", ".join(AGAINST)}')

    # A model supplies this record, so every level of it can be the wrong SHAPE, not merely the
    # wrong value. Reporting that is this function's whole job: a campaign thread died here with
    # `AttributeError: 'str' object has no attribute 'get'` because `scores` came back as a string,
    # and the agent got a traceback where it needed a sentence saying what to fix.
    scores = cand.get('scores') or {}
    if not isinstance(scores, dict):
        problems.append(f'scores is {type(scores).__name__}, not an object keyed by axis')
        scores = {}
    for axis in AXES:
        s = scores.get(axis)
        if s is None:
            problems.append(f'no score on axis {axis!r}')
            continue
        if not isinstance(s, dict):
            problems.append(f'score on {axis!r} is {type(s).__name__}, not an object with mu '
                            'and basis')
            continue
        if 'mu' not in s:
            problems.append(f'score on {axis!r} has no mu')
        else:
            try:
                mu = float(s['mu'])
            except (TypeError, ValueError):
                problems.append(f'score on {axis!r} has a non-numeric mu')
            else:
                if not 0.0 <= mu <= 1.0:
                    problems.append(f'score on {axis!r} has mu={mu}, outside 0..1')
        if not str(s.get('basis') or '').strip():
            problems.append(f'score on {axis!r} states no basis')

    span = cand.get('hypothesis_span')
    if span:
        if _norm(span) not in _norm(hypothesis):
            problems.append('hypothesis_span is not a verbatim quote from the hypothesis')
        elif len(_norm(span)) < 8:
            # A two-word quote matches almost any hypothesis and addresses none of it.
            problems.append(f'hypothesis_span {span!r} is too short to identify a claim')

    return problems


def weigh_evidence(cand: dict) -> dict:
    """Shrink the discrimination score toward no-information by what the figure rests on.

    Only `discrimination` is touched. The other three axes are judgements about this hypothesis
    made now, not figures imported from a paper, so there is no external check to tier them by
    and pretending otherwise would be theatre.

    Returns a copy; the original record is never mutated, so the raw reported figure stays
    visible next to the discounted one.
    """
    out = {**cand, 'scores': {a: dict(s) for a, s in (cand.get('scores') or {}).items()}}
    s = out['scores'].get('discrimination')
    if s is None or 'mu' not in s:
        return out

    w = EVIDENCE_WEIGHT.get(cand.get('against'), EVIDENCE_WEIGHT['none'])
    raw_mu, raw_sigma = float(s['mu']), float(s.get('sigma', 0.0))
    s['reported_mu'] = raw_mu
    s['reported_sigma'] = raw_sigma
    s['mu'] = UNINFORMATIVE + w * (raw_mu - UNINFORMATIVE)
    s['sigma'] = raw_sigma + (1.0 - w) * MAX_ADDED_SIGMA
    s['evidence_weight'] = w
    s['evidence_note'] = (
        f'checked against {cand.get("against")!r}; reported {raw_mu:.3f} shrunk to '
        f'{s["mu"]:.3f} at weight {w}'
    )
    return out


def source_groups(cands: list[dict]) -> dict[str, list[str]]:
    """Group candidates that share upstream computation. group key -> candidate ids.

    `computed_from` names what a metric is derived from -- a run, a model, a measurement. Two
    metrics sharing one entry are two readings of one computation, which matters twice over:
    they cost one run between them, not two, and their agreement is not corroboration.

    Transitive: A shares with B and B with C puts all three in one group, because a chain of
    shared computation is still one computation.
    """
    parent: dict[str, str] = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    by_source: dict[str, list[str]] = {}
    for c in cands:
        parent.setdefault(c['id'], c['id'])
        sources = c.get('computed_from')
        sources = [sources] if isinstance(sources, str) else list(sources or [])
        if not sources:
            # No declared source means it shares nothing and stands alone. Guessing that two
            # undeclared metrics are independent is the generous reading and it is the wrong
            # one, so an undeclared metric is its own group and claims no corroboration.
            continue
        for s in sources:
            by_source.setdefault(s, []).append(c['id'])

    for ids in by_source.values():
        for other in ids[1:]:
            union(ids[0], other)

    groups: dict[str, list[str]] = {}
    for c in cands:
        groups.setdefault(find(c['id']), []).append(c['id'])
    return {k: sorted(v) for k, v in sorted(groups.items())}
