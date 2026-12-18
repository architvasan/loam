#!/usr/bin/env python3
"""Non-dominated selection over scores that are estimates, not measurements.

Field-agnostic, stdlib only. Knows nothing about what is being scored.

Every score this ranks is a judgement: how relevant a paper is, how near a case is, how well
something separated in somebody else's table. Treating those as exact points is the quiet
mistake, because a front computed from point estimates looks just as crisp when the estimates
are guesses as when they are measurements, and nothing downstream can tell the difference.

So each objective carries `mu` and `sigma`, and this module reports two different things that
are easy to conflate:

  layers       which candidates are non-dominated, computed from `mu` alone. Deterministic and
               explainable -- you can point at the candidate that beats another on every axis.
  confidence   P(nothing dominates this), computed from `mu` and `sigma`. This is the number
               that collapses when the inputs are guesses, which is exactly what should happen.

A candidate on layer 0 with confidence 0.2 is a candidate whose apparent win is noise. Reporting
only the layer would hide that; reporting only the probability would lose the ability to say who
beat whom and on what.

**Every axis here is higher-is-better and expected on a 0..1 scale.** Callers normalise before
they get here; this module does not guess a direction, because guessing one silently inverts a
ranking and the output still looks reasonable.

Objectives that should NOT decide dominance -- a cost, a tiebreak, anything the caller has
ranked below the rest -- are simply left out of `axes` and used to order within a layer. That
keeps "this matters less" exact instead of a weight someone picked to make the answer come out.
"""

from __future__ import annotations

import math

# Candidates are compared pairwise, so the probabilistic part assumes each axis is independent
# of the others and each candidate independent of the rest. Neither is true: scores from one
# model on one paper correlate, and so do candidates drawn from the same literature. The
# consequence is that `confidence` is optimistic -- correlated errors do not cancel the way
# independence implies. It is reported as an upper bound on certainty, never as a p-value.
INDEPENDENCE_CAVEAT = (
    'confidence assumes independence across axes and candidates; correlated scoring error makes '
    'it optimistic, so read it as an upper bound on certainty'
)


def _phi(z: float) -> float:
    """Standard normal CDF. `math.erf` is stdlib, which is why there is no scipy here."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _score(cand: dict, axis: str) -> tuple[float, float]:
    """(mu, sigma) for one axis. A missing axis is not zero -- it is a caller error."""
    s = (cand.get('scores') or {}).get(axis)
    if s is None:
        raise KeyError(f'candidate {cand.get("id")!r} has no score on axis {axis!r}')
    return float(s['mu']), float(s.get('sigma', 0.0))


def dominates(a: dict, b: dict, axes) -> bool:
    """Does `a` beat `b` on every axis and strictly beat it on at least one? Uses `mu` only."""
    at_least_as_good, strictly_better = True, False
    for axis in axes:
        mu_a, _ = _score(a, axis)
        mu_b, _ = _score(b, axis)
        if mu_a < mu_b:
            at_least_as_good = False
            break
        if mu_a > mu_b:
            strictly_better = True
    return at_least_as_good and strictly_better


def p_dominates(a: dict, b: dict, axes) -> float:
    """P(a dominates b), treating each axis as an independent normal.

    The difference of two normals is normal with variance the sum, so P(a_i >= b_i) is one
    normal CDF per axis and the joint is their product under the stated independence
    assumption. Strict inequality is measure-zero for continuous distributions, so the
    'strictly better on one axis' clause is dropped here -- it would contribute nothing and
    would need an arbitrary epsilon to express.
    """
    p = 1.0
    for axis in axes:
        mu_a, sd_a = _score(a, axis)
        mu_b, sd_b = _score(b, axis)
        spread = math.sqrt(sd_a * sd_a + sd_b * sd_b)
        if spread == 0.0:
            # No uncertainty anywhere on this axis: fall back to the deterministic comparison
            # rather than dividing by zero or inventing a floor.
            p *= 1.0 if mu_a >= mu_b else 0.0
        else:
            p *= _phi((mu_a - mu_b) / spread)
    return p


def p_non_dominated(cands: list[dict], axes) -> dict[str, float]:
    """P(no other candidate dominates this one), per candidate id."""
    out = {}
    for c in cands:
        survive = 1.0
        for other in cands:
            if other is c:
                continue
            survive *= 1.0 - p_dominates(other, c, axes)
        out[c['id']] = round(survive, 6)
    return out


def layers(cands: list[dict], axes) -> dict[str, int]:
    """Peel non-dominated layers from `mu`. Layer 0 is the front; id -> layer index.

    O(n^2) per layer and nobody here ranks more than a few dozen candidates, so the exact
    peel is used rather than a fast non-dominated sort. Exactness matters more than speed
    when the result is an argument about which metrics to spend compute on.
    """
    remaining, assigned, index = list(cands), {}, 0
    while remaining:
        front = [c for c in remaining
                 if not any(dominates(o, c, axes) for o in remaining if o is not c)]
        if not front:
            # Cannot happen with a strict partial order, but a caller passing NaNs could get
            # here. Stop rather than loop forever, and say so.
            for c in remaining:
                assigned[c['id']] = index
            break
        for c in front:
            assigned[c['id']] = index
        remaining = [c for c in remaining if c['id'] not in assigned]
        index += 1
    return assigned


def rank(cands: list[dict], axes, within_layer=(), descending=True) -> list[dict]:
    """Full ordering: layer first, then the `within_layer` axes, then id for stability.

    `within_layer` is where an objective the caller ranked below the rest belongs. It never
    affects which layer a candidate lands on, so it can break a tie but can never beat a
    candidate that dominates on the axes that count.
    """
    layer_of = layers(cands, axes)
    confidence = p_non_dominated(cands, axes)

    def key(c):
        tie = tuple((-1 if descending else 1) * _score(c, a)[0] for a in within_layer)
        return (layer_of[c['id']], *tie, c['id'])

    ordered = []
    for position, c in enumerate(sorted(cands, key=key), start=1):
        ordered.append({**c, 'layer': layer_of[c['id']], 'confidence': confidence[c['id']],
                        'position': position})
    return ordered
