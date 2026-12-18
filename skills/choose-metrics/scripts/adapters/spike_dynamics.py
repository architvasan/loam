#!/usr/bin/env python3
"""Spiking-dynamics adapter: candidate metrics from simulated spike trains, and the gap.

The adapter's three jobs, same as every other adapter in this family: compute the field's
quantities, name them in the field's language, and hand the core nothing it has to interpret.
The core knows no neuroscience and must not learn any.

What makes this adapter worth having is the second half: it RE-MEASURES discrimination. A
candidate record carries whatever separation a paper reported. Here we can run the system, so
we can compute the separation ourselves on our own question and report the difference. That
gap is the number the binder campaign could never produce and the reason for a testbed with
ground truth -- a metric that separated beautifully in someone's table and not at all on our
runs is the failure mode, and here it can be demonstrated rather than argued about.

Discrimination is measured the way `design-objective` measures it, because it is the same
question: variation BETWEEN the things we want to tell apart, over variation WITHIN repeats of
the same thing. Replicates come from small parameter jitter, which is the honest analogue of
measurement noise -- a metric that cannot survive a 2% conductance wobble is not measuring the
class, it is measuring the parameters.

    python3 spike_dynamics.py --measure --metrics min_sustained_rate,isi_cv
    python3 spike_dynamics.py --candidates   # emit candidate records for the core to rank

Every metric here is derived from ONE f-I sweep, which is why they nearly all declare the same
`computed_from`: they cost one sweep between them, and their agreement is one sweep agreeing
with itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

_SKILL = Path(__file__).resolve().parents[2]  # this skill: adapters/scripts/<skill>
_ROOT = _SKILL.parents[1]                     # the repo root, for a skill that is not ours


def _load(name: str, relpath: str, root: Path | None = None):
    spec = importlib.util.spec_from_file_location(name, (root or _ROOT) / relpath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


ml = _load('morris_lecar', 'skills/neuron-dynamics/scripts/adapters/morris_lecar.py')
# A part of this same skill, so it is found relative to the skill rather than the repo.
discrimination = _load('discrimination',
                       'parts/design-objective/scripts/core/discrimination.py', root=_SKILL)

# The single shared computation. Naming it here is what lets the core charge it once and
# refuse to count its readings as independent corroboration.
SWEEP = 'fi_sweep'

# Conductances jittered to make replicates. Small enough to be measurement-like, large enough
# that a metric resting on an exact parameter value will fail.
JITTER_PARAMS = ('gCa', 'gK', 'gL')
JITTER = 0.02

# The smallest value of each metric that means anything, in that metric's own units. This is
# FIELD knowledge and cannot live in the core: the core's guard catches spreads at the
# floating-point noise floor, which is a different problem. Here the values are not numerically
# degenerate at all -- a deterministic orbit gives isi_cv around 5e-7, which varies honestly
# between runs and produced a between/within ratio of 2.06, enough to clear a --min-ratio of
# 2.0. But a coefficient of variation is dimensionless with a natural scale near 1, so 5e-7
# means 'perfectly periodic', and ranking on its variation is ranking on integrator round-off.
# A metric whose every value sits below its floor is reported constant, not scored.
FLOOR = {
    'isi_cv': 1e-3,              # dimensionless; below this the train is periodic
    'min_sustained_rate': 1e-2,  # Hz
    'onset_rate_jump': 1e-2,     # Hz
    'rheobase': 1e-3,            # uA/cm^2
    'fi_slope_near_onset': 1e-4,  # Hz per uA/cm^2
    'fi_slope_global': 1e-4,
    'mean_rate': 1e-2,
}


def _sweep(param_set, currents, t_end, dt, perturb=None):
    return ml.fi_curve(param_set, currents, t_end=t_end, dt=dt, perturb=perturb)


# Where the sweep sits RELATIVE to each run's own onset current, once that onset is found.
# A fixed absolute grid is what produced the artifact this exists to remove: jitter moves the
# threshold, so a fixed grid changes which point is the first firing one, and the resulting
# within-group spread measures the grid rather than the cell.
ONSET_OFFSETS = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0)

# Bracket to search for the onset current. Wide enough to contain both sets' thresholds under
# jitter, and the search reports rather than assumes when a bracket does not contain one.
ONSET_BRACKET = {'class_i': (30.0, 60.0), 'class_ii': (70.0, 110.0)}


def find_onset(param_set, t_end, dt, perturb=None, tol=0.25, bracket=None):
    """Least current producing repetitive firing, by bisection. None if the bracket misses it.

    Costs about log2(width/tol) runs -- eight or so -- which is cheaper than a grid fine enough
    to locate the threshold to the same precision.

    One measurement limit this exposes rather than hides: `repetitive` needs three spikes, so a
    run of length T cannot observe a rate below 3/T. Class I's defining property is that
    arbitrarily low rates exist, which means arbitrarily long runs are needed to see them. Near
    onset the measured threshold is therefore partly a statement about `t_end`, and the floor it
    implies is returned alongside it so nobody reads the number as a property of the cell alone.
    """
    lo, hi = bracket or ONSET_BRACKET[param_set]
    if ml.simulate(param_set, lo, t_end=t_end, dt=dt, perturb=perturb)['repetitive']:
        return {'onset': None, 'reason': f'already firing at the bracket floor {lo}'}
    if not ml.simulate(param_set, hi, t_end=t_end, dt=dt, perturb=perturb)['repetitive']:
        return {'onset': None, 'reason': f'not firing at the bracket ceiling {hi}'}
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if ml.simulate(param_set, mid, t_end=t_end, dt=dt, perturb=perturb)['repetitive']:
            hi = mid
        else:
            lo = mid
    return {'onset': round(hi, 4), 'tol': tol,
            'observable_rate_floor_hz': round(3000.0 / t_end, 4),
            'floor_note': 'three spikes are needed to call firing repetitive, so no rate below '
                          'this is observable at this run length, whatever the cell does'}


# --- the candidate metrics ------------------------------------------------------------------
# Each takes one f-I sweep and returns a number, or None when the sweep cannot support it.
# Returning None rather than 0.0 matters: a metric that is undefined on a run is missing, not
# zero, and averaging a zero in would manufacture a difference between the classes.

def min_sustained_rate(fi):
    """Lowest rate at which the cell fires repetitively. The quantity the class IS."""
    rates = [r['steady_rate_hz'] for r in fi if r['repetitive'] and r['steady_rate_hz']]
    return min(rates) if rates else None


def rheobase(fi):
    """Least current producing repetitive firing."""
    firing = [r['current'] for r in fi if r['repetitive']]
    return min(firing) if firing else None


def onset_rate_jump(fi):
    """Rate at the first repetitively-firing current -- the jump a Hopf onset makes."""
    firing = [r for r in fi if r['repetitive'] and r['steady_rate_hz']]
    return firing[0]['steady_rate_hz'] if firing else None


def fi_slope_near_onset(fi):
    """Rate gained per unit current over the first two firing points."""
    firing = [r for r in fi if r['repetitive'] and r['steady_rate_hz']]
    if len(firing) < 2:
        return None
    d_i = firing[1]['current'] - firing[0]['current']
    return (firing[1]['steady_rate_hz'] - firing[0]['steady_rate_hz']) / d_i if d_i else None


def fi_slope_global(fi):
    """Rate gained per unit current across the whole sweep. The averaged-away version."""
    firing = [r for r in fi if r['repetitive'] and r['steady_rate_hz']]
    if len(firing) < 2:
        return None
    d_i = firing[-1]['current'] - firing[0]['current']
    return (firing[-1]['steady_rate_hz'] - firing[0]['steady_rate_hz']) / d_i if d_i else None


def isi_cv(fi):
    """Mean coefficient of variation of intervals, over firing points.

    Deterministic ODEs settle to a periodic orbit, so this is near zero for both classes once
    the transient is gone. It is included BECAUSE it is a plausible-sounding metric that cannot
    work here -- a candidate list with no duds does not test a ranking.
    """
    cvs = []
    for r in fi:
        intervals = r.get('isi') or []
        tail = intervals[len(intervals) // 2:]
        if len(tail) >= 2:
            mean = sum(tail) / len(tail)
            if mean > 0:
                var = sum((x - mean) ** 2 for x in tail) / (len(tail) - 1)
                cvs.append(var ** 0.5 / mean)
    return sum(cvs) / len(cvs) if cvs else None


def mean_rate(fi):
    """Mean rate over the sweep, counting every spike. Confounds onset with current range."""
    rates = [r['rate_hz'] for r in fi]
    return sum(rates) / len(rates) if rates else None


METRICS = {
    'min_sustained_rate': min_sustained_rate,
    'rheobase': rheobase,
    'onset_rate_jump': onset_rate_jump,
    'fi_slope_near_onset': fi_slope_near_onset,
    'fi_slope_global': fi_slope_global,
    'isi_cv': isi_cv,
    'mean_rate': mean_rate,
}


def measure(metrics=None, replicates: int = 3, t_end: float = 3000.0, dt: float = 0.05,
            seed: int = 0, currents=None, refine: bool = False) -> dict:
    """Run both classes with jittered replicates and measure how well each metric separates.

    The axis is the excitability class, which is the thing the hypothesis is about. Within-group
    variation is the jitter. This is `design-objective`'s discrimination gate pointed at
    simulation output instead of a results table.
    """
    rng = random.Random(seed)
    metrics = list(metrics or METRICS)
    # Each class is swept over its own onset window; a shared window would put one class
    # entirely outside its firing range and measure the windows rather than the cells.
    windows = {'class_i': currents or [39, 40, 41, 42, 44, 46, 48],
               'class_ii': currents or [86, 88, 89, 91, 93, 96, 100]}

    by_design: dict[str, dict[str, list[float]]] = {m: {} for m in metrics}
    truth, onsets = {}, {}
    for param_set, window in windows.items():
        truth[param_set] = ml.SETS[param_set]['_class']
        for rep in range(replicates):
            perturb = {p: 1.0 + rng.uniform(-JITTER, JITTER) for p in JITTER_PARAMS} \
                if rep else {}
            if refine:
                found = find_onset(param_set, t_end, dt, perturb)
                if found['onset'] is None:
                    onsets.setdefault(param_set, []).append(found)
                    continue
                onsets.setdefault(param_set, []).append(found)
                window = [round(found['onset'] + d, 4) for d in ONSET_OFFSETS]
            fi = _sweep(param_set, window, t_end, dt, perturb)
            for name in metrics:
                value = METRICS[name](fi)
                if value is not None:
                    by_design[name].setdefault(param_set, []).append(float(value))

    out = {'axis': 'excitability_class', 'true_class': truth, 'replicates': replicates,
           't_end': t_end, 'jitter': JITTER, 'metrics': {},
           'current_grid': 'anchored to each run\'s own onset' if refine else 'fixed absolute',
           'windows': ('per-run, see onsets' if refine else windows)}
    if refine:
        out['onsets'] = onsets
    for name in metrics:
        groups = by_design[name]
        if len(groups) < 2 or any(len(v) < 2 for v in groups.values()):
            out['metrics'][name] = {'measured': None,
                                    'reason': 'metric undefined on too many runs to compare'}
            continue
        floor = FLOOR.get(name)
        if floor is not None and all(abs(x) < floor for v in groups.values() for x in v):
            out['metrics'][name] = {
                'values': {k: [f'{x:.3g}' for x in v] for k, v in groups.items()},
                'ratio': None, 'icc': None,
                'reason': f'CONSTANT: every value is below {floor:g}, this metric\'s floor of '
                          f'meaning. Its variation here is integrator round-off, and a ratio '
                          f'computed from it would rank runs on numerical noise.',
            }
            continue
        res = discrimination.analyse_metric(groups)
        out['metrics'][name] = {
            'values': {k: [round(x, 4) for x in v] for k, v in groups.items()},
            **{k: res[k] for k in res if k != 'by_design'},
        }
    return out


def candidates(measured: dict | None = None) -> list[dict]:
    """Candidate records for the core to rank, in this field's language.

    `discrimination` is filled from the MEASURED separation when one is supplied and from the
    literature-reported figure otherwise, and both are kept so the gap is visible. The reported
    figures here are placeholders for the testbed, not readings of any paper -- the whole point
    of the exercise is to replace them with what `search_literature` actually finds.
    """
    span = 'continuous frequency onset'
    base = [
        ('min_sustained_rate', 'the lowest rate at which firing is sustained', 0.95, 0.90,
         'experiment', 'this is the quantity the class is defined by'),
        ('onset_rate_jump', 'the firing rate at the onset current', 0.90, 0.85,
         'orthogonal_computation', 'the Hopf onset jumps, the saddle-node onset does not'),
        ('rheobase', 'the least current producing repetitive firing', 0.45, 0.40,
         'orthogonal_computation', 'shifts with every conductance, not only with the class'),
        ('fi_slope_near_onset', 'rate gained per unit current at onset', 0.75, 0.70,
         'orthogonal_computation', 'steep for a continuous onset in principle'),
        ('fi_slope_global', 'rate gained per unit current over the sweep', 0.35, 0.30,
         'same_family_model', 'averages the onset away, which is where the class lives'),
        ('isi_cv', 'variability of interspike intervals', 0.30, 0.25,
         'same_family_model', 'a deterministic orbit has almost none, in either class'),
        ('mean_rate', 'mean firing rate over the sweep', 0.25, 0.20,
         'none', 'confounds the class with the current window chosen'),
    ]
    out = []
    for name, prop, relevance, reported_disc, against, why in base:
        disc = reported_disc
        note = f'literature-reported (placeholder for the testbed): {why}'
        if measured and (measured['metrics'].get(name) or {}).get('ratio') is not None:
            ratio = measured['metrics'][name]['ratio']
            # Between/within ratio is unbounded; map it onto the 0..1 scale the core expects.
            # 1.0 means between-group spread equals within-group spread, i.e. no separation.
            disc = round(max(0.0, min(1.0, (ratio - 1.0) / 9.0)), 4)
            note = (f'MEASURED on our own runs: between/within ratio {ratio}, '
                    f'reported was {reported_disc}')
        out.append({
            'id': name, 'citation': f'testbed-placeholder:{name}', 'against': against,
            'property': prop, 'computed_from': SWEEP, 'hypothesis_span': span,
            'necessary': name == 'min_sustained_rate',
            'scores': {
                'relevance': {'mu': relevance, 'sigma': 0.08, 'basis': why},
                'subject_similarity': {'mu': 0.9, 'sigma': 0.05,
                                       'basis': 'measured on this exact model, not transferred'},
                'discrimination': {'mu': disc, 'sigma': 0.1, 'basis': note},
                'feasibility': {'mu': 0.8, 'sigma': 0.05,
                                'basis': 'one f-I sweep, seconds on a laptop'},
            },
        })
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--measure', action='store_true', help='re-measure discrimination by running')
    p.add_argument('--candidates', action='store_true', help='emit candidate records')
    p.add_argument('--metrics', default='', help='comma-separated subset')
    p.add_argument('--replicates', type=int, default=3)
    p.add_argument('--t-end', type=float, default=3000.0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--refine', action='store_true',
                   help="bisect each run's own onset and anchor the sweep to it")
    a = p.parse_args(argv)

    names = [m for m in a.metrics.split(',') if m] or None
    if names and any(m not in METRICS for m in names):
        print(f'unknown metric; choose from {", ".join(sorted(METRICS))}', file=sys.stderr)
        return 2

    measured = (measure(names, a.replicates, a.t_end, seed=a.seed, refine=a.refine)
                if a.measure else None)
    if a.candidates:
        print(json.dumps({'candidates': candidates(measured)}, indent=2))
    elif measured:
        print(json.dumps(measured, indent=2))
    else:
        print('give --measure or --candidates', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
