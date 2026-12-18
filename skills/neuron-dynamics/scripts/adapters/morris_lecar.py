#!/usr/bin/env python3
"""Morris-Lecar: a two-variable conductance-based neuron, with Class I and Class II sets.

Why this model for a testbed rather than Hodgkin-Huxley: two state variables instead of four,
so a parameter sweep finishes in pure Python with no numpy; and the literature supplies
parameter sets whose EXCITABILITY CLASS IS KNOWN. That last part is the point. The class is a
property of the bifurcation at spike onset -- saddle-node on an invariant circle for Class I,
Hopf for Class II -- and it is set by the parameters, so a testbed built on it comes with
ground truth for free.

That makes it the one thing the binder problem cannot offer: a question where we can check
whether a chosen metric set was actually right, rather than only whether it looked principled.

    dV/dt = (I - gL(V-EL) - gCa*m_inf(V)*(V-ECa) - gK*w*(V-EK)) / C
    dw/dt = phi * (w_inf(V) - w) / tau_w(V)

The behavioural difference the metrics have to detect:

  Class I   spike rate rises continuously from zero as current crosses threshold, so
            arbitrarily low firing rates exist.
  Class II  rate jumps to a finite value at onset; low rates do not exist at any current.

Both look like "a neuron that spikes when you inject enough current". The distinction lives in
the onset, which is exactly the regime where a summary statistic computed over a whole sweep
averages it away -- the trap this testbed is for.

    python3 morris_lecar.py --set class_i --current 45 --json
    python3 morris_lecar.py --set class_ii --fi-sweep 60:120:5

Parameter sets are the standard Rinzel-Ermentrout ones. They are reproduced here as published
values and should be treated as a claim to verify, not as measurements of this file's making.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import integrate  # noqa: E402

# Shared by both sets. Units: C in uF/cm^2, g in mS/cm^2, E and V in mV, I in uA/cm^2, t in ms.
BASE = {'C': 20.0, 'gL': 2.0, 'gK': 8.0, 'EL': -60.0, 'ECa': 120.0, 'EK': -84.0,
        'V1': -1.2, 'V2': 18.0}

SETS = {
    # Saddle-node on an invariant circle: continuous frequency onset.
    'class_i': {**BASE, 'gCa': 4.0, 'V3': 12.0, 'V4': 17.4, 'phi': 1.0 / 15.0,
                '_class': 'I', '_onset': 'saddle-node on invariant circle'},
    # Hopf: finite frequency at onset.
    'class_ii': {**BASE, 'gCa': 4.4, 'V3': 2.0, 'V4': 30.0, 'phi': 0.04,
                 '_class': 'II', '_onset': 'Hopf'},
}

# A spike is a crossing of this voltage going up. Morris-Lecar has no all-or-none action
# potential, so the threshold is a DETECTOR parameter, not a property of the cell: move it and
# the spike count near onset changes. It is named here so that is visible rather than buried.
SPIKE_THRESHOLD = 0.0
# Shortest interval two detected crossings may have. Below ~5 ms at these parameters a single
# excursion can register twice.
REFRACTORY = 5.0


def _derivative(p: dict, current: float):
    gL, gK, gCa = p['gL'], p['gK'], p['gCa']
    EL, EK, ECa = p['EL'], p['EK'], p['ECa']
    V1, V2, V3, V4, phi, C = p['V1'], p['V2'], p['V3'], p['V4'], p['phi'], p['C']

    def f(_t, y):
        V, w = y
        m_inf = 0.5 * (1.0 + math.tanh((V - V1) / V2))
        w_inf = 0.5 * (1.0 + math.tanh((V - V3) / V4))
        # tau_w = 1/cosh(...), so dividing by it is multiplying by cosh. Written as the
        # multiplication to avoid a reciprocal that underflows for large |V-V3|.
        rate = math.cosh((V - V3) / (2.0 * V4))
        dV = (current - gL * (V - EL) - gCa * m_inf * (V - ECa) - gK * w * (V - EK)) / C
        dw = phi * (w_inf - w) * rate
        return [dV, dw]

    return f


def rest_state(p: dict, settle: float = 500.0, dt: float = 0.05) -> list[float]:
    """Settle the cell with no injected current. Starting a run away from rest puts a transient
    at the front of every trace, and a transient is indistinguishable from a first spike."""
    last = [p['EL'], 0.0]
    for _t, y in integrate.rk4(_derivative(p, 0.0), last, 0.0, settle, dt):
        last = y
    return last


def simulate(param_set: str, current: float, t_end: float = 2000.0, dt: float = 0.05,
             settle: float = 500.0, perturb: dict | None = None,
             keep_trace: bool = False) -> dict:
    """One run. Returns spike times and the settings that produced them.

    `settle` is discarded before spikes are counted, for the reason in `rest_state`.
    """
    p = dict(SETS[param_set])
    applied = {}
    for name, factor in (perturb or {}).items():
        if name not in p or name.startswith('_'):
            raise KeyError(f'{name!r} is not a parameter of this model')
        p[name] = p[name] * float(factor)
        applied[name] = float(factor)

    y0 = rest_state(p, settle, dt)
    samples = list(integrate.rk4(_derivative(p, current), y0, 0.0, t_end, dt))
    spikes = integrate.threshold_crossings(samples, index=0, threshold=SPIKE_THRESHOLD,
                                           rising=True, refractory=REFRACTORY)
    # Raw facts only. What counts as "the firing rate" is a METRIC decision, not a property of
    # the cell, and near onset the choices disagree -- a step of current can elicit a single
    # transient spike and then settle, which a count-over-duration rate reports as firing and
    # an interval-based rate reports as not firing. Both numbers are below so neither hides.
    isi = [round(b - a, 4) for a, b in zip(spikes, spikes[1:])]
    out = {
        'param_set': param_set, 'true_class': SETS[param_set]['_class'],
        'onset_bifurcation': SETS[param_set]['_onset'],
        'current': current, 't_end': t_end, 'dt': dt, 'perturb': applied,
        'spike_times': [round(s, 4) for s in spikes],
        'n_spikes': len(spikes),
        'isi': isi,
        # Count over the whole window. Includes any onset transient.
        'rate_hz': round(1000.0 * len(spikes) / t_end, 4),
        # From the last-half intervals, so an onset transient is excluded. None when the cell
        # never settled into repetitive firing.
        'steady_rate_hz': (round(1000.0 / (sum(isi[len(isi) // 2:])
                                           / len(isi[len(isi) // 2:])), 4)
                           if len(isi) >= 2 else None),
        # Three spikes is the least that can show a repeated interval at all.
        'repetitive': len(spikes) >= 3,
        'spike_threshold': SPIKE_THRESHOLD, 'refractory': REFRACTORY,
    }
    if keep_trace:
        out['trace'] = [(round(t, 3), round(y[0], 4), round(y[1], 6))
                        for t, y in samples[::20]]
    return out


def fi_curve(param_set: str, currents, t_end: float = 2000.0, dt: float = 0.05,
             perturb: dict | None = None) -> list[dict]:
    """Rate against injected current -- the measurement the class difference lives in."""
    return [{'current': c, **{k: v for k, v in simulate(
        param_set, c, t_end, dt, perturb=perturb).items()
        if k in ('n_spikes', 'rate_hz', 'steady_rate_hz', 'repetitive', 'spike_times',
                 'isi')}} for c in currents]


def _parse_sweep(text: str):
    lo, hi, step = (float(x) for x in text.split(':'))
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 6) for i in range(n + 1)]


def _parse_perturb(text: str) -> dict:
    out = {}
    for part in (text or '').split(','):
        if part.strip():
            name, factor = part.split('=')
            out[name.strip()] = float(factor)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--set', dest='param_set', choices=sorted(SETS), required=True)
    p.add_argument('--current', type=float, help='injected current, uA/cm^2')
    p.add_argument('--fi-sweep', help='lo:hi:step over injected current')
    p.add_argument('--t-end', type=float, default=2000.0)
    p.add_argument('--dt', type=float, default=0.05)
    p.add_argument('--perturb', default='', help='e.g. gK=0.8 to scale a conductance')
    p.add_argument('--trace', action='store_true', help='include a decimated voltage trace')
    a = p.parse_args(argv)

    try:
        perturb = _parse_perturb(a.perturb)
        if a.fi_sweep:
            res = {'param_set': a.param_set, 'true_class': SETS[a.param_set]['_class'],
                   'perturb': perturb,
                   'fi': fi_curve(a.param_set, _parse_sweep(a.fi_sweep), a.t_end, a.dt,
                                  perturb)}
        elif a.current is not None:
            res = simulate(a.param_set, a.current, a.t_end, a.dt, perturb=perturb,
                           keep_trace=a.trace)
        else:
            print('give --current or --fi-sweep', file=sys.stderr)
            return 2
    except (ValueError, KeyError) as exc:
        print(f'bad arguments: {exc}', file=sys.stderr)
        return 2

    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
