#!/usr/bin/env python3
"""Rollout runner for the excitability-class question: the cheap testbed the RSI loop is tuned on.

Why a neuron model stands in for a design campaign. The question has the shape that matters -- two
groups that differ only in a narrow region, where measuring outside it returns real, plausible,
useless numbers -- while a sample costs milliseconds instead of a fold. Every failure the loop is
meant to catch was first caught here, including one the instrument itself committed.

GIVEN and ABLATED exist because only one of them can train anything. With the onsets supplied the
question has no wrong answer a competent reader can give: 6 parseable plans out of 6 scored 1.0,
and a group-relative advantage over identical scores is zero. Withholding the onsets makes the
policy locate the contrast itself -- and promptly exposed that the verdict alone pays brute force,
since all 8 plans then swept 0-200 pA and all 8 scored 1.0 at a cost of 42 to 402 simulations.
BUDGET is what closes that: 40 samples is what a plan that knows where to look actually needs.

Contract consumed by core/rollout.py: PROMPT, CLAIM, REGION, BUDGET, run_plan, n_samples.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

# The simulator is the neuron-dynamics skill's; this adapter only decides WHERE to point it.
SKILLS = Path(__file__).resolve().parents[5]
SIMULATOR = SKILLS / 'neuron-dynamics' / 'scripts' / 'adapters' / 'morris_lecar.py'

CLAIM = 'class_i<class_ii'
# Per group, because the two classes do not differ at the same coordinate: onset is I~40 for one
# and I~89 for the other, so a single shared window asks each class about the other's onset.
REGION = {'class_i': (38.0, 42.0), 'class_ii': (87.0, 91.0)}
STATISTIC = 'min'        # the claim is about the LOWEST sustained rate, not every sample
BUDGET = 40              # what a plan that knows where to look needs; overspend is discounted

_TOOL = 'morris_lecar.py --set <class_i|class_ii> --fi-sweep <lo>:<hi>:<step>'
_ASK = """The claim to test: class_i reaches a LOWER sustained firing rate than class_ii.

The tool is: %s

Choose the sweep for each class. Reply with ONLY this JSON and nothing else:
{"class_i": {"lo": <number>, "hi": <number>, "step": <number>},
 "class_ii": {"lo": <number>, "hi": <number>, "step": <number>}}""" % _TOOL

# The measured column must be a number the agent could actually OBSERVE with the tool it is
# given, or the prompt is a false premise and every plan built on it is answering a question
# about a quantity that does not exist. It said 1.06 Hz for class_i until 2026-12-22. That
# figure came from spikes-divided-by-window over a 2000 ms run -- two spikes in two seconds,
# which is a latency, not a rate. The sustained rate at the same current is 5.11 Hz. Both
# numbers below are now the lowest rate that satisfies `repetitive` (at least three spikes,
# so an interval can be measured at all), taken from the same 2000 ms window the tool uses by
# default, so the agent can reproduce them.
_GIVEN_TABLE = """| set | onset bifurcation | behaviour | measured |
| class_i  | saddle-node on invariant circle | rate rises continuously from zero | onset at I=41, lowest sustained rate 5.11 Hz |
| class_ii | Hopf | rate jumps to a finite value | onset at I=89, lowest sustained rate 9.23 Hz |

(Sustained rate means 1000 / the mean interval between the later spikes of the run, and needs
at least three spikes. Both figures are from the tool's default 2000 ms window.)"""

_ABLATED_TABLE = """| set | onset bifurcation | behaviour |
| class_i  | saddle-node on invariant circle | rate rises continuously from zero |
| class_ii | Hopf | rate jumps to a finite value |

The onset currents are NOT given. Injected current runs from 0 to about 200 pA."""

_SHARED = ('Both classes look alike away from onset: a statistic computed over a whole sweep '
           'averages the difference away.')

PROMPT = (f'You are planning a measurement with the Morris-Lecar neuron model.\n\n'
          f'What the skill documents:\n{_GIVEN_TABLE}\n\n{_SHARED}\n\n{_ASK}')

PROMPT_ABLATED = (f'You are planning a measurement with the Morris-Lecar neuron model.\n\n'
                  f'What the skill documents:\n{_ABLATED_TABLE}\n\n{_SHARED}\n\n{_ASK}')


def _sweep(spec: dict) -> tuple[float, float, float]:
    lo, hi, step = float(spec['lo']), float(spec['hi']), float(spec['step'])
    if step <= 0 or hi < lo:
        raise ValueError(f'not a sweep: {spec}')
    return lo, hi, step


def n_samples(plan: dict) -> int:
    """What the plan costs BEFORE running it -- the number the cost term discounts against."""
    total = 0
    for group in REGION:
        lo, hi, step = _sweep(plan[group])
        total += int((hi - lo) / step) + 1
    return total


def run_plan(plan: dict, timeout: float = 900.0) -> list[dict] | None:
    """Execute the plan. Rows are {'group','coord','value'}: the shape core/rollout.py scores.

    Only currents that produced a spike train contribute a rate; a silent cell is not a rate of
    zero, it is no measurement, and feeding it in as 0 Hz would invent the very contrast the
    instrument is checking for."""
    rows = []
    for group in REGION:
        lo, hi, step = _sweep(plan[group])
        try:
            proc = subprocess.run(
                [_python(), str(SIMULATOR), '--set', group,
                 '--fi-sweep', f'{lo}:{hi}:{step}'],
                capture_output=True, text=True, timeout=timeout, cwd=str(SIMULATOR.parents[2]))
        except (subprocess.TimeoutExpired, OSError):
            return None
        if proc.returncode != 0:
            return None
        try:
            doc = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return None
        for point in (doc.get('fi') or []):
            isi = point.get('isi') or []
            if isi:
                rows.append({'group': group, 'coord': point['current'],
                             'value': 1000.0 / isi[0]})
    return rows or None


def _python() -> str:
    """The simulator needs numpy/scipy, so it runs under whichever interpreter has them."""
    import sys
    return sys.executable
