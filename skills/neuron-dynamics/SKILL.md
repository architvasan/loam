---
name: neuron-dynamics
description: >-
  Simulate a two-variable conductance-based neuron (Morris-Lecar) and report spike times, on a
  laptop, in pure Python with no dependency. Supplies parameter sets whose EXCITABILITY CLASS IS
  KNOWN -- Class I fires at arbitrarily low rates at onset, Class II jumps to a finite rate --
  so any question asked of it comes with ground truth. Use as a testbed when a method needs
  checking against a known answer before it is trusted where no answer is known, and for
  current-clamp, f-I curve and conductance-perturbation experiments.
systems: all
---

# A neuron model small enough to run anywhere, with a known answer

Two state variables, fixed-step RK4, stdlib only. A 3-second run takes well under a second; a
seven-point f-I sweep takes a few.

The reason to use it is not the neuroscience. It is that **the right answer is known**. Spike
onset in this model is a bifurcation, and which bifurcation it is follows from the parameters:

| set | bifurcation | behaviour at onset | measured here |
|---|---|---|---|
| `class_i` | saddle-node on an invariant circle | rate rises continuously from zero | onset at I≈40, first sustained rate **1.06 Hz** |
| `class_ii` | Hopf | rate jumps to a finite value | onset at I≈89, first sustained rate **9.30 Hz** |

Both look like "a cell that spikes when you inject enough current". The difference lives
entirely in the onset, which is where a statistic computed over a whole sweep averages it away.
That makes this a fair test of whether a method finds the quantity that matters or the quantity
that is easy.

## Running it

```bash
# one current-clamp run
python3 scripts/adapters/morris_lecar.py --set class_i --current 45

# an f-I sweep
python3 scripts/adapters/morris_lecar.py --set class_ii --fi-sweep 86:100:2

# scale a conductance, e.g. to ask about robustness
python3 scripts/adapters/morris_lecar.py --set class_i --current 45 --perturb gK=0.8
```

Output is JSON. Exit 0, or 2 on bad arguments.

## What the output does and does not commit you to

The run reports **raw facts**: spike times and the intervals between them. It deliberately
reports *two* rates, because near onset they disagree and the disagreement is real:

- `rate_hz` — spikes counted over the whole window. Includes any onset transient.
- `steady_rate_hz` — from the last-half intervals, so a transient is excluded. `None` when the
  cell never settled into repetitive firing.
- `repetitive` — at least three spikes, the fewest that can show a repeated interval.

A step of current can elicit one spike and then settle. A count-over-duration rate calls that
firing; an interval-based rate calls it silence. **Which one is "the firing rate" is a metric
decision, not a property of the cell**, so both are reported and neither is hidden. Counting a
transient as firing is enough to make a Class II onset look continuous.

Two more parameters belong to the *detector*, not the neuron, and are named in the source for
that reason: the spike threshold (this model has no all-or-none action potential, so moving the
threshold changes spike counts near onset) and the refractory interval that stops one excursion
registering twice.

## Structure

```
scripts/core/integrate.py          RK4 and interpolated event detection. Knows no field.
scripts/adapters/morris_lecar.py   the model and its published parameter sets.
```

Fixed-step on purpose: an adaptive integrator varies its step with the dynamics, so two runs at
different parameters are integrated differently and any metric computed from them partly
measures the integrator. For comparing runs, which is the point, that is disqualifying. The cost
is that the step must suit the stiffest run in a sweep — `max_step_for` checks rather than
assumes, and halving `dt` to confirm a reported number barely moves is the check that speaks to
the quantity actually being reported.

Event times are interpolated between bracketing samples rather than reported at the step where
they were noticed, because step-quantised event times land directly in interval statistics as
variability that is an artifact of `dt`.

## Honest limits

- The published parameter sets are reproduced from the literature. Treat them as a claim to
  verify, not as a measurement made here.
- Two state variables buy speed by leaving out everything Hodgkin-Huxley models that this does
  not: no sodium inactivation, no adaptation, no channel noise. A method that works here has
  cleared a low bar, not a realistic one.
- The dynamics are deterministic, so interval-variability metrics are near zero in both classes
  by construction. That is useful — a candidate list with no duds does not test a ranking — but
  it means this testbed cannot say anything about metrics designed for stochastic spiking.
