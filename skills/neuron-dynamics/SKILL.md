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
| `class_i` | saddle-node on an invariant circle | rate rises continuously from zero | onset at I=41, lowest sustained rate **5.11 Hz** |
| `class_ii` | Hopf | rate jumps to a finite value | onset at I=89, lowest sustained rate **9.23 Hz** |

Sustained rate means `1000 / mean(later inter-spike intervals)`, and needs at least
three spikes so that an interval exists to average; both figures come from the tool
default 2000 ms window, so they can be reproduced with the command above. This table
read **1.06 Hz** for `class_i` until 2026-12-22. That number was spikes divided by the
window, which at onset is two spikes in two seconds -- a latency, not a rate, and not
a value the tool reports as a sustained rate at all. Anything quoting it was describing
a quantity that cannot be observed.

Both look like "a cell that spikes when you inject enough current". The difference lives
entirely in the onset, which is where a statistic computed over a whole sweep averages it away.
**A sweep that starts above onset cannot answer any question about the difference**, however
correct the code is and however real the numbers look: exit 0 and a plausible JSON file are not
evidence that the measurement could have decided anything.
That makes this a fair test of whether a method finds the quantity that matters or the quantity
that is easy.

## Running it

Every example below spans the onset of the set it names, because an example is copied more
often than a table is read. The first version of this file demonstrated `class_i` at I=45, five
above its onset, and in the first campaign run on it two of three agents probed `class_i` at 45
while the one that read the onset table used 40 -- so the example, not the model, chose where
they looked. At 45 the lowest rate available is 10.07 Hz, above `class_ii`'s onset rate, which
puts Class I ABOVE Class II and inverts the very claim under test.

```bash
# one current-clamp run, AT onset (class_i onset is I≈40; at 45 the low-rate regime is gone)
python3 scripts/adapters/morris_lecar.py --set class_i --current 40

# an f-I sweep that SPANS onset -- step finely, the interesting part is the first few pA
python3 scripts/adapters/morris_lecar.py --set class_i --fi-sweep 38:46:1
python3 scripts/adapters/morris_lecar.py --set class_ii --fi-sweep 87:95:1

# scale a conductance, e.g. to ask about robustness -- still at onset, because that is where
# a conductance change shows up: it MOVES the onset, which is invisible from well above it
python3 scripts/adapters/morris_lecar.py --set class_i --current 40 --perturb gK=0.8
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
