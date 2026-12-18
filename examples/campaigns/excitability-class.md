# Which metrics distinguish Class I from Class II excitability?

## Objective

Decide which set of measurements, taken from spiking output alone, distinguishes a Class I
excitable cell from a Class II one -- and show the separation by running the model, not by citing
a paper that reports it.

This campaign exists to be CHECKABLE. The `neuron-dynamics` skill supplies parameter sets whose
excitability class is known from the bifurcation their onset is, so the campaign's conclusion can
be compared against an answer nobody had to guess. A campaign on a real target cannot do that,
which is the whole reason to run this one first.

The distinction is genuine and narrow. Class I onset is a saddle-node on an invariant circle, so
firing rate rises continuously from zero and arbitrarily low sustained rates exist. Class II
onset is a Hopf bifurcation, so the rate jumps to a finite value and low sustained rates do not
occur at any current. Both look alike away from onset: a statistic computed over a whole sweep
averages the difference away.

## Success criteria

A metric set is a good answer when:

1. Every metric in it cites something, states a basis for each of its scores, and quotes the
   clause of this objective it addresses. `check_derivation` reports which do not.
2. Its separation between the two classes is **measured here**, by running the model, rather than
   taken from what a paper reported.
3. The set says how many INDEPENDENT pieces of evidence it rests on. Metrics read off one sweep
   corroborate each other no more than that sweep corroborates itself, however many there are.
4. It names which of its metrics are necessary rather than merely high-scoring.

## What counts as failure, and is worth reporting

A metric that separates the two classes perfectly while measuring something other than
excitability is a failure, not a success, and it will look like a success. `rheobase` is the
known example: the two parameter sets differ in threshold current for reasons unrelated to their
bifurcation, so it separates them almost perfectly and is nearly irrelevant to the question. A
set that admits it on measured separation alone has got the wrong answer.

Report a metric that turned out to be measuring the measurement rather than the cell. That is a
result about the protocol, and it is the one this campaign is most likely to produce.

## Scale

Small on purpose. A 3-second simulation runs in well under a second on one core and the whole
f-I sweep in a few, so a round costs minutes and the loop can be watched rather than inferred.
