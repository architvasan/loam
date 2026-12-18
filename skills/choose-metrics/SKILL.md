---
name: choose-metrics
description: >-
  Work out which SET of metrics actually evaluates a hypothesis, before any compute is spent on
  measuring it. Takes a free-text hypothesis, proposes candidate metrics from the literature,
  and selects a set by non-dominated ranking over relevance, subject similarity, discriminating
  power and cost -- refusing any proposal that cannot cite a paper, state a basis for its
  scores, or quote the clause of the hypothesis it addresses. Reports what the set rests on: how
  many INDEPENDENT pieces of evidence rather than how many numbers. Use before choosing a
  scoring function, before building a composite, and before any result is ranked.
systems: all
---

# Which metrics actually evaluate this hypothesis?

Ranking metrics one at a time answers the wrong question. What gets spent on is a **set**, and a
set has properties none of its members have: it can be missing something the hypothesis
requires, it can cost less than the sum of its parts when its members share a computation, and
it can look like three independent confirmations when it is one computation read three ways.

## The pipeline

```
free-text hypothesis
   -> a model writes the literature query, recorded WITH its stated reason
   -> candidate metric records extracted from what comes back
   -> structural check: citation, basis, quoted hypothesis span
   -> non-dominated selection over relevance / subject similarity / discrimination
   -> cost breaks ties inside a layer and never decides one
   -> the set, with what it actually rests on
```

`search_literature` performs that first step and is offered **only when a paper library is
configured**. Without one the first stage is the model's own recall rather than retrieved papers,
which is a real difference in what a proposal rests on -- so the tool is absent rather than
present and failing, and the records it would have produced have to come from somewhere else.

The query comes back with the reason it was phrased that way. Read that before trusting the
result: a query that missed the point explains an empty answer better than a conclusion that
nothing has been measured. The search is read-only -- it proposes papers, and filing any of them
stays a human step.

## Running it

```bash
python3 scripts/core/selection.py \
    --hypothesis-file h.txt --candidates candidates.json \
    [--source-cost costs.json] [--necessary id1,id2]
```

Exit 0 if the set is complete and non-empty, 3 if it is incomplete or everything was refused,
2 on bad input.

## What a candidate must carry

Three shallow checks, none of which grades the argument. They ask whether there is one.

| requirement | why |
|---|---|
| a citation that is not a placeholder | a metric with no paper behind it is the agent's own invention wearing the costume of a finding |
| a stated basis on every axis | a score with no basis is a number the agent chose; the basis is checked for existing, not for quality |
| a verbatim quoted span of the hypothesis | the span either appears in the hypothesis or it does not — a *generically* good metric has no clause to quote |

That last one is why a free-text hypothesis and a machine-checked derivation can coexist.
Nothing here knows what the hypothesis means; it knows the agent had to point at a piece of it.

A record that fails is **excluded from the set but reported with its reason**. That is a form
check on evidence, not a judgement about the science, so it is never a silent filter.

## How the set is chosen

- **Necessity is a constraint, not an objective.** A metric marked necessary is in the set
  whatever its scores, and a set missing one is reported *incomplete* rather than ranked. On an
  axis, a high score elsewhere could trade it away — which is what "necessary" denies.
- **Cost never decides a layer.** It is left out of dominance and used to order within one, so
  "this matters less" is exact rather than a weight chosen to make the answer come out.
- **Shared computation is charged once.** Metrics declaring the same `computed_from` cost one
  run between them; summing per metric makes a cheap set look expensive and pushes the answer
  toward thin sets.
- **The same sharing means their agreement is not corroboration.** The set reports how many
  *independent* pieces of evidence it rests on next to how many metrics it holds, and those
  numbers are allowed to differ a lot. Nothing is excluded for redundancy — a second reading of
  a run you already pay for is free, and often sensible. It simply does not count twice.
- **Reported separation is shrunk by what it rests on.** A figure corroborated against
  experiment stands; one resting on agreement between models of the same family is pulled toward
  no-information and widened, because such agreement measures shared training distribution
  rather than correctness. The raw figure stays visible beside the discounted one.

## Two numbers, not one

The ranking reports **layer** (from the score means, so you can point at who beat whom) and
**confidence** (`P(nothing dominates this)`, from the means *and* their uncertainties). A front
computed from guesses looks exactly as crisp as one computed from measurements; the confidence
is the only thing that distinguishes them. A candidate on layer 0 with confidence 0.2 has a win
that is noise. Confidence assumes independence across axes and candidates, which is false —
correlated scoring error does not cancel — so read it as an upper bound on certainty.

## Structure

```
scripts/core/pareto.py        non-dominated layers and confidence. Knows no field.
scripts/core/records.py       what a proposal must carry; evidence tiers; shared-source groups.
scripts/core/selection.py     the set: necessity, front, real cost, real support.
scripts/mcp_server.py         the engine as tools, for an agent that cannot run a shell.
scripts/adapters/             one per field.
parts/<name>/                 a runnable check with its own scripts and GUIDE.md.
```

**A new field needs a new adapter, never a new core.** A test asserts this by grepping the core
for field vocabulary, because a domain word in there is a sign field logic has leaked out of an
adapter.

### Adapters

- `spike_dynamics.py` — spiking neuron dynamics, paired with the `neuron-dynamics` skill. This
  is the **testbed**: because that model's answer is known, the adapter can *re-measure*
  discrimination by running the system and report the gap against what the literature claimed.

Writing one means three things: compute the field's quantities; declare each metric's **floor of
meaning** (the smallest value that is not round-off, in that metric's own units — the core's
numerical guard catches a different problem and cannot know this); and rename the core's output
into the field's language.

## The parts, and when to read one

Three further pieces live under `parts/`. They are **not separate skills**: the catalog carries
one entry, because an agent choosing between four overlapping names picks by the wording of a
description rather than by what it needs, and the wrong pick here is silent. Read a part when the
question below is the one in front of you, with the path given:

| the question | read |
|---|---|
| Is this hypothesis answerable at all, and does this metric separate anything? | `read_skill('choose-metrics', 'parts/design-objective/GUIDE.md')` |
| What is this metric *allowed* to decide, given what has ever been checked about it? | `read_skill('choose-metrics', 'parts/verifier-provenance/GUIDE.md')` |
| Does a verifier's warrant reach THIS case, or only the ones it was established on? | `read_skill('choose-metrics', 'parts/warrant-transfer/GUIDE.md')` |

Each part ships its own scripts, examples and worked example; `read_skill` with the file's path
reaches any of them. They are parts rather than sections because each is a runnable check with
its own output, not advice.

The record schema is shared. A candidate record here extends `verifier-provenance`'s, so one
record flows through banding, warrant transfer and ranking without translation -- which is why
these belong in one skill rather than three that happen to agree.

## What this cannot do

It cannot tell you a metric is correct — nothing can. It ranks proposals against stated
evidence, and a high-ranking metric with weak evidence is a well-formed proposal, not a finding.

It also cannot see a confound. A metric can separate two groups perfectly while measuring
something other than what you care about, and the separation will look like success. Only ground
truth catches that, which is why the first adapter is a testbed that has some.

## What the testbed has shown so far

Three results, from running the spiking adapter against known answers:

**A measurement artifact can masquerade as a bad metric.** `min_sustained_rate` -- the quantity
the excitability class is *defined* by -- first measured a between/within ratio of only 4.6,
because a fixed current grid meant parameter jitter changed which grid point was the first
firing one, so the within-group spread was measuring the grid. Bisecting each run's own onset
and anchoring the sweep to it took the same metric to **18.6**. The loop worked: it flagged the
metric, investigation found the measurement at fault, and fixing the measurement fixed the
metric.

**A confound survives better measurement.** `rheobase` scored highest both before and after
refinement (32 then 39). It is not measuring excitability class at all -- the two published
parameter sets simply differ in threshold current for unrelated reasons. No amount of
measurement care removes this, because nothing is wrong with the measurement. Only noticing it
helps, and only ground truth makes it noticeable. **Discrimination is not relevance**, and a
ranking that leans on measured separation alone will prefer the confound.

**Refining a measurement can change what a metric means.** `mean_rate` went from 0.72 to 19.5
and `fi_slope_global` from 6.0 to 32.2 -- not because they improved, but because anchoring the
sweep to onset converted them from absolute-current metrics into relative-to-threshold ones. A
metric's score is only comparable across runs that measured it the same way, and improving a
protocol invalidates the scores collected under the old one.

A fourth, about the testbed's own limit: calling firing repetitive needs three spikes, so a run
of length T cannot observe a rate below 3/T -- 0.75 Hz at the 4 s runs used above. Class I's
defining property is that arbitrarily low rates exist, and the measured minimum of 1.8-2.0 Hz
sits uncomfortably close to that floor. Part of that number is a statement about how long anyone
was willing to run, not about the cell. The onset search reports the floor alongside the onset
for that reason.
