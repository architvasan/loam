---
name: verifier-provenance
description: >-
  Decide what each candidate metric is ALLOWED to decide, from the literature, before any of them
  becomes a reward or a gate. No verifier in an open scientific problem can be proven correct, so
  this asks the answerable question instead: has anyone checked it against something outside
  itself, what property did they actually compare, and does our use case fall inside what they
  checked. The trust band is computed from recorded evidence and cannot be written by the agent
  being graded; the band then fixes the metric's permitted role. Use when choosing a scoring
  function, before building a composite, and before any reinforcement signal is wired.
systems: all
---

> A part of the **choose-metrics** skill, not a skill of its own. Reach it with `read_skill('choose-metrics', 'parts/verifier-provenance/GUIDE.md')`. Read it when the question is what a metric is allowed to DECIDE, given what has ever been checked about it.

# What justifies trusting this verifier, and what may it therefore decide?

A campaign optimising a number is betting that the number tracks the thing it wants. In an open
scientific problem that bet cannot be settled: there is no oracle, so "is this metric correct?"
has no answer and the question stalls there.

A different question does have an answer, and the literature holds it:

> **Has anyone ever compared this metric with something that could have disagreed with it; what
> property did they compare; and is our use case inside the set they compared it on?**

That question separates metrics that look identical in a results table. Two interface scores can
both read 0.85 and both be widely cited, while one has been checked against experiment on cases
like ours and the other has only ever been checked against another model's output, for a
different property, on cases that exclude ours.

## The mechanism: the agent writes evidence, the script writes the verdict

This is the part that makes the skill worth more than an opinion. An agent fills in, per check:
what was compared, what it was compared against, on how many items, with what result, whether it
is peer reviewed, and two judgements stated explicitly &mdash; `property_matches_objective` and
`regime_includes_use_case`. The script computes the band from those fields.

**The agent cannot write the band.** It can only record evidence, and a band unsupported by the
evidence is refused. A verdict an optimiser could produce becomes a form an auditor can read.

A check that omits any required field is rejected outright, with the band `invalid`: a check that
does not record what was compared cannot support anything.

```bash
python3 scripts/core/provenance.py --records verifiers.json --min-n 30 \
    --require reward_or_veto:<metric>
```

Exit `0` if every `--require` holds, `3` if one fails, `2` on bad input.

## Gathering the evidence

Use the `fetch-literature` skill for retrieval (PubMed E-utilities and Europe PMC over plain
HTTP). Search for the metric's **validation**, not for the metric &mdash; papers that use a score
vastly outnumber papers that check one, and citation count measures popularity, not scrutiny.
Terms that find checks: `benchmark`, `validation`, `retrospective`, `correlation with
experiment`, `prospective`, `held-out`, and the name of whatever external reference the field
uses as truth.

Record every check you find, including the ones that disagree. A record holding only supportive
checks is the failure this skill exists to prevent.

## The two questions that decide most cases

Both are supplied by you per check, because only you can read what a paper actually did. They are
where nearly all the judgement lives, and getting them wrong is how a composite gets built on sand.

**`property_matches_objective`** &mdash; did the check compare the metric with the property the
objective is about, or with a different property that correlates with it? This is the most common
and most expensive confusion. A score validated against *structural agreement with a known answer*
is not thereby validated against *whether the thing works*. Optimising it optimises what was
checked.

**`regime_includes_use_case`** &mdash; were the items checked like ours? A metric can be
excellently validated and still inapplicable, because our inputs lie outside the distribution it
was validated on. A high score on an out-of-regime metric is not a weak signal; it is an
unquantified one.

## Independence, and what does not count as a check

`against` must be one of:

| value | meaning |
|---|---|
| `experiment` | compared with a physical measurement |
| `orthogonal_computation` | compared with a method whose failure modes are unrelated |
| `same_family_model` | compared with another model of the same kind &mdash; **circular** |
| `none` | no external comparison |

The last two cannot corroborate anything. Two models trained on the same distribution share their
blind spots, so their agreement is not evidence; it is a measurement of their common ancestry.

## The bands, and what each permits

| band | what it takes | permitted role |
|---|---|---|
| `corroborated` | an independent check, on the objective's own property, inside our regime, peer reviewed, above the sample-size floor | **reward or veto** |
| `corroborated_elsewhere` | real checks, but a different property or a different regime | rank within a tier; **never a reward** |
| `contested` | independent checks disagree, or the only in-regime checks report near-chance | tiebreak only |
| `unchecked` | never compared with anything that could disagree | report only |
| `refuted_here` | peer-reviewed near-chance result on this exact use case | excluded |

The script judges magnitude itself where it can (`auc` below 0.60, `spearman` or `pearson` below
0.30, `r2` below 0.10 are near chance), so a coin flip cannot be recorded as a validation. For any
other statistic, state `near_chance` explicitly.

`refuted_here` requires peer review, deliberately. An unreviewed adverse result on our exact use
case is a serious warning and lands as `contested`; it is not permitted to kill a metric alone.

## Reading the output

The field that matters is **`may_be_a_reward`**. When it comes back empty, the honest conclusion is
that no reinforcement signal can be built from this set yet &mdash; not that the threshold is too
strict. Optimising an unwarranted metric does not give a weaker result than optimising a warranted
one; it gives a confident number attached to an unknown quantity.

Three responses to an empty list, all legitimate:

- **Find the check.** The metric may have been validated in work the search missed. Searching for
  the validation is cheap compared with a round of compute.
- **Commission the check.** A small prospective comparison against an independent reference turns
  `unchecked` into evidence, and is usually the cheapest experiment available.
- **Proceed without a reward, and say so.** Rank with `rank_within_tier` metrics, gate with the
  checks that need no verifier at all (reachability, replicate discrimination), and report the
  result as a ranking rather than an optimisation. This is the honest default.

## Keep it out of the agent's reach

Assess the verifier set **at registration, before any design exists**, and record the result as
campaign state written by orchestrator code. An agent that can choose its own verifiers after
seeing its scores will choose the ones it already satisfies, and an agent that can choose its own
citations will choose the favourable ones. The provenance record is part of the fixed kernel, not
part of the round.

## What this does not do

It does not tell you whether a metric is correct. Nothing can. It tells you whether anyone has
looked, what they found, and whether they were looking at your case &mdash; and it stops a metric
nobody has checked from silently becoming the thing a campaign maximises.

It also cannot detect a verifier and a policy that are wrong in the same direction. Where no
external check exists at all, periodic human inspection of the actual artifacts is the only
remaining anchor, and it should be scheduled rather than hoped for.

## References

- `references/worked-example.md` &mdash; six interface metrics from a real campaign assessed
  against the literature, with every citation, and the finding that none of them was warranted as
  the reward the campaign was about to build.
- `examples/binder-interface-metrics.json` &mdash; those records, runnable as written.
- `examples/warranted-control.json` &mdash; a metric that does clear the bar, so the gate can be
  seen to pass as well as fail.

## Warrant is indexed by the case, not by the metric

A check may list `regime_cases` -- the cases it actually covered -- and a verifier may name its
`use_case`. Where both are present, `regime_includes_use_case` is **computed** from them and the
listed cases supersede the boolean entirely. Where they are absent the boolean still stands, but
it is reported under `asserted_coverage` and the band is **capped below `corroborated`**: a
self-asserted regime match may not promote a metric to the band that permits a reward.

This was the one field an agent being graded could simply assert, and asserting it also smuggled
in a false assumption -- that warrant is a property of the metric. It is not. The campaign's own
records make the point: ipTM and ipSAE have a careful, pre-registered validation against 378
assayed de novo **EGFR** binders, and our use case is a **KRAS switch-I** design. Scoping those
checks to the cases they covered is the difference between a warrant and a resemblance.

A check that measured the right property and came back at or near chance **outside** our cases
does not vanish when coverage is scoped: it holds the band at `contested`. A metric that failed
where it was tested is not "checked beautifully, just not here."

Whether another case is near enough to carry the warrant is a separate question, and this skill
does not answer it. **`warrant-transfer`** does: it asks which axis of similarity -- if any --
actually predicts whether the verifier works, and caps the role accordingly. The two caps
compose, and **the stricter wins**.
