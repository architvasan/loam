---
name: warrant-transfer
description: >-
  Decide whether a verifier validated somewhere else may be trusted on THIS case, and first
  decide which kind of similarity -- if any -- actually predicts that. A metric that ranks
  binders well on one target routinely fails on the next, and resemblance between targets does
  not license transfer by itself. This asks the prior question from recorded outcomes: group
  reference cases by distance along each candidate axis and check whether near cases AGREE about
  the verifier while far cases DIFFER. An axis earns the right to license transfer only if both
  hold. Use before reusing a metric on a new target, epitope, modality or assay, and before any
  per-case reward is assumed to generalise.
systems: all
---

> A part of the **choose-metrics** skill, not a skill of its own. Reach it with `read_skill('choose-metrics', 'parts/warrant-transfer/GUIDE.md')`. Read it when the question is whether a verifier's warrant reaches the case in front of you, or only the cases it was established on.

# Does this verifier's warrant reach this case, and what kind of similarity decides?

`verifier-provenance` asks whether a metric was ever checked against anything outside itself.
This skill asks the question that comes immediately after, and that the first one cannot answer:
**the check happened somewhere else -- does it reach here?**

The standard move is to assume it does, because the new case looks similar. The assumption is
usually invisible, because "similar" is never written down as a claim that could be wrong.

## Why similarity is the wrong question first

Similarity is not one thing. Two cases can be near-identical on every axis you thought to
measure and still disagree about whether a verifier works. When that happens, no amount of
similarity licenses transfer, and the only honest output is *re-check it here*.

So the question is not "how similar is this case?" but:

> **Which axis of similarity, if any, actually predicts whether this verifier works?**

That one has an answer in recorded outcomes. An axis earns the right to license transfer only
when both clauses hold:

* cases **near** each other on it **agree** about the verifier, and
* cases **far** apart on it **disagree** -- the axis actually separates.

The second clause is the one that gets skipped. An axis on which every case agrees regardless of
distance has explained nothing: it is *uninformative*, not predictive, and treating it as
predictive is how one validation gets a verifier trusted everywhere. An axis whose near
neighbours disagree is worse than useless -- it is *misleading*, because it is precisely the axis
a human would have eyeballed and accepted.

This is the same between-group / within-group test as `design-objective`'s discrimination gate,
pointed at a different quantity. There the measurement is a design's score and the axis is what
we hoped would separate designs. Here the measurement is the **verifier's performance** and the
axis is what we hoped would separate cases. A verifier whose performance separates along no axis
is the exact analogue of a metric that cannot tell two designs apart.

## Structure

A field-agnostic core, and a thin adapter per field. **A new field needs a new adapter, never a
new core.**

```
scripts/core/transfer.py              the between/near-group judgement. Knows no field.
scripts/adapters/binder_target.py     computes the axes for binder design and verification.
examples/ras-selectivity-cases.json   five published RAS binders + our own prospective case.
examples/governing-axis-control.json  synthetic positive control, so a passing gate is visible.
references/worked-example.md          the RAS run, the three retrospective predictions, and the
                                      claim this skill corrected.
```

The core takes, per candidate axis, a distance between every pair of cases. It does not compute
them: what "distance" means is field knowledge, and the core has none.

A missing pair is **unknown**, not far. Unknown pairs are excluded from the counts rather than
quietly filling the near group with everything, because an adapter that guesses distances it
cannot measure is the easiest way to manufacture a governing axis.

## Bands, and what each permits

| band | meaning | permitted role |
|---|---|---|
| `licensed` | enough reference cases near on every governing axis, and they agree | `reward_or_veto` |
| `extrapolated` | neighbours agree but there are too few to count as a licence | `rank_within_tier` |
| `contested_neighbourhood` | the nearest reference cases disagree with each other | `tiebreak_only` |
| `no_reference` | nothing is near this case on every governing axis | `report_only` |
| `no_governing_axis` | no axis separates verifier performance at all | `report_only` |

The role composes with `verifier-provenance`'s: **the stricter of the two caps wins.** A metric
that is `corroborated` in the literature but `no_governing_axis` here is still `report_only`,
because the corroboration was for a case we cannot show this one resembles in any way that
matters.

## Running it

```bash
# Which axis governs, and may the warrant reach our own epitope?
python3 scripts/adapters/binder_target.py \
    --registry examples/ras-selectivity-cases.json \
    --query campaign_switchI_denovo --min-pairs 2

# The core directly, on numeric verifier performance.
python3 scripts/core/transfer.py --cases examples/governing-axis-control.json \
    --verifier demo_auc --query q
```

`--min-pairs 2` is needed on the RAS registry because five cases is genuinely thin, and that is
worth saying out loud rather than hiding behind a default: published binders with **both** a
mapped epitope and a measured paralog-selectivity outcome are rare. Lower the floor knowingly,
or raise the case count. Do not raise a threshold until a result appears.

Exit `0` only if some axis governs and transfer to `--query` is `licensed`; `3` otherwise; `2` on
bad input.

## The axes the binder adapter computes

| axis | distance | note |
|---|---|---|
| `target_sequence` | 1 − fractional identity | alignment-free on purpose; length difference is charged as mismatch, so an unaligned pair cannot score as identical |
| `target_family` | same annotated family or not | the coarse "it's another kinase" move |
| `epitope_overlap` | Jaccard distance between epitope residue sets | **within one target only** — residue numbering does not carry across proteins |
| `epitope_character` | distance over hydrophobic / charged / aromatic fraction and mean residue volume | the only epitope-level axis comparable *across* targets |
| `modality` | same binder class or not | DARPin, monobody, antibody, de novo miniprotein |
| `assay` | same measurement regime or not | checked against a co-crystal ≠ checked against SPR affinity |

`epitope_overlap` exists because it catches the failure the skill was built for. Two binders
against the **same protein** sit at distance zero on every target-level axis and can still
disagree completely about a selectivity verifier, because they engage different surfaces. Any
axis set without an epitope term calls those two cases interchangeable and is wrong.

## Adding a field

Write an adapter with three parts and leave the core alone:

1. **Distances.** For each candidate axis, a distance per pair of cases — and the discipline to
   omit a pair you cannot measure rather than guess it.
2. **Near thresholds.** Per axis, the distance below which a practitioner would say "same
   situation" without hesitating. That is the assumption under test, so set these *generously*
   and *before* running: a generous threshold makes `does_not_govern` harder to dodge, and a
   threshold set after seeing the output is not evidence.
3. **Field terms.** Rename the core's generic output into the field's language so the report
   reads like the domain, not like the framework.

## What this does not do

It cannot tell you a verifier is correct — nothing can. It tells you whether the evidence you
have reaches the case you are about to use it on. A `licensed` band means the nearest reference
cases agree, not that they are right.

It also cannot find an axis nobody proposed. If every candidate axis comes back
`does_not_govern`, the registry may be missing the axis that matters — which is a prompt to go
looking, not a licence to use the least-bad one.
