---
name: design-objective
description: >-
  Decide whether a campaign's objective can be reached and whether its ranking metrics actually
  discriminate, BEFORE spending compute on it. Two field-agnostic checks: (1) is the objective's
  contrastive claim arithmetically reachable, i.e. do the subject and every counter-item differ
  at all at the positions design can touch; (2) does each ranking metric vary more across designs
  than across replicates of the same design, or is the ranking ordering noise. Use when an
  objective is declared, at the end of the first round that produces numbers, and before any
  metric becomes a reward or a training signal. Works in any field: the core knows no domain,
  and a thin adapter supplies the vocabulary.
systems: all
---

> A part of the **choose-metrics** skill, not a skill of its own. Reach it with `read_skill('choose-metrics', 'parts/design-objective/GUIDE.md')`. Read it when the question is whether a hypothesis is answerable at all, or whether a metric separates anything.

# Can this objective be reached, and can your numbers see it?

Two failures end campaigns quietly, and both are cheap to detect and expensive to discover late.
Neither check needs a GPU; both are seconds to minutes.

**The objective was unreachable from the start.** A campaign declares a *contrastive* claim: this
subject should come out better than those contrasts -- this target over its paralogs, this
catalyst over the incumbent, this configuration over the baseline. Design acts on a *handle*: the
positions it is allowed to touch. If subject and contrasts are identical at every handle position,
the claim cannot be satisfied by anything the campaign can produce. Not "probably fails" -- cannot
succeed. Rounds spent there cannot fail informatively; they can only re-confirm the impossibility.

**The ranking metric cannot see the axis being ranked.** A number can look healthy in absolute
terms while varying less across the axis you care about than it varies between two seeds of the
same design. The ranking is then confident and meaningless, and everything downstream -- the
tournament, the steering score, any reward -- inherits it.

## Layout: a field-agnostic core, a thin adapter per field

```
scripts/core/reachability.py        # knows no domain. Tokens, positions, equivalence groups.
scripts/core/discrimination.py      # knows no domain. Numbers, designs, replicates.
scripts/adapters/protein_sequence.py  # proteins: UniProt resolver, amino-acid groups, FASTA audit
examples/                           # runnable inputs: one protein set, one catalyst set
```

**A new field needs a new adapter, never a new core.** An adapter supplies exactly three things:
a resolver (name -> tokens), the equivalence groups (which differences this field calls cosmetic),
and an input-integrity audit (the substitutions that are cheap to make and fatal to miss in *this*
field's files). `protein_sequence.py` is ~200 lines and is the template. Until you have one, call
the core directly -- it is a complete tool on its own.

## 1. Is the objective reachable?

Run when the objective is declared, before generation.

```bash
# any field
python3 scripts/core/reachability.py --items items.json \
    --subject candidate --contrast incumbent,baseline \
    --handle 4,9,11-14 --equivalence groups.json

# proteins (adds the UniProt resolver and the FASTA audit)
python3 scripts/adapters/protein_sequence.py \
    --target <TARGET_ACC> --counter <ACC>,<ACC> --epitope 91,94,95 \
    --target-canonical <TARGET_ACC> --seqs cached.json
```

`items.json` is `{name: tokens}`, where tokens are a string (one per character) or a **list of
strings**, so a field whose tokens are words -- `"Pd"`, `"400C"`, `"v2"` -- is first class.
`groups.json` is a list of lists of interchangeable tokens. Supplying no equivalence file makes
every difference count, which is the right strict default for a field that has not decided yet.

Exit `0` reachable, `3` unreachable, `4` input rejected, `2` bad input.

The bar it enforces, adjustable with `--min-divergent` / `--min-substantive`: **at least 2
divergent handle positions, at least 1 of them substantive.** One cosmetic swap does not carry a
claim, and a campaign that stakes a round on one is staking it on nothing.

### The bar is applied against each contrast alone, not pooled

This is the part that catches real campaigns. The claim is "better than *all* of them", so it has
to be reachable against each contrast taken alone. Pooled totals are what hides the failure: one
handle position differs only from contrast A, another only from contrast B, the pooled count
reads 2 divergent and passes -- while neither contrast can actually be told apart. The report
gives `per_contrast` and `unreachable_against`; believe those, and quote the pooled numbers only
as description. In the worked example this rule converts a passing patch into a hard constraint
on binder size.

### What the audit refuses, and why an adapter needs one

The agent being scored usually chooses the input files, and a file choice is indistinguishable
from carelessness. Pass the `--*-canonical` flags; the protein adapter then refuses two
substitutions that silently manufacture divergence, both reproduced live against an unguarded
version of this gate:

- a **structure construct mutation** counted as real divergence. Crystal constructs carry
  engineering mutations; score one against canonical contrasts and that mutation reads as a
  substantive divergent position invented from nothing.
- an **indel-bearing contrast**. One inserted token frameshifts every downstream position and
  invents divergence wholesale, including at handle positions. Length mismatch against canonical
  is fatal here, not a warning.

Both the gate and its audit read through one resolver, so a complete `--seqs` cache runs the whole
check with no network -- which is what makes the guard testable rather than merely asserted.

### Two rules the gate cannot enforce for you

- **A state- or mutant-selectivity claim needs the mutated position inside the handle.** Pass
  `--state-selectivity-residue`. A difference elsewhere cannot be discriminated by a handle that
  does not touch it.
- **The declared handle must be the handle design actually used.** If it is a free-text string at
  registration, nothing ties it to what a design contacts: a campaign can declare the divergent
  surface, pass this gate honestly, and design somewhere else. Record handle *positions* at
  registration and verify contacts against that same list.

## 2. Does the metric discriminate, or is it reporting its own noise?

Run at the end of the first round that produces numbers, and again before any metric is used as a
reward.

```bash
python3 scripts/core/discrimination.py --rows metrics.jsonl \
    --design-key design --replicate-key seed --primary <metric> --min-ratio 2.0
```

Each row is one measurement: `{"design": id, "seed": label, "<metric>": value}`. Rows sharing a
design id are replicates of one design. Exit `0` if every `--primary` metric clears `--min-ratio`,
else `3`.

Per metric it reports `between_sd` (spread of per-design means -- the signal), `within_sd` (pooled
replicate spread -- the noise floor), their `ratio`, an `icc`, and `snr_top` (the leader's margin
over the runner-up in noise units).

**Set `--replicate-key` to the axis you intend to rank on, and run it once per axis.** This is the
whole technique, and it is where the judgement lives. The same metric can discriminate one axis
and be pure noise on another, so "does metric X work" has no answer until the axis is named. A
metric that separates *designs* beautifully may be flat across *targets* -- and if your claim is
about targets, the first result is irrelevant and the second is fatal.

Read `icc` as the share of variance that is real: `0.0` means every bit of the observed spread is
replicate noise. Treat `snr_top` under ~1 as "the winner is not distinguishable from the
runner-up" no matter how large the absolute values look.

**A `NO REPLICATES` verdict is a finding, not a gap to paper over.** If nothing was run twice, the
noise floor is unmeasured and no ranking on that metric is defensible yet. Re-run one design under
a second seed; it is the cheapest experiment in the campaign.

## What to do with a failure

Both checks fail *before* the expensive step, so a failure is a saving, not a setback. Report it
as a result:

- **unreachable objective** -> move the handle onto positions that differ, widen it, or drop the
  claim and say plainly what the design is instead. All three are honest; silence is not.
- **non-discriminating metric** -> do not rank on it, and do not train against it. Find a quantity
  that varies across the axis you care about, or measure a different axis. More designs do not fix
  a metric that cannot see the axis; they produce a longer meaningless ranking.
- Record either as a lesson, so later rounds and later campaigns inherit it.

A metric that fails check 2 must never become a reward. Optimising a noise metric does not produce
a mediocre result -- it produces a policy that has learned to exploit the measurement, with a
confident number attached.

## References

- `references/worked-example.md` -- a real campaign where both checks fail, with every number,
  including the one-command verdict that would have ended it four rounds early and the structural
  constraint the per-contrast rule exposes.
- `examples/` -- inputs for both checks in two unrelated fields, runnable offline as written.

## The bars are knobs, not laws

`--min-divergent` and `--min-non-conservative` set how much divergence an epitope must carry
before the objective is called reachable. Their defaults (2 and 1) were **asserted, not
calibrated**, and on the one case where published outcomes can check them they are too strict:
DARPins K13 and K19 achieve real KRAS-over-HRAS selectivity on a single non-conservative
determinant (H95), which a 2-divergent bar rejects by construction. See
`references/worked-example.md`.

Calibrate the bars against recorded outcomes before trusting them, and never raise one after
seeing a result you did not like. `warrant-transfer` is the skill for deciding whether evidence
gathered on other cases reaches the case in front of you.
