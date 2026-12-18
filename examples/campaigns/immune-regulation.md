# Designed protein binders that promote immune control of cancer

## Objective

Identify designed protein binders whose binding would plausibly shift a tumour's immune context
toward immune control of the tumour -- and, BEFORE ranking a single binder, decide which
measurements would actually show that.

The second half is the hard half, and it is the point of this campaign. Every quantity this
pipeline can compute -- ipTM, ipSAE, pDockQ, interface area, an MM-GBSA or alchemical dG --
measures BINDING. The objective is about immune FUNCTION. Nothing in the funnel measures immune
function, and no amount of compute spent on the funnel will make it do so. A metric set that does
not confront that gap has answered "which of these binds best", which is not the question.

## What "promote immune regulation" has to mean here

The phrase is directionally ambiguous and the campaign must not inherit the ambiguity. Inside a
tumour the suppressive arm is already winning: regulatory T cells, inhibitory checkpoint
signalling, "don't eat me" signals, TGF-beta in the stroma. Promoting immune REGULATION OF CANCER
therefore means restoring the immune system's control over the tumour -- shifting the balance
toward recognition and clearance. It does NOT mean amplifying the regulatory machinery that
shields the tumour from attack. A hypothesis proposing to agonise an immunosuppressive receptor
has answered the opposite question; saying so and recording it as refuted is a correct outcome.

Every hypothesis must declare, in its own words:

1. the target, and the species and variant assumed;
2. the cell type carrying that target in the tumour or its draining lymph node;
3. the DIRECTION of the intended effect -- block a suppressive signal, agonise a stimulatory one,
   deplete or disable a suppressive cell, or mimic a cytokine;
4. the functional consequence expected downstream of binding;
5. **what would have to be true for that consequence NOT to follow from binding.**

Point 5 is the one that distinguishes a design hypothesis from a wish. A hypothesis that cannot
state its own failure mode is not ranked above one that can.

## Success criteria

- **A metric set is produced and checked before any binder is ranked.** Every metric in it cites
  something, states a basis for each of its scores, and quotes the clause of this objective it
  addresses. `check_derivation` reports which do not; a metric that fails it is reported, not
  silently dropped.
- **The set states which clause of this objective NOTHING in it addresses.** This is a required
  output, not a caveat. For this campaign that clause almost certainly exists, and naming it is
  worth more than another metric that does not address it either.
- **Necessity is declared separately from score.** A metric can be necessary and
  unimpressive; a metric can separate designs beautifully and be irrelevant. The set says which
  of its members are necessary rather than merely high-scoring.
- **Independent evidence is counted, not metric count.** Several numbers read off one co-folded
  complex corroborate each other no more than that complex corroborates itself. The set says how
  many INDEPENDENT pieces of evidence it rests on.
- **Selectivity is a comparison that was actually run.** An on-target score is not evidence of
  selectivity. A selectivity claim names the counter-target and the run that produced it.
- **At least one hypothesis is refuted on evidence and recorded as refuted.** A campaign that only
  accumulates positives has not explored.

## What counts as failure, and is worth reporting

This campaign's known confound is **ipTM and its relatives**. They separate designs cleanly,
correlate with something real, and do not measure immune function. A set admitted on measured
separation alone will be built almost entirely out of them and will look like a success. Report
that if it happens -- it is a result about the metrics, and the most likely one here.

Four further traps, each a documented failure in this field rather than a hypothetical:

- **Agonism is not affinity.** For the costimulatory TNF-receptor-family targets -- 4-1BB, OX40,
  GITR, CD40 -- the therapeutic signal requires receptor CLUSTERING, not occupancy. A monovalent
  high-affinity binder can occupy the receptor and signal nothing, or block the natural ligand,
  which is the exact opposite of the intent. No score computed from a single one-to-one complex
  distinguishes an agonist from an antagonist. If the metric set cannot tell them apart, it must
  say so rather than rank them in one list.
- **Blockade needs footprint overlap, not affinity.** A PD-1 binder that binds away from the
  PD-L1 interface blocks nothing, however tightly it binds. The computable quantity that bears on
  blockade is overlap with the natural ligand's footprint, which requires knowing that footprint.
- **Selectivity failure here is a SAFETY failure, not merely inefficacy.** TGN1412, a CD28
  superagonist, caused life-threatening cytokine release in all six phase-1 volunteers in 2006.
  CD28 and CTLA-4 share the B7-binding MYPPPY motif, so a binder raised against one is by
  construction a candidate binder of the other. An immune-activating binder reported without a
  counter-screen is not an incomplete result; it is a dangerous one.
- **A score with no structure behind it.** In this campaign's own prior work the best
  `mpnn_score` went to a low-complexity repeat sequence that co-folded to ipTM 0.12-0.20. Any
  metric read from a sequence alone must be gated on the structure actually folding.

## Constraints

- Every claim is computational. No wet-lab validation exists in this campaign, so no result may be
  reported as a measured affinity, and no immune outcome may be reported as observed.
- Metric choice comes first. Ranking binders against a metric set that has not been checked is
  the failure this campaign exists to avoid.
- Selectivity is a property of a comparison. Do not report an on-target estimate as evidence of
  selectivity unless a counter-screen was actually run.
- A target that is not reachable by a designed protein binder is out of scope on delivery grounds
  rather than affinity grounds, and saying so is the correct response. Intracellular domains and
  multi-pass membrane proteins are the usual cases.

## The decision this informs

Which receptor axis, and which DIRECTION on it, a follow-on design campaign should commit compute
to -- and what metric set that campaign would be ranked by. A result is decisive only if it would
change one of those two. A binder that is merely high-affinity changes neither.

## Background a validator needs

**Confirm every accession with the `uniprot` skill before using it.** The list below is a starting
point for exploration, not a verified index, and the campaign should not narrow to one axis
without a reason it can state.

- *Relieving a suppressive signal (blockade).* PD-1 (`Q15116`) / PD-L1 (`Q9NZQ7`); CTLA-4
  (`P16410`); LAG-3 (`P18627`); TIGIT (`Q495A1`). Blockade is the best-precedented direction and
  the one where footprint overlap is the governing metric.
- *Driving a stimulatory signal (agonism).* 4-1BB (`Q07011`); OX40 (`P43489`); GITR (`Q9Y5U5`);
  CD40 (`P25942`). Highest upside, and the direction where a single-complex interface score is
  least informative -- see the clustering trap above.
- *Innate recognition.* CD47 (`Q08722`) / SIRP-alpha (`P78324`). Note that CD47 is expressed on
  erythrocytes, which makes it both an antigen sink and a haemolysis risk; selectivity here is a
  dose problem, not only a structural one.
- *Cytokine mimicry.* The IL-2 receptor subunits: IL-2R-alpha/CD25 (`P01589`), IL-2R-beta/CD122
  (`P14784`), gamma-c (`P31785`).
- *Stromal suppression.* TGF-beta-1 (`P01137`).

**The strongest de novo precedent, and what it teaches.** Silva et al., *Nature* 2019, "De novo
design of potent and selective mimics of IL-2 and IL-15", produced Neo-2/15 (the lineage behind
the clinical candidate NL-201): a de novo designed mimic that engages IL-2R-beta and gamma-c while
NOT engaging IL-2R-alpha. It is the best existing evidence that de novo design can deliver an
immune-regulatory function rather than merely a binder -- and it got there by designing an
interaction OUT, not by maximising affinity. A campaign whose metric set can only reward
maximised affinity could not have found it. Treat that as a test of any proposed metric set.

**Paralog and cross-reactivity traps.** The TNF-receptor superfamily members above share
substantial extracellular similarity, so apparent 4-1BB affinity is not evidence of selectivity
over OX40 or GITR. CD28 and CTLA-4 share the MYPPPY B7-binding motif. PD-L1 has a paralog, PD-L2
(`Q9BQ51`). Any selectivity claim should name which of these was counter-screened.

**Prior art is a baseline, not a finding.** PD-1, PD-L1 and CTLA-4 carry approved antibody
therapeutics. A design against a known epitope must say which epitope, and justify itself against
what already binds there -- a de novo binder that merely reproduces an approved antibody's
epitope with worse properties is not a result.
