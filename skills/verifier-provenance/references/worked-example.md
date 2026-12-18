# Worked example: six metrics, and not one of them warranted the reward

A five-round de-novo binder campaign ranked designs on folding-model interface confidence and was
about to turn that ranking into a training signal. The objective, in the campaign's own terms, was
**a binder that actually binds, selectively**, where the designs are de novo mini-binders of
40&ndash;150 residues forming complexes that do not occur in nature.

Running the literature assessment on its six metrics before wiring anything:

| metric | band | permitted role |
|---|---|---|
| ipTM | `contested` | tiebreak only |
| ipSAE | `contested` | tiebreak only |
| pDockQ | `corroborated_elsewhere` | rank within a tier |
| pLDDT | `unchecked` | report only |
| mpnn_score | `unchecked` | report only |
| MM-GBSA &Delta;G | `unchecked` | report only |

**`may_be_a_reward: []`.** Every record and citation is in
`examples/binder-interface-metrics.json`; every band is computed from those fields.

## The finding that matters: validated, but for a different question

The interface scores are not unvalidated. They are *well* validated &mdash; against **DockQ**,
which measures structural agreement with an already-solved complex. On mixed benchmarks ipSAE
reaches &rho;=0.88 with DockQ and ipTM &rho;=0.68
([Pinc, Protein Science](https://onlinelibrary.wiley.com/doi/10.1002/pro.70760);
[viral nanobody benchmark](https://pmc.ncbi.nlm.nih.gov/articles/PMC13799291/)).

The campaign's objective is not structural agreement with a solved complex. There is no solved
complex &mdash; that is what *de novo* means. The objective is whether the thing binds.

Those are different properties, and the substitution is where the whole ranking was resting. When
someone did check these metrics against binding on designed binders, a pre-registered benchmark of
**378 experimentally assayed de novo EGFR designs** reported **AUC 0.46&ndash;0.51** for interface
PAE, ipTM and ipSAE, and no correlation with measured affinity at n=44
([binder-bench](https://github.com/ninaphatak/binder-bench)). AUC 0.5 is a coin flip.

That benchmark is not peer reviewed, which is why these land at `contested` rather than
`refuted_here` &mdash; and why the band is worth computing rather than eyeballing. A
[meta-analysis of 3,766 experimentally characterised binders across 15
targets](https://www.biorxiv.org/content/10.1101/2025.08.14.670059) reaches a different conclusion,
finding ipSAE outperforms ipAE and ipTM as a success predictor. Both are preprint-level and they
disagree. `contested` is the honest reading of that, and a metric whose evidence is contested can
break a tie but cannot be a reward.

## It agrees with what we measured independently

Two results from the campaign's own data, obtained before any of this literature was read:

- ipTM was **flat to within 0.005 across four targets** for one design while varying **0.081
  between designs** &mdash; `icc = 0.0` on the selectivity axis, i.e. all of the observed spread on
  that axis was replicate noise.
- An EGFR RFdiffusion study independently reports [all 11 tested binders scoring between 0.90 and
  0.94](https://www.researchsquare.com/article/rs-11712832/v1) &mdash; useful as a binary
  indicator, useless as a ranking.

The literature and the local measurement reached the same place by different routes. That
convergence is the strongest evidence available when no oracle exists.

## The part that was most uncomfortable

MM-GBSA &Delta;G was the metric proposed as this programme's **held-out physics anchor** &mdash; the
exogenous reference the policy would never optimise against, whose divergence from the reward
would be the signal that reward hacking had begun.

A literature search on 2026-12-18 located **no protein&ndash;protein rank-correlation benchmark for
it at all**. The published retrospective evidence is protein&ndash;*ligand*: PDBbind-scale Pearson
around 0.58, with per-family values ranging from 0 to 0.9, and results sensitive enough to receptor
conformation and protonation state to flip a retrospective conclusion.

So the anchor was less checked, in our regime, than the metrics it was meant to check. Had that
gone in unexamined, the hacking detector would itself have been the least warranted component in
the system &mdash; and a divergence between reward and anchor would have been uninterpretable,
because neither side was known to track anything.

## Two metrics that fail for a simpler reason

- **pLDDT** is a per-residue confidence score for a *single chain*. It says nothing about an
  interface. In a composite it mostly imports the target's own foldedness, which is identical
  across every design and therefore contributes a constant.
- **mpnn_score** is an inverse-folding likelihood of a sequence given a backbone. In this campaign
  the best-scoring sequence was a low-complexity EAL-like repeat that folded to ipTM 0.12&ndash;0.20.
  It is maximised by degenerate sequences, which is the same shape of failure a codon-adaptation
  score has when pushed to its maximum.

Neither has an external check recorded against binding. Both were in the ranking.

## What was done about it

Not "lower the bar". The three legitimate responses, from the skill's own guidance:

1. **Rank, do not optimise.** pDockQ may order designs inside a tier it did not gate. No
   reinforcement signal is built.
2. **The checks that need no verifier still work.** Reachability and replicate discrimination make
   no assumption that any metric is correct, which is why they were built first and why they are
   the only gates currently running.
3. **Commission the missing check.** A small prospective comparison of a shortlist against an
   independent reference would move one metric out of `unchecked`, and is cheaper than a round of
   generation.

## How to re-run it

```bash
python3 scripts/core/provenance.py --records examples/binder-interface-metrics.json --min-n 30
```

Add a check to the records when a new paper appears, and the band recomputes. The record is meant
to be amended as the literature moves, which is also why the evidence is stored rather than the
conclusion.
