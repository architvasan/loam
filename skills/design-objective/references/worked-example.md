# Worked example: both checks fail on a real campaign

A five-round de-novo binder campaign against KRAS G12D. The goal was a binder that occludes the
RAF1 effector interface and is selective over the HRAS and NRAS paralogs. Every number below is
from that campaign's own round records and attested claims, or recomputed here from public data
(UniProt P01116-2 / P01112 / P01111; PDB 6XI7 at 1.95 A).

## Check 1 fails: the selectivity objective was unreachable before round 1

The campaign designed against switch I (residues 25-40), the dominant part of the RAF1 interface.

- Switch I (25-40) is **100% identical** in KRAS4B, HRAS and NRAS.
- The whole range **21-56 is identical**.
- The full RAF1-contact epitope is 27 residues; **26 are identical** across all three. The sole
  divergent position is **153 (D in KRAS4B, E in both paralogs)** -- a conservative swap, and it
  disappears entirely under the other KRAS isoform's numbering.
- The oncogenic residue **G12 is not contacted by that epitope at all** (nearest epitope residue
  9.2 A), so the objective's *mutant*-selectivity half was equally unreachable.

The gate returns `UNREACHABLE` on both the switch-I epitope (0 divergent positions) and the full
27-residue epitope (1 divergent, 0 non-conservative). **Cost to run: one alignment. Cost not to
run: five rounds.**

The campaign's reasoner did eventually state this in plain language -- correctly and unprompted,
in round 1 -- but by then the generation had already happened, and it happened again in rounds
2-5. The point of a gate is that it fires *before* the spend, not that someone notices afterwards.

### Where selectivity actually lives on this target

The whole G-domain (1-166) has only **17** positions differing from HRAS/NRAS, and most are
conservative. Per paralog, the non-conservative ones are:

| | non-conservatively divergent positions |
|---|---|
| vs HRAS (P01112) | 95, 121, 122, 165 |
| vs NRAS (P01111) | 91, 94, 95, 131, 165, 166 |
| **vs both** | **95, 165** |

KRAS H95 / HRAS Q95 / NRAS L95 is the switch-II-pocket residue the clinical KRAS inhibitors
exploit, and the gate surfaces it from sequence alone with no prior knowledge. KRAS K165 /
HRAS Q165 / NRAS Q165 sits in the last ordered turn of helix a5, immediately before the
hypervariable region.

Geometry (6XI7): H95 is **16.4 A** from the nearest switch-I residue and **57% relative solvent
accessible**, in an exposed patch with T87/E91/H94 (32/52/37%). So potency and selectivity sit at
different places on this protein but within reach of one binder -- and the campaign's own
constraints already mandated 65-150 aa binders while the rounds designed 40-90 aa.

### The per-contrast rule changes the answer: one determinant, not two

Pooling divergence across counter-targets hides the decisive constraint. Checked against each
paralog *alone*, with the bar at >=2 divergent and >=1 non-conservative:

| candidate patch | vs HRAS | vs NRAS | verdict |
|---|---|---|---|
| 95 alone | 1 / 1 | 1 / 1 | unreachable (bar is 2 divergent) |
| 91, 94, 95 | **1 / 1** | 3 / 3 | unreachable against HRAS |
| 121, 122 | 2 / 2 | **1 / 0** | unreachable against NRAS |
| 95, 121, 122 | 3 / 3 | 2 / 1 | reachable |
| 95, 165 | 2 / 2 | 2 / 2 | reachable |

Only two patches clear it, and the structure says what they cost. Minimum heavy-atom distances in
6XI7 chain A: **95-121 = 20.0 A, 95-122 = 22.5 A, 95-165 = 21.9 A** (121-122 are sequential
neighbours at 1.33 A). Both of the clearing patches are therefore spread rather than compact,
which constrains binder *size and interface geometry* -- derived from one alignment and one
structure, and available before a single design is generated. The campaign instead designed 40-90
aa binders against a 100%-identical epitope for five rounds.

#### CORRECTED: the ~20 A claim, and the bar behind it

An earlier pass of this analysis concluded from the table above:

> ~~Dual-paralog selectivity on the KRAS4B G-domain requires a binder whose epitope spans
> ~20 A or more. No compact surface patch achieves it.~~

**That is wrong twice over, and the retrospective check against published binders is what
caught it.**

First, the candidate set was incomplete. Patches had been drawn only from `{95, 121, 122, 165}`,
the positions non-conservative against *both* paralogs pooled. Q131 -- non-conservative against
NRAS, and **10.7 A** from H95, with H95 to A134 only **5.4 A** -- was never tested. The
alpha3/alpha4 face around H95 is compact, and it is exactly where the only experimentally
validated KRAS-selective binders (DARPins K13 and K19, PDB 6H46/6H47) actually bind.

Second, and more seriously, the bar itself is unjustified. A compact `95 + 131` patch scores
1/1 against HRAS and so still fails `min_divergent = 2`. But against HRAS, **H95 is the only
non-conservative position anywhere in that neighbourhood** -- so any compact epitope there
carries exactly one determinant, and the bar rejects it by construction. K13 and K19 achieve
genuine KRAS-over-HRAS selectivity on that single determinant, and the published H95Q / H95L
mutants, which abolish K13/K19 binding while leaving pan-RAS K27 untouched, say so directly.

So the defensible statement is the narrower one:

> **Selectivity on the KRAS4B G-domain rests on H95.** A ~20 A epitope is one way to pick up a
> second non-conservative position and clear a 2-divergent bar; experiment shows a second
> position is not required. `min_divergent = 2` was asserted, never calibrated, and the only
> directly relevant experimental evidence falsifies it.

Treat `--min-divergent` as a knob to calibrate against known outcomes, not a law. The
`warrant-transfer` skill exists because bars and verifiers belong downstream of recorded
outcomes; see its `references/worked-example.md` for the three-for-three retrospective run
that forced this correction.

A note on a correction this check forced: an earlier pass of this analysis recorded H95 as the
*only* position non-conservatively divergent against both paralogs. K165 is the second. The
pooled view had made 165 look like one more conservative C-terminal difference.

Two things this example teaches beyond the gate itself:

- **The design input must contain every residue the objective references.** Rounds 1-2 generated
  backbones against a **1-90 crop**, which excludes residue 95, then scored at 1-166, which
  includes it. A generator cannot aim at a contact it cannot see, however well the scorer sees it
  afterwards.
- **"Off-target contact" is a judgement, and it can be exactly backwards.** A round-3 report
  flagged contacts at H95 as off-target. H95 was the single most selectivity-bearing residue in
  the dataset. Before penalising a contact, check whether it is the one contact that could carry
  the claim.

## Check 2 fails: the ranking metric could not see the axis being ranked

One binder, folded against all four targets, interface confidence (ipTM):

| design | G12D | WT | HRAS | NRAS |
|---|---|---|---|---|
| rep7_s4 | 0.8065 | 0.8020 | 0.8012 | 0.8039 |
| rep1_s2 | 0.7095 | 0.7283 | 0.7286 | 0.7216 |

Absolute values look excellent -- 0.80 reads as a confident interface. Run both axes:

**Axis = design** (`--design-key design --replicate-key target`):
`between_sd 0.0576, within_sd 0.0065, ratio 8.81, icc 0.987, snr_top 12.45` -> **discriminates.**
ipTM genuinely separates these two binders.

**Axis = target** -- the selectivity axis, the one the campaign claimed:
`between_sd 0.0033, within_sd 0.0580, ratio 0.057, icc 0.0, snr_top 0.0` -> **NOISE**, exit 3.
The reported "best target" is wild-type KRAS, which is meaningless.

Same metric, same eight numbers, opposite verdicts. **Which axis you name is the whole question.**
Had this been run at the end of round 1, it would have returned exit 3 on the campaign's central
claim in under a second.

A deeper reading, worth internalising: because the epitope is identical across all four targets,
those four folds are effectively a **four-fold replicate of one complex**. The 0.005 range is not
"ipTM is a weak selectivity metric" -- it is the measurement's noise floor, and *no* metric
computed on those inputs could have done better. Check 1 and check 2 were failing for the same
underlying reason, which is why both belong at the start.

## The trap that makes this worth automating

Selecting a metric by its absolute value is the error. 0.80 "high confidence" and 0.005 of spread
across the axis of interest are perfectly consistent, and the first number is the one that gets
reported. The campaign also ranked hypotheses on an Elo in the range 1152-1184 over 144 matches
-- its own reasoner called it noise -- produced by a judge with a measured **2.65:1 position
bias** (228 wins for the first-shown option versus 86). Swapping pair order fixes that
deterministically; no training required.

## Integrity notes found while assembling this

These are included because they are the normal condition of campaign records, not an unusual
lapse, and anything that consumes those records has to expect them:

- The epitope is reported as `EXACT (28/28)` in a round-1 claim that **enumerates 27 residues**.
  Round 3 caught the discrepancy independently; it was never resolved.
- The HRAS value appears as **0.8012** in the run report and **0.8005** in the `checked:` field of
  the claim that cites that very report. The verification field disagrees with its own source,
  which is a reason not to treat `checked:` as trustworthy on its own.
- The campaign read rules from a **different campaign's** rules directory, and its registration
  tool lived in that other campaign's tools directory, carrying that campaign's stale target
  vocabulary.
- The epitope's 27 residues are not one surface: 23 are effector-lobe, **4 (149, 153, 157, 161)
  are C-lobe** and -- measured on 6XI7, whose chain B spans 56-325, i.e. RBD *plus* CRD -- are
  contacted by CRD, not RBD. The sole divergent position (153) sits in that C-lobe patch. An
  occlusion metric built on all 27 therefore pays 15% of its credit for a surface that cannot
  displace RBD, and the gate's only divergent position points away from the function.
