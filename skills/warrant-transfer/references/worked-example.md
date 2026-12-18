# Worked example: five published RAS binders, and the axis that turned out to govern

Everything below is a real run of the shipped scripts on the shipped registry. The registry holds
five characterised binders whose epitope **and** whose observed paralog-selectivity outcome are
both on record, plus our own campaign's intended epitope as the prospective case.

## The run

```
$ python3 scripts/adapters/binder_target.py \
      --registry examples/ras-selectivity-cases.json \
      --query campaign_switchI_denovo --min-pairs 2
verifier: (categorical outcome)   cases: 6

axis                    verdict                near     far     sep  pairs
assay                   does_not_govern       0.667   1.000   0.333  6/4
                        near pairs that disagree: K27_switch|K13_allosteric, K27_switch|K19_allosteric, KappDARPin_switch|K13_allosteric, KappDARPin_switch|K19_allosteric
epitope_character       does_not_govern       0.800    --      --    10/0
                        near pairs that disagree: K13_allosteric|NS1_monobody, K19_allosteric|NS1_monobody, K27_switch|K13_allosteric, K27_switch|K19_allosteric, K27_switch|NS1_monobody, KappDARPin_switch|K13_allosteric, KappDARPin_switch|K19_allosteric, KappDARPin_switch|NS1_monobody
epitope_overlap         governs               0.000   1.000   1.000  2/8
modality                does_not_govern       0.667   1.000   0.333  6/4
                        near pairs that disagree: K27_switch|K13_allosteric, K27_switch|K19_allosteric, KappDARPin_switch|K13_allosteric, KappDARPin_switch|K19_allosteric
target_family           does_not_govern       0.800    --      --    10/0
                        near pairs that disagree: K13_allosteric|NS1_monobody, K19_allosteric|NS1_monobody, K27_switch|K13_allosteric, K27_switch|K19_allosteric, K27_switch|NS1_monobody, KappDARPin_switch|K13_allosteric, KappDARPin_switch|K19_allosteric, KappDARPin_switch|NS1_monobody
target_sequence         does_not_govern       0.800    --      --    10/0
                        near pairs that disagree: K13_allosteric|NS1_monobody, K19_allosteric|NS1_monobody, K27_switch|K13_allosteric, K27_switch|K19_allosteric, K27_switch|NS1_monobody, KappDARPin_switch|K13_allosteric, KappDARPin_switch|K19_allosteric, KappDARPin_switch|NS1_monobody

transfer to campaign_switchI_denovo: extrapolated
  only 2 reference case(s) in the neighbourhood (need 3); they agree (divergence 0.000), but that few concordant references is not a licence
  neighbours: K27_switch, KappDARPin_switch
  permitted role: rank_within_tier

MISLEADING -- near cases disagree: assay, epitope_character, modality, target_family, target_sequence
```

## What it says

**Five of six axes are misleading, not merely uninformative.** Their near groups contradict
themselves. `target_sequence` and `target_family` are the sharpest case: every binder in the
registry hits the *same protein*, so both axes place all ten measured pairs at distance zero --
and 80% of those pairs disagree about selectivity.

The reason is a natural experiment nobody set up on purpose:

| binder | epitope | observed outcome |
|---|---|---|
| DARPin K27 | switch I + switch II | **pan-RAS** -- near-identical Kd on KRAS G12C/D/V and NRAS |
| Kapp 2025 DARPin | switch I + switch II | **pan-RAS**, nucleotide-independent |
| DARPins K13, K19 | alpha3 + loop 7 + alpha4 | **KRAS-selective** |
| Monobody NS1 | alpha4 + beta6 + alpha5 | HRAS ~ KRAS, **no detectable NRAS binding** |

K27 and K13/K19 have identical sequence, fold, function and PLM embedding -- they are the same
molecule as far as any target-level similarity measure can tell -- and opposite selectivity
outcomes. **Warrant is indexed by (target, epitope), not by target.**

`epitope_character` also fails, and that is a negative result worth keeping. Switch I/II and the
allosteric lobe have similar hydrophobic / charged / aromatic composition, so they land in the
near group, yet their outcomes differ. Composition is not what decides; residue identity and
location are. The one axis that was *designed* to be comparable across targets is the one that
does not work within a target, so cross-target transfer has no demonstrated basis here at all.

Only `epitope_overlap` governs: near 0.000, far 1.000, separation 1.000.

## The transfer verdict for our own epitope

Our campaign's switch-I design sits near exactly two reference binders, K27 and the Kapp DARPin,
and they agree -- both **pan-RAS**. Two concordant references is below the three-reference floor,
so the band is `extrapolated` (`rank_within_tier`), not `licensed`.

The substance survives the caveat: at switch I the selectivity verdict is *predictable from
neighbours*, and what the neighbours predict is **not selective**. That is the same conclusion
`design-objective` reaches from sequence alone, arrived at by a completely different route --
there by showing switch I is 100% identical across the paralogs, here by showing that every
characterised binder at that epitope came out pan-RAS.

## Retrospective check of the selectivity gate itself

Running `design-objective`'s reachability gate on the three published epitopes, blind to the
outcomes:

```
epitope                               HRAS        NRAS   verdict
K27 / Kapp   switch I+II          0/0         0/0        unreachable rc=3
K13, K19     a3 + L7 + a4         4/1         8/4        SELECTABLE
NS1          a4 + b6 + a5         5/1         6/3        SELECTABLE
```

(divergent / non-conservative positions per paralog; bar is >=2 divergent and >=1
non-conservative, per contrast)

Three predictions, three correct. The mechanism matches too: the K13/K19 papers attribute
selectivity to H95 contacting DARPin W35/W37, and report that H95Q or H95L -- the HRAS and NRAS
residues at that position -- abolishes K13/K19 binding while leaving K27 unaffected. That is the
exact paralog substitution the gate computes from sequence, run as a wet-lab experiment.

## A claim this exercise corrected

An earlier pass through this campaign recorded:

> Dual-paralog selectivity on the KRAS4B G-domain requires a binder whose epitope spans ~20 A or
> more. No compact surface patch achieves it.

**That is wrong, and the error was in the candidate set.** Non-conservative positions had been
pooled into an against-*both* list, `{95, 165}`, and candidate patches drawn only from
`{95, 121, 122, 165}`. Q131 -- non-conservative against NRAS, and **10.7 A** from H95 (H95 to A134
is 5.4 A) -- was never tested. The alpha3/alpha4 face around H95 is compact, and it is exactly
where the only experimentally validated KRAS-selective binders bind.

The gate still rejects a compact `95 + 131` patch, but for a different reason, and that reason is
the real finding:

```
compact      95 + 131             1/1         2/2        unreachable rc=3
compact      95 + 121,122         3/3         2/1        SELECTABLE
single       95 only              1/1         1/1        unreachable rc=3
```

Against HRAS, **H95 is the only non-conservative position anywhere in the alpha3/alpha4
neighbourhood**, so any compact patch there carries exactly one determinant and fails a
>=2-divergent bar. But K13 and K19 achieve genuine KRAS-over-HRAS selectivity on that single
determinant, and the H95Q/H95L result says so directly.

So the bar is what is wrong, not the patch. A >=20 A epitope is merely *one way* to pick up a
second non-conservative position; experiment shows a second position is not required. The
`min_divergent = 2` default was asserted, never calibrated, and the only directly relevant
experimental evidence falsifies it. Bars belong downstream of outcomes -- which is this skill's
whole argument, one level down.

## Honest limits of this registry

* **Five cases is thin.** `--min-pairs 2` is required, and it is a real weakening. Binders with
  both a mapped epitope and a measured paralog-selectivity outcome are rare.
* **Epitope ranges are element-level.** They are the secondary-structure elements named in the
  papers, mapped to canonical boundaries -- not contact maps. Per-residue contacts from 6H46,
  6H47 and the NS1 structure would be sharper, and are the right upgrade.
* **Switch I/II boundaries are approximations.** K27 and the Kapp DARPin are annotated only as
  "switch I and switch II", so both were given canonical switch I (25-40) and switch II (57-75).
* **Only one axis had anything to separate.** With every case on one target, `target_sequence`
  has no far group at all. Its `does_not_govern` verdict rests entirely on the near group
  contradicting itself -- which is sound, but it is not the same as having been tested across
  targets.
* **No numeric verifier performance.** The outcomes here are categorical. The dataset that would
  give real per-target numbers is the 3,766-binder, 15-target meta-analysis (reported per-target
  precision spanning 0.1-1.0); it has not been ingested. The single real cross-target data point
  on hand -- binder-bench's 378 assayed de novo EGFR designs, where ipTM / ipSAE / ipAE score
  **AUC 0.46-0.51** against measured binding -- is one point, and one point establishes nothing
  about transfer.
