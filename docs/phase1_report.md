# PAHS-LumbarAI Phase 1 report (D1–D7)

15 December 2026. Public data only (RSNA LumbarDISC, SPIDER); no PAHS data used. All runs on free Kaggle GPUs/CPUs. Every run wrote `run_info.json` with its config, seed, commit and split-manifest hash. The commits are listed under each deliverable.

**Summary.** All seven deliverables are done and their checks pass. Baseline numbers reproduce exactly. The nnU-Net localizer meets its Dice targets within the agreed tolerance and does not trigger the SPINEPS-style fallback, though L1–L2 clears the 0.85 boundary threshold by only 0.006. The localizer places crop centres a median 4–5 mm from the RSNA coordinates. In blinded QC it fails more often than the reference crops (5.8% vs 2.3% of stacks), mostly through level miscounting in a few studies. All three crop sets exist for train, validation and test. Stage 2 can start.

## D1 Split and data manifest

Done when: split matches the baseline's 1,383 / 296 / 296 patient IDs exactly and the leakage assertion passes.

- Seed-42 70/15/15 split rebuilt with the LumbarNet-25 algorithm: **1,383 / 296 / 296**. No study is in two partitions.
- Test IDs are identical to the LumbarNet-25 `test_set_predictions.csv` (0 IDs in only one of the two).
- Severe labels per partition 2,146 / 438 / 505; the test set has 7,285 annotated labels. Pooled class weights 0.43 / 2.08 / 5.32.
- Manifest: `data/manifests/split_seed42.csv`, SHA-256 `496d2adc…ebed9645`; read only through `split.load_manifest`. Test IDs need `allow_test=True`.
- Deviation: the handover counts 2,697 patients (the full LumbarDISC release). The competition `train.csv` has 1,975 studies, and that is what the split uses.

## D2 Evaluation harness

Done when: the baseline's saved predictions give macro QWK 0.326 and L4–L5 canal FPR 39.4%, to three decimals.

`metrics.py` and `bootstrap.py` run on the LumbarNet-25 saved test predictions (commit 5832c7e):

| Metric | Published | Reproduced |
|---|---|---|
| Macro QWK, 25 outputs | 0.326 (0.282–0.365) | **0.326** (0.279–0.362) |
| Macro QWK, L2–L3 to L4–L5 | 0.361 | 0.361 |
| Macro AUC Severe (23 outputs) | 0.821 (0.797–0.844) | 0.821 (0.796–0.843) |
| Macro AUC Moderate-or-worse | 0.785 (0.762–0.808) | 0.785 (0.762–0.808) |
| L4–L5 canal QWK / AUC | 0.380 / 0.809 | 0.380 / 0.809 |
| L4–L5 canal FPR (sens / spec) | 39.4% (0.905 / 0.606) | **39.4%** (0.905 / 0.606) |
| Pooled Severe sens / spec / PPV / F1 | 0.653 / 0.862 / 0.260 / 0.372 | identical |
| Pooled confusion matrix | 3,786 / 1,207 / 502; 297 / 552 / 436; 42 / 133 / 330 | identical |

Every point estimate matches. The confidence intervals differ slightly because the manuscript CIs came from a different bootstrap run. The published LumbarNet-25 `evaluate.py` (seed 42) gives 0.279–0.362, the same as our `bootstrap.py` (PI decision, 6 Dec: point estimates signed off; CIs may be corrected in the PLOS ONE revision). Two metric definitions were confirmed by reproducing the published values:
- "L2–L3 to L4–L5" means the 15 outputs at those three levels.
- The Moderate-or-worse AUC uses P(Moderate) + P(Severe).

## D3 Coordinate (reference) crop set

Done when: crops exist for every annotated level in train, validation and test, with the margin chosen on validation.

- Each RSNA coordinate is cropped on its own series. Slices are located through their physical position; InstanceNumber is used only to find the annotated slice. Each crop is 5 slices × 128 × 128 px, uint8.
- **Margin ±30 mm** (PI, 6 Dec). It was chosen from a 20 / 30 / 40 mm sweep on validation coverage and clipping and the PI's review of the contact sheets, then locked before Stage 2. At ±30 mm, no validation crop at any level extends past the image edge.
- **L5–S1 is no longer cut off.** Every L5–S1 point lies inside its crop. The old fixed 20–80% row crop kept only 93.8% of the sagittal L5–S1 points (5,025 points).
- Train/val (Task 4 notebook v4, commit f008715): **41,412 / 41,412 coordinates cropped.** Two known RSNA gaps get no crop and are listed in the manifest:
  - 123 annotated labels have no coordinate in the RSNA file (104 train / 19 val; mostly canal at L1–L2 and L2–L3). They are not interpolated, because that would make the reference depend on a localizer.
  - 8 coordinates are corner placeholders at about pixel (5, 5), and are treated as missing (5 / 3).

  The checks fail if either count changes.

| Validation, ±30 mm | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| Annotated labels | 1,419 | 1,444 | 1,473 | 1,475 | 1,475 |
| With a coordinate, cropped | 1,406 | 1,436 | 1,473 | 1,475 | 1,474 |

- **Test** (`kaggle-phase1-test-crops` v4, 15 Dec, after the QC sign-off; same code, `--test`):
  - 7,267 / 7,267 test coordinates cropped.
  - 133 of the 7,400 outputs have no usable coordinate (128 none, 5 placeholders). Labels were not read, so this count includes unannotated outputs.

## D4 nnU-Net localizer

Done when: per-structure Dice is reported on held-out SPIDER, with targets of about 0.92 for vertebrae and 0.86 for discs. Boundary Dice below 0.85 triggers the fallback.

- **Training:** 3D full-resolution nnU-Net v2 (2.6.2) on SPIDER, one fold (fold 0 of 5 patient-grouped folds), 250 epochs, left–right mirroring only (PI, 7 Dec).
  - Volumes were reoriented to LPS order before training, because 73 SPIDER volumes are stored with permuted axes.
  - The held-out set is SPIDER's own validation subset: 87 volumes, never trained on.
  - Scored by `kaggle-phase1-task5-score` v1 (commit 4d223a9).

| Held-out SPIDER (87 volumes) | Mean Dice | Target (±0.02) |
|---|---|---|
| Vertebrae L1–L5 | **0.904** (0.900 as scored) | 0.92 → pass |
| Discs L1–L2 to L5–S1 | **0.855** (0.852 as scored) | 0.86 → pass |
| Canal | 0.920 | – |

| Per structure | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| Vertebra | 0.889 | 0.896 | 0.905 | 0.911 | 0.917 |

| Per level | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| Disc Dice | 0.840 | 0.845 | 0.867 | 0.865 | 0.860 |
| **Boundary surface Dice** (fallback if < 0.85) | **0.856** | 0.861 | 0.866 | 0.893 | 0.882 |

**The fallback is not triggered**, though the margin at L1–L2 is small (0.856). Per-structure Dice is lower on the 11 T2-SPACE volumes (discs 0.80); SPACE sequences are rare in RSNA.

Deviations from the handover and protocol v4, each a PI decision:
- **SPIDER has no S1** (7 Dec). Nothing is labelled below the L5–S1 disc, so the classes are L1–L5, five discs and the canal. L5–S1 boundary Dice is scored on the L5 side only.
- **Boundary Dice redefined** (9 Dec). Protocol v4 does not define "boundary Dice". The first definition (Dice in a ±2 mm band around each disc–vertebra contact) could not reach 0.85 even when the reference was shifted by a single 0.6 mm pixel (0.79–0.82). It was also unscorable at 122 of 435 levels, because of SPIDER's unlabelled gap between disc and vertebra.
  - The replacement is the normalised surface Dice of the facing endplate surfaces at 1 mm tolerance. The 0.85 threshold is unchanged, and the tolerance was set before the model was rescored.
  - The band Dice (0.71–0.81) is still reported.
  - This redefinition came after the first scoring failed under the old definition. It should be stated as such in any write-up.
- **Field-of-view rule** (9 Dec, set after seeing the result). A structure absent from the reference whose prediction touches the volume edge is not scored. It affects one short-FOV volume (SPIDER_035_t2). Both numbers are reported above.
- **Known failure:** SPIDER_107 has a sacralised L5. The model called it sacrum and labelled every level one too high. It is kept in the scores.

## D5 nnU-Net crop set

Done when: crop set in the same format as D3, with coverage reported per level, including L5–S1.

- The frozen model segmented every sagittal T1 and T2/STIR series of train and validation: 3,361 series, 0 errors (`kaggle-phase1-task6-seg` v1).
- **Crop centre** = nnU-Net disc centroid + a fixed offset per output, in the level's local L-R / A-P / S-I frame (PI, 9 Dec, option A).
  - The offsets are medians learned on **train coordinates only** (34,089), then frozen (SHA-256 `e30fc849…`) and used unchanged on validation, test and, later, PAHS.
  - Crops are cut with the D3 code at ±30 mm (`kaggle-phase1-task6-crops` v2, commit f008715).
- **Train/val: 41,452 crops plus 66 "no disc found", out of 41,518 annotated labels.**

| Coverage, validation | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| nnU-Net crops / annotated labels | 1,419 / 1,419 | 1,437 / 1,444 | 1,468 / 1,473 | 1,475 / 1,475 | **1,475 / 1,475** |
| Train, "no disc found" | 3 | 38 | 7 | 0 | 6 |

- At ±30 mm, at most 0.1% of crops at any level extend past the image edge.
- **Stage 2 bundles** (Task 7, `kaggle-phase1-task7` v2, commit b274061): one bundle per study × level, shared by all five conditions:
  - midline sagittal T2;
  - left and right parasagittal sagittal T1;
  - level-matched axial T2, taken from one axial block only.

  Both pathways are built, and the reference never borrows from the localizer. 66,467 stacks + 693 typed failures, out of 67,160.

| Validation bundles with all 4 stacks | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| nnU-Net | 87.8% | 92.2% | 98.3% | 99.3% | 98.6% |
| Reference | 89.2% | 93.9% | 99.0% | 99.3% | 99.0% |

The missing stacks are mostly axial at L1–L2 and L2–L3, where many studies have no axial block (267 nnU-Net axial stacks over train + val).

- **Test** (`kaggle-phase1-test-crops` v4, commit 0560bc2):
  - 593 test sagittal series: 592 segmented, 1 typed nnU-Net error (a degenerate series that nnU-Net cannot resample).
  - nnU-Net crops: 7,392 plus 8 "no disc found", out of 7,400 outputs, with the frozen offsets (hash checked).
  - Bundles: 11,691 stacks plus 149 typed failures, out of 11,840.
  - Nothing from test was looked at: no labels, no sheets, no distances.

## D6 QC report

Done when: 50–100 cases per pathway checked by eye, with failure rate and failure types logged.

- **Design** (PI, 9 Dec): 100 random validation studies (excluding the 20 Task 7 review studies), the same studies in both pathways.
  - Each study × level bundle was shown with its 4 stacks: 200 screens, 3,938 stacks plus 62 missing.
  - Screens were blinded to pathway and shown in a fixed random order (seed 42).
  - Each stack was marked OK or given a failure type.
  - The PI reviewed all 200 screens (14 Dec).

| | Reference | nnU-Net |
|---|---|---|
| Stacks failed (95% Wilson CI) | 2.3% (1.8–3.1), 46 / 1,971 | 5.8% (4.8–6.9), 114 / 1,967 |
| Bundles failed (any stack) | 4.8% (3.2–7.0), 24 / 500 | 11.0% (8.5–14.0), 55 / 500 |
| Wrong level / wrong slice / image quality / wrong side | 20 / 15 / 10 / 1 | 60 / 48 / 5 / 1 |
| Missing stacks | 29 (no RSNA coordinate) | 33 (19 no axial coverage, 10 no target series, 4 no disc) |

| Stacks failed, by stack | Midline sag T2 | Left sag T1 | Right sag T1 | Axial T2 |
|---|---|---|---|---|
| Reference | 1.0% | 3.4% | 3.4% | 1.4% |
| nnU-Net | 3.2% | 7.7% | 7.9% | 4.4% |

- **nnU-Net minus reference** (study-level paired bootstrap, 2,000 resamples):
  - stacks +3.5 points (95% CI +0.6 to +7.0);
  - bundles +6.2 points (+1.4 to +11.8).
- **Wrong level:** all 60 nnU-Net wrong-level stacks come from 5 studies.
  - One of the 5 (1106510276) is wrong level on the reference too, which suggests an RSNA counting or transitional-anatomy problem.
  - Without these 5 studies, stacks fail 1.3% (reference) vs 2.8% (nnU-Net).
- **Wrong slice:** the second failure type, almost entirely on the parasagittal T1 foramen stacks (41 nnU-Net, 13 reference).
- **Laterality:** one wrong-side stack per pathway. The LumbarNet-25 flip problem has not recurred.

**Sign-off** (PI, 14 Dec): rates accepted. No pass threshold was set in advance, and none was set afterwards; the localizer's pre-registered test remains the Stage 2 QWK gap > 0.05. Two points carry over to Stage 2:
1. The level miscounting is label noise for the nnU-Net arm.
2. The foramen offsets stay frozen; they are not retuned on the QC.

## D7 Localizer agreement

Done when: the distance between nnU-Net centroids and dataset coordinates is reported per level.

The distance is from each RSNA coordinate to the nnU-Net crop centre for the same output, in patient mm. Validation is the honest figure, because the offsets never saw it. 7,269 validation coordinates.

| Validation | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| Median distance (mm) | 4.2 | 4.1 | 4.0 | 4.1 | 5.0 |
| 90th percentile (mm) | 9.6 | 9.3 | 7.9 | 7.9 | 10.0 |
| Level shift (coordinate nearer another level's centre) | 47 | 58 | 33 | 28 | 24 |
| Over 15 mm | 56 | 17 | 21 | 14 | 20 |
| Any failure | 7.3% | 5.7% | 4.0% | 2.8% | 3.0% |

| Median distance (mm), validation | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| Canal | 4.0 | 4.1 | 3.9 | 3.9 | 5.0 |
| Left / right foramen | 4.1 / 4.3 | 4.2 / 4.1 | 3.9 / 4.0 | 4.3 / 4.3 | 4.5 / 4.7 |
| Left / right subarticular | 4.2 / 4.4 | 4.1 / 3.9 | 4.0 / 3.9 | 4.0 / 4.2 | 5.6 / 5.6 |

- Failure types: 190 level shifts, 128 over 15 mm, 12 no disc; 4.6% of validation coordinates in all. Train medians are the same within 0.2 mm.
- T1 and T2 disc centroids of the same study agree to a median of 1.2–1.3 mm at every level.
- No accuracy threshold was set (PI, 9 Dec), since any threshold would be chosen after seeing the numbers.
- **Level-shift review:** 73 studies have 4 or more levels shifted (63 train, 10 val).
  - 24 shift on one side only, which points to RSNA labels.
  - 14 shift on one sequence only, which points to nnU-Net.
  - 35 shift on both T1 and T2, which points to transitional anatomy or counting.

  Nothing was relabelled. These studies will be flagged so that Stage 2 QWK is reported with and without them.

## Open items before Stage 2

1. **Level-shift verdicts**: the PI classifies the 73 studies in `level_shift_review.csv` as transitional vertebra, nnU-Net error or RSNA labelling error (0 / 73 done). This is needed for the with/without analysis.
2. **Miscounted train studies in the nnU-Net arm**: keep them in training or leave them out; decided at the start of Stage 2.
3. **Axial angle tie** (`slices.angle_tie_deg` = 3°) is still unconfirmed by the PI.
4. **Use of both Kaggle T4s in Stage 2**: train two seeds in parallel, one per GPU, with ≥3 seeds per arm.

## Where things are

| Deliverable | Kaggle notebook output (version) | Code |
|---|---|---|
| D1, D2 | `kaggle-phase1-tasks1-3` | `split.py`, `labels.py`, `metrics.py`, `bootstrap.py` |
| D3 train/val | `kaggle-phase1-task4` v4 → `coord_crops_m30/` | `coords_crops.py`, `make_coord_crops.py` |
| D4 | `kaggle-phase1-task5-train` (model), `kaggle-phase1-task5-score` v1 | `nnunet/` |
| D5 train/val | `kaggle-phase1-task6-seg` v1, `kaggle-phase1-task6-crops` v2 → `seg_crops_m30/`; `kaggle-phase1-task7` v2 → `level_stacks_m30/` | `seg_crops.py`, `slices.py` |
| D3, D5 test | `kaggle-phase1-test-crops` v4 → `*_test/` (attach only for final evaluation) | same scripts, `--test` |
| D6 | `kaggle-phase1-task8-qc` v1; log `outputs/task8/qc_m30/qc_log.csv` (local) | `qc_page.py`, `qc_summary.py` |
| D7 | `kaggle-phase1-task6-crops` v2 (`distances.csv`, `distance_by_level.csv`), `kaggle-phase1-task6-review` v2 | `seg_crops.py`, `review_level_shifts.py` |

Report tables were gathered from those outputs by `kaggle-phase1-report-tables` v1 (CSV/JSON only, nothing from test).
