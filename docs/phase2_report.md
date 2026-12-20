# PAHS-LumbarAI Phase 2 report: Stage 2 grading on LumbarDISC

**Signed off by the PI, 18 December 2026.**

*Erratum, 20 December 2026:* every RSNA weighted log loss in this report was computed with one term weighted differently from Kaggle's official metric, and came out low. Corrected values are in [Erratum (20 Dec 2026)](#erratum-20-dec-2026-rsna-weighted-log-loss) at the end; the signed text below is left as it was. QWK, AUC, H1 / H2, every Section 8 result and the temperatures are unchanged.

Public data only (RSNA LumbarDISC). No PAHS data was used. Every run was on free Kaggle GPUs (2× T4) or CPUs and wrote `run_info.json` with its config, seed, commit and split-manifest hash. The plan is in `phase2_plan.md` and the deviations are in `protocol_deviations.md`.

**Summary.**
- **Main result.** The test set was used once, with choices the PI froze and signed on 17 Dec 2026 before any Stage 2 result on test was seen.
  - On the coordinate arm (primary), macro QWK is **0.569** (95% CI 0.524 to 0.598), against **0.326** for LumbarNet-25.
  - So **H1 and H2 are both supported**. The nnU-Net arm supports both too (QWK 0.514).
- **The Severe trade-off at L4–L5 canal** (coordinate arm against LumbarNet-25, 42 Severe cases). These two numbers belong together:

  | | LumbarNet-25 | Coordinate arm |
  |---|---|---|
  | False-positive rate (H2) | 0.394 | **0.109** (−0.285, CI −0.343 to −0.228) |
  | Severe sensitivity | 0.905 | **0.762** (−0.143, CI −0.277 to −0.017) |

  - At the highest-probability grade the model cries wolf far less, but it also misses about one Severe case in four.
  - With the Severe thresholds frozen from validation, sensitivity returns to 0.881, the same as LumbarNet-25's at its own threshold, and the false-positive rate is 0.173 against 0.354.
  - **For screening, use the threshold setting.**
- **Limitations.**
  - At the highest-probability grade, both arms catch fewer Severe cases than LumbarNet-25 (above, and pooled over all outputs).
  - The nnU-Net arm is 0.056 QWK below the coordinate arm, above the 0.05 limit, so this is a headline limitation and there is no deployment recommendation.
  - The boundary-level rule was met on validation and again on test. nnU-Net was kept as a recorded protocol deviation: the coordinate arm, with no segmentation step, drops almost as much at the same levels (test: 0.090 against nnU-Net's 0.106, extra drop 0.017, CI −0.033 to 0.060).
  - Raw probabilities are overconfident. Temperature scaling, fixed before test, corrects most of it. With LumbarNet-25 scaled the same way, both arms still have the lower log loss.
- **Other papers' units.** Pooled QWK over all labels is 0.655 for the coordinate arm (canal 0.753). Gwet's AC1 for Moderate-or-worse is 0.748 (canal 0.895). LumbarNet-25 scores 0.432 and 0.490. Our headline 0.569 is a mean of 25 per-output QWKs, which is a harder measure than these.

## Tasks 1–3: data loader, model and training loop

All three passed.
- **Data loader** (`stage2_data.py`, `kaggle-phase2-task1-data` v1): one item per study × level, 6,915 train and 1,480 validation per pathway. All 41,518 annotated train/val labels are in the items, labels match `train.csv`, and test is refused.
- **Model** (`stage2_model.py`): three EfficientNet-B4 encoders, with the 5 slices as channels.
  - Midline sagittal T2.
  - Parasagittal sagittal T1, one encoder shared by the left and right sides.
  - Level-matched axial T2.

  A level embedding feeds the heads for canal, foramen (shared by both sides) and left and right subarticular. A missing stack becomes zero features plus a flag.
- **Losses** (`stage2_losses.py`): dwce (LumbarNet-25's loss, checked against a verbatim copy), CORN, CORAL and ce_ord. The class weights 0.43 / 2.08 / 5.32 are the same in every arm.
- **Training loop** (`kaggle-phase2-train` v2 smoke run): the same seed gives the same losses, and two seeds run in parallel, one per T4.
- **Hyperparameters:** AdamW 3e-4 with cosine decay, batch 32, at most 60 epochs, early stopping on validation macro QWK with patience 10. Augmentation is rotation ±10° and intensity jitter only, with no flips.

## Task 4: loss comparison (validation, reference bundles)

Twelve runs: 4 losses × seeds 42 / 43 / 44. All stopped early, and CORN and CORAL had no rank violations. The scores below are validation macro QWK over 7,286 labels, with 2,000 paired bootstrap resamples against dwce.

| Loss | Seed mean ± SD | Difference vs dwce (95% CI) |
|---|---|---|
| dwce (reference) | 0.552 ± 0.010 | – |
| CORN | 0.548 ± 0.006 | −0.005 (−0.025 to +0.015) |
| CORAL | 0.562 ± 0.001 | +0.010 (−0.007 to +0.028) |
| ce_ord (exploratory) | 0.562 ± 0.027 | +0.010 (−0.011 to +0.030) |

**Decision (Section 8):**
- Neither CORN nor CORAL reaches +0.04 with a CI excluding zero, so dwce is kept (PI, 16 Dec).
- ce_ord was excluded from the rule before the runs (PI, 15 Dec), and is reported as exploratory.
- CORAL and ce_ord call Severe less often than dwce.

## Task 5: nnU-Net arm and the localizer rules (validation)

dwce on nnU-Net bundles, 3 seeds. Validation macro QWK is 0.477 ± 0.008, against 0.552 for the reference arm.
- **Localization gap:** −0.075 (CI −0.102 to −0.045). This is more than 0.05, so it is a **headline limitation**.
  - It barely changes when studies are left out by level-shift verdict: −0.072 without nnU-Net errors, −0.076 without RSNA errors, −0.074 without transitional cases, and −0.071 without all 10 validation level-shift studies.
- **Boundary rule**, defined by the PI on 17 Dec as L1–L2 + L5–S1 against L2–L3 to L4–L5, with L5–S1 also reported alone:
  - The nnU-Net drop is 0.090 (CI 0.035 to 0.157), so the rule is **triggered**.
  - The coordinate arm drops 0.060 (−0.001 to 0.138) with no segmentation at all, and the extra drop from nnU-Net is 0.029 (−0.029 to 0.080).
  - **nnU-Net kept as protocol deviation 1** (PI, 17 Dec).
- **Calibration:** one temperature per model, fitted on validation and frozen before test (`data/calibration/stage2_temperatures.json`; the refit on Kaggle matched).
  - T is 2.6–4.8.
  - Cross-fitted RSNA weighted log loss falls from 0.76–1.26 to 0.51–0.56.
- **Levels:** the level-shift verdicts (73 studies) and the cervical T2 in train study 3637444890 are recorded in `CLAUDE.md`. Nothing was relabelled.

## Task 6: final test evaluation (once)

**Freeze.** Before test, the following were fixed and signed by the PI on 17 Dec 2026 (`data/final_eval/freeze.json`, SHA-256 `362c77fc…f0ad007a2`; list in `task6_frozen_choices.md`):
- the checkpoints and temperatures;
- the Severe thresholds at 0.90 validation sensitivity, for both arms and LumbarNet-25;
- the primary arm;
- the ablation files.

**Rehearsals.** On validation, the six frozen checkpoints reproduced the saved predictions (max difference 1e-16). LumbarNet-25 scored 0.274 on validation with its own `evaluate.py`.

**Test run.** `kaggle-phase2-task6-test` v1 (commit 500f49a), on 296 studies and 7,285 labels.
- All checks pass, and LumbarNet-25 reproduces 0.326.
- Scoring here with both ablations added gave identical tables (largest difference 1e-16).

The numbers below are seed means over 3 seeds, at the highest-probability grade, with 95% CIs from 2,000 patient-level resamples.

### Headline

| | LumbarNet-25 | Coordinate arm (primary) | nnU-Net arm |
|---|---|---|---|
| Macro QWK, 25 outputs | 0.326 (0.279–0.362) | **0.569** (0.524–0.598) | 0.514 (0.472–0.543) |
| Macro QWK, L2–L3 to L4–L5 | 0.361 | 0.605 | 0.556 |
| Macro QWK, outputs with ≥ 5 Severe | 0.329 | 0.594 | 0.544 |
| Macro AUC, Severe | 0.821 | 0.909 | 0.896 |
| Macro AUC, Moderate or worse | 0.785 | 0.882 | 0.860 |
| Pooled Severe sensitivity | 0.653 | 0.597 | 0.576 |
| Pooled Severe specificity | 0.862 | 0.956 | 0.948 |
| Pooled Severe PPV / F1 | 0.260 / 0.372 | 0.501 / 0.544 | 0.454 / 0.507 |
| L4–L5 canal false-positive rate | 0.394 | **0.109** | 0.096 |

### Hypotheses (paired differences against LumbarNet-25)

| | Coordinate arm (primary) | nnU-Net arm |
|---|---|---|
| H1: macro QWK | +0.244 (0.203 to 0.275), **supported** | +0.188 (0.152 to 0.220), supported |
| H2: L4–L5 canal false-positive rate | −0.285 (−0.343 to −0.228), **supported** | −0.298 (−0.353 to −0.239), supported |
| Severe AUC | +0.088 (0.066 to 0.114) | +0.075 (0.053 to 0.098) |
| Pooled Severe sensitivity | −0.057 (−0.117 to +0.001) | −0.077 (−0.132 to −0.023) |
| Pooled Severe specificity | +0.094 (0.077 to 0.112) | +0.086 (0.068 to 0.104) |

### Severe calls: sensitivity

Both arms are trained to fit the grade, and at the highest-probability grade they call Severe less often than LumbarNet-25.
- **At L4–L5 canal** (42 Severe cases), sensitivity is 0.762 for the coordinate arm, 0.841 for nnU-Net and 0.905 for LumbarNet-25.
  - The coordinate arm's difference is −0.143 (−0.277 to −0.017).
  - The nnU-Net arm's is −0.063 (−0.164 to +0.048).
- **At the frozen thresholds** (0.90 sensitivity on validation), each model with its own threshold:
  - Pooled Severe sensitivity is 0.913 / 0.890 / 0.887 (coordinate / nnU-Net / LumbarNet-25), and specificity 0.753 / 0.755 / 0.639.
  - At L4–L5 canal, sensitivity is 0.881 / 0.944 / 0.881, and the false-positive rate 0.173 / 0.194 / 0.354.
  - The price is the grade: macro QWK at the thresholds falls to 0.420 / 0.401 / 0.229.

  **For screening, use the threshold setting. For grading agreement, use the highest-probability grade.** (Also in the summary.)

### By level and by condition (macro QWK)

| | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| LumbarNet-25 | 0.407 | 0.363 | 0.429 | 0.292 | 0.137 |
| Coordinate arm | 0.533 | 0.547 | 0.636 | 0.634 | 0.498 |
| nnU-Net arm | 0.484 | 0.491 | 0.589 | 0.589 | 0.416 |

| | Canal | Left foramen | Right foramen | Left subarticular | Right subarticular |
|---|---|---|---|---|---|
| LumbarNet-25 | 0.369 | 0.252 | 0.273 | 0.369 | 0.363 |
| Coordinate arm | 0.674 | 0.490 | 0.562 | 0.564 | 0.557 |
| nnU-Net arm | 0.630 | 0.433 | 0.476 | 0.519 | 0.511 |

The left foramen is lowest in both arms. In the nnU-Net arm this is where the "wrong slice" parasagittal T1 stacks were found in QC (Task 8, about 5%). The Task 6 offsets were not retuned.

### Localizer rules on test

- **Gap, nnU-Net minus coordinates:** −0.056 (−0.077 to −0.032). This is above 0.05 again, so it stays a headline limitation.
- **Boundary drop** (L1–L2 + L5–S1 against L2–L3 to L4–L5):

| | Pair | L5–S1 alone | L1–L2 alone |
|---|---|---|---|
| nnU-Net arm | 0.106 (0.042 to 0.182) | 0.140 (0.074 to 0.219) | 0.073 (−0.031 to 0.200) |
| Coordinate arm | 0.090 (0.031 to 0.173) | 0.108 (0.037 to 0.206) | 0.072 (−0.022 to 0.200) |
| Difference | 0.017 (−0.033 to 0.060) | 0.033 (−0.036 to 0.094) | 0.000 (−0.068 to 0.066) |

The rule is met again, and again the coordinate arm, with no segmentation step, shows most of the drop. Deviation 1 stands. Its test numbers are added in `protocol_deviations.md`.

There is no test result without the level-shift studies, because the review covered train and validation only.

### Calibration (protocol objective 10)

**Fairness of the comparison.** Our temperatures were frozen before test. LumbarNet-25 had none, so on 18 Dec 2026, after the test results had been read, one temperature was fitted for it the same way, on its validation predictions only. It is recorded in `data/calibration/lumbarnet25_temperature.json`, with the hash of the validation file. The two halves of validation agree: 0.81 and 0.83.

LumbarNet-25's T is 0.82. Below 1 means it is slightly *under*confident, so scaling barely changes it.

The table compares raw with raw and scaled with scaled (95% CI). Lower is better.

| RSNA weighted log loss | Raw | Temperature-scaled |
|---|---|---|
| LumbarNet-25 | 0.708 (0.680–0.734) | 0.700 (0.669–0.730) |
| Coordinate arm | 1.179 (1.065–1.299) | **0.534** (0.497–0.573) |
| nnU-Net arm | 0.967 (0.883–1.058) | 0.559 (0.523–0.598) |
| Coordinate − LumbarNet-25 | **+0.471** (+0.368 to +0.580), worse | **−0.166** (−0.197 to −0.136), better |
| nnU-Net − LumbarNet-25 | +0.259 (+0.187 to +0.337), worse | −0.140 (−0.169 to −0.110), better |

| Unweighted log loss / Brier | Raw | Temperature-scaled |
|---|---|---|
| LumbarNet-25 | 0.763 / 0.448 | 0.761 / 0.446 |
| Coordinate arm | 1.011 / 0.352 | 0.481 / 0.283 |
| nnU-Net arm | 0.842 / 0.366 | 0.521 / 0.310 |

- **Raw against raw:** our probabilities are worse than LumbarNet-25's on log loss, being overconfident (early stopping on QWK), but better on Brier.
- **Scaled against scaled:** both arms are clearly better than LumbarNet-25 on every measure. The CIs for the differences exclude zero.
- **Exploratory 3-seed average,** temperature-scaled: RSNA log loss 0.493 (coordinate) and 0.516 (nnU-Net).
- **Leaderboard:** the RSNA leaderboard (about 0.39 private, top three) was on different, hidden test data with stricter labels, so it is not comparable.

### In other papers' units

Added 18 Dec 2026 by rescoring the saved test predictions; no choice depends on it (`scripts/post_test_extras.py`).

**Why.** Our headline is the mean of 25 per-output QWKs, many of them at levels and sides with few abnormal cases. Papers more often pool all levels of a condition into one QWK, or report a binary agreement for Moderate-or-worse. A per-output macro QWK of 0.57 is not comparable with a condition-level QWK of 0.74 [1] or a binary kappa above 0.9 [2].

**Measures.**
- **Pooled QWK:** one QWK over every label of the condition, all levels together.
- **Gwet's AC1:** binary Moderate-or-worse against Normal/Mild, at the highest-probability grade. Unlike Cohen's κ, it stays stable when one category is rare.

The values below are seed means with 95% CIs from 2,000 patient-level resamples.

| Pooled QWK | LumbarNet-25 | T2-only | Coordinate arm | nnU-Net arm |
|---|---|---|---|---|
| All 25 outputs | 0.432 (0.402–0.461) | 0.466 | **0.655** (0.631–0.677) | 0.608 (0.584–0.631) |
| Canal | 0.448 (0.384–0.504) | 0.514 | **0.753** (0.714–0.787) | 0.735 (0.694–0.772) |
| Foramen, both sides | 0.353 (0.314–0.392) | 0.377 | **0.611** (0.576–0.643) | 0.544 (0.507–0.580) |
| Subarticular, both sides | 0.453 (0.414–0.492) | 0.483 | **0.636** (0.606–0.665) | 0.593 (0.561–0.623) |

| Gwet's AC1, Moderate or worse | LumbarNet-25 | T2-only | Coordinate arm | nnU-Net arm |
|---|---|---|---|---|
| All 25 outputs | 0.490 (0.446–0.533) | 0.544 | **0.748** (0.724–0.771) | 0.702 (0.675–0.729) |
| Canal | 0.756 (0.710–0.796) | 0.807 | **0.895** (0.875–0.914) | 0.888 (0.867–0.909) |
| Foramen, both sides | 0.416 (0.369–0.463) | 0.475 | **0.747** (0.718–0.775) | 0.677 (0.642–0.710) |
| Subarticular, both sides | 0.419 (0.371–0.469) | 0.463 | **0.659** (0.625–0.690) | 0.615 (0.578–0.649) |

Coordinate arm against LumbarNet-25, paired:
- pooled QWK +0.223 (+0.197 to +0.250);
- Gwet's AC1 +0.258 (+0.228 to +0.291);
- against T2-only, +0.189 and +0.204, with every CI excluding zero.

The left and right values, and percent agreement, are in `outputs/phase2_task6/post_test/extras_ci.csv`.

**Published comparators.**
- **Trînc et al. [1]**, same RSNA LumbarDISC data, with the region of interest centred on the dataset's own expert coordinates (the setting of our coordinate arm). Best mean QWK 0.736 (2D ConvNeXt), computed per condition and macro-averaged over the five conditions; levels appear to be pooled within each condition, though the paper does not say so explicitly. Validation results, mean of five runs; no test-set QWK in the published text. Our closest measure, pooled QWK averaged over the five conditions on test: coordinate arm 0.650, nnU-Net arm 0.602, LumbarNet-25 0.412.
- **Hallinan et al. [2]**, one centre (Singapore), 446 studies, four grades, internal test set of 50 patients graded by one musculoskeletal radiologist. Dichotomous agreement (Normal/Mild vs Moderate/Severe), Gwet κ for the DL model: central canal 0.96, lateral recess 0.92, neural foramina 0.89 (internal test); 0.95–0.96 on an external set of 100 scans. Ours, Gwet's AC1 for Moderate-or-worse on test: coordinate arm canal 0.895, foramina 0.747, subarticular 0.659; nnU-Net arm 0.888 / 0.677 / 0.615. The canal is close to their range; the foramina and the subarticular recesses (close to, but not the same as, their lateral recess) are well below.

**Caution.** This puts our numbers in the same units, not on the same footing. Other studies used other data, readers, grade definitions and level counts. Many score against a consensus or expert reference, where RSNA has a single annotation per label.

### LumbarNet-25 ablations (highest-probability grade only)

| | Macro QWK | Severe AUC | L4–L5 canal false-positive rate |
|---|---|---|---|
| Full, 3 channels | 0.326 | 0.821 | 0.394 |
| T2 + T1, no axial | 0.330 | 0.828 | 0.366 |
| T2 only | 0.352 | 0.836 | 0.315 |

The T2-only file was retrained by the PI with the published script and seed. It reproduced the published run exactly: 0.3522, 1,054 Severe calls, all 25 outputs.

Against the strongest ablation (T2 only):
- **Coordinate arm:** QWK +0.217 (0.180 to 0.246), false-positive rate −0.206 (−0.260 to −0.150).
- **nnU-Net arm:** QWK +0.162 (0.129 to 0.191), false-positive rate −0.219 (−0.270 to −0.168).

The gain does not come from LumbarNet-25's weaker channel use.

## Limits to state in the paper

1. **Severe sensitivity at the highest-probability grade** is lower than LumbarNet-25's, overall (borderline for the coordinate arm) and at L4–L5 canal (0.762 against 0.905). This is the other side of the lower false-positive rate. The frozen thresholds restore it (0.881), at a cost in QWK.

2. **The nnU-Net gap** (−0.056) is a headline limitation, with no deployment recommendation. PAHS will use nnU-Net, so the PAHS numbers will carry this gap.
3. **Protocol deviation 1:** the boundary rule was triggered and not followed. The level definition was set after the validation per-level results were seen.
4. **Raw probabilities are overconfident.** The temperatures were fitted on validation, which also chose the epoch and the thresholds. LumbarNet-25's temperature was fitted after the test results had been read, on validation only.
5. **Seven of the 25 outputs have fewer than 5 Severe cases in validation**, so their thresholds are unstable or missing. The restricted analysis (outputs with ≥ 5 Severe in test) gives the same conclusion.
6. **LumbarNet-25's test results were known beforehand** (Phase 1 reproduced them). The baseline is one published model, not three seeds.
7. **One public dataset with a single annotation per label.** RSNA labels have known level errors: 23 of the 73 reviewed studies. Those 73 were selected because their levels looked shifted, so 23 / 73 is not an error rate for the dataset.

## Deferred (as planned)

- The ViT branch and ensembles, and the "cropping vs localization" analysis (protocol 6.2).
- Any further use of the RSNA test set. It may not inform any choice from now on.
- **IRC:** deviation 1 is reported to the IRC in the protocol 1372 resubmission, before any PAHS data is used (decided 18 Dec 2026; wording in `protocol_deviations.md`).

## Erratum (20 Dec 2026): RSNA weighted log loss

**What was wrong.** `metrics.rsna_weighted_log_loss` weighted each study in the "any severe spinal" term 4 if any canal level was Severe, else 1. Kaggle's official metric (notebook `metric/rsna-lumbar-metric-71549`) uses the largest sample weight among the study's canal labels: 4 if any level is Severe, **2 if the worst is Moderate**, else 1. So studies whose worst canal grade is Moderate were weighted 1 instead of 2, and every RSNA log loss we reported was too low. The spinal, foraminal and subarticular terms were already identical to the official code. It was found on 19 Dec 2026, when our metric was checked against the official code for the hidden-test submissions (`docs/rsna_hidden_test_plan.md`). The Kaggle hidden-test scores are unaffected, because Kaggle scores them with its own code.

**Fix.** `metrics.rsna_weighted_log_loss` and the copy of the term in `scripts/post_test_extras.py` now use the official weight; new test `test_rsna_any_severe_weight_is_max_sample_weight`. On the 14 validation cases of `scripts/check_official_metric.py` (both arms, three seeds, raw and scaled, plus the scaled 3-seed averages), ours now equals the official score in 13. The 14th (nnU-Net s43 raw) is off by 0.00003, from where near-zero probabilities are clipped (1e-15 for ours, machine epsilon for sklearn); this was left as it is (`outputs/hidden_test_metric_check/metric_check_erratum_2026-12-20.csv`).

**What was rerun.** Only saved predictions were rescored; no model was run, and no choice depends on these numbers. Calibration (`calibrate_stage2.py`), Task 4 (`compare_losses.py`), Task 5 (`compare_localizer.py`, with the PI's verdicts), the test evaluation (`eval_final.py --partition test`, with both LumbarNet-25 ablations) and the post-test extras (`post_test_extras.py`), all into `outputs/erratum_2026-12-20/`. Every check in every script passed. `diff_tables.py` there compares every column of every table with the original. The rescoring was first run with the fix not yet committed (commit 50cdbcf, `dirty` in `run_info.json`). It was then repeated from a clean checkout of f81c044, which contains the fix (6118a2b), with the same package versions. Every output table and summary was byte-identical, so only the two `run_info.json` files changed, and they now record f81c044 with a clean tree. The first run's records are kept in `superseded_50cdbcf_dirty/`.

**What is unchanged (checked by rerunning, not assumed).**
- **Temperatures:** refitted on validation, they equal the frozen values (largest difference 7e-11, the same as the Kaggle refit). They were fitted on unweighted log loss, which this term doesn't enter.
- **Frozen files:** `stage2_temperatures.json`, `freeze.json`, `lumbarnet25_temperature.json`, the fallback priors, the original calibration tables and the split manifest have the same SHA-256 before and after (`frozen_sha256_before.txt` / `_after.txt`). Corrected tables are new files beside the originals, suffix `_erratum_2026-12-20` (`data/calibration/calibration_report_erratum_2026-12-20.csv`; under `outputs/` for test, Task 4 and Task 5).
- **Test evaluation:** `summary.json` is identical, so H1 and H2 (both arms), the localization gap and the boundary drop are unchanged. The only values that changed are the two RSNA weighted log-loss columns of `calibration.csv` (`rsna_score`, `rsna_any_severe_spinal`). Every other column of `calibration.csv` and every other test table is identical. That includes macro QWK, AUCs, sensitivities, thresholds, the L4–L5 false-positive rate, and their CIs and paired differences.
- **Section 8 on validation:** Task 4 rule (neither CORN nor CORAL qualifies; dwce kept), Task 5 gap (−0.075) and boundary rule (0.090, triggered) unchanged. In Task 4 one value differs in the 6th decimal (CORAL Moderate-or-worse AUC, 2e-6). That metric's code didn't change; the original table was computed on Kaggle with sklearn 1.6.1 and this one with sklearn 1.9.1.
- Unweighted log loss, Brier, reliability tables, pooled QWK and AC1: unchanged.

**Corrected values, validation** (Task 5 section above; `calibration_report_erratum_2026-12-20.csv`):

| RSNA weighted log loss | Raw, as reported | Raw, corrected | Cross-fitted, as reported | Cross-fitted, corrected |
|---|---|---|---|---|
| Coordinate s42 / s43 / s44 | 0.895 / 1.133 / 1.256 | 0.948 / 1.161 / 1.291 | 0.510 / 0.524 / 0.506 | 0.524 / 0.529 / 0.513 |
| nnU-Net s42 / s43 / s44 | 0.843 / 1.120 / 0.763 | 0.859 / 1.172 / 0.781 | 0.558 / 0.537 / 0.544 | 0.562 / 0.548 / 0.550 |
| 3-seed average, coordinate (exploratory) | 0.676 | 0.699 | 0.483 | 0.492 |
| 3-seed average, nnU-Net (exploratory) | 0.601 | 0.616 | 0.510 | 0.517 |

The Task 5 line "falls from 0.76–1.26 to 0.51–0.56" becomes **"falls from 0.78–1.29 to 0.51–0.56"**. The constant class-frequency reference in the 17 Dec calibration decision (per-condition validation frequencies) goes from 1.12 to **1.08**.

**Corrected values, test** (Calibration section above; 95% CIs from the same 2,000 patient-level resamples):

| RSNA weighted log loss | Raw, as reported | Raw, corrected | Scaled, as reported | Scaled, corrected |
|---|---|---|---|---|
| LumbarNet-25 | 0.708 (0.680–0.734) | **0.717** (0.689–0.743) | 0.700 (0.669–0.730) | **0.713** (0.680–0.744) |
| Coordinate arm | 1.179 (1.065–1.299) | **1.228** (1.110–1.360) | 0.534 (0.497–0.573) | **0.545** (0.508–0.584) |
| nnU-Net arm | 0.967 (0.883–1.058) | **1.014** (0.919–1.118) | 0.559 (0.523–0.598) | **0.570** (0.533–0.609) |
| Coordinate − LumbarNet-25 | +0.471 (+0.368 to +0.580) | **+0.512** (+0.401 to +0.630), worse | −0.166 (−0.197 to −0.136) | **−0.168** (−0.198 to −0.136), better |
| nnU-Net − LumbarNet-25 | +0.259 (+0.187 to +0.337) | **+0.297** (+0.215 to +0.387), worse | −0.140 (−0.169 to −0.110) | **−0.142** (−0.172 to −0.111), better |
| LumbarNet-25 T2 + T1 / T2-only (ablations) | 0.690 / 0.669 | 0.700 / 0.676 | – | – |
| 3-seed average, coordinate / nnU-Net (exploratory) | – | – | 0.493 / 0.516 | **0.502 / 0.525** |

**What this changes in the conclusions.** Nothing. Raw against raw, both arms are still worse than LumbarNet-25 (by a little more). Scaled against scaled, both are still better, and every CI for those differences still excludes zero. One secondary number does change: for LumbarNet-25 itself, temperature scaling improved the RSNA log loss by −0.008 (CI −0.013 to −0.003); corrected it is −0.004 (−0.009 to +0.002), so its CI now includes zero. The report says only that scaling "barely changes" LumbarNet-25, which still holds. The leaderboard remark stands: our RSNA log losses were never comparable in value with the leaderboard, and are not now.

## References

1. Trînc E-C, Ancuți C-O, Iacob E-R, Ancuți C. Beyond Accuracy: Multi-Level Ordinal Assessment of Lumbar Spine Degeneration from Multiplanar MRI Using the RSNA 2024 (LumbarDISC) Dataset and Condition-Specific Models. *Sensors*. 2026;26(21):6810. doi:10.3390/s26216810. Author list corrected in *Sensors*. 2026;26(24):7800 (results unchanged).
2. Hallinan JTPD, Zhu L, Yang K, Makmur A, Algazwi DAR, Thian YL, Lau S, Choo YS, Eide SE, Yap QV, Chan YH, Tan JH, Kumar N, Ooi BC, Yoshioka H, Quek ST. Deep Learning Model for Automated Detection and Classification of Central Canal, Lateral Recess, and Neural Foraminal Stenosis at Lumbar Spine MRI. *Radiology*. 2021;300(1):130–138. doi:10.1148/radiol.2021204289.

## Where things are

| Task | Kaggle notebook (version) | Code | Local copy |
|---|---|---|---|
| 1 Data | `kaggle-phase2-task1-data` v1 | `stage2_data.py` | – |
| 2 Model | – (unit tests) | `stage2_model.py`, `stage2_losses.py` | – |
| 3 Loop | `kaggle-phase2-train` v2 | `train_stage2.py`, `run_stage2_parallel.py` | `outputs/phase2_task3/` |
| 4 Losses | `kaggle-phase2-train` v3, `kaggle-phase2-task4-s2` v1, `kaggle-phase2-task4-compare` v1 | `compare_losses.py` | `outputs/phase2_task4/` |
| 5 nnU-Net | `kaggle-phase2-task5-nnunet` v1, `kaggle-phase2-task5-compare` v1 | `compare_localizer.py` | `outputs/phase2_task5/` |
| Calibration | `kaggle-phase2-calibration` v1 | `calibration.py`, `calibrate_stage2.py` | `outputs/phase2_calibration_kaggle/` |
| 6 Test | `kaggle-phase2-task6-rehearsal` v1, `kaggle-phase2-task6-baseline-val` v1, `kaggle-phase2-task6-test` v1 | `final_eval.py`, `predict_stage2.py`, `freeze_final.py`, `eval_final.py` | `outputs/phase2_task6/test/` (Kaggle), `test_local/` (with ablations) |
| After test (18 Dec) | – (local; reads the saved predictions only) | `post_test_extras.py` | `outputs/phase2_task6/post_test/`; `data/calibration/lumbarnet25_temperature.json` |
