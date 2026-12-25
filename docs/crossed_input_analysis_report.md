# Crossed-input analysis report

**Signed off by the PI, 25 December 2026.**

This is the write-up (Task 5) of `crossed_input_analysis_plan.md`, signed on 25 December 2026. It uses public RSNA LumbarDISC data only.

**It is exploratory, not adjusted for multiple testing, on validation only, and was planned and run after the test evaluation of 17 December 2026 and after the cropping analysis.** The test set and the RSNA hidden test stayed closed.

**Summary**
- **Main result.** Models trained on reference crops scored lower on automatic crops than on reference crops: A − C, macro QWK +0.087 (+0.059 to +0.111). "The loss is above 0.05."
- **Retraining.** B − C was +0.012 (−0.011 to +0.034). "Little difference: retraining adds little."
- **These two are not independent findings.** They are linked by arithmetic through A − B, which was already known.
- **Descriptive only.** D − B was −0.007 (−0.030 to +0.015). No claim rests on it.

## Question

How much grading agreement is lost when a model trained on expert crops is given automatic crops, with no retraining?

## What was compared

| Name | Model trained on | Applied to | Runs |
|---|---|---|---|
| A | reference crops | reference crops | 3, reused |
| B | automatic crops | automatic crops | 3, reused |
| **C** | reference crops | automatic crops | 3 new predictions, **main** |
| D | automatic crops | reference crops | 3 new predictions, secondary |

- **Crops:** reference crops are placed at the RSNA coordinates, and automatic crops at the discs found by nnU-Net.
- **Models:** no model was trained. The six saved EfficientNet-B4 models (seeds 42 / 43 / 44 in each pathway) were used as frozen in `data/final_eval/freeze.json`.
- **Validation:** 296 studies, 7,286 labels, 438 of them Severe. Intervals are 95%, from 2,000 paired bootstrap resamples of studies, on seed means.
- **Complete-stack repeat:** the same analysis on the 1,405 of 1,480 study-levels (7,019 labels) with all four image stacks in both pathways.

## Macro QWK comparisons

| | Comparison | All labels | Complete-stack repeat | Plan's reading, the same in both analyses |
|---|---|---|---|---|
| **Main** | **A − C** | **+0.087 (+0.059 to +0.111)** | +0.084 (+0.055 to +0.109) | "the loss is above 0.05" |
| Secondary | B − C | +0.012 (−0.011 to +0.034) | +0.011 (−0.013 to +0.033) | "Little difference: retraining adds little" |
| Secondary | D − B | −0.007 (−0.030 to +0.015) | −0.008 (−0.031 to +0.015) | None: descriptive only, no claim rests on it |
| Already known | A − B | +0.075 (+0.045 to +0.102) | +0.073 (+0.044 to +0.099) | None: shown for the arithmetic below |

- **A − C** is the loss when a model trained on reference crops is given automatic crops. The 0.05 is used only as a reference value. The protocol set it for the gap between separately trained models, so no protocol rule applies here.
- **B − C** is what retraining on automatic crops gains. It is read with the 0.04 margin of the cropping analysis.
- **D − B** is positive when models trained on automatic crops do better on reference crops.

### The comparisons are linked

A − C = (A − B) + (B − C). With all labels, 0.087 = 0.075 + 0.012. A − B was known before this analysis, so **A − C and B − C are not independent findings**. A − C and A − B were not tested against each other, and this report makes no claim about which is larger.

## Scores by combination

### All labels

| Combination | Macro QWK | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|---|
| A, reference models on reference crops | 0.552 (0.504 to 0.587) | 0.914 (0.895 to 0.925) | 0.568 (0.517 to 0.613) | 0.962 (0.956 to 0.967) |
| B, automatic models on automatic crops | 0.477 (0.433 to 0.508) | 0.895 (0.877 to 0.908) | 0.547 (0.496 to 0.594) | 0.953 (0.946 to 0.959) |
| C, reference models on automatic crops | 0.465 (0.422 to 0.495) | 0.898 (0.880 to 0.911) | 0.540 (0.488 to 0.586) | 0.955 (0.948 to 0.961) |
| D, automatic models on reference crops | 0.470 (0.425 to 0.502) | 0.899 (0.879 to 0.911) | 0.536 (0.484 to 0.582) | 0.954 (0.948 to 0.961) |

### Complete-stack repeat

| Combination | Macro QWK | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|---|
| A, reference models on reference crops | 0.551 (0.500 to 0.586) | 0.915 (0.894 to 0.926) | 0.567 (0.517 to 0.610) | 0.961 (0.954 to 0.966) |
| B, automatic models on automatic crops | 0.478 (0.434 to 0.508) | 0.897 (0.877 to 0.909) | 0.549 (0.498 to 0.596) | 0.951 (0.945 to 0.958) |
| C, reference models on automatic crops | 0.467 (0.424 to 0.498) | 0.899 (0.881 to 0.914) | 0.542 (0.489 to 0.589) | 0.954 (0.947 to 0.961) |
| D, automatic models on reference crops | 0.470 (0.423 to 0.504) | 0.901 (0.879 to 0.913) | 0.537 (0.487 to 0.583) | 0.953 (0.946 to 0.959) |

Severe sensitivity and specificity are pooled over all 25 outputs, at the highest-probability grade.

## Differences in Severe AUC, sensitivity and specificity

The signed reading rules cover macro QWK only, so none is applied here.

### All labels

| Comparison | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|
| A − C (main) | +0.016 (+0.003 to +0.023) | +0.028 (−0.005 to +0.058) | +0.007 (+0.003 to +0.010) |
| B − C | −0.003 (−0.012 to +0.005) | +0.008 (−0.024 to +0.040) | −0.002 (−0.005 to +0.001) |
| D − B (descriptive only) | +0.004 (−0.008 to +0.013) | −0.011 (−0.043 to +0.018) | +0.002 (−0.002 to +0.005) |
| A − B (already known) | +0.019 (+0.008 to +0.028) | +0.021 (−0.015 to +0.055) | +0.009 (+0.006 to +0.012) |

### Complete-stack repeat

| Comparison | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|
| A − C (main) | +0.015 (+0.002 to +0.023) | +0.025 (−0.005 to +0.056) | +0.006 (+0.003 to +0.010) |
| B − C | −0.003 (−0.012 to +0.004) | +0.007 (−0.025 to +0.040) | −0.003 (−0.006 to 0.000) |
| D − B (descriptive only) | +0.004 (−0.007 to +0.013) | −0.011 (−0.045 to +0.020) | +0.001 (−0.002 to +0.005) |
| A − B (already known) | +0.018 (+0.007 to +0.027) | +0.018 (−0.017 to +0.055) | +0.009 (+0.006 to +0.013) |

## Macro QWK by level

Seed means, all labels. **No intervals were computed by level**, so differences between levels or combinations here support no claim.

| Combination | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| A, reference models on reference crops | 0.528 | 0.550 | 0.569 | 0.610 | 0.504 |
| B, automatic models on automatic crops | 0.444 | 0.471 | 0.519 | 0.549 | 0.403 |
| C, reference models on automatic crops | 0.362 | 0.465 | 0.531 | 0.547 | 0.419 |
| D, automatic models on reference crops | 0.393 | 0.459 | 0.522 | 0.551 | 0.425 |

## Results by seed

All labels. No intervals were computed by seed.

| Combination | Seed | Macro QWK | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|---|---|
| A, reference models on reference crops | 42 | 0.541 | 0.921 | 0.594 | 0.958 |
| A, reference models on reference crops | 43 | 0.559 | 0.910 | 0.557 | 0.961 |
| A, reference models on reference crops | 44 | 0.557 | 0.912 | 0.553 | 0.966 |
| B, automatic models on automatic crops | 42 | 0.468 | 0.899 | 0.550 | 0.957 |
| B, automatic models on automatic crops | 43 | 0.480 | 0.890 | 0.521 | 0.960 |
| B, automatic models on automatic crops | 44 | 0.483 | 0.897 | 0.571 | 0.941 |
| C, reference models on automatic crops | 42 | 0.469 | 0.897 | 0.546 | 0.953 |
| C, reference models on automatic crops | 43 | 0.474 | 0.902 | 0.555 | 0.953 |
| C, reference models on automatic crops | 44 | 0.452 | 0.894 | 0.518 | 0.960 |
| D, automatic models on reference crops | 42 | 0.478 | 0.906 | 0.546 | 0.956 |
| D, automatic models on reference crops | 43 | 0.477 | 0.899 | 0.518 | 0.964 |
| D, automatic models on reference crops | 44 | 0.454 | 0.892 | 0.543 | 0.943 |

## Limits

The first six were fixed in the plan before C and D were predicted.

1. **Stopping points.** Each model's stopping point was chosen on validation, using its own crops. A and B are therefore slightly favoured over C and D, so A − C and B − C may be overestimated. B is slightly favoured because its stopping point was chosen on automatic crops, so D − B may be underestimated.
2. **The automatic crops are partly tuned to the expert points.** Their centres use fixed offsets learned from the RSNA coordinates of the training studies. A localizer without that step might lose more.
3. **The two sets of crops differ in more than position, and A − C includes all of it.** In validation, 23 stacks are missing only from the reference crops (22 of them midline T2) and 23 only from the automatic crops (15 of them axial). Where both have an axial stack, 4.6% come from a different series.
4. **Three seeds per pathway.** The intervals cover studies and not training runs.
5. **Validation only.** The result is not confirmed on the test set.
6. **Reported whatever it shows.** No model, temperature, threshold or crop was changed because of it.
7. **Exploratory and unadjusted.** There is one main comparison and two secondary ones, with no correction for multiple testing.
8. **Run after the test evaluation.** The validation scores of A and B, and the test scores of both pathways on their own crops, were already known when the plan was written.

## How it was run

- **Plan:** signed and pushed at cd17f46, before any code was written.
- **Code:** both scripts were tested on synthetic data and pushed at 0a1a9aa, before anything was predicted. They were not changed afterwards.
- **Rehearsal (Task 2):** passed, 25 of 25 checks. The six checkpoints and saved predictions matched `freeze.json`, and all six models gave back prediction files identical to the saved ones (`kaggle-crossed-task2` version 1).
- **Predicting C and D (Task 3):** passed, 19 of 19 checks, with the same commit, Kaggle image (`fc720c15…`), GPU type (Tesla T4) and software versions as Task 2. The log showed counts, checks and file hashes only (`kaggle-crossed-task3` version 1).
- **Hashes:** those of the six new files were recorded in the plan and pushed at af8700b, before any score was calculated.
- **Comparison (Task 4):** run once, on 25 December 2026, with `scripts/compare_crossed.py`. All 7 checks passed, and A and B gave 0.552 and 0.477 before C and D were read. Nothing was rerun.

## Where things are

- Plan and prediction-file hashes: `crossed_input_analysis_plan.md`.
- Notebooks: `notebooks/kaggle_crossed_task2.ipynb` and `notebooks/kaggle_crossed_task3.ipynb`.
- Result tables: `outputs/crossed_compare/` (local, not in the repository).

## Sign-off

**Signed off by the PI, Dr. Lochan Shrestha, 25 December 2026.**
