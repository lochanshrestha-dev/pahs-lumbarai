# Objective 7 report: ViT branch and benchmark ensembles

**Signed off by the PI, 23 December 2026.**

This is the write-up (Task 7) of `objective7_plan.md`, signed on 20 Dec 2026. It is a benchmark on public data only (RSNA LumbarDISC). No PAHS data was used, and our 296-study test split was not touched. Every comparison is exploratory and unadjusted (protocol v5, Section 5).

**Summary**
- **Validation.** The ViT arm scored higher than the EfficientNet-B4 arm on the same nnU-Net crops: macro QWK 0.536 against 0.477 (+0.059, 95% CI +0.034 to +0.082).
- **RSNA hidden test.** The three-ViT ensemble scored 0.526 on the private studies, against 0.603 for the three-B4 ensemble (weighted log loss, lower is better).
- **Mixing the two did not help.** All six models together scored 0.538, slightly worse than the three ViTs alone.
- **The two arms differ in two ways,** the encoder and the peak learning rate. The gain belongs to both together, not to the ViT architecture alone.
- **Still well behind the leaders.** The top three teams scored 0.389 to 0.391.
- **Nothing is adopted here.** Under protocol v5 the deployable model is still the single EfficientNet-B4.

## What was compared

| Name | Models | Hidden-test submission |
|---|---|---|
| B4 arm | three EfficientNet-B4 seeds from Phase 2 (42 / 43 / 44), nnU-Net crops | S1–S3, one seed each |
| ViT arm | three ViT-S/16 seeds (42 / 43 / 44), same crops | none (single ViTs were not submitted) |
| E1 | the three B4 seeds averaged | S4 |
| E2 | the three ViT seeds averaged | S5 |
| E3 | all six averaged | S6 |

- **ViT:** `vit_small_patch16_224.augreg_in21k_ft_in1k`, about 22 million parameters. The 128-pixel crops are enlarged to 224 inside the model.
- **Same in both arms:** crops, split, loss (dwce), class weights, augmentation, batch size, stopping rule and the rest of the network.
- **Different:** the encoder, and the peak learning rate (6.25e-5 for the ViT, 3e-4 for the B4). The ViT rate was fixed before any training and was not tuned.
- **Ensembles:** equal-weight averages of temperature-scaled probabilities, each model with its own frozen temperature. The members and weights were fixed before any ViT was trained.
- **Training:** all three ViT runs stopped early, with best epochs 13, 13 and 18.

## Validation results

296 studies, 7,286 labels. Intervals are from 2,000 paired bootstrap resamples of studies. These figures lean optimistic for every model, because validation also set the stopping points and the temperatures.

### ViT arm against B4 arm (mean ± SD of three seeds)

| | B4 | ViT | ViT − B4 (95% CI) |
|---|---|---|---|
| Macro QWK | 0.477 ± 0.008 | 0.536 ± 0.008 | +0.059 (+0.034 to +0.082) |
| QWK, L2–L3 to L4–L5 | 0.513 ± 0.018 | 0.564 ± 0.008 | +0.051 (+0.028 to +0.077) |
| Severe AUC | 0.895 ± 0.005 | 0.927 ± 0.002 | +0.032 (+0.022 to +0.043) |
| RSNA log loss, raw | 0.937 ± 0.207 | 0.637 ± 0.090 | −0.301 (−0.352 to −0.244) |
| RSNA log loss, temperature-scaled (cross-fitted) | 0.553 ± 0.008 | 0.495 ± 0.005 | −0.058 (−0.080 to −0.035) |

Macro QWK by seed (42 / 43 / 44): B4 0.468 / 0.480 / 0.483, ViT 0.527 / 0.539 / 0.542. Every ViT seed scored above every B4 seed.

### Ensembles

| | E1 (3 B4) | E2 (3 ViT) | E3 (all six) | E2 − E1 (95% CI) | E3 − E1 (95% CI) |
|---|---|---|---|---|---|
| Macro QWK | 0.510 | 0.555 | 0.560 | +0.045 (+0.011 to +0.076) | +0.050 (+0.018 to +0.076) |
| QWK, L2–L3 to L4–L5 | 0.559 | 0.591 | 0.595 | +0.032 (+0.001 to +0.068) | +0.037 (+0.011 to +0.064) |
| Severe AUC | 0.917 | 0.936 | 0.937 | +0.018 (+0.008 to +0.031) | +0.020 (+0.014 to +0.027) |
| RSNA log loss, cross-fitted | 0.510 | 0.462 | 0.466 | −0.048 (−0.069 to −0.026) | −0.044 (−0.055 to −0.034) |

E2 and E3 are close on every measure. The plan did not include a direct E3 − E2 comparison, so no interval is given.

### QWK by level

| | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| B4, seed mean | 0.444 | 0.471 | 0.519 | 0.549 | 0.403 |
| ViT, seed mean | 0.482 | 0.474 | 0.595 | 0.623 | 0.506 |
| E1 | 0.446 | 0.527 | 0.554 | 0.594 | 0.427 |
| E2 | 0.464 | 0.498 | 0.627 | 0.647 | 0.538 |
| E3 | 0.517 | 0.515 | 0.622 | 0.649 | 0.496 |

The largest ViT gain is at L5–S1 (+0.103). At L2–L3 the two arms are about equal, and E2 is below E1 there. No intervals were computed by level.

### Agreement between seeds

- **Different seeds, same images.** Two B4 seeds gave different grades on 19.0% of labels on average, and two ViT seeds on 13.7%. Disagreements of two grades: 1.7% and 0.5%.
- **Same model, segmentation run again.** nnU-Net on a GPU varies very slightly from run to run. Across three pairs of runs, that changed 38 to 74 of 7,286 grades for a B4 seed and 2 to 7 for a ViT seed. This was a by-product of the hidden-test rehearsal, not a planned measure.

## RSNA hidden test

These are late submissions scored by Kaggle's own code, on 444 private and 272 public studies. Amendment 2 to `rsna_hidden_test_plan.md` was signed before either was sent. Both were a declared second look, after S1–S4 had been scored. Neither returned an error.

| Submission | Private | Public |
|---|---|---|
| S1–S3, mean ± SD of single B4 seeds (**primary result**) | 0.6533 ± 0.0092 | 0.5586 ± 0.0040 |
| S4: E1, three B4 | 0.6033 | 0.5156 |
| **S5: E2, three ViT** | **0.5255** | **0.4356** |
| **S6: E3, all six** | **0.5380** | **0.4539** |
| Top three teams | 0.389 / 0.390 / 0.391 | – |

- **S5 against S4** is the like-for-like comparison of the two arms, chosen by the PI before S5 was sent. S5 is lower by 0.078 private and 0.080 public, the same direction as on validation.
- **S6 against S5:** S6 is higher by 0.013 private and 0.018 public. On validation, E3's log loss was also slightly higher than E2's (0.466 against 0.462).
- **S6 against S4:** S6 is lower by 0.065 private and 0.062 public.
- **No intervals are possible,** because Kaggle returns only the score. The S5–S6 gap is small and should not be read as a clear difference.
- **The primary hidden-test result is unchanged:** 0.6533, the mean of the single B4 seeds.

## Limits to state in the paper

1. **Two changes at once.** The ViT and B4 arms differ in encoder and learning rate, so the encoder's own effect is not known.
2. **Benchmark run after the main evaluation.** The B4 results on our test split and S1–S4 were known before the ViT was trained.
3. **No result on our own test split.** The ViT and the ensembles have validation and hidden-test results only.
4. **Validation is optimistic,** as noted above.
5. **One dataset and one crop pathway.** Everything here uses nnU-Net crops on RSNA data. The coordinate crops were not tried with the ViT.
6. **The top teams are context, not a matched comparison.** They could tune against the public leaderboard. Our models, ensembles and plan were fixed before S5 and S6 were scored, but the leaderboard and S1–S4 scores were already known.
7. **The intervals understate the uncertainty.** The bootstrap intervals resample studies only. They do not include variation between training runs, and there are only three seeds per arm.

## Protocol deviation

This is deviation 2 in `protocol_deviations.md`. Protocol step 5 (the ViT branch and ensembles) was meant to come before the single test evaluation, and on the coordinate crops. It ran after that evaluation, on the nnU-Net crops, because no Phase 2 decision depended on it and nnU-Net is the PAHS pathway. The paper must say so, and must say that these results do not enter the H1 / H2 analysis.

## Checks that did not go to plan

All are recorded in `objective7_plan.md`.
- **Repeat-loss check failed for ViT seed 43** in the smoke run. The first five training losses matched, then drifted by up to 0.0036. The PI accepted this on 21 Dec, because arms are compared on seed means. The tolerance was not changed.
- **Training started before a condition was met.** The PI had asked for an exact match between three prediction files. One differed by up to 8.3e-7, and Claude started training instead of stopping to report. The PI let it run, and set the regenerated predictions as the reference. In the final runs the files matched exactly.
- **Two library versions.** The ViTs were trained with timm 1.0.30 and scored with 1.0.22. The PI accepted this only if the GPU rehearsal reproduced all six models exactly, and it did.
- **First Kaggle rerun of the validation comparison failed** two exact checks in the last decimal place, because of how an older pandas reads CSV files. After the fix, all 14 checks passed and the tables matched the local run byte for byte.

## Relation to PAHS

On 23 Dec 2026, before S6 was sent, the PI recorded an intention to propose E2 as the PAHS grader in protocol v6, with E1 as the main comparator, whatever S6 scored. S5 was already known. This is an intention, not an adoption, and it depends on a feasibility check on PAHS hardware. A 3-study test on a Mac was accepted on 23 Dec; the 20-study check has not started (`mac_feasibility.md`). The record, with the Severe-call results on validation, is in `protocol_v6_decisions.md`.

## For the supplement only

*Not for the abstract or main text.* Late submissions are not ranked by Kaggle. This is where each score would fall among 1,874 teams (teams with a strictly lower score, plus one).

| | Private | Public |
|---|---|---|
| S4 (E1) | 818 | 735 |
| S5 (E2) | 137 | 54 |
| S6 (E3) | 644 | 94 |

S5 and S6 are far apart in private place although their scores are close: 507 teams scored between them, 278 of them with the same score (0.532335).

## Where things are

- Plan and dated records: `objective7_plan.md`. Submissions and rehearsal: `rsna_hidden_test_plan.md`.
- Frozen models, temperatures and ensembles: `data/objective7/freeze.json` (signed 21 Dec 2026).
- Validation tables: `outputs/objective7_task5/`, from `scripts/compare_objective7.py`; the Kaggle rerun is in `outputs/objective7_task5_kaggle_v2/`.

## Sign-off

Signed off by the PI, Dr. Lochan Shrestha, 23 December 2026. Text as committed at 8bd608c; only the status line and this section changed with the signature.
