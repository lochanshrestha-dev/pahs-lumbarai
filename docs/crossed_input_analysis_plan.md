# Plan: reference models applied to automatic crops

**Status: SIGNED by the PI, 25 December 2026.**

For the public-data paper (Journal of Imaging Informatics in Medicine). Public RSNA LumbarDISC data only.

**When this is run.** After the test evaluation of 17 Dec 2026 and after the cropping analysis. The validation scores of both pathways on their own crops are already known. It is exploratory and unadjusted, and it changes no earlier decision. The paper must say this.

## Question

How much grading agreement is lost when a model trained on expert crops is given automatic crops, with no retraining?

The localization cost in the paper compares two models, each trained and tested on its own crops. A model published with expert crops would meet automatic crops for the first time in use. That loss has not been measured here.

## Data

Validation only: 296 studies, 7,286 labels, fixed split. **The 296-study test set and the RSNA hidden test stay closed.** No run in this analysis opens the test set.

## Combinations

No model is trained. The six saved models (dwce loss, seeds 42 / 43 / 44 in each pathway) are used as frozen in `data/final_eval/freeze.json`.

| Name | Model trained on | Applied to | Macro QWK | Status |
|---|---|---|---|---|
| A | reference crops | reference crops | 0.552 | known |
| B | automatic crops | automatic crops | 0.477 | known |
| **C** | reference crops | automatic crops | unknown | **new, main** |
| D | automatic crops | reference crops | unknown | new, secondary |

## Analysis

Seed means and 2,000 paired bootstrap resamples of studies (`bootstrap.paired_bootstrap`, seed 42), as in the cropping analysis.

- **Main comparison (one): A − C, macro QWK.** This is the loss when a model trained on expert crops is given automatic crops.
- **Secondary: B − C.** What retraining on automatic crops gains.
- **Secondary: D − B.** Whether a model trained on automatic crops does better or worse on expert crops. Positive means better on expert crops.
- **Also reported for C and D:** QWK by level, Severe AUC, and pooled Severe sensitivity and specificity at the highest-probability grade, and results by seed.
- **Repeated** on study-levels with all four stacks in both pathways.

**These comparisons are linked by arithmetic.** A − C = (A − B) + (B − C), and A − B is already known: 0.075 (95% interval 0.045 to 0.102). So A − C and B − C are not independent findings, and the paper must say so. C would have to score at least 0.025 above B for A − C to be 0.05 or less.

### How the results will be read (fixed now)

**A − C** is reported with its interval:

| 95% interval of A − C | Reading |
|---|---|
| Wholly above 0.05 | "the loss is above 0.05" |
| Includes 0.05 but not zero | "a loss is shown, but whether it exceeds 0.05 is not resolved" |
| Above zero and wholly below 0.05 | "a loss is shown, and it is below 0.05" |
| Includes zero | "no loss is shown", with the interval given. If its upper end is above 0.05, add "a loss above 0.05 is not excluded" |
| Wholly below zero | "the reference models scored higher on automatic crops than on reference crops" |

0.05 is used only as a reference value. The protocol set it for the gap between separately trained models, so no protocol rule applies here.

**B − C** uses the 0.04 margin of the cropping analysis:

| B − C | Reading |
|---|---|
| At least 0.04, interval above zero | Retraining on automatic crops improves agreement on them |
| Below 0.04, interval above zero | A small gain, no larger than retraining noise can produce |
| Interval includes zero, upper end below 0.04 | Little difference: retraining adds little |
| Interval includes zero, upper end 0.04 or more | Inconclusive |
| Interval below zero | The reference models do better on automatic crops than the retrained models |

**D − B** is descriptive only. No claim rests on it.

### Limits fixed now

- Each model's stopping point was chosen on validation, using its own crops. A and B are therefore slightly favoured over C and D, so A − C and B − C may be overestimated. B is slightly favoured because its stopping point was chosen on automatic crops, so D − B may be underestimated.
- The automatic crops are partly tuned to the expert points. Their centres use fixed offsets learned from the RSNA coordinates of the training studies. A localizer without that step might lose more.
- The two sets of crops differ in more than position, and A − C includes all of it. In validation, 23 stacks are missing only from the reference crops (22 of them midline T2) and 23 only from the automatic crops (15 of them axial). Where both have an axial stack, 4.6% come from a different series.
- The intervals cover studies and not training runs. There are three seeds per pathway.
- The result is not confirmed on the test set.
- It is reported whatever it shows. No model, temperature, threshold or crop is changed because of it.

## Tasks and checks

1. **Code (local).** Add an option to `scripts/predict_stage2.py` to choose the input crops separately from the model, allowed on validation only and only for the six frozen models. With the option:
   - each combination has its own output folder, so C and D cannot overwrite A and B;
   - the log records the model's training crops and the input crops separately;
   - for C and D, the comparison with the saved predictions is skipped, and only counts and checks are printed.

   The script also checks the checkpoint and saved prediction hashes against `freeze.json` before any prediction. The comparison script for Task 4 is written and tested on synthetic data now.

   *Check:* unit tests pass, and the option stops with an error if the test partition is requested. Both scripts are committed and pushed before Task 2.
2. **Rehearsal (Kaggle GPU).** Predict A and B again with the new code.
   *Check:* before any prediction, the SHA-256 of all six checkpoints and their saved validation predictions are as in `freeze.json`. Then all six models reproduce their saved validation predictions within the existing tolerances (`PROB_TOL` 0.01, `QWK_TOL` 0.002). **If any model fails, stop and report, before C or D is predicted. The tolerances are not changed.**
3. **Predict C and D (Kaggle GPU).** Same commit, GPU type and Kaggle image as Task 2 (T4, image `fc720c15…`, as in the cropping runs). If any of these differs, stop before predicting.
   *Check:* 7,286 labels for each model, no missing values, checkpoint SHA-256 as in `freeze.json`, and the input crops confirmed as those of the other pathway. **The log prints counts and checks only. No score or comparison is shown until Task 4.** The SHA-256 of the six new prediction files are recorded in this plan, below the signature, and pushed before Task 4.
4. **Comparison (CPU).** Run once, with the script pushed in Task 1.
   *Check:* the six new files have the recorded hashes, and A and B give 0.552 and 0.477, before C and D are read.
5. **Short report** for the PI's signature. The paper is updated only after it is signed.

Use the saved crop sets already on Kaggle. No competition file is downloaded to the Mac for this.

## Sign-off

**Signed off by the PI, Dr. Lochan Shrestha, 25 December 2026.**

## Task 3 file hashes (recorded 25 December 2026, before Task 4)

Kaggle notebook `kaggle-crossed-task3` version 1, commit 0a1a9aa. SHA-256 of each `predictions.csv`. C and D have not been scored.

| Combination | Seed | SHA-256 |
|---|---|---|
| C | 42 | `7f8cfe28c866b5c3def8246907d37586b44c5e1d031618792498f6a3ba728fa4` |
| C | 43 | `d34905be2dde78537634e265e618d3262f949f1776d9fb05661411ac37663f9a` |
| C | 44 | `3762b5320a8f8a32896930f0871699ea0360631e92844b859b4e1b56eaea8d17` |
| D | 42 | `101c6343af675f7135d88ef8acf60c0a1e92e5f6e810d7e474a9438099be9b8d` |
| D | 43 | `992fd12874b93e95c5acda807f9eb579dda0a64f3d791f86a470a35d916110d1` |
| D | 44 | `1bc4de3b4ace1d7aba586170b6d35353a04b20d695927be79553b79dfff7ca93` |
