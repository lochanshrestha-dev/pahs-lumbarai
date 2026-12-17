# Task 6: choices frozen before the test set is read

**Status: signed off by the PI, Dr. Lochan Shrestha, 17 Dec 2026.** Freeze file SHA-256 `362c77fc…0ad007a2`. The exact values are in `data/final_eval/freeze.json`. The scripts refuse to open the test set without a signed file, and a signed file is never overwritten.

## What is run
- **Models:** six, already trained. Coordinate arm and nnU-Net arm, seeds 42, 43 and 44, distance-weighted cross-entropy, best validation epoch. Each is identified by the SHA-256 of its checkpoint.
- **Test data:** 296 studies, 7,285 labels, with the crops cut on 15 Dec 2026.
- **Baseline:** LumbarNet-25's saved test predictions.
- **Once:** predictions are made one time. Scoring can be repeated on the same saved predictions, without changing any choice below.

## How it is scored
- **Primary:** macro QWK over 25 outputs, highest-probability grade, mean of three seeds, against LumbarNet-25.
- **Co-primary:** L4–L5 canal false-positive rate, and macro Severe AUC.
- **Uncertainty:** paired bootstrap over patients, seed 42. 2,000 resamples for headline metrics; 1,000 for single outputs, which includes the L4–L5 false-positive rate.
- **H1:** macro QWK is higher than LumbarNet-25. **H2:** L4–L5 false-positive rate is lower. Each needs a 95% interval that excludes zero. Both are judged on the **coordinate arm** (PI, 17 Dec 2026); the nnU-Net arm is reported beside it.
- **Localization gap:** if nnU-Net is more than 0.05 below the coordinate arm, it is a headline limitation and there is no deployment recommendation.
- **Boundary levels:** L1–L2 and L5–S1 against L2–L3 to L4–L5, with L5–S1 also shown alone. nnU-Net is kept whatever the result (`protocol_deviations.md`).
- **Second operating point:** one Severe threshold per output, set on validation to reach 0.90 sensitivity, for both our models and LumbarNet-25. An output with no Severe case in validation stays on the highest-probability grade (2 of 25).
- **Calibration:** raw, and scaled with the temperatures frozen on 17 Dec 2026. The average of the three seeds is exploratory.
- **Restricted analysis:** outputs with at least 5 Severe cases in test.

## Known limits, stated now
- Seven of the 25 outputs have fewer than 5 Severe cases in validation, so their thresholds are unstable or missing.
- Validation results are optimistic for our models, because validation chose the epoch, the temperatures and the thresholds.
- LumbarNet-25's test results were known before this work (Phase 1 Task 3 reproduced them). No Stage 2 result on test has been seen.
- The level-shift review covered train and validation only, so there is no test result without level-shift studies.

## LumbarNet-25 ablations (PI, 17 Dec 2026, agreed before the rerun's result was seen)
Compared at the highest-probability grade only, because their validation predictions were not saved.
- **T2 + T1:** the published model's own test predictions (7,285 labels, 1,299 Severe calls, as in its training log).
- **T2-only:** the file from the PI's Kaggle run of 17 Dec 2026 reproduces the published run, so by the rule agreed beforehand it is used as the T2-only ablation. Macro QWK 0.3522, 1,054 Severe calls, and all 25 per-output QWK values equal the published training log to 3 decimals.

Files, by SHA-256: T2 + T1 `ea13b95e…bf7`, T2-only `c0237ba1…709` (local, `outputs/phase2_task6/ablations/`).
