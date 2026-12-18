# Plan: the frozen pipeline on the RSNA hidden test set

**Status: DRAFT, 18 December 2026. Not signed. No data requested yet.**
This plan is written and committed before any access request, so every choice below is fixed before a single hidden-test image or label has been seen. Once the PI signs, nothing here changes; any later change is a new, dated amendment that says why.

## Why

The RSNA 2024 challenge teams were ranked on a hidden test set we have never used. Our Phase 2 test numbers come from our own 296-patient split, with single annotations, so they can't be set against the leaderboard. Running the frozen pipeline on the hidden test set gives:

1. **A true comparison with the challenge teams:** same patients, same metric.
2. **A second, independent test set** with cleaner labels: test studies were annotated again until two annotators agreed (Richards et al., LumbarDISC data paper).

This is post-freeze work and is labelled exploratory everywhere. It does not touch our own test split, which stays closed for any choice.

## Data

- **Source:** the full LumbarDISC release on RSNA MIRA (`mira.rsna.org/dataset/6`, controlled-access AWS bucket). Use is non-commercial research only, and the data may not be shared or redistributed.
- **Studies:** the challenge's hidden test set, 272 public-leaderboard and 444 private-leaderboard studies (split as published by Richards et al.). Nothing else from the release is used.
- **Storage:** a private Kaggle dataset or the PAHS workstation only. Never a public dataset, never committed to the repo.
- **Before any image is read, confirm and record in this file:**
  1. the test labels are in the release (if they are not, this plan stops here);
  2. the list of public and private studies;
  3. no study overlaps with the 1,975 in the competition `train.csv` (any overlap is dropped and reported).

## What is frozen

Everything comes from the signed Phase 2 freeze. Nothing is retrained, retuned or refitted.

| Part | Frozen version |
|---|---|
| Localizer | nnU-Net from `kaggle-phase1-task5-train` (fold 0, `checkpoint_final`, 250 epochs) |
| Crop offsets | Task 6 train offsets, SHA-256 `e30fc849…` (`seg.offsets_sha256`) |
| Slice selection and bundles | Task 7 code, ±30 mm, as in the test-crop run |
| Grader | the three nnU-Net-arm dwce checkpoints (seeds 42 / 43 / 44) in `data/final_eval/freeze.json`, SHA-256 `362c77fc…` |
| Temperatures | `data/calibration/stage2_temperatures.json`, SHA-256 `e68166d8…` |
| Severe thresholds | as frozen in `freeze.json` |

**Code.** The run uses the commit recorded when this plan is signed. The only allowed change is a reader for the new data layout (paths, series descriptions). Before use, it must reproduce our own test-split bundles and predictions exactly when pointed at them.

**Arm.** The nnU-Net arm only, because it is fully automatic, like every challenge entry. The coordinate arm would need RSNA's test coordinates; if they are in the release it may be run as a separate, clearly labelled extra.

## What is measured

**Primary:** RSNA weighted log loss on the **444 private studies**, computed with the **official Kaggle metric code**. That means sample weights 1 / 2 / 4 and the any-severe-spinal term. The number reported is the mean of the three seeds, each with its frozen temperature.
- Before scoring, our `metrics.rsna_weighted_log_loss` is checked against the official code on our own validation predictions. If they differ, the official code is the one used.
- **Comparison:** the exact private-leaderboard scores of the top teams, copied from the Kaggle leaderboard into this file **before any data is requested**:

  | Place | Team | Private score |
  |---|---|---|
  | 1 | Avengers | *(fill in)* |
  | 2 | IanPan-Kevin-Yuji-Bartley | *(fill in)* |
  | 3 | SonySpine | *(fill in)* |
  | … | … | … |

  We report the place our score would have taken on the final private leaderboard.

**Secondary, all reported:**
- The 272 public studies, the same way.
- Raw (unscaled) probabilities.
- Macro QWK over 25 outputs, pooled QWK, Gwet's AC1 for Moderate-or-worse, Severe AUC, and the L4–L5 canal false-positive rate. These use the frozen highest-probability grades and the frozen Severe thresholds.
- 95% CIs from 2,000 patient-level bootstrap resamples.
- **Exploratory:** the 3-seed probability average, temperature-scaled.

**Studies the pipeline can't process** (no sagittal series, no disc found, any error) still need a prediction, because the metric scores every label. They get the training-set class frequencies per condition, fixed now. Every such study is listed, and the score is also given without them.

## What will not happen

- No retraining, fine-tuning, temperature refit or threshold change after any hidden-test data is seen.
- No choice in the Phase 2 report or in the PAHS work is changed because of these results.
- No selective reporting: every number listed above is reported, whatever it shows.

## Caveats to state in the paper

- The challenge teams trained on all 1,975 public studies; our grader saw 1,383.
- They trained directly on this metric and ensembled many models; ours is one model per seed, trained for grading, with calibration added afterwards.
- Our pipeline was designed to run on two free T4 GPUs.
- Our model and plan were fixed before seeing this data. The teams' final submissions were chosen with feedback from the public leaderboard.

## Sign-off

PI: ______________________  Date: ____________  Commit: ____________
