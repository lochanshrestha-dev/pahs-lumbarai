# Plan: the frozen pipeline on the RSNA hidden test set

**Status: DRAFT, 18 December 2026. Not signed. The MIRA route is closed: the MIRA file holds no hidden test set (checklist result under Data). Amendment 1 replaces it with a Kaggle late submission. No hidden-test image or label was ever downloaded or read, by either route.**
*MIRA route (closed 18 Dec 2026, kept for the record).* Timing, as it happened: the MIRA download link is dated 18 Dec 2026 02:42 UTC; this plan was first committed at 02:44 UTC (7ffc75c), so the access request came before the plan, not after. Nothing from the release had been seen when it was written. Only the zip's table of contents (file names and sizes) was ever read, to run the checklist under Data; no file in the zip was opened, extracted or downloaded, and the checklist showed it holds no hidden test set. So every choice below is still fixed before any hidden-test data is seen. The link is a credential (valid to 25 Dec 2026): it never goes into the repo or into notebook code, only into a Kaggle secret. Once the PI signs, nothing here changes; any later change is a new, dated amendment that says why.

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

**Checklist result, 18 Dec 2026** (`kaggle-hidden-test-toc` v2, a1989b3, CPU; table of contents only, 28.5 MB of 29.9 GB read, no member file opened; local copy `outputs/hidden_test_toc/`). The file behind the MIRA link (`rsna-2024-lsdd.zip`) is the Kaggle competition package, not the hidden test set: 1,975 training studies (all 1,975 in `train.csv`), one test study (44036939, the competition's single example), and `train.csv`, `train_label_coordinates.csv`, `train_series_descriptions.csv`, `test_series_descriptions.csv` (136 bytes), `sample_submission.csv`. 1 study not in `train.csv` against 716 expected, no overlap. **Item 1 fails: no test labels and no hidden-test images in this file, so the plan stops here** until a release that holds them is found on MIRA, when the checklist is run again on it.

## What is frozen

Everything comes from the signed Phase 2 freeze. Nothing is retrained, retuned or refitted.

| Part | Frozen version |
|---|---|
| Localizer | nnU-Net from `kaggle-phase1-task5-train` (fold 0, `checkpoint_final`, 250 epochs); SHA-256 (`kaggle-hidden-test-hashes` v1, 18 Dec 2026, on the task5-train output last run 8 Dec, before Task 6 and the test crops): `fold_0/checkpoint_final.pth` `80691b36…8d88d`, `plans.json` `2892eb38…5e0`, `dataset.json` `6d6c2249…0b10d`; full hashes in `outputs/hidden_test_hashes/nnunet_model_sha256.json` and below |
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
- **Comparison:** the exact private-leaderboard scores of the top teams, copied from the Kaggle leaderboard into this file **before any hidden-test data is read** (taken 18 Dec 2026 with the Kaggle CLI, 1.7.4.5). Lower is better. Snapshots in `data/leaderboard/`: `private_top20_cli_2026-12-18.csv` (the CLI shows only the top 20 of the private leaderboard; SHA-256 `c502a3d4…`) and `public_full_2026-12-18.csv` (all 1,875 teams, public leaderboard; SHA-256 `eae024a6…`):

  | Place | Team | Private score |
  |---|---|---|
  | 1 | Avengers | 0.388936 |
  | 2 | IanPan-Kevin-Yuji-Bartley | 0.389591 |
  | 3 | SonySpine | 0.391374 |
  | 4 | SPINE CHART | 0.398424 |
  | 5 | Two people | 0.399791 |
  | 10 | Preferred Spine | 0.406792 |
  | 20 | Enzo Walter | 0.438309 |

  We report the place our score would have taken on the final private leaderboard. If it falls below 20th, the place needs the full private leaderboard, which the CLI does not give: it is saved from the competition page (Leaderboard → Private) into the same folder, with its SHA-256 recorded here, **before** the hidden-test labels are read. If it can't be saved, we report "below 20th (0.438309)" and no place. The 272 public studies are placed on the full public leaderboard above in the same way.

**Secondary, all reported:**
- The 272 public studies, the same way.
- Raw (unscaled) probabilities.
- Macro QWK over 25 outputs, pooled QWK, Gwet's AC1 for Moderate-or-worse, Severe AUC, and the L4–L5 canal false-positive rate. These use the frozen highest-probability grades and the frozen Severe thresholds.
- 95% CIs from 2,000 patient-level bootstrap resamples.
- **Exploratory:** the 3-seed probability average, temperature-scaled.

**Studies the pipeline can't process** (no sagittal series, no disc found, any error) still need a prediction, because the metric scores every label. They get the training-set class frequencies per condition, fixed now. Every such study is listed, and the score is also given without them.

## Later models

This plan covers the Phase 2 frozen nnU-Net arm only. Any later model (ViT branch, ensembles, anything trained after 18 Dec 2026) goes on the hidden test set only through a separate, dated amendment, signed by the PI before that model is run on it. The amendment fixes the model, its checkpoints and its calibration on validation first, and the result is reported as a second look at the hidden test set, beside this one.

## What will not happen

- No retraining, fine-tuning, temperature refit or threshold change after any hidden-test data is seen.
- No choice in the Phase 2 report or in the PAHS work is changed because of these results.
- No selective reporting: every number listed above is reported, whatever it shows.

## Caveats to state in the paper

- The challenge teams trained on all 1,975 public studies; our grader saw 1,383.
- They trained directly on this metric and ensembled many models; ours is one model per seed, trained for grading, with calibration added afterwards.
- Our pipeline was designed to run on two free T4 GPUs.
- Our model and plan were fixed before seeing this data. The teams' final submissions were chosen with feedback from the public leaderboard.

Full nnU-Net hashes (checked by the submission notebook):
```
80691b363c740a3c6108be7f8f9a69b2afbcd2346fc0eedcd49122eee118d88d  fold_0/checkpoint_final.pth
2892eb381614515f917463860f7e57e8baa31e548aeea10a191c7a43858a45e0  plans.json
6d6c22498e6cb390b6eb4c22085572a1a2e044e70db57f62e7b24bec0fc0b10d  dataset.json
```

## Amendment 1 (18 Dec 2026): Kaggle late submission instead of a download

**Why.** The MIRA release is the competition package (checklist result under Data), and the PI found no other dataset on MIRA. The hidden test set can be reached only through Kaggle: the competition still takes late submissions, which Kaggle runs on its own copy of the hidden test images and scores with the official metric. Late scores are not placed on the leaderboard but are on the same studies and metric.

**What changes.**
- *Data.* No hidden-test image or label ever reaches us. Kaggle runs our notebook offline on the hidden `test_images`; we get back one public score (272 studies) and one private score (444) per submission. The storage and checklist rules above no longer apply.
- *Submissions, fixed now.* Exactly four:

  | # | What | Role |
  |---|---|---|
  | S1–S3 | nnU-Net arm, dwce, seed 42 / 43 / 44, each with its frozen temperature | **primary**: mean of the three private scores; each seed's score and the public scores also reported |
  | S4 | the same three models, temperature-scaled probabilities averaged | exploratory |

  Raw (unscaled) probabilities are not submitted: each would cost a submission and the raw log loss is already reported on our own test split.
- *Failed submissions.* A submission that returns an error instead of a score may be fixed and resubmitted. A fix may touch only the offline packaging or the reader for Kaggle's layout, never a frozen part (table above). A submission that returns a score is final and is never resubmitted. Every attempt is logged in this file: date, commit, notebook version, status, score.
- *Dropped, since labels never reach us:* QWK, pooled QWK, AC1, Severe AUC, L4–L5 false-positive rate, bootstrap CIs, the score without failed studies and the list of failed studies. Studies the pipeline can't process still get the training-set class frequencies per condition (unchanged).
- *Code.* The notebook runs with internet off: the repository at the signed commit, the pinned packages (wheels), the nnU-Net model, the three Stage 2 checkpoints and the frozen files are attached as private Kaggle datasets, and their SHA-256 hashes are checked in the notebook against `freeze.json`, `stage2_temperatures.json`, the nnU-Net hashes in the frozen-parts table and the hash of the wheels bundle (*recorded here before signing*); any mismatch stops the notebook before a prediction is made. The only new code is a mode that takes the study list from `test_images` instead of the split manifest and runs the nnU-Net arm without labels. **Before any submission**, the same notebook, pointed at our own 296 test studies, must reproduce the Phase 2 nnU-Net test bundles and predictions exactly (predictions only; no metric is computed), and it must write a valid `submission.csv` for the competition's single example study.
- *Runtime.* A scoring run that times out counts as a failed submission. **A fix for a timeout may not change any prediction: any fix must still reproduce our 296 test-study predictions exactly.** So nnU-Net settings (test-time mirroring, tile step size, checkpoint) and every Stage 2 setting stay as frozen; only packaging, I/O and parallelism may change. Before the first submission, the reproduction run on our 296 studies is timed end to end and scaled to the hidden test's study count; the estimate and Kaggle's limit are recorded here. For reference, segmentation alone took 1.25 h for 296 studies (`kaggle-phase1-test-crops` v4, one T4).
- *Comparison.* Unchanged: the top-20 private scores above. The full private leaderboard (needed if our score falls below 20th) is saved before the first submission, not after.

## Submission log

| Date | # | Commit | Notebook version | Status | Public | Private |
|---|---|---|---|---|---|---|

## Sign-off

PI: ______________________  Date: ____________  Commit: ____________
