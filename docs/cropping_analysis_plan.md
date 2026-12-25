# Plan: cropping vs localization (protocol Section 6.2)

**Signed by the PI, Dr. Lochan Shrestha, 23 December 2026.**

For the public-data paper (Journal of Imaging Informatics in Medicine). Public RSNA LumbarDISC data only.

**When this was run.** This analysis is planned and run **after** the test evaluation of 17 Dec 2026. The scores of arms 3 and 4 and of LumbarNet-25 are already known, on validation and on test. Only arms 1, 2 and 3L are unknown. It is exploratory and unadjusted (protocol Section 5), changes no earlier decision, and the paper must say all of this.

## Question

How much of the gain over the single-stage model comes from cropping to the disc, and how much from the rest of the new setup?

On validation, macro QWK is 0.274 for LumbarNet-25 (one model) and 0.477 for the nnU-Net arm (mean of three seeds), a gain of 0.203. Arm 1 splits that gain in two:
- **Cropping part** = arm 3 − arm 1.
- **The rest** = arm 1 − LumbarNet-25.

## Data

Train (1,383 studies) and validation (296 studies, 7,286 labels), fixed split. **The 296-study test set and the RSNA hidden test stay closed.** No script in this analysis passes `allow_test=True`.

## Arms

| Arm | In-plane view | Position comes from | Runs |
|---|---|---|---|
| 1. Uncropped | whole image, padded to a square | nothing | new, 3 seeds |
| 2. Naive crop | ±30 mm | average position in training data | new, 3 seeds |
| 3. nnU-Net crop | ±30 mm | the patient's own disc, found automatically | reused (Phase 2 Task 5) |
| 4. Coordinate crop | ±30 mm | the patient's own disc, from RSNA coordinates | reused (Phase 2 Task 4, dwce) |
| 3L. Low-detail nnU-Net crop | ±30 mm, at arm 1's pixel size | as arm 3 | new, 3 seeds |

Arms 1 and 2 use exactly the same slices, so they differ only in the in-plane view.

**Why 3L.** Arm 1 loses fine detail as well as the crop (next section). Arm 3L takes the arm 3 crop, reduces it to arm 1's pixel size and enlarges it back to 128 pixels. Then 3L − 1 compares the localized crop with the whole image at equal detail, and 3 − 3L shows the effect of detail. 3L − 1 removes the detail difference, but not the slice-choice difference: arm 3L still uses the slices chosen from the patient's own disc.

### Naive crop: definition, from training data only

1. **Anchor:** the centre of the patient's sagittal series (T2 for canal and axial, T1 for the foramina; the other one if missing).
2. **Offset:** for each output, the median distance in mm (left–right, front–back, head–foot) from that centre to the RSNA coordinate, over training studies. The 8 corner placeholders are left out.
3. **Sagittal crop:** ±30 mm around anchor + offset, on the nearest slice, plus two slices each side.
4. **Axial crop:** centred midway between the left and right subarticular points. The slice block is chosen by the existing Task 7 code and its 6 mm limit, using the median training disc angle for that level instead of the patient's.
5. The offsets are frozen, with their SHA-256 recorded, before any validation crop is cut. Validation is not used to adjust them.

I checked this on training coordinates only (sagittal, 1,336 to 1,382 per output):
- The true point falls inside the naive window in 86 to 93% of cases, so the disc is usually in view.
- It is within 16 mm head–foot, about half the distance between discs, in only 64 to 75%. In the rest, a neighbouring disc is often nearer the centre than the right one.
- I chose mm rather than a percentage of the image height because it did better at the L5–S1 foramina (90% inside against 84%).

## Kept the same

EfficientNet-B4 with ImageNet weights, the same network and heads, dwce loss and class weights, AdamW at 3e-4 with the same warm-up and cosine schedule, batch 32, at most 60 epochs, rotation ±10° and intensity jitter only, early stopping on validation macro QWK (patience 10), seeds 42 / 43 / 44, 128 × 128 input with 5 slices, and the same training items and labels.

## What cannot be kept the same

| Difference | Size | Effect on interpretation |
|---|---|---|
| **Pixel size** | Crops: 0.47 mm. Uncropped: median 2.2 mm sagittal, about 1.5 mm axial | Arm 1 cannot see fine detail, so arm 3 − arm 1 mixes detail with position. Matching the detail would need about 600 pixels. By my estimate even 512 pixels needs about 70 GB at batch 32; a T4 has about 15 GB. Arm 3L addresses this. Arms 2, 3 and 4 share one pixel size |
| **Slice choice** | Arms 3 and 4 use the patient's disc; arms 1 and 2 use training averages | Arm 3 − arm 1 and arm 3 − arm 2 include picking better slices, not only a better in-plane position |
| **Axial slices are already aimed at discs** | Many axial scans are angled to each disc by the technologist | Arms 1 and 2 get some localization for free, so the value of localization may be underestimated |
| **Same image for five levels** | In arm 1 a study's sagittal images are identical at all five levels | The level is given only as a label after the image features are pooled. The network was designed for crops, so arm 1 is not the best possible whole-image model |
| **Learning rate and schedule** | Fixed when only crops were in use | They may suit crops better. They will not be retuned |
| **Shrinking** | Arm 1 images are reduced about 3.5 times, with smoothing to avoid artefacts | A small processing difference; the crops are not smoothed this way |
| **Rotation** | Turns around the crop centre, or around the whole image | In arm 1 the outer levels move further |
| **Missing stacks** | nnU-Net 86, coordinates 86 of 5,920 validation stacks; arms 1 and 2 differ | Repeated on study-levels with all four stacks in every arm |
| **Software** | Arms 3 and 4 ran on 16 Dec (torch 2.11.0) | Checked in Task 2 |

**"The rest" is not only training.** LumbarNet-25 differs from arm 1 in many ways: 512-pixel input with the top and bottom 20% already removed, one composite image instead of separate sequence encoders with 5 slices, one prediction for all levels, batch 8, learning rate 3e-5, 35 epochs and a single seed. Arm 1 − LumbarNet-25 is the sum of all of these, and cannot be credited to any one.

## Analysis

Validation only. Seed means, 2,000 paired bootstrap resamples of studies (`bootstrap.paired_bootstrap`, seed 42).

- **Reported for every arm:** macro QWK, QWK by level, Severe AUC, and pooled Severe sensitivity at the top grade with specificity beside it. LumbarNet-25 is shown beside them.
- **Main comparison (one): arm 3 − arm 1, macro QWK.** nnU-Net is used because it is the automatic pathway.
- **Secondary:** arm 1 − LumbarNet-25; arm 2 − arm 1 (narrowing the view); arm 3 − arm 2 (using the patient's own disc); arm 4 − arms 1 and 2 (the same with near-perfect positions); 3L − 1 and 3 − 3L.
- **Share of the gain from the localized-crop input:** (arm 3 − arm 1) / (arm 3 − LumbarNet-25), with its bootstrap interval.

### How the main result will be read

The 0.04 margin is the protocol's Section 8 margin for a real QWK gain, set above seed noise.

| Arm 3 − arm 1 | Reading |
|---|---|
| At least 0.04, interval above zero | The localized-crop input improves grading in this setup. This combines the crop, finer detail and slice choice |
| Below 0.04, interval above zero | A small gain, no larger than retraining noise can produce |
| Interval includes zero, upper end below 0.04 | Cropping adds little; the gain comes from the rest of the setup |
| Interval includes zero, upper end 0.04 or more | Inconclusive |
| Interval below zero | Cropping made grading worse in this setup |

**Share.** We say "most of the gain comes from the localized-crop input" only if the whole interval of the share of the gain from the localized-crop input is above 50%, and "most comes from the rest" only if it is wholly below 50%. Otherwise: "both may contribute; the split is not resolved".

**If the main result shows a gain, arm 3 − arm 2 says why** (same margin and interval rules):
- **Arm 3 clearly better than arm 2:** finding the patient's own disc matters.
- **Little difference (upper end below 0.04):** a fixed window does as well, and the gain is from the closer view, not from localization.
- **Otherwise:** not resolved.

"Cropping helps beyond added detail" is claimed only if 3L − 1 also has a gain of at least 0.04 with its interval above zero. Even then the gain includes slice choice, because 3L − 1 removes the detail difference but not the slice-choice difference.

**Limits fixed now.** The intervals cover studies, not training runs, and there are three seeds per arm and one LumbarNet-25. Validation also set each model's stopping point, so all scores lean high. A run that fails or trains poorly is reported as it is, with no retuning and no extra seeds. No result is confirmed on the test set.

## Tasks and checks

1. **Build inputs (CPU).** Code, tests, frozen naive offsets, and the new image sets for train and validation. *Check:* no test study touched; arms 1 and 2 use identical slices; every study-level has a stack or a typed failure; the PI reviews sheets for 20 random validation studies.
2. **Smoke run (GPU).** *Check:* the usual Phase 2 checks, plus the software check below.
   - **Software check, fixed before running.** The nnU-Net arm (arm 3), seed 42, is restarted on a T4 with all the training data and the current code, and stopped after step 100 of the first epoch. The training losses at steps 0, 20, 40, 60, 80 and 100, printed to 4 decimals, must equal the 16 Dec log: 2.2822, 1.6721, 1.3657, 1.3699, 1.7334, 1.3598.
   - **Pass: all six are identical as printed. Tolerance: zero.** The log keeps only 4 decimals, so that is the finest comparison possible.
   - **Why zero.** The training code forces deterministic GPU operations, and in Phase 2 the EfficientNet-B4 repeated its losses exactly from the same seed. Any difference would mean the software or hardware now behaves differently from the reused runs.
   - **If any value differs, it fails: stop and report to the PI, with no training.** The tolerance is not changed afterwards.
3. **Training (GPU).** *Check:* all runs finish, 7,286 labels each, no missing values.
4. **Comparison (CPU).** *Check:* arms 3 and 4 reproduce 0.477 and 0.552, and LumbarNet-25 0.274.
5. **Report** for the PI's signature.

## GPU hours

Phase 2 runs took 0.7 to 1.7 T4-hours each (about 1.9 minutes per epoch, two runs at a time).

| | Expected T4-hours | At most (all 60 epochs) |
|---|---|---|
| Smoke run | 0.5 | 0.5 |
| Arms 1 and 2 (6 runs) | 5 to 8 | 11.5 |
| **Total, four arms** | **about 6 to 9** | **12** |
| Arm 3L (3 runs) | 2.5 to 4 | 6 |
| **Total with 3L** | **about 8 to 13** | **18** |

Two runs share a Kaggle session, so session time is roughly half. This fits in one week of the free quota (about 30 hours). Everything runs on Kaggle, so the block on file downloads does not affect it.

## Hand segmentation for the localizer Dice check

**This waits until the Kaggle download block ends** (about 14:10 on Saturday 26 December 2026), because it needs image files on the PI's Mac. The block is not worked around.

A separate, small check, also from Section 6.2: does the SPIDER-trained nnU-Net outline LumbarDISC as well as it outlined SPIDER (0.904 vertebrae, 0.855 discs)?

- **Number: 10 studies, one sagittal T2 series each.** The question is whether mean Dice clears 0.80 for vertebrae and 0.75 for discs, the limits already set for PAHS. If Dice varies between studies with an SD of 0.10 (the upper end assumed in protocol v6), the 95% interval is ±0.07 with 10 studies, ±0.08 with 8 and ±0.10 with 6. If LumbarDISC scores like SPIDER, 6 would be borderline, 8 just enough, and 10 leaves a little room.
- **Picking them.** Validation studies only, sorted by ID, then `random.Random(44).sample(ids, 10)`, drawn after signing. None is excluded for being difficult or for a level shift. A study with no readable sagittal T2 is replaced by the next in the same random order, and this is reported.
- **What to outline.** L1 to L5 and the five discs, on every slice, following SPIDER's convention. The localizer's vertebra masks include the posterior elements, not only the bodies, so yours must too. The canal is left out to save time.
- **Blinding.** From scratch, without seeing the nnU-Net result. The report states how many of the 10 the PI had already seen with nnU-Net labels. They are not excluded.
- **Files.** Images and masks are kept out of the repository.
- **Your time: about 1 hour per study, 10 hours in all.** This is my estimate, not a measurement; 45 to 75 minutes is plausible. The PI times one practice study from the training set first, and the 10 follow. If it takes much longer, we revise this before the 10 are drawn.
- **Scoring.** Mean Dice per structure, with 95% intervals. It is reported with levels as labelled, and again with levels matched, because one miscounted study would score near zero. Ten studies cannot measure how often levels are miscounted (the QC found it in 5 of 100 studies).
- **Limits.** One reader, no repeat reading, T2 only.

## PI decisions (23 December 2026)

1. **Arm 3L** is a required arm.
2. **Main comparison:** arm 3 − arm 1.
3. **Hand segmentation:** 10 studies, after the PI has timed one practice study from the training set.

## Sign-off

Signed by the PI, Dr. Lochan Shrestha, 23 December 2026.

---

*Everything below was added after signing. The signed text above is unchanged.*

## Erratum, 23 December 2026

In "What cannot be kept the same", the row "Same image for five levels" says:

> In arm 1 a study's sagittal images are identical at all five levels.

**This was wrong.** Each level has its own average left–right position, so the chosen slices can differ between levels. Measured on the arm 1 inputs, train and validation together:

- The five slices are identical at all five levels in **1,621 of 5,032** sagittal sets (32%). A set is one study and one sagittal stack.
- The largest difference in centre slice between any two levels of a set has a **median of 1 slice, a 95th percentile of 3 and a maximum of 7**. This is over the 5,029 sets that use one series at every level. The other 3 sets change series between levels, so their slice numbers cannot be compared.

The error was found after the crops were built and before any training. The crops follow the plan's definition and were not changed.

## Findings from Task 1, recorded 23 December 2026

Both are on validation, from `kaggle-cropping-task1` v1 (commit 73d263d), before any training.

1. **Axial slice mismatch.** Arms 1 and 2 have the same centre axial slice as arm 3 in only 154 of the 1,340 study-levels where both have an axial stack (11%; 8 to 14% by level). Where both use the same series (1,288), their level centres are a median of 9.6 mm apart in height. Slice choice may therefore be a large part of arm 3 − arm 1, and arm 3L does not remove it.
2. **Missing axial stacks.** Arms 1 and 2 lack an axial stack in **125 of 1,480** study-levels, against **58 of 1,480** in arm 3. All 125 are "no axial coverage"; the 58 are 56 "no axial coverage" and 2 "no disc found". The planned repeat on study-levels with all four stacks in every arm covers this.

## Failed runs: PI clarification, 24 December 2026, before any training

This clarifies "a run that fails or trains poorly is reported as it is, with no retuning and no extra seeds".

1. **Poor score or NaN loss.** If a run finishes but scores poorly, or its loss becomes NaN, it stands as it is. No retry. Non-finite predictions count as a model failure in the same way.
2. **Technical stop.** If a run stops for a technical reason unrelated to the model (session killed, disk full, GPU or network error), it is recorded and reported to the PI. With his approval, the same seed may be restarted from the beginning with identical code, image and settings. That run's validation scores are not looked at before he decides.
3. **Time-out only.** If a session only reaches its time limit, the run is resumed from its saved checkpoint, and this is recorded.
4. **Fewer than three finished runs.** If an arm ends with fewer than three finished runs, it is reported with the seeds it has, and the report says so clearly. Its comparisons are then descriptive only and cannot support a claim of a gain or of no gain. A checkpoint saved before the failure is not used as that seed's result.

*How it is applied (implementation):* `scripts/cropping_train.py` neither prints nor reports any score of a run that did not finish, and it retries nothing.

## Task 2 result: smoke run passed, recorded 24 December 2026, before any training

`kaggle-cropping-smoke`, commit 6e16280, two Tesla T4s. Version 1 ran on 23 December. Version 2 ran on 24 December to record the image ID, which version 1 did not print. It was pinned to Kaggle's "original" image, that of the notebook's first version.

| Step | 16 Dec | Version 1 | Version 2 |
|---|---|---|---|
| 0 | 2.2822 | 2.2822 | 2.2822 |
| 20 | 1.6721 | 1.6721 | 1.6721 |
| 40 | 1.3657 | 1.3657 | 1.3657 |
| 60 | 1.3699 | 1.3699 | 1.3699 |
| 80 | 1.7334 | 1.7334 | 1.7334 |
| 100 | 1.3598 | 1.3598 | 1.3598 |

- **Software check passed** in both versions, with zero tolerance.
- **The Phase 2 smoke checks passed** in both versions for arms 1, 1S, 2, 3L and 3. The logged losses and epoch results of the two versions are the same.
- **Image (version 2):** `gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`
- **Versions, the same in both:** torch 2.11.0+cu130, CUDA 13.0, timm 1.0.30, numpy 2.1.3, Python 3.13.16, GPU driver 580.178.04. The 16 December run logged the same torch, numpy and Python; it did not log timm, the driver or the image.

## Task 3 result: training complete, recorded 25 December 2026, before any comparison

All 12 runs finished in one session each, at commit 57349d8. None failed, stopped or was resumed. **Every arm has three finished runs.** No score has been compared, and none is given here.

| Arm | Seed | Epochs run | T4-hours | Validation labels | Missing values | SHA-256 of `val_predictions.csv` |
|---|---|---|---|---|---|---|
| 1 (`uncropped`) | 42 | 20 | 0.68 | 7,286 | 0 | `8443fc96a873f5e4207c5b2c50ce69527fa7773a94e6836eca151340871c142a` |
| 1 (`uncropped`) | 43 | 33 | 1.05 | 7,286 | 0 | `5fec2477d75630e74c045ee45273f2082cf3879af67394e45f6390ec94ffb808` |
| 1 (`uncropped`) | 44 | 31 | 0.97 | 7,286 | 0 | `43df88e8e9ef1cac31f4d4bc42dd299d729158244d42599ae7043c141aedca34` |
| 2 (`naive`) | 42 | 29 | 0.97 | 7,286 | 0 | `2a27b68f0d082ae118370bd5db5da3a9e836dce7f549767a906568587dc5bb84` |
| 2 (`naive`) | 43 | 26 | 0.83 | 7,286 | 0 | `3bad1a7bb590d1956c8a9a1072f4d39a02fb9010e8d8a61ecc1ef5d7cf03fc9f` |
| 2 (`naive`) | 44 | 23 | 0.74 | 7,286 | 0 | `2526967e410b5fc7f541ff944968faf5a0bc9731fff8b556986d9e985cefa433` |
| 3L (`nnunet_lowres`) | 42 | 26 | 0.90 | 7,286 | 0 | `b340c2a784254569eca928719fe78ed9c333eb63fc38d1a180a18ce92b92a324` |
| 3L (`nnunet_lowres`) | 43 | 30 | 0.96 | 7,286 | 0 | `b0a18fb633212f7eb03a12590debcb6741783c9e202a8db7fe7da734df4eb035` |
| 3L (`nnunet_lowres`) | 44 | 30 | 0.96 | 7,286 | 0 | `ac64a6ce5ceffdbdbca7244ae22f028b0077c4b703a875222cb7f5290e845192` |
| 1S (`uncropped_nnslices`) | 42 | 41 | 1.36 | 7,286 | 0 | `3bd706905fad04ea5c24960f99e5f145f664686430532b978920cca672531c1b` |
| 1S (`uncropped_nnslices`) | 43 | 29 | 0.92 | 7,286 | 0 | `496c12be569f51c9f8c4dbbc93b9a114dc9b879449d6cdcefb4b63f9875731e7` |
| 1S (`uncropped_nnslices`) | 44 | 24 | 0.74 | 7,286 | 0 | `605d77403ffbf5b4d053b9204ef95c6326647883abc656c2e469893562f2eb42` |

- **Total:** 11.1 T4-hours. Sessions: `kaggle-cropping-train-a` v1 (arms 1 and 2) and `kaggle-cropping-train-b` v1 (arms 3L and 1S).
- **Before each run:** 6,915 training and 1,480 validation items, with the same study-levels and grades as arm 3.
- **Image, the same for every run:** `gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`, the smoke run's.
- **The same for every run:** Tesla T4, torch 2.11.0+cu130, CUDA 13.0, timm 1.0.30, numpy 2.1.3, GPU driver 580.178.04.
- **Check on the prediction files:** each run has 7,286 labels from the 296 validation studies, each label once, with no missing value. The labels and grades are the same as in arm 3's predictions. The Stage 2 settings, class weights and split hash equal those of arm 3, seed 42. No training loss was NaN.
