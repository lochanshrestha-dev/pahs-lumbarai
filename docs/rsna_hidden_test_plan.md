# Plan: the frozen pipeline on the RSNA hidden test set

**Status: DRAFT, 18 December 2026. Not signed. The MIRA route is closed: the MIRA file holds no hidden test set (checklist result under Data). Amendment 1 replaces it with a Kaggle late submission. No hidden-test image or label was ever downloaded or read, by either route.**
*MIRA route (closed 18 Dec 2026, kept for the record).* Timing, as it happened: the MIRA download link is dated 18 Dec 2026 02:42 UTC; this plan was first committed at 02:44 UTC (7ffc75c), so the access request came before the plan, not after. Nothing from the release had been seen when it was written. Only the zip's table of contents (file names and sizes) was ever read, to run the checklist under Data; no file in the zip was opened, extracted or downloaded, and the checklist showed it holds no hidden test set. So every choice below is still fixed before any hidden-test data is seen. The link is a credential (valid to 25 Dec 2026): it never goes into the repo or into notebook code, only into a Kaggle secret. The PI deleted that secret (LUMBARDISC_URL) on 19 Dec 2026. Once the PI signs, nothing here changes; any later change is a new, dated amendment that says why.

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

  *Check result (19 Dec 2026, run after S1 was scored; the plan put it before scoring, and it was missed).* Official code: Kaggle notebook `metric/rsna-lumbar-metric-71549` (pulled with the CLI; not copied into the repository), `any_severe_scalar` = 1. Script `scripts/check_official_metric.py`, on the saved validation predictions (7,286 labels, dwce, both arms, three seeds, raw and with the frozen T, plus the scaled 3-seed average), sklearn 1.9.1; table in `outputs/hidden_test_metric_check/metric_check.csv`. **They differ.** Ours is lower in all 14 cases: by 0.004–0.014 on temperature-scaled probabilities (nnU-Net s42 0.5579 vs 0.5623; s43 0.5365 vs 0.5476; s44 0.5438 vs 0.5494) and by 0.016–0.053 on raw probabilities. The cause is a single term. In "any severe spinal", the official code weights each study by the largest sample weight among its canal labels (4 if any level is Severe, 2 if the worst is Moderate, else 1). Ours used 4 or 1, so the 58 of 296 validation studies whose worst canal grade is Moderate got weight 1 instead of 2. With the official weights, ours matches the official score exactly on scaled probabilities and within 3e-5 on raw ones (clipping epsilon). The spinal, foraminal and subarticular terms were already identical. The hidden-test scores are unaffected, because Kaggle scores them with the official code. RSNA log losses that our code computed (Phase 2 validation calibration and the Phase 2 report's test numbers, LumbarNet-25 included) are biased low by this amount; nothing has been recomputed or changed.

  *Corrected 20 Dec 2026 (PI decision; no change to this plan or to any submission):* the metric now uses the official weight and the Phase 2 numbers were recomputed from the saved predictions. See the erratum at the end of `docs/phase2_report.md`.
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

  We report the place our score would have taken on the final private leaderboard. If it falls below 20th, the place needs the full private leaderboard, which the CLI does not give: it is saved from the competition page (Leaderboard → Private) into the same folder, with its SHA-256 recorded here, **before** the hidden-test labels are read. If it can't be saved, we report "below 20th (0.438309)" and no place. **Saved 19 Dec 2026, before any submission:** `data/leaderboard/private_full_2026-12-19.csv` (from the competition page, downloaded 2026-12-19T09:12:37), 1,875 teams, SHA-256 `19e6d637af7b93eb3b881b54f7bc99b581d54e423f6ebbdf2f00fc73f38bf370`. Its top 20 match the CLI snapshot of 18 Dec exactly: same teams, same order, same scores. For reference: 20th 0.438309, 100th 0.509513, 500th 0.532335, 1,000th 0.681744. The 272 public studies are placed on the full public leaderboard above in the same way.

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
- *Daily limit.* 2 submissions per day (competition page, Rules → Submission Limits), reset at 00:00 UTC. S1 is scored before S2 is sent.
- *Dropped, since labels never reach us:* QWK, pooled QWK, AC1, Severe AUC, L4–L5 false-positive rate, bootstrap CIs, the score without failed studies and the list of failed studies. Studies the pipeline can't process still get the training-set class frequencies per condition (unchanged).
- *Code.* The notebook runs with internet off: the repository at the signed commit, the pinned packages (wheels), the nnU-Net model, the three Stage 2 checkpoints and the frozen files are attached as private Kaggle datasets, and their SHA-256 hashes are checked in the notebook against `freeze.json`, `stage2_temperatures.json`, the nnU-Net hashes in the frozen-parts table and the hash of the wheels bundle (*recorded here before signing*); any mismatch stops the notebook before a prediction is made. The only new code is a mode that takes the study list from `test_images` instead of the split manifest and runs the nnU-Net arm without labels. **Before any submission**, the same notebook, pointed at our own 296 test studies, must reproduce the Phase 2 nnU-Net test bundles and predictions exactly (predictions only; no metric is computed), and it must write a valid `submission.csv` for the competition's single example study. *(The exact-reproduction part could not hold, because nnU-Net GPU inference varies run to run. It is replaced by rules (a)–(d) and the PI's decision under "Rehearsal results" below.)*
- *Runtime.* A scoring run that times out counts as a failed submission. **A fix for a timeout may not change any prediction: any fix must still reproduce our 296 test-study predictions exactly.** So nnU-Net settings (test-time mirroring, tile step size, checkpoint) and every Stage 2 setting stay as frozen; only packaging, I/O and parallelism may change. Before the first submission, the reproduction run on our 296 studies is timed end to end and scaled to the hidden test's study count; the estimate and Kaggle's limit are recorded here. For reference, segmentation alone took 1.25 h for 296 studies (`kaggle-phase1-test-crops` v4, one T4). *(The "reproduce exactly" requirement for a timeout fix is replaced by rule (c) and the PI's decision under "Rehearsal results".)*
- *Comparison.* Unchanged: the top-20 private scores above. The full private leaderboard (needed if our score falls below 20th) is saved before the first submission, not after.

## Rehearsal results (18–19 Dec 2026): the exact-reproduction rule cannot be met as written; PI decision needed

**Offline package.** `kaggle-hidden-test-package` v1: the repository at e733fbd plus 10 wheels for what the Kaggle image lacks (acvl_utils 0.2.8, batchgenerators 0.25.6, batchgeneratorsv2 0.3.10, connected-components-3d 4.1.1, dynamic_network_architectures 0.4.4, imagecodecs 2026.11.11, monai 1.6.2, nnunetv2 2.6.2, timm 1.0.22, yacs 0.1.8). Wheels bundle SHA-256:

```
b8a74239b2e3813185c9a83cb0537d1c5c512d6f23266b7ee298738ade12a09d
```

It installs offline on the GPU image (`gcr.io/kaggle-gpu-images/python@sha256:fc720c15…`, torch 2.11.0+cu130, python 3.13.16; the same versions as the Phase 1 test run on 14 Dec); 61 tests pass there.

**Rehearsal** (`kaggle-hidden-test-rehearsal` v1, 83bf78f, one T4, internet off; our 296 test studies laid out like `test_images/`; no label read). Every structural check passes: nnU-Net model hashes match; 592 series segmented and 1 typed error, the same series as in Phase 1; 7,392 crops and 8 "no disc found", the same counts as in Phase 1; bundles and all four submission files are valid. The comparison with Phase 1 **fails**:

- 3,594 of 5,851 nnU-Net stacks have a centre that differs by more than 0.001 mm (median 0.0016 mm, maximum 0.25 mm, none over 0.5 mm); one series choice and two slice choices differ.
- Only 460 / 5,851 stacks have identical pixels.
- The Stage 2 probabilities differ by up to 0.37, and 63 / 42 / 63 of 7,285 argmax grades change (s42 / s43 / s44).

**Cause: nnU-Net inference on the GPU is not reproducible run to run.** The three follow-up runs below changed nothing frozen and read no labels:

1. *Stage 2 alone* (`kaggle-hidden-test-determinism` v1). The hidden-mode prediction code, fed the Phase 1 test bundles, reproduces the Phase 2 test probabilities **exactly** (maximum difference 0.0, 0 grades changed, all three seeds). Everything after segmentation (crops, bundles, Stage 2, submission writer) is also deterministic: with the same masks, two runs gave identical centroids and probabilities. That run resumed from the v1 masks, so it does not test segmentation.
2. *nnU-Net run to run* (`kaggle-hidden-test-determinism2` v1). On 40 test studies (80 series, 1,040 structure centroids), with the frozen code run twice in one session:
   - in all 80 series, at least one structure's mask differs by a few voxels between runs, so the centroids move (median 0.001 mm, maximum 0.04 mm);
   - forcing cuDNN into deterministic mode doesn't help (maximum 0.02 mm);
   - each of these runs differs from the Phase 1 run by the same amount (maximum 0.04–0.05 mm).

So the hidden-mode code is right, and the differences are run-to-run noise in nnU-Net's GPU inference. Rerunning the Phase 1 test pipeline itself would not reproduce its own predictions. No packaging fix can meet "reproduce exactly". Sub-0.1 mm centroid shifts change the interpolated crop pixels, and Stage 2 turns that into differences of up to 0.37 in probability, about 0.6–0.9% of grades.

**Proposed replacement for the reproduction rule (needs the PI's decision; nothing is submitted before it).**
- (a) Stage 2 and the submission writer must reproduce the Phase 2 test probabilities exactly from the Phase 1 test bundles. Passed.
- (b) The full hidden-mode run must match Phase 1 in every structural count (series segmented, errors, crop and bundle counts and statuses), with nnU-Net stack centres within 0.5 mm. The rehearsal passes this; the largest centre difference was 0.25 mm.
- (c) The same rule applies to any fix after a timeout.

The size of the prediction differences is reported as is (above). No metric on our test labels is computed from them.

**(d) added by the PI (19 Dec 2026).** On the same studies, hidden mode vs Phase 1 must differ no more than the frozen code vs itself across two runs: centre shifts, share of identical stack pixels, and grade changes per seed, all in the same range.

*How (d) is run.* This was written down on 19 Dec, before the second frozen run existed, so no number from that run had been seen.
- *Runs.* The 296 test studies only.
  - **P1**: the Phase 1 test bundles (`kaggle-phase1-test-crops` v4), with Phase 2 test probabilities.
  - **F2**: a second run of the frozen `--test` path (`segment_lumbardisc.py`, `make_seg_crops.py`, `make_level_stacks.py`, all with `--test`) at the same package commit, with probabilities from the Stage 2 code shown in (a) to reproduce Phase 2 exactly. It runs with no earlier test output attached, so nothing is resumed.
  - **H1**: hidden-mode rehearsal v1.
  - No label is read. Grades are compared on the 7,285 outputs of the Phase 2 test prediction files, read without the label column.
- *Reference.* Frozen vs itself is the pair P1–F2. Hidden vs frozen is two pairs, P1–H1 and F2–H1; both must pass.
- *Measures, per pair.* All four are "worse when higher":
  1. the largest nnU-Net stack-centre shift;
  2. the number of nnU-Net stacks whose centre shifts by more than 0.001 mm;
  3. the number of nnU-Net stacks whose pixels are not identical;
  4. the number of grade (argmax) changes, for each seed.

  The median and 99th-percentile centre shifts, and series and slice changes, are reported beside them.
- *"Same range".* Every measure of each hidden-vs-frozen pair must be at most 1.5 × the same measure for P1–F2. This margin is Claude's proposal, for the PI to confirm or change before the F2 numbers are read.

*Result (19 Dec 2026): **RULE (d) FAILED**, on one measure only.* The F2 run (`kaggle-hidden-test-frozen-rerun` v1) was compared in `kaggle-hidden-test-rule-d` v1 (`hidden_rehearsal.py` at 24e2edf; margin as fixed in 45760a5). Neither the PI nor Claude had confirmed or changed the margin before these numbers were read.

| Measure | P1–F2 (frozen vs itself) | P1–H1 | F2–H1 | Limit (1.5 ×) |
|---|---|---|---|---|
| largest centre shift, mm | 0.141 | **0.247** | **0.242** | 0.212 |
| stacks with centre shift > 0.001 mm | 3,987 | 3,806 | 4,023 | 5,980 |
| stacks with pixels not identical | 5,509 | 5,391 | 5,484 | 8,264 |
| grade changes, s42 | 66 | 63 | 69 | 99 |
| grade changes, s43 | 47 | 42 | 49 | 70 |
| grade changes, s44 | 64 | 63 | 65 | 96 |
| *reported:* median / 99th-percentile shift, mm | 0.0018 / 0.016 | 0.0016 / 0.015 | 0.0017 / 0.018 | |
| *reported:* series / slice changes | 0 / 1 | 1 / 2 | 1 / 1 | |
| *reported:* largest probability difference, s42 / s43 / s44 | 0.25 / 0.52 / 0.29 | 0.37 / 0.34 / 0.31 | 0.41 / 0.62 / 0.33 | |

All 5,851 nnU-Net stacks are "ok" in every run, with no status differences. On every count measure (centre shifts, pixels, grade changes), hidden vs frozen falls inside the frozen code's own variation; P1–H1 is below P1–F2 on all of them. The one failure is the largest single-stack centre shift: 0.247 and 0.242 mm against a limit of 0.212 mm. That limit comes from a single maximum in a single frozen pair. Every shift in every pair is under 0.25 mm, against a 0.6–0.9 mm pixel size. As written, the rule fails. Whether to accept this, or to change the rule (for example, take the reference range from more than one frozen rerun), is the PI's decision. Nothing has been submitted.

**PI decision (19 Dec 2026), made after the result: accepted.** Hidden mode is judged reproducible within the frozen code's own run-to-run variation, on the count measures above. The failed largest-shift measure is reported as it is, with the failed rule (d) result and the fact that this acceptance came after the numbers were known. The rule was not changed, and no further reruns were made. The same comparison (rules a–c plus the rule (d) counts) applies to any fix after a failed submission.

*Check of the stack that moved most, asked by the PI before the acceptance is final.* Run on Kaggle in `kaggle-hidden-test-max-stack` v1 (CPU; manifests and centroid files only, no images, no labels).
- **Stack.** Study 2155667219, **L5–S1**, midline sagittal T2. It is the largest shift in both hidden pairs: 0.247 mm P1–H1 and 0.242 mm F2–H1. The L5–S1 axial stack of the same study comes second (0.210 / 0.206 mm).
- **Series and slice.** The same in all three runs: series 2142829, centre slice 7, slices 5–9, plane distance 0.38 mm. Status is "ok" in every run.
- **Phase 1 vs frozen rerun.** This stack moved **0.009 mm** between P1 and F2 (rank 310 of 5,851 in that pair). The large move came from H1's own segmentation run.
- **Cause.** In this study the nnU-Net L5–S1 disc mask on sag T2 (target label 10) is tiny, 167 voxels against about 1,600–2,400 for the other discs, and it is the same size in all three runs. In H1 it has one more voxel (168). That moves the disc centroid 0.137 mm, which moves the stack centre (disc centroid plus the frozen offset) 0.24 mm. Every other centroid of the study moved ≤ 0.014 mm.
- **Same mechanism in the reference pair.** The frozen code's own largest shift (P1–F2, 0.141 mm; study 2676098721, also L5–S1 midline sag T2, same series and slices) is again a one-voxel change at the edge of a small L5–S1 disc mask (909 vs 910 voxels).

So the 0.247 mm shift is an unstable disc edge: one voxel on a small L5–S1 mask. There is no series, slice or status change, and nothing that differs between hidden mode and the frozen code. **Under the PI's condition, the acceptance stands (19 Dec 2026).** That small L5–S1 mask is present in the Phase 1 run too; it's a property of the frozen segmentation of this study, not of the hidden mode.

**Runtime** (rehearsal v1, one T4, 296 studies):

| Step | Time |
|---|---|
| segmentation | 70.1 min |
| nnU-Net crops | 4.1 min |
| bundles | 2.5 min |
| Stage 2 and submissions | 1.7 min |
| **total** | **1.31 h (0.44 h per 100 studies)** |

Scaled to 716 studies: **3.2 h** (segmentation 2.8 h). Kaggle's runtime limit (competition page, Code Requirements): ≤ 9 h for a GPU notebook, second-hand (recorded 20 Dec 2026; see the note after the sign-off).

**Note for the scoring notebook.** `segment_lumbardisc.py` resumes from any attached output that holds `seg_lumbardisc_hidden`. The scoring notebook must attach none, and it stops if one is attached.

Local copies: `outputs/hidden_test_rehearsal/v1/`.

**Scoring notebook** (`notebooks/kaggle_hidden_test_submit.ipynb`, Kaggle `kaggle-hidden-test-submit`). GPU T4, internet off. Inputs: the competition, the package, the nnU-Net model, the frozen offsets and the Stage 2 checkpoints; nothing else. `SUBMIT` chooses S1–S4 (`s42`, `s43`, `s44`, `avg`). Before anything is predicted, it stops if:
- the package commit is not e733fbd or the repository is dirty;
- the wheels bundle hash differs, or any wheel differs from `MANIFEST.txt`;
- any earlier segmentation, crop or bundle output is attached;
- segmentation is not finished.

The scripts it runs add their own stops: the nnU-Net model hashes, the signed freeze file, the temperature file, and the Stage 2 checkpoint hashes and T. Intermediate files stay in `/tmp`; only `submission.csv` and the run logs are written to `/kaggle/working`. **Test on the competition's single example study (v1, 19 Dec 2026): passed.** Every check passed; 2 sagittal series segmented, 25 / 25 crops, 20 nnU-Net stacks, a valid 25-row `submission.csv` (s42). It took 4.6 min, most of it fixed start-up cost. Pushing a notebook version does not submit; submitting is a separate step, taken only after the PI signs.

## Submission log

| Date | # | Commit | Notebook version | Status | Public | Private |
|---|---|---|---|---|---|---|
| 19 Dec 2026 (sent 10:47 UTC, scored by 15:14 UTC) | S1 (s42) | e733fbd (notebook as f038a90) | `kaggle-hidden-test-submit` v1 | complete | 0.560774 | 0.663884 |
| 19 Dec 2026 (sent 16:27 UTC, scored by 20 Dec) | S2 (s43) | e733fbd (notebook as 915b611) | `kaggle-hidden-test-submit` v2 | complete | 0.561134 | 0.647077 |
| 20 Dec 2026 (sent 01:34 UTC, scored by 05:40 UTC) | S3 (s44) | e733fbd (notebook as 50cdbcf) | `kaggle-hidden-test-submit` v3 | complete | 0.554025 | 0.648926 |
| 20 Dec 2026 (sent 05:55 UTC, scored by 20 Dec) | S4 (avg, exploratory) | e733fbd (notebook as 7db085a) | `kaggle-hidden-test-submit` v4 | complete | 0.515554 | 0.603319 |
| 22 Dec 2026 (sent 15:13 UTC, scored by 03:41 UTC on 23 Dec) | S5 (E2, exploratory, Amendment 2) | 2d9071b (notebook as f286d0e) | `kaggle-hidden-test-submit-o7` v2 | complete | 0.435575 | 0.525510 |
| 23 Dec 2026 (sent 05:58 UTC, scored by 10:52 UTC) | S6 (E3, exploratory, Amendment 2) | 2d9071b (notebook as c9d52f8) | `kaggle-hidden-test-submit-o7` v3 | complete | 0.453875 | 0.538049 |

## Hidden-test results (20 Dec 2026)

All four submissions scored, none returned an error, and no resubmission was needed. The score is the RSNA weighted log loss from Kaggle's official code (lower is better), on 444 private and 272 public studies.

| # | Submission | Private | Public |
|---|---|---|---|
| S1 | seed 42, frozen T | 0.663884 | 0.560774 |
| S2 | seed 43, frozen T | 0.647077 | 0.561134 |
| S3 | seed 44, frozen T | 0.648926 | 0.554025 |
| **Primary** | **mean of S1–S3 ± SD** | **0.6533 ± 0.0092** | 0.5586 ± 0.0040 |
| S4 | 3-seed average of the scaled probabilities (**exploratory**) | 0.603319 | 0.515554 |

SD is the sample SD across the three seeds (n − 1). It shows seed-to-seed variation only, not sampling uncertainty: no CI is possible because the labels never reach us.

- **Primary result:** 0.653 on the private studies. The top three teams scored 0.389–0.391.
- **S4 is exploratory.** It was fixed in Amendment 1 as such and is not the headline result. It is 0.050 lower than the primary on the private studies and 0.043 lower on the public studies, the same direction as the 3-seed average on validation.
- **Public vs private.** For every submission, the private score is worse than the public one by 0.086–0.103 (S4 0.088). That is typical for teams at our level. The 400 teams with private scores from 0.60 to 0.70 (the band used in the 19 Dec comparison) have a median increase of 0.089 (IQR 0.085–0.094), and 14 of them have 0.103 or more. The wider band, the 523 teams above 0.55 and below 0.75, gives the same median, 0.089 (IQR 0.082–0.094). The top 20 have increases of 0.046–0.073 (median 0.055). Kaggle's rank-0 `sample_submission.csv` baseline row is left out of all these counts. Our model and plan were fixed before any score was seen, so the public score played no part in any choice. The teams chose their final submissions with public-leaderboard feedback (see Caveats).
- **Equivalent places — SUPPLEMENT ONLY, not for the abstract or main text.** Late submissions are not ranked by Kaggle. The places below are where each score would fall on the saved leaderboards (private `private_full_2026-12-19.csv`, public `public_full_2026-12-18.csv`; 1,874 teams each, leaving out Kaggle's rank-0 `sample_submission.csv` baseline row, which scores worse than every submission of ours, so the places are the same either way), counting the teams with a strictly lower score, plus one:

  | | Private place | Public place |
  |---|---|---|
  | Primary (mean of S1–S3) | 844 | 845 |
  | S1 / S2 / S3 | 917 / 836 / 838 | 847 / 847 / 843 |
  | S4 (exploratory) | 818 | 735 |

## Sign-off

**Signed off by the PI, Dr. Lochan Shrestha, 19 December 2026.** Code: package commit e733fbd (wheels bundle `b8a74239…a09d`), scoring notebook as in f038a90. Plan: as committed with this sign-off. Any later change is a new, dated amendment.

*Recorded after sign-off, 19 Dec 2026, at the PI's request (facts, no change to the plan):* the daily submission limit (2 per day, 00:00 UTC reset), and the runtime-limit line corrected to "not recorded"; the earlier wording said the PI had checked it, which he had not stated.

*Recorded after sign-off, 20 Dec 2026, from the PI (a fact, no change to the plan):* the runtime limit, which replaces "not recorded" above. In the PI's words: "GPU notebook ≤ 9 h run-time (CPU also ≤ 9 h), second-hand: quoted by a competitor from the Code Requirements section in discussion 515501; that section is no longer shown on the Overview page, so it could not be read from Kaggle's own text. Consistent with our S1–S4 runs, which each completed in about 4–4.5 h. Internet access is not stated anywhere I could find and is left unconfirmed; the scoring notebook runs offline regardless."

## Amendment 2 (21 Dec 2026; signed 22 Dec 2026): Objective 7 ensembles E2 and E3 (S5, S6)

**Status: signed by the PI on 22 Dec 2026 (below).** *Status line updated with the signature; the text above it was a draft until then.* This follows "Later models" above and the hidden-test section of `docs/objective7_plan.md` (signed 20 Dec 2026), which fixes S5 / S6, the runtime rule and the rehearsal rules (a) and (d) before any of these runs.

**Why.** Objective 7 trained a ViT-S/16 Stage 2 branch (three seeds) as a benchmark and fixed two benchmark ensembles. Both are measured on the hidden test as a second look, beside S1–S4, as the plan fixed before any ViT existed. Nothing is adopted: the deployable model stays the single B4 (protocol v5 Section 4.4).

**What is submitted, fixed now.** Exactly two more:

| # | What | Role |
|---|---|---|
| S5 | E2: the three ViT-S/16 seeds (42 / 43 / 44), each with its frozen T, scaled probabilities averaged (1/3 each) | exploratory, second look |
| S6 | E3: the three B4 nnU-Net seeds (S1–S3's models, same T) and the three ViT seeds, scaled probabilities averaged (1/6 each) | exploratory, second look |

- **Submitted regardless of validation** (plan). The one exception, the ViT instability rule, is not met by any seed: no NaN loss; best validation macro QWK above the first epoch for all three (s42 0.405 → 0.527, s43 0.366 → 0.539, s44 0.408 → 0.542).
- **Rules as for S1–S4.** Official Kaggle metric. A submission that returns a score is final. Only an errored submission may be fixed, and only in packaging or I/O, never a frozen part. Every attempt goes into the submission log. At most 2 submissions per day, and S5 is scored before S6 is sent.
- **Reported** beside S4 (E1; private 0.603319, public 0.515554), the S1–S3 primary mean (0.6533) and the top three teams. Equivalent places go in the supplement only, counted the same way as for S1–S4.
- **Comparison (PI, 22 Dec 2026):** S5 against S4 is the like-for-like hidden-test comparison of the two architectures (three ViT seeds averaged vs three B4 seeds averaged, each with frozen T). No single-ViT submission is made under this amendment; any single-ViT hidden-test question goes to a later dated amendment.
- **Dropped, as in Amendment 1:** every label-based measure (labels never reach us).

**What is frozen** (hashes checked by the notebook before any prediction; any mismatch stops it):
- *Stage 1:* unchanged from S1–S4. The same nnU-Net model (hashes above), the frozen Task 6 offsets (`e30fc849…`) and the same crop and bundle code (the code changes since Phase 1 are listed in the objective 7 plan's 21 Dec record; none of them changes a crop when no nnU-Net chunk fails).
- *Stage 2:* `data/objective7/freeze.json`, signed by the PI on 21 Dec 2026 (SHA-256 `2b5e0758…6f47`). It holds:
  - six checkpoints: B4 `f8c21741…` / `31fc1618…` / `ecdead48…`; ViT `ba80b2f9…` / `c4a45399…` / `1d5bf42a…`;
  - T: B4 2.711 / 3.842 / 2.571 (`stage2_temperatures.json`, frozen 17 Dec); ViT 1.718 / 1.818 / 2.413 (`stage2_vit_temperatures.json`, `b17ec152…`, frozen 21 Dec);
  - the ensemble members and weights.
- *Code and packages:* package commit **2d9071b** (`kaggle-objective7-package` v3). It contains the wheels bundle **`a5f6e26d…3792`**: the same ten packages at the same versions as v1 (`b8a74239…`), including **timm 1.0.22**.
  - timm 1.0.30, the version the ViTs were trained with, cannot be installed beside nnunetv2 2.6.2, because its dependency dynamic-network-architectures 0.4.4 requires timm < 1.0.23.
  - The three ViT checkpoints give bitwise-identical outputs under timm 1.0.22 and 1.0.30 on CPU with torch 2.11.0 (local, 21 Dec). Rule (a) below checks the GPU.
  - The bundle hash differs from v1 only because the nnunetv2 wheel is rebuilt from source on each build.
  - *Kaggle image:* `gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf` (Python 3.13.16, torch 2.11.0+cu130). This is the image of the S1–S4 rehearsal and the S1 scoring run, and H1 and F2 both ran on it (22 Dec). *Corrected 22 Dec 2026, before signing:* the draft said the image was newer than on 19 Dec (Python 3.13.18). That was the image of the CPU package-build notebook, not the GPU image.
  - *Image rule (PI, 22 Dec 2026, before the scoring notebook's first version; replaces the rule (a)-only version drafted earlier the same day):* the scoring notebook stops before any prediction unless it runs on the image above. "If the scoring notebook's first version gets a different image, the full H1 rehearsal is rerun on that image; rule (a) must give exactly zero and rule (d) must pass against P1 and F2 with the same margins. Both pass, the new image is accepted; otherwise stop." If accepted, the notebook's `IMAGE` is set to the new image (its only change). Details: objective 7 plan, 22 Dec records.
- *New code since Amendment 1:* the `e2` / `e3` modes of `predict_hidden.py`, which load the six models with their frozen T and write E1–E3 and the submission files; `--val-only` for the F2 reference run; exact CSV reading on pandas 2.x in the rehearsal checks. The B4 path (`s42` / `s43` / `s44` / `avg`) is unchanged.
- *Notebook:* `notebooks/kaggle_hidden_test_submit_o7.ipynb` (Kaggle `kaggle-hidden-test-submit-o7`), with `SUBMIT = e2 | e3`; the S1–S4 notebook is unchanged.
  - It runs offline, refuses any attached segmentation, crop or bundle output, and checks the package commit, the wheels, the nnU-Net hashes, the signed Objective 7 freeze file, both temperature files and all six checkpoints and T.
  - *Example-study test:* **PASSED** (22 Dec 2026, `kaggle-hidden-test-submit-o7` v1, `SUBMIT = e3`, `original` pinning). The first version got image `fc720c15…`, the rehearsal image, so the image rule did not apply. Every check passed: package 2d9071b and wheels `a5f6e26d…`, timm 1.0.22, 2 / 2 sagittal series segmented, 25 / 25 crops, 20 nnU-Net stacks (the 20 coordinate-pathway rows typed, as in hidden mode), six models with frozen T, all six submission files valid; `submission.csv` 25 rows, probabilities sum to 1, SHA-256 `35a468ef…` as logged; the image is in every `run_info.json` and in `scoring.json`. Run time 62 min, of which 56.5 min is fixed start-up before the first study (recursive input searches that walk the competition's `train_images`, 45 min in the first cell); the example study itself took 5.2 min. On the hidden test the start-up adds about 1 h to the 3.33 h pipeline estimate: about 4.4 h in all, under Kaggle's 9 h. Pushing a version does not submit; nothing has been submitted. Copy: `outputs/objective7_submit_o7_v1/`.

**Before signing: rehearsal on the 296 validation studies** (no ViT or ensemble touches the test split; no label is read):
- *Runtime (pass: E3 scaled to 716 studies under 7 h):* **PASSED** (22 Dec 2026, `kaggle-objective7-rehearsal-h1` v1): 82.5 min for 296 studies (segmentation 72.3, crops 5.3, bundles 2.9, Stage 2 six models 2.0 min), **3.33 h** scaled to 716. With the fixed start-up measured in the example-study test (56.5 min, input searches; see the notebook item above), the hidden-test run is estimated at **about 4.4 h including start-up, under the 7 h limit** (and Kaggle's 9 h).
- *Rule (a), Stage 2 exact:* the scoring code, fed the Phase 1 validation bundles, must reproduce the six models' frozen validation predictions (raw and scaled), E1–E3 and the submission files with difference 0. **PASSED on the GPU with timm 1.0.22** (22 Dec 2026, `kaggle-objective7-rehearsal-h1` v1): 0 difference for all six models raw and scaled (7,286 outputs each, 0 grades changed), E1–E3 and all six submission files. The scaled reference is computed on the machine running the check; a local Mac re-run differs by one ulp (2.2e-16) in about 3% of scaled cells (objective 7 plan, 22 Dec record).
- *Rule (d), P1 / F2 / H1 (1.5 × P1–F2, fixed in the plan):* **PASSED** (22 Dec 2026, `kaggle-objective7-rule-d` v1): all 22 checks. Largest centre shift P1–F2 0.1045 mm, P1–H1 0.0468, F2–H1 0.1053 (1.01 × the reference, the closest to the margin); stacks shifted > 0.001 mm 4,035 / 4,025 / 3,977; pixels not identical 5,471 / 5,454 / 5,464; grade changes within 1.5 × for all six models, E2 and E3. One stack changed slice in H1 (centre about halfway between two slices). Table in the objective 7 plan, 22 Dec record. On a failure the result is reported as it is, and the rule is not changed.

**Submission log (Amendment 2):** entries go in the table above, as S5 / S6.

**Sign-off (Amendment 2):** **Signed off by the PI, Dr. Lochan Shrestha, 22 December 2026. Amendment as committed at c789661; any later change is a new, dated amendment.**

## Amendment 2 results

Kaggle does not record when a submission was scored; "scored by" in the log is when the score was first seen.

**S5 (E2, three ViT-S/16 seeds averaged; exploratory, second look):** private **0.525510**, public 0.435575 (RSNA weighted log loss, lower is better).

- **Against S4 (E1, three B4 seeds averaged; private 0.603319, public 0.515554):** S5 is lower by 0.077809 on the private and 0.079979 on the public studies. The ViT arm differs from the B4 arm in both the encoder and the peak learning rate (6.25e-5 against 3e-4), so this is the effect of the two together, not of the encoder alone. No CI is possible, because the labels never reach us.
- **Against the S1–S3 primary mean (private 0.6533):** lower by 0.1278, but this sets a three-seed average against the mean of single-seed scores. The top three teams scored 0.389–0.391.
- **Equivalent places — SUPPLEMENT ONLY, not for the abstract or main text.** Counted as for S1–S4 (1,874 teams, Kaggle's rank-0 baseline row left out): S5 private 137, public 54 (S4 818 and 735).

**S6 (E3, three B4 and three ViT-S/16 seeds averaged; exploratory, second look):** private **0.538049**, public 0.453875. No error, so the score is final. Both Amendment 2 submissions are now scored, and no resubmission was needed.

- **Against S5 (E2, the three ViT seeds alone):** S6 is higher (worse) by 0.012539 on the private and 0.018300 on the public studies. Adding the three B4 seeds to the ViT seeds did not lower the score.
- **Against S4 (E1, the three B4 seeds alone):** S6 is lower by 0.065270 on the private and 0.061679 on the public studies.
- **Against the S1–S3 primary mean (private 0.6533):** lower by 0.1153, but this sets a six-model average against the mean of single-seed scores. The top three teams scored 0.389–0.391.
- No CI is possible for any of these differences, because the labels never reach us.
- **Equivalent places — SUPPLEMENT ONLY, not for the abstract or main text.** Counted as for S1–S5 (1,874 teams, Kaggle's rank-0 baseline row left out): S6 private 644, public 94 (S5 137 and 54). The private places of S5 and S6 are far apart although the scores are close, because 507 teams scored between them, 278 of them with the same score (0.532335).

## Leaderboard files: names removed (25 Dec 2026)

*Recorded 25 Dec 2026, at the PI's request (no change to the plan or any result):* the team names and Kaggle user names were removed from the two full leaderboard files. The new files are `private_full_2026-12-19_names_removed.csv` (SHA-256 `8c2e74bb2295db8b524fa2aaef881572f6a0cd9474daf1e66228d33b84b27d06`) and `public_full_2026-12-18_names_removed.csv` (SHA-256 `a3a3a499899114615b73b8e188fb4d3abe3a4338752c576e1e825f308c6e20ba`). Rows, order, ranks, scores and team IDs are unchanged. The SHA-256 values recorded above belong to the original files, which are in the git history (last at commit 1584288). Every place and summary figure in this plan was recalculated from the new files and is the same.
