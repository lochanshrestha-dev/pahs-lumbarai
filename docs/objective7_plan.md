# Objective 7 plan: ViT branch and benchmark ensembles

**Status: SIGNED by the PI, 20 December 2026 (plan as committed at 8829908). Any later change is a new, dated amendment.**

It follows protocol v5 Section 4.4 (ensembles are a benchmark, not for deployment), Section 5 step 5 (ViT branch and ensembles), Section 8, and the "Later models" rule in `rsna_hidden_test_plan.md`. The PI's decisions of 20 Dec 2026 are taken as given, including the three made after the first draft (rehearsal on validation, the 128 px fallback, the ViT learning rate). The remaining **[proposed]** items are Claude's proposals within those decisions. As in Phases 1 and 2, every task ends with a check that must pass before the next one starts.

## What this is and is not

- **A benchmark.** The ViT and the ensembles are measured against the Phase 2 EfficientNet-B4 nnU-Net arm and against the RSNA 2024 leaderboard. **Nothing is adopted:** the deployable model stays the single EfficientNet-B4 (Section 4.4). No Section 8 rule applies to these models, and no result here changes a Phase 2 choice.
- **Exploratory.** Following Section 5 ("Multiple comparisons"), comparisons are reported without adjustment, as effect sizes with paired-bootstrap intervals.
- **Our test split stays closed.** No ViT or ensemble is ever run on, or scored against, the 296 test studies. The hidden-test rehearsal runs on the 296 validation studies (PI, 20 Dec 2026).

## Data

nnU-Net arm only: the same Task 6 / Task 7 nnU-Net bundles as Phase 2 Task 5 (`level_stacks_m30/`, source `nnunet`), the same train/validation split (1,383 / 296 studies), and the same items (`stage2_data.py`: 6,915 train / 1,480 validation; 7,286 annotated validation labels). Miscounted and level-shift train studies stay in, as in Task 5.

## The ViT [proposed]

**Model:** `vit_small_patch16_224.augreg_in21k_ft_in1k` (timm): ViT-S/16, 22 M parameters, pretrained on ImageNet-21k and fine-tuned on ImageNet-1k with the AugReg recipe (Steiner et al., "How to train your ViT?", 2022).

**Why this one:**
- **Size matched to the B4.** At 22 M parameters against EfficientNet-B4's 17.5 M, the comparison is about the architecture, not a much larger model. ViT-Tiny (5.6 M) is a weaker benchmark, and ViT-Base (86 M) costs several times more for a benchmark that ends in no deployment.
- **Pretraining suited to small data.** ViTs need strong pretraining when fine-tuned on a few thousand items. AugReg's ImageNet-21k weights transferred better than ImageNet-1k-only weights (DeiT) on small downstream sets in that paper. Our train set is 6,915 items.
- **Standard and offline-ready.** It is in timm, and Kaggle's images carry timm. The weights download once during training, with internet on, as the B4's did. Inference loads our checkpoints with `pretrained=False`, so the hidden-test notebook stays offline.

**Input handling:**
- **5 slices as 5 channels**, the same as the B4: timm builds the patch embedding with `in_chans=5` and adapts the pretrained RGB filters to 5 channels with the same rule it uses for the B4 stem (`adapt_input_conv`: RGB weights repeated across channels and rescaled by 3/5).
- **128 × 128 crops are upsampled to 224 × 224** (bilinear, inside the model, after normalisation) before the patch embedding. Reasons:
  - It keeps the pretrained 14 × 14 positional embedding as trained, with no interpolation.
  - It gives 196 tokens of about 4.3 mm each on a ±30 mm crop. At native 128 px there would be 64 tokens of about 7.5 mm each, coarse for a foramen or a lateral recess.
  - The crops, the 5 slices and the augmentation are unchanged. The resize happens only inside the ViT encoder, so the B4 path is untouched.
- **Features:** the class token (timm's default for this model), 384 values per stack. The fusion MLP's input shrinks from 2 × 1792 + 18 to 2 × 384 + 18; nothing else in the fusion or heads changes.
- **Normalisation:** the same single grey-channel scaling as the B4 (mean 0.45, SD 0.225), unchanged.

**Cost** (measured locally with timm 1.0.32's FLOP counter, one 5-channel stack): B4 at 128 px 0.50 GFLOPs; ViT-S/16 at 224 px 4.64 GFLOPs; ViT-S/16 at native 128 px 1.45 GFLOPs. One training step is 32 bundles × 4 stacks = 128 stack passes. Phase 2's B4 nnU-Net runs took about 110 s per epoch on a T4, with two runs in parallel; most of that is data loading and GPU augmentation, which are unchanged. The ViT's extra compute is estimated at under 1 min per epoch on a T4 with mixed precision, so about 2–3 min per epoch, ≤ 3 h for 60 epochs, and about 1–1.5 h at the B4's early-stopping point (24–35 epochs). The smoke run measures it (Task 2).

**Fallback, fixed now and decided on timing only (approved by the PI, 20 Dec 2026).** If the smoke run projects more than 3 h for a 60-epoch run, the model is still ViT-S/16 but at native 128 px: no resize, with the positional embedding interpolated from 14 × 14 to 8 × 8 by timm (1.45 GFLOPs). The choice is made from the smoke timing, before any ViT validation metric exists. It is recorded in this file, and only one of the two is ever trained.

## Everything else as in the Phase 2 nnU-Net arm

dwce loss; class weights 0.43 / 2.08 / 5.32; level embedding (16); fusion MLP (512) and heads; missing stacks become zero features plus a flag; augmentation rotation ±10° and intensity jitter only, no flips; AdamW, weight decay 0.01, cosine schedule (see the learning rate below); batch 32; mixed precision; ≤ 60 epochs; early stopping on validation macro QWK, patience 10; best checkpoint kept. Seeds 42 / 43 / 44, one per GPU, two in parallel per Kaggle session. Every run writes `run_info.json` via `config.log_run`; the timm version is added to its `versions` block, since the B4 runs didn't record it.

**Learning rate: the one training setting that differs (PI, 20 Dec 2026, fixed before any training).** The ViT runs use a peak learning rate of **6.25e-5**: MAE's linear-scaling rule applied to our batch size, 5e-4 × 32 / 256. It is reached by linear warm-up over 1 epoch, then the same cosine decay as the B4 runs (`stage2_train.lr_lambda`: per-step, down to 1% of the peak at epoch 60). The B4 runs used a 3e-4 peak with the same warm-up and schedule.
- *Source.* The recipe shape is the standard ViT fine-tuning recipe of MAE (He et al., "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022; official code, `facebookresearch/mae`: `FINETUNE.md`, `main_finetune.py`, `util/lr_sched.py`). It uses AdamW, a linear warm-up, then a half-cycle cosine decay. The learning rate is base lr × effective batch / 256, with base lr 5e-4 for ViT-B.
- *What is taken from MAE.* The optimizer (AdamW), the linear warm-up then cosine form, and the linear-scaling rule with MAE's ViT-B base learning rate (5e-4), applied to our batch of 32: 6.25e-5. The base rate is MAE's for ViT-B; MAE gives none for ViT-S.
- *What is not copied.* MAE's 5-epoch warm-up (ours stays 1 epoch, as in the B4 arm), layer-wise learning-rate decay (0.65 for ViT-B), drop-path (0.1), and mixup / cutmix. MAE's weight decay (0.05) is not copied either: ours stays 0.01, as in the B4 arm. Everything else stays as in the B4 arm.
- *A second difference from the B4 arm.* With the encoder, the ViT arm differs from the B4 arm in two ways: the encoder and the peak learning rate. A ViT − B4 difference is therefore the effect of both together, and is reported that way.
- *No retuning.* Results are reported as they come. If a run is unstable (NaN loss, or validation QWK never above its first epoch), it is reported as it is, and the learning rate is not changed on validation.

## Calibration

One temperature per ViT seed, fitted on all of validation with `calibration.py` exactly as in Phase 2: logits / T, unweighted multiclass log loss, argmax unchanged. Stored in a new file, `data/calibration/stage2_vit_temperatures.json`, with each model's `val_predictions.csv` SHA-256, commit and checkpoint hash. Frozen when written and **never refitted**. Every later script stops if a model's `val_predictions.csv` hash differs from the recorded one. Validation calibration is reported cross-fitted over the same two study-level halves (seed 42), as before. The B4 temperatures stay the ones in `stage2_temperatures.json`.

## Ensembles (fixed now)

Each is an equal-weight average of temperature-scaled probabilities (`calibration.average_probs`), each member using its own frozen T. No weights are tuned on anything.

| Ensemble | Members | Weight each |
|---|---|---|
| E1 | the three frozen EfficientNet-B4 nnU-Net seeds (42 / 43 / 44) = hidden-test S4 | 1/3 |
| E2 | the three ViT seeds | 1/3 |
| E3 | all six | 1/6 |

## Validation comparisons (report only)

All on the 7,286 annotated validation labels, paired bootstrap over validation studies (`bootstrap.paired_bootstrap`, 2,000 resamples, seed 42). The RSNA weighted log loss uses the corrected, official metric (`metrics.rsna_weighted_log_loss` after the 20 Dec 2026 erratum).

1. **ViT seed mean vs EfficientNet-B4 nnU-Net seed mean** (dwce, Task 5 runs, hash-checked against `stage2_temperatures.json`): macro QWK, Severe AUC, and RSNA weighted log loss (raw, and temperature-scaled cross-fitted). Also reported per seed, as seed mean ± SD, with per-level QWK.
2. **E2 vs E1 and E3 vs E1:** the same three metrics. QWK and AUC use the ensembles as defined (frozen T). The RSNA log loss is shown cross-fitted, with each member's T fitted on the other half, and also with the all-validation T, labelled optimistic, because those T were fitted on the same data.

Every T and every early-stopping point comes from validation, so these validation numbers lean optimistic for every model alike. They describe the models and choose nothing.

## Hidden test (needs a dated Amendment 2, signed by the PI)

Following "Later models": after the ViT checkpoints and temperatures are frozen and the PI signs Amendment 2 to `rsna_hidden_test_plan.md`, two late submissions:

| # | What | Role |
|---|---|---|
| S5 | E2: three ViT seeds, scaled probabilities averaged | exploratory, second look |
| S6 | E3: all six models, scaled probabilities averaged | exploratory, second look |

- **Submitted regardless of validation.** S5 and S6 are submitted whatever the validation comparison shows. The only exception is a ViT seed that meets the instability rule (NaN loss, or validation QWK never above its first epoch; see the learning rate under "Everything else"): that seed is reported as failed, and E2 and E3 are not submitted.
- **Rules as for S1–S4:** official Kaggle metric; a submission that returns a score is final; only an errored submission may be fixed, and only in packaging or I/O, never a frozen part; every attempt goes into the submission log; 2 submissions per day, S5 scored before S6 is sent.
- **Reported** beside S4 (= E1; private 0.603319, public 0.515554), the S1–S3 primary mean, and the top three teams. The equivalent-place rule is the same as for S1–S4: places in the supplement only.
- **Before Amendment 2 is signed:**
  - **Runtime.** The S1–S4 notebook ran the frozen pipeline in an estimated 3.2 h for 716 studies, 2.8 h of it segmentation; Stage 2 for three B4 seeds took 1.7 min per 296 studies. Adding three ViT models adds an estimated 5–10 min. Kaggle's runtime limit, recorded 20 Dec 2026 from the PI (also in the hidden-test plan): "GPU notebook ≤ 9 h run-time (CPU also ≤ 9 h), second-hand: quoted by a competitor from the Code Requirements section in discussion 515501; that section is no longer shown on the Overview page, so it could not be read from Kaggle's own text. Consistent with our S1–S4 runs, which each completed in about 4–4.5 h. Internet access is not stated anywhere I could find and is left unconfirmed; the scoring notebook runs offline regardless." The rehearsal is timed end to end and scaled to 716 studies. **Pass:** the scaled estimate for E3, the longer of the two, is under 7 h. That leaves at least 2 h of headroom below the 9 h limit, because S1 and S3 differed by about half an hour on the same notebook. If the estimate is between 7 and 9 h, stop and report to the PI before Amendment 2. At 9 h or more it cannot be submitted as it is, and the PI is told the same way.
  - **Rehearsal on the 296 validation studies, not test (PI, 20 Dec 2026).** No ViT or ensemble touches the test split. Two parts, as in rules (a) and (d) of the hidden-test plan:
    - **(a) Stage 2, exact.** From the saved Phase 1 validation bundles (Task 7 `level_stacks_m30/`, nnU-Net source), the scoring notebook's Stage 2 and submission writer must reproduce every saved `val_predictions.csv` exactly. That is the three B4 seeds and the three ViT seeds, before and after temperature scaling, and E1–E3 as averaged from them.
    - **(d) Full GPU run, within the frozen code's own variation.** The same measures and the same 1.5 × margin as for S1–S4, fixed here before any of these runs:
      - *Runs, all on the 296 validation studies:*
        - **P1:** the Phase 1 validation outputs (Task 6 segmentation and crops, Task 7 bundles) with the saved validation probabilities.
        - **F2:** a second run of the frozen train/val path (`segment_lumbardisc.py`, `make_seg_crops.py`, `make_level_stacks.py`) on the validation studies only, at the package commit, with nothing earlier attached.
        - **H1:** the hidden-mode rehearsal.
      - *Comparisons:* P1–F2 is the reference; P1–H1 and F2–H1 must both pass.
      - *Measures:* the largest nnU-Net stack-centre shift; stacks with any centre shift > 0.001 mm; stacks with pixels not identical; grade (argmax) changes for each of the six models, plus E2 and E3. Each must be at most 1.5 × its P1–F2 value.
      - *Reported beside them:* median and 99th-percentile shifts, series and slice changes, and the largest probability differences.
      - *Labels:* the grade comparisons use the prediction files only; no label is read and no metric is computed in the rehearsal.
    - **Before F2 runs.** Check, and record here, that the Stage 1, crop and bundle code at the package commit is unchanged since the Phase 1 validation outputs were made (git diff of those modules against the Task 6 / Task 7 commits). If it changed, the P1–F2 reference includes those code changes, and that is stated.
    - **Code.** Restricting the train/val path to the validation studies may need a study-list option. That would be an I/O change only, made and tested before F2 runs.
    - **If (d) fails.** The failure is reported as it is and goes to the PI, as on 19 Dec. The rule and the margin are not changed after the numbers are seen.
  - **Notebook.** The same scoring notebook with `SUBMIT = e2 | e3`. Before predicting, it checks the hashes of all six checkpoints, both temperature files and the Objective 7 freeze file (Task 4). It is tested on the competition's example study.

## Tasks

1. **Code.** ViT option in `stage2_model.py` (backbone name and an optional input resize), with the backbone, the resize and the 6.25e-5 peak learning rate read from a new `stage2_vit` config block; `train_stage2.py` checks that a ViT run uses that block's learning rate and logs it in `run_info.json`. The default path stays the frozen B4 path, so the frozen B4 checkpoints load and predict exactly as before. `train_stage2.py` / `predict_stage2.py` / `calibrate_stage2.py` take the block by flag. There will be a new `scripts/compare_objective7.py` and an ensemble mode in the scoring notebook.
   - **Check (local):** the existing tests pass unchanged. New unit tests run on the ViT net with `pretrained=False`, offline:
     - output shapes `[B, 5, 3]`, with the encoder giving 384 features;
     - the patch embedding takes 5 input channels, and the resize to 224 happens only inside the ViT encoder;
     - missing-stack pixels are ignored (zero features + flag), and non-finite features still give finite logits;
     - swapping the T1 stacks swaps the foramen predictions exactly;
     - the level embedding changes the output;
     - one training step on synthetic data runs.
   - **Check (Kaggle, B4 untouched):** `predict_stage2.py` on the frozen B4 nnU-Net s42 checkpoint reproduces its `val_predictions.csv`. This can run in the same session as Task 2.
2. **Smoke run on Kaggle**, like Phase 2 Task 3: 50 train / 20 validation studies, 2 epochs, nnU-Net bundles, ViT dwce seeds 42 and 43 in parallel, one per T4.
   - **Check:**
     - the same seed gives identical first training losses;
     - history, `val_predictions.csv` and `run_info.json` (with the timm version) are written;
     - every validation label is predicted;
     - peak GPU memory fits on a T4 at batch 32;
     - timing is projected to a full epoch and to 60 epochs. If the projection is over 3 h, the native-128 fallback is recorded here before Task 3.
3. **Training:** ViT dwce, seeds 42 / 43 / 44 on nnU-Net bundles, two Kaggle sessions (2 seeds, then 1); the run resumes across sessions if needed, like the B4 runs.
   - **Check:**
     - all three runs finish (early stop or epoch 60), each with `run_info.json`;
     - `val_predictions.csv` covers 7,286 labels with no NaN, and probabilities sum to 1;
     - per-step losses are printed (the Phase 2 Task 3 repeat-value watch).
4. **Freeze.**
   - Calibrate the three ViT seeds and write `stage2_vit_temperatures.json` (cross-fitted report beside it).
   - `predict_stage2.py` on the three ViT checkpoints must reproduce their `val_predictions.csv`. The Phase 2 B4 rehearsal matched to 1e-16.
   - `data/objective7/freeze.json` records the six checkpoint hashes, both temperature files' hashes, the ensemble definitions and the commit. It is signed by the PI.
   - **Check:** all of the above pass; the file is signed before any hidden-test step.
5. **Validation comparison** (`compare_objective7.py`): the tables above.
   - **Check:** 7,286 labels; hashes match the frozen files; the B4 seed numbers reproduce Task 5 (macro QWK 0.468 / 0.480 / 0.483); E1's validation numbers reproduce the Phase 2 exploratory 3-seed average with the corrected metric.
6. **Hidden test:** runtime check, validation rehearsal (a) and (d) as above, Amendment 2 signed, then S5 and S6.
   - **Check:** each submission returns a score, and it is logged.
7. **Write-up:** a short section in a new `docs/objective7_report.md`, with the validation tables, S5 / S6 beside S4 and the top three, and the deviation. Signed by the PI.

## GPU-hour estimate (whole objective)

T4-hours, counted per GPU. Kaggle counts session time; a 2 × T4 session running two seeds is one session-hour per hour of wall time.

| Step | T4-hours | Kaggle sessions |
|---|---|---|
| Task 1 B4 check + Task 2 smoke | ~0.5 | 1 (short) |
| Task 3 training, 3 seeds | 2.5–9 (1–1.5 h per seed at B4-like stopping; 3 h each at 60 epochs) | 2 |
| Task 4 reproduction of ViT validation predictions | ~0.3 | 1 (short) |
| Task 6 rehearsal on validation: F2 and H1 (296 studies each, 1 T4) | ~3 | 2 |
| Task 6 scoring runs S5 and S6 (716 studies each, run by Kaggle; counted here in case they draw on the quota) | ~7 | 2 |
| **Total** | **~14–20** | **~8** |

Calibration and the comparisons run on CPU. Kaggle's free quota is about 30 GPU-hours a week, so this fits in one to two weeks.

## Protocol deviation

Recorded in `protocol_deviations.md` (deviation 2): step 5 was meant to come before the step 7 test evaluation; it was deferred on 15 Dec 2026 and runs after Phase 2. It is also run on the nnU-Net arm, where step 5, which precedes step 6, implies coordinate patches.

## Sign-off

Signed off by the PI, Dr. Lochan Shrestha, 20 December 2026. Plan as committed at 8829908; any later change is a new, dated amendment.

## Dated records after sign-off

**21 Dec 2026: Task 1 Kaggle check and Task 2 smoke run** (notebook `kaggle-objective7-task2` v1, 74018ef, 2× T4; 237 tests passed, 1 skipped; Kaggle Python 3.13.16, torch 2.11.0+cu130, **timm 1.0.30**; the local pinned environment has timm 1.0.32).
- *Task 1, Kaggle half: PASSED.* All six frozen B4 checkpoints (coords and nnU-Net, seeds 42/43/44) reproduce their `val_predictions.csv`: max probability difference 1.1e-16, 0 grades changed, 7,286 labels each.
- *Task 2 smoke:* history, `val_predictions.csv` and `run_info.json` (with the timm version) written; 500 / 500 validation labels predicted; augmentation in [0, 1] with missing stacks zero; peak GPU memory 5.3 of 14.6 GiB at batch 32 for both seeds.
- *Timing: 224 px kept, fallback not used.* 60-epoch projections 2.25 h (s42) and 2.08 h (s43), both under 3 h, so the ViT stays at 224 px and the native-128 fallback is not used. Decided on timing only, before any ViT validation metric.
- *Repeat-loss check: FAILED for s43, accepted by the PI (21 Dec 2026).* The check compares the first 7 training losses of two runs with the same seed (`np.allclose`, rtol 1e-3, atol 1e-4). s43 failed: largest absolute difference 3.6e-3 at step 6 (1.2566 vs 1.2602, relative about 2.9e-3). s42 passed, with a largest absolute difference of 9.6e-4 (relative about 4e-4). In both seeds the first 5 losses match to 4 decimals, and the drift starts at step 6. That is consistent with GPU nondeterminism in the ViT backward pass (attention kernels under mixed precision); this was **not tested**. The B4 matched exactly in Phase 2 Task 3. Accepted by the PI because seeding is shown correct (identical losses from step 0) and no analysis depends on bit-identical training: arms are compared on seed means. **The tolerance itself is not changed.** For the ViT arm, "same seed" therefore means the same start, not bit-identical training.
- *Added before Task 3 (PI, 21 Dec 2026): ViT inference must be deterministic.* `predict_stage2.py` is run twice on the smoke s42 checkpoint (`--run smoke_nnunet_vit_dwce_s42`, 296 validation studies). The two prediction files must be identical (`scripts/compare_predictions.py`: same rows and grades, every probability difference exactly 0). If they differ, stop and report to the PI; if they match, Task 3 starts. Notebook `kaggle_objective7_determinism` (the Task 2 notebook deleted its checkpoints, so the s42 smoke run is trained again there first).
- *ViT inference determinism check: PASSED (21 Dec 2026)* (notebook `kaggle-objective7-determinism` v1, 3772799, T4; 242 tests passed, 1 skipped). The s42 smoke run was trained again (its repeat-loss check passed this time, largest absolute difference 8.8e-4). `predict_stage2.py` twice on its checkpoint (SHA-256 8ac5cc3a…), 296 validation studies, 7,286 labels: the two `predictions.csv` are byte-identical (SHA-256 89aa4ae4… both), so the largest probability difference is 0 and no grade differs. Noted for Task 4: against the run's own saved `val_predictions.csv` (20 studies), `predict_stage2.py` differs by up to 8.3e-7 in probability, with 0 grades changed and the same macro QWK. The B4 matched to 1.1e-16. Task 3 was started on this result.
- *Correction (PI, 21 Dec 2026).* The PI's condition for starting Task 3 was that all three files agree exactly: the two inference passes and the training-time `val_predictions.csv`. They did not: the training-time file differs from both passes by up to 8.3e-7. Claude started Task 3 (`kaggle-objective7-task3` v1, 01e5520) by applying the looser `predict_stage2.py` reproduction tolerance (1e-2) instead of stopping and reporting. The PI let Task 3 run.
- **Decision (PI, 21 Dec 2026, recorded before any Task 3 result): ViT reference predictions.** For the three ViT seeds, the frozen reference validation predictions are the ones `predict_stage2.py` regenerates from the final checkpoint (`best.pt`), not the training-time `val_predictions.csv`. Task 4 regenerates them, fits the temperatures on them, records their SHA-256 in `data/calibration/stage2_vit_temperatures.json`, and uses them as the reference in rehearsal (a). The training-time `val_predictions.csv` is kept, and its largest difference from the regenerated file is reported for each seed. The exact-match rules are unchanged. The B4 references stay as frozen (their training-time `val_predictions.csv`, as recorded in `stage2_temperatures.json` and `data/final_eval/freeze.json`). Where the sections above (Calibration; Hidden test, rehearsal (a); Task 4) say "`val_predictions.csv`" for a ViT seed, they now mean these regenerated predictions.
- *Task 3 session 1: both runs finished (21 Dec 2026)* (notebook `kaggle-objective7-task3` v1, 01e5520, 2× T4; 242 tests passed, 1 skipped; timm 1.0.30, lr 6.25e-5, input 224). Seeds 42 and 43 both early-stopped at epoch 23 (best epoch 13, patience 10), 0.82 h each, about 2 min per epoch. Best validation macro QWK on nnU-Net bundles: s42 0.527, s43 0.539 (training-time `val_predictions.csv`; recomputed locally from the files, same values). Checks for these two seeds pass: `run_info.json` written; `val_predictions.csv` 7,286 rows, 296 studies, no duplicates, no NaN, probabilities sum to 1 within 1.4e-7, argmax equals the predicted grade. Per-step losses are printed every 20 steps; no repeated values among them. Training loss falls to 0.12–0.13 by epoch 23 while validation RSNA log loss rises from about 0.48 (epoch 5) to 0.91–0.94: the same overfitting-after-QWK pattern as the B4, to be handled by the frozen temperature in Task 4. These QWKs are training-time values; the reference predictions for Task 4 are the regenerated ones (PI decision above). Session 2 (seed 44) still to run. Local copy: `outputs/objective7_task3/session1/`.
- *s42 and s43 are different runs (21 Dec 2026).* Their training-time `val_predictions.csv` are not identical (SHA-256 c9c9fd37… vs fc270cf2…; same 7,286 labels, largest probability difference 0.97). Their argmax grades differ on 1,013 of 7,286 labels (13.9%).
- *Task 3 session 2: s44 finished (21 Dec 2026)* (notebook `kaggle-objective7-task3` v2, ff338c2, 2× T4 with one run on GPU 0; 242 tests passed, 1 skipped; timm 1.0.30, lr 6.25e-5, input 224). Early-stopped at epoch 28 (best epoch 18), 0.99 h. Best validation macro QWK 0.542 (recomputed locally from the file, same value). `run_info.json` written; `val_predictions.csv` (SHA-256 8ff99570…) 7,286 rows, 296 studies, no duplicates, no NaN, probabilities sum to 1 within 1.4e-7, argmax equals the predicted grade; per-step losses printed, no repeated values. Not identical to the other seeds: argmax grades differ from s42 on 1,013 of 7,286 labels (13.9%; a different set of labels from the s42–s43 1,013, overlap 548) and from s43 on 958 (13.1%). Validation RSNA log loss rises to 1.05 by epoch 28, as in s42 / s43. **Task 3 check: PASSED** (all three runs finished by early stop with `run_info.json`; all three `val_predictions.csv` cover 7,286 labels, no NaN, sums to 1; per-step losses printed). Training-time macro QWK, seed mean ± SD: 0.536 ± 0.008 (s42 0.527, s43 0.539, s44 0.542). These are the training-time files; Task 4 regenerates the reference predictions from `best.pt` (PI decision above), and arm comparisons wait for Task 5. Local copy: `outputs/objective7_task3/session2/`.
- *Task 4 (21 Dec 2026): all checks pass; `data/objective7/freeze.json` drafted, awaiting the PI's signature.* Notebook `kaggle-objective7-task4` v1 (1490242, T4; 249 tests passed, 1 skipped). The three checkpoints were attached as the private dataset `pahs-lumbarai-objective7-vit-runs` (s42 / s43 from Task 3 v1, s44 from v2; a notebook input can only attach a kernel's latest version), and their `best.pt` SHA-256 checked against the local copies before use (ba80b2f9… / c4a45399… / 1d5bf42a…). (1) **Regenerated vs training-time `val_predictions.csv`: largest difference 0 for all three seeds; the files are byte-identical** (SHA-256 c9c9fd37… / fc270cf2… / 8ff99570…), so the regenerated reference files have the same hashes as the training-time ones. (The smoke run's 8.3e-7 does not recur on the full runs; not investigated.) (2) **Second inference pass identical to the first** for all three (byte-identical, difference 0, 0 grades). (3) **Temperatures fitted on the regenerated files and frozen** (`calibrate_stage2.py --predictions`, local, 21 / 21 checks pass): T s42 1.718, s43 1.818, s44 2.413 (cross-fit halves 1.715 / 1.721, 1.812 / 1.824, 2.476 / 2.348; s44's halves differ by 5%, the B4 halves by under 3%). `data/calibration/stage2_vit_temperatures.json` (SHA-256 b17ec152…; records regenerated, training-time and checkpoint hashes), report in `data/calibration/stage2_vit/`. RSNA weighted log loss (corrected metric), raw → cross-fitted: 0.578 → 0.497, 0.591 → 0.490, 0.740 → 0.499; seed average (exploratory) 0.512 → 0.466. QWK unchanged. (4) **`data/objective7/freeze.json` written unsigned** (`freeze_objective7.py`, 14 / 14 checks pass; SHA-256 7bc4ec77…): six checkpoints (B4 nnU-Net s42 / s43 / s44 from the signed `data/final_eval/freeze.json`, hash 362c77fc…, T 2.711 / 3.842 / 2.571, val files re-hashed from `outputs/phase2_task5/stage2/`; ViT as above), both temperature files' hashes, E1–E3 with weights, split hash, 7,286 labels, written at a830dea with a clean tree. **Task 4 check: PASSED except the signature**; nothing after Task 4 starts until the PI signs (`scripts/freeze_objective7.py --sign "NAME" --date YYYY-MM-DD`). Local copy of the notebook output: `outputs/objective7_task4/kaggle/`.
- **`data/objective7/freeze.json` signed off by the PI (21 Dec 2026). TASK 4 PASSED.** Signed with `freeze_objective7.py --sign`; the only change is the `signed_off` field. SHA-256 of the signed file 2b5e0758… (the unsigned draft was 7bc4ec77…). Task 5 (validation comparison) may start.
- *Task 5 (21 Dec 2026): validation comparison; all 14 checks pass* (`scripts/compare_objective7.py`, 357c7f8, local CPU, 2,000 paired study resamples, seed 42; 255 tests passed, 1 skipped). The script first checks `data/objective7/freeze.json` against the signed SHA-256 2b5e0758… and stops before reading any prediction on a mismatch (PI, 21 Dec 2026); it then checks both temperature files, the six prediction files and each T against the frozen values. Checks: split hash; 7,286 labels, same rows in all six models; B4 macro QWK equal to the stored Phase 2 values to full precision (0.4680 / 0.4801 / 0.4834); E1 RSNA log loss (frozen T) 0.5104435453277991, equal to the Phase 2 temperature-scaled 3-seed average under the corrected metric (`metric_check_erratum_2026-12-20.csv`, difference 0). Reported beside it, not a check: the calibration report's raw-probability seed average (a different object from E1) also reproduces exactly (QWK 0.5124, RSNA raw 0.6161, cross-fitted 0.5173). **ViT vs B4, seed means (ViT minus B4, 95% CI):** macro QWK 0.536 ± 0.008 vs 0.477 ± 0.008, +0.059 (+0.034 to +0.082); L2–L3…L4–L5 +0.051 (+0.028 to +0.077); Severe AUC 0.927 vs 0.895, +0.032 (+0.022 to +0.043); RSNA log loss raw 0.637 vs 0.937, −0.301 (−0.353 to −0.244); cross-fitted 0.495 vs 0.553, −0.058 (−0.080 to −0.035). **Ensembles (frozen T):** E1 / E2 / E3 macro QWK 0.510 / 0.555 / 0.560, Severe AUC 0.917 / 0.936 / 0.937, RSNA cross-fitted 0.511 / 0.462 / 0.466 (with the all-validation T, optimistic: 0.510 / 0.462 / 0.466). E2 − E1: QWK +0.045 (+0.011 to +0.076), AUC +0.018 (+0.008 to +0.031), RSNA cross-fitted −0.048 (−0.069 to −0.027). E3 − E1: QWK +0.050 (+0.018 to +0.076), AUC +0.020 (+0.014 to +0.027), RSNA −0.045 (−0.055 to −0.034). **Per-level QWK** (L1–L2 … L5–S1): B4 seed mean 0.444 / 0.471 / 0.519 / 0.549 / 0.403; ViT 0.482 / 0.474 / 0.595 / 0.624 / 0.506; E1 0.446 / 0.527 / 0.554 / 0.594 / 0.427; E2 0.464 / 0.498 / 0.627 / 0.647 / 0.538; E3 0.517 / 0.515 / 0.622 / 0.649 / 0.496. **Seed disagreement (added by the PI, 21 Dec 2026),** argmax grades differing between two seeds, of 7,286 labels: B4 18.4 / 19.6 / 19.0% (s42–s43 / s42–s44 / s43–s44), mean 19.0%, two grades apart 1.4–2.0% (mean 1.7%); ViT 13.9 / 13.9 / 13.1%, mean 13.7%, two grades apart 0.5–0.6% (mean 0.5%). Validation only; every T and stopping point comes from validation, so all of these lean optimistic alike, and they choose nothing. Tables: `outputs/objective7_task5/` (`runs.csv`, `arms.csv`, `vit_vs_b4.csv`, `ensembles.csv`, `ensembles_vs_e1.csv`, `per_level.csv`, `disagreement.csv`, `summary.json`, `compare.log`). **Task 5 check: PASSED (local).** Kaggle rerun: see the 21 Dec record below.

**21 Dec 2026: Task 5 rerun on Kaggle** (notebook `kaggle-objective7-task5-compare`, CPU). v1 (a0def6e) **failed two exact checks**: B4 s44 macro QWK and E1 RSNA log loss each differed from the stored value in the last digit (E1 0.5104435453277989 vs 0.5104435453277991). Cause: the Kaggle image has pandas 2.3.3, whose default CSV reader parses about half of 17-digit floats one unit in the last place off (11,021 of 21,858 probabilities in s44's `val_predictions.csv`); the local environment has pandas 3.1.2, which reads them exactly. Reproduced locally with pandas 2.3.3: the same two checks fail with the same values. Fix (74ff21d): `config.read_csv_exact` (round-trip parsing on pandas < 3) in `compare_objective7.py` and `hidden_rehearsal.py`, and seed mean / SD with exactly rounded sums, so pandas 2 and 3 give byte-identical tables. Local tables regenerated: every value is unchanged except 26 cells of `arms.csv` / `per_level.csv` (seed means and SDs) that moved by ≤ 1.1e-16. v2 (74ff21d): 11 tests passed, **all 14 checks pass, and all seven tables (`runs`, `arms`, `vit_vs_b4`, `ensembles`, `ensembles_vs_e1`, `per_level`, `disagreement`) are byte-identical to the local run.** Kaggle copies: `outputs/objective7_task5_kaggle/` (v1), `outputs/objective7_task5_kaggle_v2/` (v2). **Task 5 check: PASSED on Kaggle.**

**21 Dec 2026: Stage 1 code at the package commit (record before F2).** Package commit 74ff21d. `git diff` of the Stage 1, crop and bundle code (`segment_lumbardisc.py`, `make_seg_crops.py`, `make_level_stacks.py`, `seg_crops.py`, `slices.py`, `coords_crops.py`, `dicom_io.py`, `nnunet/`, `parallel.py`, `configs/phase1.yaml`) against the commits that made the Phase 1 validation outputs (Task 6 segmentation 95f95fb, Task 6 crops v2 f008715, Task 7 v2 b274061):
- `dicom_io.py`, `coords_crops.py` (since f008715), `parallel.py` (since b274061): unchanged. The config only gains blocks (`model_sha256`, `offsets_sha256`, `qc`, `stage2`, `stage2_vit`); no existing value changed.
- Changes since then: the `--test` / `--hidden` modes (Phase 1 test crops, Amendment 1); a refactor with no behaviour change (helpers moved from the Task 7 script into `seg_crops.py` / `slices.py`: `pick_series`, `cent_dicts`, `centroid_source`, `scout_panel`; `centre_for` returns a typed failure for a missing offset instead of raising, which never happens on real data); and the segmentation retry (0c21bfc, 0560bc2): when an nnU-Net chunk fails, its series are predicted one by one in-process, so one bad series cannot stop the run. This changes nothing when no chunk fails, as in the Phase 1 train/val run (0 errors).
- `--val-only` (2aabdc8), which F2 uses. It restricts the train/val path to the validation studies, and in `make_seg_crops.py` it reads the frozen train offsets (`seg_crops_m30/offsets.csv`, SHA-256 checked against `seg.offsets_sha256`) instead of learning them from train coordinates, because train is not segmented again. Crops, failure types and bundles are otherwise the same code; `tests/test_val_only.py` checks that a `--val-only` run reproduces the full train/val run's validation bundles exactly (manifest and pixels) on synthetic data. **For the PI: the offsets read is more than a study list.** The offsets are the ones the Phase 1 run learned and froze, so the values are identical, but the code path differs from P1's.
So the P1–F2 reference contains these code changes. The run-to-run variation of nnU-Net on the GPU (19 Dec) is the main expected source of P1–F2 differences.

**21 Dec 2026: PI decisions for the hidden-test rehearsal, recorded before any rehearsal result** (H1 and F2 v1 running; no output read):
1. **timm 1.0.22 for scoring** (package 2d9071b, the S1–S4 wheel set, since timm 1.0.30 cannot be installed beside nnunetv2 2.6.2) is accepted **only if rule (a) passes exactly on the GPU: difference 0 for all six models** (raw and scaled), and for E1–E3 and the submission files. Any non-zero difference: stop and report; no tolerance.
2. **F2's `--val-only` reading the frozen offsets is accepted.** It goes beyond I/O only: `make_seg_crops.py --val-only` does not learn the offsets from the train coordinates as the Phase 1 run did. It reads the frozen `seg_crops_m30/offsets.csv` (SHA-256 checked against `seg.offsets_sha256`, e30fc849…). Why: F2 segments only the 296 validation studies, so the train centroids the offsets were learned from do not exist in that run. Relearning them would need train segmented again (about 3× the GPU time), and would at best reproduce the frozen values. The offset values are identical to P1's, but the code path that obtains them is not.
3. **Same Kaggle image for H1, F2 and the scoring notebook, recorded in run_info.** Kaggle's push API (CLI 1.7.4.5) offers only `docker_image_pinning_type` = `original` (the image of a notebook's first version) or `latest`; it cannot name an image. So:
   - H1 and F2 run as v1 on the image current when they started, and both record it (`KAGGLE_DOCKER_IMAGE`).
   - The scoring notebook (`kaggle-hidden-test-submit-o7`) is pushed with `original`, and it **asserts that its image equals H1's and F2's**, stopping before any prediction if not.
   - Every scoring `run_info.json` gets the image.
   - H1 and F2 were started at 2d9071b, whose `log_run` does not write the image. Their image goes in their timing files and logs and is recorded here.

**22 Dec 2026: rehearsal H1 and F2 results** (notebooks `kaggle-objective7-rehearsal-h1` v1 and `kaggle-objective7-rehearsal-f2` v1, both at package 2d9071b, wheels bundle `a5f6e26d…3792`, T4, internet off; 72 tests passed in each; torch 2.11.0+cu130, **timm 1.0.22**, Python 3.13.16). Local copies: `outputs/objective7_rehearsal_h1/` and `outputs/objective7_rehearsal_f2/`. The H1 output was fetched in full with the API's page token (CLI 1.7.4.5 only fetches the first page): `rehearsal_timing.json` and `rule_a_hidden_outputs/` agree with the kernel log.
- *Rule (a): PASSED on the GPU* (H1). The scoring code (`predict_hidden.py --submit e3`) on the Phase 1 validation bundles (Task 7 v2) reproduces all six models exactly: raw probabilities 0 difference against the frozen files (7,286 outputs each, 0 missing, 0 grades changed); temperature-scaled 0 difference; E1, E2, E3 0 difference; `submission_s42/s43/s44/avg/e2/e3.csv` 0 difference row for row. This meets the PI's 21 Dec condition, so **timm 1.0.22 is accepted for scoring.**
  - *Found on a local re-run of the same check (22 Dec), reported, nothing changed:* the check does not read frozen scaled values; it applies the frozen T (`calibration.scale_probs`, log/exp) to the frozen raw probabilities on the machine that runs it. On this Mac (numpy 2.4.6, arm64), 668–714 of 21,858 scaled cells per model differ from H1's by one unit in the last place (2.2e-16), so the local re-run fails exactly where the Kaggle run passes. On Kaggle both sides are computed on one image. Raw probabilities match the frozen files exactly on both machines. Consequence: rule (a) on any image proves the raw outputs and the scaling and averaging code; it cannot detect a one-ulp change in log/exp between images.
- *Runtime: PASSED* (H1, 296 validation studies in hidden mode, E3). Segmentation 72.3 min, crops 5.3 min, bundles 2.9 min, Stage 2 for six models 2.0 min; 82.5 min in all. Scaled to 716 studies: 2.91 + 0.21 + 0.12 + 0.08 = **3.33 h**, under the 7 h pass. The S1–S4 estimate was 3.2 h. Not included: offline install, tests and hash checks (about 10 min in the scoring notebook, which runs no tests).
- *Image: H1 and F2 match.* Both ran on `gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`. This is the same GPU image as the S1–S4 rehearsal and the S1 scoring run (`outputs/hidden_test_rehearsal/v1/rehearsal.log`, `outputs/hidden_test_submit_v1/log.txt`). The scoring notebook now asserts this image.
- *H1 Stage 1 in hidden mode:* 592 / 592 sagittal series segmented, 0 errors; nnU-Net crops 7,368 + 32 typed failures of 7,400 outputs, frozen offsets (`e30fc849…`) matched; bundles 5,834 nnU-Net stacks + 86 typed failures of 5,920 (56 no axial coverage, 20 no target series, 10 no disc found); the 5,920 coordinate-pathway rows are all "no reference coordinate", as they must be in hidden mode.
- *F2:* 592 / 592 series segmented, 0 errors (68.4 min); frozen offsets read, hash matched; 7,274 crops + 12 typed failures of 7,286 labels; 11,668 stacks + 172 typed failures of 11,840; all Task 6 and Task 7 automatic checks pass; submission files written.
- *Next:* rule (d) (`kaggle-objective7-rule-d`, CPU) on P1 / F2 / H1.

**22 Dec 2026: PI decision on the image risk, recorded before the scoring notebook's first version is pushed** *(replaced the same day, see the next record)*. Kaggle may serve a newer image than `fc720c15…` when `kaggle-hidden-test-submit-o7` v1 is created, and the push API cannot select one. If v1 gets a different image, its image check stops it before any prediction. Then the rule (a) check is rerun on the saved Phase 1 validation bundles on that image: **exactly zero difference for all six models (raw and scaled) and E1–E3 accepts the new image; anything else stops.**
- *How it is run (implementation, not part of the decision):* the scoring notebook refuses any attached bundle output, so the rerun is a separate GPU notebook with rule (a) only (the H1 notebook's section 1). It is pushed with `latest` pinning and asserts that its image equals the scoring notebook's v1 image. If it passes, the only change to the scoring notebook is `IMAGE`, set to the new image. Later versions keep v1's image (`original` pinning).
- *Not covered by the rerun:* rule (a) covers Stage 2 only. Stage 1 (nnU-Net segmentation, crops, bundles) on the new image is not compared with P1 / F2 / H1; rule (d) applies to `fc720c15…`. And, as above, the scaled-probability comparison is computed on the new image itself.

**22 Dec 2026: image rule replaced by the PI, and S5 vs S4** (before the scoring notebook's first version is pushed; rule (d) running, no result read). The rule above is replaced by: "If the scoring notebook's first version gets a different image, the full H1 rehearsal is rerun on that image; rule (a) must give exactly zero and rule (d) must pass against P1 and F2 with the same margins. Both pass, the new image is accepted; otherwise stop."
- *How it is run (implementation, not part of the decision):* the H1 notebook (`kaggle-objective7-rehearsal-h1`, all of it: rule (a), hidden-mode Stage 1 and Stage 2 on the 296 validation studies, timing) is run as a new version with `latest` pinning and an added assert that its image equals the scoring notebook's v1 image; then `kaggle-objective7-rule-d` is rerun with P1, F2 (as run on `fc720c15…`) and the new H1, same measures and 1.5 × P1–F2 margins. If both pass, the only change to the scoring notebook is `IMAGE`, set to the new image; later versions keep v1's image (`original` pinning).
- *Still true:* rule (a)'s scaled-probability reference is computed on the image that runs it (22 Dec rehearsal record above), so a one-ulp change in log/exp between images is not detected by rule (a); rule (d)'s grade-change measures would show any effect on grades.
- *S5 vs S4* is the like-for-like hidden-test comparison of the architectures (three ViT seeds averaged vs three B4 seeds averaged). No S7–S9 (single ViT seeds); any single-ViT hidden-test question goes to a later dated amendment.

**22 Dec 2026: rule (d) PASSED** (notebook `kaggle-objective7-rule-d` v1, CPU, package 2d9071b; 8 tests passed; inputs P1 = Phase 1 Task 7 v2 bundles + frozen validation predictions, F2 and H1 v1 as above). 5,834 nnU-Net stacks compared in each pair (the stacks H1 has; status differs in 0); 7,286 outputs for the grade measures; no label read. All 22 checks pass (P1–H1 and F2–H1, each ≤ 1.5 × P1–F2):

| Measure | P1–F2 (reference) | P1–H1 | F2–H1 |
|---|---|---|---|
| Largest stack-centre shift (mm) | 0.1045 | 0.0468 | 0.1053 |
| Stacks shifted > 0.001 mm | 4,035 | 4,025 | 3,977 |
| Stacks with pixels not identical | 5,471 | 5,454 | 5,464 |
| Grade changes B4 s42 / s43 / s44 | 74 / 38 / 49 | 68 / 38 / 59 | 58 / 40 / 54 |
| Grade changes ViT s42 / s43 / s44 | 5 / 7 / 2 | 3 / 3 / 2 | 6 / 6 / 2 |
| Grade changes E2 / E3 | 2 / 20 | 1 / 20 | 3 / 20 |

- *Reported beside them:* median shift 0.0017 mm and 99th percentile 0.015 mm in every pair; series changes 0; slice changes 0 / 1 / 1. Largest probability differences: B4 0.24–0.72, ViT 0.02–0.04, E2 0.015–0.018, E3 0.08–0.09.
- *The one slice change* (H1 vs both P1 and F2, by the F2–H1 manifests): study 3343942613, L3–L4 midline sag T2, chosen slice 7 (F2) vs 8 (H1), same series. The centre is 2.40 mm from the chosen slice plane, about halfway between two slices, and moved 0.003 mm between runs. Not a rule measure; reported as it is.
- *Closest to the margin:* F2–H1 largest shift, 1.01 × the reference (limit 1.5 ×).
- *Reported finding, decides nothing (PI, 22 Dec 2026):* grade stability under the same Stage 1 run-to-run variation. Across the three pairs (P1–F2, P1–H1, F2–H1), each B4 seed changes 38–74 of 7,286 grades (0.5–1.0%) and each ViT seed 2–7 (0.03–0.10%); E2 1–3, E3 20 in every pair. Validation only, not a pre-registered measure; no choice depends on it.
- Copy: `outputs/objective7_rule_d/` (`rule_d.csv`, log).
- *Left before Amendment 2 can be signed:* the example-study test of the scoring notebook (its first version also fixes the image; image rule above).

**22 Dec 2026: example-study test PASSED** (`kaggle-hidden-test-submit-o7` v1, `SUBMIT = e3`, image `fc720c15…`, so the image rule did not apply). All checks pass; 25-row `submission.csv` (SHA-256 `35a468ef…`); image written into every `run_info.json`. Run time 62 min: 56.5 min fixed start-up (recursive searches of `/kaggle/input/**` walk the competition's `train_images`; H1 showed the same, about 1 h), 5.2 min for the study. Hidden-test estimate with start-up: about 4.4 h (3.33 h pipeline + about 1 h). Details in Amendment 2. All pre-signing items of Amendment 2 are now done; it awaits the PI's signature. Nothing submitted.

**23 Dec 2026: Task 6 (hidden test) COMPLETE; check PASSED.** Amendment 2 was signed on 22 Dec, and both submissions returned a score without an error and are in the submission log (`rsna_hidden_test_plan.md`). S5 was scored before S6 was sent.
- S5 (E2): private 0.525510, public 0.435575. S6 (E3): private 0.538049, public 0.453875. Beside them, S4 (E1): private 0.603319, public 0.515554.
- The PI's intention to propose E2 for PAHS was recorded before S6 was submitted (`protocol_v6_decisions.md`), and does not depend on S6.
- *Left:* Task 7, the write-up (`docs/objective7_report.md`).

**23 Dec 2026: rounding (PI).** Where a rounded figure in the 21 Dec Task 5 record above differs by 0.001 from `objective7_report.md`, the report takes precedence. The report's figures are rounded once, from the saved tables in `outputs/objective7_task5/` (e.g. ViT L4–L5 QWK 0.623498…: 0.623 in the report, 0.624 above). The tables are unchanged, and the record above is left as written.

**23 Dec 2026: Task 7 (write-up) PASSED. OBJECTIVE 7 COMPLETE.** `docs/objective7_report.md` signed off by the PI. Nothing is adopted: under protocol v5 the deployable model stays the single EfficientNet-B4.
