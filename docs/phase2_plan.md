# PAHS-LumbarAI Phase 2 plan: Stage 2 grading on LumbarDISC

15 December 2026. Draft for the PI. It follows protocol v5 Section 5 (steps 4–7), Section 6 and Section 8. Proposed choices are marked **[proposed]**; the PI confirms them before code is written. Like Phase 1, every task ends with a check that must pass before the next starts.

## Scope

In scope:
- Stage 2 on the Phase 1 bundles (Task 7): the four-loss comparison on reference (coordinate) bundles, 3 seeds each.
- The best configuration retrained on nnU-Net bundles: the localization gap.
- A final, single evaluation on the 296 test studies against LumbarNet-25.

Later or out of scope:
- The ViT branch and benchmark ensembles (protocol step 5). This is a benchmark only and comes after the main result. **[proposed]**
- The "cropping vs localization" analysis on uncropped and fixed-margin input (6.2). **[proposed: later]**
- PAHS data of any kind.

## Model (protocol 4.3–4.4)

- **Input:** one bundle per study × level, made of four stacks. Each stack is 5 slices × 128 × 128, and the 5 slices enter as 5 input channels (2.5D).
  - midline sagittal T2 → sag T2 encoder
  - left and right parasagittal sagittal T1 → the sag T1 encoder, run on each side separately (shared weights)
  - level-matched axial T2 → axial T2 encoder
- **Encoders:** three EfficientNet-B4 encoders (timm, ImageNet weights, first layer adapted to 5 channels). **[proposed]**
- **Fusion:** pooled features are concatenated with a learned level embedding, then go through an MLP.
- **Heads:** 5 condition heads per level (canal, left/right foramen, left/right subarticular), 3 grades each. 25 outputs = 5 levels × 5 heads.
- **Laterality:** the left foramen head reads the left T1 features plus the shared features; the right foramen head reads the right. No flips anywhere, so laterality can't be swapped.
- **Missing stacks** (typed failures, e.g. no axial coverage): that encoder's features are replaced by zeros plus a "missing" flag. The grade is still predicted from the other stacks. **[proposed]**

## Training

- **Losses (step 4):**
  - distance-weighted cross-entropy (reference; weights 1.0 / 1.5 / 2.0, class weights 0.43 / 2.08 / 5.32);
  - CORN;
  - CORAL;
  - cross-entropy plus an ordinal-residual term.
- **Seeds:** 3 per arm (42, 43, 44), so 12 runs for step 4.
- **Augmentation:** rotation ±10° and intensity jitter only.
- **Optimiser:** AdamW, learning rate 3e-4 with cosine decay and 1 warm-up epoch, batch 32, mixed precision. **[proposed]**
- **Epochs and early stopping:** up to 60 epochs, early stopping on validation macro QWK with patience 10; the best checkpoint is kept. **[proposed]**
- **Validation for early stopping:** each arm uses validation bundles from its own pathway (reference arms on reference bundles, the nnU-Net arm on nnU-Net bundles).
- **Compute:** about 7,000 train bundles per epoch at 128 px. Estimate 1–2 min/epoch on a T4, so 1–2 h per run. Two seeds run in parallel on Kaggle's two T4s. Step 4 is about 6–8 Kaggle sessions, all on free GPUs.

## Decisions on validation, final numbers on test

The test set is used once (protocol 3, step 7). So every Section 8 decision made during Phase 2 is made on **validation** seed means, with the paired bootstrap over validation studies. **[proposed]** This covers:
- whether an ordinal loss is adopted (≥ 0.04 and CI excluding 0);
- the boundary-level QWK rule (≥ 0.05 lower), with boundary-adjacent = L1–L2 and L5–S1 against L2–L3 to L4–L5, and L5–S1 also reported separately (PI, 17 Dec 2026);
- the coordinates-vs-segmentation gap (> 0.05).

On test, the frozen configurations are evaluated once and the same rules are reported again. Validation QWK ran lower than test in the baseline (0.274 vs 0.326), so neither is over-read.

## Tasks

1. **Data loader.** Bundles plus `train.csv` grades → (4 stacks, missing flags, level, 5 labels with −1 for missing). Train/val only.
   - Check: every train/val bundle loads; labels match `train.csv` for 100 random bundles; test refused without `allow_test`; no flip in the augmentation; the 25 grade-less right-foramen crops (Task 4 note) come out as −1.
2. **Model and losses.** Encoders, fusion and heads; the four losses. Add the RSNA challenge's sample-weighted log loss (weights 1 / 2 / 4) to `metrics.py`; the current `log_loss` is unweighted.
   - Check: unit tests on synthetic data cover forward shapes, the masked-label loss, CORN/CORAL rank consistency, the weighted log loss on a hand-worked example, and a left/right swap test (swapping the T1 stacks swaps the foramen predictions).
3. **Training loop and Kaggle notebook.** Seeds, `run_info.json`, early stopping, checkpoints, validation predictions saved in the long format `metrics.py` reads, and two seeds on two GPUs.
   - Check: a smoke run (2 epochs, 50 studies) on Kaggle runs end to end, and the same seed gives the same first-epoch loss twice.
4. **Loss comparison** (protocol step 4): 4 losses × 3 seeds on reference bundles.
   - Check: all 12 runs finish; validation macro QWK per arm, as seed mean ± SD; paired bootstrap of each ordinal loss against cross-entropy; the Section 8 rule applied; the PI picks the loss.
5. **nnU-Net arm** (protocol step 6): the chosen loss on nnU-Net bundles, 3 seeds.
   - Check: the validation localization gap with its CI, and the boundary-level rule. QWK is also reported with and without the level-shift studies (needs the PI's verdicts).
6. **Final test evaluation** (protocol step 7): after the PI freezes the configurations, the chosen reference arm and the nnU-Net arm are evaluated once on test against the LumbarNet-25 saved predictions.
   - Reported: every Section 6.1 metric, with paired bootstrap (2,000 / 1,000 resamples) and the restricted analysis (outputs with ≥ 5 Severe).
   - H1 and H2 are judged with Section 8's last rule.
   - Calibration (PI, 17 Dec 2026): one temperature per model, fitted on all of validation (unweighted log loss) and frozen before test; validation calibration reported cross-fitted over two study-level halves. Primary metrics stay on raw probabilities; calibration metrics (RSNA weighted log loss, log loss, Brier, P(Severe) reliability) reported raw and temperature-scaled. See CLAUDE.md, "Calibration before test".

## PI decisions (15 Dec 2026)

- **Section 8 rules on validation.** During Phase 2 they are applied on validation seed means with the paired bootstrap; test is touched once, in Task 6.
- **Training settings as proposed:** three EfficientNet-B4 encoders with ImageNet weights, 5 slices as channels, AdamW 3e-4 with cosine decay, batch 32, up to 60 epochs, early stopping on validation macro QWK with patience 10.
- **Miscounted and level-shift train studies stay** in the nnU-Net arm's training data. Results are reported with and without them.
- **ViT/ensembles and the cropping-vs-localization analysis are deferred** until after Task 6.

## Protocol deviation (17 Dec 2026)

The Section 8 boundary rule triggered on validation in Task 5. The PI kept nnU-Net instead of switching to a SPINEPS-style segmenter. See `protocol_deviations.md`.

## Still open

1. **Bundle → encoder mapping and missing-stack handling** as described under Model (not yet explicitly confirmed).
2. **Axial angle tie** (`slices.angle_tie_deg` = 3°): confirm, since the bundles already use it.
