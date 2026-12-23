# PAHS-LumbarAI Pilot Study Protocol (v6)

**Proposed amendment, finalized 23 December 2026 · Dr. Lochan Shrestha · PAHS-IRC registration no. 10620261372 · awaiting IRC approval**

PAHS-IRC approved the study on 22 December 2026, for the period to 30 September 2027. The approved text is v5 (4 December 2026), listed in the approval letter as version 3. Version 6 is a proposed amendment to it. **Until the IRC approves this amendment, v5 stays in force and nothing new in v6 is used on PAHS patients or their data.**

**Research team:** Dr. Lochan Shrestha (principal investigator), Huma Subhani and Rukmina Adhikari (co-investigators).

Version 6 does two things: it changes the grading model that will be used at PAHS, and it reports the work done on public data since v5, including where we departed from v5. No PAHS data has been collected or seen.

**Funding:** self funded, as approved (NPR 198,500, Section 10).

## What changed in v6

| Change | Why | Section |
| --- | --- | --- |
| PAHS grader is the average of three ViT-S/16 models, not one EfficientNet-B4 | It agreed better with the radiologists' grades on public data and gave fewer Severe discs a Normal/Mild grade | 4.4 |
| The average of three EfficientNet-B4 models is run on the same PAHS images, for comparison only | Shows whether the gain holds on local patients. It is not an alternative grader | 6.4 |
| No tuned Severe threshold at PAHS; "Moderate or worse" is the second positivity rule | Too few Severe cases to set stable thresholds for most outputs | 6.4 |
| Every Severe label graded Normal/Mild is listed and reviewed | These are the most serious misses | 6.4 |
| Feasibility check on the study computer before use | The grader is now three models | 4.6 |
| De-identified PAHS studies are processed on one secure study computer, under set conditions | Keeps the images under the research team's direct control, with no outside company involved | 4.6, 9.1 |
| 40 PAHS studies are segmented to test the localizer (v5 said 30 to 50) | Gives one fixed number | 2, 4.5 |
| If the localizer needs fine-tuning, it is assessed by five-fold cross-validation | v5 would have tested it on the same studies it was tuned on | 4.5, 8 |
| PAHS images are never uploaded to Kaggle, Colab or similar free services; any rented computing needs prior IRC approval | v5 allowed external computing without naming these limits | 9.1 |
| The consent form says where de-identified images are processed | Follows from the two changes above | 9.2 |
| Results on public data and outcomes of the decision rules added | Obtained after v5 was written | 1.1, 8 |
| Two deviations from v5 reported | The IRC should review the amendment knowing about them | 8.1 |
| The work plan is given here, from January to September 2027 | v5 referred to a separate document for it. This one fits the approved study period | 10.1 |
| Corrections: number of LumbarDISC studies used, structures labelled in SPIDER, access to LumbarDISC | v5 was inaccurate or is now out of date | 3, 4.2, 9.1 |

**What has not changed:** the general objective, the hypotheses, the single nnU-Net localizer, patient procedures, how consent is taken, the reference standard, the primary PAHS outcome, the sample size and the total budget. The model's output still never affects patient care.

### Carried over from v5

These changes were made in v5 and still apply, except that the tuned operating point is no longer used at PAHS.

| Change | Why | Section |
| --- | --- | --- |
| Grades are three classes: Normal/Mild (0), Moderate (1), Severe (2) | LumbarDISC has no separate "none" grade; v4 and the CRF wrongly used four | 3, 5, 6.5a |
| Every arm trained with at least 3 seeds; comparisons use seed means | Identical single-stage runs spanned 0.326 to 0.352 QWK | 5, 8 |
| Decision thresholds raised above seed noise | v4's 0.02 and 0.03 QWK triggers were smaller than run-to-run variation | 8 |
| Operating point fixed in advance for both models | The 39.4% false-positive rate depends on argmax; threshold tuning alone could move it | 6.1 |
| Same 296-study test set, compared patient by patient | Baseline test predictions are saved (seed 42, 70/15/15 split) | 3, 6.2 |
| Fuller metric set, including the challenge's weighted log loss | Reviewers asked for it; leaderboard comparison needs it | 6.1 |
| Separate encoder per sequence; level-matched axial and parasagittal slices | Stacking sequences as channels added nothing in the single-stage ablations | 4.3 |
| Grad-CAM demoted to a secondary check | The stage-1 crop is the localization; pooled-head Grad-CAM could not localize | 6.3 |
| New reason for testing ordinal losses | The 1.0/1.5/2.0 weight matrix is near-linear and never matched QWK's quadratic weighting | 5 |
| Hallinan et al. described correctly | They reported Gwet's AC1, not kappa, and graded every level | 11.1 |
| One named localizer: the SPIDER-trained nnU-Net; dataset coordinates kept only as a reference on public data | PAHS IRC comment, 4 December 2026: no either/or at this stage | 2, 4 |
| Measurable general and specific objectives, with hypotheses | PAHS IRC comment, 4 December 2026: objectives were vague | 2 |

## 1. Background and rationale

The single-stage model is stuck at about 0.33 QWK, and the two-stage design has to beat that clearly. LumbarNet-25 (EfficientNet-B4, distance-weighted cross-entropy, whole-image input) was evaluated on a strictly held-out test set of 296 studies, with 7,285 annotated labels of which 505 were Severe. Confidence intervals come from a patient-level bootstrap.

| Metric | Single-stage baseline (95% CI) |
| --- | --- |
| Macro QWK, 25 outputs | 0.326 (0.282–0.365) |
| Macro QWK, L2–L3 to L4–L5 only | 0.361 |
| Macro AUC, Severe vs rest (23 evaluable outputs) | 0.821 (0.797–0.844) |
| Macro AUC, Moderate-or-worse vs Normal/Mild | 0.785 (0.762–0.808) |
| Pooled Severe sensitivity / specificity / PPV / F1 | 0.653 / 0.862 / 0.260 / 0.372 |
| PR-AUC, Severe (pooled / macro) | 0.344 / 0.256 |
| L4–L5 canal stenosis QWK / AUC | 0.380 (0.289–0.466) / 0.809 (0.745–0.868) |
| L4–L5 canal stenosis false-positive rate at argmax | 39.4% (sensitivity 0.905, specificity 0.606) |
| L5–S1 mean kappa / AUC | 0.137 / 0.677 |

A model retrained on sagittal T2 alone scored 0.352 QWK and 0.836 AUC, and one on sagittal T2 + T1 scored 0.330. We take 0.33 to 0.35 as the ceiling for whole-image input. Three identical trainings also spanned 0.326 to 0.352, so any claimed gain smaller than about 0.03 QWK could be noise.

The errors point at localization. The pooled confusion matrix shows the model mostly over-calls normal discs: of 5,495 Normal/Mild labels, 1,207 were called Moderate and 502 Severe. The fixed 20% top and bottom crop also cut off about 8% of annotated L5–S1 locations. L5–S1 agreement fell from 0.33 QWK for discs well inside the crop to 0.17 near the edge and 0.05 outside it. One published model reached a specificity of 0.864 for central canal stenosis (Tumko et al., 2024), against our 0.606. The two are not directly comparable: theirs is for stenosis being present or absent, ours is for Severe against the rest at L4–L5. The figure still suggests that a much lower false-positive rate is achievable.

Four improvements are tested in this study:

1. A two-stage pipeline that locates and crops each disc with an nnU-Net before grading (Section 4).
2. Prospective validation at PAHS, the first evaluation of this kind in a South Asian low-resource setting (Section 6.4).
3. Vision Transformer (ViT) grading models and ensembles, planned in v5 as a benchmark and now proposed for PAHS (Section 4.4).
4. CORN and CORAL ordinal losses in place of distance-weighted cross-entropy (Section 5).

The case for a two-stage design rests on three kinds of evidence, and we weigh them differently:

- **Engineering precedent, not peer-reviewed.** Nearly all top RSNA 2024 solutions, including the first three, localized each level before grading it, according to their public writeups.
- **One peer-reviewed study.** An anatomy-guided framework transferred a SPIDER-trained parser to LumbarDISC and reported macro F1 about 0.78, kappa about 0.77 and patient-level AUC about 0.89 ([Frontiers in Medicine, 2026](https://doi.org/10.3389/fmed.2026.1848548)). It uses a different architecture and hasn't been replicated.
- **Analogy from other modalities.** Segment-then-classify pipelines beat single-stage baselines in breast ultrasound, OCT, histopathology and dermoscopy. That supports plausibility only.

No fairness analysis is possible on the public data: demographics, scan dates and institution IDs aren't released. Methods will state this for TRIPOD+AI.

### 1.1 Results on public data since v5

The main public-data evaluation is finished. The two-stage pipeline clearly beat the single-stage model, and both hypotheses were supported. The test set was used once, on 17 December 2026, with all choices signed off beforehand. These results are for EfficientNet-B4 graders. The coordinate version was named in advance as the primary test of both hypotheses, with nnU-Net reported beside it.

| 296-study test set (95% CI); two-stage values are means of three seeds | Single-stage baseline (one model) | Two-stage, dataset coordinates | Two-stage, nnU-Net (the PAHS pathway) |
| --- | --- | --- | --- |
| Macro QWK, 25 outputs | 0.326 (0.279–0.362) | 0.569 (0.524–0.598) | 0.514 (0.472–0.543) |
| Macro AUC, Severe vs rest | 0.821 | 0.909 | 0.896 |
| Pooled Severe sensitivity / specificity | 0.653 / 0.862 | 0.597 / 0.956 | 0.576 / 0.948 |
| L4–L5 canal false-positive rate | 39.4% | 10.9% | 9.6% |
| L4–L5 canal Severe sensitivity | 0.905 | 0.762 | 0.841 |

The interval for the baseline QWK differs slightly from the one in the table above (0.282–0.365) because it comes from a different bootstrap run. The estimate is the same.

- **H1 supported.** Macro QWK rose by 0.244 (0.203 to 0.275) with coordinates and by 0.188 (0.152 to 0.220) with nnU-Net.
- **H2 supported.** The L4–L5 canal false-positive rate fell by 28.5 points (22.8 to 34.3) with coordinates and by 29.8 points (23.9 to 35.3) with nnU-Net.
- **There is a cost.** At the top grade, the two-stage models call Severe less often, so they miss more Severe cases than the baseline. Pooled Severe sensitivity fell by 7.7 points (2.3 to 13.2) with nnU-Net.
- **Automatic localization costs accuracy.** nnU-Net crops scored 0.056 QWK lower than coordinate crops (0.032 to 0.077).
- **Raw probabilities were overconfident.** One temperature per model, fitted on validation and frozen before test, corrected most of this.

ViT models were trained afterwards, on nnU-Net crops only. They have not been run on this test set, which stays closed. Section 4.4 gives their results.

**Still to do on public data:** the comparison of uncropped, fixed-margin and localized input (Section 6.2) and localizer Dice on a manually segmented LumbarDISC subset (Section 6.2). Neither affects the choices for PAHS.

## 2. Objectives

**General objective:** to develop a two-stage deep learning pipeline that grades lumbar spine stenosis on MRI, and to measure its diagnostic accuracy against our single-stage model and in a preliminary prospective validation at PAHS.

**Specific objectives:**

1. Compare the macro QWK of the two-stage pipeline with the single-stage baseline (0.326) on the same 296-patient RSNA LumbarDISC test set, with patient-level paired bootstrap 95% confidence intervals.
2. Measure the false-positive rate for severe L4–L5 spinal canal stenosis, against the baseline of 39.4%.
3. Measure the Dice score of the nnU-Net localizer on 40 PAHS studies manually segmented by PAHS radiologists, against thresholds of 0.80 (vertebrae) and 0.75 (discs).
4. Measure the pipeline's agreement (QWK), AUC, false-positive rate and calibration in 588 PAHS patients, against the final grades of the PAHS radiologists.
5. Measure agreement (Cohen's kappa) between the two PAHS radiologists.
6. Compare CORN and CORAL ordinal losses with distance-weighted cross-entropy on macro QWK, averaged over three training runs each.

Objectives 1, 2 and 6 are complete (Sections 1.1 and 8). Objectives 3, 4 and 5 need PAHS data.

**Hypotheses:** the two-stage pipeline has a higher macro QWK than 0.326 (H1) and a lower L4–L5 false-positive rate than 39.4% (H2), with both differences' 95% confidence intervals excluding zero.

The nnU-Net localizer is the study's only localizer, and the only one applied to PAHS participants. On LumbarDISC, crops cut from the dataset's own disc coordinates give a reference for how much accuracy the localizer costs (Section 4.1); they are not a second localizer. In the same way, the study has one named grader for PAHS, and the EfficientNet-B4 models are run there for comparison only, as a secondary analysis (Section 6.4). Benchmark results, per-grade performance and calibration are secondary (Sections 4.4, 6.1, 6.2).

## 3. Data and labels

The two-stage model uses the exact patient split the baseline used, so every comparison is paired on the same 296 test studies.

| Dataset | Role | What it holds | Scale |
| --- | --- | --- | --- |
| RSNA LumbarDISC | Stage 1 coordinates (configuration a) and stage 2 grading | Severity grades for 25 condition-level outputs; disc coordinates in `train_label_coordinates.csv` | 2,697 patients in the full dataset (8 institutions, 6 countries); this study uses the 1,975 studies with public labels |
| SPIDER | Stage 1 segmentation (configuration b) | Vertebra, disc and canal masks; no grades | Multi-center public benchmark |
| PAHS cohort | Prospective validation of configuration (b) | Locally acquired lumbar MRI, graded by PAHS radiologists | About 700 enrolled, 588 analysable (Section 6.5) |

**Split.** LumbarDISC is split by patient, 70/15/15 (1,383 train, 296 validation, 296 test), with seed 42, as in the baseline. No patient appears in two partitions; a programmatic assertion checks this before training. The test set was used once, for final metrics only, and stays closed. The baseline's saved test predictions, and those of its two ablations, are reused for paired comparison.

**Labels.** Each output is graded on LumbarDISC's three-class scale: 0 = Normal/Mild, 1 = Moderate, 2 = Severe. There is no separate "none" grade, so v4's four-level scale is withdrawn throughout, including the PAHS case report form. Unannotated outputs are masked with ignore index −1.

**Sparse outputs.** In the test split, left neural foraminal narrowing at L1–L2 and L2–L3 has no Severe cases, and several outputs have fewer than five. These are flagged in every table, and a restricted analysis on outputs with at least five Severe cases is reported alongside the full one.

## 4. Pipeline architecture

Stage 1 uses one localizer: an nnU-Net trained on SPIDER finds each disc and crops it from every sequence. Stage 2 grades the crops with one encoder per sequence. The PAHS IRC asked for a single named localizer on 4 December 2026, and this is it.

```
Sagittal T1, sagittal T2, axial T2 (per study)
        |
Stage 1: SPIDER-trained 3D nnU-Net  ->  vertebra, disc and canal masks  ->  disc centroids
        |        (LumbarDISC only, reference: crops from dataset disc coordinates)
        v
One crop per disc level, per sequence
        |
Stage 2: one encoder per sequence (sag T1 | sag T2 | ax T2) + level embedding
        |
Late fusion  ->  grade per condition: 0 Normal/Mild, 1 Moderate, 2 Severe
        |
PAHS: average of three ViT-S/16 models (seeds 42, 43, 44)
```

Both stage-1 pathways produce the same crops, so the localization source can be swapped while stage 2 stays the same.

### 4.1 Reference crops from dataset coordinates (public data only)

This is a reference measurement, not a second localizer, and it is never applied to participants. On LumbarDISC only, the same stage 2 model is also run on patches cut around the disc coordinates supplied with the dataset. The QWK difference between these patches and the nnU-Net patches shows how much accuracy the localizer costs. Both replace the single-stage model's fixed 20% crop, which lost L5–S1. Patch margin is swept on the validation set; the breast MRI cropping literature is a plausibility prior only.

### 4.2 Stage 1: SPIDER-trained nnU-Net localizer

A 3D nnU-Net is trained on SPIDER to segment vertebral bodies L1–L5, discs L1–L2 to L5–S1 and the canal. SPIDER does not label S1, so v5's "L1–S1" is corrected here. Disc centroids from the masks, plus a fixed offset per output learned on training data, set the crop centres. Patches are then cut exactly as in 4.1, with a half-width of 30 mm.

On 87 held-out SPIDER volumes, mean Dice was 0.904 for vertebrae, 0.855 for discs and 0.920 for the canal. The known weakness is counting levels, especially with transitional vertebrae. In a manual check of 100 validation studies, 5.8% of nnU-Net image stacks failed, against 2.3% of coordinate stacks, and about half of the nnU-Net failures were a wrong level.

v5 named a SPINEPS-style two-phase segmenter as the fallback. Its trigger was met and we kept the nnU-Net; Section 8.1 explains why.

### 4.3 Slice selection and encoders

The single-stage ablations showed that stacking sequences as image channels adds nothing: T2-only matched the three-channel model. Stage 2 therefore changes how sequences enter the model:

- **Axial T2.** One slice set per disc, chosen from the coordinates (or segmentation centroid), not by DICOM instance number.
- **Sagittal T1 and T2.** A midline stack for canal stenosis, and left and right parasagittal stacks for the foramina.
- **Separate encoder per sequence**, with features fused after encoding rather than as pixel channels.
- **Level identity** passed as an embedding, so one backbone can condition on which disc it sees.

A manual QC pass on 50 to 100 cases from each pathway checks the crops before stage 2 training, to catch a localizer that fails silently.

### 4.4 Stage 2: the PAHS grader

**The study's one named grader for PAHS is the average of three ViT-S/16 models.** They have the same design and training data and differ only in training seed (42, 43 and 44). Each model's probabilities are adjusted with its own frozen temperature (1.718, 1.818 and 2.413), then the three are averaged with equal weight. The models are frozen, and none is retrained or adjusted on PAHS data.

v5 proposed a single EfficientNet-B4 and treated ViT models as a benchmark only. We changed this because the ViT models did better on public data. The table compares like with like: three averaged models of each type, on the same nnU-Net crops.

| | Three EfficientNet-B4 | Three ViT-S/16 | Difference (95% CI) |
| --- | --- | --- | --- |
| **RSNA hidden test set:** weighted log loss, lower is better | | | |
| Private part, 444 studies | 0.603 | 0.526 | −0.078 (CI not available) |
| Public part, 272 studies | 0.516 | 0.436 | −0.080 (CI not available) |
| **Validation set,** 296 studies | | | |
| Macro QWK | 0.510 | 0.555 | +0.045 (+0.011 to +0.076) |
| Severe sensitivity, top grade | 0.582 | 0.635 | +0.053 (+0.010 to +0.097) |
| Severe specificity, top grade | 0.957 | 0.956 | −0.001 (−0.007 to +0.004) |
| Severe labels graded Moderate or worse | 90.4% | 95.2% | +4.8 points (+2.1 to +7.6) |
| Severe labels graded Normal/Mild | 42 of 438 | 21 of 438 | −21 (−34 to −9) |
| Normal/Mild labels graded Moderate or worse, per study | 2.32 | 2.30 | −0.02 (−0.18 to +0.14) |

The hidden test set belongs to the RSNA 2024 challenge. Kaggle scores submissions on it and returns only the total, so no confidence interval can be calculated. The top three challenge teams scored about 0.39 on the private part. Averaging all six models (three of each type) scored 0.538 on the private part and 0.454 on the public part, so adding the EfficientNet-B4 models to the ViT models did not help.

The ViT models were also steadier. When the localizer was rerun on the same studies, tiny differences in crop position changed 38 to 74 of 7,286 grades per EfficientNet-B4 model, but only 2 to 7 per ViT model.

**Limits of this evidence:**

- Validation figures are optimistic. The same studies were used to decide when training stopped and to fit the temperatures, and they were analysed several times before this choice.
- The two types of model also used different learning rates, so the gain cannot be credited to the ViT design alone.
- No gain was shown in the neural foramina, where 9 Severe labels were graded Normal/Mild by the ViT average and 7 by the EfficientNet-B4 average.
- No gain was established for Severe L4–L5 canal stenosis, the primary PAHS outcome. The ViT average missed 7 of 34 cases and the EfficientNet-B4 average 11, but the interval for the difference includes zero.
- The ViT models were not trained on coordinate crops, so we don't know whether they lose less accuracy to automatic localization.

**Why three models and not one.** The average is the version scored on the hidden test set; no single ViT model has been. It adds little time: on a free cloud GPU, grading took under half a second per study, against about 15 seconds for localization. v5 asked for a study of merging an ensemble into one model before using it. We no longer think that is needed, because grading is not the slow step. Time and memory are checked in Section 4.6.

### 4.5 Adapting the localizer to PAHS

The SPIDER localizer won't be used at PAHS until it has been measured there. PAHS radiologists manually segment 40 local studies, separate from the validation cohort. This number fits the 25 hours budgeted for segmentation (about 37 minutes per study). If Dice varies between studies with a standard deviation of 0.05 to 0.10, it gives the mean to within about 0.02 to 0.03 (95% confidence interval). If Dice falls below 0.80 for vertebrae or 0.75 for discs, the localizer is fine-tuned on that subset. Fine-tuning needs a dedicated GPU, so it is done on a rented workstation at PAHS or, with prior approval, on rented computing in Nepal (Section 9.1).

Fine-tuning is assessed by five-fold cross-validation, split by patient: each of the 40 studies is scored by a model that was not trained on it. The mean of these scores is compared with the 0.80 and 0.75 thresholds. If both are met, the final localizer is trained on all 40 studies with the same settings. If either is missed, prospective validation pauses and is re-scoped.

All PAHS inputs are resampled to a common voxel spacing and intensity-normalized to the SPIDER distribution first.

### 4.6 Feasibility check on the study computer

Before any patient's images are processed, the full pipeline is run on the computer that will be used for the study, with 20 public LumbarDISC validation studies chosen at random with a fixed seed. This is one secure computer belonging to the research team, used under the conditions in Section 9.1. The check passes if:

1. all 20 studies finish without a crash or running out of memory;
2. the median time is no more than 10 minutes per study, from DICOM files to grades;
3. given the same saved crops, the grader returns the same top grades as in the reference run.

The time limit allows for a computer without a dedicated GPU. No one waits for the result, because the model's output does not affect care, so studies can be processed overnight. If localization is too slow or fails, processing moves to a GPU workstation at PAHS or, with prior approval, to rented computing in Nepal (Section 9.1). If the grader itself fails, prospective processing does not start, and any change of grader goes to the IRC as an amendment.

## 5. Training strategy

Every arm is trained with at least three seeds, and arms are compared on their seed means. Run-to-run variation in the baseline was about 0.03 QWK, as large as some of the effects we want to detect.

1. Cut coordinate-based patches from LumbarDISC (4.1).
2. Train nnU-Net on SPIDER, run it frozen over the same LumbarDISC volumes, and cut a second set of patches (4.2).
3. QC a sample of patches from both pathways.
4. Train the stage 2 model on coordinate patches under four losses, with architecture and data held fixed: distance-weighted cross-entropy (reference), CORN, CORAL, and cross-entropy plus an ordinal-residual term.
5. Train the ViT branch on the best loss from step 4, then build the ensembles.
6. Retrain the best single-model configuration on the segmentation patches to measure the cost of losing coordinates.
7. Evaluate everything once on the held-out test set, against the baseline's saved predictions.

**What was done.** Steps 1 to 4, 6 and 7 followed this order. Neither CORN nor CORAL met the rule in Section 8, so distance-weighted cross-entropy was kept. Step 5 ran after step 7, on nnU-Net crops, and is reported as deviation 2 (Section 8.1).

**Why test ordinal losses.** The baseline's distance weights (1.0 for correct, 1.5 for one grade off, 2.0 for two) are close to linear. QWK penalizes errors by the square of their distance, so the training loss never matched the evaluation metric. CORN and CORAL also give rank-consistent cumulative probabilities, which the baseline couldn't guarantee; rank consistency is checked on the validation set. The ordinal-residual loss comes from a CT vertebra-identification study (Tang et al., 2025), so it's tested as a suggestion, not established practice.

**Class balance.** The baseline used inverse-frequency weights pooled across outputs (0.43, 2.08 and 5.32 for Normal/Mild, Moderate and Severe). The same weighting is the default here.

**Schedule.** The baseline's best checkpoint was its last epoch (35 of 35), so it had probably not converged. Stage 2 trains longer, with early stopping on validation QWK once it plateaus.

**Augmentation.** No horizontal flip unless left and right labels are swapped with it. A sagittal flip reverses front and back, not left and right, so it is never used for laterality. Rotation (±10°) and intensity jitter only, as in the corrected baseline.

**Multiple comparisons.** Loss, localization and ensemble comparisons are exploratory and reported without adjustment. Conclusions rest on effect sizes with paired-bootstrap intervals and the thresholds in Section 8, not on p-values.

## 6. Evaluation plan

### 6.1 Metrics and operating point

This section covers the public-data evaluation. Section 6.4 says what applies at PAHS.

The primary public-data endpoint is macro QWK across all 25 outputs on the 296-study test set, compared with the baseline's 0.326. The L4–L5 false-positive rate and macro Severe AUC are co-primary.

**Operating point.** The baseline's 39.4% false-positive rate is at argmax. Threshold tuning alone could move it, so the primary comparison uses argmax for both models. A secondary analysis tunes one Severe threshold per output on the validation set (to reach 0.90 sensitivity) and applies that rule to both models before touching the test set. Five baseline outputs had zero Severe sensitivity at argmax despite AUCs of 0.66 to 0.93, so this analysis matters.

Always reported, overall and by level and condition:

| Metric | Note |
| --- | --- |
| Macro QWK, all 25 outputs | Primary endpoint |
| Macro AUC, Severe vs rest | Over outputs with at least one Severe case |
| Macro AUC, Moderate-or-worse vs Normal/Mild | AUCs compared only with AUCs, never with QWK |
| L4–L5 canal stenosis false-positive rate | At argmax and at the tuned threshold |
| Pooled Severe sensitivity, specificity, PPV, F1 | At both operating points |
| PR-AUC, Severe (pooled and macro) | Severe prevalence is 6.9% of test labels |
| Pooled 3 × 3 confusion matrix | Shown with every ordinal claim |
| Sample-weighted log loss | The RSNA 2024 challenge metric, for leaderboard comparison |
| Brier score and reliability plots | Calibration, per grade |
| Restricted analysis | Outputs with at least 5 Severe test cases |

### 6.2 Paired comparisons

Two-stage and baseline predictions are compared on the same 296 studies with a patient-level paired bootstrap: 2,000 resamples for headline metrics, 1,000 for per-output metrics and differences. Per-output resampling uses only the studies annotated for that output. The same applies to the two baseline ablations (T2-only and T2 + T1).

Secondary analyses:

- **Localization source.** Coordinate vs segmentation patches with stage 2 held fixed. This gap is the headline deployment result.
- **Cropping vs localization.** Stage 2 on uncropped images, on naive fixed-margin crops, and on localized crops.
- **Loss and ensemble ablations**, on seed means.
- **Stage 1 quality.** Per-level Dice on held-out SPIDER, and on a manually segmented LumbarDISC subset.
- **Per-grade accuracy** across the three grades, to see whether errors cluster at Moderate as the baseline's did.

### 6.3 Explainability

In a two-stage model the stage-1 crop is the localization, so it is the main evidence of where the model looks. Grad-CAM is kept as a secondary check inside each crop. If reported, maps are normalized on a shared scale per study, explain the Severe logit rather than the predicted class, use the exact training preprocessing, and are tested for output specificity. Grad-CAM was designed for networks like EfficientNet, so none is planned for the ViT grader; its evidence is the disc outline and the crops themselves. The study, not the map, is the unit of analysis; pooling maps across studies gave invalid p-values in the single-stage work.

### 6.4 Prospective validation at PAHS

PAHS evaluates one pipeline: the nnU-Net localizer after local adaptation (4.5), feeding the grader named in Section 4.4. It is reported separately from LumbarDISC results.

- **Primary outcome.** Severe against non-severe L4–L5 canal stenosis, one grade per patient. Discrimination (C-statistic) and calibration (slope and Brier score) are estimated from the model's probability of Severe.
- **Reference standard.** Two PAHS radiologists grade each study independently on the three-class scale, blinded to the model and to each other; a senior radiologist adjudicates disagreements. Inter-reader agreement is reported, since it caps achievable model agreement.
- **Main positivity rule.** The model's top grade.
- **Second positivity rule.** A top grade of Moderate or worse. We report the share of Severe and of Moderate labels flagged, specificity on Normal/Mild labels, positive predictive value and false flags per study, overall and by condition.
- **No tuned Severe thresholds.** On validation, 19 of 25 outputs had too few Severe labels to set a stable threshold. For the ViT average, thresholds aimed at 0.90 sensitivity reached 0.852 when checked on held-out halves, and false alarms rose from about 1 to 3.5 per study.
- **Serious misses.** Every label that the reference standard calls Severe and the model calls Normal/Mild is counted and listed. After the reference standard is locked, a radiologist reviews each one and records whether the cause was a wrong level, a poor crop or the grading itself. This review never changes the reference standard.
- **Comparator.** The average of the three frozen EfficientNet-B4 models is run on the same crops, and the mean of the three single models is reported beside it. Differences are paired by patient, with bootstrap 95% confidence intervals. The comparator is for analysis only and is not a second candidate for use.
- **Also reported:** the Section 6.1 metrics other than those at a tuned threshold, the localizer Dice from 4.5, and the coordinate-to-nnU-Net gap on public data for context.
- **Calibration.** Reported with the frozen temperatures. Any recalibration on PAHS data is reported separately and labelled exploratory.
- **Missing sequences.** A study missing sagittal T1, sagittal T2 or axial T2 for a level is excluded at that level and counted in the STARD flow diagram.
- **Documented:** reader qualifications, scanner inventory and sequence protocol.

### 6.5 Sample size

The target is 588 analysable patients, about 700 enrolled. Calculated with the Riley et al. (2021) framework for external validation of a binary prediction model (pmvalsampsize), for severe vs non-severe L4–L5 canal stenosis.

Planning values come from the baseline test set: prevalence 14.2% (42/296; exact 95% CI 10.4–18.7%) and AUC 0.809 (0.745–0.868). The lower bound, 0.75, is used to allow for domain shift. All scenarios use an O/E CI width of 0.4 and a C-statistic CI width of 0.15. The binding constraint is the calibration slope.

| Prevalence | C-statistic | Calibration-slope CI width | Analysable N | Severe events |
| --- | --- | --- | --- | --- |
| 14.2% | 0.75 | 0.2 (full precision) | 4,544 | 645 |
| 14.2% | 0.75 | 0.6 (pilot, pre-registered) | 588 | 83 |
| 10.4% | 0.75 | 0.6 | 838 | 87 |
| 14.2% | 0.70 (stress case) | 0.6 | 747 | 106 |

Full precision is not feasible at one site, so this is a preliminary external validation at calibration-slope CI width 0.6. A definitive multi-site validation is out of scope. About 15% of studies are expected to be unusable (an assumption to check in the pilot), so about 700 are enrolled. If the pilot shows prevalence near 10%, the target rises to 838 analysable (about 985 enrolled).

The primary outcome uses one L4–L5 grade per patient, so no clustering adjustment applies to it. Kappa precision is covered: scaling the baseline's L4–L5 QWK interval (width 0.177 at n = 296), 588 patients gives a width of about 0.13. Per-level secondary analyses use a design effect, with the intraclass correlation estimated from LumbarDISC training data.

The change of grader does not alter this calculation. It rests on prevalence and a deliberately low C-statistic of 0.75. The comparison between the two types of grader was not used to set the sample size, so if its interval includes zero it is reported as inconclusive, not as showing they are equal.

### 6.5a Pilot chart review

Before enrollment, 80 to 150 consecutive PAHS lumbar MRI studies from the last 12 to 18 months are graded retrospectively. The pilot runs the main study's procedure exactly: two blinded readers, adjudication, three-class scale. It yields Severe and Moderate-or-worse prevalence per level, inter-reader kappa, a first intraclass correlation, and annual lumbar MRI volume for the recruitment timeline. Pilot cases are tracked as a separate retrospective cohort; any overlap with the main study is disclosed.

## 7. Reporting standards

- **TRIPOD+AI.** A completed checklist is submitted as a supplement. It states protocol and registration, patient involvement, the sample-size basis and fairness explicitly, even where the answer is "none" or "not possible" (demographics and institution IDs aren't in the public release). Both stage-1 pathways and the benchmark ensemble are reported as separate components.
- **STARD 2015.** Flow diagrams, per-level 3 × 3 tables and pre-specified positivity rules, separately for LumbarDISC (top grade and the validation-tuned threshold) and PAHS (top grade, and Moderate or worse). PAHS reader number, qualifications, blinding, adjudication and agreement are reported in full.
- **DECIDE-AI.** This protocol covers technical validation only. Human–AI interaction, workflow, usability and safety monitoring in clinical use need a follow-on study and aren't claimed here.

Figures go in at 300 dpi TIFF, no larger than 7.5 × 8.75 in, with labels readable at print size.

## 8. Pre-registered decision rules

The rules were set in v5, before the public-data results. The last column is new. Every threshold sits above the roughly 0.03 QWK seed noise seen in the baseline, and is judged on seed means with a paired-bootstrap interval. In v4, two of these were set at 0.02 and 0.03, which retraining alone could cross.

| Trigger | Threshold | Action | Outcome so far |
| --- | --- | --- | --- |
| Ordinal loss beats the reference | CORN or CORAL mean QWK at least 0.04 higher than distance-weighted cross-entropy, and the paired 95% interval excludes zero | Adopt it as the stage 2 loss; otherwise keep cross-entropy and report the ordinal losses as tested | Not met. CORN −0.005 (−0.025 to +0.015), CORAL +0.010 (−0.007 to +0.028). Cross-entropy kept |
| Segmentation boundary errors | Disc–vertebra boundary Dice below 0.85, or QWK at boundary-adjacent levels at least 0.05 lower than at other levels | Switch stage 1b to a SPINEPS-style two-phase segmenter; either condition alone triggers it | **Met** on QWK, not followed. See deviation 1 |
| Coordinates vs segmentation gap | Mean QWK gap above 0.05 on LumbarDISC | Report it as a headline limitation of the PAHS results; no deployment recommendation | **Met:** 0.056 on test (0.032 to 0.077). Followed |
| Two-stage fails to beat baseline | Paired 95% interval for the QWK difference includes zero | Report as no demonstrated improvement; don't claim one from point estimates | Not met. The two-stage pipeline was better |
| PAHS localizer | Mean cross-validated Dice below 0.80 (vertebrae) or 0.75 (discs) after fine-tuning | Pause and re-scope PAHS validation | Needs PAHS data |
| PAHS grading generalization | PAHS macro QWK more than 0.10 below the same grader on LumbarDISC, with the localizer passing | Report as a generalization failure, separate from localizer failure | Needs PAHS data |

**Reference value for the last rule.** The ViT average has no result on our closed test set, so its validation macro QWK of 0.555 is used. The rule is met if PAHS macro QWK is below 0.455. The validation value is probably optimistic, which makes the rule easier to meet.

Other known limits:

- Ensembles may not close the gap to the RSNA leaderboard; whatever gap remains is reported.
- Reader disagreement at LumbarDISC and PAHS may cap achievable QWK; results are read against measured inter-reader agreement.
- Validation QWK ran lower than test QWK in the baseline (0.274 vs 0.326) by chance; neither is over-read.

### 8.1 Deviations from v5

**Deviation 1: the localizer was not switched (17 December 2026).** The boundary rule was met. QWK at L1–L2 and L5–S1 was lower than at the middle three levels by 0.090 on validation (95% CI 0.035 to 0.157) and by 0.106 on test (0.042 to 0.182). We kept the nnU-Net because the rule is meant to catch segmentation errors, and most of the drop also appeared with coordinate crops, which use no segmentation (0.060 on validation, 0.090 on test). The extra drop with nnU-Net was not clearly different from zero (0.029, −0.029 to 0.080 on validation; 0.017, −0.033 to 0.060 on test), though a contribution from segmentation is not ruled out. v5 did not say which levels counted as boundary-adjacent. We defined them after seeing the validation results by level.

The Dice part of the rule was not met: scores were 0.856 to 0.893. v5 did not define boundary Dice either. Our first definition scored below 0.85. We replaced it because even the reference, shifted by one pixel, failed it. The new definition was set before rescoring, with the 0.85 limit unchanged.

**Deviation 2: ViT models and ensembles were run late (15 and 20 December 2026).** v5 placed them before the test evaluation, on coordinate crops. They were run after it, on nnU-Net crops. They were never evaluated on our test set and play no part in H1 or H2.

**Change of grader (23 December 2026).** v5 said ensembles were not proposed for PAHS. We decided to propose one after seeing the validation comparison and the ViT average's hidden-test score, and before collecting any PAHS data. A final benchmark submission, averaging all six models, had not been scored when we decided, and the choice did not depend on it. It later scored slightly worse than the three ViT models alone (Section 4.4).

## 9. Risk, consent and governance

The study is minimal risk. Patients have only the MRI their care already calls for, and the model's output never affects management. The remaining risk is to confidentiality, and the measures below are what justify the minimal-risk rating.

### 9.1 Data protection

- Images and clinical data are de-identified and given a study ID before any modelling or analysis.
- An identifier-linkage log is kept separately, open only to named, trained study staff, and destroyed at study end.
- Identifiable data stay on access-controlled PAHS systems. Nothing identifiable goes onto personal devices or leaves the institution; any computing outside PAHS systems sees de-identified data only.
- De-identified studies are processed on one secure computer belonging to the research team. It is not part of the PAHS hospital systems, so these conditions apply:
  - De-identification is done and checked on PAHS systems before any file is copied. It covers DICOM headers, dates, unique identifiers, file names and any text in the images.
  - Files are moved on an encrypted drive, not by email, messaging app or cloud storage.
  - The identifier-linkage log is never copied to that computer.
  - The disk is encrypted, the account is password-protected and used only by named study staff, and the study folder is not synchronized or backed up to any cloud service.
  - Study images are not opened with, or uploaded to, online AI tools.
  - A log records which studies are copied and when they are deleted. All study images are deleted from that computer at study end; the originals stay at PAHS.
- PAHS images, even de-identified, are never uploaded to Kaggle, Colab or similar free services. Those are used for public data only.
- Rented computing is used for PAHS data only if it is needed, and only after the IRC approves the named provider. The provider must confirm in writing that storage, processing and backups stay in Nepal, and must sign a data-processing agreement. Sending data outside Nepal would need a protocol amendment.
- A suspected breach is reported to the PAHS IRC and the data protection officer within 72 hours, with a written incident report.
- LumbarDISC and SPIDER are used within their published terms, with no attempt at re-identification. LumbarDISC is accessed by joining the Kaggle competition and accepting its rules. In December 2026 we were also given access to a copy on RSNA's MIRA platform. We read only its file list, which showed the same competition files, and did not use it.

### 9.2 Consent and safeguards

Recruiting at the patient's own hospital risks pressure to take part and the belief that research is part of care. So:

- A trained coordinator outside the treating team takes consent, in a private room away from the scanner and clinic.
- The bilingual Nepali and English form says plainly that taking part is voluntary, that the AI result is research and not part of diagnosis, that de-identified images will be processed on a secure, password-protected computer belonging to the research team, and that saying no changes nothing about care.
- Materials are in plain language, explained aloud where literacy is limited, and a family member may be present.
- Patients can take the form home before deciding.
- Patients can withdraw at any time. Data already used to train a model can't be removed from it, and the consent process says so.
- The retrospective pilot uses de-identified data under a waiver of individual consent (minimal risk, no effect on rights or welfare, impracticable to consent retrospectively), covered by the IRC approval of 22 December 2026.

### 9.3 Governance

- No financial or commercial conflicts of interest; any that arise are disclosed to the IRC.
- Protocol deviations are reported on institutional timelines, and promptly if they affect safety or data integrity.
- Aggregate results go back to PAHS through an institutional presentation or report. Patients don't get individual AI results, since those don't inform care, but a summary is available on request.
- No insurance is needed for a minimal-risk observational study.
- A signed letter from the PAHS Radiology Department confirming reader time at the budgeted honorarium is attached to the submission.

The one added consent sentence, in Nepali, needs review by a qualified translator and back-translation before it is used.

## 10. Budget

The study costs NPR 198,500 and is self funded. Specialist time comes to about 353 hours: two-reader grading of about 700 patients, adjudication, the pilot and the segmentation subset. It is paid at a token honorarium, with the rest recorded as an in-kind contribution from PAHS Radiology. No equipment is bought.

| Category | Item | NPR |
| --- | --- | --- |
| Human resources | Reader honorarium (2 readers, \~700 patients, \~250 h) | 37,500 |
| Human resources | Senior adjudicator (\~17.5 h) | 5,250 |
| Human resources | Pilot chart-review readers (\~60 h) | 9,000 |
| Human resources | Segmentation annotation (\~25 h) | 3,750 |
| Human resources | Research coordinator (part-time) | 35,000 |
| Human resources | Biostatistician (final N, intraclass correlation) | 15,000 |
| Field | Recruitment and consent logistics | 8,000 |
| Laboratory | Not applicable | 0 |
| Data management | Secure storage, de-identification pipeline | 8,000 |
| Data management | Cloud GPU rental, de-identified data only (\~160 GPU-hours) | 16,000 |
| Data management | Local GPU workstation rental at PAHS (7 months) | 17,500 |
| Dissemination | Local dissemination, manuscript | 12,000 |
| Logistics | Printing, communication, bilingual consent forms | 10,000 |
| Monitoring and evaluation | IRC reporting, deviation tracking | 6,000 |
| Report writing | Final report, statistical write-up | 6,000 |
| Miscellaneous | Contingency (\~5%) | 9,500 |
| **Total** |  | **198,500** |

Free Kaggle and Colab sessions are used for public data only, and all training on public data so far ran on them. PAHS studies are processed on the secure study computer (Section 9.1), at no cost to the study. The workstation and cloud lines are kept for localizer fine-tuning, and for processing if that computer fails the check in Section 4.6. Any amount not needed is not spent. Both compute figures still need supplier quotes.

### 10.1 Work plan

The work fits the approved study period, which ends on 30 September 2027.

| Activity (2027) | Jan–Feb | Mar–Apr | May–Jun | Jul–Aug | Sep |
| --- | --- | --- | --- | --- | --- |
| Final sample size; feasibility check on the study computer | ● |  |  |  |  |
| Retrospective pilot (80 to 150 studies) | ● |  |  |  |  |
| Localizer test on 40 PAHS studies | ● |  |  |  |  |
| Localizer fine-tuning, if needed |  | ● |  |  |  |
| Remaining public-data analyses | ● | ● |  |  |  |
| Enrollment and consent |  | ● | ● | ● |  |
| Two-reader grading and adjudication |  | ● | ● | ● |  |
| Statistical analysis |  |  |  | ● | ● |
| Progress reports to the PAHS IRC |  | ● | ● |  | ● |
| Final report and manuscript |  |  |  |  | ● |

Enrolling about 700 patients from March to August means about 117 a month. If the pilot shows that PAHS cannot reach this, we will ask the IRC for an extension or a revised target before the approval ends.

## 11. Evidence and resources

### 11.1 Describing prior work

Prior work is described exactly as published, and every claim we didn't test is hedged ("may", "we hypothesize"). [Hallinan et al. (Radiology 2021;300:130–138)](https://doi.org/10.1148/radiol.2021204289) graded central canal, lateral recess and neural foramina at every lumbar level, so their location count is comparable to ours. They used a two-component detection-then-classification CNN at a single institution, reported results dichotomously, and measured agreement with Gwet's AC1, not kappa. Earlier drafts that called it a simpler three-condition task with kappa 0.89–0.98 are corrected, in this protocol and in the manuscript.

### 11.2 Citation status

| Source | Used for | Status |
| --- | --- | --- |
| [Anatomy-guided grading, Frontiers in Medicine 2026](https://doi.org/10.3389/fmed.2026.1848548) | SPIDER-to-LumbarDISC precedent | Checked against the article |
| RSNA LumbarDISC dataset paper | Data source | Checked |
| [Wang et al. 2024, disc segmentation meta-analysis](https://doi.org/10.1186/s13018-024-05002-5) | Pooled Dice 0.900 (95% CI 0.887–0.914) for deep learning disc segmentation in general, as context for our disc Dice; not evidence for nnU-Net in particular | Checked 23 December 2026 |
| [Tumko et al. 2024](https://doi.org/10.1007/s00586-023-08089-2) (online 2023) | Central canal specificity 0.864, for stenosis present or absent | Checked against the abstract, 23 December 2026 |
| [Yang et al. 2025](https://doi.org/10.1097/brs.0000000000005174) (online 2024) | Grade-wise accuracy pattern: 0.936 for none, 0.503 mild, 0.512 moderate, 0.860 severe | Checked against the abstract, 23 December 2026; its four-grade scale differs from our three |
| [Musa et al. 2026](https://doi.org/10.3390/bdcc10030076) | Loss of 10–25% on unseen populations, as summarized in a review of 50 studies | Checked against the abstract, 23 December 2026 |
| RSNA 2024 Kaggle writeups | Two-stage engineering precedent | Engineering reports, not peer-reviewed; labelled as such |

All figures in this table have been checked. The checks corrected two publication years and the way the Tumko and Wang figures were described. AI-generated reviews are checked against the .docx, not a PDF; PDF extraction invented errors more than once in the single-stage work.

### 11.3 Reused from LumbarNet-25

- **Checkpoint:** Kaggle model `drlochanshrestha/lumbarnet-25`, version 2, `lumbar_best_v3_nohflip.pth` (epoch 35, validation QWK 0.274).
- **Images:** Kaggle dataset `drlochanshrestha/lumbar-jpg`. Labels from the competition `train.csv`; stage 1 targets from `train_label_coordinates.csv`.
- **Code:** GitHub `lochanshrestha-dev/lumbar-spine-grad-cam-classification` (`train.py`, `evaluate.py`, `gradcam.py`, `crop_coverage.py`, `channel_occlusion.py`, `make_ablation_train.py`).
- **Saved test predictions** for the baseline and both ablations, for paired bootstraps on the same 296 studies.

## Sign-off

Principal investigator: ______________________  Date: ____________
