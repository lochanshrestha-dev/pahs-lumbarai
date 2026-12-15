# PAHS-LumbarAI Pilot Study Protocol (v5)

Dec 4, 2026 · @Dr. Lochan Shrestha

Version 5 replaces v4 (September 2026). It carries over what the single-stage LumbarNet-25 study taught us during three rounds of PLOS ONE review, so the two-stage work doesn't repeat its mistakes. Sample size, consent and governance are unchanged from v4; the budget now matches the grant proposal.

**Related document:** [Faculty Research Grant Proposal: Two-Stage Lumbar Spine MRI Grading (PAHS)](https://claude.ai/artifact/WmMg2PeERHWrpd4HDs2s4f) (Neelam Adhikari Memorial Trust, NPR 198,500, 18 months). It carries the work plan and Gantt chart. It still lists protocol v4 as its attachment, and still uses the four-grade scale and the 0.02 and 0.03 QWK thresholds that v5 corrects.

## What changed in v5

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

The errors point at localization. The pooled confusion matrix shows the model mostly over-calls normal discs: of 5,495 Normal/Mild labels, 1,207 were called Moderate and 502 Severe. The fixed 20% top and bottom crop also cut off about 8% of annotated L5–S1 locations. L5–S1 agreement fell from 0.33 QWK for discs well inside the crop to 0.17 near the edge and 0.05 outside it. Published central canal specificity runs around 0.86 (Tumko et al., 2023), well above our 0.606, which suggests the problem is input, not an unlearnable task.

Four improvements are tested here:

1. A two-stage pipeline that locates and crops each disc with an nnU-Net before grading (Section 4).
2. Prospective validation at PAHS, the first evaluation of this kind in a South Asian low-resource setting (Section 6.4).
3. EfficientNet-B4 and Vision Transformer ensembles, as a benchmark against the RSNA 2024 top solutions (Section 4.4).
4. CORN and CORAL ordinal losses in place of distance-weighted cross-entropy (Section 5).

The case for a two-stage design rests on three kinds of evidence, and we weigh them differently:

- **Engineering precedent, not peer-reviewed.** Nearly all top RSNA 2024 solutions, including the first three, localized each level before grading it, according to their public writeups.
- **One peer-reviewed study.** An anatomy-guided framework transferred a SPIDER-trained parser to LumbarDISC and reported macro F1 about 0.78, kappa about 0.77 and patient-level AUC about 0.89 ([Frontiers in Medicine, 2026](https://doi.org/10.3389/fmed.2026.1848548)). It uses a different architecture and hasn't been replicated.
- **Analogy from other modalities.** Segment-then-classify pipelines beat single-stage baselines in breast ultrasound, OCT, histopathology and dermoscopy. That supports plausibility only.

No fairness analysis is possible on the public data: demographics, scan dates and institution IDs aren't released. Methods will state this for TRIPOD+AI.

## 2. Objectives

**General objective:** to develop a two-stage deep learning pipeline that grades lumbar spine stenosis on MRI, and to measure its diagnostic accuracy against our single-stage model and in a preliminary prospective validation at PAHS.

**Specific objectives:**

1. Compare the macro QWK of the two-stage pipeline with the single-stage baseline (0.326) on the same 296-patient RSNA LumbarDISC test set, with patient-level paired bootstrap 95% confidence intervals.
2. Measure the false-positive rate for severe L4–L5 spinal canal stenosis, against the baseline of 39.4%.
3. Measure the Dice score of the nnU-Net localizer on 30 to 50 PAHS studies manually segmented by PAHS radiologists, against thresholds of 0.80 (vertebrae) and 0.75 (discs).
4. Estimate QWK, AUC, false-positive rate, calibration slope and Brier score against an adjudicated two-radiologist reference standard in 588 analysable PAHS patients.
5. Measure agreement (Cohen's kappa) between the two PAHS radiologists.
6. Compare CORN and CORAL ordinal losses with distance-weighted cross-entropy on macro QWK, averaged over three training runs each.

**Hypotheses:** the two-stage pipeline has a higher macro QWK than 0.326 (H1) and a lower L4–L5 false-positive rate than 39.4% (H2), with both differences' 95% confidence intervals excluding zero.

The nnU-Net localizer is the study's only localizer, and the only one applied to PAHS participants. On LumbarDISC, crops cut from the dataset's own disc coordinates give a reference for how much accuracy the localizer costs (Section 4.1); they are not a second localizer. Benchmark ensembles, per-grade performance and calibration are reported as secondary results (Sections 4.4, 6.1, 6.2).

## 3. Data and labels

The two-stage model uses the exact patient split the baseline used, so every comparison is paired on the same 296 test studies.

| Dataset | Role | What it holds | Scale |
| --- | --- | --- | --- |
| RSNA LumbarDISC | Stage 1 coordinates (configuration a) and stage 2 grading | Severity grades for 25 condition-level outputs; disc coordinates in `train_label_coordinates.csv` | 2,697 patients, 8,593 series, 8 institutions, 6 countries |
| SPIDER | Stage 1 segmentation (configuration b) | Vertebra, disc and canal masks; no grades | Multi-center public benchmark |
| PAHS cohort | Prospective validation of configuration (b) | Locally acquired lumbar MRI, graded by PAHS radiologists | About 700 enrolled, 588 analysable (Section 6.5) |

**Split.** LumbarDISC is split by patient, 70/15/15 (1,383 train, 296 validation, 296 test), with seed 42, as in the baseline. No patient appears in two partitions; a programmatic assertion checks this before training. The test set is used once, for final metrics only. The baseline's saved test predictions, and those of its two ablations, are reused for paired comparison.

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
Stage 2: three EfficientNet-B4 encoders (sag T1 | sag T2 | ax T2) + level embedding
        |
Late fusion  ->  grade per condition: 0 Normal/Mild, 1 Moderate, 2 Severe
```

Both stage-1 pathways produce the same crops, so the localization source can be swapped while stage 2 stays the same.

### 4.1 Reference crops from dataset coordinates (public data only)

This is a reference measurement, not a second localizer, and it is never applied to participants. On LumbarDISC only, the same stage 2 model is also run on patches cut around the disc coordinates supplied with the dataset. The QWK difference between these patches and the nnU-Net patches shows how much accuracy the localizer costs. Both replace the single-stage model's fixed 20% crop, which lost L5–S1. Patch margin is swept on the validation set; the breast MRI cropping literature is a plausibility prior only.

### 4.2 Stage 1: SPIDER-trained nnU-Net localizer

A 3D nnU-Net is trained on SPIDER to segment vertebral bodies L1–S1, discs L1–L2 to L5–S1 and the canal. Disc centroids from the masks set the crop centres, and patches are then cut exactly as in 4.1. nnU-Net is a strong SPIDER baseline (vertebrae about 0.92, discs about 0.86 Dice), but it can confuse disc and vertebra at their boundary. A SPINEPS-style two-phase segmenter is the pre-registered fallback (Section 8).

### 4.3 Slice selection and encoders

The single-stage ablations showed that stacking sequences as image channels adds nothing: T2-only matched the three-channel model. Stage 2 therefore changes how sequences enter the model:

- **Axial T2.** One slice set per disc, chosen from the coordinates (or segmentation centroid), not by DICOM instance number.
- **Sagittal T1 and T2.** A midline stack for canal stenosis, and left and right parasagittal stacks for the foramina.
- **Separate encoder per sequence**, with features fused after encoding rather than as pixel channels.
- **Level identity** passed as an embedding, so one backbone can condition on which disc it sees.

A manual QC pass on 50 to 100 cases from each pathway checks the crops before stage 2 training, to catch a localizer that fails silently.

### 4.4 Stage 2: grading and ensembles

The deployment model is a single EfficientNet-B4 per sequence branch. It suits RSNA-scale data and the GPU budget at PAHS, and it continues the baseline. Ensembles of EfficientNet-B4 and ViT runs are trained only as a benchmark against the RSNA 2024 top solutions. They aren't proposed for PAHS; deploying one would first need its own feasibility study (inference time, memory, distillation into one model).

### 4.5 Adapting the localizer to PAHS

The SPIDER localizer won't be used at PAHS until it has been measured there. PAHS radiologists manually segment 30 to 50 local studies, separate from the validation cohort. If Dice falls below 0.80 for vertebrae or 0.75 for discs, the localizer is fine-tuned on that subset. If fine-tuning doesn't reach those thresholds, prospective validation pauses and is re-scoped. All PAHS inputs are resampled to a common voxel spacing and intensity-normalized to the SPIDER distribution first.

## 5. Training strategy

Every arm is trained with at least three seeds, and arms are compared on their seed means. Run-to-run variation in the baseline was about 0.03 QWK, as large as some of the effects we want to detect.

1. Cut coordinate-based patches from LumbarDISC (4.1).
2. Train nnU-Net on SPIDER, run it frozen over the same LumbarDISC volumes, and cut a second set of patches (4.2).
3. QC a sample of patches from both pathways.
4. Train the stage 2 model on coordinate patches under four losses, with architecture and data held fixed: distance-weighted cross-entropy (reference), CORN, CORAL, and cross-entropy plus an ordinal-residual term.
5. Train the ViT branch on the best loss from step 4, then build the benchmark ensembles.
6. Retrain the best single-model configuration on the segmentation patches to measure the cost of losing coordinates.
7. Evaluate everything once on the held-out test set, against the baseline's saved predictions.

**Why test ordinal losses.** The baseline's distance weights (1.0 for correct, 1.5 for one grade off, 2.0 for two) are close to linear. QWK penalizes errors by the square of their distance, so the training loss never matched the evaluation metric. CORN and CORAL also give rank-consistent cumulative probabilities, which the baseline couldn't guarantee; rank consistency is checked on the validation set. The ordinal-residual loss comes from a CT vertebra-identification study (Tang et al., 2025), so it's tested as a suggestion, not established practice.

**Class balance.** The baseline used inverse-frequency weights pooled across outputs (0.43, 2.08 and 5.32 for Normal/Mild, Moderate and Severe). The same weighting is the default here.

**Schedule.** The baseline's best checkpoint was its last epoch (35 of 35), so it had probably not converged. Stage 2 trains longer, with early stopping on validation QWK once it plateaus.

**Augmentation.** No horizontal flip unless left and right labels are swapped with it. A sagittal flip reverses front and back, not left and right, so it is never used for laterality. Rotation (±10°) and intensity jitter only, as in the corrected baseline.

**Multiple comparisons.** Loss, localization and ensemble comparisons are exploratory and reported without adjustment. Conclusions rest on effect sizes with paired-bootstrap intervals and the thresholds in Section 8, not on p-values.

## 6. Evaluation plan

### 6.1 Metrics and operating point

The primary endpoint is macro QWK across all 25 outputs on the 296-study test set, compared with the baseline's 0.326. The L4–L5 false-positive rate and macro Severe AUC are co-primary.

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

In a two-stage model the stage-1 crop is the localization, so it is the main evidence of where the model looks. Grad-CAM is kept as a secondary check inside each crop. If reported, maps are normalized on a shared scale per study, explain the Severe logit rather than the predicted class, use the exact training preprocessing, and are tested for output specificity. The study, not the map, is the unit of analysis; pooling maps across studies gave invalid p-values in the single-stage work.

### 6.4 Prospective validation at PAHS

PAHS evaluates configuration (b) only: the SPIDER localizer after local adaptation (4.5), feeding one EfficientNet-B4 stage 2. It is reported separately from LumbarDISC results.

- **Reference standard.** Two PAHS radiologists grade each study independently on the three-class scale, blinded to the model and to each other; a senior radiologist adjudicates disagreements. Inter-reader agreement is reported, since it caps achievable model agreement.
- **Reported:** the Section 6.1 metrics, the localizer Dice from 4.5, and the (a)–(b) gap for context.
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

### 6.5a Pilot chart review

Before enrollment, 80 to 150 consecutive PAHS lumbar MRI studies from the last 12 to 18 months are graded retrospectively. The pilot runs the main study's procedure exactly: two blinded readers, adjudication, three-class scale. It yields Severe and Moderate-or-worse prevalence per level, inter-reader kappa, a first intraclass correlation, and annual lumbar MRI volume for the recruitment timeline. Pilot cases are tracked as a separate retrospective cohort; any overlap with the main study is disclosed.

## 7. Reporting standards

- **TRIPOD+AI.** A completed checklist is submitted as a supplement. It states protocol and registration, patient involvement, the sample-size basis and fairness explicitly, even where the answer is "none" or "not possible" (demographics and institution IDs aren't in the public release). Both stage-1 pathways and the benchmark ensemble are reported as separate components.
- **STARD 2015.** Flow diagrams, per-level 3 × 3 tables and pre-specified positivity rules (argmax and the validation-tuned threshold), separately for LumbarDISC and PAHS. PAHS reader number, qualifications, blinding, adjudication and agreement are reported in full.
- **DECIDE-AI.** This protocol covers technical validation only. Human–AI interaction, workflow, usability and safety monitoring in clinical use need a follow-on study and aren't claimed here.

Figures go in at 300 dpi TIFF, no larger than 7.5 × 8.75 in, with labels readable at print size.

## 8. Pre-registered decision rules

Every threshold below sits above the roughly 0.03 QWK seed noise seen in the baseline, and is judged on seed means with a paired-bootstrap interval. In v4, two of these were set at 0.02 and 0.03, which retraining alone could cross.

| Trigger | Threshold | Action |
| --- | --- | --- |
| Ordinal loss beats the reference | CORN or CORAL mean QWK at least 0.04 higher than distance-weighted cross-entropy, and the paired 95% interval excludes zero | Adopt it as the stage 2 loss; otherwise keep cross-entropy and report the ordinal losses as tested |
| Segmentation boundary errors | Disc–vertebra boundary Dice below 0.85, or QWK at boundary-adjacent levels at least 0.05 lower than at other levels | Switch stage 1b to a SPINEPS-style two-phase segmenter; either condition alone triggers it |
| Coordinates vs segmentation gap | Mean QWK gap above 0.05 on LumbarDISC | Report it as a headline limitation of the PAHS results; no deployment recommendation |
| PAHS localizer | Dice below 0.80 (vertebrae) or 0.75 (discs) after fine-tuning | Pause and re-scope PAHS validation |
| PAHS grading generalization | PAHS QWK more than 0.10 below configuration (b) on LumbarDISC, with the localizer passing | Report as a generalization failure, separate from localizer failure |
| Two-stage fails to beat baseline | Paired 95% interval for the QWK difference includes zero | Report as no demonstrated improvement; don't claim one from point estimates |

Other known limits:

- Ensembles may not close the gap to the RSNA leaderboard; whatever gap remains is reported.
- Reader disagreement at LumbarDISC and PAHS may cap achievable QWK; results are read against measured inter-reader agreement.
- Validation QWK ran lower than test QWK in the baseline (0.274 vs 0.326) by chance; neither is over-read.

## 9. Risk, consent and governance

The study is minimal risk. Patients have only the MRI their care already calls for, and the model's output never affects management. The remaining risk is to confidentiality, and the measures below are what justify the minimal-risk rating.

### 9.1 Data protection

- Images and clinical data are de-identified and given a study ID before any modelling or analysis.
- An identifier-linkage log is kept separately, open only to named, trained study staff, and destroyed at study end.
- Data stay on access-controlled PAHS systems. Nothing identifiable goes onto personal devices or leaves the institution; external compute sees de-identified data only.
- A suspected breach is reported to the PAHS IRC and the data protection officer within 72 hours, with a written incident report.
- LumbarDISC and SPIDER are used within their published terms, with no attempt at re-identification. LumbarDISC is accessed by joining the Kaggle competition and accepting its rules, with no special access.

### 9.2 Consent and safeguards

Recruiting at the patient's own hospital risks pressure to take part and the belief that research is part of care. So:

- A trained coordinator outside the treating team takes consent, in a private room away from the scanner and clinic.
- The bilingual Nepali and English form says plainly that taking part is voluntary, that the AI result is research and not part of diagnosis, and that saying no changes nothing about care.
- Materials are in plain language, explained aloud where literacy is limited, and a family member may be present.
- Patients can take the form home before deciding.
- Patients can withdraw at any time. Data already used to train a model can't be removed from it, and the consent process says so.
- The retrospective pilot uses de-identified data under a waiver of individual consent (minimal risk, no effect on rights or welfare, impracticable to consent retrospectively), submitted to the IRC for approval.

### 9.3 Governance

- No financial or commercial conflicts of interest; any that arise are disclosed to the IRC.
- Protocol deviations are reported on institutional timelines, and promptly if they affect safety or data integrity.
- Aggregate results go back to PAHS through an institutional presentation or report. Patients don't get individual AI results, since those don't inform care, but a summary is available on request.
- No insurance is needed for a minimal-risk observational study.
- A signed letter from the PAHS Radiology Department confirming reader time at the budgeted honorarium is attached to the submission.

The Nepali consent text needs review by a qualified translator and back-translation before IRC submission.

## 10. Budget

The study costs NPR 198,500, under the NPR 200,000 ceiling, matching the grant proposal. Specialist time comes to about 353 hours: two-reader grading of about 700 patients, adjudication, the pilot and the segmentation subset. It is paid at a token honorarium, with the rest recorded as an in-kind contribution from PAHS Radiology. No equipment is bought.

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

Free Kaggle and Colab sessions are used first; cloud GPU time is rented only for runs that exceed them, at about NPR 100 per GPU-hour. The three-seed rule in v5 roughly triples training runs, so the 160 GPU-hours should be rechecked against that before submission. The local workstation keeps identifiable PAHS images on institutional systems for localizer fine-tuning and prospective inference. Both compute figures still need supplier quotes.

## 11. Evidence and resources

### 11.1 Describing prior work

Prior work is described exactly as published, and every claim we didn't test is hedged ("may", "we hypothesize"). [Hallinan et al. (Radiology 2021;300:130–138)](https://doi.org/10.1148/radiol.2021204289) graded central canal, lateral recess and neural foramina at every lumbar level, so their location count is comparable to ours. They used a two-component detection-then-classification CNN at a single institution, reported results dichotomously, and measured agreement with Gwet's AC1, not kappa. Earlier drafts that called it a simpler three-condition task with kappa 0.89–0.98 are corrected, in this protocol and in the manuscript.

### 11.2 Citation status

| Source | Used for | Status |
| --- | --- | --- |
| [Anatomy-guided grading, Frontiers in Medicine 2026](https://doi.org/10.3389/fmed.2026.1848548) | SPIDER-to-LumbarDISC precedent | Checked against the article |
| RSNA LumbarDISC dataset paper | Data source | Checked |
| [Wang et al. 2024, disc segmentation meta-analysis](https://doi.org/10.1186/s13018-024-05002-5) | Pooled Dice 0.900, nnU-Net justification | Check before submission |
| [Tumko et al. 2023](https://doi.org/10.1007/s00586-023-08089-2) | Central canal specificity 0.864 | Check before submission |
| [Yang et al. 2024](https://doi.org/10.1097/brs.0000000000005174) | Grade-wise accuracy pattern | Check before submission; its four-grade scale differs from our three |
| [Musa et al. 2026](https://doi.org/10.3390/bdcc10030076) | Domain-shift degradation of 10–25% | Check before submission |
| RSNA 2024 Kaggle writeups | Two-stage engineering precedent | Engineering reports, not peer-reviewed; labelled as such |

Each unchecked figure is confirmed, corrected or removed against the original paper before the IRC submission. AI-generated reviews are checked against the .docx, not a PDF; PDF extraction invented errors more than once in the single-stage work.

### 11.3 Reused from LumbarNet-25

- **Checkpoint:** Kaggle model `drlochanshrestha/lumbarnet-25`, version 2, `lumbar_best_v3_nohflip.pth` (epoch 35, validation QWK 0.274).
- **Images:** Kaggle dataset `drlochanshrestha/lumbar-jpg`. Labels from the competition `train.csv`; stage 1 targets from `train_label_coordinates.csv`.
- **Code:** GitHub `lochanshrestha-dev/lumbar-spine-grad-cam-classification` (`train.py`, `evaluate.py`, `gradcam.py`, `crop_coverage.py`, `channel_occlusion.py`, `make_ablation_train.py`).
- **Saved test predictions** for the baseline and both ablations, for paired bootstraps on the same 296 studies.
