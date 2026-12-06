PAHS-LumbarAI Handover: Code and Phase 1
Dec 6, 2026 · @Dr. Lochan Shrestha
1. How to use this note
Paste this note, or its link, at the start of a new chat. It is written for whoever picks up the coding, whether that's a new Claude chat or a collaborator. It carries everything the code has to respect, so there is no need to reread the full protocol first.
What the new chat should do first:
1.  Read Sections 3 and 4 below. Section 3 lists numbers and rules that are fixed by the protocol and the IRC submission, and code must not change them quietly.
2.  Ask me three things before writing code: where I'll run it (Kaggle, Colab or the PAHS workstation), whether the GitHub repo should be a new one or a branch of the LumbarNet-25 repo, and whether SPIDER is already downloaded.
3.  Start with Task 1 in Section 6 and go in order. Each task ends with a check that has to pass before the next one starts.
Phase 1 uses public data only (RSNA LumbarDISC and SPIDER). No PAHS patient data is touched, so it can start before IRC approval.
2. The study in brief
PAHS-LumbarAI Pilot Study. Two-stage, segmentation-guided deep learning for ordinal grading of lumbar spine degeneration on MRI, with a preliminary prospective external validation at Patan Academy of Health Sciences (PAHS). PI: Dr. Lochan Shrestha.
The single-stage model, LumbarNet-25 (EfficientNet-B4 on the whole image), plateaued at about 0.33 macro QWK. Its errors point at localization: it over-calls normal discs, and the fixed 20% crop cut off part of L5–S1. The new pipeline finds each disc first and then grades a crop of it.
• Stage 1 (localize): a 3D nnU-Net trained on SPIDER segments vertebrae L1–S1, discs L1–L2 to L5–S1 and the canal. Disc centroids set the crop centres. This is the study's only localizer, and the only one used on PAHS patients.
• Reference crops: on LumbarDISC only, the same crops are also cut from the dataset's own disc coordinates. The gap between the two shows how much the localizer costs. They are never a second localizer.
• Stage 2 (grade): EfficientNet-B4, one encoder per sequence (sagittal T1, sagittal T2, axial T2), fused after encoding, with a level embedding. Losses compared: distance-weighted cross-entropy (reference), CORN, CORAL, and cross-entropy plus an ordinal-residual term.
• Benchmark only: EfficientNet-B4 and ViT ensembles, on RSNA data, never deployed.
Status (6 Dec 2026): the IRC comments on the NHRC IRERP portal (protocol 1372) have been answered and the revised protocol is ready for resubmission. The grant (Neelam Adhikari Memorial Trust, NPR 198,500) is not yet released. Phase 1 needs neither.
3. Fixed facts the code must respect
These come from protocol v5 and the IRC submission. If code or data seem to contradict one, stop and flag it rather than adjust it.
Item
Fixed value
Grading scale
Three classes: 0 = Normal/Mild, 1 = Moderate, 2 = Severe. Never four. Unannotated outputs masked with ignore index −1
Outputs
25 = 5 conditions × 5 levels (L1–L2 to L5–S1). Conditions: spinal canal stenosis, left and right neural foraminal narrowing, left and right subarticular stenosis
Split
By patient, 70/15/15, seed 42: 1,383 train, 296 validation, 296 test. Must reproduce the baseline split exactly, with an assertion that no patient is in two partitions
Test set
Used once, for final metrics only. Never for tuning, thresholds or early stopping
Seeds
Every training arm at least 3 seeds; arms compared on seed means
Class weights
Inverse-frequency, pooled: 0.43 / 2.08 / 5.32
Augmentation
Rotation ±10° and intensity jitter only. No horizontal flip unless left/right labels are swapped with it. Sagittal flips never used for laterality
Operating point
Primary: argmax for both models. Secondary: one Severe threshold per output tuned on validation to 0.90 sensitivity
Bootstrap
Patient-level paired: 2,000 resamples for headline metrics, 1,000 for per-output metrics; per output, only studies annotated for that output
Baseline to beat (LumbarNet-25, 296-patient test set):
Metric
Baseline (95% CI)
Macro QWK, 25 outputs (primary)
0.326 (0.282–0.365)
Macro QWK, L2–L3 to L4–L5
0.361
Macro AUC, Severe vs rest (23 evaluable outputs)
0.821 (0.797–0.844)
Macro AUC, Moderate-or-worse
0.785 (0.762–0.808)
L4–L5 canal QWK / AUC
0.380 (0.289–0.466) / 0.809 (0.745–0.868)
L4–L5 canal false-positive rate, argmax
39.4% (sensitivity 0.905, specificity 0.606)
Pooled Severe sensitivity / specificity / PPV / F1
0.653 / 0.862 / 0.260 / 0.372
Pooled confusion matrix (rows = reference N/M, Mod, Sev)
3,786 / 1,207 / 502; 297 / 552 / 436; 42 / 133 / 330
Seed-to-seed noise in the baseline was about 0.03 QWK (0.326 to 0.352 across identical runs).
Pre-registered decision thresholds:
Trigger
Threshold
Ordinal loss adopted
CORN or CORAL mean QWK ≥ 0.04 above cross-entropy, paired 95% CI excluding zero
Switch to SPINEPS-style segmenter
Disc–vertebra boundary Dice < 0.85, or boundary-level QWK ≥ 0.05 lower than other levels
Localization gap is a headline limitation
Coordinate vs nnU-Net mean QWK gap > 0.05
PAHS localizer pass
Dice ≥ 0.80 vertebrae, ≥ 0.75 discs
PAHS generalization failure
PAHS QWK > 0.10 below configuration (b) on LumbarDISC
4. Phase 1: scope and deliverables
Phase 1 builds the public-data foundation: everything Stage 2 needs as input, plus the evaluation harness that will judge it. It matches the "Stage 1: nnU-Net on SPIDER, coordinate patches, manual QC" row of the grant's work plan (months 1–6). Stage 2 training, the loss comparison and the PAHS work come later.
In scope:
• Reproducing the baseline's patient split and checking its saved test predictions give back the published numbers.
• A metrics and paired-bootstrap module that every later phase reuses.
• Coordinate-based reference crops from LumbarDISC (protocol 4.1), with a margin sweep on the validation set.
• nnU-Net trained on SPIDER (4.2), run frozen over LumbarDISC, and crops cut from its disc centroids.
• Manual QC of 50–100 cases from each pathway (4.3).
• Slice selection: level-matched axial T2, midline sagittal stack for the canal, left and right parasagittal stacks for the foramina (4.3).
Out of scope for Phase 1: Stage 2 training, ViT and ensembles, PAHS data of any kind, and anything that touches the test set except the baseline metric check.
Deliverables at the end of Phase 1:
#
Deliverable
Done when
D1
Split and data manifest
Split matches the baseline's 1,383 / 296 / 296 patient IDs exactly; leakage assertion passes
D2
Evaluation harness
Baseline saved predictions give macro QWK 0.326 and L4–L5 FPR 39.4% (to 3 decimals)
D3
Coordinate crop set
Crops for every annotated level in train, validation and test; margin chosen on validation
D4
nnU-Net localizer
Per-structure Dice reported on held-out SPIDER; target about 0.92 vertebrae and 0.86 discs
D5
nnU-Net crop set
Same format as D3; coverage reported per level, including L5–S1
D6
QC report
50–100 cases per pathway checked by eye; failure rate and failure types logged
D7
Localizer agreement
Distance between nnU-Net centroids and dataset coordinates, per level
If D4 shows boundary Dice below 0.85, the pre-registered SPINEPS-style fallback is triggered here, not later.
5. Repo structure and conventions
A suggested layout. The new chat can adjust it, but should keep config-driven runs and the split check.
pahs-lumbarai/
  configs/            # one YAML per experiment: paths, seed, margin, sequences
  data/
    manifests/        # split CSVs (patient_id, partition), crop manifests
  src/
    split.py          # rebuild seed-42 70/15/15 split, assert no leakage
    labels.py         # train.csv -> 25 outputs, 0/1/2, ignore -1
    dicom_io.py       # series lookup by description, not instance number
    coords_crops.py   # Phase 1: crops from train_label_coordinates.csv
    nnunet/           # SPIDER conversion, training wrapper, inference
    seg_crops.py      # Phase 1: crops from nnU-Net centroids
    slices.py         # axial and parasagittal slice selection per level
    qc.py             # contact sheets for manual review
    metrics.py        # QWK, AUC, FPR, PR-AUC, confusion, log loss, Brier
    bootstrap.py      # patient-level paired bootstrap
  scripts/            # thin CLI entry points
  tests/              # split, label mapping, metric reproduction
  notebooks/          # Kaggle/Colab launchers only, no logic
Conventions:
• Python 3.10+, PyTorch, MONAI for I/O and transforms where it helps, nnU-Net v2 for Stage 1.
• Every run logs its config, seed, git commit and data manifest hash next to its outputs.
• Crops are saved with a manifest row: patient, series, level, sequence, centre, margin, source (coords or nnU-Net).
• Code must run on free Kaggle or Colab GPUs first. Paid cloud GPU time is about 160 hours for the whole study at about NPR 100 per hour, and three seeds per arm already strain it.
• Never write to or read from the test partition except through metrics.py at the end of a phase.
6. Phase 1 tasks, in order
Each task ends with a check. Don't start the next task until it passes.
Task 1. Repo and environment. Create the repo skeleton from Section 5, a requirements file, and a Kaggle notebook that clones the repo and runs a smoke test. Check: the smoke test imports every module and finds the LumbarDISC files.
Task 2. Labels and split. Map train.csv to 25 outputs on the 0/1/2 scale with −1 for missing. Rebuild the seed-42 70/15/15 patient split the way the LumbarNet-25 code did (train.py in the existing repo). Check: patient IDs match the baseline's saved split exactly (1,383 / 296 / 296), no patient in two partitions, and the test set has 7,285 annotated labels with 505 Severe.
Task 3. Evaluation harness. Write metrics.py and bootstrap.py, then run them on the baseline's saved test predictions. Check: macro QWK 0.326 (0.282–0.365), macro Severe AUC 0.821, L4–L5 canal FPR 39.4%, and the pooled confusion matrix in Section 3. If any number is off, find out why before going on; it means the split, the label mapping or the metric differs from the published one.
Task 4. Coordinate crops. For each annotated level, find the series by its description and the slice nearest the coordinate (not by DICOM instance number). Cut crops at a few margins, train nothing yet, and save contact sheets. Check: every annotated level in train and validation has a crop; L5–S1 is no longer cut off (the old 20% crop lost about 8% of L5–S1 locations).
Task 5. SPIDER and nnU-Net. Convert SPIDER to nnU-Net v2 format with labels for vertebrae L1–S1, discs L1–L2 to L5–S1 and canal. Train 3D full-resolution, 5-fold if compute allows, otherwise one fold first. Check: Dice on held-out SPIDER near 0.92 vertebrae and 0.86 discs, with disc–vertebra boundary Dice reported separately (below 0.85 triggers the fallback).
Task 6. nnU-Net on LumbarDISC. Run the trained model frozen on the sagittal series, take disc centroids, and cut crops exactly as in Task 4. Check: per-level distance between nnU-Net centroids and dataset coordinates; failure cases listed.
Task 7. Slice selection. Axial T2 slices matched to each disc level, a midline sagittal stack for canal stenosis, and left and right parasagittal stacks for the foramina. Check: a contact sheet per sequence for 20 random patients looks right to a radiologist (me).
Task 8. Manual QC and Phase 1 report. Contact sheets of 50–100 cases per pathway; I review them and log failures. Write a short report covering D1–D7. Check: I sign off the QC before any Stage 2 training starts.
7. Lessons from LumbarNet-25
These cost time in the single-stage project. The new code should be built so they can't happen again.
• Horizontal flip swapped left and right. An early model flipped images without swapping left and right labels. The corrected checkpoint is the "nohflip" one. Laterality has to be handled in the augmentation code, not remembered.
• Fixed crop cut off L5–S1. Removing 20% top and bottom lost about 8% of L5–S1 locations, and L5–S1 QWK fell to 0.05 outside the crop. Crop coverage is now checked per level.
• Slices picked by instance number. DICOM instance number doesn't reliably match anatomy across vendors. Select by position and series description.
• Stacking sequences as channels added nothing. T2 alone matched the three-channel model. Hence one encoder per sequence.
• The model had not converged. The best checkpoint was the last epoch (35 of 35). Train longer, with early stopping on validation QWK.
• Validation QWK ran below test QWK (0.274 vs 0.326) by chance. Don't over-read either.
• One run is not a result. Identical runs spanned 0.326 to 0.352. Three seeds per arm, always.
• Pooled-head Grad-CAM couldn't localize, and pooling maps across studies gave invalid p-values. In this pipeline the Stage 1 crop is the localization; Grad-CAM is a secondary check only.
• The loss didn't match the metric. The 1.0/1.5/2.0 distance weights are near-linear while QWK is quadratic. This is why CORN and CORAL are being tested.
• AI reviews of PDFs invented errors. When checking a manuscript or protocol, work from the .docx or the source code.
8. Sources and resources
Study documents:
• Protocol v5, the reference for every rule above: Document
• Grant proposal with the 18-month Gantt chart: Document (it still uses the old four-grade scale and 0.02/0.03 thresholds; protocol v5 wins wherever they differ)
• Proforma and dummy tables for the secondary outcomes: Document
Reused from LumbarNet-25:
• Code: GitHub lochanshrestha-dev/lumbar-spine-grad-cam-classification (train.py, evaluate.py, gradcam.py, crop_coverage.py, channel_occlusion.py, make_ablation_train.py)
• Checkpoint: Kaggle model drlochanshrestha/lumbarnet-25, version 2, lumbar_best_v3_nohflip.pth (epoch 35, validation QWK 0.274)
• Images: Kaggle dataset drlochanshrestha/lumbar-jpg
• Labels: RSNA 2024 competition train.csv; Stage 1 targets from train_label_coordinates.csv
• Saved test predictions for the baseline and the T2-only and T2 + T1 ablations, for paired bootstraps
• Manuscript: PLOS ONE PONE-D-26-39662R1
Public data:
• RSNA LumbarDISC (RSNA 2024 Lumbar Spine Degenerative Classification, Kaggle): 2,697 patients, 8 institutions; access by accepting the competition rules
• SPIDER lumbar spine MRI segmentation dataset (vertebrae, discs, canal), used within its published terms