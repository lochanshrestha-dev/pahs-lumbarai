# PAHS-LumbarAI: notes for Claude

PI: Dr. Lochan Shrestha (radiologist, PAHS, Nepal). He reviews results and signs off each task; he isn't writing the code day to day. Write to him plainly, like a colleague, not in AI-assistant style.

Two-stage lumbar MRI grading: Stage 1 nnU-Net (trained on SPIDER) finds discs, Stage 2 EfficientNet-B4 grades crops. Baseline to beat is LumbarNet-25 (macro QWK 0.326). Full background, protocol rules and the Phase 1 task list are in `docs/handover_phase1.md`. Read it before starting a new task.

## Hard rules (protocol v5; never change quietly)

The values live in `src/pahs_lumbarai/constants.py`. If data or code seem to contradict one, stop and ask the PI.

- Three grades only: 0 Normal/Mild, 1 Moderate, 2 Severe. Missing = -1.
- Split is fixed: `data/manifests/split_seed42.csv` (1,383 / 296 / 296, SHA-256 `496d2adc…ebed9645`). Never rebuild or edit it; read it with `split.load_manifest`.
- Test set: final metrics only. `split.studies(m, "test")` raises unless `allow_test=True`; only end-of-phase evaluation may pass that.
- No horizontal flip unless left/right labels are swapped with it. Augmentation: rotation ±10° and intensity jitter.
- Slices are ordered by physical position (`dicom_io.py`), never by InstanceNumber.
- ≥3 seeds per training arm; compare arms on seed means with `bootstrap.paired_bootstrap`.
- Every run writes `run_info.json` via `config.log_run` (config, seed, commit, manifest hash).
- Code must run on free Kaggle GPUs first.
- Each task ends with a check that must pass before the next starts.

## Where things run

Kaggle, launched from `notebooks/`. Inputs:
- Competition: `/kaggle/input/competitions/rsna-2024-lumbar-spine-degenerative-classification` (train.csv has 1,975 studies)
- Baseline: `/kaggle/input/models/drlochanshrestha/lumbarnet-25/pytorch/default/2/` (checkpoint + `test_set_predictions.csv`)
- Task 4 crop set (±30 mm, train/val): output of notebook `drlochanshrestha/kaggle-phase1-task4` version 4 (9 Dec; version 3 still has crops at the 8 corner placeholders, don't use it), under `outputs/coord_crops_m30/` (`crop_manifest.csv`, `crops/<study>/<series>.npz`, uint8 [5, 128, 128] per crop key). Attach it as a notebook input for Stage 2
- Task 7 bundles (train/val): output of notebook `drlochanshrestha/kaggle-phase1-task7` version 2, under `outputs/level_stacks_m30/` (`stack_manifest.csv`, `bundle_manifest.csv`, `stacks/<study>.npz`)
- Task 6 nnU-Net crop set (±30 mm, train/val): output of notebook `drlochanshrestha/kaggle-phase1-task6-crops` version 2, under `outputs/seg_crops_m30/` (same layout as Task 4, crop key `<output>__nnunet__m30`)
- SPIDER: `/kaggle/input/datasets/drlochanshrestha/spider-lumbar-spine-segmentation`, with volumes nested in `images/images/` and `masks/masks/` (447 + 447 .mha), plus `overview.csv` and `radiological_gradings.csv`

The notebook's clone cell must `%cd /kaggle/working` before deleting the repo folder.

If the Kaggle CLI is set up locally (`kaggle kernels push` / `kaggle kernels output`), use it to run notebooks and read outputs yourself, and don't ask the PI to paste results.

Local check: `python -m pytest -q` (synthetic data, no downloads). `tests/reference_lumbarnet25.py` holds verbatim copies of the old LumbarNet-25 functions; don't edit them to make tests pass.

## Status (9 Dec 2026)

| Task | State |
|---|---|
| 1 Repo, smoke test | PASSED on Kaggle |
| 2 Labels and split | PASSED; test IDs identical to the LumbarNet-25 predictions file (D1 done) |
| 3 Metrics and bootstrap | PASSED (D2 done). See the decision below |
| 4 Coordinate crops | PASSED on Kaggle (6 Dec, c5a83f2, `--final`): ±30 mm crop set for train and validation, 41,420 / 41,420 coordinates cropped and saved, 123 labels without a coordinate as accepted, every L5–S1 point in its crop (old 20–80% crop kept 93.7%). D3 done for train/val; test crops are cut at the end of Phase 1. **Rebuilt 9 Dec (f008715, notebook v4)** with the 8 corner placeholders treated as missing: 41,412 coordinates cropped, 104 / 19 labels without a coordinate, 5 / 3 placeholders, all checks pass |
| 5 SPIDER and nnU-Net | **PASSED on Kaggle** (9 Dec, 4d223a9, notebook `kaggle-phase1-task5-score` v1, CPU, scoring the session-2 predictions; 90 tests passed). Held-out SPIDER (87 volumes): vertebrae 0.904 (0.900 as scored, without the field-of-view rule), discs 0.855 (0.852), canal 0.920; boundary surface Dice 0.856 / 0.861 / 0.866 / 0.893 / 0.882 (L1–L2 … L5–S1), no fallback. Band Dice 0.71–0.81, reported only. The first scoring (8 Dec) failed under the old band Dice; see the 9 Dec decisions. Model: `kaggle-phase1-task5-train` output (fold 0, checkpoint_final, 250 epochs). Known failure: SPIDER_107, sacralised L5 called sacrum, all levels one too high |
| 6 nnU-Net on LumbarDISC | **PASSED on Kaggle** (9 Dec; check confirmed by the PI). Segmentation: `kaggle-phase1-task6-seg` v1 (95f95fb, GPU, 6.4 h, one session), 3,361 sagittal series, 0 errors. Crops: `kaggle-phase1-task6-crops` v2 (f008715, corner placeholders left out): 41,452 crops + 66 "no disc found" of 41,518 labels; offsets from 34,089 train coordinates. Validation: median distance 3.9–4.5 mm (L1–L2 to L4–L5), 4.5–5.6 mm at L5–S1; 7,269 coordinates, 4.6% fail (190 level shift, 128 > 15 mm, 12 no disc); T1 vs T2 disc centroids agree to 1.1–1.2 mm. Level-shift review: `kaggle-phase1-task6-review` v2 (5bdf196, on crops v2), PI verdicts pending in `level_shift_review.csv`; of 73 studies with ≥4 levels shifted (10 val, 63 train), 24 shift one side only (RSNA labels), 14 one sequence only (nnU-Net), 35 both T1 and T2 (transitional / counting) |
| 7 Slice selection | **Automatic checks PASS on Kaggle; PI moved on to Task 8 after seeing the sheets (no failures raised)** (9 Dec, b274061, notebook `kaggle-phase1-task7` v2, CPU, 23 min). 66,467 stacks + 693 typed failures (67,160 = 1,679 studies × 5 levels × 2 sources × 4 stacks); every axial stack from one block; all 25,093 nnU-Net sagittal stacks on the Task 6 crop's series, slice and centre. Validation bundles with all four stacks: nnU-Net 87.8 / 92.2 / 98.3 / 99.3 / 98.6% (L1–L2 … L5–S1), reference 89.2 / 93.9 / 99.0 / 99.3 / 99.0%; missing axial mostly at L1–L2 / L2–L3 (no axial block there). nnU-Net axial: chosen slice median 1.1 mm from the level centre; centre slice inside the annotator's 5-slice stack in 90–92% at every level. Angle to the disc axis median 6–8°, but 30° at L5–S1 (the axis there runs disc → L5 body, SPIDER has no S1; block choice still agrees with the annotator as often as elsewhere). Sheets: `outputs/task7/sheets/` (local copy) |
| 8 Manual QC and report | QC page built (9 Dec): `qc_page.py`, `scripts/make_qc_pages.py`, notebook `kaggle_phase1_task8_qc` (inputs: competition + `kaggle-phase1-task7` v2). Then: PI reviews, QC summary, test crops, Phase 1 report |

## Decisions made

- **Task 3 CIs (PI, 6 Dec 2026).** All point estimates reproduce the manuscript exactly. The manuscript CIs came from a different bootstrap run: the published LumbarNet-25 `evaluate.py` (seed 42) gives macro QWK 0.279–0.362 against the manuscript's 0.282–0.365, and our `bootstrap.py` matches `evaluate.py` exactly. The PI signed off on the point estimates; CI checks accept manuscript values ±0.01 (`CI_TOLERANCE`). He may correct the CIs in the PLOS ONE revision.
- **Two metric definitions confirmed by reproduction:** macro QWK "L2–L3 to L4–L5" means the 15 outputs at those three levels; Moderate-or-worse AUC uses P(Moderate) + P(Severe).
- **Dataset size:** the handover note says 2,697 patients (the full dataset); code uses the 1,975 studies in the competition train.csv.
- **Task 4 margin (PI, 6 Dec 2026).** No model is trained in Phase 1, so the margin is chosen on validation coverage and edge clipping plus the PI's review of the contact sheets: the smallest half-width that keeps disc, endplates and foramen in view at every level, L5–S1 included. It is locked before Stage 2. **Chosen: ±30 mm** (PI, 6 Dec 2026, after the validation sheets; `crops.chosen_margin_mm`). Final crop set: `make_coord_crops.py --final`.
- **Missing coordinates (PI, 6 Dec 2026).** 123 annotated labels in train and validation (104 / 19; 63 studies; 94 of them canal, mostly L1–L2 and L2–L3) have no point in `train_label_coordinates.csv`. Accepted as a known RSNA gap: no reference crop, listed in the crop manifest with status "no coordinate in RSNA file". Not filled by interpolation, since that would make the reference crops depend on a localizer. The Task 4 check fails if the count changes (`crops.expected_missing_coordinates`).
- **SPIDER has no S1 (PI, 7 Dec 2026).** Inspection of all 447 masks: vertebrae numbered from the bottom (1 = L5), disc 200+k below vertebra k (201 = L5–S1), canal 100, nothing labelled below the L5–S1 disc. Classes are L1–L5, discs L1–L2 to L5–S1, canal, plus "other vertebra" and "other disc" for T12 and above. L5–S1 boundary Dice is scored on the L5 side only. Deviation from the handover's "vertebrae L1–S1".
- **Boundary Dice (PI, 7 Dec 2026).** Protocol v4 says "Dice < 0.85 at any disc–vertebra boundary" without a definition. Defined as: within ±2 mm of where the reference disc touches the vertebra above or below, Dice of the disc and of each vertebra, averaged; computed per level on held-out SPIDER; fallback if any level's mean is below 0.85 (`nnunet/dice.py`).
- **Boundary surface Dice (PI, 9 Dec 2026), replaces the band Dice as the fallback criterion.** The band Dice could not carry 0.85: on held-out SPIDER the reference shifted by one 0.6 mm pixel scored 0.79–0.82 (whole vertebra Dice 0.96), and SPIDER leaves an unlabelled ~1.3 mm gap between disc and vertebra in 474 of 779 pairs, so 122 of 435 levels could not be scored. New definition (`dice.boundary_surface_dice`): endplate surface = in-plane (S-I/A-P) boundary of the disc within 3 mm of its vertebrae, and of each vertebra within 3 mm of the disc; normalised surface Dice at 1 mm tolerance, distances within each sagittal slice; disc, above and below averaged; fallback if any level's mean < 0.85 (threshold unchanged). Tolerance proposed before the model was rescored. Ceiling test on held-out SPIDER: reference shifted 1 pixel S-I or A-P 1.00, disc boundary moved 1 mm 0.92–0.94, shifted 1 sagittal slice 0.84, shifted 2 pixels (1.25 mm) 0.35–0.51, disc grown 3 mm into the vertebrae 0.08–0.21, one-level label shift 0.00. Band Dice is still reported. Deviation from protocol v4's undefined "boundary Dice".
- **SPIDER_107 (PI, 9 Dec 2026): sacralised L5.** SPIDER's numbering is right; the nnU-Net called the sacralised L5 sacrum and labelled every level one too high on all three sequences. A real model error, kept in the held-out scores. Task 6's per-level centroid-to-coordinate distance will show this failure on RSNA as an error of about one level height; list transitional cases there.
- **Field-of-view rule (PI, 9 Dec 2026).** A structure absent from the reference whose prediction touches the edge of the volume is not scored (`dice.fov_cut`). Set after seeing the result: SPIDER_035_t2 is a short-FOV T2 whose reference labels only L3–L5, so the model's correct L1/L2 scored 0. On held-out SPIDER it drops only 035_t2's L1, L2, L1–L2, L2–L3. Both numbers are reported: vertebrae 0.8997 as scored, 0.904 under the rule; discs 0.852 / 0.855. The checks use the rule.
- **Training budget (PI, 7 Dec 2026).** One fold (fold 0 of 5 patient-grouped folds), 3d_fullres, 250 epochs. Held-out set is SPIDER's own `validation` subset (87 volumes, never trained on). More epochs or folds only if Dice falls short.
- **Task 6 crop centre (PI, 9 Dec 2026): option A.** Centre = nnU-Net disc centroid + a fixed offset per output (condition × level) in the level's local L-R / A-P / S-I frame (S-I along the line joining the vertebrae above and below). Offsets = median of (RSNA coordinate − disc centroid) on the **train** partition only, then frozen and used unchanged on validation, test and PAHS; no patient's own coordinate places that patient's crop. Rejected: segmentation-only geometry rules (B), disc centroid for every condition (C; puts foraminal crops on the midline).
- **Task 6 check (PI, 9 Dec 2026).** Every annotated train/val label gets an nnU-Net crop or a typed failure (no sagittal series, no disc, level shift = coordinate nearer another level's nnU-Net centre, distance > 15 mm); distances reported per level, sequence and condition; no accuracy threshold, since any threshold would be chosen after seeing the numbers. The localizer's pre-registered test is the Stage 2 QWK gap > 0.05.
- **Dice tolerance (PI, 9 Dec 2026).** "Near 0.92 / 0.86" is checked as within 0.02 (`nnunet.dice_tolerance`).
- **RSNA corner placeholders (PI, 9 Dec 2026).** 8 canal coordinates in train/val (5 / 3) sit at about pixel (5, 5), the only coordinate of their label. Treated as missing, like the 123: no reference crop (manifest status "placeholder coordinate in RSNA file"), left out of the Task 6 offsets and distances; the grade is kept, and the Task 6 nnU-Net crop is unaffected. Rule: x and y both ≤ 6 px (`coords_crops.PLACEHOLDER_PX`), fixed before test crops are cut. The Task 4 check fails if the count changes (`crops.expected_placeholder_coordinates`).
- **Level shifts (PI, 9 Dec 2026).** No correction or relabelling of nnU-Net levels from RSNA labels (that would let the reference into the localizer, against option A). Studies with ≥4 levels shifted (63 train, 10 val in the first Task 6 run) are reviewed on the level-shift sheets, classified by the PI (transitional vertebra / nnU-Net error / RSNA labelling error), and flagged in the Stage 2 analysis so QWK is reported with and without them.

- **Task 7 design (PI, 9 Dec 2026).** (1) Stage 2 input = one bundle per study × disc level, shared by all five conditions: midline sag T2, left and right parasagittal sag T1, level-matched axial T2. (2) Sagittal stacks = 5 adjacent slices, cut with the Task 4/6 code at ±30 mm (so they are the canal / foramen crops). (3) Axial: the block most parallel to the disc with a slice near the level centre; 5 slices from that block only, edge slice repeated; no block within reach → "no axial coverage", axial branch masked. (4) Parasagittal centres = Task 6 foramen centres (nnU-Net) or the RSNA foramen coordinate (reference). Both pathways built; the reference never borrows from the localizer.
- **Task 8 QC (PI, 9 Dec 2026).** 100 random validation studies (not the 20 Task 7 review studies), the same studies for both pathways; one item = study × level, each of its 4 stacks marked OK or a failure type (wrong level, target not in crop, wrong slice, wrong side, image quality, other); reviewed on a local HTML page (never uploaded), blinded to pathway, screens in a fixed random order (seed 42).
- **Test crops (PI, 9 Dec 2026).** Cut after the PI signs off the QC, with frozen code, for all three crop sets (Task 4 coordinate crops, nnU-Net segmentation + Task 6 crops, Task 7 bundles). Nothing from test is looked at: no sheets, no distances against test coordinates, no labels; `allow_test=True` only in those crop scripts.
- **Axial reach (PI, 9 Dec 2026).** `slices.axial_max_mm` = 6 mm: no axial block with a slice this close to the level centre → "no axial coverage". Chosen over 3 mm after the first Task 7 run (median chosen-slice distance 1.1 mm; 3 mm would have dropped 0.5–1.5% more nnU-Net axial stacks per level).
- **Not yet confirmed by the PI:** the 3° angle tie between axial blocks (`slices.angle_tie_deg`).

## Task 7

As built (`slices.py`, `scripts/make_level_stacks.py`; notebook `kaggle_phase1_task7`, CPU):
- Output `level_stacks_m30/`: `stack_manifest.csv` (study × level × source × stack: series, the 5 slice indices, centre, axial block size / angle / plane distance, repeats, status), `bundle_manifest.csv` (study × level × source: the four crop keys), `stacks/<study>.npz` with keys `<level>__<stack>__<source>`, uint8 [5, 128, 128].
- nnU-Net axial centre = midpoint of the left and right subarticular centres (disc centroid + frozen Task 6 offsets); reference axial centre = midpoint of the RSNA subarticular coordinates, on the block the annotator used.
- Axial blocks: slices grouped by orientation, split where a gap exceeds 1.6× the median gap.
- Checks: train/val only; every study × level × source × stack has a stack or a typed failure; every axial stack from one block; nnU-Net sagittal stacks on the same series, slice and centre as the Task 6 crops; pixels for every stack. The handover's check is the PI's review of the sheets (20 random validation studies): one per stack and pathway, plus the axial scout (chosen axial planes drawn on the midline sag T2).
- Shared helpers moved without behaviour change: `seg_crops.pick_series` / `cent_dicts` / `centroid_source`, `parallel.pool_map`. `seg_crops.centre_for` now returns "no offset learned for this output" instead of raising (never happens on real data: all 25 offsets exist).

## Task 6

As built (`seg_crops.py`, `scripts/segment_lumbardisc.py`, `scripts/make_seg_crops.py`; notebooks `kaggle_phase1_task6_seg` (GPU, resumes across sessions like Task 5) and `kaggle_phase1_task6_crops` (CPU)):
- Every Sagittal T1 and T2/STIR series of train and validation is segmented (never test). Each series becomes an LPS volume (`series_to_image`: columns along IOP[:3], rows along IOP[3:], slices along the normal, origin at the first slice by position; departures from a regular grid are flagged in `series_info.csv`, not corrected). A series with mixed matrix sizes is segmented on its largest stack.
- Disc centroid source per condition: canal and subarticular from sag T2, foramina from sag T1; the other sagittal series if that one is missing. Per study and sequence, the series with the most discs found is used.
- Crops: same code as Task 4 (`crop_window`, `sample_square`, `neighbour_indices`) at the locked ±30 mm, on the slice of the condition's series nearest the centre (each slice tested with its own orientation, so tilted axial blocks are handled). Output `seg_crops_m30/` with the Task 4 manifest columns (source "nnunet") plus centroid provenance and failure type; crop key `<output>__nnunet__m30`.
- SPIDER has no STIR; results are reported by centroid sequence. T1 vs T2 disc centroid agreement is reported per level.
- Level-shift review (`scripts/review_level_shifts.py`, notebook `kaggle_phase1_task6_review`, CPU; inputs: competition + task6-seg + task6-crops outputs): studies with ≥4 levels shifted, midline sag T2 and T1 with the nnU-Net labels and RSNA points, `level_shift_review.csv` with blank `verdict`/`note` columns for the PI. Review only; nothing is relabelled.
- Kaggle input search (`run.find_all`) never walks `train_images`/`test_images`, so attaching the competition doesn't slow the model lookup.

## Task 5

As built (`nnunet/spider.py`, `nnUNetTrainer_PAHS.py`, `run.py`, `dice.py`; scripts `spider_to_nnunet.py`, `train_nnunet.py`, `eval_spider.py`; notebooks `kaggle_phase1_task5_prep` (CPU) and `kaggle_phase1_task5_train` (GPU)):
- Every volume is reoriented to LPS axis order before nnU-Net (73 SPIDER volumes are stored with permuted axes and nnU-Net doesn't reorient). 44 are also slightly oblique (up to ~6°); that tilt is kept, not resampled away. **Task 6 must reorient LumbarDISC volumes the same way before inference** and map predictions back.
- Trainer `nnUNetTrainer_PAHS250`: 250 epochs, mirroring across left–right only (classes have no laterality; other flips put the spine upside down), checkpoint every 10 epochs, and a clean pause (exit 75, `checkpoint_latest.pth`) before Kaggle's 12 h limit; the next session resumes when the previous output is attached. It is copied into the nnunetv2 package at run time because nnU-Net looks trainers up by name; its `__init__` signature must match nnUNetTrainer's exactly. nnunetv2 pinned to 2.6.2.
- Folds are grouped by patient: a patient's T1 and T2 often share one grid and mask.

## Task 4

Found when checking the final crop set (6 Dec 2026); nothing to fix in Task 4, but later tasks must handle them:
- **25 crops have no grade.** In 5 studies (4 train, 1 val) the right foramen has coordinates at all five levels but no grade in train.csv. The crops exist; Stage 2 treats their label as -1.
- **24% of axial T2 crops (3,895) have one or more blank neighbouring slices** (~10% of all crops). 3,097 of these are because the next slice by position belongs to a differently angled stack (disc-angled axial blocks), and the rest are at a series end. The neighbour is left blank on purpose rather than taken from another angle. Task 7 (level-matched axial stacks) should decide how axial context is built.


As built (`coords_crops.py`, `scripts/make_coord_crops.py`): train and validation only. Coverage and clipping for every coordinate at every margin; pixels and contact sheets for validation only until the margin is locked (`crops.chosen_margin_mm`), then the crop set is rebuilt at that margin. Test crops are cut once, at the locked margin, at the end of Phase 1. Original plan: crop centred on each `train_label_coordinates.csv` point on its own series (canal on sag T2, foramina on sag T1, subarticular on axial T2). Locate the slice via InstanceNumber → its position, then work in mm. Half-widths of 20/30/40 mm plus a few neighbouring slices. Report coverage and edge clipping per level. Contact sheets with the point marked. Crop manifest rows: patient, series, level, sequence, centre, margin, source.
