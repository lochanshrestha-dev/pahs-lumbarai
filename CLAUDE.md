# PAHS-LumbarAI: notes for Claude

PI: Dr. Lochan Shrestha (radiologist, PAHS, Nepal). He reviews results and signs off each task; he isn't writing the code day to day. Write to him plainly, like a colleague, not in AI-assistant style.

Two-stage lumbar MRI grading: Stage 1 nnU-Net (trained on SPIDER) finds discs, Stage 2 EfficientNet-B4 grades crops. Baseline to beat is LumbarNet-25 (macro QWK 0.326). Full background, protocol rules and the Phase 1 task list are in `docs/handover_phase1.md`; the protocol itself is `docs/PAHS-LumbarAI_Protocol_v5.md`, the Phase 2 plan `docs/phase2_plan.md`. Read it before starting a new task.

**Protocol status at PAHS (23 Dec 2026):** the amendment (protocol v6) was submitted to PAHS-IRC on 23 December 2026 and is awaiting a decision. **Protocol v5 stays in force at PAHS until it is approved.**

Protocol v6 finalized by the PI on 23 December 2026. It is an amendment awaiting PAHS-IRC approval (registration no. 10620261372). v5 stays in force for PAHS patients and data until the IRC approves v6.

**Funding (PI, 23 Dec 2026):** the study is self-funded and no grant is being applied for. This supersedes the grant mentions in `docs/handover_phase1.md` and protocol v5, which are left as written.

**Two sessions from 23 Dec 2026:** one for the JIIM paper, one for the PAHS study. Each has its own section below; everything else applies to both. Detailed Phase 1 and Phase 2 history: `docs/history.md`.

**The GitHub repo is public.** Never commit the IRC approval letter, portal screenshots, signatures, PAHS data, or review sheets and other images.

## JIIM paper

Public-data paper for the Journal of Imaging Informatics in Medicine. RSNA LumbarDISC and SPIDER only, never PAHS data.

**Status (23 Dec 2026)**
- Phase 1, Phase 2, the RSNA hidden test and Objective 7 are complete and signed. Test macro QWK: LumbarNet-25 0.326, coordinate arm 0.569, nnU-Net arm 0.514; H1 and H2 supported. Reports: `docs/phase1_report.md`, `docs/phase2_report.md`, `docs/objective7_report.md`.
- Cropping vs localization analysis: plan `docs/cropping_analysis_plan.md`, signed 23 Dec, with a dated erratum and two findings below the signature. Exploratory, validation only, run after the test evaluation; the paper must say so. The main comparison is arm 3 − arm 1.
- Its Task 1 (inputs for arms 1, 2 and 3L) passed all 9 automatic checks: `kaggle-cropping-task1` v1, 73d263d. **The PI reviewed all 20 sheets and passed them (23 Dec 2026)** (`outputs/cropping_task1/review/sheets/`, local only).
- Amendment 1 (arm 1S: whole images at arm 3's slices), `docs/cropping_analysis_amendment1.md`, **signed by the PI (23 Dec 2026)**. Secondary and exploratory. "Cropping helps beyond added detail" is now decided by 3L − 1S; 3L − 1 is still reported.
- Arm 1S is built: `kaggle-cropping-1s` v1, 66c9b89, all 9 automatic checks passed (33,234 stacks, 0 differences from arm 3's slices). **The PI reviewed the 5 arm 1S sheets and passed them (23 Dec 2026)** (`outputs/cropping_1s/review/sheets/`, local only).
- Its Task 2 (smoke run) **PASSED** (23 Dec 2026): `kaggle-cropping-smoke` v1, 6e16280, T4 x2. Arm 3 seed 42 gave all six 16 Dec losses exactly (zero tolerance), and the Phase 2 smoke checks passed for arms 1, 1S, 2, 3L and 3. torch 2.11.0+cu130 and numpy 2.1.3 as on 16 Dec; timm 1.0.30 (not logged on 16 Dec). Local copy: `outputs/cropping_smoke/`. Version 2 (24 Dec, `original` pinning) gave the same results and recorded the image, `fc720c15…` (`outputs/cropping_smoke_v2/`).
- **Task 3 (training) approved by the PI (24 Dec 2026):** 12 runs, `scripts/cropping_train.py`, notebooks `kaggle-cropping-train-a` (arms 1 and 2) and `kaggle-cropping-train-b` (arms 3L and 1S). It stops before training on any other image, GPU, version or item count. **Failed runs:** the PI's rule of 24 Dec is below the signature in the plan. A model failure or poor score stands; a technical stop is reported and only the PI may approve a restart, with that run's validation scores not looked at before he decides; an arm with fewer than three finished runs is descriptive only.
- **Task 3 PASSED (25 Dec 2026):** all 12 runs finished at 57349d8 on image `fc720c15…`, none failed or resumed; each has 7,286 validation labels and no missing values. Record with file hashes: the end of `docs/cropping_analysis_plan.md`. Local copy (no checkpoints): `outputs/cropping_train/`.
- **Task 4 (comparison) done (25 Dec 2026), numbers accepted by the PI:** `scripts/compare_cropping.py` at df59a06, run once, no bug. Arm 3 − arm 1 (main) +0.177 macro QWK (0.140 to 0.210); share of the gain 87% (72% to 104%); 3 − 2 +0.105; 3L − 1S +0.116, so "cropping helps beyond added detail" can be claimed; arm 1 − LumbarNet-25 inconclusive (+0.026). The script was pushed only after the run, and the hashes of the seven reused prediction files were checked after it (all 19 files match). Tables: `outputs/cropping_compare/` (local only).
- **Task 5 report signed off by the PI (25 Dec 2026)**, as committed at 4947d26: `docs/cropping_analysis_report.md`. Its Severe sensitivity finding is an observation that was not planned, and supports no claim.

**Open tasks**
1. Hand segmentation of 10 validation studies for the localizer Dice. It waits for the Kaggle download block to end. The PI times one practice study from the training set first, then the 10 are drawn. Images and masks stay out of the repo.

**Next step:** the hand segmentation, once the download block ends (about 14:10 on 26 Dec 2026), starting with the PI's timed practice study.

## PAHS study

Prospective validation at PAHS. PAHS images are never uploaded to Kaggle, Colab or similar services (v6 Section 9.1).

**Status (23 Dec 2026)**
- PAHS-IRC approved the study (v5) on 22 December 2026, for the period to 30 September 2027. The v6 amendment is awaiting a decision. Until it is approved, v5 is in force and nothing new in v6 is used on PAHS patients or their data.
- No PAHS data has been collected or seen.
- Both protocol deviations were reported to the IRC with the amendment (`docs/protocol_deviations.md`).
- Intended grader: E2, with E1 as the main comparator (`docs/protocol_v6_decisions.md`). An intention, not an adoption.

**Mac feasibility check (protocol v6 intention)**

`docs/mac_feasibility.md`: 3-study test done and accepted (23 Dec 2026); rules for the 20-study MPS check committed before it is run. Start it only when the PI says the Mac has been restarted. Work folder `~/pahs-mac-feasibility` (own environment, outside the repo; never use the project `.venv` for it). Stage 2 on MPS: `scripts/predict_hidden_device.py`; the frozen scripts stay unchanged.

The 20-study check has not started: 518 of its 1,652 DICOM files are here, and the rest wait for the download block to end. Use `fetch_missing.py` in the work folder: one file at a time, stopping at the first 429 with no retry.

**Open tasks**
1. Record the IRC's decision on v6 when the PI reports it.
2. On or after Sat 26 Dec 2026, about 14:10: turn caffeinate on, download the missing files, and tell the PI when all 1,652 are here so the Mac can be restarted.
3. After the restart: caffeinate again, run the 20 studies and then the two larger scans, stop and report.
4. Still to plan with the PI (v6 Section 10.1): final sample size, retrospective pilot (80 to 150 studies), localizer test on 40 PAHS studies. The PI decides what may start under v5.

**Next step:** the download on 26 December, or the IRC's decision if it comes first.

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
- Test crops (all three sets, ±30 mm): output of notebook `drlochanshrestha/kaggle-phase1-test-crops` version 4, under `outputs/` (`seg_lumbardisc_test/`, `coord_crops_m30_test/`, `seg_crops_m30_test/`, `level_stacks_m30_test/`; same layouts as train/val). Attach only for the final end-of-phase evaluation
- Task 6 nnU-Net crop set (±30 mm, train/val): output of notebook `drlochanshrestha/kaggle-phase1-task6-crops` version 2, under `outputs/seg_crops_m30/` (same layout as Task 4, crop key `<output>__nnunet__m30`)
- SPIDER: `/kaggle/input/datasets/drlochanshrestha/spider-lumbar-spine-segmentation`, with volumes nested in `images/images/` and `masks/masks/` (447 + 447 .mha), plus `overview.csv` and `radiological_gradings.csv`
- Cropping analysis inputs, arms 1, 2 and 3L (±30 mm, train/val): output of notebook `drlochanshrestha/kaggle-cropping-task1` version 1, under `outputs/level_stacks_m30_cropping/` (Task 7 layout; sources `uncropped`, `naive`, `nnunet_lowres`; plus `naive_offsets.csv`)
- Cropping analysis input, arm 1S: output of notebook `drlochanshrestha/kaggle-cropping-1s` version 1, under `outputs/level_stacks_m30_cropping_1s/` (Task 7 layout; source `uncropped_nnslices`)

The notebook's clone cell must `%cd /kaggle/working` before deleting the repo folder.

If the Kaggle CLI is set up locally (`kaggle kernels push` / `kaggle kernels output`), use it to run notebooks and read outputs yourself, and don't ask the PI to paste results.

On this Mac there is no `kaggle` command. Use the API from the system Python: `python3 -W ignore`, `from kaggle.api.kaggle_api_extended import KaggleApi`.

**Download block:** Kaggle refuses competition file downloads for this account until about 14:10 on Sat 26 Dec 2026 (Nepal time). It affects both sessions. Don't work around it: no other account, no MIRA copy, no different studies.

Local check: `.venv/bin/python -m pytest -q` (synthetic data, no downloads; 300 passed, 1 skipped (nnunetv2 not installed) on 23 Dec 2026). `tests/reference_lumbarnet25.py` holds verbatim copies of the old LumbarNet-25 functions; don't edit them to make tests pass.

Local test environment (project `.venv`, gitignored), set up 20 Dec 2026:
```
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -r requirements-test-local.txt
.venv/bin/python -m pytest -q
```
`requirements-test-local.txt` is the exact `pip freeze` (Python 3.11.15, macOS arm64): torch==2.16.0, timm==1.0.32, numpy==2.4.6, pandas==3.1.2, scipy==1.17.1, scikit-learn==1.9.1, SimpleITK==2.6.0. Don't use the system `python3` (3.9): 7 tests fail there before any change, because scripts use `X | None` hints that need 3.10+. Kaggle runs 3.11+. This environment is for local tests only; Kaggle notebooks use the Kaggle image.

## Frozen files (never change)

| File | SHA-256 |
|---|---|
| `data/manifests/split_seed42.csv` | `496d2adc…` |
| `data/calibration/stage2_temperatures.json` | `e68166d8…` |
| `data/calibration/stage2_vit_temperatures.json` | `b17ec152…` |
| `data/calibration/lumbarnet25_temperature.json` | `0fab9c83…` |
| `data/final_eval/freeze.json` (signed 17 Dec) | `362c77fc…` |
| `data/objective7/freeze.json` (signed 21 Dec) | `2b5e0758…` |
| Task 6 `seg_crops_m30/offsets.csv` (Kaggle output) | `e30fc849…` |
| Cropping `naive_offsets.csv` (Kaggle output) | `536e00d3…` |

Also left as they are: the original calibration tables beside the temperatures (corrections go in new files), signed plans and reports (corrections go in dated notes below the signature), protocol v5 and v6, and `tests/reference_lumbarnet25.py`.

## RSNA hidden test (after Phase 2)

Plan `docs/rsna_hidden_test_plan.md`, **signed off by the PI (19 Dec 2026)**. It is run as a Kaggle late submission (Amendment 1) of the frozen nnU-Net arm: S1–S3 are seeds 42/43/44 with their frozen T (primary: the mean of the private scores), and S4 is the average (exploratory). Exactly four submissions; only error submissions may be refixed, and every attempt goes in the plan's submission log. Scoring notebook `notebooks/kaggle_hidden_test_submit.ipynb` (Kaggle `kaggle-hidden-test-submit`; set `SUBMIT`). It passed on the example study. Rehearsal and the rule (d) results are in the plan. Full private leaderboard: `data/leaderboard/private_full_2026-12-19_names_removed.csv` (names removed 25 Dec 2026). The MIRA secret has been deleted.

**Amendment 2** (Objective 7, `docs/objective7_plan.md`), **signed off by the PI (22 Dec 2026)**, as committed at c789661: two more exploratory late submissions on the nnU-Net arm, S5 = E2 (three ViT-S/16 seeds, frozen T, averaged) and S6 = E3 (three B4 + three ViT, averaged), S5 scored before S6 is sent. S5 vs S4 is the like-for-like architecture comparison; no single-ViT submissions. Notebook `notebooks/kaggle_hidden_test_submit_o7.ipynb` (Kaggle `kaggle-hidden-test-submit-o7`, package 2d9071b, timm 1.0.22, `original` image pinning, asserts image `fc720c15…`); one notebook version per submission, `SUBMIT` the only change. Rehearsal: rule (a) exact on GPU, rule (d) 22 / 22, runtime about 4.4 h with start-up; example-study test passed (v1). Its start-up (input searches over `train_images`) takes about 1 h. **Both scored, no errors (23 Dec 2026):** S5 private 0.525510 / public 0.435575; S6 private 0.538049 / public 0.453875 (S4 0.603319 / 0.515554). Report `docs/objective7_report.md` **signed off by the PI (23 Dec 2026). OBJECTIVE 7 COMPLETE.** Nothing adopted.

## Decisions in force

Word for word as recorded. Finished or superseded decisions are in `docs/history.md`.

- **Task 3 CIs (PI, 6 Dec 2026).** All point estimates reproduce the manuscript exactly. The manuscript CIs came from a different bootstrap run: the published LumbarNet-25 `evaluate.py` (seed 42) gives macro QWK 0.279–0.362 against the manuscript's 0.282–0.365, and our `bootstrap.py` matches `evaluate.py` exactly. The PI signed off on the point estimates; CI checks accept manuscript values ±0.01 (`CI_TOLERANCE`). He may correct the CIs in the PLOS ONE revision.
- **Two metric definitions confirmed by reproduction:** macro QWK "L2–L3 to L4–L5" means the 15 outputs at those three levels; Moderate-or-worse AUC uses P(Moderate) + P(Severe).
- **Dataset size:** the handover note says 2,697 patients (the full dataset); code uses the 1,975 studies in the competition train.csv.
- **Task 4 margin (PI, 6 Dec 2026).** No model is trained in Phase 1, so the margin is chosen on validation coverage and edge clipping plus the PI's review of the contact sheets: the smallest half-width that keeps disc, endplates and foramen in view at every level, L5–S1 included. It is locked before Stage 2. **Chosen: ±30 mm** (PI, 6 Dec 2026, after the validation sheets; `crops.chosen_margin_mm`). Final crop set: `make_coord_crops.py --final`.
- **Missing coordinates (PI, 6 Dec 2026).** 123 annotated labels in train and validation (104 / 19; 63 studies; 94 of them canal, mostly L1–L2 and L2–L3) have no point in `train_label_coordinates.csv`. Accepted as a known RSNA gap: no reference crop, listed in the crop manifest with status "no coordinate in RSNA file". Not filled by interpolation, since that would make the reference crops depend on a localizer. The Task 4 check fails if the count changes (`crops.expected_missing_coordinates`).
- **SPIDER has no S1 (PI, 7 Dec 2026).** Inspection of all 447 masks: vertebrae numbered from the bottom (1 = L5), disc 200+k below vertebra k (201 = L5–S1), canal 100, nothing labelled below the L5–S1 disc. Classes are L1–L5, discs L1–L2 to L5–S1, canal, plus "other vertebra" and "other disc" for T12 and above. L5–S1 boundary Dice is scored on the L5 side only. Deviation from the handover's "vertebrae L1–S1".
- **Boundary surface Dice (PI, 9 Dec 2026), replaces the band Dice as the fallback criterion.** The band Dice could not carry 0.85: on held-out SPIDER the reference shifted by one 0.6 mm pixel scored 0.79–0.82 (whole vertebra Dice 0.96), and SPIDER leaves an unlabelled ~1.3 mm gap between disc and vertebra in 474 of 779 pairs, so 122 of 435 levels could not be scored. New definition (`dice.boundary_surface_dice`): endplate surface = in-plane (S-I/A-P) boundary of the disc within 3 mm of its vertebrae, and of each vertebra within 3 mm of the disc; normalised surface Dice at 1 mm tolerance, distances within each sagittal slice; disc, above and below averaged; fallback if any level's mean < 0.85 (threshold unchanged). Tolerance proposed before the model was rescored. Ceiling test on held-out SPIDER: reference shifted 1 pixel S-I or A-P 1.00, disc boundary moved 1 mm 0.92–0.94, shifted 1 sagittal slice 0.84, shifted 2 pixels (1.25 mm) 0.35–0.51, disc grown 3 mm into the vertebrae 0.08–0.21, one-level label shift 0.00. Band Dice is still reported. Deviation from protocol v4's undefined "boundary Dice".
- **Field-of-view rule (PI, 9 Dec 2026).** A structure absent from the reference whose prediction touches the edge of the volume is not scored (`dice.fov_cut`). Set after seeing the result: SPIDER_035_t2 is a short-FOV T2 whose reference labels only L3–L5, so the model's correct L1/L2 scored 0. On held-out SPIDER it drops only 035_t2's L1, L2, L1–L2, L2–L3. Both numbers are reported: vertebrae 0.8997 as scored, 0.904 under the rule; discs 0.852 / 0.855. The checks use the rule.
- **Task 6 crop centre (PI, 9 Dec 2026): option A.** Centre = nnU-Net disc centroid + a fixed offset per output (condition × level) in the level's local L-R / A-P / S-I frame (S-I along the line joining the vertebrae above and below). Offsets = median of (RSNA coordinate − disc centroid) on the **train** partition only, then frozen and used unchanged on validation, test and PAHS; no patient's own coordinate places that patient's crop. Rejected: segmentation-only geometry rules (B), disc centroid for every condition (C; puts foraminal crops on the midline).
- **RSNA corner placeholders (PI, 9 Dec 2026).** 8 canal coordinates in train/val (5 / 3) sit at about pixel (5, 5), the only coordinate of their label. Treated as missing, like the 123: no reference crop (manifest status "placeholder coordinate in RSNA file"), left out of the Task 6 offsets and distances; the grade is kept, and the Task 6 nnU-Net crop is unaffected. Rule: x and y both ≤ 6 px (`coords_crops.PLACEHOLDER_PX`), fixed before test crops are cut. The Task 4 check fails if the count changes (`crops.expected_placeholder_coordinates`).
- **Level shifts (PI, 9 Dec 2026).** No correction or relabelling of nnU-Net levels from RSNA labels (that would let the reference into the localizer, against option A). Studies with ≥4 levels shifted (63 train, 10 val in the first Task 6 run) are reviewed on the level-shift sheets, classified by the PI (transitional vertebra / nnU-Net error / RSNA labelling error), and flagged in the Stage 2 analysis so QWK is reported with and without them.
- **Task 7 design (PI, 9 Dec 2026).** (1) Stage 2 input = one bundle per study × disc level, shared by all five conditions: midline sag T2, left and right parasagittal sag T1, level-matched axial T2. (2) Sagittal stacks = 5 adjacent slices, cut with the Task 4/6 code at ±30 mm (so they are the canal / foramen crops). (3) Axial: the block most parallel to the disc with a slice near the level centre; 5 slices from that block only, edge slice repeated; no block within reach → "no axial coverage", axial branch masked. (4) Parasagittal centres = Task 6 foramen centres (nnU-Net) or the RSNA foramen coordinate (reference). Both pathways built; the reference never borrows from the localizer.
- **Axial reach (PI, 9 Dec 2026).** `slices.axial_max_mm` = 6 mm: no axial block with a slice this close to the level centre → "no axial coverage". Chosen over 3 mm after the first Task 7 run (median chosen-slice distance 1.1 mm; 3 mm would have dropped 0.5–1.5% more nnU-Net axial stacks per level).
- **Phase 2 plan (PI, 15 Dec 2026).** `docs/phase2_plan.md`, following protocol v5 (`docs/PAHS-LumbarAI_Protocol_v5.md`) Section 5 steps 4–7. (1) Section 8 decision rules (ordinal loss ≥ 0.04, boundary-level QWK, coordinate-vs-nnU-Net gap) applied on **validation** seed means with the paired bootstrap; test touched once, at the end (Task 6), with frozen choices. (2) Training: three EfficientNet-B4 encoders (ImageNet, 5 slices as channels), AdamW 3e-4 cosine, batch 32, ≤ 60 epochs, early stopping on validation macro QWK (patience 10). (3) Miscounted / level-shift train studies stay in the nnU-Net arm's training; results with and without them. (4) ViT/ensembles and the cropping-vs-localization analysis deferred until after the test evaluation.
- **Stage 2 loss (PI, 16 Dec 2026): dwce.** Task 4 on validation (reference bundles, 3 seeds per arm): neither CORN (−0.005, CI −0.025 to +0.015) nor CORAL (+0.010, −0.007 to +0.028) meets the Section 8 rule, so the distance-weighted cross-entropy is kept for Task 5 (nnU-Net arm) and the final evaluation. ce_ord (+0.010, −0.011 to +0.030) is reported as exploratory only. CORN, CORAL and ce_ord are reported as tested.
- **Calibration before test (PI, 17 Dec 2026).** Stage 2 probabilities are overconfident on validation (dwce, 3 seeds per arm): mean top probability 0.89–0.96 against accuracy 0.77–0.81; RSNA weighted log loss per seed 0.90 / 1.13 / 1.26 (coords) and 0.84 / 1.12 / 0.76 (nnU-Net), against 1.12 for a constant class-frequency guess. A single temperature fitted on the same validation brings each seed to about 0.51–0.56 (optimistic, fitted and scored on the same data). Likely cause: early stopping on QWK keeps sharpening probabilities after log loss worsens. Decision, fixed before test:
  1. Post-hoc temperature scaling, one scalar T per trained model (arm × seed): logits / T, T > 0, fitted by minimising the unweighted multiclass log loss over all validation labels of that model. Argmax is unchanged, so QWK and every pre-registered Section 8 decision are unaffected.
  2. Validation calibration results are reported cross-fitted: validation studies split into two halves (study level, seed 42); T fitted on one half and scored on the other, both ways. The T used on test is fitted on all of validation, logged (`calibration.json`, with each model's commit and checkpoint), and frozen before test is read.
  3. Primary analyses (QWK, AUC, the Severe thresholds at 0.90 validation sensitivity) stay on the raw probabilities, as pre-registered. Calibration (protocol objective 10) is reported raw and temperature-scaled: RSNA weighted log loss, unweighted log loss, Brier, reliability table for P(Severe) (`metrics.calibration_table`).
  4. Exploratory, labelled as such: the 3-seed probability average, raw and temperature-scaled (validation raw: coords 0.68, nnU-Net 0.60). Leaderboard scores (top three ≈ 0.39 private) are cited for context only: different test data (RSNA hidden test, labels repeated until two annotators agreed), not comparable in value.
- **Boundary-adjacent levels (PI, 17 Dec 2026).** For Section 8 "segmentation boundary errors": L1–L2 and L5–S1 together, against L2–L3, L3–L4 and L4–L5. L5–S1 is always reported separately beside the pair (and L1–L2 too), against the same three levels; only the pair carries the rule. Defined after the per-level validation QWK had been seen; the rule triggers under either reading (pair 0.090, L5–S1 alone 0.110). Applied to the nnU-Net arm's point estimate, CI reported (`scripts/compare_localizer.py`). **Protocol deviation (PI, 17 Dec 2026): nnU-Net is kept; no switch to a SPINEPS-style segmenter at this point.** Reason: the coordinate arm, with no segmentation, drops 0.060 at the same levels, and the extra nnU-Net drop (0.029, CI −0.029 to +0.080) is not clearly different from zero. Full record in `docs/protocol_deviations.md`; the paper must state that the rule triggered and was not followed.
- **Cervical T2 in train study 3637444890 (PI, 17 Dec 2026).** Sagittal T2 series 3892989905 is cervical and is the study's only sag T2 the localizer used. nnU-Net arm: its 4 midline stacks (L1–L2 to L4–L5) are cervical, L5–S1 midline and all axial stacks are missing; the T1 foramen stacks are on the lumbar spine. Reference arm: unaffected (RSNA put the canal points on the lumbar T1 3951475160, so its midline stacks are T1). Screen of 1,678 train/val studies: no other study has nnU-Net T2 and T1 centres > 50 mm apart (this one 420 mm). Nothing changed in the data or crops.
- **Hidden-test reproduction (PI, 19 Dec 2026).** nnU-Net inference on the GPU is not reproducible run to run (masks differ by a few voxels, centroids by up to ~0.1 mm, cuDNN deterministic mode doesn't help), so "reproduce the 296 test predictions exactly" cannot hold. Stage 2 alone reproduces exactly from the Phase 1 test bundles. Rule (d), hidden vs frozen within 1.5× frozen vs itself, failed only on the largest single-stack centre shift (0.247 mm vs a limit of 0.212); all count measures were within the frozen code's own variation. **Accepted by the PI after seeing the result**, and reported as such. Details in `docs/rsna_hidden_test_plan.md`. The scoring notebook must not attach any `seg_lumbardisc_hidden` output, because segmentation would resume from it.
- **RSNA metric erratum (PI, 20 Dec 2026).** `metrics.rsna_weighted_log_loss` weighted each study in "any severe spinal" 4 if Severe else 1. The official Kaggle metric uses the largest sample weight among the study's canal labels (4 / 2 / 1), so studies whose worst canal grade is Moderate count 2. Fixed (and in `post_test_extras.py`); ours now equals the official code on validation (13 / 14 exactly, the 14th within 3e-5 from clipping). Every reported RSNA log loss was recomputed from saved predictions into `outputs/erratum_2026-12-20/`; corrected tables are new files beside the originals (suffix `_erratum_2026-12-20`, e.g. `data/calibration/calibration_report_erratum_2026-12-20.csv`). **Frozen files untouched** (same SHA-256 before and after): `stage2_temperatures.json`, `freeze.json`, `lumbarnet25_temperature.json`, the original calibration tables. Rerun confirms temperatures (to 7e-11), QWK, AUC, H1 / H2, gap, boundary and the Task 4 / Task 5 Section 8 results unchanged. Corrected test RSNA log loss raw 1.228 / 1.014 vs LumbarNet-25 0.717, scaled 0.545 / 0.570 vs 0.713 (coords −0.168, CI −0.198 to −0.136); validation raw 0.78–1.29 → cross-fitted 0.51–0.56. The RSNA log loss figures elsewhere in this file are the pre-erratum values. Dated erratum with old and new side by side at the end of `docs/phase2_report.md`; Kaggle hidden-test scores unaffected (scored by Kaggle's own code).
- **Intended PAHS grader (PI, 23 Dec 2026, before S6 was submitted or scored).** The PI intends to propose E2 (three ViT seeds averaged, frozen T) as the PAHS grader in protocol v6, with the single B4 as a pre-specified comparator, whatever S6 scores, subject to a feasibility check on PAHS hardware. **Comparator changed the same day (PI, also before S6 was submitted):** the main comparator is E1 (three B4 seeds averaged), with the single-B4 seed mean beside it, replacing "the single B4". Per-output Severe thresholds at 0.90 sensitivity are not proposed for PAHS (PI, 23 Dec). An intention, not an adoption: the signed Objective 7 plan is unchanged. Record: `docs/protocol_v6_decisions.md`.
- **Confirmed as built (PI, 17 Dec 2026), before test:** the 3° angle tie between axial blocks (`slices.angle_tie_deg`), the bundle → encoder mapping, and missing stacks passed as zero features with a flag.
