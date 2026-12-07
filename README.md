# PAHS-LumbarAI

Two-stage, segmentation-guided deep learning for ordinal grading of lumbar spine degeneration on MRI, with a preliminary prospective external validation at Patan Academy of Health Sciences. PI: Dr. Lochan Shrestha.

Stage 1 finds each disc with a 3D nnU-Net trained on SPIDER. Stage 2 grades a crop around it with one EfficientNet-B4 encoder per sequence. The single-stage baseline it has to beat is LumbarNet-25 ([code](https://github.com/lochanshrestha-dev/lumbar-spine-grad-cam-classification)), at macro QWK 0.326 on the 296-patient test set.

This repo is at **Phase 1**: public data only (RSNA LumbarDISC and SPIDER), no PAHS patient data.

## Status

| Task | What | State |
|---|---|---|
| 1 | Repo, environment, Kaggle smoke test | passed on Kaggle, 6 Dec 2026 |
| 2 | Labels and seed-42 split | passed; test IDs identical to LumbarNet-25 |
| 3 | Metrics and paired bootstrap, checked on the baseline | signed off on exact point estimates (see below) |
| 4 | Coordinate reference crops | passed on Kaggle, 6 Dec 2026 (±30 mm) |
| 5 | SPIDER to nnU-Net v2, training | code ready; Kaggle run pending |
| 6 | nnU-Net on LumbarDISC, centroid crops | not started |
| 7 | Slice selection | not started |
| 8 | Manual QC and Phase 1 report | not started |

## Running it

On Kaggle, open `notebooks/kaggle_phase1_tasks1-3.ipynb`, attach the inputs it lists, and run top to bottom. Each script prints PASS or MISMATCH per check and exits non-zero if anything fails.

Locally:

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest -q                       # synthetic data, no downloads
python scripts/smoke_test.py   --config configs/phase1.yaml
python scripts/make_split.py   --config configs/phase1.yaml
python scripts/eval_baseline.py --config configs/phase1.yaml
```

## Rules the code enforces

These come from protocol v5 and live in `src/pahs_lumbarai/constants.py`. If the data seem to disagree with one, stop and ask; don't edit the constant.

- Three grades only (0 Normal/Mild, 1 Moderate, 2 Severe), unannotated outputs are -1. `labels.py` refuses a file with any other grade string.
- The split is rebuilt exactly as LumbarNet-25 did it: `study_id.unique()` in train.csv order, `np.random.default_rng(42).permutation`, test first, then validation. Sorting the IDs first gives a different split, and a test checks for that.
- `split.studies(manifest, "test")` raises unless you pass `allow_test=True`. Only `scripts/eval_baseline.py` does, and later only the end-of-phase evaluation should.
- Slices are ordered by position along the slice normal, never by InstanceNumber (`dicom_io.py`).
- Bootstrap is by patient and paired across arms. An arm can carry several seeds and is scored on the seed mean.
- Every script writes `run_info.json` with config, seed, git commit and manifest SHA-256.

## A note on numbers

The handover note gives LumbarDISC as 2,697 patients. That's the full dataset; the public competition `train.csv` has 1,975 studies, and that's the base the 1,383 / 296 / 296 split comes from. The code checks for 1,975.

## Task 3 and the manuscript CIs

Every point estimate in the manuscript reproduces exactly from the saved predictions: macro QWK 0.3255, Severe AUC 0.8211 over 23 outputs, L4-L5 canal FPR 39.4%, and the full pooled confusion matrix.

The confidence intervals don't, quite. The published LumbarNet-25 `evaluate.py` (seed 42) gives macro QWK 0.279-0.362, where the manuscript says 0.282-0.365, and this repo's bootstrap gives the same numbers as `evaluate.py` to the last digit. So the manuscript CIs came from a different bootstrap run. The PI signed Task 3 off on the point estimates, and the CI checks accept the manuscript values within 0.01. Both sets are in `constants.py`.

## Layout

```
configs/         one YAML per experiment
data/manifests/  split and crop manifests (committed)
src/pahs_lumbarai/
  constants.py   fixed facts and baseline numbers
  labels.py      train.csv -> 25 outputs
  split.py       seed-42 split, leakage check, test-set guard
  metrics.py     QWK, AUC, FPR, PR-AUC, confusion, log loss, Brier, Severe thresholds
  bootstrap.py   patient-level paired bootstrap
  dicom_io.py    series by description, slices by position
  paths.py       finds data on Kaggle
  config.py      YAML + run logging
  coords_crops.py, seg_crops.py, slices.py, qc.py, nnunet/   Tasks 4-8
scripts/         thin CLI entry points
tests/           incl. verbatim LumbarNet-25 functions as the reference
notebooks/       Kaggle launchers, no logic
```
