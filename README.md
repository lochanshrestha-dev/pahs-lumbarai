# PAHS-LumbarAI

Two-stage, segmentation-guided deep learning for ordinal grading of lumbar spine degeneration on MRI. PI: Dr. Lochan Shrestha, Patan Academy of Health Sciences (PAHS), Nepal.

Stage 1 finds each disc with a 3D nnU-Net trained on SPIDER. Stage 2 grades crops around it with one EfficientNet-B4 encoder per sequence. The single-stage baseline is LumbarNet-25 ([code](https://github.com/lochanshrestha-dev/lumbar-spine-grad-cam-classification)).

Everything reported here uses public data only (RSNA LumbarDISC and SPIDER). No PAHS patient data has been used, and none is in this repository. **For research only, not for diagnosis or patient care.**

## Status

| Part | State | Report |
|---|---|---|
| Phase 1: split, baseline check, localizer, crops, manual QC | complete, 15 Dec 2026 | [Phase 1 report](docs/phase1_report.md) |
| Phase 2: Stage 2 training, calibration, test evaluation | complete, signed 18 Dec 2026 | [Phase 2 report](docs/phase2_report.md) |
| RSNA hidden test (Kaggle late submissions) | complete, all six scored by 23 Dec 2026 | [Plan and results](docs/rsna_hidden_test_plan.md), [Objective 7 report](docs/objective7_report.md) |
| Vision transformer and ensemble benchmark (Objective 7) | complete, signed 23 Dec 2026 | [Objective 7 report](docs/objective7_report.md) |
| Cropping vs localization analysis | complete, signed 25 Dec 2026 | [Cropping report](docs/cropping_analysis_report.md) |
| Prospective validation at PAHS | no data collected yet | [Protocol v5](docs/PAHS-LumbarAI_Protocol_v5.md) |

## Main results

Macro QWK is the mean of 25 per-output quadratic weighted kappas (five conditions × five levels, three grades). Intervals are 95%, from a patient-level bootstrap.

### Test set: 296 studies, used once with frozen choices

From the [Phase 2 report](docs/phase2_report.md). The reference pathway crops at the RSNA coordinates. The automatic pathway crops at the discs nnU-Net finds. Both are means of three seeds, at the highest-probability grade.

| | LumbarNet-25 | Reference pathway (primary) | Automatic pathway |
|---|---|---|---|
| Macro QWK | 0.326 | **0.569** (0.524 to 0.598) | 0.514 (0.472 to 0.543) |
| Macro AUC, Severe | 0.821 | 0.909 | 0.896 |
| Pooled Severe sensitivity / specificity | 0.653 / 0.862 | 0.597 / 0.956 | 0.576 / 0.948 |
| L4–L5 canal false-positive rate, Severe | 0.394 | **0.109** | 0.096 |
| L4–L5 canal sensitivity, Severe | 0.905 | 0.762 | 0.841 |

- **Both hypotheses were supported:** higher macro QWK, and a lower L4–L5 canal false-positive rate.
- **Fewer Severe cases are caught at the highest-probability grade.** At thresholds frozen on validation, L4–L5 canal sensitivity is 0.881 / 0.881 / 0.944 (LumbarNet-25 / reference / automatic), and the false-positive rate 0.354 / 0.173 / 0.194.
- **Automatic localization costs 0.056 QWK** against the reference pathway. This is above the protocol's 0.05 limit, so there is no deployment recommendation.
- **One decision rule was met and not followed** (the boundary-level rule). See [protocol deviations](docs/protocol_deviations.md).

### Localizer

From the [Phase 1 report](docs/phase1_report.md).
- **Dice on 87 held-out SPIDER volumes:** vertebrae 0.904, discs 0.855 (0.900 and 0.852 without the field-of-view rule, which was set after seeing the result).
- **Blinded manual QC on LumbarDISC:** 5.8% of automatic image stacks failed, against 2.3% of reference stacks.

### RSNA hidden test: 444 private studies

From the [Objective 7 report](docs/objective7_report.md). The score is the RSNA weighted log loss from Kaggle's own code, and lower is better. All models use the automatic pathway.

| Submission | Private score |
|---|---|
| Single EfficientNet-B4, mean ± SD of three seeds (**primary**) | 0.6533 ± 0.0092 |
| Three EfficientNet-B4 averaged (exploratory) | 0.6033 |
| Three ViT-S/16 averaged (exploratory) | 0.5255 |
| All six averaged (exploratory) | 0.5380 |
| Top three teams in the 2024 challenge | 0.389 / 0.390 / 0.391 |

Kaggle returns only a score, so no intervals are possible.

### Vision transformer benchmark: validation only, exploratory

From the [Objective 7 report](docs/objective7_report.md). On the same automatic crops, ViT-S/16 scored a macro QWK of 0.536 against 0.477 for EfficientNet-B4 (+0.059, 0.034 to 0.082). The two arms differ in learning rate as well as encoder, so the gain belongs to both together. Nothing was adopted.

### Cropping vs localization: validation only, exploratory

From the [cropping report](docs/cropping_analysis_report.md). Planned and run after the test evaluation.
- **Cropping at the patient's own disc against the whole image:** +0.177 macro QWK (0.140 to 0.210). This combines the crop, finer detail and slice choice.
- **Share of the gain over LumbarNet-25:** 87% (72% to 104%) is associated with the localized-crop input.
- **Patient's own disc against a crop at an average position:** +0.105 (0.070 to 0.140).

## Running it

Training and evaluation run on free Kaggle GPUs and CPUs, launched from `notebooks/`. Each notebook lists its inputs at the top. The scripts print PASS or a failure for each check, and stop with an error if one fails.

To run the tests locally (synthetic data, no downloads; Python 3.11):

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-test-local.txt
.venv/bin/python -m pytest -q
```

`requirements-test-local.txt` is an exact freeze from macOS on Apple silicon. Elsewhere, use `requirements.txt` and `requirements-stage2.txt`, plus `requirements-nnunet.txt` for Stage 1.

## Rules the code enforces

These come from protocol v5. The fixed values are in `src/pahs_lumbarai/constants.py`. If the data seem to disagree with one, stop and ask; don't edit the constant.

- **Three grades only:** 0 Normal/Mild, 1 Moderate, 2 Severe. Unannotated outputs are -1. `labels.py` refuses a file with any other grade.
- **The split is fixed:** `data/manifests/split_seed42.csv`, 1,383 / 296 / 296 studies, the same as LumbarNet-25. It is never rebuilt or edited.
- **The test set is guarded:** `split.studies(manifest, "test")` raises an error unless `allow_test=True` is passed. Predicting on or scoring the test set also needs the PI's signed `data/final_eval/freeze.json`.
- **Slices are ordered by physical position,** never by InstanceNumber (`dicom_io.py`).
- **The bootstrap resamples patients** and is paired across arms. Arms are compared on seed means.
- **Runs are logged** in a `run_info.json` with config, seed, git commit and split hash.

## Notes on the numbers

- **Dataset size.** The full LumbarDISC release has 2,697 patients. The public competition `train.csv` has 1,975 studies, and the split comes from those.
- **LumbarNet-25 intervals.** Every point estimate in its manuscript reproduces exactly. The intervals differ slightly (macro QWK 0.279–0.362 here, 0.282–0.365 in the manuscript), because the manuscript's came from a different bootstrap run. Details are in the [Phase 1 report](docs/phase1_report.md).

## Layout

```
configs/              phase1.yaml, the settings for every phase
data/
  manifests/          the fixed split
  calibration/        frozen temperatures and calibration tables
  final_eval/         signed choices for the test evaluation
  objective7/         signed choices for the ViT benchmark
  leaderboard/        saved 2024 challenge leaderboards
docs/                 protocols, signed plans and reports, deviations, history
notebooks/            Kaggle launchers
outputs/              not in git, except jiim_reporting/ (tables for the paper)
scripts/              command-line steps
src/pahs_lumbarai/
  constants.py        fixed facts and baseline numbers
  config.py           settings and run logging
  paths.py            finds the data on Kaggle
  parallel.py         process pool
  labels.py           train.csv to 25 outputs
  split.py            fixed split, leakage check, test-set guard
  dicom_io.py         series by description, slices by position
  coords_crops.py     crops at the RSNA coordinates
  seg_crops.py        crops at the nnU-Net discs
  slices.py           image stacks for each disc level
  cropping.py         inputs for the cropping analysis
  qc.py, qc_page.py   sheets and pages for manual review
  nnunet/             Stage 1: SPIDER conversion, trainer, Dice
  stage2_*.py         Stage 2: data, model, losses, training
  metrics.py          QWK, AUC, log loss, Severe thresholds
  bootstrap.py        patient-level paired bootstrap
  calibration.py      temperature scaling
  final_eval.py       test evaluation
  hidden.py           RSNA hidden-test submissions
tests/                unit tests, with the original LumbarNet-25 functions as reference
```

## Model weights

No model weights are in this repository, and none will be shared. The localizer can be retrained from this code and SPIDER, and the grading models from this code and LumbarDISC.

## Licence

**Licence to be confirmed.**

The datasets are not part of this repository, and each has its own terms:
- **RSNA LumbarDISC:** the [RSNA MIRA Dataset Research Use Agreement](https://www.rsna.org/mira-license) and the [Kaggle competition rules](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/rules).
- **SPIDER:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study used version 4, from [Zenodo](https://zenodo.org/records/10159290). The authors ask users to cite the dataset and its [paper](https://www.nature.com/articles/s41597-024-03090-w).
