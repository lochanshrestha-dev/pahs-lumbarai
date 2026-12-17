#!/usr/bin/env python3
"""Phase 2 Task 6: write the frozen choices for the test evaluation, from validation only.

    python scripts/freeze_final.py --pred-dir out_dir/final/val --runs-dir DIR [DIR ...] \
        --baseline-val val_set_predictions.csv [--out data/final_eval/freeze.json]

Records, per model: checkpoint and val_predictions.csv SHA-256, the frozen temperature
(data/calibration/stage2_temperatures.json; stops if it was fitted on another file), and
one Severe threshold per output (0.90 validation sensitivity, raw probabilities, protocol
6.1). LumbarNet-25's thresholds come from its own validation predictions (its published
evaluate.py --split val). If those are not available, --no-baseline-thresholds REASON
records that the threshold analysis then covers the two-stage arms only.

The file is written unsigned. After the PI has read it, --sign "NAME" --date YYYY-MM-DD
adds the sign-off to the existing file and changes nothing else.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from compare_losses import find_run  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config  # noqa: E402
from pahs_lumbarai.constants import (BOOTSTRAP_HEADLINE, BOOTSTRAP_PER_OUTPUT, BOOTSTRAP_SEED,  # noqa: E402
                                     SEVERE_TARGET_SENSITIVITY, THRESHOLDS)
from pahs_lumbarai.final_eval import ARMS, MIN_SEVERE_RESTRICTED, load_freeze, run_name  # noqa: E402
from pahs_lumbarai.metrics import tune_severe_thresholds, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

RULES = {
    "primary": "macro QWK over 25 outputs at argmax, raw probabilities, seed means, against LumbarNet-25",
    "co_primary": "L4-L5 canal false-positive rate at argmax; macro Severe AUC",
    "primary_arm": "coords (PI, 17 Dec 2026); the nnU-Net arm is reported beside it",
    "H1": "macro QWK higher than LumbarNet-25, paired 95% CI excluding zero",
    "H2": "L4-L5 canal FPR lower than LumbarNet-25, paired 95% CI excluding zero",
    "ablations": "LumbarNet-25 T2 + T1 and T2-only, argmax only; files identified by "
                 "SHA-256 in docs/task6_frozen_choices.md",
    "localization_gap": "nnU-Net minus coordinates macro QWK; a drop above 0.05 is a headline limitation",
    "boundary": "L1-L2 and L5-S1 against L2-L3 to L4-L5, nnU-Net arm; reported on test, "
                "nnU-Net kept (docs/protocol_deviations.md)",
    "calibration": "raw and temperature-scaled; seed average is exploratory",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--loss", default="dwce")
    ap.add_argument("--pred-dir")
    ap.add_argument("--runs-dir", nargs="+")
    ap.add_argument("--temperatures", default=str(ROOT / "data/calibration/stage2_temperatures.json"))
    ap.add_argument("--baseline-val")
    ap.add_argument("--no-baseline-thresholds", metavar="REASON")
    ap.add_argument("--out", default=str(ROOT / "data/final_eval/freeze.json"))
    ap.add_argument("--sign")
    ap.add_argument("--date")
    args = ap.parse_args()
    out = Path(args.out)
    if args.sign:
        if not args.date:
            ap.error("--sign needs --date")
        fz = load_freeze(out)
        if fz.get("signed_off"):
            sys.exit(f"already signed off: {fz['signed_off']}")
        fz["signed_off"] = dict(by=args.sign, date=args.date)
        out.write_text(json.dumps(fz, indent=2))
        print(f"signed off by {args.sign}, {args.date}")
        return
    if not (args.pred_dir and args.runs_dir):
        ap.error("--pred-dir and --runs-dir are required")
    if bool(args.baseline_val) == bool(args.no_baseline_thresholds):
        ap.error("give exactly one of --baseline-val and --no-baseline-thresholds")
    if out.is_file() and load_freeze(out).get("signed_off"):
        sys.exit(f"{out} is signed off; it is not overwritten")
    cfg = load_config(args.config)
    manifest_path = ROOT / cfg["split"]["manifest"]
    sha = file_sha256(manifest_path)
    va = set(studies(load_manifest(manifest_path), "val"))
    tj = json.loads(Path(args.temperatures).read_text())
    if tj["split_sha256"] != sha:
        sys.exit("temperatures were fitted on another split")
    models, rows = {}, None
    for arm in ARMS:
        for seed in cfg["stage2"]["seeds"]:
            n = run_name(arm, args.loss, int(seed))
            h, _ = find_run(args.runs_dir, n)
            info_f = Path(args.pred_dir) / n / "run_info.json"
            if h is None or not info_f.is_file():
                sys.exit(f"{n}: training run or rehearsal output not found")
            info = json.loads(info_f.read_text())
            vp_sha = file_sha256(h / "val_predictions.csv")
            t = tj["models"][n]
            if info["partition"] != "val" or not vp_sha == t["val_predictions_sha256"] == info["val_predictions_sha256"]:
                sys.exit(f"{n}: rehearsal, temperature and training run do not share one val_predictions.csv")
            df = validate_long(pd.read_csv(h / "val_predictions.csv"))
            if not set(df.study_id) <= va:
                sys.exit(f"{n}: predictions outside validation")
            k = set(zip(df.study_id, df.condition_level, df.true_label))
            rows = rows or k
            if k != rows:
                sys.exit(f"{n}: different validation labels")
            models[n] = dict(arm=arm, seed=int(seed), checkpoint_sha256=info["checkpoint_sha256"],
                             val_predictions_sha256=vp_sha, commit=t["commit"], best_epoch=t["best_epoch"],
                             T=t["T"], severe_thresholds=tune_severe_thresholds(df))
    base = dict(severe_thresholds=None, reason=args.no_baseline_thresholds)
    if args.baseline_val:
        b = validate_long(pd.read_csv(args.baseline_val))
        if set(zip(b.study_id, b.condition_level, b.true_label)) != rows:
            sys.exit("baseline validation predictions do not cover the same validation labels")
        base = dict(severe_thresholds=tune_severe_thresholds(b), val_predictions_sha256=file_sha256(args.baseline_val))
    fz = dict(signed_off=None, split_sha256=sha, loss=args.loss, rules=RULES, decision_thresholds=THRESHOLDS,
              severe_target_sensitivity=SEVERE_TARGET_SENSITIVITY, min_severe_restricted=MIN_SEVERE_RESTRICTED,
              bootstrap=dict(headline=BOOTSTRAP_HEADLINE, per_output=BOOTSTRAP_PER_OUTPUT, seed=BOOTSTRAP_SEED),
              models=models, baseline=base)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fz, indent=2))
    n_none = sum(v is None for m in models.values() for v in m["severe_thresholds"].values())
    print(f"{len(models)} models frozen in {out} (unsigned); {n_none} model-outputs without a threshold "
          f"(no Severe case in validation, stay on argmax); baseline thresholds: "
          f"{'yes' if base['severe_thresholds'] else 'no, ' + str(base['reason'])}")


if __name__ == "__main__":
    main()
