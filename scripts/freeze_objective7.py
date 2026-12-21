#!/usr/bin/env python3
"""Objective 7 Task 4: write data/objective7/freeze.json for the PI's signature. CPU, validation only.

    python scripts/freeze_objective7.py --pass1 DIR --pass2 DIR [--b4-runs-dir DIR ...] \
        [--out data/objective7/freeze.json]
    python scripts/freeze_objective7.py --sign "NAME" --date YYYY-MM-DD

--pass1 / --pass2: the two predict_stage2.py --arch vit outputs (out_dir/final/<out-sub>/),
one folder per ViT run, each with predictions.csv + run_info.json.

Records (plan, Task 4): the six checkpoint hashes (three EfficientNet-B4 nnU-Net seeds from
the signed data/final_eval/freeze.json, three ViT seeds from the regenerated predictions),
both temperature files' SHA-256, each model's frozen T and reference validation predictions
hash, the ensembles E1-E3, and the commit. The ViT reference predictions are the regenerated
ones (PI, 21 Dec 2026).

Stops, writing nothing, unless:
  - the second inference pass is identical to the first for every ViT run (difference 0);
  - each ViT T was fitted on that run's pass-1 predictions.csv, from the same checkpoint;
  - the B4 checkpoint, predictions hash and T agree between freeze.json and
    stage2_temperatures.json (and, with --b4-runs-dir, the val_predictions.csv on disk);
  - every model covers the same validation labels.
The file is written unsigned and never overwritten once signed. --sign adds the sign-off
and changes nothing else.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from compare_predictions import identical  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config  # noqa: E402
from pahs_lumbarai.final_eval import load_freeze  # noqa: E402
from pahs_lumbarai.metrics import validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

SEEDS = (42, 43, 44)
B4 = [f"nnunet_dwce_s{s}" for s in SEEDS]
VIT = [f"nnunet_vit_dwce_s{s}" for s in SEEDS]
ENSEMBLES = {
    "E1": dict(members=B4, weight=1 / 3, note="the three frozen EfficientNet-B4 nnU-Net seeds = hidden-test S4"),
    "E2": dict(members=VIT, weight=1 / 3, note="the three ViT seeds"),
    "E3": dict(members=B4 + VIT, weight=1 / 6, note="all six"),
}
ENSEMBLE_RULE = ("equal-weight average of temperature-scaled probabilities (calibration.average_probs), "
                 "each member with its own frozen T; no weight tuned on anything")


def label_set(df):
    return set(zip(df.study_id, df.condition_level, df.true_label))


def git_state():
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True).stdout.strip())
    except OSError:
        head, dirty = None, None
    return head, dirty


def build(pass1, pass2, vit_t_path, b4_t_path, b4_freeze_path, b4_runs_dir, split_sha, val_studies):
    """(payload, checks). payload is None if a check failed."""
    checks = []
    vt, bt, bf = (json.loads(Path(p).read_text()) for p in (vit_t_path, b4_t_path, b4_freeze_path))
    checks.append(("B4 freeze.json is the signed Phase 2 file", bool(bf.get("signed_off")), str(bf.get("signed_off"))))
    checks.append(("Split hash matches in all three files",
                   vt.get("split_sha256") == bt.get("split_sha256") == bf.get("split_sha256") == split_sha, ""))
    models, rows = {}, None
    for n in B4:
        f, t = bf["models"].get(n), bt["models"].get(n)
        ok = f is not None and t is not None and f["val_predictions_sha256"] == t["val_predictions_sha256"] and f["T"] == t["T"]
        detail = ""
        if ok and b4_runs_dir:
            vp = Path(b4_runs_dir) / n / "val_predictions.csv"
            ok = vp.is_file() and file_sha256(vp) == f["val_predictions_sha256"]
            if ok:
                df = validate_long(pd.read_csv(vp))
                rows = rows or label_set(df)
                ok = label_set(df) == rows
            detail = f"{vp} hash and labels"
        checks.append((f"{n}: checkpoint, predictions hash and T agree", ok, detail))
        if f is not None and t is not None:
            models[n] = dict(arch="b4", seed=f["seed"], checkpoint_sha256=f["checkpoint_sha256"],
                             val_predictions_sha256=f["val_predictions_sha256"], T=t["T"],
                             temperatures="data/calibration/stage2_temperatures.json",
                             commit=f["commit"], best_epoch=f["best_epoch"],
                             reference="training-time val_predictions.csv (frozen in Phase 2)")
    for n in VIT:
        p1, p2 = Path(pass1) / n, Path(pass2) / n
        if not ((p1 / "predictions.csv").is_file() and (p2 / "predictions.csv").is_file()):
            checks.append((f"{n}: both inference passes present", False, f"{p1}, {p2}"))
            continue
        i1, i2 = (json.loads((p / "run_info.json").read_text()) for p in (p1, p2))
        a, b = pd.read_csv(p1 / "predictions.csv"), pd.read_csv(p2 / "predictions.csv")
        same, detail = identical(a, b)
        h1 = file_sha256(p1 / "predictions.csv")
        checks.append((f"{n}: second inference pass identical to the first",
                       same and h1 == file_sha256(p2 / "predictions.csv") and i1["checkpoint_sha256"] == i2["checkpoint_sha256"],
                       detail))
        t = vt["models"].get(n, {})
        checks.append((f"{n}: T fitted on the pass-1 predictions from this checkpoint",
                       t.get("val_predictions_sha256") == h1 == i1.get("predictions_sha256")
                       and t.get("checkpoint_sha256") == i1["checkpoint_sha256"], f"T = {t.get('T')}"))
        df = validate_long(a)
        rows = rows or label_set(df)
        checks.append((f"{n}: validation studies only, same labels as the other models",
                       set(df.study_id) <= val_studies and label_set(df) == rows, f"{len(df)} labels"))
        models[n] = dict(arch="vit", seed=t.get("seed"), checkpoint_sha256=i1["checkpoint_sha256"],
                         val_predictions_sha256=h1, T=t.get("T"),
                         temperatures="data/calibration/stage2_vit_temperatures.json",
                         commit=t.get("commit"), best_epoch=t.get("best_epoch"),
                         training_val_predictions_sha256=t.get("training_val_predictions_sha256"),
                         predict_commit=i1.get("git", {}).get("commit"),
                         reference="predictions regenerated by predict_stage2.py from best.pt (PI, 21 Dec 2026)")
    if not all(c[1] for c in checks):
        return None, checks
    head, dirty = git_state()
    payload = dict(
        signed_off=None,
        plan="docs/objective7_plan.md (signed 20 Dec 2026)",
        written_at_commit=head, working_tree_dirty=dirty,
        split_sha256=split_sha, n_validation_labels=len(rows),
        temperature_files={"data/calibration/stage2_temperatures.json": file_sha256(Path(b4_t_path)),
                           "data/calibration/stage2_vit_temperatures.json": file_sha256(Path(vit_t_path))},
        b4_freeze={"data/final_eval/freeze.json": file_sha256(Path(b4_freeze_path))},
        models=models, ensembles=ENSEMBLES, ensemble_rule=ENSEMBLE_RULE,
        test_split="never read by any Objective 7 model; hidden test only after Amendment 2 is signed")
    return payload, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--pass1")
    ap.add_argument("--pass2")
    ap.add_argument("--vit-temperatures", default=str(ROOT / "data/calibration/stage2_vit_temperatures.json"))
    ap.add_argument("--b4-temperatures", default=str(ROOT / "data/calibration/stage2_temperatures.json"))
    ap.add_argument("--b4-freeze", default=str(ROOT / "data/final_eval/freeze.json"))
    ap.add_argument("--b4-runs-dir", default=None, help="folder holding <run>/val_predictions.csv of the B4 seeds")
    ap.add_argument("--out", default=str(ROOT / "data/objective7/freeze.json"))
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
    if not (args.pass1 and args.pass2):
        ap.error("--pass1 and --pass2 are required")
    if out.is_file() and load_freeze(out).get("signed_off"):
        sys.exit(f"{out} is signed off; it is not overwritten")
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    manifest_path = ROOT / cfg["split"]["manifest"]
    payload, checks = build(args.pass1, args.pass2, args.vit_temperatures, args.b4_temperatures, args.b4_freeze,
                            args.b4_runs_dir, file_sha256(manifest_path), set(studies(load_manifest(manifest_path), "val")))
    print("=" * 70 + "\nOBJECTIVE 7 TASK 4 FREEZE CHECKS\n" + "=" * 70)
    for name, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""))
    if payload is None:
        print("\nFREEZE NOT WRITTEN")
        sys.exit(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n{len(payload['models'])} models frozen in {out} (unsigned), SHA-256 {file_sha256(out)[:12]}…")


if __name__ == "__main__":
    main()
