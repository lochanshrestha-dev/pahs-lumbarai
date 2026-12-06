#!/usr/bin/env python3
"""Task 2: labels and seed-42 split, checked against LumbarNet-25.

    python scripts/make_split.py --config configs/phase1.yaml

Writes the split manifest (study_id, partition) to the configured path and to
out_dir/split/. Checks:
  * sizes 1,383 / 296 / 296 and no patient in two partitions
  * Severe labels per partition 2,146 / 438 / 505; 7,285 annotated test labels
  * pooled class weights 0.43 / 2.08 / 5.32
  * if the baseline's saved predictions are attached, its study IDs are
    exactly our test partition (the direct "same split" check)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import EXPECTED_CLASS_WEIGHTS  # noqa: E402
from pahs_lumbarai.labels import class_weights, label_summary, load_labels  # noqa: E402
from pahs_lumbarai.split import check_split, make_split, save_manifest, studies  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc = cfg["split"]

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found; run scripts/smoke_test.py first")
    labels = load_labels(root / "train.csv")
    print(f"Labels: {label_summary(labels)}")

    manifest = make_split(labels.study_id, sc["val_frac"], sc["test_frac"], sc["seed"])
    checks = check_split(manifest, labels)

    train = labels[labels.study_id.isin(studies(manifest, "train"))]
    w = class_weights(train)
    checks.append(("Class weights 0.43 / 2.08 / 5.32",
                   bool(np.allclose(np.round(w, 2), EXPECTED_CLASS_WEIGHTS)),
                   f"got {np.round(w, 4).tolist()}"))

    bp = paths.find_baseline_predictions(cfg["paths"].get("baseline_predictions"))
    if bp is not None:
        base_ids = set(pd.read_csv(bp, usecols=["study_id"]).study_id.astype(int))
        ours = set(studies(manifest, "test", allow_test=True))   # ID comparison only
        checks.append(("Test IDs identical to baseline test_set_predictions.csv",
                       base_ids == ours,
                       f"baseline {len(base_ids)}, ours {len(ours)}, "
                       f"only-baseline {len(base_ids - ours)}, only-ours {len(ours - base_ids)}"))
    else:
        checks.append(("Test IDs identical to baseline predictions", False,
                       "baseline test_set_predictions.csv not attached; cannot compare IDs"))

    repo_manifest = save_manifest(manifest, ROOT / sc["manifest"])
    out = Path(cfg["paths"]["out_dir"]) / "split"
    save_manifest(manifest, out / Path(sc["manifest"]).name)

    print("\n" + "=" * 60 + "\nTASK 2 CHECKS\n" + "=" * 60)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}" + (f"  ({detail})" if detail else ""))
    passed = all(ok for _, ok, _ in checks)
    log_run(out, cfg, seed=sc["seed"], manifest_path=repo_manifest,
            extra={"checks": [dict(name=n, passed=o, detail=d) for n, o, d in checks]})
    print(f"\nManifest: {repo_manifest}  (commit this file)")
    print(f"TASK 2 {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
