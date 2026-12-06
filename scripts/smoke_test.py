#!/usr/bin/env python3
"""Task 1 check: every module imports and the LumbarDISC files are found.

    python scripts/smoke_test.py --config configs/phase1.yaml

Exit code 0 only if both pass. SPIDER and the baseline predictions are
reported but don't fail the smoke test (they're needed in Tasks 3 and 5).
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

import pahs_lumbarai  # noqa: E402
from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import N_STUDIES_TRAIN_CSV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ok = True

    print("Imports")
    for m in pahs_lumbarai.MODULES:
        try:
            importlib.import_module(f"pahs_lumbarai.{m}")
            print(f"  [PASS] {m}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  [FAIL] {m}: {e!r}")

    print("\nLumbarDISC")
    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    st = paths.lumbardisc_status(root)
    if not st["found"]:
        ok = False
        print("  [FAIL] not found. Attach the competition data: Add Input -> Competitions -> "
              "'RSNA 2024 Lumbar Spine Degenerative Classification'")
    else:
        print(f"  root: {st['root']}")
        for k, v in st.items():
            if k in ("found", "root"):
                continue
            ok &= bool(v)
            print(f"  [{'PASS' if v else 'FAIL'}] {k}")
        if st.get("train.csv"):
            n = pd.read_csv(root / "train.csv", usecols=["study_id"]).study_id.nunique()
            good = n == N_STUDIES_TRAIN_CSV
            ok &= good
            print(f"  [{'PASS' if good else 'FAIL'}] train.csv has {n} studies "
                  f"(expected {N_STUDIES_TRAIN_CSV})")

    print("\nOther inputs (reported only)")
    sp = paths.find_spider(cfg["paths"].get("spider"))
    print(f"  SPIDER: {sp or 'not found (set paths.spider in the config)'}")
    if sp:
        img_dir, mask_dir = paths.spider_dirs(sp)
        n_img, n_mask = len(list(img_dir.glob("*.mha"))), len(list(mask_dir.glob("*.mha")))
        print(f"    images: {n_img} in {img_dir}")
        print(f"    masks:  {n_mask} in {mask_dir}")
        if n_img != n_mask:
            print("    note: image and mask counts differ")
    bp = paths.find_baseline_predictions(cfg["paths"].get("baseline_predictions"))
    print(f"  Baseline predictions: {bp or 'not found (attach Kaggle model lumbarnet-25 v2)'}")
    try:
        import torch
        print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    except ImportError:
        print("  torch not installed")

    out = Path(cfg["paths"]["out_dir"]) / "smoke_test"
    log_run(out, cfg, extra={"smoke_test_passed": ok, "lumbardisc": st,
                             "spider": str(sp) if sp else None,
                             "baseline_predictions": str(bp) if bp else None})
    print(f"\nSMOKE TEST {'PASSED' if ok else 'FAILED'}   (run_info in {out})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
