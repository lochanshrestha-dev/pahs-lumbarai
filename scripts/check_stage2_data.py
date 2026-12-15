#!/usr/bin/env python3
"""Phase 2 Task 1 check: Stage 2 items from the Task 7 bundles (CPU).

    python scripts/check_stage2_data.py --config configs/phase1.yaml

Inputs: LumbarDISC (train.csv) and the Task 7 output (level_stacks_m30/:
bundle_manifest.csv, stacks/). Train and validation only.

Checks:
  * both pathways give one item per train/val study x level
  * every item loads: [4, 5, 128, 128] in [0, 1], presence flags = the manifest's crop keys
  * labels match train.csv, read independently, for 100 random items per pathway
  * every annotated train/val label is in an item
  * the test partition is refused without allow_test
  * the 5 studies with right-foramen crops but no grade (Task 4 note) come out as -1
  * augmented items stay in [0, 1] and missing stacks stay zero
Also reports items with no stack, and loading speed with augmentation (4 workers).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import CONDITIONS, IGNORE_INDEX, LABEL_COLS, LABEL_MAP  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.slices import STACKS  # noqa: E402
from pahs_lumbarai.split import TestSetAccessError, load_manifest  # noqa: E402
from pahs_lumbarai.stage2_data import BundleDataset, build_items  # noqa: E402

PARTS, SOURCES = ("train", "val"), ("coords", "nnunet")


def find_task7(cfg) -> Path:
    local = Path(cfg["paths"]["out_dir"]) / "level_stacks_m30"
    if (local / "bundle_manifest.csv").is_file():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")), "level_stacks_m30")
            if (h / "bundle_manifest.csv").is_file()]
    if not hits:
        sys.exit("Task 7 output not found: attach kaggle-phase1-task7 (v2)")
    return hits[0]


def load_all(args):
    ds, idx = args
    bad = []
    for i in idx:
        try:
            d = ds[i]
            r = ds.items.iloc[i]
            want = np.array([isinstance(r[f"key_{s}"], str) for s in STACKS])
            if d["x"].shape != (4, 5, 128, 128) or d["x"].min() < 0 or d["x"].max() > 1 \
                    or not np.array_equal(d["present"], want) or (d["x"][~want] != 0).any():
                bad.append((i, "shape, range or presence"))
        except Exception as e:  # noqa: BLE001
            bad.append((i, f"{type(e).__name__}: {e}"))
    return bad


def collate(batch):
    import torch
    return {k: torch.as_tensor(np.stack([d[k] for d in batch])) for k in ("x", "present", "level", "y")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    manifest_path = ROOT / cfg["split"]["manifest"]
    manifest = load_manifest(manifest_path)
    labels = load_labels(root / "train.csv")
    t7 = find_task7(cfg)
    bundles = pd.read_csv(t7 / "bundle_manifest.csv")
    print(f"Task 7 bundles: {t7}")
    out = Path(cfg["paths"]["out_dir"]) / "stage2_data_check"
    out.mkdir(parents=True, exist_ok=True)

    checks, items = [], {}
    for p in PARTS:
        for s in SOURCES:
            it = build_items(bundles, labels, manifest, p, s)
            it.to_csv(out / f"items_{p}_{s}.csv", index=False)
            items[(p, s)] = it
    n_exp = {p: len(manifest[manifest.partition == p]) * 5 for p in PARTS}
    checks.append(("One item per train/val study x level, both pathways",
                   all(len(items[(p, s)]) == n_exp[p] for p in PARTS for s in SOURCES),
                   ", ".join(f"{p}/{s} {len(items[(p, s)])}" for p in PARTS for s in SOURCES)))

    # every item loads
    from multiprocessing import Pool
    bad_all, t0 = {}, time.time()
    for (p, s), it in items.items():
        ds = BundleDataset(it, s, t7 / "stacks")
        chunks = np.array_split(np.arange(len(ds)), args.workers * 8)
        with Pool(args.workers) as pool:
            bad = [b for r in pool.map(load_all, [(ds, c) for c in chunks]) for b in r]
        bad_all[(p, s)] = bad
        print(f"  {p}/{s}: {len(ds)} items loaded, {len(bad)} bad")
    nbad = sum(len(v) for v in bad_all.values())
    checks.append(("Every item loads: [4, 5, 128, 128] in [0, 1], presence = manifest keys",
                   nbad == 0, f"{nbad} bad; {time.time() - t0:.0f} s"))

    # labels against train.csv, read independently
    raw = pd.read_csv(root / "train.csv").set_index("study_id")
    rng = np.random.default_rng(42)
    mism = 0
    for (p, s), it in items.items():
        for i in rng.choice(len(it), min(50, len(it)), replace=False):
            r = it.iloc[i]
            for c in CONDITIONS:
                v = raw.loc[r.study_id, f"{c}_{r.level}"]
                want = IGNORE_INDEX if pd.isna(v) else LABEL_MAP[v]
                mism += int(r[f"y_{c}"] != want)
    checks.append(("Labels match train.csv (read independently), 100 random items per pathway",
                   mism == 0, f"{mism} mismatches of {4 * 50 * 5}"))

    # every annotated label is in an item
    for s in SOURCES:
        got = sum(int((items[(p, s)][[f"y_{c}" for c in CONDITIONS]] != IGNORE_INDEX).to_numpy().sum())
                  for p in PARTS)
        ids = manifest[manifest.partition.isin(PARTS)].study_id
        want = int((labels[labels.study_id.isin(ids)][LABEL_COLS] != IGNORE_INDEX).to_numpy().sum())
        checks.append((f"Every annotated train/val label is in an item ({s})", got == want,
                       f"{got} / {want}"))

    try:
        build_items(bundles, labels, manifest, "test", "coords")
        refused = False
    except TestSetAccessError:
        refused = True
    checks.append(("Test partition refused without allow_test", refused, ""))

    # right-foramen crops without a grade (Task 4: 5 studies, 4 train / 1 val)
    gl = {}
    for p in PARTS:
        it = items[(p, "coords")]
        m = it.key_sag_t1_right.notna() & (it.y_right_neural_foraminal_narrowing == IGNORE_INDEX)
        per = it[m].groupby("study_id").size()
        gl[p] = sorted(per[per == 5].index.tolist())
    checks.append(("Right-foramen crops without a grade come out as -1 (5 studies: 4 train / 1 val)",
                   len(gl["train"]) == 4 and len(gl["val"]) == 1, f"train {gl['train']}, val {gl['val']}"))

    # augmentation on real items, and loading speed
    import torch
    it = items[("train", "coords")]
    ds = BundleDataset(it, "coords", t7 / "stacks", train=True, seed=42)
    sample = [ds[i] for i in rng.choice(len(ds), min(200, len(ds)), replace=False)]
    aug_ok = all(d["x"].min() >= 0 and d["x"].max() <= 1 and (d["x"][~d["present"]] == 0).all()
                 for d in sample)
    checks.append(("Augmented items in [0, 1]; missing stacks stay zero", aug_ok, "200 items"))
    dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, num_workers=args.workers,
                                     collate_fn=collate)
    t0, n = time.time(), 0
    for k, b in enumerate(dl):
        n += len(b["y"])
        if k == 40:
            break
    speed = n / (time.time() - t0)

    pd.set_option("display.width", 200)
    for p in PARTS:
        for s in SOURCES:
            it = items[(p, s)]
            print(f"\n{p}/{s}: stacks present per item {it.n_present.value_counts().sort_index().to_dict()}; "
                  f"items with every grade missing {int((it[[f'y_{c}' for c in CONDITIONS]] == -1).all(axis=1).sum())}")
    print(f"\nLoading with augmentation, {args.workers} workers: {speed:.0f} items/s "
          f"(~{len(items[('train', 'coords')]) / speed / 60:.1f} min per train epoch for data alone)")

    print("\n" + "=" * 70 + "\nPHASE 2 TASK 1 CHECKS\n" + "=" * 70)
    for name, ok, d in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}" + (f"  ({d})" if d else ""))
    passed = all(ok for _, ok, _ in checks)
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"task7_dir": str(t7), "items_per_s": speed,
                   "checks": [dict(name=n, passed=bool(o), detail=d) for n, o, d in checks]})
    print(f"\nPHASE 2 TASK 1 {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
