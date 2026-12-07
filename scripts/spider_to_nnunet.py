#!/usr/bin/env python3
"""Task 5, step 1 (CPU): SPIDER -> nnU-Net v2 raw dataset, folds, preprocessing.

    python scripts/spider_to_nnunet.py --config configs/phase1.yaml
    python scripts/spider_to_nnunet.py --no-preprocess     # conversion and checks only

Every SPIDER volume is reoriented to LPS, its mask relabelled to the target
classes in pahs_lumbarai.nnunet.spider (L1-L5, L1-L2..L5-S1, canal, other
vertebra, other disc) and written as .nii.gz:

    <work>/nnUNet_raw/Dataset501_SPIDER/imagesTr, labelsTr   SPIDER "training" subset
    <work>/nnUNet_raw/Dataset501_SPIDER/imagesTs, labelsTs   SPIDER "validation" subset,
                                                             held out, never trained on

splits_final.json holds 5 folds over the training patients, grouped by patient
(seed 42). Then nnUNetv2_plan_and_preprocess runs for 3d_fullres with
--verify_dataset_integrity, and the splits are copied next to the plans.

Outputs in out_dir/task5_prep/: conversion.csv (one row per volume),
plans_summary.json, run_info.json.

Checks:
  * volume, patient and subset counts match the inspected upload
  * no patient in both SPIDER subsets; folds patient-disjoint and covering every
    training patient; no held-out patient in any fold
  * every mask value is a known SPIDER label (else the conversion stops)
  * every volume has L3-L5, discs L3-L4 to L5-S1 and the canal (seen in all 447)
  * every written volume has its axes in LPS order (small oblique tilt kept)
  * nnU-Net's dataset integrity check and preprocessing succeed
"""
import argparse
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.nnunet import run, spider  # noqa: E402


def _convert(job):
    case, img_dir, msk_dir, out_img, out_lbl = job
    try:
        return spider.convert_case(case, img_dir, msk_dir, Path(out_img), Path(out_lbl))
    except Exception as e:  # noqa: BLE001
        return {"case_id": case.case_id, "spider_name": case.name, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--no-preprocess", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    nc = cfg["nnunet"]
    ds = run.dataset_name(nc["dataset_id"])
    env = run.set_env(Path(nc["work_dir"]))
    raw = Path(env["nnUNet_raw"]) / ds
    out = Path(cfg["paths"]["out_dir"]) / "task5_prep"
    out.mkdir(parents=True, exist_ok=True)
    nproc = int(nc.get("num_processes", 4))

    root = paths.find_spider(cfg["paths"].get("spider"))
    if root is None:
        sys.exit("SPIDER not found: attach drlochanshrestha/spider-lumbar-spine-segmentation")
    img_dir, msk_dir = paths.spider_dirs(root)
    cases = spider.list_cases(root / "overview.csv", img_dir, msk_dir)
    held = nc.get("held_out_subset", "validation")
    print(f"SPIDER: {root}\n  {len(cases)} volumes, {len({c.patient for c in cases})} patients; "
          f"held out: SPIDER '{held}' subset")

    if raw.exists():
        shutil.rmtree(raw)
    jobs = []
    for c in cases:
        tr = c.subset != held
        jobs.append((c, img_dir, msk_dir,
                     raw / ("imagesTr" if tr else "imagesTs") / f"{c.case_id}_0000.nii.gz",
                     raw / ("labelsTr" if tr else "labelsTs") / f"{c.case_id}.nii.gz"))
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x
    with Pool(nproc) as pool:
        rows = list(tqdm(pool.imap_unordered(_convert, jobs), total=len(jobs),
                         desc="convert", mininterval=10))
    conv = pd.DataFrame(rows).sort_values("case_id")
    conv.to_csv(out / "conversion.csv", index=False)
    errors = conv[conv.get("error").notna()] if "error" in conv else conv.iloc[:0]
    ok = conv.drop(errors.index)

    train_cases = [c for c in cases if c.subset != held]
    held_cases = [c for c in cases if c.subset == held]
    spider.write_json(spider.dataset_json(len(train_cases)), raw / "dataset.json")
    splits = spider.nnunet_splits(cases, int(nc.get("n_folds", 5)), int(nc.get("split_seed", 42)))
    spider.write_json(splits, raw / "splits_final.json")

    # ---- checks ----
    checks = []
    exp = nc.get("expected", {})
    got = {"volumes": len(cases), "patients": len({c.patient for c in cases}),
           "training": len(train_cases), held: len(held_cases)}
    checks.append(("Volumes, patients and subsets match the inspected upload",
                   all(got.get(k) == v for k, v in exp.items()), str(got)))
    checks.append(("Every volume converted", len(errors) == 0,
                   f"{len(ok)} / {len(conv)}" + (f"; first error: {errors.error.iloc[0]}"
                                                 if len(errors) else "")))
    pat_of = {c.case_id: c.patient for c in cases}
    fold_pats = [{pat_of[i] for i in f["val"]} for f in splits]
    disjoint = all(not (a & b) for i, a in enumerate(fold_pats) for b in fold_pats[i + 1:])
    cover = set().union(*fold_pats) == {c.patient for c in train_cases}
    no_held = not (set().union(*fold_pats) & {c.patient for c in held_cases})
    no_leak = all(not ({pat_of[i] for i in f["train"]} & {pat_of[i] for i in f["val"]}) for f in splits)
    checks.append(("Folds patient-disjoint, cover all training patients, no held-out patient",
                   disjoint and cover and no_held and no_leak,
                   f"{len(splits)} folds, val patients {[len(p) for p in fold_pats]}"))
    if len(ok):
        need = ["has_L3", "has_L4", "has_L5", "has_L3-L4", "has_L4-L5", "has_L5-S1", "has_canal"]
        lacking = ok[~ok[need].astype(bool).all(axis=1)]
        checks.append(("Every volume has L3-L5, discs L3-L4 to L5-S1 and the canal",
                       lacking.empty, f"{len(lacking)} lacking: {lacking.case_id.tolist()[:5]}"))
        checks.append(("Every written volume in LPS axis order (oblique tilt kept)",
                       bool(ok.written_lps.astype(bool).all()),
                       f"{int(ok.reoriented.sum())} reoriented; {int((ok.max_tilt_deg > 0.01).sum())}"
                       f" oblique, max tilt {ok.max_tilt_deg.max():.1f} deg"))
        bad_order = ok[~ok.level_order_ok.astype(bool)]
        print(f"\nLevel order (centroids bottom to top, L5-S1 .. L1): "
              f"{len(ok) - len(bad_order)} / {len(ok)} in order"
              + (f"; out of order: {bad_order.case_id.tolist()}" if len(bad_order) else ""))
        print("\nVolumes per sequence and subset:")
        print(ok.groupby(["sequence", "subset"]).size().unstack(fill_value=0).to_string())
        print("\nVolumes containing each class:")
        for t, name in spider.TARGET_LABELS.items():
            if t:
                print(f"  {t:2d} {name:15s} {int(ok[f'has_{name}'].astype(bool).sum()):4d}")

    plans_summary = {}
    if not args.no_preprocess and not errors.size:
        cmd = ["nnUNetv2_plan_and_preprocess", "-d", str(nc["dataset_id"]), "-c",
               nc.get("configuration", "3d_fullres"), "-np", str(nproc),
               "--verify_dataset_integrity"]
        print("\n$ " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, env=os.environ.copy()).returncode
        pre = Path(env["nnUNet_preprocessed"]) / ds
        if rc == 0:
            shutil.copyfile(raw / "splits_final.json", pre / "splits_final.json")
            import json
            plans = json.loads((pre / "nnUNetPlans.json").read_text())
            c3 = plans["configurations"][nc.get("configuration", "3d_fullres")]
            plans_summary = {"transpose_forward": plans["transpose_forward"],
                             "spacing": c3.get("spacing"), "patch_size": c3.get("patch_size"),
                             "batch_size": c3.get("batch_size"),
                             "median_image_size_in_voxels": c3.get("median_image_size_in_voxels")}
            spider.write_json(plans_summary, out / "plans_summary.json")
            print(f"\nPlans: {plans_summary}")
        checks.append(("nnU-Net integrity check and 3d_fullres preprocessing",
                       rc == 0 and (pre / "splits_final.json").is_file(), f"exit code {rc}"))

    print("\n" + "=" * 70 + "\nTASK 5 PREP CHECKS\n" + "=" * 70)
    for name, good, detail in checks:
        print(f"  [{'PASS' if good else 'MISMATCH'}] {name}" + (f"  ({detail})" if detail else ""))
    passed = all(g for _, g, _ in checks)
    log_run(out, cfg, seed=int(nc.get("split_seed", 42)),
            extra={"dataset": ds, "work_dir": nc["work_dir"], "held_out_subset": held,
                   "no_preprocess": args.no_preprocess, "plans": plans_summary,
                   "label_map": spider.TARGET_LABELS,
                   "checks": [dict(name=n, passed=bool(g), detail=d) for n, g, d in checks]})
    print(f"\nTASK 5 PREP {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
