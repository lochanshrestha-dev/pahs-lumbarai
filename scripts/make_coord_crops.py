#!/usr/bin/env python3
"""Task 4: coordinate-based reference crops, margin sweep on validation.

    python scripts/make_coord_crops.py --config configs/phase1.yaml
    python scripts/make_coord_crops.py --limit 20      # quick look, 20 studies per partition
    python scripts/make_coord_crops.py --final         # crop set at the locked margin
    python scripts/make_coord_crops.py --test          # test crops (end of Phase 1 only)

Train and validation only, unless --test. --test (after the PI's QC sign-off,
14 Dec 2026) cuts the test crops once, at the locked margin, with the same code,
into out_dir/coord_crops_m<margin>_test/. It reads only test coordinates and
series: no labels (every output without a usable coordinate is listed instead
of every annotated one), no coverage or clipping summaries, no sheets; the
checks are structural.

For every coordinate in train and validation, and every margin in the config,
the crop geometry is computed (coverage, edge clipping). Pixels are cut and
saved only for the partitions in crops.save_pixels_for (validation by default,
for the margin review); once the margin is locked the crop set is rebuilt at
that margin alone.

With --final, only the locked crops.chosen_margin_mm is cut, and pixels are saved
for train and validation, in out_dir/coord_crops_m<margin>/ (same layout).

Outputs in out_dir/coord_crops/:
  crop_manifest.csv     one row per coordinate x margin
  coverage_by_level.csv partition x condition x level x margin
  margin_summary.csv    partition x level x margin, all conditions pooled
  placeholder_coordinates.csv  RSNA corner points (x, y <= 6 px) treated as missing
  missing_coordinates.csv  annotated labels with no usable coordinate row (also in the
                        manifest, status "no coordinate in RSNA file", no crop)
  errors.csv            coordinates that could not be cropped, with the reason
  crops/<study>/<series>.npz   uint8 [2*neighbours+1, out_px, out_px] per crop
  sheets/*.png          contact sheets for the PI's review
  run_info.json

Checks:
  * only train and validation studies were touched
  * annotated labels without a coordinate match the known RSNA gap (123 in train
    and validation; accepted without a crop, PI 6 Dec 2026) and are listed
  * every coordinate, and so every annotated label that has one, has a crop at
    every margin
  * every L5-S1 point lies inside the image and its crop, at every margin
    (the LumbarNet-25 20%-80% row crop is reported alongside for comparison)
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import CONDITIONS, LABEL_COLS, LEVELS  # noqa: E402
from pahs_lumbarai.coords_crops import (MANIFEST_COLS, annotated_shapes, annotated_targets,  # noqa: E402
                                        coverage_table, load_coordinates, process_series)
from pahs_lumbarai.dicom_io import load_descriptions, load_series, normalise  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.qc import context_sheet, crop_sheet  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

PARTITIONS = ("train", "val")       # never test in Task 4
NO_COORD = "no coordinate in RSNA file"
PLACEHOLDER = "placeholder coordinate in RSNA file"
INT_COLS = ["study_id", "series_id", "coord_id", "instance_number", "slice_index",
            "n_slices_series", "rows", "cols", "out_px", "neighbours", "slices_clipped"]


def _worker(job):
    return process_series(*job)


def run_crops(images_root, coords, pixel_studies, margins, out_px, neighbours, crop_dir,
              workers):
    jobs = []
    for (st, se), g in coords.groupby(["study_id", "series_id"], sort=True):
        jobs.append((str(images_root), int(st), int(se), g, margins, out_px, neighbours,
                     str(crop_dir) if int(st) in pixel_studies else None))
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **k):
            return x
    rows = []
    if workers > 1:
        with Pool(workers) as pool:
            for r in tqdm(pool.imap_unordered(_worker, jobs, chunksize=4), total=len(jobs),
                          desc="series", mininterval=10):
                rows.extend(r)
    else:
        for j in tqdm(jobs, desc="series", mininterval=10):
            rows.extend(_worker(j))
    df = pd.DataFrame(rows)
    for c in MANIFEST_COLS:
        if c not in df.columns:
            df[c] = None
    return df[MANIFEST_COLS].sort_values(["study_id", "output", "coord_id", "margin_mm"])


def load_crop(crop_dir, row, cache={}):  # noqa: B006  (small per-run cache)
    if not isinstance(row.crop_file, str):
        return None
    f = Path(crop_dir) / row.crop_file
    if f not in cache:
        cache.clear()
        cache[f] = np.load(f)
    a = cache[f][row.crop_key]
    return a[a.shape[0] // 2]


def make_sheets(man, crop_dir, sheet_dir, images_root, margins, review_ids, n_worst):
    made = []
    ok = man[(man.status == "ok") & man.crop_file.notna()]
    first = ok.sort_values("coord_id").drop_duplicates(["study_id", "output", "margin_mm"])
    idx = first.set_index(["study_id", "output", "margin_mm"])
    lv_names = [lv.replace("_", "-").upper() for lv in LEVELS]

    # 1. one sheet per margin x condition: rows = review studies, cols = levels
    for m in margins:
        for c in CONDITIONS:
            grid = []
            for s in review_ids:
                grid.append([load_crop(crop_dir, idx.loc[(s, f"{c}_{lv}", m)])
                             if (s, f"{c}_{lv}", m) in idx.index else None for lv in LEVELS])
            made.append(crop_sheet(grid, [str(s) for s in review_ids], lv_names,
                                   sheet_dir / f"crops_{c}_m{int(m)}.png",
                                   f"{c.replace('_', ' ')}, +/-{m:g} mm (validation)"))

    # 2. L5-S1 crops with the most edge clipping at the largest margin, all margins side by side
    big = max(margins)
    l5 = first[(first.level == "l5_s1") & (first.margin_mm == big)]
    worst = l5.sort_values("clip_frac", ascending=False).head(n_worst)
    grid, labels = [], []
    for r in worst.itertuples():
        grid.append([load_crop(crop_dir, idx.loc[(r.study_id, r.output, m)])
                     if (r.study_id, r.output, m) in idx.index else None for m in margins])
        labels.append(f"{r.study_id}\n{r.condition.split('_')[0]} {100 * r.clip_frac:.0f}%")
    if grid:
        made.append(crop_sheet(grid, labels, [f"+/-{m:g} mm" for m in margins],
                               sheet_dir / "l5s1_most_clipped.png",
                               f"L5-S1, most edge clipping at +/-{big:g} mm (row label: clip %)",
                               cell_in=2.0))

    # 3. context: the whole annotated slice with every margin's square
    allc = man[man.status == "ok"].drop_duplicates("coord_id")
    for name, conds in [("canal_sag_t2", ["spinal_canal_stenosis"]),
                        ("left_foramen_sag_t1", ["left_neural_foraminal_narrowing"]),
                        ("subarticular_ax_t2_l4l5", ["left_subarticular_stenosis",
                                                     "right_subarticular_stenosis"])]:
        panels = []
        for s in review_ids:
            sub = allc[(allc.study_id == s) & allc.condition.isin(conds)]
            if name.endswith("l4l5"):
                sub = sub[sub.level == "l4_l5"]
            if sub.empty:
                continue
            # the slice holding the most points (for sagittal, usually all five levels)
            key = sub.groupby(["series_id", "slice_index"]).size().idxmax()
            on_slice = sub[(sub.series_id == key[0]) & (sub.slice_index == key[1])]
            try:
                shp = annotated_shapes(images_root, s, key[0], on_slice.head(1)).iloc[0]
                ser = load_series(images_root, s, key[0], keep_shape=shp)
            except Exception as e:  # noqa: BLE001
                print(f"  context sheet: skip {s}/{key[0]}: {e}")
                continue
            img = normalise(ser.volume)[int(key[1])]
            pts = [(r.x, r.y, r.level.replace("_", "-").upper())
                   for r in sub.itertuples() if r.series_id == key[0]]
            panels.append(dict(image=img, label=f"{int(s)} / {int(key[0])}", spacing=ser.pixel_spacing,
                               points=pts))
        if panels:
            made.append(context_sheet(panels, margins, sheet_dir / f"context_{name}.png",
                                      f"{name.replace('_', ' ')}: crop squares per margin "
                                      f"(validation)"))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N studies per partition only (quick look; checks will fail)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--final", action="store_true",
                    help="crop set at the locked crops.chosen_margin_mm only, pixels for "
                         "train and validation")
    ap.add_argument("--test", action="store_true",
                    help="test crops at the locked margin (end of Phase 1, after the PI's QC "
                         "sign-off); implies --final; no labels, summaries or sheets")
    args = ap.parse_args()
    if args.test:
        if args.limit:
            sys.exit("--test runs on the whole test partition, without --limit")
        args.final = True
    parts = ("test",) if args.test else PARTITIONS
    cfg = load_config(args.config)
    cc = cfg["crops"]
    margins = [float(m) for m in cc["margins_mm"]]
    save_for = list(cc.get("save_pixels_for", ["val"]))
    out_name = "coord_crops"
    if args.final:
        chosen = cc.get("chosen_margin_mm")
        if chosen is None:
            sys.exit("--final needs crops.chosen_margin_mm (set after the PI's margin review)")
        if float(chosen) not in margins:
            sys.exit(f"chosen margin {chosen} mm was not in the validation sweep {margins}")
        margins, save_for = [float(chosen)], list(parts)
        out_name = f"coord_crops_m{int(float(chosen))}" + ("_test" if args.test else "")
    out_px, neighbours = int(cc["out_px"]), int(cc["neighbours"])
    workers = args.workers or int(cc.get("workers", 4))

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found; run scripts/smoke_test.py first")
    manifest_path = ROOT / cfg["split"]["manifest"]
    split = load_manifest(manifest_path)
    part_ids = {p: studies(split, p, allow_test=args.test) for p in parts}
    if args.limit:
        part_ids = {p: ids[:args.limit] for p, ids in part_ids.items()}
    partition_of = {s: p for p, ids in part_ids.items() for s in ids}
    keep = set(partition_of)

    desc = load_descriptions(root / "train_series_descriptions.csv")
    coords = load_coordinates(root / "train_label_coordinates.csv", desc)
    coords = coords[coords.study_id.isin(keep)]
    placeholders = coords[coords.placeholder]          # PI, 9 Dec 2026: treated as missing
    coords = coords[~coords.placeholder]
    if args.test:   # no labels on test: every output of every study is a target
        targets = pd.DataFrame([dict(study_id=s, output=o) for s in sorted(keep) for o in LABEL_COLS])
    else:
        targets = annotated_targets(load_labels(root / "train.csv"), keep)
    pixel_studies = {s for p in save_for for s in part_ids.get(p, [])}
    print(f"Studies: {', '.join(f'{p} {len(v)}' for p, v in part_ids.items())}; "
          f"{len(coords)} coordinates, {len(targets)} annotated labels; "
          f"pixels saved for {len(pixel_studies)} studies; margins {margins} mm")

    out = Path(cfg["paths"]["out_dir"]) / out_name
    crop_dir, sheet_dir = out / "crops", out / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    man = run_crops(root / "train_images", coords, pixel_studies, margins, out_px, neighbours,
                    crop_dir, workers)
    man["partition"] = man.study_id.map(partition_of)

    # Annotated labels with no coordinate in the RSNA file: a known gap, accepted
    # without a crop (PI, 6 Dec 2026). Listed in the manifest with their own status.
    t = targets.assign(partition=targets.study_id.map(partition_of))
    have = set(zip(coords.study_id, coords.output))
    missing = t[[k not in have for k in zip(t.study_id, t.output)]].copy()
    missing["condition"] = missing.output.str.rsplit("_", n=2).str[0]
    missing["level"] = missing.output.str.split("_").str[-2:].str.join("_")
    ph_keys = set(zip(placeholders.study_id, placeholders.output))
    missing["reason"] = [PLACEHOLDER if k in ph_keys else NO_COORD
                         for k in zip(missing.study_id, missing.output)]
    missing.to_csv(out / "missing_coordinates.csv", index=False)
    placeholders.assign(partition=placeholders.study_id.map(partition_of)).to_csv(
        out / "placeholder_coordinates.csv", index=False)
    gap = pd.DataFrame([dict(study_id=r.study_id, condition=r.condition, level=r.level,
                             output=r.output, margin_mm=m, source="coords", status=r.reason,
                             partition=r.partition)
                        for r in missing.itertuples() for m in margins],
                       columns=[*MANIFEST_COLS, "partition"])
    man = pd.concat([man, gap], ignore_index=True) if len(gap) else man
    for c in INT_COLS:                  # gap rows have no series: keep IDs integer, not 123.0
        man[c] = pd.to_numeric(man[c]).astype("Int64")
    man.to_csv(out / "crop_manifest.csv", index=False)

    cman = man[man.coord_id.notna()]              # rows that come from a coordinate
    errors = cman[cman.status != "ok"]
    errors.to_csv(out / "errors.csv", index=False)
    if args.test:
        return finish_test(man, cman, coords, keep, missing, out, cfg, manifest_path, margins)

    cov = coverage_table(targets, man, partition_of)
    cov.to_csv(out / "coverage_by_level.csv", index=False)
    okm = man[man.status == "ok"]
    summ = (okm.groupby(["partition", "level", "margin_mm"])
            .agg(n_crops=("crop_key", "size"),
                 mean_clip_pct=("clip_frac", lambda v: 100 * v.mean()),
                 pct_any_clip=("clip_frac", lambda v: 100 * (v > 0).mean()),
                 pct_clip_over_25=("clip_frac", lambda v: 100 * (v > 0.25).mean()))
            .reset_index())
    summ.to_csv(out / "margin_summary.csv", index=False)

    # ---- checks ----
    checks = []
    touched = set(man.study_id.astype(int))
    checks.append(("Only train and validation studies touched", touched <= keep,
                   f"{len(touched - keep)} studies outside train/val"))
    exp_gap = {p: int(n) for p, n in (cc.get("expected_missing_coordinates") or {}).items()}
    nc = missing[missing.reason == NO_COORD]
    got_gap = {p: int((nc.partition == p).sum()) for p in PARTITIONS}
    checks.append(("Labels without a coordinate = the known RSNA gap "
                   f"(train {exp_gap.get('train')}, val {exp_gap.get('val')}); no crop, listed",
                   got_gap == {p: exp_gap.get(p) for p in PARTITIONS},
                   f"got train {got_gap['train']}, val {got_gap['val']}"))
    exp_ph = {p: int(n) for p, n in (cc.get("expected_placeholder_coordinates") or {}).items()}
    ph = missing[missing.reason == PLACEHOLDER]
    got_ph = {p: int((ph.partition == p).sum()) for p in PARTITIONS}
    checks.append(("Labels whose only coordinate is a corner placeholder = the known 8 "
                   f"(train {exp_ph.get('train', 0)}, val {exp_ph.get('val', 0)}); no crop, listed",
                   got_ph == {p: exp_ph.get(p, 0) for p in PARTITIONS},
                   f"got train {got_ph['train']}, val {got_ph['val']}"))
    for m in margins:
        cm = cov[cov.margin_mm == m]
        n_coord, n_crop = int(cm.n_with_coord.sum()), int(cm.n_cropped.sum())
        checks.append((f"Every annotated label with a coordinate has a crop, +/-{m:g} mm",
                       n_coord == n_crop, f"{n_crop} / {n_coord}"))
        cmm = cman[cman.margin_mm == m]
        checks.append((f"Every coordinate in train and validation has a crop, +/-{m:g} mm",
                       bool((cmm.status == "ok").all()) and len(cmm) == len(coords),
                       f"{int((cmm.status == 'ok').sum())} / {len(coords)}"))
    l5 = cman[cman.level == "l5_s1"]
    l5_ok = bool(len(l5)) and bool((l5.status == "ok").all()) and bool(l5.in_image.all())
    old = l5[(l5.margin_mm == margins[0]) & l5.old_crop_inside.notna()]
    checks.append(("Every L5-S1 point inside the image and its crop, all margins", l5_ok,
                   f"{int((l5.status == 'ok').sum())} / {len(l5)} ok; the old 20%-80% row crop "
                   f"kept {100 * old.old_crop_inside.astype(bool).mean():.1f}% of "
                   f"{len(old)} sagittal L5-S1 points" if len(old) else "no L5-S1 rows"))
    if pixel_studies:
        n_files = man[man.study_id.isin(pixel_studies) & (man.status == "ok")].crop_file.notna()
        checks.append(("Crop pixels written for every ok crop in " +
                       "/".join(save_for), bool(n_files.all()),
                       f"{int(n_files.sum())} / {len(n_files)}"))

    # ---- contact sheets (validation only) ----
    rng = np.random.default_rng(int(cc.get("review_seed", 42)))
    val_px = sorted(set(part_ids.get("val", [])) & pixel_studies & touched)
    n_rev = min(int(cc.get("review_n_studies", 12)), len(val_px))
    review_ids = sorted(rng.choice(val_px, n_rev, replace=False).tolist()) if n_rev else []
    sheets = []
    if review_ids:
        print(f"\nContact sheets for {len(review_ids)} validation studies ...")
        sheets = make_sheets(man[man.partition == "val"], crop_dir, sheet_dir,
                             root / "train_images", margins, review_ids,
                             int(cc.get("review_n_worst", 12)))

    print("\nValidation, all conditions pooled: edge clipping by level and margin")
    v = summ[summ.partition == "val"]
    if len(v):
        print(v.pivot(index="level", columns="margin_mm",
                      values=["mean_clip_pct", "pct_clip_over_25"]).round(1).to_string())
    print(f"\nSeries descriptions not matching the expected sequence: "
          f"{int((~cman.drop_duplicates('coord_id').series_matches_expected.astype(bool)).sum())} "
          f"coordinates (used as given)")
    if len(errors):
        print(f"Errors ({len(errors)} rows), first reasons:")
        print(errors.status.str.slice(0, 100).value_counts().head(8).to_string())

    print("\n" + "=" * 70 + "\nTASK 4 CHECKS\n" + "=" * 70)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}" + (f"  ({detail})" if detail else ""))
    passed = all(ok for _, ok, _ in checks) and not args.limit
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"limit": args.limit, "final": args.final, "margins_mm": margins,
                   "n_coordinates": int(len(coords)),
                   "review_studies": review_ids, "sheets": [str(s) for s in sheets],
                   "checks": [dict(name=n, passed=bool(o), detail=d) for n, o, d in checks]})
    print(f"\nOutputs in {out}; {len(sheets)} contact sheets in {sheet_dir}")
    print(f"TASK 4 {'PASSED' if passed else 'FAILED'}"
          + (" (--limit run, not a real check)" if args.limit else ""))
    sys.exit(0 if passed else 1)


def finish_test(man, cman, coords, keep, missing, out, cfg, manifest_path, margins):
    """Structural checks for the test crops; nothing is summarised or shown."""
    touched = set(man.study_id.astype(int))
    ok = cman.status == "ok"
    okm = man[man.status == "ok"]
    checks = [
        ("Only test studies touched", touched <= keep, f"{len(touched - keep)} outside test"),
        ("Every test coordinate has a crop at the locked margin",
         bool(ok.all()) and len(cman) == len(coords), f"{int(ok.sum())} / {len(coords)}"),
        ("Crop pixels written for every crop", bool(okm.crop_file.notna().all()),
         f"{int(okm.crop_file.notna().sum())} / {len(okm)}"),
    ]
    print(f"\nTest studies {len(keep)}; coordinates {len(coords)}; outputs without a usable "
          f"coordinate (labels not read): {missing.reason.value_counts().to_dict()}")
    print("\n" + "=" * 70 + "\nTEST CROPS (TASK 4 CODE) CHECKS\n" + "=" * 70)
    for name, o, detail in checks:
        print(f"  [{'PASS' if o else 'MISMATCH'}] {name}  ({detail})")
    passed = all(o for _, o, _ in checks)
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"test": True, "final": True, "margins_mm": margins,
                   "n_studies": len(keep), "n_coordinates": int(len(coords)),
                   "checks": [dict(name=n, passed=bool(o), detail=d) for n, o, d in checks]})
    print(f"\nOutputs in {out}\nTEST CROPS {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
