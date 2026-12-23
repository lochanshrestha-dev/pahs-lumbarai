#!/usr/bin/env python3
"""Cropping vs localization, Task 1 (CPU): inputs for arms 1, 2 and 3L.

    python scripts/make_cropping_stacks.py --config configs/phase1.yaml [--limit N]

Plan: docs/cropping_analysis_plan.md (signed by the PI, 23 Dec 2026). Train and
validation only; there is no test option.

Inputs: LumbarDISC; the Task 6 crop run (seg_crops_m30: train centroids, for the median
disc angle per level); the Task 7 bundles (level_stacks_m30: the arm 3 crops that arm 3L
is made from).

Order of work:
1. Naive offsets, from training studies only: median mm offset of the RSNA coordinate
   from the centre of the patient's sagittal series, and the median disc angle per level.
   Validation coordinates are never read. Written to naive_offsets.csv, SHA-256 recorded.
2. Only then the stacks, for train and validation, from the file just written.

Outputs in out_dir/level_stacks_m30_cropping/ (Task 7 layout):
  naive_offsets.csv, stack_manifest.csv, bundle_manifest.csv,
  stacks/<study>.npz ("<level>__<stack>__<source>"), sheets/<study>.png, run_info.json
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import cropping as C, paths, seg_crops as S, slices as T  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run, read_csv_exact  # noqa: E402
from pahs_lumbarai.constants import CONDITIONS, LEVELS  # noqa: E402
from pahs_lumbarai.coords_crops import load_coordinates  # noqa: E402
from pahs_lumbarai.dicom_io import SEQUENCES, load_descriptions, normalise, pixel_to_patient  # noqa: E402
from pahs_lumbarai.parallel import pool_map  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402
from pahs_lumbarai.stage2_data import find_bundles  # noqa: E402

PARTITIONS = ("train", "val")
DESC_TO_SEQ = {v: k for k, v in SEQUENCES.items()}
OUTPUTS = [f"{c}_{lv}" for c in CONDITIONS for lv in LEVELS]
SLICE_COLS = ["series_id", "stack_no", "slice_index", "slice_indices", "n_blank", "n_repeated"]


def find_task6(cfg, margin):
    name = f"seg_crops_m{margin}"
    local = Path(cfg["paths"]["out_dir"]) / name
    if (local / "centroids.csv").is_file():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")), name)
            if (h / "centroids.csv").is_file()]
    if not hits:
        sys.exit(f"{name} not found: attach the kaggle-phase1-task6-crops output")
    return hits[0]


# ---------------------------------------------------------------- step 1, train only
def points_job(job):
    """Offsets of one training study's coordinates from its anchor centres. Never raises."""
    images_root, study, series_by_seq, coords = job
    loaded, by_seq, rows = {}, {}, []
    for seq, sids in series_by_seq.items():
        for sid in sids:
            try:
                loaded[sid] = S.load_series_any_shape(images_root, study, sid, read_pixels=False)
                if seq != "ax_t2":
                    m = S.main_stack(loaded[sid])
                    by_seq.setdefault(seq, []).append((sid, len(m.positions), C.series_centre(m)))
            except Exception as e:  # noqa: BLE001
                print(f"  {study}/{sid}: {type(e).__name__}: {e}")
    for c in coords:
        row = dict(study_id=study, output=c["output"], status="ok")
        a = C.pick_anchor(by_seq, C.stack_of_condition(c["condition"]))
        st = next((s for s in loaded.get(c["series_id"], [])
                   if (s.instance_numbers == c["instance_number"]).sum() == 1), None)
        if a is None or st is None:
            row["status"] = "no anchor series" if a is None else "coordinate's slice not found"
        else:
            d = pixel_to_patient(st, st.index_of_instance(c["instance_number"]), c["x"], c["y"]) - a[1]
            row.update(off_lr=d[0], off_ap=d[1], off_si=d[2])
        rows.append(row)
    return rows


def train_angles(cent, train_ids):
    """S-I axis angle of every level of every training study (Task 6 centroids)."""
    cent = cent[cent.study_id.isin(train_ids) & (cent.status == "ok")]
    chosen, cd = S.pick_series(cent), S.cent_dicts(cent)
    rows = []
    for s in sorted(train_ids):
        _, sid = S.centroid_source(s, "left_subarticular_stenosis", chosen)
        for lv in LEVELS:
            fr = S.level_frame(cd[(s, sid)], S.DISC_OF_LEVEL[lv]) if sid is not None else None
            if fr is not None:
                rows.append(dict(study_id=s, level=lv, angle_deg=C.si_angle(fr)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- step 2
def study_job(job):
    """Arms 1, 2 and 3L of one study."""
    images_root, study, series_by_seq, off, angle, t7_rows, p = job
    stacks, rows, arrays = {}, [], {}
    for seq, sids in series_by_seq.items():
        for sid in sids:
            try:
                for no, st in enumerate(S.load_series_any_shape(images_root, study, sid)):
                    stacks.setdefault(seq, []).append((sid, no, st, normalise(st.volume)))
            except Exception as e:  # noqa: BLE001
                print(f"  {study}/{sid}: {type(e).__name__}: {e}")
    by_seq = {}
    for seq in ("sag_t1", "sag_t2"):
        for sid in sorted({e[0] for e in stacks.get(seq, [])}):
            m = S.main_stack([e[2] for e in stacks[seq] if e[0] == sid])
            by_seq.setdefault(seq, []).append((sid, len(m.positions), C.series_centre(m)))
    half, out_px = p["margin"], p["out_px"]

    def emit(level, stack, source, status, arr=None, **kw):
        key = T.stack_key(level, stack, source)
        rows.append(dict(study_id=study, level=level, stack=stack, source=source,
                         sequence=T.STACK_SEQUENCE[stack], status=status,
                         crop_key=key if status == "ok" else None, **kw))
        if status == "ok":
            arrays[key] = arr

    for level in LEVELS:
        for stack in T.STACKS:
            a = C.pick_anchor(by_seq, stack)
            pl, fail = C.place(stack, level, None if a is None else a[1], off, angle,
                               stacks.get(T.STACK_SEQUENCE[stack], []), p)
            if fail:
                for src in (C.UNCROPPED, C.NAIVE):
                    emit(level, stack, src, fail)
                continue
            sid, no, st, vol = pl["entry"]
            idx, (x, y), pt = pl["indices"], pl["xy"], pl["point"]
            mid = idx[len(idx) // 2]
            info = dict(series_id=sid, stack_no=no, slice_index=mid,
                        instance_number=int(st.instance_numbers[mid]),
                        slice_indices=";".join("-1" if j is None else str(j) for j in idx),
                        n_slices_series=len(st.positions), rows=st.image_shape[0], cols=st.image_shape[1],
                        spacing_row=st.pixel_spacing[0], spacing_col=st.pixel_spacing[1], x=x, y=y,
                        centre_x_mm=pt[0], centre_y_mm=pt[1], centre_z_mm=pt[2], anchor_series_id=a[0],
                        **{k: v for k, v in pl.items() if k not in ("entry", "indices", "point", "xy")})
            emit(level, stack, C.UNCROPPED, "ok", C.whole_image(st, vol, idx, out_px),
                 pixel_mm=C.square_mm(st) / out_px, **info)
            if stack == "ax_t2":
                arr, g, _ = T.cut_stack(st, vol, idx, pt, half, out_px)
            else:
                arr, g, _ = S.crop_at(st, vol, mid, x, y, half, out_px, p["neighbours"])
            emit(level, stack, C.NAIVE, "ok" if g["in_image"] else T.F_OUTSIDE, arr,
                 pixel_mm=2 * half / out_px, in_image=g["in_image"], clip_frac=g["clip_frac"], **info)

    # arm 3L: the saved arm 3 crops, at the pixel size arm 1 has on that same series
    z = np.load(Path(p["t7_stacks"]) / f"{study}.npz") if any(r["status"] == "ok" for r in t7_rows) else {}
    for r in t7_rows:
        if r["status"] != "ok":
            emit(r["level"], r["stack"], C.LOWRES, r["status"])
            continue
        st = next(e[2] for e in stacks[T.STACK_SEQUENCE[r["stack"]]]
                  if e[0] == int(r["series_id"]) and e[1] == int(r["stack_no"]))
        px = C.square_mm(st) / out_px
        emit(r["level"], r["stack"], C.LOWRES, "ok", C.lower_detail(z[r["crop_key"]], 2 * half / out_px, px),
             pixel_mm=px, **{k: r[k] for k in ("series_id", "stack_no", "slice_index", "instance_number",
                                              "slice_indices", "x", "y", "n_blank", "n_repeated")})
    if arrays:
        f = Path(p["stack_dir"]) / f"{int(study)}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **arrays)
        with np.load(f) as back:                       # read back: every key there, right shape
            good = {k for k in back.files if back[k].shape == (2 * p["neighbours"] + 1, out_px, out_px)}
        for r in rows:
            if r["crop_key"] in good:
                r["crop_file"] = f.name
    return rows


def make_sheets(man, t7, t7_dir, stack_dir, review, sheet_dir, p):
    made = []
    for s in review:
        images, boxes, reasons = {}, {}, {}
        for m, d in ((man, stack_dir), (t7, t7_dir / "stacks")):
            f = d / f"{s}.npz"
            z = np.load(f) if f.is_file() else {}
            for r in m[m.study_id == s].itertuples():
                k = (r.source, r.stack, r.level)
                if r.status == "ok":
                    images[k] = z[r.crop_key][p["neighbours"]]
                else:
                    reasons[k] = r.status
                if r.source == C.NAIVE and pd.notna(r.x):
                    boxes[(r.stack, r.level)] = C.window_on_whole(
                        r.x, r.y, r.rows, r.cols, (r.spacing_row, r.spacing_col), p["margin"], p["out_px"])
        made.append(C.study_sheet(s, images, boxes, reasons, sheet_dir / f"{s}.png"))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc, tc = cfg["crops"], cfg["slices"]
    margin = float(cc["chosen_margin_mm"])
    workers = args.workers or int(cc.get("workers", 4))
    out = Path(cfg["paths"]["out_dir"]) / f"level_stacks_m{int(margin)}_cropping"
    out.mkdir(parents=True, exist_ok=True)

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    images_root = root / "train_images"
    manifest_path = ROOT / cfg["split"]["manifest"]
    split = load_manifest(manifest_path)
    ids = {q: studies(split, q)[:args.limit] for q in PARTITIONS}
    partition_of = {int(s): q for q, v in ids.items() for s in v}
    keep, train_ids = set(partition_of), {int(s) for s in ids["train"]}
    t6, t7_dir = find_task6(cfg, int(margin)), find_bundles(cfg)
    print(f"Task 6 run: {t6}\nTask 7 bundles: {t7_dir}")

    desc = load_descriptions(root / "train_series_descriptions.csv")
    desc = desc[desc.study_id.isin(keep)].copy()
    desc["sequence"] = desc.series_description.map(DESC_TO_SEQ)
    series = {s: {q: g[g.sequence == q].series_id.astype(int).tolist() for q in ("sag_t1", "sag_t2", "ax_t2")}
              for s, g in desc.groupby("study_id")}
    none = {q: [] for q in ("sag_t1", "sag_t2", "ax_t2")}

    # ---- 1. offsets: training studies only
    coords = load_coordinates(root / "train_label_coordinates.csv")
    coords = coords[coords.study_id.isin(train_ids) & ~coords.placeholder]
    jobs = [(str(images_root), int(s), series.get(s, none),
             g[["condition", "output", "series_id", "instance_number", "x", "y"]].to_dict("records"))
            for s, g in coords.groupby("study_id")]
    print(f"Naive offsets from {len(coords)} coordinates of {len(jobs)} training studies ...")
    pts = pd.DataFrame([r for rows in pool_map(points_job, jobs, workers) for r in rows])
    ang = train_angles(pd.read_csv(t6 / "centroids.csv"), train_ids)
    offset_studies = set(pts.study_id) | set(ang.study_id)
    off_f = out / "naive_offsets.csv"
    C.learn_naive(pts[pts.status == "ok"], ang).to_csv(off_f, index=False)
    off_sha, off_time = file_sha256(off_f), datetime.now(timezone.utc).isoformat(timespec="seconds")
    offsets = read_csv_exact(off_f)
    print(f"Coordinates used: {pts.status.value_counts().to_dict()}")
    print(offsets.round(2).to_string(index=False))
    print(f"FROZEN {off_time}: naive_offsets.csv SHA-256 {off_sha} (no validation crop cut yet)", flush=True)
    lacking = sorted(set(OUTPUTS) - set(offsets.dropna(subset=["off_lr", "si_angle_deg"]).output))
    if lacking:
        sys.exit(f"TASK 1 FAILED: no offset for {lacking}")
    off = {r.output: np.array([r.off_lr, r.off_ap, r.off_si]) for r in offsets.itertuples()}
    angle = offsets.groupby("level").si_angle_deg.first().to_dict()

    # ---- 2. stacks
    stack_dir = out / "stacks"
    p = dict(margin=margin, out_px=int(cc["out_px"]), neighbours=int(cc["neighbours"]),
             axial_max_mm=float(tc["axial_max_mm"]), tie_deg=float(tc["angle_tie_deg"]),
             gap_factor=float(tc["block_gap_factor"]), stack_dir=str(stack_dir),
             t7_stacks=str(t7_dir / "stacks"))
    t7 = pd.read_csv(t7_dir / "stack_manifest.csv", low_memory=False)
    t7 = t7[t7.study_id.isin(keep) & (t7.source == "nnunet")]
    t7_by = {int(s): g.to_dict("records") for s, g in t7.groupby("study_id")}
    jobs = [(str(images_root), s, series.get(s, none), off, angle, t7_by.get(s, []), p) for s in sorted(keep)]
    print(f"Building stacks for {len(jobs)} studies ...")
    man = pd.DataFrame([r for rows in pool_map(study_job, jobs, workers) for r in rows])
    man["partition"] = man.study_id.map(partition_of)
    man = man.sort_values(["study_id", "level", "source", "stack"])
    man.to_csv(out / "stack_manifest.csv", index=False)
    bundle = (man.set_index(["study_id", "partition", "level", "source", "stack"]).crop_key
              .unstack("stack").reindex(columns=list(T.STACKS)).reset_index())
    bundle.columns.name = None
    bundle["n_stacks"] = bundle[list(T.STACKS)].notna().sum(axis=1)
    bundle.to_csv(out / "bundle_manifest.csv", index=False)

    # ---- checks
    checks, ok = [], man.status == "ok"
    touched = set(man.study_id.astype(int)) | offset_studies
    checks.append(("No test study touched (train and validation only)",
                   touched <= keep and set(man.partition) <= set(PARTITIONS), f"{len(touched - keep)} outside"))
    checks.append(("Offsets from training studies only, all 25 outputs", offset_studies <= train_ids
                   and len(off) == 25, f"{len(offset_studies)} studies, {len(offset_studies - train_ids)} not train"))
    checks.append(("Offsets file unchanged since it was frozen", file_sha256(off_f) == off_sha, off_sha))
    typed = man.status.isin({"ok", S.F_NO_SERIES, S.F_NO_DISC, S.F_NO_OFFSET, T.F_NO_TARGET, T.F_NO_AXIAL,
                             T.F_OUTSIDE})
    n_exp = len(keep) * len(LEVELS) * len(C.ARMS) * len(T.STACKS)
    dup = int(man.duplicated(["study_id", "level", "source", "stack"]).sum())
    checks.append(("Every study-level has a stack or a typed failure, all three arms",
                   len(man) == n_exp and dup == 0 and bool(typed.all()),
                   f"{int(ok.sum())} stacks + {int((~ok).sum())} typed failures = {len(man)} of {n_exp}; "
                   f"untyped {int((~typed).sum())}"))
    k = ["study_id", "level", "stack"]
    a1 = man[man.source == C.UNCROPPED].set_index(k)[SLICE_COLS].sort_index()
    a2 = man[man.source == C.NAIVE].set_index(k)[SLICE_COLS].sort_index()
    same = a1.index.equals(a2.index) and a1.equals(a2)
    checks.append(("Arms 1 and 2 use identical slices", same,
                   f"{int(a1.slice_index.notna().sum())} placed stacks compared"))
    m3 = man[(man.source == C.LOWRES) & ok].set_index(k)[["series_id", "slice_indices"]].sort_index()
    t3 = t7[t7.status == "ok"].set_index(k)[["series_id", "slice_indices"]].sort_index()
    checks.append(("Arm 3L has exactly arm 3's stacks (series and slices)", m3.astype(str).equals(t3.astype(str)),
                   f"{len(m3)} / {len(t3)}"))
    ax = man[(man["stack"] == "ax_t2") & ok & (man.source != C.LOWRES)]
    checks.append(("Every axial stack from one block", bool(ax.one_block.astype(bool).all()), f"{len(ax)}"))
    checks.append(("Pixels written and read back for every stack", bool(man[ok].crop_file.notna().all()),
                   f"{int(man[ok].crop_file.notna().sum())} / {int(ok.sum())}"))

    # ---- report
    pd.set_option("display.width", 200)
    print("\nStatus by arm and stack, validation:")
    v = man[man.partition == "val"]
    print(v.groupby(["source", "stack"]).status.value_counts().unstack(fill_value=0).to_string())
    print("\nStatus by arm and stack, train:")
    print(man[man.partition == "train"].groupby(["source", "stack"]).status.value_counts()
          .unstack(fill_value=0).to_string())
    print("\nPixel size (mm), median and range:")
    print(man[ok].groupby(["source", "stack"]).pixel_mm.agg(["median", "min", "max"]).round(3).to_string())
    u = man[(man.source == C.UNCROPPED) & ok & (man["stack"] != "ax_t2")]
    nu = u.groupby(["study_id", "stack"]).slice_indices.nunique()
    print(f"\nArm 1: study x sagittal stack with the same slices at all levels: {int((nu == 1).sum())} / {len(nu)}")
    nv = v[v.source == C.NAIVE].set_index(k)
    m = nv[["series_id", "slice_index"]].join(
        t7.set_index(k)[["series_id", "slice_index"]], rsuffix="_3", how="inner").dropna()
    m["same"] = (m.series_id == m.series_id_3) & (m.slice_index == m.slice_index_3)
    print("\nValidation: centre slice the same in arms 1/2 as in arm 3 (%), by stack and level:")
    print((m.groupby(["stack", "level"]).same.mean() * 100).round(1).unstack().to_string())

    rng = np.random.default_rng(int(tc.get("review_seed", 42)))         # the Task 7 draw
    val_ids = sorted(int(s) for s in ids["val"])
    review = sorted(int(s) for s in rng.choice(val_ids, min(int(tc.get("review_n_studies", 20)), len(val_ids)),
                                               replace=False))
    sheets = make_sheets(man, t7, t7_dir, stack_dir, review, out / "sheets", p)
    checks.append(("One sheet per review study", len(sheets) == len(review), f"{len(sheets)}"))

    print("\n" + "=" * 70 + "\nCROPPING ANALYSIS, TASK 1 CHECKS\n" + "=" * 70)
    for name, good, detail in checks:
        print(f"  [{'PASS' if good else 'MISMATCH'}] {name}  ({detail})")
    passed = all(g for _, g, _ in checks) and not args.limit
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"limit": args.limit, "task6_dir": str(t6), "task7_dir": str(t7_dir),
                   "task6_centroids_sha256": file_sha256(t6 / "centroids.csv"),
                   "task7_stack_manifest_sha256": file_sha256(t7_dir / "stack_manifest.csv"),
                   "naive_offsets_sha256": off_sha, "naive_offsets_frozen_utc": off_time,
                   "review_studies": review,
                   "checks": [dict(name=n, passed=bool(g), detail=d) for n, g, d in checks]})
    print(f"\nTASK 1 {'PASSED (automatic checks; PI review of the sheets pending)' if passed else 'FAILED'}"
          + (" (--limit run)" if args.limit else ""))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
