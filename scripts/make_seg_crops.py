#!/usr/bin/env python3
"""Task 6, step 2 (CPU): nnU-Net crop centres, crops and localizer agreement.

    python scripts/make_seg_crops.py --config configs/phase1.yaml [--limit N]

Inputs: LumbarDISC and the segmentations from scripts/segment_lumbardisc.py
(out_dir/seg_lumbardisc, or that notebook's output attached). Train and
validation only; the test partition is never read.

1. Centroids of every label in every segmented sagittal series (patient mm).
2. Each RSNA coordinate in patient mm (its slice found through InstanceNumber,
   as in Task 4).
3. Offsets (PI, 9 Dec 2026, option A): per output, the median of (coordinate -
   disc centroid) in the level's local L-R / A-P / S-I frame, learned on the
   train partition only, then frozen (offsets.csv).
4. For every annotated label in train and validation: crop centre = disc
   centroid + offset; crop cut as in Task 4 at the locked margin
   (crops.chosen_margin_mm) on the slice of the condition's series nearest
   the centre.
5. Localizer agreement (D7): distance between each RSNA coordinate and the
   nnU-Net centre for the same output, per level, sequence and condition;
   validation is the honest figure (offsets never saw it).

With --test (end of Phase 1, after the PI's QC sign-off, 14 Dec 2026): test crops
into out_dir/seg_crops_m<margin>_test/, from the test segmentations
(seg_lumbardisc_test) and the frozen train offsets (the train/val run's
offsets.csv, SHA-256 checked against seg.offsets_sha256 and copied alongside).
Test coordinates and labels are never read: no distances, no agreement, no
sheets. Every output of every test study gets a crop or a typed failure.

With --hidden DIR (hidden-test submission, plan Amendment 1): the same test code on
the studies in DIR/test_images (series from DIR/test_series_descriptions.csv), from
seg_lumbardisc_hidden, into out_dir/seg_crops_m<margin>_hidden/. No manifest, no labels.

With --val-only (Objective 7 rehearsal F2): the train/val path on the validation studies
only, from this run's own seg_lumbardisc. Train is not segmented again, so the offsets
are the frozen train offsets (SHA-256 checked, as in --test) instead of being relearned;
every other step is unchanged.

Failure types, per coordinate: no sagittal series segmented; no disc found at
the level; level shift (the coordinate is nearer the nnU-Net centre of another
level); distance over seg.far_mm (15 mm).

Outputs in out_dir/seg_crops_m<margin>/:
  crop_manifest.csv   same columns as the Task 4 manifest (source "nnunet") plus
                      the centre's provenance and failure type
  crops/<study>/<series>.npz   uint8 [2*neighbours+1, out_px, out_px] per crop key
  centroids.csv, offsets.csv, distances.csv (one row per coordinate),
  distance_by_level.csv, failures.csv, t1_t2_agreement.csv, sheets/*.png,
  run_info.json

Checks:
  * only train and validation studies touched
  * every train/val sagittal series segmented, or listed with its error
  * offsets learned on train only, for all 25 outputs
  * every annotated label in train and validation has an nnU-Net crop or a
    typed failure; crop pixels written for every crop
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths, seg_crops as S  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import LEVELS  # noqa: E402
from pahs_lumbarai.coords_crops import MANIFEST_COLS, annotated_targets, load_coordinates  # noqa: E402
from pahs_lumbarai.dicom_io import SEQUENCES, load_descriptions, normalise, pixel_to_patient  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.nnunet import spider  # noqa: E402
from pahs_lumbarai.parallel import pool_map as _pool_map  # noqa: E402
from pahs_lumbarai.qc import points_sheet  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

PARTITIONS = ("train", "val")
DESC_TO_SEQ = {v: k for k, v in SEQUENCES.items()}
EXTRA_COLS = ["centroid_sequence", "centroid_series_id", "plane_dist_mm", "failure", "annotated"]




# ---------------------------------------------------------------- workers
def centroid_job(job):
    import SimpleITK as sitk
    f, study, series, seq = job
    try:
        c = S.label_centroids(sitk.ReadImage(str(f)))
    except Exception as e:  # noqa: BLE001
        return [dict(study_id=study, series_id=series, sequence=seq, label=-1,
                     status=f"error: {type(e).__name__}: {e}")]
    return [dict(study_id=study, series_id=series, sequence=seq, label=lab, x=p[0], y=p[1], z=p[2],
                 n_vox=n, status="ok") for lab, (p, n) in c.items()]


def coord_points_job(job):
    """Patient-mm point of each coordinate of one series (header only)."""
    images_root, study, series, rows = job
    out = []
    try:
        stacks = S.load_series_any_shape(images_root, study, series, read_pixels=False)
    except Exception as e:  # noqa: BLE001
        return [dict(coord_id=r["coord_id"], status=f"error: {type(e).__name__}: {e}") for r in rows]
    for r in rows:
        hit = None
        for s in stacks:
            if (s.instance_numbers == r["instance_number"]).sum() == 1:
                hit = s
                break
        if hit is None:
            out.append(dict(coord_id=r["coord_id"], status="error: instance not found"))
            continue
        idx = hit.index_of_instance(r["instance_number"])
        p = pixel_to_patient(hit, idx, r["x"], r["y"])
        out.append(dict(coord_id=r["coord_id"], px=p[0], py=p[1], pz=p[2], coord_slice_index=idx,
                        status="ok"))
    return out


def crop_study_job(job):
    """Cut every nnU-Net crop of one study. Never raises."""
    images_root, study, items, series_by_seq, margin, out_px, neighbours, crop_dir = job
    rows, arrays = [], {}
    stacks = {}
    for seq, sids in series_by_seq.items():
        for sid in sids:
            try:
                for st in S.load_series_any_shape(images_root, study, sid):
                    stacks.setdefault(seq, []).append((sid, st, normalise(st.volume)))
            except Exception as e:  # noqa: BLE001
                print(f"  {study}/{sid}: {type(e).__name__}: {e}")
    for it in items:
        row = {**it["row"], "margin_mm": margin, "out_px": out_px, "neighbours": neighbours,
               "source": S.SOURCE}
        seq = it["row"]["sequence"]
        if it["centre"] is None:
            row["status"] = it["row"]["failure"]
            rows.append(row)
            continue
        cands = stacks.get(seq, [])
        if not cands:
            row.update(status=S.F_NO_TARGET, failure=S.F_NO_TARGET)
            rows.append(row)
            continue
        best = None
        for sid, st, vol in cands:
            k, x, y, d = S.nearest_slice(st, it["centre"])
            if best is None or d < best[4]:
                best = (sid, st, vol, k, d, x, y)
        sid, st, vol, k, d, x, y = best
        arr, g, n_clip = S.crop_at(st, vol, k, x, y, margin, out_px, neighbours)
        key = f"{row['output']}__nnunet__m{int(margin)}"
        H, W = st.image_shape
        row.update(series_id=sid, series_description=SEQUENCES[seq], slice_index=k,
                   instance_number=int(st.instance_numbers[k]), n_slices_series=len(st.positions),
                   x=x, y=y, rows=H, cols=W, pixel_spacing_row=st.pixel_spacing[0],
                   pixel_spacing_col=st.pixel_spacing[1], plane_dist_mm=d,
                   centre_x_mm=it["centre"][0], centre_y_mm=it["centre"][1],
                   centre_z_mm=it["centre"][2], slices_clipped=n_clip, in_image=g["in_image"],
                   clip_frac=g["clip_frac"], crop_key=key,
                   status="ok" if g["in_image"] else "centre outside image")
        arrays.setdefault(sid, {})[key] = arr
        rows.append(row)
    if crop_dir is not None:
        for sid, arrs in arrays.items():
            f = Path(crop_dir) / str(int(study)) / f"{int(sid)}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, **arrs)
            for row in rows:
                if row.get("crop_key") in arrs and row.get("series_id") == sid:
                    row["crop_file"] = f"{int(study)}/{int(sid)}.npz"
    return rows


# ---------------------------------------------------------------- helpers
pick_series, cent_dicts, centroid_source = S.pick_series, S.cent_dicts, S.centroid_source


def summarise_distances(d: pd.DataFrame, far_mm: float) -> pd.DataFrame:
    rows = []
    for keys, g in d.groupby(["partition", "condition", "level"]):
        dd = g.dist_mm.dropna()
        rows.append(dict(zip(["partition", "condition", "level"], keys), n=len(g),
                         n_scored=len(dd), median_mm=dd.median(), p90_mm=dd.quantile(0.9),
                         mean_mm=dd.mean(),
                         pct_no_series=100 * (g.failure == S.F_NO_SERIES).mean(),
                         pct_no_disc=100 * (g.failure == S.F_NO_DISC).mean(),
                         pct_level_shift=100 * (g.failure == S.F_LEVEL_SHIFT).mean(),
                         pct_far=100 * (g.failure == S.F_FAR).mean(),
                         pct_any_failure=100 * g.failure.notna().mean()))
    return pd.DataFrame(rows)


def make_sheets(images_root, d_val, man_val, coords, chosen, sheet_dir, review_ids, n_fail):
    made = []

    def panel(study, series_id, instance_number, pts, label):
        stacks = S.load_series_any_shape(images_root, study, series_id)
        st = next(s for s in stacks if (s.instance_numbers == instance_number).sum() == 1)
        img = normalise(st.volume)[st.index_of_instance(instance_number)]
        out = []
        for kind, p, text in pts:
            if kind == "coord":
                out.append((p[0], p[1], text, "coord"))
            else:
                k, x, y, _ = S.nearest_slice(st, p)
                out.append((x, y, text, "nnunet"))
        return dict(image=img, label=label, points=out)

    # 1. canal, sag T2: coordinates and nnU-Net centres, 5 levels, review studies
    for cond, name in [("spinal_canal_stenosis", "canal_sag_t2"),
                       ("left_neural_foraminal_narrowing", "left_foramen_sag_t1")]:
        panels = []
        for s in review_ids:
            c = d_val[(d_val.study_id == s) & (d_val.condition == cond)]
            if c.empty:
                continue
            ref = c.iloc[len(c) // 2]
            pts = [("coord", (r.x, r.y), r.level.replace("_", "-").upper()) for r in c.itertuples()
                   if r.series_id == ref.series_id]
            m = man_val[(man_val.study_id == s) & (man_val.condition == cond) & man_val.centre_x_mm.notna()]
            pts += [("nnunet", np.array([r.centre_x_mm, r.centre_y_mm, r.centre_z_mm]),
                     r.level.replace("_", "-").upper()) for r in m.itertuples()]
            try:
                panels.append(panel(s, int(ref.series_id), int(ref.instance_number), pts,
                                    f"{s} / {int(ref.series_id)}"))
            except Exception as e:  # noqa: BLE001
                print(f"  sheet: skip {s}: {e}")
        if panels:
            made.append(points_sheet(panels, sheet_dir / f"centres_{name}.png",
                                     f"{name.replace('_', ' ')}: RSNA coordinate vs nnU-Net centre "
                                     f"(validation, slice of the coordinate)"))
    # 2. validation failures: level shifts first, then the largest distances
    f = d_val[d_val.failure.isin([S.F_LEVEL_SHIFT, S.F_FAR])].copy()
    f["order"] = (f.failure != S.F_LEVEL_SHIFT).astype(int)
    f = f.sort_values(["order", "dist_mm"], ascending=[True, False]).head(n_fail)
    panels = []
    for r in f.itertuples():
        m = man_val[(man_val.study_id == r.study_id) & (man_val.output == r.output)]
        if m.empty or pd.isna(m.iloc[0].centre_x_mm):
            continue
        mm = m.iloc[0]
        pts = [("coord", (r.x, r.y), "RSNA"),
               ("nnunet", np.array([mm.centre_x_mm, mm.centre_y_mm, mm.centre_z_mm]), "nnU-Net")]
        try:
            panels.append(panel(int(r.study_id), int(r.series_id), int(r.instance_number), pts,
                                f"{r.study_id} {r.output}\n{r.failure}, {r.dist_mm:.0f} mm"
                                + (f", nearest {r.nearest_level}" if r.failure == S.F_LEVEL_SHIFT else "")))
        except Exception as e:  # noqa: BLE001
            print(f"  sheet: skip {r.study_id}: {e}")
    if panels:
        made.append(points_sheet(panels, sheet_dir / "failures_val.png",
                                 "Validation failures: level shifts, then largest distances"))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--test", action="store_true",
                    help="test crops with the frozen offsets (end of Phase 1 only)")
    ap.add_argument("--hidden", default=None, metavar="DIR",
                    help="crops for the studies in DIR/test_images (hidden-test submission)")
    ap.add_argument("--val-only", action="store_true",
                    help="train/val path on the validation studies only, frozen offsets (Objective 7 rehearsal F2)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.val_only and (args.test or args.hidden or args.limit):
        sys.exit("--val-only is the train/val path on validation only: no --test, --hidden or --limit")
    if args.test or args.hidden:
        if args.limit:
            sys.exit("--test / --hidden run on every study, without --limit")
        if args.test and args.hidden:
            sys.exit("--test and --hidden are exclusive")
        return main_test(args, cfg)
    cc, sc, nc = cfg["crops"], cfg["seg"], cfg["nnunet"]
    margin = float(cc["chosen_margin_mm"])
    out_px, neighbours = int(cc["out_px"]), int(cc["neighbours"])
    far_mm = float(sc.get("far_mm", 15.0))
    workers = args.workers or int(cc.get("workers", 4))

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    images_root = root / "train_images"
    manifest_path = ROOT / cfg["split"]["manifest"]
    split = load_manifest(manifest_path)
    ids = {p: studies(split, p) for p in (("val",) if args.val_only else PARTITIONS)}
    if args.limit:
        ids = {p: v[:args.limit] for p, v in ids.items()}
    partition_of = {s: p for p, v in ids.items() for s in v}
    keep = set(partition_of)

    out = Path(cfg["paths"]["out_dir"]) / f"seg_crops_m{int(margin)}"
    out.mkdir(parents=True, exist_ok=True)
    seg_root = Path(cfg["paths"]["out_dir"]) / "seg_lumbardisc"
    if args.val_only and not (seg_root / "seg").is_dir():
        sys.exit("--val-only crops only this run's own segmentations (out_dir/seg_lumbardisc)")
    if not (seg_root / "seg").is_dir():
        from pahs_lumbarai.nnunet import run
        hits = run.find_all(Path(nc.get("inputs_dir", "/kaggle/input")), "seg_lumbardisc/seg")
        if not hits:
            sys.exit("segmentations not found: attach the kaggle-phase1-task6-seg output")
        seg_root = hits[0].parent
    print(f"Segmentations: {seg_root}")

    desc = load_descriptions(root / "train_series_descriptions.csv")
    desc = desc[desc.study_id.isin(keep)].copy()
    desc["sequence"] = desc.series_description.map(DESC_TO_SEQ)
    sag = desc[desc.sequence.isin(["sag_t1", "sag_t2"])].copy()
    sag["case"] = [S.case_name(a, b) for a, b in zip(sag.study_id, sag.series_id)]
    info = pd.read_csv(seg_root / "series_info.csv") if (seg_root / "series_info.csv").is_file() \
        else pd.DataFrame(columns=["case", "status"])
    seg_files = {f.name[:-7]: f for f in (seg_root / "seg").glob("*.nii.gz")}

    # 1. centroids
    jobs = [(seg_files[c], int(st), int(se), sq) for c, st, se, sq in
            zip(sag.case, sag.study_id, sag.series_id, sag.sequence) if c in seg_files]
    print(f"Centroids of {len(jobs)} segmented series ...")
    cent = pd.DataFrame([r for rows in _pool_map(centroid_job, jobs, workers) for r in rows])
    cent.to_csv(out / "centroids.csv", index=False)
    chosen = pick_series(cent[cent.status == "ok"])
    cd = cent_dicts(cent)
    lo = []
    for (st, se), c in cd.items():
        z = {lab: p[2] for lab, (p, _) in c.items() if lab in [*spider.VERTEBRAE, *spider.DISCS]}
        lo.append(dict(study_id=st, series_id=se, level_order_ok=spider.level_order(z),
                       n_discs=sum(d in c for d in spider.DISCS)))
    lo = pd.DataFrame(lo)

    # 2. coordinates in patient mm
    labels = load_labels(root / "train.csv")
    coords = load_coordinates(root / "train_label_coordinates.csv", desc)
    coords = coords[coords.study_id.isin(keep)]
    n_ph = int(coords.placeholder.sum())
    coords = coords[~coords.placeholder]               # corner placeholders: PI, 9 Dec 2026
    print(f"Corner placeholder coordinates left out: {n_ph}")
    jobs = [(str(images_root), int(st), int(se),
             g[["coord_id", "instance_number", "x", "y"]].to_dict("records"))
            for (st, se), g in coords.groupby(["study_id", "series_id"])]
    print(f"Patient-mm points of {len(coords)} coordinates ...")
    pts = pd.DataFrame([r for rows in _pool_map(coord_points_job, jobs, workers) for r in rows])
    d = coords.merge(pts.rename(columns={"status": "point_status"}), on="coord_id", how="left")
    d["partition"] = d.study_id.map(partition_of)

    # 3. local offsets of each coordinate from its disc centroid
    loc = []
    for r in d.itertuples():
        seq, sid = centroid_source(int(r.study_id), r.condition, chosen)
        row = dict(coord_id=r.coord_id, centroid_sequence=seq, centroid_series_id=sid)
        if sid is not None and r.point_status == "ok":
            c = cd[(int(r.study_id), sid)]
            disc = S.DISC_OF_LEVEL[r.level]
            fr = S.level_frame(c, disc)
            if fr is not None:
                off = S.to_local(fr, c[disc][0], [r.px, r.py, r.pz])
                row.update(off_lr=off[0], off_ap=off[1], off_si=off[2])
        loc.append(row)
    d = d.merge(pd.DataFrame(loc), on="coord_id", how="left")
    train_off = d[(d.partition == "train") & d.off_lr.notna()]
    if args.val_only:
        # Train is not segmented again, so the offsets cannot be relearned: the frozen train
        # offsets (the file this path wrote in Phase 1, SHA-256 checked) are used, as in --test.
        import hashlib
        t6 = find_run(cfg, f"seg_crops_m{int(margin)}", "offsets.csv")
        raw = (t6 / "offsets.csv").read_bytes()
        off_sha = hashlib.sha256(raw).hexdigest()
        if off_sha != sc.get("offsets_sha256"):
            sys.exit(f"TASK 6 FAILED: {t6 / 'offsets.csv'} is not the frozen train offsets file")
        (out / "offsets.csv").write_bytes(raw)
        offsets = pd.read_csv(out / "offsets.csv")
        print(f"Frozen offsets: {t6 / 'offsets.csv'} ({off_sha[:12]}...)")
    else:
        offsets = S.learn_offsets(train_off)
        offsets.to_csv(out / "offsets.csv", index=False)
    off = {r.output: np.array([r.off_lr, r.off_ap, r.off_si]) for r in offsets.itertuples()}
    print(f"Offsets learned on {len(train_off)} train coordinates; {len(off)} outputs")

    # 4. distances and failure types, every coordinate
    res = []
    for r in d.itertuples():
        row = dict(coord_id=r.coord_id, dist_mm=np.nan, failure=None, nearest_level=None)
        if r.centroid_series_id is None or pd.isna(r.centroid_series_id):
            row["failure"] = S.F_NO_SERIES
        elif r.point_status != "ok" or r.output not in off:
            row["failure"] = f"coordinate not usable: {r.point_status}"
        else:
            c = cd[(int(r.study_id), int(r.centroid_series_id))]
            p = np.array([r.px, r.py, r.pz])
            ctr, fail = S.centre_for(c, r.output, off)
            if ctr is None:
                row["failure"] = fail
            else:
                fr = S.level_frame(c, S.DISC_OF_LEVEL[r.level])
                resid = S.to_local(fr, ctr, p)
                nl, _ = S.nearest_level(c, r.condition, p, off)
                row.update(dist_mm=float(np.linalg.norm(p - ctr)), d_lr=resid[0], d_ap=resid[1],
                           d_si=resid[2], nearest_level=nl)
                if nl != r.level:
                    row["failure"] = S.F_LEVEL_SHIFT
                elif row["dist_mm"] > far_mm:
                    row["failure"] = S.F_FAR
        res.append(row)
    d = d.merge(pd.DataFrame(res), on="coord_id", how="left")
    d.to_csv(out / "distances.csv", index=False)
    bylev = summarise_distances(d, far_mm)
    bylev.to_csv(out / "distance_by_level.csv", index=False)
    d[d.failure.notna()].to_csv(out / "failures.csv", index=False)

    # T1 vs T2 disc centroid agreement, per study and level
    agree = []
    for s in keep:
        a, b = chosen.get((s, "sag_t1")), chosen.get((s, "sag_t2"))
        if a is None or b is None:
            continue
        for lv in LEVELS:
            dl = S.DISC_OF_LEVEL[lv]
            if dl in cd[(s, a)] and dl in cd[(s, b)]:
                agree.append(dict(study_id=s, partition=partition_of[s], level=lv,
                                  dist_mm=float(np.linalg.norm(cd[(s, a)][dl][0] - cd[(s, b)][dl][0]))))
    agree = pd.DataFrame(agree, columns=["study_id", "partition", "level", "dist_mm"])
    agree.to_csv(out / "t1_t2_agreement.csv", index=False)

    # 5. crops for every annotated label in train and validation
    targets = annotated_targets(labels, keep)
    targets["condition"] = targets.output.str.rsplit("_", n=2).str[0]
    targets["level"] = targets.output.str.split("_").str[-2:].str.join("_")
    by_study = {}
    for t in targets.itertuples():
        s = int(t.study_id)
        seq, sid = centroid_source(s, t.condition, chosen)
        base = dict(study_id=s, condition=t.condition, level=t.level, output=t.output,
                    sequence=S.TARGET_SEQUENCE[t.condition], centroid_sequence=seq,
                    centroid_series_id=sid, annotated=True, failure=None)
        centre = None
        if sid is None:
            base["failure"] = S.F_NO_SERIES
        else:
            centre, fail = S.centre_for(cd[(s, sid)], t.output, off)
            base["failure"] = fail
        by_study.setdefault(s, []).append(dict(row=base, centre=centre))
    crop_dir = out / "crops"
    jobs = []
    for s, items in sorted(by_study.items()):
        sbs = {}
        for seq in ("sag_t1", "sag_t2", "ax_t2"):
            sids = desc[(desc.study_id == s) & (desc.sequence == seq)].series_id.astype(int).tolist()
            if seq in chosen_seq_needed(items):
                sbs[seq] = sids
        jobs.append((str(images_root), s, items, sbs, margin, out_px, neighbours, str(crop_dir)))
    print(f"Cropping {len(targets)} annotated labels in {len(jobs)} studies ...")
    man = pd.DataFrame([r for rows in _pool_map(crop_study_job, jobs, workers) for r in rows])
    for c in [*MANIFEST_COLS, *EXTRA_COLS]:
        if c not in man.columns:
            man[c] = None
    man["partition"] = man.study_id.map(partition_of)
    man = man[[*MANIFEST_COLS, *EXTRA_COLS, "partition"]].sort_values(["study_id", "output"])
    man.to_csv(out / "crop_manifest.csv", index=False)

    # ---- checks ----
    checks = []
    touched = set(man.study_id.astype(int)) | (set(cent.study_id.astype(int)) if len(cent) else set())
    checks.append(("Only train and validation studies touched", touched <= keep,
                   f"{len(touched - keep)} outside"))
    errs = set(info[info.status.astype(str).str.startswith("error")].case) if len(info) else set()
    segd = set(seg_files) & set(sag.case)
    missing = set(sag.case) - segd - errs
    checks.append(("Every train/val sagittal series segmented or listed with its error",
                   not missing, f"{len(segd)} segmented, {len(errs & set(sag.case))} errors, "
                                f"{len(missing)} missing of {len(sag)}"))
    if args.val_only:
        checks.append(("Offsets = the frozen train offsets (SHA-256), all 25 outputs",
                       len(off) == 25 and hashlib.sha256((out / "offsets.csv").read_bytes()).hexdigest()
                       == sc.get("offsets_sha256"), f"{len(off)} outputs"))
    else:
        checks.append(("Offsets learned on train only, all 25 outputs",
                       len(off) == 25 and set(d[d.partition == "val"].coord_id).isdisjoint(set(train_off.coord_id)),
                       f"{len(off)} outputs, {len(train_off)} train coordinates"))
    n_ok = int((man.status == "ok").sum())
    typed = man.status.isin([S.F_NO_SERIES, S.F_NO_DISC, S.F_NO_TARGET, S.F_NO_OFFSET,
                             "centre outside image"])
    checks.append(("Every annotated train/val label has an nnU-Net crop or a typed failure",
                   len(man) == len(targets) and bool(((man.status == "ok") | typed).all()),
                   f"{n_ok} crops, {int(typed.sum())} typed failures, {len(targets)} labels"))
    okm = man[man.status == "ok"]
    checks.append(("Crop pixels written for every crop", bool(okm.crop_file.notna().all()),
                   f"{int(okm.crop_file.notna().sum())} / {len(okm)}"))

    # ---- report ----
    pd.set_option("display.width", 200)
    v = d[d.partition == "val"]
    print("\nValidation: distance from RSNA coordinate to nnU-Net centre (mm), by condition x level")
    vb = bylev[bylev.partition == "val"]
    print(vb.pivot(index="condition", columns="level", values="median_mm").round(1).to_string())
    print("\nValidation: % of coordinates with any failure")
    print(vb.pivot(index="condition", columns="level", values="pct_any_failure").round(1).to_string())
    print("\nValidation failure types:")
    print(v.failure.fillna("ok").value_counts().to_string())
    print("\nValidation by centroid sequence (median mm, % level shift):")
    print(v.groupby("centroid_sequence").agg(median_mm=("dist_mm", "median"),
                                             pct_shift=("failure", lambda f: 100 * (f == S.F_LEVEL_SHIFT).mean()),
                                             n=("coord_id", "size")).round(1).to_string())
    if len(agree):
        print("\nT1 vs T2 disc centroid distance (mm), median by level:")
        print(agree.groupby("level").dist_mm.median().round(1).to_string())
    print(f"\nSeries with levels out of anatomical order: {int((~lo.level_order_ok).sum()) if len(lo) else 0}"
          f" of {len(lo)}; series with <5 discs: {int((lo.n_discs < 5).sum()) if len(lo) else 0}")
    print("\nCrop status:")
    print(man.status.value_counts().to_string())

    rng = np.random.default_rng(int(cc.get("review_seed", 42)))
    val_ids = sorted(set(ids["val"]) & set(man.study_id))
    review = sorted(rng.choice(val_ids, min(int(cc.get("review_n_studies", 12)), len(val_ids)),
                               replace=False).tolist()) if val_ids else []
    sheets = []
    try:
        sheets = make_sheets(images_root, v, man[man.partition == "val"], coords, chosen,
                             out / "sheets", review, int(cc.get("review_n_worst", 12)))
    except Exception as e:  # noqa: BLE001
        print(f"Sheets failed: {e!r}")

    print("\n" + "=" * 70 + "\nTASK 6 CHECKS\n" + "=" * 70)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({detail})")
    passed = all(ok for _, ok, _ in checks) and not args.limit
    vs = v.dist_mm.dropna()
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"limit": args.limit, "margin_mm": margin, "far_mm": far_mm,
                   "seg_root": str(seg_root),
                   "val_summary": {"n": int(len(v)), "median_mm": float(vs.median()) if len(vs) else None,
                                   "failures": v.failure.fillna("ok").value_counts().to_dict()},
                   "sheets": [str(s) for s in sheets],
                   "checks": [dict(name=n, passed=bool(o), detail=dd) for n, o, dd in checks]})
    print(f"\nTASK 6 {'PASSED' if passed else 'FAILED'}" + (" (--limit run)" if args.limit else ""))
    sys.exit(0 if passed else 1)


def find_run(cfg, name: str, marker: str) -> Path:
    """out_dir/<name> if it holds <marker>, else an attached Kaggle input ending in <name>."""
    local = Path(cfg["paths"]["out_dir"]) / name
    if (local / marker).exists():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")), name)
            if (h / marker).exists()]
    if not hits:
        sys.exit(f"{name} not found (looked for {marker}); attach the notebook output that has it")
    return hits[0]


def main_test(args, cfg):
    """Test crops: same centroids, centre rule and crop code as train/val, frozen offsets.
    With args.hidden, the studies of a competition-layout folder instead of the test partition."""
    import hashlib
    import shutil

    from pahs_lumbarai import hidden as H
    hid = getattr(args, "hidden", None)
    tag = "hidden" if hid else "test"
    sfx = H.HIDDEN_SUFFIX if hid else "_test"
    cc, sc = cfg["crops"], cfg["seg"]
    margin = float(cc["chosen_margin_mm"])
    out_px, neighbours = int(cc["out_px"]), int(cc["neighbours"])
    workers = args.workers or int(cc.get("workers", 4))
    manifest_path = ROOT / cfg["split"]["manifest"]
    if hid:
        images_root, desc_csv, hid_ids = H.hidden_source(hid)
        keep = set(hid_ids)
    else:
        root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
        if root is None:
            sys.exit("LumbarDISC not found")
        images_root, desc_csv = root / "train_images", root / "train_series_descriptions.csv"
        keep = set(studies(load_manifest(manifest_path), "test", allow_test=True))

    out = Path(cfg["paths"]["out_dir"]) / f"seg_crops_m{int(margin)}{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    seg_root = find_run(cfg, f"seg_lumbardisc{sfx}", "seg")
    t6 = find_run(cfg, f"seg_crops_m{int(margin)}", "offsets.csv")
    raw = (t6 / "offsets.csv").read_bytes()
    off_sha = hashlib.sha256(raw).hexdigest()
    (out / "offsets.csv").write_bytes(raw)
    offsets = pd.read_csv(out / "offsets.csv")
    off = {r.output: np.array([r.off_lr, r.off_ap, r.off_si]) for r in offsets.itertuples()}
    print(f"Segmentations: {seg_root}\nFrozen offsets: {t6 / 'offsets.csv'} ({off_sha[:12]}...)")
    if off_sha != sc.get("offsets_sha256"):
        sys.exit(f"{tag.upper()} CROPS FAILED: {t6 / 'offsets.csv'} is not the frozen train offsets file "
                 f"(SHA-256 {off_sha[:12]}..., expected {str(sc.get('offsets_sha256'))[:12]}...)")
    if (seg_root / "series_info.csv").is_file():
        shutil.copyfile(seg_root / "series_info.csv", out / "series_info.csv")

    desc = load_descriptions(desc_csv)
    desc = desc[desc.study_id.isin(keep)].copy()
    desc["sequence"] = desc.series_description.map(DESC_TO_SEQ)
    sag = desc[desc.sequence.isin(["sag_t1", "sag_t2"])].copy()
    sag["case"] = [S.case_name(a, b) for a, b in zip(sag.study_id, sag.series_id)]
    info = pd.read_csv(seg_root / "series_info.csv") if (seg_root / "series_info.csv").is_file() \
        else pd.DataFrame(columns=["case", "status"])
    seg_files = {f.name[:-7]: f for f in (seg_root / "seg").glob("*.nii.gz")}

    jobs = [(seg_files[c], int(st), int(se), sq) for c, st, se, sq in
            zip(sag.case, sag.study_id, sag.series_id, sag.sequence) if c in seg_files]
    print(f"Centroids of {len(jobs)} segmented {tag} series ...")
    cent = pd.DataFrame([r for rows in _pool_map(centroid_job, jobs, workers) for r in rows])
    cent.to_csv(out / "centroids.csv", index=False)
    chosen = pick_series(cent[cent.status == "ok"])
    cd = cent_dicts(cent)

    # every output of every test study (labels are not read)
    from pahs_lumbarai.constants import LABEL_COLS
    by_study = {}
    for s in sorted(keep):
        for o in LABEL_COLS:
            cond = o.rsplit("_", 2)[0]
            level = "_".join(o.split("_")[-2:])
            seq, sid = centroid_source(s, cond, chosen)
            base = dict(study_id=s, condition=cond, level=level, output=o,
                        sequence=S.TARGET_SEQUENCE[cond], centroid_sequence=seq,
                        centroid_series_id=sid, annotated=None, failure=None)
            centre = None
            if sid is None:
                base["failure"] = S.F_NO_SERIES
            else:
                centre, fail = S.centre_for(cd[(s, sid)], o, off)
                base["failure"] = fail
            by_study.setdefault(s, []).append(dict(row=base, centre=centre))
    crop_dir = out / "crops"
    jobs = []
    for s, items in sorted(by_study.items()):
        need = chosen_seq_needed(items)
        sbs = {seq: desc[(desc.study_id == s) & (desc.sequence == seq)].series_id.astype(int).tolist()
               for seq in ("sag_t1", "sag_t2", "ax_t2") if seq in need}
        jobs.append((str(images_root), s, items, sbs, margin, out_px, neighbours, str(crop_dir)))
    n_out = sum(len(v) for v in by_study.values())
    print(f"Cropping {n_out} outputs in {len(jobs)} {tag} studies ...")
    man = pd.DataFrame([r for rows in _pool_map(crop_study_job, jobs, workers) for r in rows])
    for c in [*MANIFEST_COLS, *EXTRA_COLS]:
        if c not in man.columns:
            man[c] = None
    man["partition"] = tag
    man = man[[*MANIFEST_COLS, *EXTRA_COLS, "partition"]].sort_values(["study_id", "output"])
    man.to_csv(out / "crop_manifest.csv", index=False)

    checks = []
    touched = set(man.study_id.astype(int)) | (set(cent.study_id.astype(int)) if len(cent) else set())
    checks.append((f"Only {tag} studies touched", touched <= keep, f"{len(touched - keep)} outside"))
    errs = set(info[info.status.astype(str).str.startswith("error")].case) if len(info) else set()
    segd = set(seg_files) & set(sag.case)
    missing = set(sag.case) - segd - errs
    checks.append((f"Every {tag} sagittal series segmented or listed with its error", not missing,
                   f"{len(segd)} segmented, {len(errs & set(sag.case))} errors, "
                   f"{len(missing)} missing of {len(sag)}"))
    want = sc.get("offsets_sha256")
    checks.append(("Offsets = the frozen train offsets (SHA-256), all 25 outputs",
                   off_sha == want and len(off) == 25, f"{len(off)} outputs, sha {off_sha[:12]}..., "
                   f"expected {str(want)[:12]}..."))
    typed = man.status.isin([S.F_NO_SERIES, S.F_NO_DISC, S.F_NO_TARGET, S.F_NO_OFFSET,
                             "centre outside image"])
    checks.append((f"Every {tag} study x output has an nnU-Net crop or a typed failure",
                   len(man) == n_out == 25 * len(keep) and bool(((man.status == "ok") | typed).all()),
                   f"{int((man.status == 'ok').sum())} crops, {int(typed.sum())} typed failures, "
                   f"{len(man)} rows of {25 * len(keep)}"))
    okm = man[man.status == "ok"]
    checks.append(("Crop pixels written for every crop", bool(okm.crop_file.notna().all()),
                   f"{int(okm.crop_file.notna().sum())} / {len(okm)}"))
    print("\nCrop status:\n" + man.status.value_counts().to_string())
    print("\n" + "=" * 70 + f"\n{tag.upper()} CROPS (TASK 6 CODE) CHECKS\n" + "=" * 70)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({detail})")
    passed = all(ok for _, ok, _ in checks)
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"test": not hid, "hidden": hid, "margin_mm": margin, "seg_root": str(seg_root),
                   "offsets_from": str(t6 / "offsets.csv"), "offsets_sha256": off_sha,
                   "checks": [dict(name=n, passed=bool(o), detail=dd) for n, o, dd in checks]})
    print(f"\n{tag.upper()} CROPS {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


def chosen_seq_needed(items) -> set:
    return {it["row"]["sequence"] for it in items if it["centre"] is not None}


if __name__ == "__main__":
    main()
