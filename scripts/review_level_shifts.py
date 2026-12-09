#!/usr/bin/env python3
"""Task 6 follow-up (CPU): contact sheets of studies whose levels are shifted
between the RSNA coordinates and the nnU-Net segmentation, for the PI to classify
(transitional vertebra, nnU-Net error, RSNA labelling error).

    python scripts/review_level_shifts.py --config configs/phase1.yaml \
        [--partitions val] [--min-levels 4] [--per-page 10]

Inputs: LumbarDISC, the Task 6 segmentations (out_dir/seg_lumbardisc or the
kaggle-phase1-task6-seg output attached) and the Task 6 crop run's distances.csv
(out_dir/seg_crops_m<margin> or the kaggle-phase1-task6-crops output attached).
Train and validation only; the test partition is never read.

A study is listed if RSNA coordinates at ``min-levels`` or more distinct levels
are nearer another level's nnU-Net centre ("level shift" in Task 6). For each,
two panels: the midline slice (most canal voxels) of the sagittal T2 and T1
series that gave the Task 6 disc centroids, with the nnU-Net label map, the
nnU-Net level names, and the RSNA canal (T2) or foraminal (T1) coordinates
projected onto that slice. No level is renamed and nothing is recomputed: this
is for review only.

Outputs in out_dir/level_shift_review/:
  level_shift_review.csv   one row per study, with blank ``verdict`` and ``note``
                           columns for the PI
  sheets/<partition>_p<k>.png
  run_info.json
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
from pahs_lumbarai.dicom_io import normalise  # noqa: E402
from pahs_lumbarai.nnunet import spider  # noqa: E402
from pahs_lumbarai.qc import levels_sheet  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

ALLOWED = ("train", "val")
LEVEL_TEXT = {lv: lv.replace("_", "-").upper() for lv in LEVELS}
NAME_OF_LABEL = {**{v: n for v, n in zip(spider.VERTEBRAE, spider.LEVEL_NAMES)},
                 **{d: n for d, n in zip(spider.DISCS, spider.DISC_NAMES)},
                 12: "T12+", 13: "disc T12+"}
PANEL_CONDITIONS = {"sag_t2": ["spinal_canal_stenosis"],
                    "sag_t1": ["left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing"]}


def find_dir(cfg, local: Path, rel: str, needed: str, what: str) -> Path:
    if (local / needed).exists():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")), rel)
            if (h / needed).exists()]
    if not hits:
        sys.exit(f"{what} not found: attach it as a notebook input")
    return hits[0]


SHORT = {"spinal_canal_stenosis": "canal", "left_neural_foraminal_narrowing": "L foramen",
         "right_neural_foraminal_narrowing": "R foramen", "left_subarticular_stenosis": "L subart",
         "right_subarticular_stenosis": "R subart"}
# Patterns of the shifted conditions. nnU-Net gives one label map per sagittal series,
# used for both sides, so neither an nnU-Net error nor a transitional vertebra can
# shift one side alone: "one side only" points at the RSNA labels of that side.
# T2 centroids place canal and subarticular, T1 centroids the foramina.
P_ONE_SIDE = "one side only"
P_T2 = "T2-placed conditions only"
P_T1 = "T1-placed (foramina) only"
P_BOTH = "T1 and T2"


def shift_pattern(n_by: dict) -> str:
    hit = {c for c, n in n_by.items() if n > 0}
    t2 = {"spinal_canal_stenosis", "left_subarticular_stenosis", "right_subarticular_stenosis"}
    if len(hit) == 1 and not hit & {"spinal_canal_stenosis"}:
        return P_ONE_SIDE
    if hit <= t2:
        return P_T2
    if not hit & t2:
        return P_T1
    return P_BOTH


def select_studies(d: pd.DataFrame, min_levels: int) -> pd.DataFrame:
    """One row per study with shifted coordinates at >= min_levels distinct levels."""
    order = {lv: i for i, lv in enumerate(LEVELS)}
    sh = d[d.failure == S.F_LEVEL_SHIFT].copy()
    sh["step"] = sh.nearest_level.map(order) - sh.level.map(order)
    rows = []
    for (study, part), g in sh.groupby(["study_id", "partition"]):
        if g.level.nunique() < min_levels:
            continue
        all_c = d[d.study_id == study]
        by_seq = {}
        for seq in ("sag_t2", "sag_t1"):
            gs = g[g.centroid_sequence == seq]
            ns = (all_c.centroid_sequence == seq).sum()
            txt = f"{len(gs)}/{ns}"
            if len(gs):
                st_ = int(gs.step.mode().iloc[0])
                lv = gs[gs.step == st_].level.iloc[0]
                if 0 <= order[lv] + st_ < len(LEVELS):
                    txt += f", e.g. RSNA {LEVEL_TEXT[lv]} = nnU-Net {LEVEL_TEXT[LEVELS[order[lv] + st_]]}"
            by_seq[seq] = txt
        step = int(g.step.mode().iloc[0])
        mapping = "; ".join(f"RSNA {LEVEL_TEXT[lv]} = nnU-Net {LEVEL_TEXT[LEVELS[order[lv] + step]]}"
                            for lv in sorted(g.level.unique(), key=order.get)
                            if 0 <= order[lv] + step < len(LEVELS))
        n_by = {c: int((g.condition == c).sum()) for c in SHORT}
        rows.append(dict(study_id=int(study), partition=part, pattern=shift_pattern(n_by),
                         shifted_by_condition=" ".join(
                             f"{SHORT[c]} {n_by[c]}/{int((all_c.condition == c).sum())}" for c in SHORT),
                         n_levels_shifted=g.level.nunique(),
                         n_coords_shifted=len(g), n_coords=len(all_c), usual_step=step,
                         shifted_t2_centroid=by_seq["sag_t2"], shifted_t1_centroid=by_seq["sag_t1"],
                         mapping=mapping))
    cols = ["study_id", "partition", "pattern", "shifted_by_condition", "n_levels_shifted", "n_coords_shifted", "n_coords",
            "usual_step", "shifted_t2_centroid", "shifted_t1_centroid", "mapping"]
    return pd.DataFrame(rows, columns=cols).sort_values(["partition", "study_id"]).reset_index(drop=True)


def panel(images_root, seg_file, d_study, seq, series_id):
    """Midline slice of one sagittal series with the nnU-Net labels and RSNA points."""
    import SimpleITK as sitk

    st = S.main_stack(S.load_series_any_shape(images_root, int(d_study.study_id.iloc[0]), series_id))
    mask = S.mask_on_series(sitk.ReadImage(str(seg_file)), st)
    canal = (mask == spider.CANAL).reshape(len(mask), -1).sum(1)
    k = int(np.argmax(canal)) if canal.max() > 0 else len(mask) // 2
    img = normalise(st.volume)[k]
    m = mask[k]
    names = []
    for lab in [*spider.VERTEBRAE, *spider.DISCS, 12]:
        yx = np.argwhere(m == lab)
        if len(yx) == 0:
            continue
        y, x = yx.mean(0)
        names.append((float(yx[:, 1].min()) - 3, float(y), NAME_OF_LABEL[lab], lab))
    pts = []
    c = d_study[d_study.condition.isin(PANEL_CONDITIONS[seq]) & d_study.px.notna()]
    for r in c.itertuples():
        x, y = S.project_to_slice(st, k, (r.px, r.py, r.pz))
        side = "" if r.condition.startswith("spinal") else ("L " if r.condition.startswith("left") else "R ")
        mark = "*" if r.failure == S.F_LEVEL_SHIFT else ""
        pts.append((x, y, f"{side}{LEVEL_TEXT[r.level]}{mark}"))
    return dict(image=img, mask=m, names=names, points=pts), k, len(mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--partitions", default="val", help="comma-separated: val, train")
    ap.add_argument("--min-levels", type=int, default=4)
    ap.add_argument("--per-page", type=int, default=10)
    args = ap.parse_args()
    parts = [p.strip() for p in args.partitions.split(",") if p.strip()]
    if not set(parts) <= set(ALLOWED):
        sys.exit(f"partitions must be from {ALLOWED}; the test partition is never read")
    cfg = load_config(args.config)
    margin = int(float(cfg["crops"]["chosen_margin_mm"]))
    out_root = Path(cfg["paths"]["out_dir"])

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    images_root = root / "train_images"
    manifest_path = ROOT / cfg["split"]["manifest"]
    split = load_manifest(manifest_path)
    allowed_ids = {s: p for p in parts for s in studies(split, p)}

    seg_root = find_dir(cfg, out_root / "seg_lumbardisc", "seg_lumbardisc", "seg",
                        "Task 6 segmentations (kaggle-phase1-task6-seg output)")
    crop_root = find_dir(cfg, out_root / f"seg_crops_m{margin}", f"seg_crops_m{margin}",
                         "distances.csv", "Task 6 crop run (kaggle-phase1-task6-crops output)")
    print(f"Segmentations: {seg_root}\nTask 6 distances: {crop_root / 'distances.csv'}")
    d = pd.read_csv(crop_root / "distances.csv")
    d = d[d.partition.isin(parts) & d.study_id.isin(allowed_ids)]
    sel = select_studies(d, args.min_levels)
    print(f"Studies with >= {args.min_levels} levels shifted: "
          + ", ".join(f"{p} {int((sel.partition == p).sum())}" for p in parts))

    out = out_root / "level_shift_review"
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    seg_files = {f.name[:-7]: f for f in (seg_root / "seg").glob("*.nii.gz")}
    sel["sheet"], sel["t2_series"], sel["t1_series"], sel["error"] = "", "", "", ""
    sel["verdict"], sel["note"] = "", ""
    sheets = []
    for part in parts:
        ps = sel[sel.partition == part]
        for page, start in enumerate(range(0, len(ps), args.per_page), 1):
            panels = []
            name = f"{part}_p{page}.png"
            for i, r in ps.iloc[start:start + args.per_page].iterrows():
                ds = d[d.study_id == r.study_id]
                errs = []
                for seq in ("sag_t2", "sag_t1"):
                    sids = ds[ds.centroid_sequence == seq].centroid_series_id.dropna()
                    if sids.empty:
                        errs.append(f"{seq}: no centroid series")
                        continue
                    sid = int(sids.mode().iloc[0])
                    sel.at[i, f"{seq[-2:]}_series"] = str(sid)
                    try:
                        p, k, n = panel(images_root, seg_files[S.case_name(r.study_id, sid)],
                                        ds[ds.centroid_series_id == sid], seq, sid)
                        p["label"] = (f"{r.study_id} [{r.pattern}] "
                                      f"{'T2' if seq == 'sag_t2' else 'T1'} / {sid}, "
                                      f"slice {k + 1} of {n}\nshifted: "
                                      f"{r.shifted_t2_centroid if seq == 'sag_t2' else r.shifted_t1_centroid}")
                        panels.append(p)
                    except Exception as e:  # noqa: BLE001
                        errs.append(f"{seq}: {type(e).__name__}: {e}")
                sel.at[i, "sheet"] = name
                sel.at[i, "error"] = "; ".join(errs)
            if panels:
                sheets.append(levels_sheet(
                    panels, out / "sheets" / name,
                    f"Task 6 level shifts ({part}, page {page}): nnU-Net labels and RSNA coordinates "
                    f"(* = coordinate nearer another nnU-Net level)"))
    sel.to_csv(out / "level_shift_review.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 120)
    print("\nPatterns:\n" + sel.groupby("partition").pattern.value_counts().to_string())
    print("\n" + sel[["study_id", "partition", "pattern", "shifted_by_condition", "usual_step",
                      "shifted_t2_centroid", "shifted_t1_centroid", "mapping", "error"]].to_string(index=False))
    checks = [("Only train/validation studies read", bool(set(sel.partition) <= set(ALLOWED)),
               f"{sorted(set(sel.partition))}"),
              ("Every listed study drawn or its error listed",
               bool(((sel.sheet != "") | (sel.error != "")).all()), f"{len(sel)} studies, "
               f"{int((sel.error != '').sum())} with an error")]
    print("\n" + "=" * 70 + "\nLEVEL SHIFT REVIEW\n" + "=" * 70)
    for n_, ok, det in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {n_}  ({det})")
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"partitions": parts, "min_levels": args.min_levels, "seg_root": str(seg_root),
                   "distances": str(crop_root / "distances.csv"), "n_studies": int(len(sel)),
                   "sheets": [str(s) for s in sheets],
                   "checks": [dict(name=n_, passed=ok, detail=det) for n_, ok, det in checks]})
    sys.exit(0 if all(ok for _, ok, _ in checks) else 1)


if __name__ == "__main__":
    main()
