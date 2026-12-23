#!/usr/bin/env python3
"""Cropping vs localization, amendment 1 (CPU): inputs for arm 1S.

    python scripts/make_cropping_1s.py --config configs/phase1.yaml [--limit N]

docs/cropping_analysis_amendment1.md (signed by the PI, 23 Dec 2026). Arm 1S = arm 1's
whole-image view at exactly arm 3's slices. Train and validation only; there is no test
option.

Inputs: LumbarDISC; the Task 7 bundles (level_stacks_m30: arm 3's slices and crops); the
cropping Task 1 output (level_stacks_m30_cropping: arms 1 and 3L, for the checks and
sheets).

The slices are checked in two ways. (a) The series, slices and instance numbers written
for arm 1S are read back from the DICOM series used and compared with arm 3's manifest.
(b) Arm 3's crop is cut again from the slices arm 1S used, and must equal the saved arm 3
crop to within RECUT_MAX grey levels (rounding), which fails if a slice is not arm 3's.

Outputs in out_dir/level_stacks_m30_cropping_1s/ (Task 7 layout): stack_manifest.csv,
bundle_manifest.csv, stacks/<study>.npz, sheets/<study>.png, run_info.json
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import cropping as C, paths, seg_crops as S, slices as T  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run, read_csv_exact  # noqa: E402
from pahs_lumbarai.constants import LEVELS  # noqa: E402
from pahs_lumbarai.dicom_io import normalise  # noqa: E402
from pahs_lumbarai.parallel import pool_map  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402
from pahs_lumbarai.stage2_data import find_bundles  # noqa: E402

PARTITIONS = ("train", "val")
KEY = ["study_id", "level", "stack"]
# Everything that says which slices a stack holds; arm 1S must equal arm 3 in all of them.
SLICE_COLS = ["status", "series_id", "stack_no", "slice_index", "instance_number", "slice_indices",
              "n_slices_series"]
RECUT_MAX = 1          # grey levels of 255; fixed before the first run
# Amendment 1: the five lowest IDs of the 20 Task 1 review studies
SHEET_STUDIES = [259346069, 276432797, 395898502, 777619397, 1713964051]


def read(f):
    return read_csv_exact(f, low_memory=False)


def find_task1(cfg, margin):
    name = f"level_stacks_m{margin}_cropping"
    local = Path(cfg["paths"]["out_dir"]) / name
    if (local / "stack_manifest.csv").is_file():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")), name)
            if (h / "stack_manifest.csv").is_file()]
    if not hits:
        sys.exit(f"{name} not found: attach the kaggle-cropping-task1 output")
    return hits[0]


def study_job(job):
    """Arm 1S of one study, from arm 3's manifest rows."""
    images_root, study, t7_rows, p = job
    rows, arrays, loaded = [], {}, {}
    use = [r for r in t7_rows if r["status"] == "ok"]
    z3 = np.load(Path(p["t7_stacks"]) / f"{study}.npz") if use else {}
    f1 = Path(p["t1_stacks"]) / f"{study}.npz"
    z1 = np.load(f1) if f1.is_file() else {}
    for r in t7_rows:
        key = T.stack_key(r["level"], r["stack"], C.UNCROPPED_NN)
        row = dict(study_id=study, level=r["level"], stack=r["stack"], source=C.UNCROPPED_NN,
                   sequence=r["sequence"], status=r["status"], crop_key=None)
        rows.append(row)
        if r["status"] != "ok":
            continue
        sid, no = int(r["series_id"]), int(r["stack_no"])
        if sid not in loaded:
            loaded[sid] = [(s, normalise(s.volume)) for s in S.load_series_any_shape(images_root, study, sid)]
        st, vol = loaded[sid][no]
        idx = [None if int(j) < 0 else int(j) for j in r["slice_indices"].split(";")]
        mid = idx[len(idx) // 2]
        arr = C.whole_image(st, vol, idx, p["out_px"])
        # arm 3's crop, cut again from these slices
        if r["stack"] == "ax_t2":
            again, _, _ = T.cut_stack(st, vol, idx, np.array([r[f"centre_{a}_mm"] for a in "xyz"], float),
                                      p["margin"], p["out_px"])
        else:
            again, _, _ = S.crop_at(st, vol, mid, r["x"], r["y"], p["margin"], p["out_px"], p["neighbours"])
        recut = int(np.abs(again.astype(int) - z3[r["crop_key"]].astype(int)).max())
        a1 = T.stack_key(r["level"], r["stack"], C.UNCROPPED)
        same_as_arm1 = p["arm1"].get((study, r["level"], r["stack"])) == (sid, no, r["slice_indices"])
        arrays[key] = arr
        row.update(crop_key=key, pixel_mm=C.square_mm(st) / p["out_px"], series_id=sid,
                   stack_no=no, slice_index=mid,
                   instance_number=int(st.instance_numbers[mid]),
                   slice_indices=";".join("-1" if j is None else str(j) for j in idx),
                   n_slices_series=len(st.positions), rows=st.image_shape[0], cols=st.image_shape[1],
                   spacing_row=st.pixel_spacing[0], spacing_col=st.pixel_spacing[1], x=r["x"], y=r["y"],
                   n_blank=r["n_blank"], n_repeated=r["n_repeated"], recut_max_diff=recut,
                   arm1_same_slices=same_as_arm1,
                   arm1_identical=bool((arr == z1[a1]).all()) if same_as_arm1 else None)
    if arrays:
        f = Path(p["stack_dir"]) / f"{int(study)}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **arrays)
        with np.load(f) as back:                       # read back
            good = {k for k in back.files if (back[k] == arrays[k]).all()}
        for row in rows:
            if row["crop_key"] in good:
                row["crop_file"] = f.name
    return rows


def make_sheets(man, t7, t1, stack_dir, t7_dir, t1_dir, review, sheet_dir, p):
    made = []
    for s in review:
        images, boxes, reasons, labels = {}, {}, {}, {}
        for m, d in ((man, stack_dir), (t7, t7_dir / "stacks"), (t1, t1_dir / "stacks")):
            f = d / f"{s}.npz"
            z = np.load(f) if f.is_file() else {}
            for r in m[(m.study_id == s) & m.source.isin(C.ROW_NAMES_1S)].itertuples():
                k = (r.source, r.stack, r.level)
                if r.status != "ok":
                    reasons[k] = r.status
                    continue
                images[k] = z[r.crop_key][p["neighbours"]]
                labels[k] = f"slice {int(r.slice_index)}"
                if r.source == C.UNCROPPED_NN:
                    boxes[(r.stack, r.level)] = C.window_on_whole(
                        r.x, r.y, r.rows, r.cols, (r.spacing_row, r.spacing_col), p["margin"], p["out_px"])
        made.append(C.study_sheet(
            s, images, boxes, reasons, sheet_dir / f"{s}.png", C.ROW_NAMES_1S, C.UNCROPPED_NN,
            "Red box on arm 1S: the window that arms 3 and 3L show. Arms 1S, 3 and 3L use the same slice.",
            labels))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc = cfg["crops"]
    margin = float(cc["chosen_margin_mm"])
    out = Path(cfg["paths"]["out_dir"]) / f"level_stacks_m{int(margin)}_cropping_1s"
    out.mkdir(parents=True, exist_ok=True)
    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    manifest_path = ROOT / cfg["split"]["manifest"]
    split = load_manifest(manifest_path)
    partition_of = {int(s): q for q in PARTITIONS for s in studies(split, q)[:args.limit]}
    keep = set(partition_of)
    t7_dir, t1_dir = find_bundles(cfg), find_task1(cfg, int(margin))
    print(f"Task 7 bundles: {t7_dir}\nCropping Task 1: {t1_dir}")
    t7, t1 = read(t7_dir / "stack_manifest.csv"), read(t1_dir / "stack_manifest.csv")
    t7 = t7[t7.study_id.isin(keep) & (t7.source == "nnunet")]
    t1 = t1[t1.study_id.isin(keep)]
    t1_info = json.loads((t1_dir / "run_info.json").read_text())

    a1 = t1[(t1.source == C.UNCROPPED) & (t1.status == "ok")]
    arm1 = {(int(r.study_id), r.level, r.stack): (int(r.series_id), int(r.stack_no), r.slice_indices)
            for r in a1.itertuples()}
    stack_dir = out / "stacks"
    p = dict(margin=margin, out_px=int(cc["out_px"]), neighbours=int(cc["neighbours"]),
             stack_dir=str(stack_dir), t7_stacks=str(t7_dir / "stacks"), t1_stacks=str(t1_dir / "stacks"))
    jobs = []
    for s, g in t7.groupby("study_id"):
        s = int(s)
        jobs.append((str(root / "train_images"), s, g.to_dict("records"),
                     {**p, "arm1": {(s, lv, st): arm1.get((s, lv, st)) for lv in LEVELS for st in T.STACKS}}))
    print(f"Building arm 1S for {len(jobs)} studies ...", flush=True)
    man = pd.DataFrame([r for rows in pool_map(study_job, jobs, args.workers or int(cc.get("workers", 4)))
                        for r in rows])
    man["partition"] = man.study_id.map(partition_of)
    man = man.sort_values(KEY)
    man.to_csv(out / "stack_manifest.csv", index=False)
    bundle = (man.set_index(["study_id", "partition", "level", "source", "stack"]).crop_key
              .unstack("stack").reindex(columns=list(T.STACKS)).reset_index())
    bundle.columns.name = None
    bundle["n_stacks"] = bundle[list(T.STACKS)].notna().sum(axis=1)
    bundle.to_csv(out / "bundle_manifest.csv", index=False)

    # ---- checks, on the manifest as written
    man = read(out / "stack_manifest.csv")
    ok = man.status == "ok"
    checks = []

    def differ(other, cols):
        """Rows that differ between arm 1S and another table, and whether the keys match."""
        a, b = man.set_index(KEY)[cols].sort_index(), other.set_index(KEY)[cols].sort_index()
        if not a.index.equals(b.index):
            return None
        return int((~((a == b) | (a.isna() & b.isna()))).any(axis=1).sum())

    n_exp = len(keep) * len(LEVELS) * len(T.STACKS)
    dup = int(man.duplicated(KEY).sum())
    checks.append(("No test study touched (train and validation only)",
                   set(man.study_id) == keep and set(man.partition) <= set(PARTITIONS),
                   f"{len(set(man.study_id) - keep)} outside, {man.study_id.nunique()} of {len(keep)} studies"))
    checks.append(("Every study-level and stack present once", len(man) == n_exp and dup == 0,
                   f"{len(man)} of {n_exp}, {dup} duplicates"))
    sha7 = file_sha256(t7_dir / "stack_manifest.csv")
    checks.append(("Arm 3 manifest is the one Task 1 used", sha7 == t1_info["task7_stack_manifest_sha256"], sha7))
    bad = differ(t7, SLICE_COLS)
    checks.append(("Same series and same five slices as arm 3, and the same stacks missing", bad == 0,
                   f"{bad} differ of {len(man)}; {int(ok.sum())} stacks, {int((~ok).sum())} missing"))
    worst = man.recut_max_diff[ok]
    checks.append((f"Arm 3's crops cut again from arm 1S's slices match the saved ones (<= {RECUT_MAX} grey level)",
                   bool((worst <= RECUT_MAX).all()) and int(worst.notna().sum()) == int(ok.sum()),
                   f"largest difference {worst.max():.0f}; {int((worst == 0).sum())} exact, "
                   f"{int((worst > RECUT_MAX).sum())} over"))
    bad = differ(t1[t1.source == C.LOWRES], ["status", "pixel_mm"])
    checks.append(("Same pixel size as arm 3L for every stack", bad == 0, f"{bad} differ"))
    sh = man[ok & (man.arm1_same_slices.astype(str) == "True")]
    same = int((sh.arm1_identical.astype(str) == "True").sum())
    checks.append(("Image identical to arm 1's wherever arm 1 uses the same slices", same == len(sh) and len(sh) > 0,
                   f"{same} / {len(sh)}"))
    checks.append(("Pixels written and read back for every stack", bool(man[ok].crop_file.notna().all()),
                   f"{int(man[ok].crop_file.notna().sum())} / {int(ok.sum())}"))

    print("\nStatus by partition and stack:")
    print(man.groupby(["partition", "stack"]).status.value_counts().unstack(fill_value=0).to_string())
    print("\nSame five slices as arm 1 (%), by partition and stack:")
    m = man[ok].assign(s=man[ok].arm1_same_slices.astype(str) == "True")
    print((m.groupby(["partition", "stack"]).s.mean() * 100).round(1).unstack().to_string())

    val = {s for s, q in partition_of.items() if q == "val"}
    review = [s for s in SHEET_STUDIES if s in val] if not args.limit else sorted(val)[:5]
    sheets = make_sheets(man, t7, t1, stack_dir, t7_dir, t1_dir, review, out / "sheets", p)
    n_sheets = len(SHEET_STUDIES) if not args.limit else len(review)
    checks.append(("The five review sheets", len(sheets) == n_sheets, f"{len(sheets)}: {review}"))

    print("\n" + "=" * 70 + "\nCROPPING ANALYSIS, ARM 1S CHECKS (amendment 1)\n" + "=" * 70)
    for name, good, detail in checks:
        print(f"  [{'PASS' if good else 'MISMATCH'}] {name}  ({detail})")
    good = all(g for _, g, _ in checks)
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"limit": args.limit, "task7_dir": str(t7_dir), "task1_dir": str(t1_dir),
                   "task7_stack_manifest_sha256": sha7,
                   "task1_stack_manifest_sha256": file_sha256(t1_dir / "stack_manifest.csv"),
                   "task1_commit": t1_info["git"]["commit"], "review_studies": review,
                   "checks": [dict(name=n, passed=bool(g), detail=d) for n, g, d in checks]})
    if args.limit:
        print("\n--limit run: not the build")
        sys.exit(0 if good else 1)
    print(f"\nARM 1S {'PASSED (automatic checks; PI review of the 5 sheets pending)' if good else 'FAILED'}")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
