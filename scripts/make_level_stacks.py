#!/usr/bin/env python3
"""Task 7 (CPU): per-level Stage 2 input bundles (slice selection).

    python scripts/make_level_stacks.py --config configs/phase1.yaml [--limit N]

Inputs: LumbarDISC and the Task 6 crop run (out_dir/seg_crops_m<margin>, or the
kaggle-phase1-task6-crops output attached): its centroids.csv, its frozen
offsets.csv and its crop_manifest.csv (for the consistency check). Train and
validation only; test bundles are built at the end of Phase 1.

With --test (end of Phase 1, after the PI's QC sign-off, 14 Dec 2026): test bundles
into out_dir/level_stacks_m<margin>_test/, from the Task 6 test run
(seg_crops_m<margin>_test: test centroids, the frozen train offsets, test crop
manifest). Test coordinates are used only to cut the reference-pathway stacks;
no summaries, no sheets.

With --hidden DIR (hidden-test submission, plan Amendment 1): the same code on the
studies in DIR/test_images (series from DIR/test_series_descriptions.csv), from the
Task 6 hidden run (seg_crops_m<margin>_hidden), into out_dir/level_stacks_m<margin>_hidden/.
There are no coordinates, so every reference-pathway stack is a typed failure and only
the nnU-Net pathway is used. No manifest, no labels.

For every study x disc level and both pathways (nnunet, coords), four stacks
(slices.STACKS): midline sag T2, left and right parasagittal sag T1, level-matched
axial T2. See src/pahs_lumbarai/slices.py for the rules (PI, 9 Dec 2026).

Outputs in out_dir/level_stacks_m<margin>/:
  stack_manifest.csv   one row per study x level x source x stack: series, slices,
                       centre, axial block and angle, status, crop key
  bundle_manifest.csv  one row per study x level x source: the four crop keys and
                       which are present
  stacks/<study>.npz   uint8 [2*neighbours+1, out_px, out_px] per key
                       "<level>__<stack>__<source>"
  sheets/*.png, run_info.json

Checks:
  * only train and validation studies touched
  * every study x level x source x stack has a stack or a typed failure
  * every axial stack comes from one block (one orientation)
  * nnU-Net sagittal stacks sit on the same series, slice and centre as the Task 6
    crops of the same output (canal, left and right foramen)
  * crop pixels written for every stack
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import hidden as H, paths, seg_crops as S, slices as T  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import LEVELS  # noqa: E402
from pahs_lumbarai.coords_crops import load_coordinates, neighbour_indices  # noqa: E402
from pahs_lumbarai.dicom_io import SEQUENCES, load_descriptions, normalise, pixel_to_patient  # noqa: E402
from pahs_lumbarai.parallel import pool_map  # noqa: E402
from pahs_lumbarai.qc import crop_sheet, scout_sheet  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

PARTITIONS = ("train", "val")
DESC_TO_SEQ = {v: k for k, v in SEQUENCES.items()}
TYPED = {S.F_NO_SERIES, S.F_NO_DISC, S.F_NO_OFFSET, T.F_NO_TARGET, T.F_NO_AXIAL, T.F_NO_COORD,
         T.F_OUTSIDE}


def find_task6(cfg, margin: int, test: bool = False, suffix: str | None = None) -> Path:
    name = f"seg_crops_m{margin}" + (suffix if suffix is not None else "_test" if test else "")
    local = Path(cfg["paths"]["out_dir"]) / name
    if (local / "offsets.csv").is_file():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")),
                                    name) if (h / "offsets.csv").is_file()]
    if not hits:
        sys.exit(f"Task 6 crop run {name} not found: attach the notebook output that has it")
    return hits[0]


# ---------------------------------------------------------------- one study
def study_job(job):
    """Every stack of one study, both pathways. Never raises."""
    (images_root, study, series_by_seq, cents, centroid_src, off, coords, p) = job
    stacks = {}                                   # seq -> [(series_id, stack_no, Series, volume01)]
    for seq, sids in series_by_seq.items():
        for sid in sids:
            try:
                for no, st in enumerate(S.load_series_any_shape(images_root, study, sid)):
                    stacks.setdefault(seq, []).append((sid, no, st, normalise(st.volume)))
            except Exception as e:  # noqa: BLE001
                print(f"  {study}/{sid}: {type(e).__name__}: {e}")
    # RSNA coordinates in patient mm (reference pathway)
    pts = {}
    for c in coords:
        if c["output"] in pts:
            continue
        for seq_list in stacks.values():
            hit = next(((sid, no, st, v) for sid, no, st, v in seq_list
                        if sid == c["series_id"] and (st.instance_numbers == c["instance_number"]).sum() == 1),
                       None)
            if hit:
                k = hit[2].index_of_instance(c["instance_number"])
                pts[c["output"]] = dict(entry=hit, k=k, x=c["x"], y=c["y"],
                                        point=pixel_to_patient(hit[2], k, c["x"], c["y"]))
                break
    rows, arrays = [], {}
    half, out_px, nb = p["margin"], p["out_px"], p["neighbours"]

    def emit(level, stack, source, status, entry=None, indices=None, centre=None, arr=None, g=None,
             xy=None, extra=None):
        key = T.stack_key(level, stack, source)
        row = dict(study_id=study, level=level, stack=stack, source=source,
                   sequence=T.STACK_SEQUENCE[stack], status=status, crop_key=None)
        if entry is not None:
            sid, no, st, _ = entry
            mid = indices[len(indices) // 2]
            row.update(series_id=sid, stack_no=no, series_description=SEQUENCES[T.STACK_SEQUENCE[stack]],
                       slice_index=mid, instance_number=int(st.instance_numbers[mid]),
                       slice_indices=";".join("-1" if j is None else str(j) for j in indices),
                       n_slices_series=len(st.positions), rows=st.image_shape[0], cols=st.image_shape[1],
                       x=xy[0], y=xy[1], centre_x_mm=centre[0], centre_y_mm=centre[1],
                       centre_z_mm=centre[2], in_image=g["in_image"], clip_frac=g["clip_frac"])
        row.update(extra or {})
        if status == "ok":
            row["crop_key"] = key
            arrays[key] = arr
        rows.append(row)

    def sagittal(level, stack, source, entry, k, x, y, centre, extra):
        sid, no, st, vol = entry
        arr, g, n_clip = S.crop_at(st, vol, k, x, y, half, out_px, nb)
        idx, _ = neighbour_indices(st, k, nb)
        emit(level, stack, source, "ok" if g["in_image"] else T.F_OUTSIDE, entry, idx, centre, arr, g,
             (x, y), {**extra, "n_blank": n_clip, "n_repeated": 0})

    def axial(level, source, entry, block, pos, point, extra):
        sid, no, st, vol = entry
        idx, rep = T.block_stack(block, pos, nb)
        arr, g, xy = T.cut_stack(st, vol, idx, point, half, out_px)
        iops = st.iops if st.iops is not None else np.tile(st.iop, (len(st.ipp), 1))
        one = bool(all(np.allclose(iops[j], iops[idx[0]], atol=1e-3) for j in idx))
        emit(level, "ax_t2", source, "ok" if g["in_image"] else T.F_OUTSIDE, entry, idx, point, arr, g,
             xy, {**extra, "n_blank": 0, "n_repeated": rep, "block_size": len(block), "one_block": one,
                  "plane_dist_mm": T.plane_distance(st, idx[len(idx) // 2], point)})

    for level in LEVELS:
        disc = S.DISC_OF_LEVEL[level]
        # ---------- nnU-Net pathway
        for stack in T.STACKS:
            centres, src = [], None
            fail = None
            for cond in T.STACK_CONDITIONS[stack]:
                sid_c = centroid_src.get(cond)
                if sid_c is None:
                    fail = S.F_NO_SERIES
                    continue
                c, f = S.centre_for(cents[sid_c], f"{cond}_{level}", off)
                if c is None:
                    fail = f
                    continue
                centres.append(c)
                src = sid_c
            if not centres:
                emit(level, stack, "nnunet", fail or S.F_NO_DISC)
                continue
            centre = np.mean(centres, axis=0)
            extra = {"centroid_series_id": src}
            cands = stacks.get(T.STACK_SEQUENCE[stack], [])
            if not cands:
                emit(level, stack, "nnunet", T.F_NO_TARGET, extra=extra)
                continue
            if stack != "ax_t2":
                best = None
                for e in cands:
                    k, x, y, d = S.nearest_slice(e[2], centre)
                    if best is None or d < best[4]:
                        best = (e, k, x, y, d)
                e, k, x, y, d = best
                sagittal(level, stack, "nnunet", e, k, x, y, centre, {**extra, "plane_dist_mm": d})
            else:
                fr = S.level_frame(cents[src], disc)
                ch = T.choose_axial([((e[0], e[1]), e[2]) for e in cands], centre,
                                    None if fr is None else fr[2], p["axial_max_mm"], p["tie_deg"],
                                    p["gap_factor"])
                if ch is None:
                    emit(level, stack, "nnunet", T.F_NO_AXIAL, extra=extra)
                    continue
                e = next(e for e in cands if (e[0], e[1]) == ch["series_id"])
                axial(level, "nnunet", e, ch["block"], ch["centre_pos"], centre,
                      {**extra, "angle_deg": ch["angle_deg"]})
        # ---------- reference pathway (RSNA coordinates only)
        for stack in T.STACKS:
            got = [pts[f"{c}_{level}"] for c in T.STACK_CONDITIONS[stack] if f"{c}_{level}" in pts]
            if not got:
                emit(level, stack, "coords", T.F_NO_COORD)
                continue
            if stack != "ax_t2":
                q = got[0]
                sagittal(level, stack, "coords", q["entry"], q["k"], q["x"], q["y"], q["point"],
                         {"plane_dist_mm": 0.0})
            else:
                point = np.mean([q["point"] for q in got], axis=0)
                q = got[0]
                block, _ = T.block_of(q["entry"][2], q["k"], p["gap_factor"])
                d = [T.plane_distance(q["entry"][2], j, point) for j in block]
                axial(level, "coords", q["entry"], block, int(np.argmin(d)), point, {})
    if p["stack_dir"] is not None and arrays:
        f = Path(p["stack_dir"]) / f"{int(study)}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **arrays)
        for r in rows:
            if r["crop_key"] in arrays:
                r["crop_file"] = f.name
    return rows


# ---------------------------------------------------------------- sheets
def make_sheets(images_root, man, stack_dir, review, sheet_dir, neighbours, half):
    made = []
    centre = neighbours
    cache = {}

    def load(s):
        if s not in cache:
            f = Path(stack_dir) / f"{int(s)}.npz"
            cache[s] = dict(np.load(f)) if f.is_file() else {}
        return cache[s]

    names = {"sag_t2_mid": "midline sag T2", "sag_t1_left": "left parasagittal sag T1",
             "sag_t1_right": "right parasagittal sag T1", "ax_t2": "level-matched axial T2"}
    for source in T.SOURCES:
        for stack in T.STACKS:
            grid = []
            for s in review:
                arrs = load(s)
                grid.append([arrs[k][centre] if (k := T.stack_key(lv, stack, source)) in arrs else None
                             for lv in LEVELS])
            made.append(crop_sheet(grid, [str(s) for s in review],
                                   [lv.replace("_", "-").upper() for lv in LEVELS],
                                   sheet_dir / f"{source}_{stack}.png",
                                   f"Task 7 {names[stack]}, {source} pathway: centre slice, "
                                   f"{len(review)} random validation studies"))
    # scout: the nnU-Net axial planes drawn on the midline sagittal T2
    panels = []
    for s in review:
        try:
            pnl = T.scout_panel(images_root, man[(man.study_id == s) & (man.source == "nnunet")], half)
        except Exception as e:  # noqa: BLE001
            print(f"  scout {s}: {type(e).__name__}: {e}")
            continue
        if pnl:
            panels.append(pnl)
    if panels:
        made.append(scout_sheet(panels, sheet_dir / "nnunet_axial_scout.png",
                                "Task 7: chosen axial centre slice per level on the midline sagittal T2, "
                                "drawn over the crop's +/-30 mm (nnU-Net pathway)"))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--test", action="store_true",
                    help="test bundles (end of Phase 1 only): no summaries, no sheets")
    ap.add_argument("--hidden", default=None, metavar="DIR",
                    help="bundles for the studies in DIR/test_images (hidden-test submission)")
    ap.add_argument("--val-only", action="store_true",
                    help="train/val path on the validation studies only (Objective 7 rehearsal F2; I/O only)")
    args = ap.parse_args()
    if args.val_only and (args.test or args.hidden or args.limit):
        sys.exit("--val-only is the train/val path on validation only: no --test, --hidden or --limit")
    if (args.test or args.hidden) and args.limit:
        sys.exit("--test / --hidden run on every study, without --limit")
    if args.test and args.hidden:
        sys.exit("--test and --hidden are exclusive")
    final = bool(args.test or args.hidden)      # frozen end-of-phase path: no summaries, no sheets
    sfx = H.HIDDEN_SUFFIX if args.hidden else "_test" if args.test else ""
    parts = ("test",) if args.test else ("hidden",) if args.hidden else ("val",) if args.val_only else PARTITIONS
    cfg = load_config(args.config)
    cc, tc = cfg["crops"], cfg["slices"]
    margin = float(cc["chosen_margin_mm"])
    p = dict(margin=margin, out_px=int(cc["out_px"]), neighbours=int(cc["neighbours"]),
             axial_max_mm=float(tc["axial_max_mm"]), tie_deg=float(tc["angle_tie_deg"]),
             gap_factor=float(tc["block_gap_factor"]))
    workers = args.workers or int(cc.get("workers", 4))

    manifest_path = ROOT / cfg["split"]["manifest"]
    if args.hidden:
        images_root, desc_csv, hid = H.hidden_source(args.hidden)
        ids = {"hidden": hid}
    else:
        root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
        if root is None:
            sys.exit("LumbarDISC not found")
        images_root, desc_csv = root / "train_images", root / "train_series_descriptions.csv"
        split = load_manifest(manifest_path)
        ids = {q: studies(split, q, allow_test=args.test) for q in parts}
    if args.limit:
        ids = {q: v[:args.limit] for q, v in ids.items()}
    partition_of = {s: q for q, v in ids.items() for s in v}
    keep = set(partition_of)

    t6 = find_task6(cfg, int(margin), args.test, suffix=sfx)
    print(f"Task 6 run: {t6}")
    offsets = pd.read_csv(t6 / "offsets.csv")
    off = {r.output: np.array([r.off_lr, r.off_ap, r.off_si]) for r in offsets.itertuples()}
    cent = pd.read_csv(t6 / "centroids.csv")
    cent = cent[cent.study_id.isin(keep) & (cent.status == "ok")]
    chosen = S.pick_series(cent)
    cd = S.cent_dicts(cent)
    t6_man = pd.read_csv(t6 / "crop_manifest.csv", low_memory=False)

    desc = load_descriptions(desc_csv)
    desc = desc[desc.study_id.isin(keep)].copy()
    desc["sequence"] = desc.series_description.map(DESC_TO_SEQ)
    if args.hidden:                               # no coordinates exist for these studies
        coords = pd.DataFrame(columns=["study_id", "output", "series_id", "instance_number", "x", "y"])
    else:
        coords = load_coordinates(root / "train_label_coordinates.csv", desc)
        coords = coords[coords.study_id.isin(keep) & ~coords.placeholder]

    out = Path(cfg["paths"]["out_dir"]) / (f"level_stacks_m{int(margin)}" + sfx)
    stack_dir = out / "stacks"
    out.mkdir(parents=True, exist_ok=True)
    conds = {c for v in T.STACK_CONDITIONS.values() for c in v}
    jobs = []
    for s in sorted(keep):
        src = {c: S.centroid_source(s, c, chosen)[1] for c in conds}
        jobs.append((str(images_root), s,
                     {q: desc[(desc.study_id == s) & (desc.sequence == q)].series_id.astype(int).tolist()
                      for q in ("sag_t1", "sag_t2", "ax_t2")},
                     {sid: cd[(s, sid)] for sid in set(src.values()) if sid is not None},
                     src, off,
                     coords[coords.study_id == s][["output", "series_id", "instance_number", "x", "y"]]
                     .to_dict("records"),
                     {**p, "stack_dir": str(stack_dir)}))
    print(f"Building bundles for {len(jobs)} studies ...")
    man = pd.DataFrame([r for rows in pool_map(study_job, jobs, workers) for r in rows])
    man["partition"] = man.study_id.map(partition_of)
    man = man.sort_values(["study_id", "level", "source", "stack"])
    man.to_csv(out / "stack_manifest.csv", index=False)
    bundle = (man.set_index(["study_id", "partition", "level", "source", "stack"]).crop_key
              .unstack("stack").reindex(columns=list(T.STACKS)).reset_index())
    bundle.columns.name = None
    bundle["n_stacks"] = bundle[list(T.STACKS)].notna().sum(axis=1)
    bundle.to_csv(out / "bundle_manifest.csv", index=False)

    # ---- checks ----
    checks = []
    touched = set(man.study_id.astype(int))
    checks.append((f"Only {' and '.join(parts)} studies touched", touched <= keep,
                   f"{len(touched - keep)} outside"))
    off_sha = hashlib.sha256((t6 / "offsets.csv").read_bytes()).hexdigest()
    if final:
        want = cfg["seg"].get("offsets_sha256")
        checks.append(("Offsets = the frozen train offsets (SHA-256)", off_sha == want,
                       f"{off_sha[:12]}..., expected {str(want)[:12]}..."))
    n_exp = len(keep) * len(LEVELS) * len(T.SOURCES) * len(T.STACKS)
    typed = man.status.isin(TYPED | {"ok"})
    checks.append(("Every study x level x source x stack has a stack or a typed failure",
                   len(man) == n_exp and bool(typed.all()),
                   f"{int((man.status == 'ok').sum())} stacks, {int((man.status != 'ok').sum())} typed "
                   f"failures, {len(man)} rows of {n_exp}; untyped {int((~typed).sum())}"))
    ax = man[(man["stack"] == "ax_t2") & (man.status == "ok")]
    checks.append(("Every axial stack from one block", bool(ax.one_block.astype(bool).all()),
                   f"{int(ax.one_block.astype(bool).sum())} / {len(ax)}"))
    m6 = t6_man[(t6_man.status == "ok") & t6_man.study_id.isin(keep)]
    m6 = m6[m6.condition.isin([c for st in ("sag_t2_mid", "sag_t1_left", "sag_t1_right")
                               for c in T.STACK_CONDITIONS[st]])]
    stack_of = {c: st for st in ("sag_t2_mid", "sag_t1_left", "sag_t1_right") for c in T.STACK_CONDITIONS[st]}
    mine = man[(man.source == "nnunet") & (man.status == "ok")].set_index(["study_id", "level", "stack"])
    mism = 0
    for r in m6.itertuples():
        k = (int(r.study_id), r.level, stack_of[r.condition])
        if k not in mine.index:
            mism += 1
            continue
        a = mine.loc[k]
        if not (int(a.series_id) == int(r.series_id) and int(a.slice_index) == int(r.slice_index)
                and np.allclose([a.centre_x_mm, a.centre_y_mm, a.centre_z_mm],
                                [r.centre_x_mm, r.centre_y_mm, r.centre_z_mm], atol=1e-3)):
            mism += 1
    checks.append(("nnU-Net sagittal stacks = Task 6 crops (series, slice, centre)", mism == 0 and len(m6) > 0,
                   f"{len(m6) - mism} / {len(m6)} match"))
    okm = man[man.status == "ok"]
    checks.append(("Crop pixels written for every stack", bool(okm.crop_file.notna().all()),
                   f"{int(okm.crop_file.notna().sum())} / {len(okm)}"))

    if final:
        tag = "HIDDEN" if args.hidden else "TEST"
        print("\n" + "=" * 70 + f"\n{tag} BUNDLES (TASK 7 CODE) CHECKS\n" + "=" * 70)
        for name, ok, detail in checks:
            print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({detail})")
        passed = all(ok for _, ok, _ in checks)
        log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
                extra={"test": bool(args.test), "hidden": args.hidden, "task6_dir": str(t6),
                       "task6_offsets_sha256": off_sha,
                       "checks": [dict(name=n, passed=bool(o), detail=d) for n, o, d in checks]})
        print(f"\n{tag} BUNDLES {'PASSED' if passed else 'FAILED'}")
        sys.exit(0 if passed else 1)

    # ---- report ----
    pd.set_option("display.width", 200)
    print("\nStack status by source and stack (train + val):")
    print(man.groupby(["source", "stack"]).status.value_counts().unstack(fill_value=0).to_string())
    v = man[man.partition == "val"]
    vax = v[v["stack"] == "ax_t2"]
    print("\nValidation axial stacks: % ok by level")
    print((vax.assign(ok=vax.status == "ok").groupby(["source", "level"]).ok.mean() * 100)
          .round(1).unstack().to_string())
    a = vax[(vax.status == "ok") & (vax.source == "nnunet")]
    if len(a):
        print("\nValidation nnU-Net axial: angle to disc (deg), slice-to-centre distance (mm), "
              "% stacks with a repeated edge slice")
        print(a.groupby("level").agg(median_angle=("angle_deg", "median"),
                                     p90_angle=("angle_deg", lambda x: x.quantile(0.9)),
                                     median_dist=("plane_dist_mm", "median"),
                                     pct_repeat=("n_repeated", lambda x: 100 * (x > 0).mean()),
                                     n=("angle_deg", "size")).round(1).to_string())
    print("\nBundles with all four stacks, validation:")
    vb = bundle[bundle.partition == "val"]
    print((vb.groupby(["source", "level"]).n_stacks.apply(lambda x: 100 * (x == 4).mean()))
          .round(1).unstack().to_string())

    rng = np.random.default_rng(int(tc.get("review_seed", 42)))
    val_ids = sorted(set(ids["val"]) & touched)
    review = sorted(rng.choice(val_ids, min(int(tc.get("review_n_studies", 20)), len(val_ids)),
                               replace=False).tolist()) if val_ids else []
    sheets = []
    try:
        sheets = make_sheets(images_root, man, stack_dir, review, out / "sheets", p["neighbours"], margin)
    except Exception as e:  # noqa: BLE001
        print(f"Sheets failed: {e!r}")

    print("\n" + "=" * 70 + "\nTASK 7 CHECKS\n" + "=" * 70)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({detail})")
    passed = all(ok for _, ok, _ in checks) and not args.limit
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"limit": args.limit, "task6_dir": str(t6),
                   "task6_offsets_sha256": off_sha,
                   "review_studies": [int(s) for s in review], "sheets": [str(s) for s in sheets],
                   "checks": [dict(name=n, passed=bool(o), detail=d) for n, o, d in checks]})
    print("\nThe radiologist check (PI): the contact sheets in sheets/ for "
          f"{len(review)} random validation studies.")
    print(f"\nTASK 7 {'PASSED (automatic checks; PI review of the sheets pending)' if passed else 'FAILED'}"
          + (" (--limit run)" if args.limit else ""))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
