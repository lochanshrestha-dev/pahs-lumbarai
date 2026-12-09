#!/usr/bin/env python3
"""Task 5 check (GPU): Dice of the trained nnU-Net on held-out SPIDER.

    python scripts/eval_spider.py --config configs/phase1.yaml

Predicts every held-out volume (SPIDER's own validation subset, in
nnUNet_raw/Dataset501_SPIDER/imagesTs; never trained on) with the finished
fold(s), then scores the prediction against the relabelled reference mask:

  * per-structure Dice per volume: L1-L5, L1-L2..L5-S1, canal, the two
    "other" classes. A structure absent from both is skipped, not scored 1.
    Field-of-view rule (PI, 9 Dec 2026): a structure absent from the reference
    whose prediction touches the edge of the volume is not scored either
    (dice.fov_cut). Headline means are also reported without the rule
    ("as scored"); the checks use the rule.
  * vertebrae = mean of the five L1-L5 Dice means; discs = mean of the five
    disc means. Also by sequence (T1, T2, T2 SPACE; LumbarDISC has no SPACE).
  * boundary surface Dice per disc level (PI, 9 Dec 2026): normalised surface
    Dice at 1 mm of the disc and vertebra endplate surfaces facing each other
    (dice.boundary_surface_dice), averaged. L5-S1 is scored on the L5 side
    (SPIDER has no S1). This is the fallback criterion.
  * band Dice (PI, 7 Dec 2026; reported only since 9 Dec): Dice within +/-2 mm
    of where the reference disc touches a vertebra. A one-pixel shift of the
    reference scores 0.79-0.82 on it, so it cannot carry a 0.85 threshold.

Checks:
  * every held-out volume predicted and scored
  * vertebrae Dice near 0.92 and disc Dice near 0.86 (within nnunet.dice_tolerance)
  * boundary surface Dice >= 0.85 at every disc level; below that the pre-registered
    SPINEPS-style fallback is triggered (protocol v5), here, not later

Outputs in out_dir/task5_eval/: dice_per_case.csv, boundary_per_case.csv,
dice_summary.csv, boundary_summary.csv, sheets/*.png, run_info.json; predictions
in pred_heldout/.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import THRESHOLDS  # noqa: E402
from pahs_lumbarai.nnunet import dice as D  # noqa: E402
from pahs_lumbarai.nnunet import run, spider  # noqa: E402


def score_case(job):
    import SimpleITK as sitk
    case_id, pred_f, ref_f, band_mm, tol_mm, near_mm = job
    p_img, r_img = sitk.ReadImage(str(pred_f)), sitk.ReadImage(str(ref_f))
    if p_img.GetSize() != r_img.GetSize() or not np.allclose(p_img.GetSpacing(), r_img.GetSpacing(), atol=1e-4):
        raise ValueError(f"{case_id}: prediction and reference grids differ")
    pred, ref = sitk.GetArrayFromImage(p_img), sitk.GetArrayFromImage(r_img)
    spacing = tuple(reversed(r_img.GetSpacing()))          # numpy axis order
    pid, seq = case_id.split("_", 2)[1:]
    base = {"case_id": case_id, "patient": int(pid), "sequence": seq}
    rows = []
    for t in range(1, len(spider.TARGET_LABELS)):
        d, cut = D.dice(pred, ref, t), D.fov_cut(pred, ref, t)
        rows.append({**base, "label": t, "structure": spider.TARGET_LABELS[t],
                     "in_reference": bool((ref == t).any()), "in_prediction": bool((pred == t).any()),
                     "fov_cut": cut, "dice_as_scored": d, "dice": float("nan") if cut else d})
    brows = []
    for disc, (above, below) in spider.DISC_NEIGHBOURS.items():
        b = D.boundary_dice(pred, ref, disc, above, below, spacing, band_mm)
        n = D.boundary_surface_dice(pred, ref, disc, above, below, spacing, tol_mm, near_mm)
        brows.append({**base, "level": spider.TARGET_LABELS[disc], **b,
                      **{f"nsd_{k}" if k != "nsd" else k: v for k, v in n.items()}})
    return rows, brows


def summarise(per_case: pd.DataFrame, col: str = "dice") -> pd.DataFrame:
    g = per_case.dropna(subset=[col]).groupby(["sequence_group", "structure"])[col]
    return g.agg(["mean", "std", "median", "min", "count"]).reset_index()


def group_means(summ: pd.DataFrame, group: str) -> dict:
    s = summ[summ.sequence_group == group].set_index("structure")["mean"]
    vert = [spider.TARGET_LABELS[t] for t in spider.VERTEBRAE]
    disc = [spider.TARGET_LABELS[t] for t in spider.DISCS]
    return {"vertebrae": float(s.reindex(vert).mean()), "discs": float(s.reindex(disc).mean()),
            "canal": float(s.get("canal", np.nan))}


def overlay_sheet(cases, pred_dir, ref_dir, img_dir, path, title):
    """Mid-sagittal slice per volume: image, reference, prediction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import SimpleITK as sitk
    cmap = plt.get_cmap("tab20", 14)        # one colour per class, 0..13
    fig, axes = plt.subplots(len(cases), 3, figsize=(7.5, 2.6 * len(cases)), squeeze=False)
    for ax_row, (cid, note) in zip(axes, cases):
        im = sitk.ReadImage(str(img_dir / f"{cid}_0000.nii.gz"))
        img = sitk.GetArrayFromImage(im)
        aspect = im.GetSpacing()[2] / im.GetSpacing()[1]                # S-I mm / A-P mm
        ref = sitk.GetArrayFromImage(sitk.ReadImage(str(ref_dir / f"{cid}.nii.gz")))
        pr = sitk.GetArrayFromImage(sitk.ReadImage(str(pred_dir / f"{cid}.nii.gz")))
        canal = np.nonzero((ref == spider.CANAL).any(axis=(0, 1)))[0]
        x = int(np.median(canal)) if canal.size else img.shape[2] // 2   # LR axis = numpy 2
        sl = [np.flipud(a[:, :, x]) for a in (img, ref, pr)]          # superior at the top
        lo, hi = np.percentile(sl[0], [1, 99])
        for ax, a, name in zip(ax_row, sl, ("image", "reference", "prediction")):
            ax.imshow(sl[0], cmap="gray", vmin=lo, vmax=hi, aspect=aspect)
            if name != "image":
                ax.imshow(np.ma.masked_equal(a, 0), cmap=cmap, vmin=-0.5, vmax=13.5, alpha=0.45,
                          aspect=aspect, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{cid} {note}" if name == "image" else name, fontsize=7)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=cmap(t), label=spider.TARGET_LABELS[t]) for t in range(1, 14)],
               loc="lower center", ncol=7, fontsize=6, frameon=False)
    fig.suptitle(title + " (anterior left, superior up)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--device", default="cuda", help="cpu only for a local dry run")
    ap.add_argument("--pred-dir", default=None,
                    help="score existing held-out predictions (no model, no GPU)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    nc = cfg["nnunet"]
    ds = run.dataset_name(nc["dataset_id"])
    conf, trainer = nc.get("configuration", "3d_fullres"), nc["trainer"]
    folds = tuple(int(f) for f in nc["folds"])
    out = Path(cfg["paths"]["out_dir"]) / "task5_eval"
    out.mkdir(parents=True, exist_ok=True)
    inputs = Path(nc.get("inputs_dir", "/kaggle/input"))

    pred_dir = Path(args.pred_dir) if args.pred_dir else Path(nc["work_dir"]) / "pred_heldout"
    mdir = run.model_dir(Path(nc["work_dir"]) / "nnUNet_results", ds, trainer, conf)
    if not all(run.fold_state(mdir / f"fold_{f}") == "final" for f in folds):
        prev = run.find_previous_results(inputs, ds, trainer, conf)
        if prev is not None:
            mdir = prev
    states = {f: run.fold_state(mdir / f"fold_{f}") for f in folds}
    if not args.pred_dir and any(s != "final" for s in states.values()):
        sys.exit(f"Training not finished ({states}); run scripts/train_nnunet.py first")
    raw = Path(nc["work_dir"]) / "nnUNet_raw" / ds
    if not (raw / "imagesTs").is_dir():
        raw = run.find_input(inputs, f"nnUNet_raw/{ds}")
    if raw is None or not (raw / "imagesTs").is_dir():
        sys.exit("held-out images not found: attach the Task 5 prep notebook output")
    img_dir, ref_dir = raw / "imagesTs", raw / "labelsTs"
    case_ids = sorted(p.name[: -len("_0000.nii.gz")] for p in img_dir.glob("*_0000.nii.gz"))
    print(f"Model: {mdir} folds {folds}\nHeld-out volumes: {len(case_ids)}")

    nproc = int(nc.get("num_processes", 4))
    if args.pred_dir:
        print(f"Scoring existing predictions in {pred_dir} (no inference)")
    else:
        pred_dir.mkdir(parents=True, exist_ok=True)
        run.install_trainer()
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                    device=torch.device(args.device), allow_tqdm=True)
        predictor.initialize_from_trained_model_folder(str(mdir), use_folds=folds,
                                                       checkpoint_name="checkpoint_final.pth")
        print(f"Test-time mirroring axes: {predictor.allowed_mirroring_axes}")
        predictor.predict_from_files(str(img_dir), str(pred_dir), save_probabilities=False,
                                     overwrite=False, num_processes_preprocessing=2,
                                     num_processes_segmentation_export=2)

    band_mm = float(nc.get("boundary_band_mm", 2.0))
    tol_mm = float(nc.get("boundary_nsd_tolerance_mm", 1.0))
    near_mm = float(nc.get("boundary_facing_mm", 3.0))
    jobs = [(c, pred_dir / f"{c}.nii.gz", ref_dir / f"{c}.nii.gz", band_mm, tol_mm, near_mm)
            for c in case_ids if (pred_dir / f"{c}.nii.gz").is_file()]
    with Pool(nproc) as pool:
        res = pool.map(score_case, jobs)
    per = pd.DataFrame([r for rows, _ in res for r in rows])
    bnd = pd.DataFrame([b for _, brows in res for b in brows])
    per.to_csv(out / "dice_per_case.csv", index=False)
    bnd.to_csv(out / "boundary_per_case.csv", index=False)

    groups = {"all": per.sequence.unique().tolist(), "t1_t2": ["t1", "t2"],
              "t1": ["t1"], "t2": ["t2"], "t2_SPACE": ["t2_SPACE"]}
    summ = pd.concat([summarise(per[per.sequence.isin(v)].assign(sequence_group=k))
                      for k, v in groups.items() if per.sequence.isin(v).any()])
    summ.to_csv(out / "dice_summary.csv", index=False)
    summ_raw = pd.concat([summarise(per[per.sequence.isin(v)].assign(sequence_group=k), "dice_as_scored")
                          for k, v in groups.items() if per.sequence.isin(v).any()])
    summ_raw.to_csv(out / "dice_summary_as_scored.csv", index=False)
    cut = per[per.fov_cut]
    levels = [spider.TARGET_LABELS[d] for d in spider.DISCS]
    bsum = (bnd.dropna(subset=["nsd"]).groupby("level")
            .agg(mean=("nsd", "mean"), std=("nsd", "std"), median=("nsd", "median"),
                 min=("nsd", "min"), n=("nsd", "size"), disc=("nsd_disc", "mean"),
                 above=("nsd_above", "mean"), below=("nsd_below", "mean"))
            .reindex(levels).reset_index())
    bsum.to_csv(out / "boundary_summary.csv", index=False)
    band = (bnd.dropna(subset=["boundary_dice"]).groupby("level")
            .agg(mean=("boundary_dice", "mean"), std=("boundary_dice", "std"),
                 min=("boundary_dice", "min"), n=("boundary_dice", "size"))
            .reindex(levels).reset_index())
    band.to_csv(out / "boundary_band_summary.csv", index=False)

    heads = {k: group_means(summ, k) for k in groups if (summ.sequence_group == k).any()}
    heads_raw = {k: group_means(summ_raw, k) for k in heads}
    pd.set_option("display.width", 200)
    print("\nHeld-out Dice by structure (mean over volumes):")
    print(summ.pivot(index="structure", columns="sequence_group", values="mean")
          .reindex([spider.TARGET_LABELS[t] for t in range(1, 14)]).round(3).to_string())
    print("\nHeadline means (field-of-view rule applied; used by the checks):")
    print(pd.DataFrame(heads).round(3).to_string())
    print("\nHeadline means as scored (no field-of-view rule):")
    print(pd.DataFrame(heads_raw).round(3).to_string())
    print(f"\nNot scored under the field-of-view rule: {len(cut)} structure(s)")
    if len(cut):
        print(cut[["case_id", "structure", "dice_as_scored"]].to_string(index=False))
    print(f"\nBoundary surface Dice per disc level ({tol_mm:g} mm tolerance; fallback criterion):")
    print(bsum.round(3).to_string(index=False))
    print(f"\nBand Dice per disc level (+/-{band_mm:g} mm; reported only):")
    print(band.round(3).to_string(index=False))

    # ---- sheets: 8 random held-out volumes and the 4 worst by boundary Dice ----
    rng = np.random.default_rng(42)
    pick = sorted(rng.choice(case_ids, min(8, len(case_ids)), replace=False).tolist())
    worst = (bnd.groupby("case_id").nsd.min().sort_values().head(4))
    sheets = []
    try:
        sheets.append(overlay_sheet([(c, "") for c in pick], pred_dir, ref_dir, img_dir,
                                    out / "sheets" / "heldout_random.png",
                                    "Held-out SPIDER, mid-sagittal: reference vs nnU-Net"))
        sheets.append(overlay_sheet([(c, f"min boundary NSD {v:.2f}") for c, v in worst.items()],
                                    pred_dir, ref_dir, img_dir,
                                    out / "sheets" / "heldout_worst_boundary.png",
                                    "Held-out SPIDER, lowest boundary surface Dice"))
    except Exception as e:  # noqa: BLE001
        print(f"Sheets failed: {e!r}")

    # ---- checks ----
    tgt, tol = nc["dice_targets"], float(nc.get("dice_tolerance", 0.02))
    thr = THRESHOLDS["boundary_dice_fallback"]
    h = heads["all"]
    low = bsum[bsum["mean"] < thr]
    checks = [
        ("Every held-out volume predicted and scored", len(jobs) == len(case_ids),
         f"{len(jobs)} / {len(case_ids)}"),
        (f"Vertebrae L1-L5 Dice near {tgt['vertebrae']} (>= {tgt['vertebrae'] - tol:.2f})",
         h["vertebrae"] >= tgt["vertebrae"] - tol, f"{h['vertebrae']:.3f}"),
        (f"Disc Dice near {tgt['discs']} (>= {tgt['discs'] - tol:.2f})",
         h["discs"] >= tgt["discs"] - tol, f"{h['discs']:.3f}"),
        (f"Boundary surface Dice ({tol_mm:g} mm) >= {thr} at every disc level (else SPINEPS-style fallback)",
         low.empty and bsum["mean"].notna().all(),
         "lowest " + ", ".join(f"{r.level} {r.mean:.3f}" for r in
                               bsum.nsmallest(2, "mean").itertuples())),
    ]
    print("\n" + "=" * 70 + "\nTASK 5 CHECKS (held-out SPIDER)\n" + "=" * 70)
    for name, good, detail in checks:
        print(f"  [{'PASS' if good else 'MISMATCH'}] {name}  ({detail})")
    if not low.empty:
        print(f"\nFALLBACK TRIGGERED: boundary surface Dice below {thr} at {low.level.tolist()}. "
              "Protocol v5: switch the Section 4.2 pathway to a SPINEPS-style segmenter. "
              "Stop and tell the PI.")
    passed = all(g for _, g, _ in checks)
    log_run(out, cfg, seed=int(nc.get("split_seed", 42)),
            extra={"model_dir": str(mdir), "folds": folds, "n_heldout": len(case_ids),
                   "headline": heads, "headline_as_scored": heads_raw,
                   "fov_cut": cut[["case_id", "structure"]].to_dict("records"), "boundary_nsd": bsum.round(4).to_dict("records"),
                   "boundary_band": band.round(4).to_dict("records"),
                   "pred_dir": str(pred_dir), "scored_only": bool(args.pred_dir),
                   "fallback_triggered": not low.empty, "sheets": [str(s) for s in sheets],
                   "checks": [dict(name=n, passed=bool(g), detail=d) for n, g, d in checks]})
    (out / "headline.json").write_text(json.dumps({"fov_rule": heads, "as_scored": heads_raw}, indent=2))
    print(f"\nTASK 5 {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
