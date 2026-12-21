#!/usr/bin/env python3
"""Task 6, step 1 (GPU): run the frozen Task 5 nnU-Net on LumbarDISC sagittal series.

    python scripts/segment_lumbardisc.py --config configs/phase1.yaml [--limit N]

Train and validation studies only; the test partition is never read here (its
crops are cut at the end of Phase 1). Every Sagittal T1 and Sagittal T2/STIR
series is converted to a volume in LPS axis order (seg_crops.series_to_image,
the same reorientation SPIDER had for training) and segmented with the Task 5
model (fold 0, checkpoint_final; attach the kaggle-phase1-task5-train output).

With --test (end of Phase 1, after the PI's QC sign-off, 14 Dec 2026): the test
studies' sagittal series, same model and settings, into out_dir/seg_lumbardisc_test/.
Only series headers and pixels are read; no labels or coordinates.

With --hidden DIR (RSNA hidden test via Kaggle late submission, hidden-test plan
Amendment 1): the studies under DIR/test_images (series from
DIR/test_series_descriptions.csv), same model and settings, into
out_dir/seg_lumbardisc_hidden/. The model files are checked against the frozen
hashes (nnunet.model_sha256) first; no split manifest, no labels.

With --val-only (Objective 7 rehearsal F2, plan of 20 Dec 2026): the train/val path
restricted to the validation studies; nothing else changes.

Resumes across Kaggle sessions: segmentations already in out_dir, or in an
earlier session's output attached as an input, are kept and skipped. The run
stops starting new chunks after seg.hours and exits 0; run the notebook again
with this version's output attached until status.json says "finished".

Outputs in out_dir/seg_lumbardisc/:
  seg/<study>_<series>.nii.gz   label map, LPS, Task 5 classes (1-5 L1-L5, 6-10 discs, 11 canal)
  series_info.csv               one row per sagittal series: geometry, status
  status.json, run_info.json
"""
import argparse
import json
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from time import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pahs_lumbarai import hidden, paths, seg_crops  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.dicom_io import SEQUENCES, load_descriptions  # noqa: E402
from pahs_lumbarai.nnunet import run  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

PARTITIONS = ("train", "val")
SAGITTAL = {v: k for k, v in SEQUENCES.items() if k.startswith("sag")}


def convert(job):
    """DICOM series -> LPS NIfTI for nnU-Net. Never raises."""
    import SimpleITK as sitk
    images_root, study, series, seq, dest = job
    row = {"study_id": study, "series_id": series, "sequence": seq,
           "case": seg_crops.case_name(study, series)}
    try:
        stacks = seg_crops.load_series_any_shape(images_root, study, series)
        s = seg_crops.main_stack(stacks)
        img, geom = seg_crops.series_to_image(s)
        sitk.WriteImage(img, str(dest), useCompression=True)
        row.update(geom, n_stacks=len(stacks), rows=s.image_shape[0], cols=s.image_shape[1],
                   status="converted")
    except Exception as e:  # noqa: BLE001
        row["status"] = f"error: {type(e).__name__}: {e}"
    return row


def main():
    t0 = time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--limit", type=int, default=None, help="first N studies per partition")
    ap.add_argument("--device", default="cuda", help="cpu only for a local dry run")
    ap.add_argument("--test", action="store_true",
                    help="segment the test studies (end of Phase 1 only)")
    ap.add_argument("--hidden", default=None, metavar="DIR",
                    help="segment the studies in DIR/test_images (hidden-test submission)")
    ap.add_argument("--val-only", action="store_true",
                    help="train/val path on the validation studies only (Objective 7 rehearsal F2; I/O only)")
    args = ap.parse_args()
    if args.val_only and (args.test or args.hidden or args.limit):
        sys.exit("--val-only is the train/val path on validation only: no --test, --hidden or --limit")
    if (args.test or args.hidden) and args.limit:
        sys.exit("--test / --hidden run on every study, without --limit")
    if args.test and args.hidden:
        sys.exit("--test and --hidden are exclusive")
    cfg = load_config(args.config)
    nc, sc = cfg["nnunet"], cfg["seg"]
    out_name = "seg_lumbardisc" + ("_test" if args.test else hidden.HIDDEN_SUFFIX if args.hidden else "")
    parts = ("test",) if args.test else ("hidden",) if args.hidden else ("val",) if args.val_only else PARTITIONS
    out = Path(cfg["paths"]["out_dir"]) / out_name
    seg_dir = out / "seg"
    seg_dir.mkdir(parents=True, exist_ok=True)
    inputs = Path(nc.get("inputs_dir", "/kaggle/input"))

    manifest_path = ROOT / cfg["split"]["manifest"]
    if args.hidden:
        images_root, desc_csv, hid = hidden.hidden_source(args.hidden)
        ids = {"hidden": hid}
    else:
        root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
        if root is None:
            sys.exit("LumbarDISC not found")
        images_root, desc_csv = root / "train_images", root / "train_series_descriptions.csv"
        split = load_manifest(manifest_path)
        ids = {p: studies(split, p, allow_test=args.test) for p in parts}
    if args.limit:
        ids = {p: v[:args.limit] for p, v in ids.items()}
    keep = {s for v in ids.values() for s in v}
    desc = load_descriptions(desc_csv)
    sag = desc[desc.study_id.isin(keep) & desc.series_description.isin(SAGITTAL)].copy()
    sag["sequence"] = sag.series_description.map(SAGITTAL)
    sag["case"] = [seg_crops.case_name(a, b) for a, b in zip(sag.study_id, sag.series_id)]
    print(f"Studies: {', '.join(f'{p} {len(v)}' for p, v in ids.items())}; sagittal series {len(sag)}")

    # earlier sessions: copy their segmentations and series rows
    info_f = out / "series_info.csv"
    info = pd.read_csv(info_f) if info_f.is_file() else pd.DataFrame()
    if inputs.is_dir():
        for prev in run.find_all(inputs, f"{out_name}/seg"):
            if prev.resolve() == seg_dir.resolve():
                continue
            n = 0
            for f in prev.glob("*.nii.gz"):
                if not (seg_dir / f.name).is_file():
                    shutil.copyfile(f, seg_dir / f.name)
                    n += 1
            pi = prev.parent / "series_info.csv"
            if pi.is_file():
                info = pd.concat([info, pd.read_csv(pi)], ignore_index=True)
            print(f"Earlier session {prev}: {n} segmentations copied")
    if len(info):
        info = info.drop_duplicates("case", keep="last")

    done = {f.name[:-len(".nii.gz")] for f in seg_dir.glob("*.nii.gz")}
    failed = set(info[info.status.astype(str).str.startswith("error")].case) if len(info) else set()
    todo = sag[~sag.case.isin(done | failed)]
    print(f"Already segmented {len(done & set(sag.case))}, conversion errors {len(failed)}, "
          f"to do {len(todo)}")

    # model
    ds = run.dataset_name(nc["dataset_id"])
    conf, trainer = nc.get("configuration", "3d_fullres"), nc["trainer"]
    mdir = run.find_previous_results(inputs, ds, trainer, conf)
    if mdir is None:
        local = run.model_dir(Path(nc["work_dir"]) / "nnUNet_results", ds, trainer, conf)
        mdir = local if local.is_dir() else None
    folds = tuple(int(f) for f in nc["folds"])
    if mdir is None or any(run.fold_state(mdir / f"fold_{f}") != "final" for f in folds):
        sys.exit("Task 5 model not found: attach the kaggle-phase1-task5-train output")
    print(f"Model: {mdir} folds {folds}")
    if args.hidden:
        bad = hidden.check_model_hashes(mdir, nc["model_sha256"])
        if bad:
            sys.exit("HIDDEN SEGMENTATION STOPPED: nnU-Net model is not the frozen one: " + "; ".join(bad))
        print("Model files equal to the frozen hashes")

    hours = float(sc.get("hours", 10.5))
    chunk = int(sc.get("chunk", 60))
    workers = int(sc.get("workers", 4))
    rows = []
    if len(todo):
        run.install_trainer()
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True,
                                    use_mirroring=bool(sc.get("mirroring", True)),
                                    device=torch.device(args.device), allow_tqdm=False)
        predictor.initialize_from_trained_model_folder(str(mdir), use_folds=folds,
                                                       checkpoint_name="checkpoint_final.pth")
        tmp = Path(tempfile.mkdtemp(prefix="seg_in_"))
        jobs_all = list(todo.itertuples(index=False))
        for i in range(0, len(jobs_all), chunk):
            if (time() - t0) / 3600 > hours:
                print(f"Time budget of {hours} h reached; stopping before chunk {i // chunk + 1}")
                break
            part = jobs_all[i:i + chunk]
            jobs = [(str(images_root), int(r.study_id), int(r.series_id), r.sequence,
                     str(tmp / f"{r.case}_0000.nii.gz")) for r in part]
            with Pool(workers) as pool:
                conv = pool.map(convert, jobs)
            rows += conv
            ok = [c for c in conv if c["status"] == "converted"]
            if ok:
                def predict(inp, outp, n):
                    if n == 1:
                        # retry of one series: in-process, no worker processes. A dead
                        # nnU-Net worker could hang the run (test-crop run v3, 14 Dec 2026)
                        from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
                        img, props = SimpleITKIO().read_images(inp[0])
                        predictor.predict_single_npy_array(img, props, None, outp[0], False)
                        return
                    predictor.predict_from_files(inp, outp, save_probabilities=False, overwrite=False,
                                                 num_processes_preprocessing=n,
                                                 num_processes_segmentation_export=n)
                errs = run.predict_with_fallback(
                    predict, [c["case"] for c in ok], lambda k: tmp / f"{k}_0000.nii.gz",
                    lambda k: seg_dir / k, lambda k: (seg_dir / f"{k}.nii.gz").is_file())
                for c in ok:
                    if c["case"] in errs:
                        c["status"] = errs[c["case"]]
            for c in conv:
                (tmp / f"{c['case']}_0000.nii.gz").unlink(missing_ok=True)
                if c["status"] == "converted":
                    c["status"] = "segmented" if (seg_dir / f"{c['case']}.nii.gz").is_file() \
                        else "error: no segmentation written"
            n_done = len({f.name[:-7] for f in seg_dir.glob("*.nii.gz")} & set(sag.case))
            print(f"  chunk {i // chunk + 1}: {len(ok)} segmented; {n_done} / {len(sag)} in all; "
                  f"{(time() - t0) / 3600:.2f} h", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)

    info = pd.concat([info, pd.DataFrame(rows)], ignore_index=True)
    if len(info):
        info = info.drop_duplicates("case", keep="last")
    info.to_csv(info_f, index=False)
    done = {f.name[:-len(".nii.gz")] for f in seg_dir.glob("*.nii.gz")} & set(sag.case)
    errors = set(info[info.status.astype(str).str.startswith("error")].case) if len(info) else set()
    remaining = set(sag.case) - done - errors
    status = {"n_series": len(sag), "segmented": len(done), "conversion_or_seg_errors": len(errors),
              "remaining": len(remaining), "finished": not remaining,
              "hours": round((time() - t0) / 3600, 2), "model_dir": str(mdir),
              "studies": {p: len(v) for p, v in ids.items()}, "limit": args.limit}
    (out / "status.json").write_text(json.dumps(status, indent=2))
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path, extra={"status": status})
    print("\n" + "=" * 70 + "\nTASK 6 SEGMENTATION STATUS\n" + "=" * 70)
    for k, v in status.items():
        print(f"  {k}: {v}")
    if errors:
        print("\nErrors (first 10):")
        print(info[info.case.isin(errors)][["case", "status"]].head(10).to_string(index=False))
    print("\nFinished: next run make_seg_crops.py." if not remaining else
          "\nNot finished: save this version, then run again with its output attached.")


if __name__ == "__main__":
    main()
