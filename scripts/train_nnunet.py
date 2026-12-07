#!/usr/bin/env python3
"""Task 5, step 2 (GPU): train nnU-Net 3d_fullres on SPIDER, resuming across sessions.

    python scripts/train_nnunet.py --config configs/phase1.yaml [--fold 0]

Inputs (Kaggle): the output of the prep notebook (nnUNet_raw and
nnUNet_preprocessed from scripts/spider_to_nnunet.py), and, from the second
session on, this notebook's own earlier output (nnUNet_results).

Each session:
  1. mirrors the prep output into nnunet.link_dir (symlinks; not saved as output);
  2. copies the furthest-trained earlier model folder, if one is attached and
     none is in work_dir yet;
  3. runs ``nnUNetv2_train <id> 3d_fullres <fold> -tr nnUNetTrainer_PAHS250 --c``.
     The trainer pauses with checkpoint_latest.pth when the next epoch would end
     after nnunet.train_hours; the notebook then finishes normally so its output
     (work_dir/nnUNet_results) is saved for the next session;
  4. when the 250 epochs are done, nnU-Net validates the fold (on training-subset
     patients). If that was cut off, it is rerun here with --val.

Writes out_dir/task5_train/status.json (state, epochs done, exit code, hours)
and run_info.json. Exit code 0 when finished or cleanly paused, 1 on an error.
The held-out SPIDER evaluation is scripts/eval_spider.py.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from time import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.nnunet import run  # noqa: E402


def epochs_done(fold_dir: Path):
    import torch
    for name in ("final", "latest"):
        f = fold_dir / f"checkpoint_{name}.pth"
        if f.is_file():
            ck = torch.load(f, map_location="cpu", weights_only=False)
            return int(ck["current_epoch"])
    return 0


def train(cmd, env) -> int:
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        rc = p.wait()
    finally:
        try:                    # data-augmentation workers left behind by os._exit
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return rc


def main():
    t0 = time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--device", default="cuda", help="cpu only for a local dry run")
    args = ap.parse_args()
    cfg = load_config(args.config)
    nc = cfg["nnunet"]
    fold = args.fold if args.fold is not None else int(nc["folds"][0])
    ds = run.dataset_name(nc["dataset_id"])
    conf, trainer = nc.get("configuration", "3d_fullres"), nc["trainer"]
    out = Path(cfg["paths"]["out_dir"]) / "task5_train"
    out.mkdir(parents=True, exist_ok=True)

    import torch
    if args.device == "cuda":
        if not torch.cuda.is_available():
            sys.exit("No GPU. Kaggle: Settings -> Accelerator -> GPU T4.")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 1. prep output -> symlink mirror; results stay in work_dir (saved as output)
    inputs = Path(nc.get("inputs_dir", "/kaggle/input"))
    link = Path(nc.get("link_dir", "/tmp/pahs_nnunet"))
    env_dirs = {}
    for var in ("nnUNet_raw", "nnUNet_preprocessed"):
        local = Path(nc["work_dir"]) / var / ds
        src = local if local.is_dir() else run.find_input(inputs, f"{var}/{ds}")
        if src is None:
            sys.exit(f"{var}/{ds} not found: attach the output of the Task 5 prep notebook")
        n = run.link_tree(src, link / var / ds) if src != local else 0
        env_dirs[var] = str(src.parent if src == local else link / var)
        print(f"{var}: {src}" + (f" (mirrored, {n} files)" if n else ""))
    results = Path(nc["work_dir"]) / "nnUNet_results"
    results.mkdir(parents=True, exist_ok=True)
    env_dirs["nnUNet_results"] = str(results)
    os.environ.update(env_dirs)
    if not (Path(env_dirs["nnUNet_preprocessed"]) / ds / "splits_final.json").is_file():
        sys.exit("splits_final.json missing from the preprocessed folder: rerun the prep notebook")

    # 2. earlier session's model, if attached
    mdir = run.model_dir(results, ds, trainer, conf)
    fdir = mdir / f"fold_{fold}"
    if run.fold_state(fdir) == "none":
        prev = run.find_previous_results(inputs, ds, trainer, conf)
        if prev is not None:
            shutil.copytree(prev, mdir, dirs_exist_ok=True)
            print(f"Resuming from {prev} ({run.fold_state(fdir)} checkpoint)")
    print(f"Trainer installed at {run.install_trainer()}")

    env = os.environ.copy()
    env["nnUNet_n_proc_DA"] = str(nc.get("num_processes", 4))
    env["nnUNet_compile"] = "true" if nc.get("compile") else "false"
    base = ["nnUNetv2_train", str(nc["dataset_id"]), conf, str(fold), "-tr", trainer,
            "-device", args.device]
    rc = None
    start_state = run.fold_state(fdir)
    start_epoch = epochs_done(fdir)
    if start_state != "final":
        env["PAHS_NNUNET_STOP_AT"] = str(t0 + float(nc.get("train_hours", 10.5)) * 3600)
        rc = train([*base, "--c"], env)
    val_summary = fdir / "validation" / "summary.json"
    left_h = float(nc.get("session_hours", 11.75)) - (time() - t0) / 3600
    if run.fold_state(fdir) == "final" and not val_summary.is_file() and left_h > 1.0:
        rc = train([*base, "--val"], env)

    state = run.fold_state(fdir)
    status = {"fold": fold, "state_at_start": start_state, "epoch_at_start": start_epoch,
              "state": state, "epochs_done": epochs_done(fdir), "of_epochs": 250,
              "exit_code": rc, "paused": rc == run.EXIT_PAUSED,
              "fold_validation_done": val_summary.is_file(),
              "hours": round((time() - t0) / 3600, 2), "model_dir": str(mdir)}
    if val_summary.is_file():
        s = json.loads(val_summary.read_text())
        status["fold_validation_mean_dice"] = {k: round(v["Dice"], 4)
                                               for k, v in s.get("mean", {}).items()}
    (out / "status.json").write_text(json.dumps(status, indent=2))
    log_run(out, cfg, seed=int(nc.get("split_seed", 42)), extra={"status": status})

    print("\n" + "=" * 70 + "\nTASK 5 TRAINING STATUS\n" + "=" * 70)
    for k, v in status.items():
        print(f"  {k}: {v}")
    if state == "final" and status["fold_validation_done"]:
        print("\nTraining finished. Next: scripts/eval_spider.py (held-out SPIDER).")
        sys.exit(0)
    if status["paused"] or state == "final":
        print("\nNot finished. Save this version, then run the notebook again with this "
              "version's output attached; it resumes from checkpoint_latest.pth.")
        sys.exit(0)
    print("\nTraining stopped with an error (see the log above).")
    sys.exit(1)


if __name__ == "__main__":
    main()
