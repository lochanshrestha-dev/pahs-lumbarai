#!/usr/bin/env python3
"""Run several Stage 2 trainings at once, one per GPU (Kaggle T4 x2: two runs).

    python scripts/run_stage2_parallel.py --runs dwce:42 corn:42 [--source coords] [--smoke]

Each run is scripts/train_stage2.py in its own process with CUDA_VISIBLE_DEVICES
set to one GPU, logging to out_dir/stage2/logs/<run>.log. Waits for all and
prints the end of each log. Exit code 0 only if every run exits 0.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--runs", nargs="+", required=True, help="loss:seed, one per GPU")
    ap.add_argument("--source", default="coords")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hours", type=float, default=11.0)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from pahs_lumbarai.config import load_config
    n_gpu = torch.cuda.device_count()
    if len(args.runs) > max(n_gpu, 1):
        sys.exit(f"{len(args.runs)} runs but {n_gpu} GPU(s)")
    logs = Path(load_config(args.config)["paths"]["out_dir"]) / "stage2" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs = []
    for gpu, spec in enumerate(args.runs):
        loss, seed = spec.split(":")
        name = f"{'smoke_' if args.smoke else ''}{args.source}_{loss}_s{seed}"
        cmd = [sys.executable, str(ROOT / "scripts/train_stage2.py"), "--config", args.config,
               "--loss", loss, "--seed", seed, "--source", args.source, "--hours", str(args.hours)]
        if args.smoke:
            cmd.append("--smoke")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        f = open(logs / f"{name}.log", "w")
        procs.append((name, subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT), f))
        print(f"started {name} on GPU {gpu}", flush=True)
    t0 = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(60)
        if int(time.time() - t0) % 1800 < 60:
            for name, _, _ in procs:
                tail = (logs / f"{name}.log").read_text().strip().splitlines()[-1:]
                print(f"  [{(time.time() - t0) / 3600:.1f} h] {name}: {tail[0] if tail else ''}", flush=True)
    ok = True
    for name, p, f in procs:
        f.close()
        print(f"\n===== {name} (exit {p.returncode}) =====")
        lines = [l for l in (logs / f"{name}.log").read_text().splitlines()
                 if "Warning" not in l and "warn(" not in l]
        print("\n".join(lines[-60:]))
        ok &= p.returncode == 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
