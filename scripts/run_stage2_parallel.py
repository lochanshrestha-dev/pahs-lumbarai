#!/usr/bin/env python3
"""Run several Stage 2 trainings on Kaggle's GPUs (T4 x2): runs are dealt to the
GPUs in turn, and each GPU works through its queue one run after another.

    python scripts/run_stage2_parallel.py --runs dwce:42 dwce:43 dwce:44 ce_ord:42 ... [--source coords]
    python scripts/run_stage2_parallel.py --runs dwce:42 coral:43 --smoke
    python scripts/run_stage2_parallel.py --arch vit --source nnunet --runs dwce:42 dwce:43   # Objective 7

Each run is scripts/train_stage2.py in its own process with CUDA_VISIBLE_DEVICES
set to its GPU, logging to out_dir/stage2/logs/<run>.log. A run gets whatever is
left of the session budget (--hours); a run that does not finish pauses and
resumes in the next session when this output is attached. Prints the end of
each log. Exit code 0 only if every run exits 0.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def queues(runs: list, n_gpu: int) -> list:
    """Deal runs to GPUs in turn: GPU g gets runs g, g + n, g + 2n, ..."""
    return [runs[g::n_gpu] for g in range(n_gpu)]


def run_name(spec: str, source: str, smoke: bool, arch: str = "b4") -> str:
    loss, seed = spec.split(":")
    mid = "" if arch == "b4" else f"{arch}_"
    return f"{'smoke_' if smoke else ''}{source}_{mid}{loss}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--runs", nargs="+", required=True, help="loss:seed, dealt to the GPUs in turn")
    ap.add_argument("--source", default="coords")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arch", default="b4", choices=("b4", "vit"))
    ap.add_argument("--hours", type=float, default=11.0, help="session budget, shared by each GPU's queue")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from pahs_lumbarai.config import load_config
    n_gpu = max(torch.cuda.device_count(), 1)
    if args.smoke and len(args.runs) > n_gpu:
        sys.exit(f"--smoke: {len(args.runs)} runs but {n_gpu} GPU(s)")
    if len(set(args.runs)) != len(args.runs):
        sys.exit("a run is listed twice")
    logs = Path(load_config(args.config)["paths"]["out_dir"]) / "stage2" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exits = {}

    def worker(gpu: int, specs: list):
        for spec in specs:
            loss, seed = spec.split(":")
            name = run_name(spec, args.source, args.smoke, args.arch)
            left = args.hours - (time.time() - t0) / 3600
            cmd = [sys.executable, str(ROOT / "scripts/train_stage2.py"), "--config", args.config,
                   "--loss", loss, "--seed", seed, "--source", args.source, "--arch", args.arch, "--hours", f"{left:.3f}"]
            if args.smoke:
                cmd.append("--smoke")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            print(f"[{(time.time() - t0) / 3600:.1f} h] start {name} on GPU {gpu} ({left:.1f} h left)", flush=True)
            with open(logs / f"{name}.log", "a") as f:
                exits[name] = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            print(f"[{(time.time() - t0) / 3600:.1f} h] end {name} (exit {exits[name]})", flush=True)

    plan = queues(args.runs, n_gpu)
    for g, q in enumerate(plan):
        print(f"GPU {g}: {', '.join(q)}", flush=True)
    threads = [threading.Thread(target=worker, args=(g, q)) for g, q in enumerate(plan) if q]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for spec in args.runs:
        name = run_name(spec, args.source, args.smoke, args.arch)
        lines = [l for l in (logs / f"{name}.log").read_text().splitlines()
                 if "Warning" not in l and "warn(" not in l]
        print(f"\n===== {name} (exit {exits.get(name)}) =====")
        print("\n".join(lines[-60:]))
    sys.exit(0 if all(v == 0 for v in exits.values()) and len(exits) == len(args.runs) else 1)


if __name__ == "__main__":
    main()
