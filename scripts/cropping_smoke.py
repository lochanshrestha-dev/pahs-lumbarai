#!/usr/bin/env python3
"""Cropping analysis, Task 2 (GPU): smoke run.

    python scripts/cropping_smoke.py --config configs/phase1.yaml

1. Records the GPU, torch, CUDA, timm and numpy beside those logged on 16 Dec 2026.
2. Software check (plan, Task 2): arm 3 (nnunet), dwce, seed 42 is started with the
   ordinary training command on all the training data and stopped once step 100 of the
   first epoch is printed. The six losses must equal the 16 Dec log as printed.
   Tolerance: zero. If any differs: stop, nothing else is run.
3. The Phase 2 smoke checks (train_stage2.py --smoke: 50 / 20 studies, 2 epochs, the same
   seed twice) for every arm this analysis trains, and arm 3; one run per GPU.

Trains nothing else. Writes out_dir/cropping_smoke/smoke_report.json and logs.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pahs_lumbarai.config import git_state, load_config, versions  # noqa: E402

# outputs/phase2_task5/stage2/logs/nnunet_dwce_s42.log (550b86d, 16 Dec 2026)
WANT = {0: "2.2822", 20: "1.6721", 40: "1.3657", 60: "1.3699", 80: "1.7334", 100: "1.3598"}
HEAD = "nnunet_dwce_s42: cuda Tesla T4; train 6915 items, val 1480 items; class weights [0.429 2.08  5.317]"
DEC16 = {"gpu": "Tesla T4", "driver": "not logged", "torch": "2.11.0+cu130", "cuda": "13.0 (from the torch build)",
         "cudnn": "not logged", "timm": "not logged", "numpy": "2.1.3", "python": "3.13.16"}
ARMS = ("nnunet", "uncropped", "naive", "nnunet_lowres", "uncropped_nnslices")
STEP = re.compile(r"^\s*step (\d+): loss (\S+)\s*$")


def compare(lines: list) -> tuple[list, bool]:
    """[(step, 16 Dec, now, same)] on the printed text, and whether all six are identical."""
    got = {int(m[1]): m[2] for m in map(STEP.match, lines) if m}
    rows = [(s, w, got.get(s, "missing"), got.get(s) == w) for s, w in WANT.items()]
    return rows, all(r[3] for r in rows)


def environment() -> dict:
    import timm
    import torch
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    v = versions()
    return {"gpu": q[0].split(",")[0].strip() if q else "none", "n_gpu": len(q),
            "driver": q[0].split(",")[1].strip() if q else "none", "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "timm": timm.__version__,
            "numpy": v["numpy"], "python": v["python"]}


def command(config, source, *extra):
    """The command scripts/run_stage2_parallel.py gives for dwce, seed 42."""
    return [sys.executable, str(ROOT / "scripts/train_stage2.py"), "--config", config, "--loss", "dwce",
            "--seed", "42", "--source", source, "--arch", "b4", "--hours", "11.000", *extra]


def until_step(cmd, env, log: Path, last_step: int, limit_s: float) -> list:
    """Run cmd; stop it (and its workers) once last_step is printed, or at the time limit."""
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
        t0 = time.time()
        while p.poll() is None and time.time() - t0 < limit_s:
            if any((m := STEP.match(x)) and int(m[1]) >= last_step for x in log.read_text().splitlines()):
                break
            time.sleep(0.5)
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    return log.read_text().splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = Path(cfg["paths"]["out_dir"])
    out = base / "cropping_smoke"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rep = {"git": git_state(), "environment": environment(), "environment_16dec": DEC16}

    def finish(ok, why):
        rep.update(passed=ok, result=why, gpu_session_minutes=(time.time() - t0) / 60)
        (out / "smoke_report.json").write_text(json.dumps(rep, indent=2))
        print(f"\nCROPPING TASK 2 SMOKE RUN {'PASSED' if ok else 'FAILED'}: {why}", flush=True)
        sys.exit(0 if ok else 1)

    env = rep["environment"]
    print(f"\n{'':8} {'16 Dec':30} now")
    for k, w in DEC16.items():
        print(f"{k:8} {w:30} {env[k]}")
    if env["gpu"] != "Tesla T4":
        finish(False, f"GPU is {env['gpu']}, not a Tesla T4; nothing was run")
    first = base / "stage2/nnunet_dwce_s42"
    if first.exists():
        finish(False, f"{first} already exists; the check must start from nothing")

    lines = until_step(command(args.config, "nnunet"), {**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                       out / "software_check.log", max(WANT), 1800)
    print("\n" + "\n".join(lines[-20:]))
    rows, same = compare(lines)
    fresh = HEAD in lines and not any("resum" in x for x in lines)
    rep["software_check"] = dict(rows=[dict(step=s, dec16=w, now=g, same=x) for s, w, g, x in rows],
                                 same_run_header=HEAD in lines, started_fresh=fresh, passed=same and fresh)
    if first.exists() and not any(first.iterdir()):
        first.rmdir()
    print("\nSOFTWARE CHECK: arm 3, seed 42 (tolerance zero, 4 decimals as printed)")
    print(f"  {'step':>4}  16 Dec   now")
    for s, w, g, x in rows:
        print(f"  {s:>4}  {w}   {g}   {'same' if x else 'DIFFERENT'}")
    if not (same and fresh):
        finish(False, "software check: " + ("losses differ" if not same else "not the same run (header or resume)"))

    print("\nPHASE 2 SMOKE CHECKS, seed 42, dwce, every arm", flush=True)
    n = max(env["n_gpu"], 1)
    rep["smoke"] = {}
    for i in range(0, len(ARMS), n):
        ps = []
        for g, arm in enumerate(ARMS[i:i + n]):
            f = open(out / f"smoke_{arm}.log", "w")
            ps.append((arm, f, subprocess.Popen(command(args.config, arm, "--smoke"), cwd=ROOT, stdout=f,
                                                stderr=subprocess.STDOUT,
                                                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})))
        for arm, f, p in ps:
            code = p.wait()
            f.close()
            info = base / f"stage2/smoke_{arm}_dwce_s42/run_info.json"
            checks = json.loads(info.read_text())["checks"] if info.is_file() else []
            rep["smoke"][arm] = dict(exit=code, checks=checks,
                                     passed=code == 0 and bool(checks) and all(c["passed"] for c in checks))
            print(f"\n===== {arm} (exit {code}) =====")
            print("\n".join((out / f"smoke_{arm}.log").read_text().splitlines()[-22:]), flush=True)
    bad = [a for a in ARMS if not rep["smoke"][a]["passed"]]
    finish(not bad, "all six losses identical and every arm's smoke checks passed" if not bad
           else f"smoke checks failed for {bad}")


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
