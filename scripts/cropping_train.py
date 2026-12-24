#!/usr/bin/env python3
"""Cropping analysis, Task 3 (GPU): the 12 training runs, in Kaggle sessions.

    python scripts/cropping_train.py --session a
    python scripts/cropping_train.py --runs naive:44 uncropped:44      # resume after a time-out

Plan docs/cropping_analysis_plan.md and amendment 1: arms 1, 2, 3L and 1S, dwce, seeds
42 / 43 / 44, every setting as arm 3. Each run is the ordinary train_stage2.py command.

Before anything is trained (exit 2, nothing trained, if any fails):
* the Kaggle image, the GPUs and the torch, CUDA, timm and numpy versions equal the smoke run's;
* every arm of the session has 6,915 training and 1,480 validation items, the same
  study-levels and grades as arm 3. Checked again for its arm just before each run.
Failures (PI, 24 Dec 2026, before any training; rule below the signature of the plan):
* "model failure" (NaN loss or non-finite predictions) and poor scores stand as they are.
* "technical failure" (anything else that stops a run) is reported to the PI, who alone may
  approve a restart of the same seed. No score of such a run is printed or put in the report.
The queue goes on either way; nothing is retried here. A run that reaches the time budget is saved and marked "paused"; the trainer resumes it from last.pt
when that output is attached.

Writes stage2/<arm>_dwce_s<seed>/ as in Phase 2, with "environment" added to run_info.json,
and cropping_train/session_report.json (rewritten after every run).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import git_state, load_config, versions  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.split import load_manifest  # noqa: E402
from pahs_lumbarai.stage2_data import CROPPING_SOURCES, build_items, find_bundles  # noqa: E402

# kaggle-cropping-smoke v2 (24 Dec 2026), pinned to the image of v1; the same results as v1
SMOKE = {"image": "gcr.io/kaggle-gpu-images/python@s"
                  "ha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
         "gpu": "Tesla T4", "torch": "2.11.0+cu130", "cuda": "13.0", "timm": "1.0.30", "numpy": "2.1.3"}
SEEDS = (42, 43, 44)
# dealt to the two GPUs in turn, so each GPU trains one arm
SESSIONS = {"a": [f"{a}:{s}" for s in SEEDS for a in ("uncropped", "naive")],
            "b": [f"{a}:{s}" for s in SEEDS for a in ("nnunet_lowres", "uncropped_nnslices")]}
N_ITEMS = {"train": 6915, "val": 1480}
N_LABELS = 7286


def environment() -> dict:
    import timm
    import torch
    q = [x.strip() for x in subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip().splitlines()]
    drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.split()
    v = versions()
    return {"image": os.environ.get("KAGGLE_DOCKER_IMAGE"), "gpu": ", ".join(sorted(set(q))) or "none",
            "n_gpu": len(q), "driver": drv[0] if drv else None, "torch": torch.__version__,
            "cuda": torch.version.cuda, "timm": timm.__version__, "numpy": v["numpy"], "python": v["python"]}


def differences(env: dict) -> list:
    return [f"{k}: {env.get(k)} (smoke run {w})" for k, w in SMOKE.items() if env.get(k) != w]


def items_of(cfg, labels, manifest, source) -> dict:
    b = pd.read_csv(find_bundles(cfg, source=source) / "bundle_manifest.csv")
    return {p: build_items(b, labels, manifest, p, source, drop_unlabelled=p == "train") for p in N_ITEMS}


def item_problems(items: dict, ref: dict) -> list:
    """Counts as in arm 3, and the same study-levels and grades in the same order."""
    bad = []
    for p, n in N_ITEMS.items():
        if len(items[p]) != n:
            bad.append(f"{p} {len(items[p])} items, expected {n}")
        cols = ["study_id", "level", *[c for c in items[p].columns if c.startswith("y_")]]
        if not items[p][cols].reset_index(drop=True).equals(ref[p][cols].reset_index(drop=True)):
            bad.append(f"{p}: study-levels or grades differ from arm 3")
    return bad


def prediction_problems(df: pd.DataFrame, val: pd.DataFrame) -> list:
    """7,286 validation labels, each once, the annotated ones, nothing missing."""
    probs = [c for c in df.columns if c.startswith("prob_")]
    bad = []
    if len(df) != N_LABELS:
        bad.append(f"{len(df)} labels, expected {N_LABELS}")
    if df.duplicated(["study_id", "condition_level"]).any():
        bad.append("duplicated labels")
    if df.isna().any().any() or len(probs) != 3 or not np.isfinite(df[probs].to_numpy()).all():
        bad.append("missing values")
    want = {(int(r["study_id"]), f"{c[2:]}_{r['level']}", int(r[c])) for r in val.to_dict("records")
            for c in val.columns if c.startswith("y_") and r[c] >= 0}
    if {(int(a), b, int(c)) for a, b, c in zip(df.study_id, df.condition_level, df.true_label)} != want:
        bad.append("labels are not the annotated validation labels")
    return bad


def failure_kind(log: str) -> str:
    """Why a run with a non-zero exit stopped. Reads no score."""
    return "model failure" if "FloatingPointError" in log or "loss nan" in log else "technical failure"


def without_scores(log: str) -> list:
    """The log without its epoch lines (validation scores)."""
    return [x for x in log.splitlines() if not x.lstrip().startswith("epoch ") and "QWK" not in x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--session", choices=SESSIONS)
    ap.add_argument("--runs", nargs="+", help="arm:seed; resume only")
    ap.add_argument("--hours", type=float, default=11.0)
    args = ap.parse_args()
    specs = args.runs or SESSIONS.get(args.session)
    if not specs or not set(specs) <= {r for q in SESSIONS.values() for r in q} or len(set(specs)) != len(specs):
        sys.exit("give --session, or --runs from the 12 signed runs")
    cfg = load_config(args.config)
    base = Path(cfg["paths"]["out_dir"])
    out = base / "cropping_train"
    out.mkdir(parents=True, exist_ok=True)
    env = environment()
    rep = {"git": git_state(), "environment": env, "smoke_environment": SMOKE, "plan": specs, "items": {},
           "runs": {}, "stopped": None}
    lock, t0 = threading.Lock(), time.time()

    def save():
        (out / "session_report.json").write_text(json.dumps(rep, indent=2, default=str))

    def stop(why):
        rep["stopped"] = why
        save()
        print(f"\nSTOPPED BEFORE TRAINING: {why}", flush=True)
        sys.exit(2)

    for k, w in env.items():
        print(f"{k:8} {w}")
    if differences(env):
        stop("not the smoke run's environment: " + "; ".join(differences(env)))
    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    labels, manifest = load_labels(root / "train.csv"), load_manifest(ROOT / cfg["split"]["manifest"])
    ref = items_of(cfg, labels, manifest, "nnunet")

    def check(arm):
        it = items_of(cfg, labels, manifest, arm)
        return {p: len(x) for p, x in it.items()}, item_problems(it, ref)

    for arm in ("nnunet", *dict.fromkeys(s.split(":")[0] for s in specs)):
        n, bad = check(arm)
        rep["items"][arm] = dict(**n, problems=bad)
        print(f"items {arm}: train {n['train']}, val {n['val']} {'OK' if not bad else bad}", flush=True)
        if bad:
            stop(f"{arm}: {bad}")
    save()
    halt = threading.Event()

    def one(gpu, spec):
        arm, seed = spec.split(":")
        name = f"{arm}_dwce_s{seed}"
        with lock:
            n, bad = check(arm)
        if bad:
            halt.set()
            rep["stopped"] = f"{name}: {bad}"
            rep["runs"][name] = dict(status="not started", items=n, problems=bad)
            return
        left = args.hours - (time.time() - t0) / 3600
        cmd = [sys.executable, str(ROOT / "scripts/train_stage2.py"), "--config", args.config, "--loss", "dwce",
               "--seed", seed, "--source", arm, "--arch", "b4", "--hours", f"{left:.3f}"]
        print(f"[{(time.time() - t0) / 3600:.2f} h] start {name} on GPU {gpu}; items {n}", flush=True)
        log = out / f"{name}.log"
        with lock:                         # if the session is killed, the report still says it had started
            rep["runs"][name] = dict(status="running", items=n, gpu_index=gpu, environment=env)
            save()
        with open(log, "w") as f:
            code = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}, stdout=f,
                                  stderr=subprocess.STDOUT, cwd=ROOT).returncode
        r = dict(exit=code, items=n, gpu_index=gpu, environment=env, resumed="resumed at epoch" in log.read_text(),
                 session_hours=(time.time() - t0) / 3600)
        d = base / "stage2" / name
        try:
            info = json.loads((d / "run_info.json").read_text())
            info["environment"] = env
            (d / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
            if code:
                raise RuntimeError(f"exit code {code}")
            r.update(status="finished" if info["finished"] else "paused", hours=info["hours"],
                     prediction_problems=prediction_problems(pd.read_csv(d / "val_predictions.csv"), ref["val"]))
            if info["finished"]:
                h = pd.read_csv(d / "history.csv")
                r.update(best=info["best"], epochs=len(h), nan_loss_epochs=int(h.train_loss.isna().sum()))
        except Exception as e:  # noqa: BLE001  a failed run may have written nothing
            r.update(status=failure_kind(log.read_text()), error=f"{type(e).__name__}: {e}",
                     log_end=without_scores(log.read_text())[-15:])
        with lock:
            rep["runs"][name] = r
            save()
        print(f"[{(time.time() - t0) / 3600:.2f} h] end {name}: {r['status']} (exit {code})", flush=True)

    def worker(gpu, queue):
        for spec in queue:
            if halt.is_set():
                return
            one(gpu, spec)

    n_gpu = env["n_gpu"]
    threads = [threading.Thread(target=worker, args=(g, specs[g::n_gpu])) for g in range(n_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    save()
    for s in specs:
        name = "{}_dwce_s{}".format(*s.split(":"))
        r = rep["runs"].get(name, {"status": "not started"})
        print(f"\n===== {name}: {r['status']}; problems {r.get('prediction_problems')} =====")
        if (out / f"{name}.log").is_file():
            t = (out / f"{name}.log").read_text()
            print("\n".join((t.splitlines() if r["status"] == "finished" else without_scores(t))[-70:]))
    good = all(rep["runs"].get("{}_dwce_s{}".format(*s.split(":")), {}).get("status") == "finished"
               and not rep["runs"]["{}_dwce_s{}".format(*s.split(":"))]["prediction_problems"] for s in specs)
    print(f"\nSESSION {'COMPLETE: every run finished' if good else 'ENDED WITH RUNS TO REPORT'}", flush=True)
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert set(CROPPING_SOURCES) == {s.split(":")[0] for q in SESSIONS.values() for s in q}
    main()
