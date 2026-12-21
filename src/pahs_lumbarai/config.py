"""YAML configs and run logging.

Every run writes run_info.json next to its outputs: the resolved config, the
seed, the git commit (and whether the tree was dirty), the SHA-256 of the
split manifest, and library versions.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def file_sha256(path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "HEAD") or None,
            "dirty": bool(run("status", "--porcelain"))}


def versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "sklearn", "scipy", "torch", "timm", "monai", "nnunetv2", "pydicom"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    return out


def log_run(out_dir, cfg: dict, seed: int | None = None, manifest_path=None,
            extra: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed if seed is not None else cfg.get("seed"),
        "git": git_state(),
        "manifest": str(manifest_path) if manifest_path else None,
        "manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
        "config": cfg,
        "versions": versions(),
        **(extra or {}),
    }
    path = out / "run_info.json"
    path.write_text(json.dumps(info, indent=2, default=str))
    return path


def read_csv_exact(path, **kw):
    """pd.read_csv that turns every float back into exactly the value that was written.

    pandas >= 3 does this by default; pandas 2.x (the Kaggle image, 2.3.3 on 21 Dec 2026)
    parses about half of 17-digit floats one unit in the last place off unless
    float_precision="round_trip" is given, which made exact comparisons fail on Kaggle."""
    import pandas as pd
    if int(pd.__version__.split(".")[0]) < 3:
        kw.setdefault("float_precision", "round_trip")
    return pd.read_csv(path, **kw)
