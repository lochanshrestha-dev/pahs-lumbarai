"""Compare metrics.rsna_weighted_log_loss with Kaggle's official RSNA 2024 metric.

The official code (Kaggle notebook metric/rsna-lumbar-metric-71549) is not kept in
this repository; pass the path to a .py file holding its `score` function, e.g.
extracted from `kaggle kernels pull metric/rsna-lumbar-metric-71549`.

Scores the saved validation predictions (annotated rows only), raw and with the
frozen temperatures, plus the 3-seed temperature-scaled average per arm.
Validation only; no test file is read.

    python scripts/check_official_metric.py --official official.py \
        --run nnunet_dwce_s42 outputs/phase2_task5/stage2/nnunet_dwce_s42/val_predictions.csv ... \
        --out-csv metric_check.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pahs_lumbarai import calibration, metrics

TEMPS = Path(__file__).resolve().parents[1] / "data/calibration/stage2_temperatures.json"
LEVELS = ["normal_mild", "moderate", "severe"]


def load_official(path: str):
    spec = importlib.util.spec_from_file_location("official_metric", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.score


def to_kaggle(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df.true_label >= 0].reset_index(drop=True)
    row_id = df.study_id.astype(str) + "_" + df.condition_level
    y = df.true_label.to_numpy(int)
    sol = pd.DataFrame({"row_id": row_id})
    for k, c in enumerate(LEVELS):
        sol[c] = (y == k).astype(int)
    sol["sample_weight"] = np.array([1.0, 2.0, 4.0])[y]
    sub = pd.DataFrame({"row_id": row_id})
    for c, p in zip(LEVELS, metrics.PROB_COLS):
        sub[c] = df[p].to_numpy(float)
    return sol, sub


def both(df: pd.DataFrame, official) -> dict:
    ours = metrics.rsna_weighted_log_loss(df[df.true_label >= 0])
    sol, sub = to_kaggle(df)
    off = float(official(sol, sub, "row_id", 1.0))
    return {"ours": ours["score"], "official": off, "diff": ours["score"] - off,
            "n_labels": len(sol)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True)
    ap.add_argument("--run", nargs=2, action="append", metavar=("NAME", "CSV"), required=True)
    ap.add_argument("--out-csv", required=True)
    a = ap.parse_args()
    official = load_official(a.official)
    temps = json.loads(TEMPS.read_text())["models"]
    rows, scaled = [], {}
    for name, path in a.run:
        df = pd.read_csv(path)
        rows.append({"model": name, "probs": "raw", **both(df, official)})
        s = calibration.apply_temperature(df, temps[name]["T"])
        scaled.setdefault(name.rsplit("_", 1)[0], []).append(s)
        rows.append({"model": name, "probs": "scaled", **both(s, official)})
    for arm, dfs in scaled.items():
        if len(dfs) > 1:
            rows.append({"model": f"{arm}_avg", "probs": "scaled",
                         **both(calibration.average_probs(dfs), official)})
    out = pd.DataFrame(rows)
    out.to_csv(a.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"largest |ours - official|: {out['diff'].abs().max():.6g}")


if __name__ == "__main__":
    main()
