#!/usr/bin/env python3
"""JIIM paper: grade counts by partition, from train.csv and the frozen split. Labels only.

    python scripts/jiim_grade_counts.py --train-csv train.csv

Reads no predictions. Stops, writing nothing, if a file hash or any of the PI's check numbers
(25 Dec 2026) differs. Writes outputs/jiim_reporting/grade_counts.csv.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from pahs_lumbarai.config import file_sha256  # noqa: E402
from pahs_lumbarai.constants import CONDITIONS, LABEL_COLS, LEVELS  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.split import load_manifest  # noqa: E402

TRAIN_SHA = "f0c9e06486bcddcd83b1ee1d95ab9db8e028d7c3c9fcbada950f0b8e4d828528"   # data/final_eval/hidden_fallback_priors.json
SPLIT_SHA = "496d2adc85962912bb35af48008c303215cdef963db28278733ecc37ebed9645"
GRADES = {0: "normal_mild", 1: "moderate", 2: "severe", -1: "missing"}
PARTS = ("train", "val", "test")


def count(lab: pd.DataFrame) -> pd.DataFrame:
    """lab: partition + the 25 outputs (0/1/2, -1 missing)."""
    groups = [("total", "all", LABEL_COLS)]
    groups += [("condition", c, [f"{c}_{lv}" for lv in LEVELS]) for c in CONDITIONS]
    groups += [("level", lv, [f"{c}_{lv}" for c in CONDITIONS]) for lv in LEVELS]
    rows = []
    for kind, name, cols in groups:
        for p in PARTS:
            y = lab.loc[lab.partition == p, cols].to_numpy().ravel()
            n = {g: int((y == k).sum()) for k, g in GRADES.items()}
            rows.append(dict(group=kind, name=name, partition=p, n_studies=int((lab.partition == p).sum()),
                             **n, graded=len(y) - n["missing"], possible=len(y)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", default="outputs/jiim_reporting/grade_counts.csv")
    a = ap.parse_args()
    split = ROOT / "data/manifests/split_seed42.csv"
    if file_sha256(a.train_csv) != TRAIN_SHA or file_sha256(split) != SPLIT_SHA:
        sys.exit("STOPPED: train.csv or the split manifest is not the recorded file")
    if Path(a.out).exists():
        sys.exit("STOPPED: output exists; nothing is overwritten")
    m, lab = load_manifest(split), load_labels(a.train_csv)
    if set(m.study_id) != set(lab.study_id):
        sys.exit("STOPPED: studies differ between train.csv and the split")
    t = count(lab.merge(m, on="study_id", validate="one_to_one"))
    tot = t[t.group == "total"].set_index("partition")
    checks = [("Severe 2,146 / 438 / 505", tuple(tot.severe[list(PARTS)]), (2146, 438, 505)),
              ("Graded, validation and test", (tot.graded["val"], tot.graded["test"]), (7286, 7285)),
              ("Test 5,495 / 1,285 / 505", tuple(tot.loc["test", ["normal_mild", "moderate", "severe"]]), (5495, 1285, 505))]
    for kind in ("condition", "level"):
        s = t[t.group == kind].groupby("partition")[list(GRADES.values())].sum().loc[list(PARTS)]
        checks.append((f"Counts by {kind} add up to the totals", s.to_numpy().tolist(),
                       tot.loc[list(PARTS), list(GRADES.values())].to_numpy().tolist()))
    bad = [n for n, got, want in checks if got != want]
    for n, got, want in checks:
        print(f"[{'PASS' if got == want else 'MISMATCH'}] {n}: {tuple(map(int, got)) if isinstance(got, tuple) else 'yes' if got == want else got}")
    if bad:
        sys.exit("STOPPED: nothing written")
    t.to_csv(a.out, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
