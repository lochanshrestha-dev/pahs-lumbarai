#!/usr/bin/env python3
"""Are two prediction files identical? (Objective 7, before Task 3; PI, 21 Dec 2026.)

    python scripts/compare_predictions.py A/predictions.csv B/predictions.csv

Used to check that ViT inference is deterministic: predict_stage2.py run twice on the
same checkpoint must give identical validation predictions. Identical means the same
rows, labels and predicted grades, and every probability exactly equal (difference 0).
No tolerance. Exit 0 if identical, 1 otherwise.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai.config import file_sha256  # noqa: E402
from pahs_lumbarai.metrics import PROB_COLS  # noqa: E402

KEY = ["study_id", "condition_level"]


def identical(a: pd.DataFrame, b: pd.DataFrame) -> tuple[bool, str]:
    a, b = (d.sort_values(KEY).reset_index(drop=True) for d in (a, b))
    if len(a) != len(b) or not a[KEY].equals(b[KEY]):
        return False, f"different rows ({len(a)} vs {len(b)})"
    if not (a.true_label.values == b.true_label.values).all():
        return False, "different true labels"
    pa, pb = a[PROB_COLS].to_numpy(), b[PROB_COLS].to_numpy()
    diff = np.abs(pa - pb)
    n_prob = int((diff > 0).any(axis=1).sum())
    n_grade = int((a.pred_label.values != b.pred_label.values).sum())
    ok = n_prob == 0 and n_grade == 0
    return ok, (f"{len(a)} labels; max probability difference {diff.max():.1e}, "
                f"{n_prob} labels with any probability different, {n_grade} grades different")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    ok, detail = identical(pd.read_csv(args.a), pd.read_csv(args.b))
    ha, hb = file_sha256(Path(args.a)), file_sha256(Path(args.b))
    print(f"A {ha}\nB {hb}\nfiles byte-identical: {ha == hb}")
    print(f"[{'PASS' if ok else 'DIFFERENT'}] two inference passes give identical predictions  ({detail})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
