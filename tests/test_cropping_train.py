"""Cropping analysis, Task 3: what stops a session, and the completeness check."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import cropping_train as R  # noqa: E402
from pahs_lumbarai.constants import CONDITIONS, LEVELS  # noqa: E402
from pahs_lumbarai.stage2_data import CROPPING_SOURCES  # noqa: E402


def test_twelve_signed_runs_one_arm_per_gpu():
    runs = R.SESSIONS["a"] + R.SESSIONS["b"]
    assert sorted(runs) == sorted(f"{a}:{s}" for a in CROPPING_SOURCES for s in (42, 43, 44))
    for q in R.SESSIONS.values():
        assert all(len({r.split(":")[0] for r in q[g::2]}) == 1 for g in (0, 1))


def test_any_other_environment_stops():
    assert R.differences(dict(R.SMOKE, n_gpu=2)) == []
    for k in R.SMOKE:
        assert len(R.differences({**R.SMOKE, k: "other"})) == 1
    assert R.differences({**R.SMOKE, "image": None})


def test_failures_are_sorted_and_show_no_score():
    log = "x_dwce_s42: cuda\n  epoch 0: loss 1.2, val QWK 0.3026, AUC 0.8 *\nOSError: No space left on device"
    assert R.failure_kind(log) == "technical failure"
    assert R.without_scores(log) == ["x_dwce_s42: cuda", "OSError: No space left on device"]
    assert R.failure_kind(log + "\nFloatingPointError: 3 of 1480 items") == "model failure"
    assert R.failure_kind("  epoch 4: loss nan, val QWK 0.1") == "model failure"


def items(n):
    return pd.DataFrame([dict(study_id=s, level=lv, **{f"y_{c}": (s + i) % 4 - 1 for i, c in enumerate(CONDITIONS)})
                         for s in range(n) for lv in LEVELS])


def test_items_and_predictions(monkeypatch):
    ref = {"train": items(6), "val": items(4)}
    monkeypatch.setattr(R, "N_ITEMS", {"train": 30, "val": 20})
    assert R.item_problems(ref, ref) == []
    assert R.item_problems({**ref, "val": ref["val"].iloc[1:]}, ref)
    other = ref["train"].copy()
    other.loc[0, "y_" + CONDITIONS[0]] = 2
    assert R.item_problems({**ref, "train": other}, ref) == ["train: study-levels or grades differ from arm 3"]

    val = ref["val"]
    p = pd.DataFrame([dict(study_id=r["study_id"], condition_level=f"{c}_{r['level']}", true_label=r[f"y_{c}"],
                           pred_label=0, prob_normal_mild=.5, prob_moderate=.3, prob_severe=.2)
                      for r in val.to_dict("records") for c in CONDITIONS if r[f"y_{c}"] >= 0])
    monkeypatch.setattr(R, "N_LABELS", len(p))
    assert R.prediction_problems(p, val) == []
    assert R.prediction_problems(p.iloc[1:], val)
    q = p.copy()
    q.loc[3, "prob_severe"] = np.nan
    assert R.prediction_problems(q, val) == ["missing values"]
    assert "duplicated labels" in R.prediction_problems(pd.concat([p.iloc[1:], p.iloc[[1]]]), val)
