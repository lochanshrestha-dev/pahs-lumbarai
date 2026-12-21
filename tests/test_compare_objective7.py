"""Objective 7 Task 5: compare_objective7.py pieces (synthetic, CPU)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_long
from pahs_lumbarai.metrics import rsna_weighted_log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_objective7 import RsnaArrays, Stop, check_freeze, disagreement, draws  # noqa: E402


def test_freeze_gate_stops_on_any_change(tmp_path):
    f = tmp_path / "freeze.json"
    f.write_text(json.dumps(dict(signed_off=dict(by="PI", date="2026-12-21"))))
    with pytest.raises(Stop, match="not the signed"):
        check_freeze(f)


def test_freeze_gate_runs_before_any_prediction_is_read(tmp_path):
    f = tmp_path / "freeze.json"
    f.write_text("{}")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/compare_objective7.py"), "--freeze", str(f),
                        "--b4-dir", str(tmp_path / "none"), "--vit-dir", str(tmp_path / "none"),
                        "--out", str(tmp_path / "out")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "STOP" in r.stderr + r.stdout and not (tmp_path / "out").exists()


def test_resampled_rsna_equals_the_metric_on_relabelled_copies():
    df = make_long(60, seed=3, missing=0.05)
    df = df[df.true_label >= 0].reset_index(drop=True)
    st = np.sort(df.study_id.unique())
    r = RsnaArrays(df, st)
    assert r.score(np.ones(len(st))) == pytest.approx(rsna_weighted_log_loss(df)["score"], abs=1e-12)
    c = next(draws(st, 1))
    copies = [df[df.study_id == s].assign(study_id=10**9 + 1000 * i + k)
              for i, s in enumerate(st) for k in range(c[i])]
    assert r.score(c) == pytest.approx(rsna_weighted_log_loss(pd.concat(copies))["score"], abs=1e-12)


def test_draws_are_the_paired_bootstrap_draws():
    st = np.arange(1000, 1050)
    rng = np.random.default_rng(42)
    for c in draws(st, 3):
        d = rng.choice(st, len(st))
        assert (c == np.bincount(d - 1000, minlength=50)).all()


def test_disagreement_counts():
    a = make_long(10, seed=1, missing=0.0)
    b = a.copy()
    b.loc[:4, "pred_label"] = (b.loc[:4, "pred_label"] + 1) % 3
    b.loc[5, "pred_label"] = 2 - a.loc[5, "pred_label"] if a.loc[5, "pred_label"] != 1 else 1
    rows = disagreement({"a": a, "b": b, "c": a.copy()}, ["a", "b", "c"])
    ab = rows[0]
    two = int((np.abs(a.pred_label - b.pred_label) == 2).sum())
    assert ab["n_differ"] == int((a.pred_label != b.pred_label).sum()) and ab["n_two_apart"] == two
    assert rows[1]["n_differ"] == 0 and rows[1]["model_b"] == "c"
