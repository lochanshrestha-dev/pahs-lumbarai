"""compare_predictions.py: identical means difference 0; predict_stage2 --run guards."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_predictions import identical  # noqa: E402


def _preds(seed=0):
    r = np.random.default_rng(seed)
    p = r.dirichlet([1, 1, 1], size=6)
    return pd.DataFrame(dict(study_id=[1, 1, 1, 2, 2, 2], condition_level=list("abcabc"),
                             true_label=[0, 1, 2, 0, 0, 1], prob_normal_mild=p[:, 0], prob_moderate=p[:, 1],
                             prob_severe=p[:, 2], pred_label=p.argmax(1)))


def test_same_and_shuffled_are_identical():
    a = _preds()
    assert identical(a, a.copy())[0]
    assert identical(a, a.sample(frac=1, random_state=1))[0]


def test_tiny_difference_is_reported():
    a, b = _preds(), _preds()
    b.loc[3, "prob_moderate"] += 1e-12
    ok, detail = identical(a, b)
    assert not ok and "1 labels with any probability different" in detail


def test_different_rows_or_labels():
    a = _preds()
    assert not identical(a, a.iloc[:5])[0]
    b = a.copy()
    b.loc[0, "true_label"] = 2
    assert not identical(a, b)[0]


def test_run_refused_on_test():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/predict_stage2.py"), "--partition", "test",
                        "--run", "smoke_nnunet_vit_dwce_s42"], capture_output=True, text=True)
    assert r.returncode != 0 and "validation only" in (r.stdout + r.stderr)
