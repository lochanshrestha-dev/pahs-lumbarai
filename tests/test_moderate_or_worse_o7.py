"""scripts/moderate_or_worse_o7.py: flag metrics by hand, pairing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import moderate_or_worse_o7 as mw  # noqa: E402


def frame(true, pred):
    return pd.DataFrame(dict(study_id=[1, 1, 1, 1, 2, 2, 2, 2], true_label=true, pred_label=pred,
                             condition_level=[f"spinal_canal_stenosis_{x}" for x in ("l1_l2", "l2_l3", "l3_l4", "l4_l5")] * 2))


def test_flag_metrics_by_hand():
    d = frame([2, 2, 1, 1, 0, 0, 0, 0], [1, 0, 2, 0, 0, 0, 0, 1])
    m = mw.flag_metrics(mw.study_confusion(d, np.array([1, 2])).sum(0), 2)
    assert (m["severe_flagged"], m["severe_called_nm"], m["n_severe_called_nm"]) == (0.5, 0.5, 1)
    assert (m["moderate_flagged"], m["spec_nm"], m["false_flags"]) == (0.5, 0.75, 0.5)
    assert m["ppv"] == 2 / 3


def test_same_calls_give_zero_difference():
    d = frame([2, 1, 0, 0, 2, 1, 0, 0], [2, 0, 1, 0, 0, 1, 0, 0])
    r = mw.analyse({"E1": d, "E2": d}, np.array([1, 2]), 40)[0]
    x = r[(r.model == "E2 - E1") & r.scope.isin(["overall", "spinal_canal_stenosis"])]
    assert (x[["value", "lo", "hi"]].to_numpy() == 0).all()
