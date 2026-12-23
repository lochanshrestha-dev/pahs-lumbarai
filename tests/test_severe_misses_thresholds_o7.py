"""scripts/severe_misses_thresholds_o7.py: miss counts by hand, no leakage between halves."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import severe_misses_thresholds_o7 as mt  # noqa: E402

COL = "spinal_canal_stenosis_l4_l5"


def frame(ids, true, p_sev):
    p = np.array(p_sev, float)
    d = pd.DataFrame(dict(study_id=ids, condition_level=COL, true_label=true,
                          prob_normal_mild=(1 - p) * 0.6, prob_moderate=(1 - p) * 0.4, prob_severe=p))
    d["pred_label"] = d[["prob_normal_mild", "prob_moderate", "prob_severe"]].to_numpy().argmax(1)
    return d


def test_misses_by_hand():
    d = frame([1, 2, 3, 4], [2, 2, 2, 0], [0.9, 0.1, 0.2, 0.9])
    d.loc[1, "pred_label"] = 1
    m = mt.misses(d).set_index("condition")
    assert m.loc["overall"].tolist() == [3, 1, 1, 1]
    assert m.loc["spinal_canal_stenosis"].tolist() == [3, 1, 1, 1]


def test_threshold_comes_only_from_the_tuning_half():
    d = frame([1, 2, 3, 4], [2, 0, 2, 0], [0.5, 0.1, 0.3, 0.6])
    got, th = mt.cross_threshold(d, d, {1, 2})
    assert th[COL] == 0.5 and got.study_id.tolist() == [3, 4]
    assert got.pred_label.tolist() == [0, 2]          # 0.3 missed, 0.6 false alarm
    d.loc[d.study_id == 3, "prob_severe"] = 0.01      # changing the scored half leaves the threshold alone
    assert mt.cross_threshold(d, d, {1, 2})[1][COL] == 0.5
