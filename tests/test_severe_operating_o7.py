"""scripts/severe_operating_o7.py: Severe counts and rates by hand, paired contrasts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import severe_operating_o7 as so  # noqa: E402

COL = "spinal_canal_stenosis_l4_l5"


def frame(true, pred):
    return pd.DataFrame(dict(study_id=np.arange(len(true)) + 10, condition_level=COL,
                             true_label=true, pred_label=pred))


def test_counts_and_rates_by_hand():
    d = frame([2, 2, 2, 0, 1, 0], [2, 2, 1, 2, 0, 0])
    c = so.study_counts(d, np.sort(d.study_id.unique())).sum(0)
    assert c.tolist() == [2, 1, 1, 2]
    r = so.rate(c)
    assert np.allclose([r["sens"], r["spec"], r["ppv"], r["fpr"]], [2 / 3, 2 / 3, 2 / 3, 1 / 3])


def test_contrasts_are_paired_and_seed_averaged():
    a, b = frame([2, 2, 0, 0], [2, 1, 0, 0]), frame([2, 2, 0, 0], [2, 2, 0, 0])
    lev, con = so.analyse({"B4": [a, b], "ViT": [b, b], "E1": [a], "E2": [a]}, 50)
    s = lev[(lev.scope == "pooled") & (lev.metric == "sens")].set_index("arm").value
    assert s["B4"] == 0.75 and s["ViT"] == 1.0
    c = con[(con.metric == "sens") & (con.scope == "pooled")].set_index(["arm", "reference"])
    assert c.loc[("ViT", "B4"), "diff"] == 0.25
    assert c.loc[("E2", "E1"), ["diff", "lo", "hi"]].tolist() == [0, 0, 0]      # same calls: exactly paired
