"""Cropping analysis, Task 4: the signed reading rules, and parallel = joint bootstrap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_cropping as Q  # noqa: E402
from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.constants import LABEL_COLS  # noqa: E402


def test_five_readings():
    assert Q.reading(0.04, 0.001, 0.08) == "gain"
    assert Q.reading(0.039, 0.001, 0.08) == "small gain"
    assert Q.reading(0.01, -0.01, 0.039) == "little difference"
    assert Q.reading(0.05, -0.001, 0.10) == "inconclusive"
    assert Q.reading(-0.05, -0.09, -0.001) == "worse"


def test_share_needs_the_whole_interval():
    assert Q.share_reading(0.51, 0.9).startswith("most of the gain")
    assert Q.share_reading(0.1, 0.49) == "most comes from the rest"
    assert "not resolved" in Q.share_reading(0.49, 0.9)


def table(**r):
    base = {"3 - 1": "gain", "3 - 2": "gain", "3L - 1S": "gain", **r}
    return pd.DataFrame([dict(comparison=k, metric="macro_qwk", reading=v) for k, v in base.items()])


def test_claims_follow_amendment_1():
    k = "cropping helps beyond added detail (needs the main gain and 3L - 1S)"
    assert Q.claims(table())[k] is True
    assert Q.claims(table(**{"3L - 1S": "small gain"}))[k] is False
    assert Q.claims(table(**{"3 - 1": "inconclusive"}))[k] is False
    why = "why (3 - 2), only if the main result shows a gain"
    assert Q.claims(table(**{"3 - 1": "inconclusive"}))[why] == "not applicable"
    assert Q.claims(table(**{"3 - 2": "inconclusive"}))[why] == "not resolved"


def fake(rng):
    rows = [dict(study_id=s, condition_level=c, true_label=(s + i) % 3) for s in range(12)
            for i, c in enumerate(LABEL_COLS)]
    d = pd.DataFrame(rows)
    p = rng.dirichlet([1, 1, 1], len(d))
    return d.assign(pred_label=p.argmax(1), prob_normal_mild=p[:, 0], prob_moderate=p[:, 1], prob_severe=p[:, 2])


def test_separate_processes_use_the_same_resamples():
    rng = np.random.default_rng(0)
    a, b = [fake(rng), fake(rng)], [fake(rng)]
    joint = paired_bootstrap({"a": a, "b": b}, n_headline=20, n_per_output=0, progress=False).samples["headline"]
    for name, v in (("a", a), ("b", b)):
        assert np.array_equal(Q.boot((name, v, 20))[2], joint[name], equal_nan=True)
