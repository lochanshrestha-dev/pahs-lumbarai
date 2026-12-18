import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import reference_lumbarnet25 as ref
from conftest import make_long
from pahs_lumbarai.bootstrap import paired_bootstrap
from pahs_lumbarai.constants import LABEL_COLS
from pahs_lumbarai.metrics import (apply_severe_thresholds, auc, qwk, summarize,
                                   tune_severe_thresholds)


@pytest.mark.parametrize("seed", range(20))
def test_qwk_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, 200)
    p = np.where(rng.random(200) < 0.5, y, rng.integers(0, 3, 200))
    assert qwk(y, p) == pytest.approx(
        cohen_kappa_score(y, p, labels=[0, 1, 2], weights="quadratic"), abs=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_auc_matches_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.random(300) < 0.2
    s = np.round(rng.random(300) + 0.3 * y, 1)    # heavy ties
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_summary_matches_lumbarnet25():
    df = make_long(150)
    per, head = summarize(df)
    rper, rhead = ref.summarize(df)
    assert head["macro_qwk"] == pytest.approx(rhead["macro_qwk"], abs=1e-12)
    assert head["n_qwk"] == rhead["n_qwk"]
    assert head["macro_auc_severe"] == pytest.approx(rhead["macro_auc"], abs=1e-12)
    assert head["n_auc_severe"] == rhead["n_auc"]
    for k in ("sens", "spec", "ppv", "f1"):
        assert head[f"pooled_{k}"] == pytest.approx(rhead[k], abs=1e-12)
    np.testing.assert_allclose(per.loc[LABEL_COLS, "qwk"].astype(float),
                               rper.kappa.astype(float), atol=1e-12)
    assert head["l4l5_canal_fpr"] == pytest.approx(
        1 - rper.loc["spinal_canal_stenosis_l4_l5", "spec"], abs=1e-12)
    assert np.array(head["pooled_confusion"]).sum() == len(df)


def test_bootstrap_reproduces_lumbarnet25_draws():
    """Same RNG sequence as the published evaluate.py, so CIs match exactly."""
    df = make_long(60, missing=0.1)
    res = paired_bootstrap({"m": df}, n_headline=40, n_per_output=15, progress=False)
    rci, rper = ref.bootstrap(df, 40, 15)
    ci = res.ci.set_index("metric")
    for mine, theirs in [("macro_qwk", "macro_qwk"), ("macro_auc_severe", "macro_auc"),
                         ("pooled_sens", "sens"), ("pooled_ppv", "ppv"), ("pooled_f1", "f1")]:
        np.testing.assert_allclose(ci.loc[mine, ["lo", "hi"]].astype(float), rci[theirs], atol=1e-12)
    pci = res.per_output_ci
    for col in LABEL_COLS:
        g = pci[pci.output == col].set_index("metric")
        np.testing.assert_allclose(g.loc["qwk", ["lo", "hi"]].astype(float), rper[col][0], atol=1e-12)


def test_paired_identical_arms_give_zero_difference():
    df = make_long(80)
    res = paired_bootstrap({"a": df, "b": df.copy()}, n_headline=30, n_per_output=0, progress=False)
    assert np.allclose(res.diffs["diff"], 0)
    assert np.allclose(res.diffs[["lo", "hi"]].to_numpy(float), 0)


def test_seed_means_and_pairing():
    seeds_a = [make_long(80, seed=1, skill=1.0)]
    # Same labels, different predictions: rebuild with the same truth
    base = make_long(80, seed=1, skill=1.0)
    better = []
    for s in range(3):
        d = base.copy()
        rng = np.random.default_rng(100 + s)
        flip = rng.random(len(d)) < 0.3
        d.loc[flip, "pred_label"] = d.loc[flip, "true_label"]
        better.append(d)
    res = paired_bootstrap({"ce": seeds_a, "corn": better}, n_headline=100, n_per_output=0,
                           progress=False)
    row = res.diffs.set_index("metric").loc["macro_qwk"]
    assert row["diff"] > 0 and row["lo"] > 0 and row["ci_excludes_zero"]


def test_mismatched_rows_rejected():
    a = make_long(50)
    with pytest.raises(ValueError, match="same"):
        paired_bootstrap({"a": a, "b": a.iloc[1:]}, n_headline=2, n_per_output=0, progress=False)


def test_threshold_tuning_hits_target_on_val():
    val = make_long(200, seed=3)
    th = tune_severe_thresholds(val, 0.9)
    v = apply_severe_thresholds(val, th)
    for col, t in th.items():
        if t is None:
            continue
        g = v[v.condition_level == col]
        sev = g.true_label == 2
        assert (g.loc[sev, "pred_threshold"] == 2).mean() >= 0.9


def test_gwet_ac1_by_hand():
    from pahs_lumbarai.metrics import gwet_ac1
    # 10 cases: truth 4 positive, rater 3 positive; they agree on 2 positives and 5 negatives
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    r = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0], bool)
    pa = 7 / 10                       # agree: 2 positive + 5 negative
    pi = (0.4 + 0.3) / 2
    pe = 2 * pi * (1 - pi)
    assert np.isclose(gwet_ac1(t, r), (pa - pe) / (1 - pe))
    assert np.isclose(gwet_ac1(t, t), 1.0)
