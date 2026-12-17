import numpy as np
import pandas as pd
import pytest

from conftest import make_long
from pahs_lumbarai.calibration import (apply_temperature, average_probs, cross_fit,
                                       fit_temperature, scale_probs, study_halves)
from pahs_lumbarai.metrics import PROB_COLS


def overconfident(n=400, T_true=3.0, seed=0):
    """Labels drawn from calibrated softmax probabilities, then the probabilities are
    sharpened by 1 / T_true (overconfident). The fit should recover T_true."""
    from pahs_lumbarai.metrics import to_long
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 25, 3)) * 1.5
    q = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    y = (rng.random((n, 25))[..., None] > np.cumsum(q, -1)).sum(-1).clip(0, 2)
    sharp = np.exp(z * T_true) / np.exp(z * T_true).sum(-1, keepdims=True)
    return to_long(np.arange(1000, 1000 + n), y, sharp)


def test_scale_is_temperature_scaling_of_logits():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(50, 3)) * 3
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    T = 2.5
    expect = np.exp(z / T) / np.exp(z / T).sum(1, keepdims=True)
    np.testing.assert_allclose(scale_probs(p, T), expect, rtol=1e-9)
    np.testing.assert_allclose(scale_probs(p, 1.0), p, rtol=1e-9)


def test_recovers_known_temperature():
    df = overconfident(T_true=3.0)
    r = fit_temperature(df)
    assert r["T"] == pytest.approx(3.0, rel=0.15)
    assert r["nll_scaled"] < r["nll_raw"] and not r["at_bound"]


def test_argmax_unchanged():
    df = overconfident()
    for T in (0.3, 1.0, 4.0):
        out = apply_temperature(df, T)
        assert (out[PROB_COLS].to_numpy().argmax(1) == df[PROB_COLS].to_numpy().argmax(1)).all()
        np.testing.assert_allclose(out[PROB_COLS].sum(1), 1)


def test_halves_disjoint_complete_and_stable():
    ids = list(range(1000, 1296))
    a, b = study_halves(ids)
    assert not (a & b) and (a | b) == set(ids) and abs(len(a) - len(b)) <= 1
    assert study_halves(list(reversed(ids))) == (a, b)       # order of input doesn't matter


def test_cross_fit_uses_the_other_half():
    df = overconfident(n=300)
    cf, info = cross_fit(df)
    a, b = study_halves(df.study_id)
    fa = fit_temperature(df[df.study_id.isin(a)])["T"]
    fb = fit_temperature(df[df.study_id.isin(b)])["T"]
    assert info["T_half_a"] == pytest.approx(fa) and info["T_half_b"] == pytest.approx(fb)
    ra = df.study_id.isin(a)
    np.testing.assert_allclose(cf.loc[ra, PROB_COLS], scale_probs(df.loc[ra, PROB_COLS].to_numpy(), fb))
    assert cf.index.equals(df.index)


def test_seed_average_requires_same_rows():
    a, b = make_long(40, seed=1, missing=0.0), make_long(40, seed=2, missing=0.0)
    b["true_label"] = a["true_label"].values
    avg = average_probs([a, b])
    np.testing.assert_allclose(avg[PROB_COLS].sum(1), 1)
    with pytest.raises(ValueError):
        average_probs([a, b.iloc[1:]])
