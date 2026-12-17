"""Post-hoc temperature scaling for Stage 2 (PI decision, 17 Dec 2026).

One temperature T per trained model (arm x seed): logits / T. The saved
predictions are softmax probabilities, so their logs are the logits up to a
per-row constant, which softmax ignores; scaling log p by 1 / T and taking the
softmax again is exactly temperature scaling of the original logits.

T is fitted by minimising the unweighted multiclass log loss over all
validation labels of the model. Argmax never changes, so QWK and every
pre-registered Section 8 decision are unaffected. Validation calibration is
reported cross-fitted (two study-level halves, seed 42); the T used on test is
fitted on all of validation and frozen before test is read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .metrics import PROB_COLS, validate_long

T_BOUNDS = (0.05, 20.0)
SPLIT_SEED = 42
_EPS = 1e-12


def scale_probs(prob: np.ndarray, T: float) -> np.ndarray:
    """Temperature-scale an [n, 3] probability array."""
    lg = np.log(np.clip(np.asarray(prob, float), _EPS, 1.0)) / float(T)
    lg -= lg.max(axis=1, keepdims=True)
    q = np.exp(lg)
    return q / q.sum(axis=1, keepdims=True)


def nll(y: np.ndarray, prob: np.ndarray) -> float:
    return float(-np.log(np.clip(prob[np.arange(len(y)), y], _EPS, 1.0)).mean())


def fit_temperature(df: pd.DataFrame) -> dict:
    """T minimising the unweighted log loss of one model's predictions."""
    validate_long(df)
    y = df.true_label.to_numpy(int)
    p = df[PROB_COLS].to_numpy(float)
    lo, hi = np.log(T_BOUNDS[0]), np.log(T_BOUNDS[1])
    r = minimize_scalar(lambda lt: nll(y, scale_probs(p, np.exp(lt))), bounds=(lo, hi),
                        method="bounded", options={"xatol": 1e-7})
    T = float(np.exp(r.x))
    at_bound = bool(min(abs(r.x - lo), abs(r.x - hi)) < 1e-3)
    return dict(T=T, nll_raw=nll(y, p), nll_scaled=float(r.fun), n=int(len(y)), at_bound=at_bound)


def apply_temperature(df: pd.DataFrame, T: float) -> pd.DataFrame:
    """Scaled copy; pred_label is the argmax, which scaling never changes."""
    out = df.copy()
    out[PROB_COLS] = scale_probs(df[PROB_COLS].to_numpy(float), T)
    return out


def study_halves(study_ids, seed: int = SPLIT_SEED) -> tuple[set, set]:
    """Two disjoint study-level halves of the given studies (sorted, then permuted)."""
    s = np.array(sorted({int(x) for x in study_ids}))
    perm = np.random.default_rng(seed).permutation(s)
    k = len(perm) // 2
    return set(perm[:k].tolist()), set(perm[k:].tolist())


def cross_fit(df: pd.DataFrame, seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, dict]:
    """Cross-fitted calibrated predictions: each half scaled by the T fitted on the other."""
    a, b = study_halves(df.study_id, seed)
    da, db = df[df.study_id.isin(a)], df[df.study_id.isin(b)]
    fa, fb = fit_temperature(da), fit_temperature(db)
    out = pd.concat([apply_temperature(da, fb["T"]), apply_temperature(db, fa["T"])])
    out = out.loc[df.index]                       # original row order
    return out, dict(T_half_a=fa["T"], T_half_b=fb["T"], n_studies_a=len(a), n_studies_b=len(b),
                     at_bound=fa["at_bound"] or fb["at_bound"])


def average_probs(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Seed ensemble: probability average over models with identical rows."""
    key = ["study_id", "condition_level"]
    base = dfs[0].sort_values(key).reset_index(drop=True)
    stack = []
    for d in dfs:
        d = d.sort_values(key).reset_index(drop=True)
        if not (d[key].equals(base[key]) and (d.true_label.values == base.true_label.values).all()):
            raise ValueError("models do not share rows and labels")
        stack.append(d[PROB_COLS].to_numpy(float))
    out = base.copy()
    P = np.mean(stack, axis=0)
    out[PROB_COLS] = P
    out["pred_label"] = P.argmax(1)
    return out
