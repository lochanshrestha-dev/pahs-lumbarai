"""Evaluation metrics for the 25-output, three-grade task.

Predictions are kept in "long" format, one row per annotated (study, output),
the same layout as LumbarNet-25's test_set_predictions.csv:

    study_id, condition_level, true_label, pred_label,
    prob_normal_mild, prob_moderate, prob_severe

Definitions follow the published LumbarNet-25 evaluate.py so the baseline
reproduces:
  * macro QWK: mean over outputs whose reference has >= 2 grades
  * macro Severe AUC: mean over outputs with >= 1 Severe and >= 1 non-Severe
  * Severe sensitivity/specificity/PPV/FPR use the predicted grade (argmax by
    default; see apply_severe_thresholds for the secondary operating point)
  * pooled Severe metrics are micro-averaged over all annotated labels

Only this module (and bootstrap.py, which calls it) should ever see test-set
predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import LABEL_COLS, SEVERE_TARGET_SENSITIVITY

PROB_COLS = ["prob_normal_mild", "prob_moderate", "prob_severe"]
LONG_COLS = ["study_id", "condition_level", "true_label", "pred_label", *PROB_COLS]
MID_LEVEL_COLS = [c for c in LABEL_COLS if c.endswith(("l2_l3", "l3_l4", "l4_l5"))]
L4L5_CANAL = "spinal_canal_stenosis_l4_l5"
_OUT_INDEX = {c: i for i, c in enumerate(LABEL_COLS)}
_EPS = 1e-15


# ---------------------------------------------------------------------------
# Building long-format predictions
# ---------------------------------------------------------------------------
def to_long(study_ids, labels: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    """[n,25] labels (-1 missing) and [n,25,3] probabilities -> long frame."""
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    if labels.shape[1:] != (25,) or probs.shape[1:] != (25, 3):
        raise ValueError(f"shapes {labels.shape}, {probs.shape}")
    i, j = np.nonzero(labels >= 0)
    df = pd.DataFrame({
        "study_id": np.asarray(study_ids, dtype=int)[i],
        "condition_level": np.array(LABEL_COLS)[j],
        "true_label": labels[i, j].astype(int),
        "pred_label": probs[i, j].argmax(axis=1),
    })
    for k, c in enumerate(PROB_COLS):
        df[c] = probs[i, j, k]
    return df


def validate_long(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in LONG_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"prediction frame missing {missing}")
    bad = set(df.condition_level) - set(LABEL_COLS)
    if bad:
        raise ValueError(f"unknown outputs {sorted(bad)}")
    if not df.true_label.isin([0, 1, 2]).all():
        raise ValueError("true_label must be 0/1/2 (unannotated rows are dropped, not -1)")
    if df.duplicated(["study_id", "condition_level"]).any():
        raise ValueError("duplicate (study_id, condition_level) rows")
    return df


# ---------------------------------------------------------------------------
# Core metrics on arrays (fast; reused by the bootstrap)
# ---------------------------------------------------------------------------
def qwk(y: np.ndarray, p: np.ndarray, k: int = 3) -> float:
    """Quadratic weighted kappa, labels fixed to 0..k-1 (matches sklearn)."""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    if len(y) == 0:
        return np.nan
    o = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    idx = np.arange(k)
    w = (idx[:, None] - idx[None, :]) ** 2
    den = (w * e).sum()
    return np.nan if den == 0 else 1.0 - (w * o).sum() / den


def gwet_ac1(a: np.ndarray, b: np.ndarray) -> float:
    """Gwet's AC1 for two raters on a binary call (Gwet 2008).

    Pa = observed agreement; pi = mean of the two raters' positive rates;
    Pe = 2 pi (1 - pi); AC1 = (Pa - Pe) / (1 - Pe). Unlike Cohen's kappa it stays
    stable when one category is rare.
    """
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return np.nan
    pa = float((a == b).mean())
    pi = (a.mean() + b.mean()) / 2
    pe = 2 * pi * (1 - pi)
    return np.nan if pe == 1 else (pa - pe) / (1 - pe)


def auc(pos: np.ndarray, score: np.ndarray) -> float:
    """ROC AUC via the rank-sum formula, ties averaged (matches sklearn)."""
    pos = np.asarray(pos, dtype=bool)
    n1 = int(pos.sum())
    n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    order = np.argsort(score, kind="mergesort")
    s = np.asarray(score)[order]
    ranks = np.empty(len(s), dtype=float)
    # average ranks over ties
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return (ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def binary_counts(truth: np.ndarray, called: np.ndarray) -> dict:
    tp = int((truth & called).sum())
    fn = int((truth & ~called).sum())
    fp = int((~truth & called).sum())
    tn = int((~truth & ~called).sum())
    return dict(tp=tp, fn=fn, fp=fp, tn=tn)


def rates(c: dict) -> dict:
    div = lambda a, b: a / b if b else np.nan
    sens = div(c["tp"], c["tp"] + c["fn"])
    spec = div(c["tn"], c["tn"] + c["fp"])
    ppv = div(c["tp"], c["tp"] + c["fp"])
    f1 = div(2 * ppv * sens, ppv + sens) if np.isfinite(ppv) and np.isfinite(sens) else np.nan
    return dict(sens=sens, spec=spec, ppv=ppv, f1=f1, fpr=1 - spec if np.isfinite(spec) else np.nan)


def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.bincount(np.asarray(y) * 3 + np.asarray(p), minlength=9).reshape(3, 3)


class Arrays:
    """Long frame as NumPy arrays, with an output index per row."""

    def __init__(self, df: pd.DataFrame, pred_col: str = "pred_label"):
        validate_long(df)
        self.df = df.reset_index(drop=True)
        self.y = self.df.true_label.to_numpy(np.int64)
        self.p = self.df[pred_col].to_numpy(np.int64)
        self.prob = self.df[PROB_COLS].to_numpy(float)
        self.out = self.df.condition_level.map(_OUT_INDEX).to_numpy(np.int64)
        self.study = self.df.study_id.to_numpy(np.int64)


def per_output_core(y, p, prob) -> dict:
    """Metrics for one output. y, p int arrays; prob [n,3]."""
    k = qwk(y, p) if len(np.unique(y)) >= 2 else np.nan
    sev, mow = y == 2, y >= 1
    r = rates(binary_counts(sev, p == 2))
    return dict(
        qwk=k,
        auc_severe=auc(sev, prob[:, 2]),
        auc_mod_or_worse=auc(mow, prob[:, 1] + prob[:, 2]),
        sens_severe=r["sens"], spec_severe=r["spec"], ppv_severe=r["ppv"],
        fpr_severe=r["fpr"], n=len(y), n_severe=int(sev.sum()),
    )


def headline_core(y, p, prob, out) -> dict:
    """Headline metrics from arrays. Used for both point estimates and bootstrap."""
    q = np.full(25, np.nan)
    a_sev = np.full(25, np.nan)
    a_mow = np.full(25, np.nan)
    for o in range(25):
        m = out == o
        if not m.any():
            continue
        yo = y[m]
        if (yo.min() != yo.max()):
            q[o] = qwk(yo, p[m])
        a_sev[o] = auc(yo == 2, prob[m, 2])
        a_mow[o] = auc(yo >= 1, prob[m, 1] + prob[m, 2])
    mid = np.array([c in MID_LEVEL_COLS for c in LABEL_COLS])
    r = rates(binary_counts(y == 2, p == 2))
    nanmean = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    return dict(
        macro_qwk=nanmean(q), n_qwk=int(np.isfinite(q).sum()),
        macro_qwk_l2l3_to_l4l5=nanmean(q[mid]),
        macro_auc_severe=nanmean(a_sev), n_auc_severe=int(np.isfinite(a_sev).sum()),
        macro_auc_mod_or_worse=nanmean(a_mow), n_auc_mod_or_worse=int(np.isfinite(a_mow).sum()),
        pooled_sens=r["sens"], pooled_spec=r["spec"], pooled_ppv=r["ppv"], pooled_f1=r["f1"],
    )


# ---------------------------------------------------------------------------
# Calibration and extra per-output metrics (point estimates only)
# ---------------------------------------------------------------------------
def log_loss(y, prob) -> float:
    pr = np.clip(prob[np.arange(len(y)), y], _EPS, 1.0)
    return float(-np.log(pr).mean()) if len(y) else np.nan


def brier(y, prob) -> float:
    onehot = np.eye(3)[y]
    return float(((prob - onehot) ** 2).sum(1).mean()) if len(y) else np.nan


def pr_auc_severe(y, prob) -> float:
    from sklearn.metrics import average_precision_score
    sev = y == 2
    return float(average_precision_score(sev, prob[:, 2])) if 0 < sev.sum() < len(sev) else np.nan


def calibration_table(y, prob, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table for P(Severe), equal-width bins."""
    s = prob[:, 2]
    bins = np.minimum((s * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        rows.append(dict(bin=b, lo=b / n_bins, hi=(b + 1) / n_bins, n=int(m.sum()),
                         mean_pred=float(s[m].mean()) if m.any() else np.nan,
                         obs_severe=float((y[m] == 2).mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Operating points
# ---------------------------------------------------------------------------
def tune_severe_thresholds(val_df: pd.DataFrame,
                           target_sens: float = SEVERE_TARGET_SENSITIVITY) -> dict:
    """One P(Severe) threshold per output, tuned on VALIDATION predictions.

    For each output, the highest threshold whose validation Severe
    sensitivity is >= target. Outputs with no Severe case in validation get
    None (they stay on argmax). Never call this with test predictions.
    """
    validate_long(val_df)
    th = {}
    for col in LABEL_COLS:
        g = val_df[val_df.condition_level == col]
        sev = g.true_label.to_numpy() == 2
        if sev.sum() == 0:
            th[col] = None
            continue
        s = np.sort(g.prob_severe.to_numpy()[sev])[::-1]
        need = int(np.ceil(target_sens * len(s)))
        th[col] = float(s[need - 1])     # calling >= this catches `need` of the Severe cases
    return th


def apply_severe_thresholds(df: pd.DataFrame, thresholds: dict,
                            out_col: str = "pred_threshold") -> pd.DataFrame:
    """Severe if P(Severe) >= threshold, otherwise argmax over Normal/Mild vs Moderate."""
    df = df.copy()
    probs = df[PROB_COLS].to_numpy()
    base = np.where(probs[:, 1] > probs[:, 0], 1, 0)
    t = df.condition_level.map(lambda c: thresholds.get(c)).to_numpy(dtype=object)
    has_t = np.array([v is not None for v in t])
    tv = np.array([v if v is not None else np.inf for v in t], dtype=float)
    sev_call = has_t & (probs[:, 2] >= tv)
    argmax = probs.argmax(1)
    df[out_col] = np.where(has_t, np.where(sev_call, 2, base), argmax)
    return df


# ---------------------------------------------------------------------------
# Full summary
# ---------------------------------------------------------------------------
def summarize(df: pd.DataFrame, pred_col: str = "pred_label") -> tuple[pd.DataFrame, dict]:
    """Per-output table and headline dict for one set of predictions."""
    a = Arrays(df, pred_col)
    rows = {}
    for o, col in enumerate(LABEL_COLS):
        m = a.out == o
        if not m.any():
            continue
        r = per_output_core(a.y[m], a.p[m], a.prob[m])
        r.update(pr_auc_severe=pr_auc_severe(a.y[m], a.prob[m]),
                 log_loss=log_loss(a.y[m], a.prob[m]), brier=brier(a.y[m], a.prob[m]))
        rows[col] = r
    per = pd.DataFrame(rows).T
    head = headline_core(a.y, a.p, a.prob, a.out)
    cm = confusion(a.y, a.p)
    head.update(
        pooled_confusion=cm.tolist(),
        n_labels=int(len(a.y)), n_severe=int((a.y == 2).sum()),
        n_studies=int(len(np.unique(a.study))),
        log_loss=log_loss(a.y, a.prob), brier=brier(a.y, a.prob),
    )
    if L4L5_CANAL in per.index:
        r = per.loc[L4L5_CANAL]
        head.update(l4l5_canal_qwk=float(r.qwk), l4l5_canal_auc=float(r.auc_severe),
                    l4l5_canal_fpr=float(r.fpr_severe), l4l5_canal_sens=float(r.sens_severe),
                    l4l5_canal_spec=float(r.spec_severe))
    return per, head


# ---------------------------------------------------------------------------
# RSNA 2024 challenge metric (protocol v5, 6.1: "sample-weighted log loss")
# ---------------------------------------------------------------------------
RSNA_SAMPLE_WEIGHTS = np.array([1.0, 2.0, 4.0])          # Normal/Mild, Moderate, Severe
RSNA_GROUPS = {"spinal": ("spinal_canal_stenosis",),
               "foraminal": ("left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing"),
               "subarticular": ("left_subarticular_stenosis", "right_subarticular_stenosis")}


def _weighted_ll(y: np.ndarray, prob: np.ndarray, w: np.ndarray) -> float:
    prob = np.clip(prob / prob.sum(axis=1, keepdims=True), _EPS, 1 - _EPS)
    return float(-(w * np.log(prob[np.arange(len(y)), y])).sum() / w.sum())


def rsna_weighted_log_loss(df: pd.DataFrame) -> dict:
    """The RSNA 2024 challenge score on a long prediction frame (annotated rows only).

    Mean of four terms: weighted log loss (weights 1/2/4 by true grade, probabilities
    renormalised per row) for spinal, foraminal and subarticular outputs, and for
    "any severe spinal" per study (prediction = max P(Severe) over its annotated
    canal levels, label = any of them Severe, weight = the largest sample weight among
    its annotated canal levels: 4 if any is Severe, 2 if the worst is Moderate, else 1,
    as in Kaggle's official metric). Studies with no annotated canal level are left
    out of the last term.

    Erratum (20 Dec 2026): until then the last term weighted each study 4 if Severe
    else 1, so studies whose worst canal grade is Moderate got 1 instead of 2 and the
    score came out low by 0.004-0.014 (temperature-scaled) on validation. LumbarDISC test
    studies come from the competition's train.csv, so this is comparable in kind,
    not in value, with the leaderboard.
    """
    df = validate_long(df)
    cond = df.condition_level.str.rsplit("_", n=2).str[0]
    probs = df[PROB_COLS].to_numpy(float)
    y = df.true_label.to_numpy(int)
    out = {}
    for g, conds in RSNA_GROUPS.items():
        m = cond.isin(conds).to_numpy()
        out[g] = _weighted_ll(y[m], probs[m], RSNA_SAMPLE_WEIGHTS[y[m]]) if m.any() else np.nan
    sp = df[cond == "spinal_canal_stenosis"]
    per = sp.assign(w=RSNA_SAMPLE_WEIGHTS[sp.true_label.to_numpy(int)]).groupby("study_id").agg(
        label=("true_label", lambda v: int((v == 2).any())), p=("prob_severe", "max"), w=("w", "max"))
    if len(per):
        lab = per.label.to_numpy()
        pb = np.clip(per.p.to_numpy(float), _EPS, 1 - _EPS)
        w = per.w.to_numpy(float)
        out["any_severe_spinal"] = float(-(w * (lab * np.log(pb) + (1 - lab) * np.log(1 - pb))).sum() / w.sum())
    else:
        out["any_severe_spinal"] = np.nan
    out["score"] = float(np.mean([out[k] for k in ("spinal", "foraminal", "subarticular", "any_severe_spinal")]))
    return out
