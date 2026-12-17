"""Phase 2 Task 6: the final evaluation (protocol v5, Sections 5 step 7, 6.1, 6.2, 8).

Everything here works on long prediction frames (metrics.py) and does not know which
partition they come from; the scripts decide that. The frozen choices (checkpoints,
temperatures, Severe thresholds) live in data/final_eval/freeze.json, written from
validation by scripts/freeze_final.py. Test predictions are refused until the PI's
sign-off is recorded there (require_signed_freeze).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import HEADLINE_KEYS, paired_bootstrap
from .calibration import apply_temperature, average_probs
from .constants import CONDITIONS, LABEL_COLS, LEVELS
from .metrics import (PROB_COLS, Arrays, apply_severe_thresholds, binary_counts, brier,
                      confusion, log_loss, pr_auc_severe, rates, rsna_weighted_log_loss, summarize)

ARMS = ("coords", "nnunet")                  # configuration (a) and (b)
BASELINE_ARM = "lumbarnet25"
PRIMARY_ARM = "coords"                       # for H1 and H2 (PI, 17 Dec 2026, before test)
MIN_SEVERE_RESTRICTED = 5
L4L5_CANAL = "spinal_canal_stenosis_l4_l5"
GRADES = ("normal_mild", "moderate", "severe")


class FreezeError(RuntimeError):
    """The frozen choices are missing, unsigned or do not match what is being run."""


def run_name(arm: str, loss: str, seed: int) -> str:
    return f"{arm}_{loss}_s{seed}"


def load_freeze(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FreezeError(f"{path} not found: run scripts/freeze_final.py on validation first")
    return json.loads(path.read_text())


def require_signed_freeze(fz: dict) -> None:
    s = fz.get("signed_off")
    if not (isinstance(s, dict) and s.get("by") and s.get("date")):
        raise FreezeError("the frozen choices are not signed off by the PI; the test set stays closed")


# --- operating point ----------------------------------------------------------------
def at_threshold(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """The same predictions with pred_label = the call at the validation-tuned thresholds."""
    out = apply_severe_thresholds(df, thresholds, out_col="_t")
    out["pred_label"] = out.pop("_t").astype(int)
    return out


# --- point tables -------------------------------------------------------------------
def _groups(df: pd.DataFrame):
    cond = df.condition_level.str.rsplit("_", n=2).str[0]
    lev = df.condition_level.str.split("_").str[-2:].str.join("_")
    yield "overall", "all", np.ones(len(df), bool)
    for lv in LEVELS:
        yield "level", lv, (lev == lv).to_numpy()
    for c in CONDITIONS:
        yield "condition", c, (cond == c).to_numpy()


def group_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """One model: macro (over the group's outputs) and pooled metrics, overall, by level
    and by condition, plus recall per true grade."""
    rows = []
    for kind, name, m in _groups(df):
        d = df[m]
        if d.empty:
            continue
        per, head = summarize(d)
        a = Arrays(d)
        cm = confusion(a.y, a.p)
        n_g = cm.sum(1)
        rows.append(dict(
            group=kind, name=name, n_labels=len(d), n_severe=int(n_g[2]),
            macro_qwk=head["macro_qwk"], macro_auc_severe=head["macro_auc_severe"],
            macro_auc_mod_or_worse=head["macro_auc_mod_or_worse"],
            macro_pr_auc_severe=float(per.pr_auc_severe.astype(float).mean()),
            pooled_pr_auc_severe=pr_auc_severe(a.y, a.prob),
            pooled_sens=head["pooled_sens"], pooled_spec=head["pooled_spec"],
            pooled_ppv=head["pooled_ppv"], pooled_f1=head["pooled_f1"],
            l4l5_canal_fpr=head.get("l4l5_canal_fpr", np.nan),
            **{f"recall_{g}": (cm[i, i] / n_g[i] if n_g[i] else np.nan) for i, g in enumerate(GRADES)}))
    return pd.DataFrame(rows)


def confusion_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, name, m in _groups(df):
        d = df[m]
        cm = confusion(d.true_label.to_numpy(int), d.pred_label.to_numpy(int))
        rows += [dict(group=kind, name=name, true=GRADES[i],
                      **{f"pred_{g}": int(cm[i, j]) for j, g in enumerate(GRADES)}) for i in range(3)]
    return pd.DataFrame(rows)


def calibration_row(df: pd.DataFrame) -> dict:
    y, p = df.true_label.to_numpy(int), df[PROB_COLS].to_numpy(float)
    r = rsna_weighted_log_loss(df)
    return dict(rsna_score=r["score"], rsna_spinal=r["spinal"], rsna_foraminal=r["foraminal"],
                rsna_subarticular=r["subarticular"], rsna_any_severe_spinal=r["any_severe_spinal"],
                log_loss=log_loss(y, p), brier=brier(y, p))


def reliability_per_grade(df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width reliability table for the probability of each grade."""
    y, p = df.true_label.to_numpy(int), df[PROB_COLS].to_numpy(float)
    rows = []
    for g, name in enumerate(GRADES):
        b = np.minimum((p[:, g] * n_bins).astype(int), n_bins - 1)
        for k in range(n_bins):
            m = b == k
            rows.append(dict(grade=name, bin=k, lo=k / n_bins, hi=(k + 1) / n_bins, n=int(m.sum()),
                             mean_pred=float(p[m, g].mean()) if m.any() else np.nan,
                             observed=float((y[m] == g).mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


def calibration_tables(models: dict, temperatures: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """models: {arm: {run name: frame}}. Raw and temperature-scaled scores per model, and
    (exploratory) the probability average of each arm's seeds, raw and averaged after scaling."""
    rows, rel = [], []
    for arm, runs in models.items():
        sets = {"raw": runs}
        if all(n in temperatures for n in runs):
            sets["scaled"] = {n: apply_temperature(d, temperatures[n]) for n, d in runs.items()}
        for setting, frames in sets.items():
            for n, d in frames.items():
                rows.append(dict(arm=arm, model=n, setting=setting, exploratory=False, **calibration_row(d)))
                rel.append(reliability_per_grade(d).assign(arm=arm, model=n, setting=setting))
            if len(frames) > 1:
                avg = average_probs(list(frames.values()))
                rows.append(dict(arm=arm, model=f"{arm}_seed_average", setting=setting, exploratory=True,
                                 macro_qwk=summarize(avg)[1]["macro_qwk"], **calibration_row(avg)))
    return pd.DataFrame(rows), pd.concat(rel, ignore_index=True)


def restricted_outputs(df: pd.DataFrame, min_severe: int = MIN_SEVERE_RESTRICTED) -> list[str]:
    n = df[df.true_label == 2].condition_level.value_counts()
    return [c for c in LABEL_COLS if n.get(c, 0) >= min_severe]


# --- bootstrap ----------------------------------------------------------------------
def _l4l5_fpr(y, p) -> float:
    return rates(binary_counts(y == 2, p == 2))["fpr"]


def all_pairs(arms: dict, n_headline: int, n_per_output: int, seed: int) -> dict:
    """paired_bootstrap over all arms, with every pairwise difference (first minus second).

    Returns {"ci": arm x metric, "diffs": pair x metric, "per_output_ci", "per_output_diffs"}.
    Per-output differences are against the first arm, as paired_bootstrap gives them."""
    res = paired_bootstrap(arms, n_headline=n_headline, n_per_output=n_per_output, seed=seed,
                           reference=list(arms)[0], progress=False)
    hs, names, rows = res.samples["headline"], list(arms), []
    for i, ref in enumerate(names):
        for a in names[i + 1:]:
            d = hs[a] - hs[ref]
            for k, key in enumerate(HEADLINE_KEYS):
                v = d[:, k][np.isfinite(d[:, k])]
                lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
                rows.append(dict(arm=a, reference=ref, metric=key,
                                 diff=float(res.point.loc[a, key] - res.point.loc[ref, key]),
                                 lo=float(lo), hi=float(hi), ci_excludes_zero=bool(lo > 0 or hi < 0)))
    return dict(ci=res.ci, diffs=pd.DataFrame(rows), per_output_ci=res.per_output_ci,
                per_output_diffs=res.per_output_diffs)


def fpr_pairs(arms: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """L4-L5 canal false-positive rate (H2) per arm and every pairwise difference, seed
    means. Studies are resampled from those annotated for that output; all arms share them."""
    prep, ids = {}, None
    for n, frames in arms.items():
        prep[n] = []
        for d in frames:
            g = d[d.condition_level == L4L5_CANAL].sort_values("study_id")
            if ids is None:
                ids = g.study_id.to_numpy()
            elif not np.array_equal(ids, g.study_id.to_numpy()):
                raise ValueError(f"{n}: different L4-L5 canal studies")
            prep[n].append((g.true_label.to_numpy(int), g.pred_label.to_numpy(int)))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), (n_boot, len(ids)))
    point = {n: float(np.mean([_l4l5_fpr(y, p) for y, p in v])) for n, v in prep.items()}
    samp = {n: np.array([np.mean([_l4l5_fpr(y[i], p[i]) for y, p in v]) for i in draws])
            for n, v in prep.items()}
    names, rows = list(arms), []
    for n in names:
        lo, hi = np.nanpercentile(samp[n], [2.5, 97.5])
        rows.append(dict(arm=n, reference="", value=point[n], lo=lo, hi=hi, ci_excludes_zero=np.nan))
    for i, ref in enumerate(names):
        for a in names[i + 1:]:
            lo, hi = np.nanpercentile(samp[a] - samp[ref], [2.5, 97.5])
            rows.append(dict(arm=a, reference=ref, value=point[a] - point[ref], lo=lo, hi=hi,
                             ci_excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


# --- hypotheses (protocol Section 2, judged with Section 8's last rule) ----------------
def hypotheses(diffs: pd.DataFrame, fpr: pd.DataFrame) -> list[dict]:
    """H1: macro QWK higher than LumbarNet-25; H2: L4-L5 canal FPR lower. Both at argmax,
    each needing a paired 95% interval that excludes zero. Judged on PRIMARY_ARM; the
    nnU-Net arm is reported beside it (primary=False)."""
    out = []
    for arm in ARMS:
        q = diffs[(diffs.arm == arm) & (diffs.reference == BASELINE_ARM) & (diffs.metric == "macro_qwk")].iloc[0]
        f = fpr[(fpr.arm == arm) & (fpr.reference == BASELINE_ARM)].iloc[0]
        out.append(dict(hypothesis="H1", arm=arm, primary=arm == PRIMARY_ARM, diff=float(q["diff"]), lo=float(q.lo), hi=float(q.hi),
                        supported=bool(q.lo > 0)))
        out.append(dict(hypothesis="H2", arm=arm, primary=arm == PRIMARY_ARM, diff=float(f.value), lo=float(f.lo), hi=float(f.hi),
                        supported=bool(f.hi < 0)))
    return out
