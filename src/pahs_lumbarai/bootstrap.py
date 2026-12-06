"""Patient-level paired bootstrap.

* Resampling unit is the patient (study). Every arm in one call is scored on
  the same resampled patients, so differences between arms are paired.
* Headline metrics: 2,000 resamples over all test patients.
* Per-output metrics: 1,000 resamples per output, drawing only from patients
  annotated for that output.
* An arm can hold several seeds; each metric is computed per seed and then
  averaged, so arms are compared on seed means (protocol: >= 3 seeds per arm).

With a single arm and a single seed, the random draws are the same sequence
LumbarNet-25's evaluate.py used (default_rng(42); headline draws first, then
per-output draws in LABEL_COLS order), so the published CIs reproduce exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .constants import (BOOTSTRAP_HEADLINE, BOOTSTRAP_PER_OUTPUT, BOOTSTRAP_SEED,
                        LABEL_COLS)
from .metrics import Arrays, headline_core, per_output_core

HEADLINE_KEYS = ["macro_qwk", "macro_qwk_l2l3_to_l4l5", "macro_auc_severe",
                 "macro_auc_mod_or_worse", "pooled_sens", "pooled_spec",
                 "pooled_ppv", "pooled_f1"]
PER_OUTPUT_KEYS = ["qwk", "auc_severe", "auc_mod_or_worse", "sens_severe",
                   "spec_severe", "fpr_severe"]


def _as_arm(x) -> list[pd.DataFrame]:
    return list(x) if isinstance(x, (list, tuple)) else [x]


@dataclass
class _Prepared:
    arrays: list[Arrays]                 # one per seed, rows aligned
    row_study_pos: np.ndarray            # index into `studies` per row


@dataclass
class BootstrapResult:
    point: pd.DataFrame                  # arm x metric (seed mean on full data)
    ci: pd.DataFrame                     # rows (arm, metric), cols lo/hi
    diffs: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_output_point: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_output_ci: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_output_diffs: pd.DataFrame = field(default_factory=pd.DataFrame)
    samples: dict = field(default_factory=dict)


def _prepare(arms: dict) -> tuple[np.ndarray, dict[str, _Prepared]]:
    keyed = None
    prepared = {}
    studies = None
    for name, seeds in arms.items():
        arrs = []
        for df in _as_arm(seeds):
            df = df.sort_values(["study_id", "condition_level"]).reset_index(drop=True)
            key = list(zip(df.study_id, df.condition_level))
            if keyed is None:
                keyed = key
                studies = np.sort(df.study_id.unique())
            elif key != keyed:
                raise ValueError(
                    f"Arm '{name}' does not cover the same (study, output) rows as the "
                    "first arm; a paired bootstrap needs identical rows.")
            arrs.append(Arrays(df))
        pos = np.searchsorted(studies, arrs[0].study)
        prepared[name] = _Prepared(arrs, pos)
    return studies, prepared


def _seed_mean(dicts: list[dict], keys) -> dict:
    return {k: float(np.nanmean([d[k] for d in dicts]))
            if np.isfinite([d[k] for d in dicts]).any() else np.nan for k in keys}


def _rows_for(counts: np.ndarray, row_pos: np.ndarray) -> np.ndarray:
    w = counts[row_pos]
    return np.repeat(np.arange(len(row_pos)), w)


def _ci(samples: np.ndarray, alpha: float = 0.05):
    # Outputs with no Severe case have all-NaN Severe AUC; NaN CI is the right answer.
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return lo, hi


def _p_two_sided(d: np.ndarray) -> float:
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return np.nan
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def paired_bootstrap(arms: dict, n_headline: int = BOOTSTRAP_HEADLINE,
                     n_per_output: int = BOOTSTRAP_PER_OUTPUT, seed: int = BOOTSTRAP_SEED,
                     reference: str | None = None, progress: bool = True) -> BootstrapResult:
    """Bootstrap one or more arms on the same patients.

    arms: {name: long_df or [long_df per seed]}. All frames must hold the
          same (study_id, condition_level) rows.
    reference: arm that differences are taken against (other minus reference).
               Defaults to the first arm.
    """
    names = list(arms)
    reference = reference or names[0]
    studies, prep = _prepare(arms)
    rng = np.random.default_rng(seed)
    it = range(n_headline)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="bootstrap headline")
        except ImportError:
            pass

    # Point estimates on the full data
    point = {}
    for n in names:
        point[n] = _seed_mean([headline_core(a.y, a.p, a.prob, a.out) for a in prep[n].arrays],
                              HEADLINE_KEYS)

    # Headline resamples
    hs = {n: np.full((n_headline, len(HEADLINE_KEYS)), np.nan) for n in names}
    n_st = len(studies)
    for b in it:
        draw = rng.choice(studies, n_st)
        counts = np.bincount(np.searchsorted(studies, draw), minlength=n_st)
        for n in names:
            rows = _rows_for(counts, prep[n].row_study_pos)
            vals = [headline_core(a.y[rows], a.p[rows], a.prob[rows], a.out[rows])
                    for a in prep[n].arrays]
            m = _seed_mean(vals, HEADLINE_KEYS)
            hs[n][b] = [m[k] for k in HEADLINE_KEYS]

    ci_rows, diff_rows = [], []
    for n in names:
        lo, hi = _ci(hs[n])
        for i, k in enumerate(HEADLINE_KEYS):
            ci_rows.append(dict(arm=n, metric=k, point=point[n][k], lo=lo[i], hi=hi[i]))
        if n != reference:
            d = hs[n] - hs[reference]
            dlo, dhi = _ci(d)
            for i, k in enumerate(HEADLINE_KEYS):
                diff_rows.append(dict(arm=n, reference=reference, metric=k,
                                      diff=point[n][k] - point[reference][k],
                                      lo=dlo[i], hi=dhi[i], p=_p_two_sided(d[:, i]),
                                      ci_excludes_zero=bool(dlo[i] > 0 or dhi[i] < 0)))

    result = BootstrapResult(
        point=pd.DataFrame(point).T[HEADLINE_KEYS],
        ci=pd.DataFrame(ci_rows), diffs=pd.DataFrame(diff_rows),
        samples={"headline": hs},
    )

    if n_per_output:
        _per_output(result, names, reference, prep, rng, n_per_output, progress)
    return result


def _per_output(result, names, reference, prep, rng, n_rep, progress):
    first = prep[names[0]].arrays[0]
    cols = LABEL_COLS
    if progress:
        try:
            from tqdm.auto import tqdm
            cols = tqdm(LABEL_COLS, desc="bootstrap per output")
        except ImportError:
            pass
    pt_rows, ci_rows, diff_rows = [], [], []
    for o_name in cols:
        o = LABEL_COLS.index(o_name)
        mask = first.out == o
        if not mask.any():
            continue
        idx = np.nonzero(mask)[0]
        st = first.study[idx]
        ss = np.sort(np.unique(st))
        pos = np.searchsorted(ss, st)
        pts = {}
        for n in names:
            vals = [per_output_core(a.y[idx], a.p[idx], a.prob[idx]) for a in prep[n].arrays]
            pts[n] = _seed_mean(vals, PER_OUTPUT_KEYS)
            pt_rows.append(dict(arm=n, output=o_name, **pts[n]))
        samp = {n: np.full((n_rep, len(PER_OUTPUT_KEYS)), np.nan) for n in names}
        for b in range(n_rep):
            draw = rng.choice(ss, len(ss))
            counts = np.bincount(np.searchsorted(ss, draw), minlength=len(ss))
            rows = idx[_rows_for(counts, pos)]
            for n in names:
                vals = [per_output_core(a.y[rows], a.p[rows], a.prob[rows])
                        for a in prep[n].arrays]
                m = _seed_mean(vals, PER_OUTPUT_KEYS)
                samp[n][b] = [m[k] for k in PER_OUTPUT_KEYS]
        for n in names:
            lo, hi = _ci(samp[n])
            for i, k in enumerate(PER_OUTPUT_KEYS):
                ci_rows.append(dict(arm=n, output=o_name, metric=k, point=pts[n][k],
                                    lo=lo[i], hi=hi[i]))
            if n != reference:
                d = samp[n] - samp[reference]
                dlo, dhi = _ci(d)
                for i, k in enumerate(PER_OUTPUT_KEYS):
                    diff_rows.append(dict(arm=n, reference=reference, output=o_name, metric=k,
                                          diff=pts[n][k] - pts[reference][k],
                                          lo=dlo[i], hi=dhi[i], p=_p_two_sided(d[:, i])))
    result.per_output_point = pd.DataFrame(pt_rows)
    result.per_output_ci = pd.DataFrame(ci_rows)
    result.per_output_diffs = pd.DataFrame(diff_rows)
