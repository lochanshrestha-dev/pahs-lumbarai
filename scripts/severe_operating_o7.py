#!/usr/bin/env python3
"""Severe calls of B4 and ViT (nnU-Net arm) and of E1 / E2, on VALIDATION only. CPU.

    python scripts/severe_operating_o7.py [--out DIR] [--n-boot 2000]

Report only, for the PI's protocol v6 intention (docs/protocol_v6_decisions.md); chooses nothing.
Reads the six saved validation prediction files behind the signed Objective 7 freeze file, with
the same hash gate as compare_objective7.py; no test file is opened.

A label is called Severe when Severe is the argmax. Pooled over all 25 outputs: sensitivity,
specificity, PPV. L4-L5 canal: sensitivity, and false-positive rate = share of non-Severe labels
called Severe (as in H2). Seed means: the metric per seed, then averaged. E1 / E2: the scaled
probabilities averaged (frozen T), then argmax.

Paired bootstrap over studies, 2,000 resamples, percentile 95% CI. Pooled metrics use the draws of
bootstrap.paired_bootstrap; L4-L5 canal draws only studies annotated there (as final_eval does).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_objective7 import B4, N_LABELS, VIT, check_freeze, draws, load_models  # noqa: E402
from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.calibration import apply_temperature, average_probs  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import BOOTSTRAP_HEADLINE, BOOTSTRAP_SEED  # noqa: E402
from pahs_lumbarai.final_eval import fpr_pairs  # noqa: E402
from pahs_lumbarai.metrics import L4L5_CANAL, summarize  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

N_CHECK = 150
SCOPES = {"pooled": ("sens", "spec", "ppv"), "l4l5_canal": ("sens", "fpr")}
CONTRASTS = [("ViT", "B4"), ("E2", "E1"), ("E1", "B4"), ("E2", "ViT"), ("E2", "B4")]


def study_counts(df: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    """[study, (tp, fn, fp, tn)] for Severe calls."""
    sev, call = df.true_label.to_numpy() == 2, df.pred_label.to_numpy() == 2
    pos = np.searchsorted(ids, df.study_id.to_numpy())
    return np.stack([np.bincount(pos[m], minlength=len(ids)) for m in
                     (sev & call, sev & ~call, ~sev & call, ~sev & ~call)], 1)


def rate(c: np.ndarray) -> dict:
    """Rates from counts [..., 4]; NaN where the denominator is 0."""
    tp, fn, fp, tn = np.moveaxis(np.asarray(c, float), -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(sens=tp / (tp + fn), spec=tn / (tn + fp), ppv=tp / (tp + fp), fpr=fp / (fp + tn))


def analyse(arms: dict, n_boot: int):
    """arms: {name: [df per seed]} -> (levels, contrasts), long tables."""
    lev, con = [], []
    for scope, metrics in SCOPES.items():
        sub = {k: [d if scope == "pooled" else d[d.condition_level == L4L5_CANAL] for d in v] for k, v in arms.items()}
        ids = np.sort(next(iter(sub.values()))[0].study_id.unique())
        W = np.stack(list(draws(ids, n_boot)))
        cnt = {k: [study_counts(d, ids) for d in v] for k, v in sub.items()}
        pt = {k: [rate(c.sum(0)) for c in v] for k, v in cnt.items()}
        bs = {k: [rate(W @ c) for c in v] for k, v in cnt.items()}
        for m in metrics:
            P = {k: float(np.mean([r[m] for r in v])) for k, v in pt.items()}
            S = {k: np.mean([r[m] for r in v], 0) for k, v in bs.items()}
            for k in arms:
                lo, hi = np.nanpercentile(S[k], [2.5, 97.5])
                lev.append(dict(scope=scope, metric=m, arm=k, value=P[k], lo=lo, hi=hi))
            for a, b in CONTRASTS:
                lo, hi = np.nanpercentile(S[a] - S[b], [2.5, 97.5])
                con.append(dict(scope=scope, metric=m, arm=a, reference=b, diff=P[a] - P[b], lo=lo, hi=hi,
                                ci_excludes_zero=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(lev), pd.DataFrame(con)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/protocol_v6_severe_val"))
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_HEADLINE)
    args = ap.parse_args()
    fz = check_freeze(ROOT / "data/objective7/freeze.json")
    cfg = load_config(ROOT / "configs/phase1.yaml")
    manifest = ROOT / cfg["split"]["manifest"]
    checks = [("split hash as frozen", file_sha256(manifest) == fz["split_sha256"], "")]
    dfs = load_models(fz, ROOT / "outputs/phase2_task5/stage2",
                      ROOT / "outputs/objective7_task4/kaggle/outputs/final/val_pass1", checks)
    if len(dfs) != 6 or not all(c[1] for c in checks):
        raise SystemExit(f"STOP: inputs do not match the frozen files: {checks}")
    val = set(studies(load_manifest(manifest), "val"))
    base = dfs[B4[0]]
    key = ["study_id", "condition_level", "true_label"]
    checks.append(("7,286 labels, all validation studies, same rows in all models",
                   len(base) == N_LABELS and set(base.study_id) <= val and all(d[key].equals(base[key]) for d in dfs.values()), ""))
    if not checks[-1][1]:
        raise SystemExit("STOP: rows are not the validation labels")

    ens = {k: average_probs([apply_temperature(dfs[n], fz["models"][n]["T"]) for n in fz["ensembles"][k]["members"]])
           for k in ("E1", "E2")}
    arms = {"B4": [dfs[n] for n in B4], "ViT": [dfs[n] for n in VIT], "E1": [ens["E1"]], "E2": [ens["E2"]]}
    lev, con = analyse(arms, args.n_boot)

    # counts per single model and ensemble, checked against the project's own metric code
    rows, same = [], True
    for n, d in {**dfs, **ens}.items():
        h = summarize(d)[1]
        for scope in SCOPES:
            g = d if scope == "pooled" else d[d.condition_level == L4L5_CANAL]
            c = study_counts(g, np.sort(g.study_id.unique())).sum(0)
            r = {k: float(v) for k, v in rate(c).items()}
            want = ({k: h[f"pooled_{k}"] for k in ("sens", "spec", "ppv")} if scope == "pooled"
                    else {k: h[f"l4l5_canal_{k}"] for k in ("sens", "fpr")})
            same &= all(abs(r[k] - w) < 1e-12 for k, w in want.items())
            rows.append(dict(model=n, scope=scope, **dict(zip(("tp", "fn", "fp", "tn"), map(int, c))), **r))
    runs = pd.DataFrame(rows)
    checks.append(("rates equal metrics.summarize for all 8 models", bool(same), ""))
    # same draws in the same order, so equality on the first N_CHECK resamples is enough (paired_bootstrap
    # also computes every QWK and AUC, which is slow); the reported CIs use all n_boot
    ref = paired_bootstrap(arms, n_headline=N_CHECK, n_per_output=0, progress=False).ci
    short = analyse(arms, N_CHECK)[0]
    ref = ref[ref.metric.isin(["pooled_sens", "pooled_spec", "pooled_ppv"])].set_index(["arm", "metric"])
    gap = max(abs(r[k] - ref.loc[(r.arm, f"pooled_{r.metric}"), k]) for r in
              (s for _, s in short[short.scope == "pooled"].iterrows()) for k in ("lo", "hi"))
    checks.append((f"pooled CIs equal bootstrap.paired_bootstrap ({N_CHECK} resamples)", gap < 1e-12, f"largest difference {gap:.1e}"))
    h2 = fpr_pairs(arms, args.n_boot, BOOTSTRAP_SEED)
    h2 = h2[h2.reference == ""].set_index("arm")
    f = lev[(lev.scope == "l4l5_canal") & (lev.metric == "fpr")].set_index("arm")
    gap = max(abs(f.loc[a, k] - h2.loc[a, k]) for a in arms for k in ("value", "lo", "hi"))
    checks.append(("L4-L5 canal FPR and CIs equal final_eval.fpr_pairs (H2 code)", gap < 1e-12, f"largest difference {gap:.1e}"))
    checks = [(n, bool(ok), d) for n, ok, d in checks]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lev.to_csv(out / "levels.csv", index=False)
    con.to_csv(out / "contrasts.csv", index=False)
    runs.to_csv(out / "models.csv", index=False)
    passed = all(c[1] for c in checks)
    (out / "summary.json").write_text(json.dumps(dict(passed=passed, checks=checks, n_boot=args.n_boot), indent=2))
    log_run(out, cfg, seed=BOOTSTRAP_SEED, manifest_path=manifest, extra=dict(partition="val", n_boot=args.n_boot))
    pd.set_option("display.width", 200)
    for t in (runs, lev, con):
        print(t.round(4).to_string(index=False), "\n")
    for n, ok, d in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {n} {d}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
