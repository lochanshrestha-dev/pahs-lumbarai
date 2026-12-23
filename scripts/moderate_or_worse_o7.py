#!/usr/bin/env python3
"""E1 / E2 on VALIDATION only: "Moderate or worse" at the top grade (argmax) as the flag. CPU.

    python scripts/moderate_or_worse_o7.py [--out DIR] [--n-boot 2000]

Report only (PI, 23 Dec 2026; docs/protocol_v6_decisions.md); nothing is frozen or chosen.
A label is flagged when the ensemble's top grade is Moderate or Severe. Overall and per condition:
  severe_flagged     share of true Severe labels flagged
  severe_called_nm   share of true Severe labels called Normal/Mild (1 - severe_flagged)
  moderate_flagged   share of true Moderate labels flagged
  spec_nm            share of true Normal/Mild labels not flagged
  ppv                share of flagged labels that are truly Moderate or Severe
  false_flags        flagged true Normal/Mild labels per study (all 296 studies in the denominator)
CIs: paired study bootstrap, the draws of bootstrap.paired_bootstrap, percentile 95%.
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
from pahs_lumbarai.calibration import apply_temperature, average_probs  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import BOOTSTRAP_HEADLINE, BOOTSTRAP_SEED, CONDITIONS  # noqa: E402
from pahs_lumbarai.metrics import binary_counts, confusion, rates  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

KEY = ["study_id", "condition_level", "true_label"]


def study_confusion(df: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    """[study, 9]: counts of true * 3 + called."""
    pos = np.searchsorted(ids, df.study_id.to_numpy())
    code = df.true_label.to_numpy(int) * 3 + df.pred_label.to_numpy(int)
    return np.bincount(pos * 9 + code, minlength=9 * len(ids)).reshape(len(ids), 9)


def flag_metrics(c: np.ndarray, n_studies: int) -> dict:
    """c: [..., 9] confusion counts."""
    c = np.asarray(c, float).reshape(*np.shape(c)[:-1], 3, 3)
    n, fl = c.sum(-1), c[..., 1:].sum(-1)              # per true grade: labels, flagged
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(severe_flagged=fl[..., 2] / n[..., 2], severe_called_nm=c[..., 2, 0] / n[..., 2],
                    n_severe_called_nm=c[..., 2, 0], moderate_flagged=fl[..., 1] / n[..., 1],
                    spec_nm=c[..., 0, 0] / n[..., 0], ppv=(fl[..., 1] + fl[..., 2]) / fl.sum(-1),
                    false_flags=fl[..., 0] / n_studies)


def analyse(ens: dict, ids: np.ndarray, n_boot: int):
    W = np.stack(list(draws(ids, n_boot)))
    res, cm = [], []
    for scope in ("overall", *CONDITIONS):
        P, S = {}, {}
        for k, d in ens.items():
            g = d if scope == "overall" else d[d.condition_level.str.startswith(scope + "_l")]
            c = study_confusion(g, ids)
            P[k], S[k] = flag_metrics(c.sum(0), len(ids)), flag_metrics(W @ c, len(ids))
            t = c.sum(0).reshape(3, 3)
            cm += [dict(scope=scope, model=k, true=n, normal_mild=int(t[i, 0]), moderate=int(t[i, 1]), severe=int(t[i, 2]))
                   for i, n in enumerate(("normal_mild", "moderate", "severe"))]
        for m in P["E1"]:
            for k, v, s in [(k, P[k][m], S[k][m]) for k in ens] + [("E2 - E1", P["E2"][m] - P["E1"][m], S["E2"][m] - S["E1"][m])]:
                lo, hi = np.nanpercentile(s, [2.5, 97.5])
                res.append(dict(scope=scope, metric=m, model=k, value=float(v), lo=lo, hi=hi))
    return pd.DataFrame(res), pd.DataFrame(cm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/protocol_v6_severe_val/moderate_or_worse"))
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_HEADLINE)
    args = ap.parse_args()
    fz = check_freeze(ROOT / "data/objective7/freeze.json")
    cfg = load_config(ROOT / "configs/phase1.yaml")
    manifest = ROOT / cfg["split"]["manifest"]
    checks = [("split hash as frozen", file_sha256(manifest) == fz["split_sha256"], "")]
    dfs = load_models(fz, ROOT / "outputs/phase2_task5/stage2",
                      ROOT / "outputs/objective7_task4/kaggle/outputs/final/val_pass1", checks)
    base = dfs[B4[0]]
    val = set(studies(load_manifest(manifest), "val"))
    checks.append(("7,286 validation labels, same rows in all models", len(base) == N_LABELS
                   and set(base.study_id) <= val and all(d[KEY].equals(base[KEY]) for d in dfs.values()), ""))
    if len(dfs) != 6 or not all(c[1] for c in checks):
        raise SystemExit(f"STOP: inputs do not match the frozen files: {checks}")
    ens = {k: average_probs([apply_temperature(dfs[n], fz["models"][n]["T"]) for n in v])
           for k, v in (("E1", B4), ("E2", VIT))}
    ids = np.sort(base.study_id.unique())
    res, cm = analyse(ens, ids, args.n_boot)

    # against the project's own metric code
    same = True
    for k, d in ens.items():
        y, p = d.true_label.to_numpy(int), d.pred_label.to_numpy(int)
        same &= np.array_equal(cm[(cm.scope == "overall") & (cm.model == k)][["normal_mild", "moderate", "severe"]].to_numpy(), confusion(y, p))
        r = rates(binary_counts(y >= 1, p >= 1))
        got = res[(res.scope == "overall") & (res.model == k)].set_index("metric").value
        same &= abs(got.spec_nm - r["spec"]) < 1e-12 and abs(got.ppv - r["ppv"]) < 1e-12
    checks.append(("confusion, specificity and PPV equal metrics.py", same, ""))
    parts = cm[cm.scope != "overall"].groupby(["model", "true"])[["normal_mild", "moderate", "severe"]].sum()
    whole = cm[cm.scope == "overall"].set_index(["model", "true"])[["normal_mild", "moderate", "severe"]]
    checks.append(("the five conditions add up to the overall counts", parts.sort_index().equals(whole.sort_index()), ""))

    checks = [(n, bool(ok), d) for n, ok, d in checks]
    passed = all(c[1] for c in checks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "flag_metrics.csv", index=False)
    cm.to_csv(out / "confusion.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(passed=passed, checks=checks, n_boot=args.n_boot), indent=2))
    log_run(out, cfg, seed=BOOTSTRAP_SEED, manifest_path=manifest, extra=dict(partition="val", n_boot=args.n_boot))
    pd.set_option("display.width", 200)
    print(cm.to_string(index=False), "\n")
    r = res.assign(v=[f"{a:.4f} ({b:.4f} to {c:.4f})" for a, b, c in zip(res.value, res.lo, res.hi)])
    print(r.pivot_table(index=["scope", "metric"], columns="model", values="v", aggfunc="first", sort=False).to_string())
    for n, ok, _ in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {n}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
