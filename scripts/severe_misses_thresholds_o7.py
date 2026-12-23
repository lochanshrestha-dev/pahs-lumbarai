#!/usr/bin/env python3
"""E1 / E2 on VALIDATION only: where missed Severe labels go, and cross-fitted Severe thresholds. CPU.

    python scripts/severe_misses_thresholds_o7.py [--out DIR] [--n-boot 2000]

Report only (PI, 23 Dec 2026; docs/protocol_v6_decisions.md). Nothing is frozen: no threshold is
written to data/, and the thresholds here must not be used on any other data.

1. misses.csv: true Severe labels called Severe / Moderate / Normal-Mild at argmax, overall and per condition.
2. Thresholds by the Phase 2 rule (metrics.tune_severe_thresholds: per output, the highest P(Severe)
   threshold with sensitivity >= 0.90; otherwise argmax of Normal/Mild and Moderate), tuned on one
   study-level half (calibration.study_halves, seed 42) and applied to the other, both ways. An output
   with no Severe label in the tuning half stays on argmax. E1 / E2 use the frozen T (as defined);
   "refit_T" repeats it with each member's T also fitted on the tuning half only.
Flags, fixed before the results: "few" = fewer than 10 Severe in either half (the 0.90 target then means
all of them, so the threshold is the lowest single Severe score); "very few" = fewer than 5 (Phase 2 cut-off).

CIs: paired study bootstrap (same draws as bootstrap.paired_bootstrap) with the cross-fitted calls held
fixed, so they leave out the uncertainty of the thresholds themselves.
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
from pahs_lumbarai.calibration import apply_temperature, average_probs, fit_temperature, study_halves  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import BOOTSTRAP_HEADLINE, BOOTSTRAP_SEED, CONDITIONS, LABEL_COLS  # noqa: E402
from pahs_lumbarai.final_eval import at_threshold  # noqa: E402
from pahs_lumbarai.metrics import tune_severe_thresholds  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402
from severe_operating_o7 import rate, study_counts  # noqa: E402

FEW, VERY_FEW = 10, 5
KEY = ["study_id", "condition_level", "true_label"]


def misses(df: pd.DataFrame) -> pd.DataFrame:
    s = df[df.true_label == 2]
    cond = s.condition_level.str.rsplit("_", n=2).str[0]
    rows = []
    for name, m in [("overall", np.ones(len(s), bool))] + [(c, (cond == c).to_numpy()) for c in CONDITIONS]:
        n = np.bincount(s.pred_label[m].astype(int), minlength=3)
        rows.append(dict(condition=name, n_severe=int(n.sum()), called_severe=int(n[2]),
                         called_moderate=int(n[1]), called_normal_mild=int(n[0])))
    return pd.DataFrame(rows)


def cross_threshold(tune: pd.DataFrame, apply: pd.DataFrame, half: set):
    """Thresholds tuned on the studies in `half`, applied to the others."""
    th = tune_severe_thresholds(tune[tune.study_id.isin(half)])
    return at_threshold(apply[~apply.study_id.isin(half)], th), th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/protocol_v6_severe_val/thresholds"))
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

    members = {"E1": B4, "E2": VIT}
    A, B = study_halves(base.study_id)
    ens = {k: average_probs([apply_temperature(dfs[n], fz["models"][n]["T"]) for n in v]) for k, v in members.items()}
    miss = pd.concat([misses(d).assign(model=k) for k, d in ens.items()])

    calls, th = {}, {}
    for k, v in members.items():
        calls[k, "argmax"] = ens[k]
        parts, refit = [], []
        for name, half in (("A", A), ("B", B)):
            p, th[k, name] = cross_threshold(ens[k], ens[k], half)
            parts.append(p)
            Ts = [fit_temperature(dfs[n][dfs[n].study_id.isin(half)])["T"] for n in v]
            e = average_probs([apply_temperature(dfs[n], T) for n, T in zip(v, Ts)])
            refit.append(cross_threshold(e, e, half)[0])
        order = lambda ps: pd.concat(ps).sort_values(["study_id", "condition_level"]).reset_index(drop=True)
        calls[k, "threshold"], calls[k, "threshold_refit_T"] = order(parts), order(refit)
    checks.append(("every label called once, by the other half's threshold",
                   all(d[KEY].equals(ens["E1"][KEY]) for d in calls.values()), ""))

    # per-output thresholds, Severe counts and flags
    sev = base[base.true_label == 2]
    na, nb = (sev[sev.study_id.isin(h)].condition_level.value_counts() for h in (A, B))
    out_rows = []
    for c in LABEL_COLS:
        a, b = int(na.get(c, 0)), int(nb.get(c, 0))
        r = dict(output=c, severe_half_a=a, severe_half_b=b,
                 flag="very few" if min(a, b) < VERY_FEW else "few" if min(a, b) < FEW else "")
        for k in members:
            r.update({f"{k}_thr_a": th[k, "A"][c], f"{k}_thr_b": th[k, "B"][c]})
            g = calls[k, "threshold"].query("condition_level == @c")
            n = study_counts(g, np.sort(g.study_id.unique())).sum(0)
            r.update({f"{k}_tp": int(n[0]), f"{k}_fn": int(n[1]), f"{k}_fp": int(n[2])})
        out_rows.append(r)
    outputs = pd.DataFrame(out_rows)
    ok_cols = set(outputs[outputs.flag == ""].output)

    ids = np.sort(base.study_id.unique())
    W = np.stack(list(draws(ids, args.n_boot)))
    res = []
    for scope, cols in (("all outputs", set(LABEL_COLS)), ("unflagged outputs", ok_cols), ("flagged outputs", set(LABEL_COLS) - ok_cols)):
        for op in ("argmax", "threshold", "threshold_refit_T"):
            P, S = {}, {}
            for k in members:
                d = calls[k, op]
                c = study_counts(d[d.condition_level.isin(cols)], ids)
                P[k], S[k] = rate(c.sum(0)), rate(W @ c)
                P[k]["false_alarms_per_study"] = c[:, 2].sum() / len(ids)
                S[k]["false_alarms_per_study"] = (W @ c)[:, 2] / len(ids)
            for m in ("sens", "spec", "ppv", "false_alarms_per_study"):
                for k, p, s in [(k, P[k][m], S[k][m]) for k in members] + [("E2 - E1", P["E2"][m] - P["E1"][m], S["E2"][m] - S["E1"][m])]:
                    lo, hi = np.nanpercentile(s, [2.5, 97.5])
                    res.append(dict(scope=scope, op=op, metric=m, model=k, value=float(p), lo=lo, hi=hi))
    res = pd.DataFrame(res)
    halves = []
    for k in members:
        for tuned, h in (("A", B), ("B", A)):
            d = calls[k, "threshold"]
            d = d[d.study_id.isin(h)]
            c = study_counts(d, np.sort(d.study_id.unique())).sum(0)
            halves.append(dict(model=k, tuned_on=tuned, n_studies=d.study_id.nunique(),
                               **dict(zip(("tp", "fn", "fp", "tn"), map(int, c))), **{x: float(y) for x, y in rate(c).items()}))
    halves = pd.DataFrame(halves)

    checks = [(n, bool(ok), d) for n, ok, d in checks]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for n, t in (("misses", miss), ("outputs_NOT_FROZEN", outputs), ("pooled", res), ("halves", halves)):
        t.to_csv(out / f"{n}.csv", index=False)
    passed = all(c[1] for c in checks)
    (out / "summary.json").write_text(json.dumps(dict(passed=passed, checks=checks, n_boot=args.n_boot,
                                                      note="report only; no threshold here is frozen"), indent=2))
    log_run(out, cfg, seed=BOOTSTRAP_SEED, manifest_path=manifest, extra=dict(partition="val", n_boot=args.n_boot))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(miss.to_string(index=False), "\n")
    print(outputs.round(3).to_string(index=False), "\n")
    print(halves.round(4).to_string(index=False), "\n")
    r = res.assign(v=[f"{a:.4f} ({b:.4f} to {c:.4f})" for a, b, c in zip(res.value, res.lo, res.hi)])
    print(r.pivot_table(index=["scope", "op", "metric"], columns="model", values="v", aggfunc="first").to_string())
    for n, ok, d in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {n}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
