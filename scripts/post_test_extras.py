#!/usr/bin/env python3
"""Phase 2, after the test run: three rescorings of the saved test predictions.

Added 18 Dec 2026 at the PI's request, after the test results had been read. No
model is run and no choice depends on these numbers; they are reported as added
after the test.

1. LumbarNet-25 temperature. One T fitted on LumbarNet-25's validation predictions
   (its own evaluate.py --split val), the same way as ours (calibration.fit_temperature,
   unweighted log loss); validation only. Written to
   data/calibration/lumbarnet25_temperature.json, then applied to its test
   predictions, so calibration is compared scaled with scaled and raw with raw.
2. Other papers' units: QWK pooled over the levels of each condition (and over all
   labels), and Gwet's AC1 for the binary Moderate-or-worse call, at the
   highest-probability grade.
3. 95% CIs and paired differences against LumbarNet-25: patient-level bootstrap of the
   296 test studies, 2,000 resamples, seed 42; our arms as seed means within each
   resample, as in bootstrap.paired_bootstrap (whose resamples these are not).

  python scripts/post_test_extras.py --pred-dir outputs/phase2_task6/test/outputs/final/test \
      --baseline <LumbarNet-25 test_set_predictions.csv> --baseline-val <its val_set_predictions.csv> \
      --extra lumbarnet25_t2t1=<csv> lumbarnet25_t2only=<csv> --out outputs/phase2_task6/post_test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pahs_lumbarai import calibration as cal  # noqa: E402
from pahs_lumbarai.metrics import (_EPS, LONG_COLS, PROB_COLS, RSNA_SAMPLE_WEIGHTS, brier,  # noqa: E402
                                   gwet_ac1, log_loss, qwk, rsna_weighted_log_loss, validate_long)

T_FILE = ROOT / "data" / "calibration" / "lumbarnet25_temperature.json"
N_BOOT, SEED = 2000, 42
GROUPS = {"all": None,
          "canal": ("spinal_canal_stenosis",),
          "foramen": ("left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing"),
          "subarticular": ("left_subarticular_stenosis", "right_subarticular_stenosis"),
          "left_foramen": ("left_neural_foraminal_narrowing",),
          "right_foramen": ("right_neural_foraminal_narrowing",),
          "left_subarticular": ("left_subarticular_stenosis",),
          "right_subarticular": ("right_subarticular_stenosis",)}
RSNA = {"spinal": ("spinal_canal_stenosis",), "foraminal": GROUPS["foramen"], "subarticular": GROUPS["subarticular"]}


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p) -> pd.DataFrame:
    d = pd.read_csv(p)[LONG_COLS]
    return validate_long(d[d.true_label >= 0]).sort_values(["study_id", "condition_level"]).reset_index(drop=True)


class Scorer:
    """All metrics as functions of per-study resample counts C [B, n_studies]."""

    def __init__(self, ref: pd.DataFrame):
        self.studies, self.srow = np.unique(ref.study_id.to_numpy(), return_inverse=True)
        self.cond = ref.condition_level.str.rsplit("_", n=2).str[0].to_numpy()
        self.y = ref.true_label.to_numpy(int)
        self.key = ref[["study_id", "condition_level", "true_label"]].to_numpy()
        n = len(ref)
        self.gmask = {g: np.ones(n, bool) if c is None else np.isin(self.cond, c) for g, c in GROUPS.items()}
        self.sp = self.cond == "spinal_canal_stenosis"

    def W(self, C):
        return C[:, self.srow]

    def agreement(self, W, p):
        """Pooled QWK and Gwet AC1 (Moderate or worse) per group, [B] each."""
        out = {}
        for g, m in self.gmask.items():
            code = (self.y[m] * 3 + p[m])
            oh = sparse.csr_matrix((np.ones(m.sum()), (np.arange(m.sum()), code)), shape=(m.sum(), 9))
            o = np.asarray((oh.T @ W[:, m].T).T).reshape(-1, 3, 3)          # [B, 3, 3] weighted confusion
            tot = o.sum((1, 2))
            e = o.sum(2)[:, :, None] * o.sum(1)[:, None, :] / tot[:, None, None]
            w = (np.arange(3)[:, None] - np.arange(3)[None, :]) ** 2
            out[f"pooled_qwk_{g}"] = 1 - (w * o).sum((1, 2)) / (w * e).sum((1, 2))
            pa = (o[:, 0, 0] + o[:, 1:, 1:].sum((1, 2))) / tot
            pi = (o[:, 1:, :].sum((1, 2)) + o[:, :, 1:].sum((1, 2))) / (2 * tot)
            pe = 2 * pi * (1 - pi)
            out[f"gwet_ac1_mod_or_worse_{g}"] = (pa - pe) / (1 - pe)
            out[f"agreement_mod_or_worse_{g}"] = pa
        return out

    def calibration(self, C, W, prob):
        y = self.y
        pt = np.clip(prob[np.arange(len(y)), y], _EPS, 1)
        out = {"log_loss": W @ -np.log(pt) / W.sum(1),
               "brier": W @ ((prob - np.eye(3)[y]) ** 2).sum(1) / W.sum(1)}
        pn = np.clip(prob / prob.sum(1, keepdims=True), _EPS, 1 - _EPS)
        lt = -np.log(pn[np.arange(len(y)), y])
        terms = []
        for g, c in RSNA.items():
            m = np.isin(self.cond, c)
            wy = RSNA_SAMPLE_WEIGHTS[y[m]]
            terms.append(W[:, m] @ (wy * lt[m]) / (W[:, m] @ wy))
        sp = pd.DataFrame({"s": self.srow[self.sp], "lab": y[self.sp] == 2, "p": prob[self.sp, 2],
                           "w": RSNA_SAMPLE_WEIGHTS[y[self.sp]]})
        per = sp.groupby("s").agg(lab=("lab", "max"), p=("p", "max"), w=("w", "max"))
        lab, pb = per.lab.to_numpy(float), np.clip(per.p.to_numpy(float), _EPS, 1 - _EPS)
        ws = per.w.to_numpy(float)       # official metric: largest sample weight (erratum, 20 Dec 2026)
        ll = -(lab * np.log(pb) + (1 - lab) * np.log(1 - pb))
        Cs = C[:, per.index.to_numpy()]
        terms.append(Cs @ (ws * ll) / (Cs @ ws))
        out["rsna_score"] = np.mean(terms, axis=0)
        return out

    def score(self, C, d: pd.DataFrame, with_cal=True):
        assert (d[["study_id", "condition_level", "true_label"]].to_numpy() == self.key).all(), "rows differ"
        W = self.W(C)
        r = self.agreement(W, d.pred_label.to_numpy(int))
        if with_cal:
            r.update(self.calibration(C, W, d[PROB_COLS].to_numpy(float)))
        return r


def mean_of(rs: list[dict]) -> dict:
    return {k: np.mean([r[k] for r in rs], axis=0) for k in rs[0]}


def main():
    # numpy 2.0 with Apple Accelerate raises false matmul warnings; results are checked below
    warnings.filterwarnings("ignore", message=".*encountered in matmul")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--baseline-val", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--freeze", default=str(ROOT / "data" / "final_eval" / "freeze.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fz = json.load(open(a.freeze))
    checks = []

    # 1. LumbarNet-25 temperature from validation only
    val = read(a.baseline_val)
    fit = cal.fit_temperature(val)
    _, xf = cal.cross_fit(val)
    rec = dict(model="lumbarnet25", T=fit["T"], at_bound=fit["at_bound"], n_val_labels=fit["n"],
               nll_val_raw=fit["nll_raw"], nll_val_scaled=fit["nll_scaled"],
               T_half_a=xf["T_half_a"], T_half_b=xf["T_half_b"],
               val_predictions=str(a.baseline_val), val_predictions_sha256=sha(a.baseline_val),
               fitted="2026-12-18", note="Fitted on validation only, after the test results had been read "
               "(PI request, 18 Dec 2026). Same method as the frozen Stage 2 temperatures.")
    if T_FILE.exists():
        old = json.load(open(T_FILE))
        checks.append(("LumbarNet-25 T equals the recorded one", abs(old["T"] - rec["T"]) < 1e-6
                       and old["val_predictions_sha256"] == rec["val_predictions_sha256"], f"T {rec['T']:.4f}"))
    else:
        T_FILE.parent.mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(T_FILE, "w"), indent=2)
        checks.append(("LumbarNet-25 T written", True, f"T {rec['T']:.4f}"))

    # models
    base = read(a.baseline)
    sc = Scorer(base)
    arms = {"lumbarnet25": {"raw": [base], "scaled": [cal.apply_temperature(base, rec["T"])]}}
    for e in a.extra:
        n, p = e.split("=", 1)
        arms[n] = {"raw": [read(p)]}
    for arm in ("coords", "nnunet"):
        runs = sorted(n for n, m in fz["models"].items() if m["arm"] == arm)
        ds = [read(Path(a.pred_dir) / n / "predictions.csv") for n in runs]
        for n in runs:
            ok = sha(Path(a.pred_dir) / n / "predictions.csv") == json.load(open(Path(a.pred_dir) / n / "run_info.json"))["predictions_sha256"]
            checks.append((f"{n} predictions file unchanged since the test run", ok, ""))
        arms[arm] = {"raw": ds, "scaled": [cal.apply_temperature(d, fz["models"][n]["T"]) for n, d in zip(runs, ds)]}

    # point estimates (all counts 1) and checks against the existing code
    one = np.ones((1, len(sc.studies)))
    pt = {(arm, s): {k: float(v[0]) for k, v in mean_of([sc.score(one, d) for d in ds]).items()}
          for arm, sets in arms.items() for s, ds in sets.items()}
    d0 = arms["coords"]["raw"][0]
    checks.append(("vectorised pooled QWK = metrics.qwk", np.isclose(
        sc.score(one, d0)["pooled_qwk_all"][0], qwk(d0.true_label, d0.pred_label)), ""))
    checks.append(("vectorised Gwet AC1 = metrics.gwet_ac1", np.isclose(
        sc.score(one, d0)["gwet_ac1_mod_or_worse_all"][0], gwet_ac1(d0.true_label >= 1, d0.pred_label >= 1)), ""))
    for arm, s in (("coords", "raw"), ("lumbarnet25", "raw"), ("lumbarnet25", "scaled")):
        d = arms[arm][s][0]
        r = sc.score(one, d)
        ok = np.isclose(r["rsna_score"][0], rsna_weighted_log_loss(d)["score"]) and \
            np.isclose(r["log_loss"][0], log_loss(d.true_label.to_numpy(), d[PROB_COLS].to_numpy())) and \
            np.isclose(r["brier"][0], brier(d.true_label.to_numpy(), d[PROB_COLS].to_numpy()))
        checks.append((f"vectorised calibration = metrics ({arm} {s})", ok, ""))

    # bootstrap
    rng = np.random.default_rng(SEED)
    C = rng.multinomial(len(sc.studies), np.full(len(sc.studies), 1 / len(sc.studies)), size=N_BOOT).astype(float)
    bs = {(arm, s): mean_of([sc.score(C, d) for d in ds]) for arm, sets in arms.items() for s, ds in sets.items()}
    rows, diffs = [], []
    for (arm, s), r in bs.items():
        for k, v in r.items():
            rows.append(dict(arm=arm, setting=s, metric=k, point=pt[(arm, s)][k],
                             lo=np.nanpercentile(v, 2.5), hi=np.nanpercentile(v, 97.5)))
    for (arm, s), r in bs.items():
        for ref in ("lumbarnet25", "lumbarnet25_t2only"):
            if arm == ref or (ref, s) not in bs or arm.startswith("lumbarnet25") and ref == "lumbarnet25_t2only":
                continue
            for k, v in r.items():
                dv = v - bs[(ref, s)][k]
                diffs.append(dict(arm=arm, reference=ref, setting=s, metric=k,
                                  diff=pt[(arm, s)][k] - pt[(ref, s)][k],
                                  lo=np.nanpercentile(dv, 2.5), hi=np.nanpercentile(dv, 97.5)))
    for arm in ("lumbarnet25", "coords", "nnunet"):
        for k in ("rsna_score", "log_loss", "brier"):
            dv = bs[(arm, "scaled")][k] - bs[(arm, "raw")][k]
            diffs.append(dict(arm=arm, reference=f"{arm} raw", setting="scaled", metric=k,
                              diff=pt[(arm, "scaled")][k] - pt[(arm, "raw")][k],
                              lo=np.percentile(dv, 2.5), hi=np.percentile(dv, 97.5)))
    pd.DataFrame(rows).to_csv(out / "extras_ci.csv", index=False)
    D = pd.DataFrame(diffs)
    D["ci_excludes_zero"] = (D.lo > 0) | (D.hi < 0)
    D.to_csv(out / "extras_diffs.csv", index=False)
    json.dump(dict(lumbarnet25_temperature=rec, n_boot=N_BOOT, seed=SEED, checks=[list(c) for c in checks]),
              open(out / "extras_summary.json", "w"), indent=2, default=float)

    print("=" * 70 + "\nPOST-TEST RESCORING (added 18 Dec 2026, no choice depends on it)\n" + "=" * 70)
    for n, ok, note in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}  {note}")
    if not all(c[1] for c in checks):
        sys.exit("CHECKS FAILED")
    print(f"ALL CHECKS PASSED; tables in {out}")


if __name__ == "__main__":
    main()
