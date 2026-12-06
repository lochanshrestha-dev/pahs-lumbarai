#!/usr/bin/env python3
"""Task 3: run metrics.py and bootstrap.py on LumbarNet-25's saved test predictions.

    python scripts/eval_baseline.py --config configs/phase1.yaml
    python scripts/eval_baseline.py --quick      # 200 resamples, for a fast look

Each published number is compared to 3 decimals. A mismatch means the split,
the label mapping or a metric definition differs from the manuscript; find out
which before going on to Task 4.

This is the one Phase 1 step allowed to touch the test partition.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import BASELINE, BASELINE_CI_EVALUATE_PY, CI_TOLERANCE  # noqa: E402
from pahs_lumbarai.metrics import summarize, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

TOL = 0.0005 + 1e-9     # "to 3 decimals"


def close(a, b, tol=TOL):
    return a is not None and np.isfinite(a) and abs(a - b) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--predictions", default=None, help="override baseline CSV path")
    ap.add_argument("--quick", action="store_true", help="200/100 resamples instead of 2000/1000")
    args = ap.parse_args()
    cfg = load_config(args.config)
    bc = cfg["bootstrap"]
    n_head, n_per = (200, 100) if args.quick else (bc["n_headline"], bc["n_per_output"])

    manifest_path = ROOT / cfg["split"]["manifest"]
    if not manifest_path.is_file():
        sys.exit(f"{manifest_path} missing; run scripts/make_split.py (Task 2) first")
    manifest = load_manifest(manifest_path)

    bp = Path(args.predictions) if args.predictions else \
        paths.find_baseline_predictions(cfg["paths"].get("baseline_predictions"))
    if bp is None or not bp.is_file():
        sys.exit("Baseline test_set_predictions.csv not found. Attach the Kaggle model "
                 "drlochanshrestha/lumbarnet-25 (version 2) or pass --predictions.")
    df = validate_long(pd.read_csv(bp))
    print(f"Predictions: {bp}  ({len(df)} rows, {df.study_id.nunique()} studies)")

    checks = []
    test_ids = set(studies(manifest, "test", allow_test=True))
    checks.append(("Prediction studies == test partition",
                   set(df.study_id.astype(int)) == test_ids,
                   f"{df.study_id.nunique()} vs {len(test_ids)}"))

    # Recomputed argmax must equal the stored pred_label
    argmax = df[["prob_normal_mild", "prob_moderate", "prob_severe"]].to_numpy().argmax(1)
    checks.append(("Stored pred_label == argmax of stored probabilities",
                   bool((argmax == df.pred_label.to_numpy()).all()),
                   f"{int((argmax != df.pred_label.to_numpy()).sum())} rows differ"))

    per, head = summarize(df)
    B = BASELINE
    point_checks = [
        ("Macro QWK, 25 outputs", head["macro_qwk"], B["macro_qwk"]),
        ("Macro QWK, L2-L3 to L4-L5", head["macro_qwk_l2l3_to_l4l5"], B["macro_qwk_l2l3_to_l4l5"]),
        ("Macro AUC Severe", head["macro_auc_severe"], B["macro_auc_severe"]),
        ("Macro AUC Moderate-or-worse", head["macro_auc_mod_or_worse"], B["macro_auc_mod_or_worse"]),
        ("L4-L5 canal QWK", head["l4l5_canal_qwk"], B["l4l5_canal_qwk"]),
        ("L4-L5 canal AUC", head["l4l5_canal_auc"], B["l4l5_canal_auc"]),
        ("L4-L5 canal FPR (argmax)", head["l4l5_canal_fpr"], B["l4l5_canal_fpr"]),
        ("L4-L5 canal sensitivity", head["l4l5_canal_sens"], B["l4l5_canal_sens"]),
        ("L4-L5 canal specificity", head["l4l5_canal_spec"], B["l4l5_canal_spec"]),
    ] + [(f"Pooled Severe {k}", head[f"pooled_{k}"], v) for k, v in B["pooled_severe"].items()]
    for name, got, exp in point_checks:
        checks.append((f"{name} = {exp:.3f}", close(got, exp), f"got {got:.4f}"))
    checks.append(("Macro AUC Severe over 23 outputs", head["n_auc_severe"] == B["n_auc_severe"],
                   f"got {head['n_auc_severe']}"))
    checks.append(("Pooled confusion matrix", head["pooled_confusion"] == B["pooled_confusion"],
                   f"got {head['pooled_confusion']}"))

    print(f"\nBootstrapping ({n_head} headline, {n_per} per output) ...")
    res = paired_bootstrap({"lumbarnet25": df}, n_headline=n_head, n_per_output=n_per,
                           seed=bc["seed"])
    ci = res.ci.set_index("metric")
    # Point estimates must match to 3 decimals. CI endpoints depend on the random
    # draws, and the manuscript CIs came from a different bootstrap run than the
    # published evaluate.py, so they are accepted within CI_TOLERANCE (PI decision,
    # 6 Dec 2026). The values evaluate.py itself gives are printed for reference.
    ci_tol = CI_TOLERANCE if not args.quick else 0.02
    for key, bkey in [("macro_qwk", "macro_qwk_ci"), ("macro_auc_severe", "macro_auc_severe_ci"),
                      ("macro_auc_mod_or_worse", "macro_auc_mod_or_worse_ci")]:
        lo, hi = ci.loc[key, "lo"], ci.loc[key, "hi"]
        elo, ehi = B[bkey]
        rlo, rhi = BASELINE_CI_EVALUATE_PY[key]
        checks.append((f"{key} 95% CI = {elo:.3f}-{ehi:.3f} (+/-{ci_tol})",
                       close(lo, elo, ci_tol) and close(hi, ehi, ci_tol),
                       f"got {lo:.3f}-{hi:.3f}; old evaluate.py gives {rlo:.3f}-{rhi:.3f}"))
    pci = res.per_output_ci
    l45 = pci[(pci.output == "spinal_canal_stenosis_l4_l5")].set_index("metric")
    for key, (elo, ehi) in [("qwk", (0.289, 0.466)), ("auc_severe", (0.745, 0.868))]:
        lo, hi = l45.loc[key, "lo"], l45.loc[key, "hi"]
        rlo, rhi = BASELINE_CI_EVALUATE_PY[{"qwk": "l4l5_canal_qwk", "auc_severe": "l4l5_canal_auc"}[key]]
        checks.append((f"L4-L5 canal {key} 95% CI = {elo:.3f}-{ehi:.3f} (+/-{ci_tol})",
                       close(lo, elo, ci_tol) and close(hi, ehi, ci_tol),
                       f"got {lo:.3f}-{hi:.3f}; old evaluate.py gives {rlo:.3f}-{rhi:.3f}"))

    out = Path(cfg["paths"]["out_dir"]) / "baseline_eval"
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_output_metrics.csv")
    res.ci.to_csv(out / "headline_ci.csv", index=False)
    res.per_output_ci.to_csv(out / "per_output_ci.csv", index=False)
    (out / "headline.json").write_text(json.dumps(head, indent=2, default=float))

    print("\n" + "=" * 70 + "\nTASK 3 CHECKS (LumbarNet-25 baseline, 296-patient test set)\n" + "=" * 70)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}" + (f"  ({detail})" if detail else ""))
    passed = all(ok for _, ok, _ in checks)
    log_run(out, cfg, seed=bc["seed"], manifest_path=manifest_path,
            extra={"predictions": str(bp), "n_headline": n_head, "n_per_output": n_per,
                   "checks": [dict(name=n, passed=o, detail=d) for n, o, d in checks]})
    print(f"\nOutputs in {out}")
    print(f"TASK 3 {'PASSED' if passed else 'FAILED'}" +
          ("" if passed else ": find the cause before Task 4"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
