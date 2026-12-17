#!/usr/bin/env python3
"""Phase 2 Task 6: score the final predictions (protocol v5, Sections 6.1, 6.2 and 8). CPU.

    python scripts/eval_final.py --partition val  --pred-dir out_dir/final/val  [--baseline CSV]
    python scripts/eval_final.py --partition test --pred-dir out_dir/final/test

test: refused unless data/final_eval/freeze.json is signed off; LumbarNet-25's saved
test predictions are required (default: the attached Kaggle model). val: the rehearsal;
the freeze file need not be signed, and without --baseline the baseline comparison is skipped.
--extra NAME=CSV adds a further single-model arm (the baseline's ablations).

Writes out_dir/final_eval_<partition>/. <op> is argmax or threshold (one Severe threshold
per output, tuned on validation):
  metrics_<op>.csv           per model: overall, by level, by condition
  seed_means_<op>.csv        the same, seed mean and SD per arm
  confusion_<op>.csv         3 x 3 tables per model, overall, by level, by condition
  per_output_<op>.csv        per model and output
  headline_ci_<op>.csv       95% CI per arm; headline_diffs_<op>.csv every pair of arms
  per_output_ci_<op>.csv, per_output_diffs_<op>.csv (against the first arm)
  l4l5_canal_fpr_<op>.csv    H2's metric, per arm and pair
  restricted_*.csv           argmax, outputs with >= 5 Severe cases
  calibration.csv, reliability.csv   raw and temperature-scaled; seed average exploratory
  boundary.csv               Section 8 boundary drop
  summary.json               checks, H1 / H2, Section 8 results
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_localizer import boundary_bootstrap  # noqa: E402
from pahs_lumbarai import final_eval as fe  # noqa: E402
from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import BASELINE, EXPECTED_TEST_ANNOTATED  # noqa: E402
from pahs_lumbarai.metrics import PROB_COLS, summarize, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

LONG = ["study_id", "condition_level", "true_label", "pred_label", *PROB_COLS]


def read(path) -> pd.DataFrame:
    return validate_long(pd.read_csv(path)[LONG]).sort_values(LONG[:2]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--partition", required=True, choices=("val", "test"))
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--extra", nargs="*", default=[], metavar="NAME=CSV")
    ap.add_argument("--freeze", default=str(ROOT / "data/final_eval/freeze.json"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=None, help="tests only; refused for the test partition")
    args = ap.parse_args()
    test = args.partition == "test"
    fz = fe.load_freeze(args.freeze)
    if test:
        fe.require_signed_freeze(fz)
        if args.n_boot:
            ap.error("--n-boot is not allowed on test")
    cfg = load_config(args.config)
    manifest_path = ROOT / cfg["split"]["manifest"]
    if file_sha256(manifest_path) != fz["split_sha256"]:
        sys.exit("split manifest differs from the frozen one")
    ids = set(studies(load_manifest(manifest_path), args.partition, allow_test=test))
    n_head = args.n_boot or fz["bootstrap"]["headline"]
    n_per = args.n_boot or fz["bootstrap"]["per_output"]
    seed = fz["bootstrap"]["seed"]
    checks = []

    # --- predictions: {arm: {run: frame}}; the baseline first, so differences are against it
    models, thr = {}, {}
    bp = Path(args.baseline) if args.baseline else (
        paths.find_baseline_predictions(cfg["paths"].get("baseline_predictions")) if test else None)
    if test and (bp is None or not bp.is_file()):
        sys.exit("LumbarNet-25 test_set_predictions.csv not found")
    if bp is not None:
        models[fe.BASELINE_ARM] = {fe.BASELINE_ARM: read(bp)}
        if fz["baseline"]["severe_thresholds"]:
            thr[fe.BASELINE_ARM] = fz["baseline"]["severe_thresholds"]
    for x in args.extra:
        name, _, f = x.partition("=")
        models[name] = {name: read(f)}
    bad = []
    for n, m in fz["models"].items():
        d = Path(args.pred_dir) / n
        info = json.loads((d / "run_info.json").read_text())
        if (info["partition"], info["checkpoint_sha256"]) != (args.partition, m["checkpoint_sha256"]):
            bad.append(n)
        if info["predictions_sha256"] != file_sha256(d / "predictions.csv"):
            bad.append(f"{n} (file changed)")
        models.setdefault(m["arm"], {})[n] = read(d / "predictions.csv")
        thr[n] = m["severe_thresholds"]
    checks.append(("Predictions come from the frozen checkpoints", not bad, ", ".join(bad)))
    frames = {n: d for runs in models.values() for n, d in runs.items()}
    first = next(iter(frames.values()))
    diff = [n for n, d in frames.items() if not d[LONG[:3]].equals(first[LONG[:3]])]
    if diff or set(first.study_id) - ids:
        sys.exit(f"models do not share rows and labels, or studies outside {args.partition}: {diff}")
    checks.append((f"Same studies, outputs and labels in all {len(frames)} models", True,
                   f"{first.study_id.nunique()} studies, {len(first)} labels"))
    argmax_ok = [n for n, d in frames.items() if (d[PROB_COLS].to_numpy().argmax(1) != d.pred_label.to_numpy()).any()]
    checks.append(("Predicted grade = argmax of the probabilities", not argmax_ok, ", ".join(argmax_ok)))
    if test:
        checks.append((f"{EXPECTED_TEST_ANNOTATED:,} labels, all test studies",
                       len(first) == EXPECTED_TEST_ANNOTATED and set(first.study_id) == ids, ""))
        q = summarize(models[fe.BASELINE_ARM][fe.BASELINE_ARM])[1]["macro_qwk"]
        checks.append(("LumbarNet-25 macro QWK = 0.326", abs(q - BASELINE["macro_qwk"]) <= 0.0005, f"{q:.4f}"))

    out = Path(cfg["paths"]["out_dir"]) / f"final_eval_{args.partition}"
    out.mkdir(parents=True, exist_ok=True)

    # --- operating points: argmax for every arm; thresholds where frozen thresholds exist
    ops = {"argmax": models}
    ops["threshold"] = {a: {n: fe.at_threshold(d, thr[n]) for n, d in runs.items()}
                        for a, runs in models.items() if all(n in thr for n in runs)}
    for op, ms in ops.items():
        g, c, p = [], [], []
        for a, runs in ms.items():
            for n, d in runs.items():
                g.append(fe.group_metrics(d).assign(arm=a, model=n))
                c.append(fe.confusion_rows(d).assign(arm=a, model=n))
                p.append(summarize(d)[0].rename_axis("output").reset_index().assign(arm=a, model=n))
        g = pd.concat(g, ignore_index=True)
        g.to_csv(out / f"metrics_{op}.csv", index=False)
        pd.concat(c).to_csv(out / f"confusion_{op}.csv", index=False)
        pd.concat(p).to_csv(out / f"per_output_{op}.csv", index=False)
        s = g.drop(columns=["model", "n_labels", "n_severe"]).groupby(["arm", "group", "name"], sort=False)
        s.mean().join(s.std(ddof=1), rsuffix="_sd").reset_index().to_csv(out / f"seed_means_{op}.csv", index=False)

    keep = fe.restricted_outputs(first, fz["min_severe_restricted"])
    as_arms = {op: {a: list(r.values()) for a, r in ms.items()} for op, ms in ops.items()}
    jobs = {op: (as_arms[op], n_head, n_per, seed) for op in ops}
    jobs["restricted"] = ({a: [d[d.condition_level.isin(keep)] for d in r] for a, r in as_arms["argmax"].items()},
                          n_head, 0, seed)
    print(f"Bootstrapping ({n_head} headline, {n_per} per output), {len(jobs)} analyses ...", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {k: ex.submit(fe.all_pairs, *j) for k, j in jobs.items()}
        boot = {k: f.result() for k, f in futs.items()}
    fpr = {}
    for op in ops:
        boot[op]["ci"].to_csv(out / f"headline_ci_{op}.csv", index=False)
        boot[op]["diffs"].to_csv(out / f"headline_diffs_{op}.csv", index=False)
        boot[op]["per_output_ci"].to_csv(out / f"per_output_ci_{op}.csv", index=False)
        boot[op]["per_output_diffs"].to_csv(out / f"per_output_diffs_{op}.csv", index=False)
        fpr[op] = fe.fpr_pairs(as_arms[op], n_per, seed)
        fpr[op].to_csv(out / f"l4l5_canal_fpr_{op}.csv", index=False)
    boot["restricted"]["ci"].to_csv(out / "restricted_ci.csv", index=False)
    boot["restricted"]["diffs"].to_csv(out / "restricted_diffs.csv", index=False)

    cal, rel = fe.calibration_tables(models, {n: m["T"] for n, m in fz["models"].items()})
    cal.to_csv(out / "calibration.csv", index=False)
    rel.to_csv(out / "reliability.csv", index=False)
    boundary = boundary_bootstrap({a: as_arms["argmax"][a] for a in fe.ARMS}, n_head, seed)
    boundary.to_csv(out / "boundary.csv", index=False)

    # --- pre-registered results
    d = boot["argmax"]["diffs"]
    gap = d[(d.arm == "nnunet") & (d.reference == "coords") & (d.metric == "macro_qwk")].iloc[0]
    lim = fz["decision_thresholds"]
    rule = boundary[boundary.rule].iloc[0]
    summary = dict(
        partition=args.partition, rehearsal=not test, signed_off=fz["signed_off"],
        n_studies=int(first.study_id.nunique()), n_labels=len(first), restricted_outputs=keep,
        threshold_arms=list(ops["threshold"]),
        hypotheses=fe.hypotheses(d, fpr["argmax"]) if fe.BASELINE_ARM in models else None,
        localization_gap=dict(diff=float(gap["diff"]), lo=float(gap.lo), hi=float(gap.hi),
                              headline_limitation=bool(-gap["diff"] > lim["localization_gap_headline"])),
        boundary=dict(drop=float(rule["drop"]), lo=float(rule.lo), hi=float(rule.hi),
                      rule_met=bool(rule["drop"] >= lim["boundary_level_qwk_drop"]),
                      action="nnU-Net kept, docs/protocol_deviations.md"),
        checks=[dict(name=n, passed=bool(o), detail=x) for n, o, x in checks])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log_run(out, cfg, seed=seed, manifest_path=manifest_path,
            extra=dict(partition=args.partition, freeze_sha256=file_sha256(args.freeze),
                       baseline=str(bp) if bp else None, n_headline=n_head, n_per_output=n_per))

    ci = boot["argmax"]["ci"]
    print(f"\n{'REHEARSAL on validation' if not test else 'TEST SET'}: argmax, seed means (95% CI)")
    for a in models:
        r = ci[ci.arm == a].set_index("metric")
        f = fpr["argmax"][(fpr["argmax"].arm == a) & (fpr["argmax"].reference == "")].iloc[0]
        print(f"  {a:12s} " + ", ".join(f"{lab} {r.loc[k, 'point']:.3f} ({r.loc[k, 'lo']:.3f} to {r.loc[k, 'hi']:.3f})"
                                        for k, lab in (("macro_qwk", "QWK"), ("macro_auc_severe", "Severe AUC")))
              + f", L4-L5 FPR {f.value:.3f} ({f.lo:.3f} to {f.hi:.3f})")
    for h in summary["hypotheses"] or []:
        print(f"  {h['hypothesis']} {h['arm']}{' (primary)' if h['primary'] else ''}: {h['diff']:+.3f} ({h['lo']:+.3f} to {h['hi']:+.3f}) "
              f"-> {'supported' if h['supported'] else 'not supported'}")
    print(f"  nnU-Net minus coordinates QWK {gap['diff']:+.3f} ({gap.lo:+.3f} to {gap.hi:+.3f}); "
          f"boundary drop {rule['drop']:+.3f} ({rule.lo:+.3f} to {rule.hi:+.3f})")
    print("\n" + "=" * 70 + f"\nTASK 6 CHECKS ({args.partition})\n" + "=" * 70)
    for n, o, x in checks:
        print(f"  [{'PASS' if o else 'FAIL'}] {n}" + (f"  ({x})" if x else ""))
    ok = all(c[1] for c in checks)
    print(f"\nTASK 6 EVALUATION {'PASSED' if ok else 'FAILED'}; tables in {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
