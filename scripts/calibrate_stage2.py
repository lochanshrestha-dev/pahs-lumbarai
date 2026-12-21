#!/usr/bin/env python3
"""Stage 2 calibration on validation (PI decision, 17 Dec 2026). CPU only, no test data.

    python scripts/calibrate_stage2.py --runs RUN_DIR [RUN_DIR ...] --out OUT_DIR \
        [--freeze data/calibration/stage2_temperatures.json]

Each RUN_DIR is a Stage 2 run folder (val_predictions.csv + run_info.json).

Writes to OUT_DIR:
  calibration.json         per model: T on all of validation (the frozen value),
                           cross-fit halves' T, provenance (commit, seed, loss, source,
                           best epoch, SHA-256 of val_predictions.csv)
  calibration_report.csv   per model and setting (raw / cross-fitted): RSNA weighted log
                           loss and its four terms, log loss, Brier, macro QWK
  reliability.csv          P(Severe) reliability table, raw and cross-fitted
  run_info.json
With --freeze, also copies calibration.json there (commit it before any test run). An
existing file is never overwritten: frozen temperatures are not refitted.

--predictions DIR [DIR ...] (Objective 7, PI 21 Dec 2026): one folder per --runs entry,
same order, each the predict_stage2.py output for that run (predictions.csv +
run_info.json). T is fitted on those regenerated predictions instead of the training-time
val_predictions.csv; the recorded val_predictions_sha256 is the regenerated file's, with
the training-time file's hash and the checkpoint hash beside it. The folder must name the
same run, its checkpoint must be the run's best.pt when that file is present, and its
predictions.csv must have the hash its run_info.json logged.

Exploratory, labelled as such: per arm, the probability average of its seeds,
raw and cross-fitted.

Checks: validation studies only (against the split manifest); split hash matches;
argmax unchanged for every model; cross-fit halves disjoint and covering every study;
no T at the search bound; scaled probabilities sum to 1.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai.calibration import (apply_temperature, average_probs, cross_fit,  # noqa: E402
                                       fit_temperature, study_halves)
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.metrics import (PROB_COLS, brier, calibration_table, log_loss,  # noqa: E402
                                   rsna_weighted_log_loss, summarize, validate_long)
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

LONG = ["study_id", "condition_level", "true_label", "pred_label", *PROB_COLS]


def scores(df: pd.DataFrame) -> dict:
    y = df.true_label.to_numpy(int)
    p = df[PROB_COLS].to_numpy(float)
    r = rsna_weighted_log_loss(df)
    return {"rsna_score": r["score"], "rsna_spinal": r["spinal"], "rsna_foraminal": r["foraminal"],
            "rsna_subarticular": r["subarticular"], "rsna_any_severe_spinal": r["any_severe_spinal"],
            "log_loss": log_loss(y, p), "brier": brier(y, p),
            "macro_qwk": summarize(df)[1]["macro_qwk"]}


def reliability(df, model, setting):
    t = calibration_table(df.true_label.to_numpy(int), df[PROB_COLS].to_numpy(float))
    t.insert(0, "setting", setting)
    t.insert(0, "model", model)
    return t


def arm_key(info: dict) -> str:
    """<source>_<loss> as in Phase 2; ViT runs (Objective 7) are <source>_vit_<loss>, so
    their seed average never mixes with the EfficientNet-B4 seeds."""
    arch = info.get("arch", "b4")
    return f"{info.get('source')}_{info.get('loss')}" if arch == "b4" else f"{info.get('source')}_{arch}_{info.get('loss')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--freeze", default=None)
    ap.add_argument("--predictions", nargs="+", default=None,
                    help="predict_stage2.py output folders, one per --runs entry (Objective 7)")
    args = ap.parse_args()
    if args.predictions is not None and len(args.predictions) != len(args.runs):
        ap.error("--predictions needs one folder per --runs entry")
    if args.freeze and Path(args.freeze).exists():
        sys.exit(f"{args.freeze} exists: frozen temperatures are never refitted or overwritten")
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    manifest_path = ROOT / cfg["split"]["manifest"]
    manifest = load_manifest(manifest_path)
    val = set(studies(manifest, "val"))
    split_sha = file_sha256(manifest_path)

    checks, models, report, rel, by_arm = [], {}, [], [], {}
    preds = args.predictions or [None] * len(args.runs)
    for rd, pd_dir in zip(map(Path, args.runs), preds):
        info = json.loads((rd / "run_info.json").read_text())
        name = rd.name
        vp_path, regen = rd / "val_predictions.csv", {}
        if pd_dir is not None:
            pd_dir = Path(pd_dir)
            pinfo = json.loads((pd_dir / "run_info.json").read_text())
            vp_path = pd_dir / "predictions.csv"
            ck_ok = not (rd / "best.pt").is_file() or file_sha256(rd / "best.pt") == pinfo.get("checkpoint_sha256")
            checks.append((f"{name}: regenerated predictions are this run's",
                           pinfo.get("run") == name and pinfo.get("partition") == "val" and ck_ok
                           and pinfo.get("val_predictions_sha256") == file_sha256(rd / "val_predictions.csv")
                           and pinfo.get("predictions_sha256") == file_sha256(vp_path),
                           f"checkpoint {str(pinfo.get('checkpoint_sha256'))[:12]}…"))
            regen = dict(predictions_source=f"regenerated by predict_stage2.py from best.pt ({pd_dir.name})",
                         checkpoint_sha256=pinfo.get("checkpoint_sha256"),
                         training_val_predictions_sha256=file_sha256(rd / "val_predictions.csv"),
                         predict_commit=pinfo.get("git", {}).get("commit"))
        df = validate_long(pd.read_csv(vp_path)[LONG])
        checks.append((f"{name}: validation studies only", set(df.study_id.astype(int)) <= val,
                       f"{df.study_id.nunique()} studies"))
        checks.append((f"{name}: split hash matches", info.get("manifest_sha256") == split_sha, ""))

        full = fit_temperature(df)
        cal = apply_temperature(df, full["T"])
        cf, cfi = cross_fit(df)
        a, b = study_halves(df.study_id)
        checks.append((f"{name}: argmax unchanged",
                       bool((cal[PROB_COLS].to_numpy().argmax(1) == df[PROB_COLS].to_numpy().argmax(1)).all()
                            and (cf[PROB_COLS].to_numpy().argmax(1) == df[PROB_COLS].to_numpy().argmax(1)).all()), ""))
        checks.append((f"{name}: cross-fit halves disjoint and complete",
                       not (a & b) and (a | b) == set(df.study_id.astype(int)), f"{len(a)} + {len(b)}"))
        checks.append((f"{name}: T not at the search bound", not (full["at_bound"] or cfi["at_bound"]),
                       f"T = {full['T']:.3f}"))
        checks.append((f"{name}: probabilities sum to 1",
                       bool(np.allclose(cf[PROB_COLS].sum(1), 1) and np.allclose(cal[PROB_COLS].sum(1), 1)), ""))

        models[name] = dict(
            T=full["T"], T_half_a=cfi["T_half_a"], T_half_b=cfi["T_half_b"],
            nll_raw=full["nll_raw"], nll_scaled_in_sample=full["nll_scaled"], n_labels=full["n"],
            loss=info.get("loss"), source=info.get("source"), seed=info.get("seed"),
            commit=info.get("git", {}).get("commit"), best_epoch=info.get("best", {}).get("best_epoch"),
            best_val_qwk=info.get("best", {}).get("best"),
            val_predictions_sha256=file_sha256(vp_path), fitted_on="all validation labels",
            objective="unweighted multiclass log loss", **regen)
        for setting, d in (("raw", df), ("cross-fitted", cf)):
            report.append(dict(model=name, arm=arm_key(info), seed=info.get("seed"),
                               setting=setting, exploratory=False, **scores(d)))
            rel.append(reliability(d, name, setting))
        by_arm.setdefault(arm_key(info), []).append(df)

    ens = {}
    for arm, dfs in by_arm.items():
        if len(dfs) < 2:
            continue
        avg = average_probs(dfs)
        cf, cfi = cross_fit(avg)
        ens[arm] = dict(n_models=len(dfs), T_half_a=cfi["T_half_a"], T_half_b=cfi["T_half_b"])
        for setting, d in (("raw", avg), ("cross-fitted", cf)):
            report.append(dict(model=f"{arm}_seed_average", arm=arm, seed=None, setting=setting,
                               exploratory=True, **scores(d)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"decision": "PI, 17 Dec 2026: one temperature per model, unweighted log loss, "
                           "fitted on all of validation, frozen before test",
               "split_sha256": split_sha, "split_seed_for_halves": 42, "models": models,
               "exploratory_seed_average": ens}
    if args.predictions:
        payload["reference_predictions"] = ("PI, 21 Dec 2026 (Objective 7): T fitted on the validation predictions "
                                            "predict_stage2.py regenerates from best.pt, not the training-time file")
    (out / "calibration.json").write_text(json.dumps(payload, indent=2))
    rep = pd.DataFrame(report)
    rep.to_csv(out / "calibration_report.csv", index=False)
    pd.concat(rel).to_csv(out / "reliability.csv", index=False)

    pd.set_option("display.width", 200)
    print(rep[["model", "setting", "exploratory", "rsna_score", "log_loss", "brier", "macro_qwk"]]
          .round(3).to_string(index=False))
    print("\nTemperatures (all validation):")
    for k, m in models.items():
        print(f"  {k}: T = {m['T']:.3f} (halves {m['T_half_a']:.3f} / {m['T_half_b']:.3f})")
    print("\n" + "=" * 60 + "\nCALIBRATION CHECKS\n" + "=" * 60)
    for n, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f"  ({d})" if d else ""))
    passed = all(ok for _, ok, _ in checks)
    if args.freeze and passed:
        fz = Path(args.freeze)
        fz.parent.mkdir(parents=True, exist_ok=True)
        fz.write_text(json.dumps(payload, indent=2))
        print(f"\nFrozen temperatures written to {fz} (SHA-256 {hashlib.sha256(fz.read_bytes()).hexdigest()[:12]}…)")
    log_run(out, cfg, seed=42, manifest_path=manifest_path,
            extra={"runs": [str(r) for r in args.runs], "predictions": args.predictions,
                   "checks": [dict(name=n, passed=o, detail=d) for n, o, d in checks]})
    print(f"\nCALIBRATION {'PASSED' if passed else 'FAILED'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
