#!/usr/bin/env python3
"""Phase 2 Task 5: coordinate crops vs nnU-Net localizer on validation (protocol step 6).

    python scripts/compare_localizer.py [--loss dwce] [--verdicts CSV] [--n-boot 2000]

Finds coords_<loss>_s<seed> (Task 4) and nnunet_<loss>_s<seed> (Task 5) for the seeds in
config stage2.seeds, under /kaggle/input or out_dir/stage2 (or --search folders), and
reads run_info.json, history.csv and val_predictions.csv (best epoch). Validation only.

Reports, in out_dir/task5_localizer/:
  runs.csv           one row per run (best epoch, macro QWK, L2-L3..L4-L5, Severe AUC, RSNA)
  arms.csv           per arm: seed mean and SD
  gap.csv            nnU-Net minus coordinates, paired bootstrap (seed means), for every
                     validation subset: all studies; without the level-shift studies
                     (>= 4 levels shifted, Task 6 review); without each PI verdict class
  per_level.csv      per arm and level: mean of the five outputs' QWK (seed means)
  summary.json       checks, the Section 8 numbers and the tables above

Section 8, coordinates vs segmentation: mean macro QWK gap above 0.05 on validation ->
headline limitation of the PAHS results, no deployment recommendation (decided on the
point estimate of the seed means; the CI is reported). The rule is applied to all
validation studies; the subsets without level-shift studies are reported only.

Section 8, segmentation boundary errors (QWK at boundary-adjacent levels >= 0.05 lower
than at the other levels): protocol v5 does not say which levels are boundary-adjacent.
Until the PI defines them, both readings are reported for both arms and no rule is applied:
  l5s1       L5-S1 vs the mean of L1-L2..L4-L5
  junctions  mean of L1-L2 and L5-S1 vs the mean of L2-L3..L4-L5
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_losses import find_run, run_metrics  # noqa: E402
from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config  # noqa: E402
from pahs_lumbarai.constants import BOOTSTRAP_HEADLINE, LABEL_COLS  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.metrics import summarize, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

ARMS = ("coords", "nnunet")
GAP_LIMIT = 0.05
BOUNDARY_DROP = 0.05
LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]
READINGS = {"l5s1": (["l5_s1"], ["l1_l2", "l2_l3", "l3_l4", "l4_l5"]),
            "junctions": (["l1_l2", "l5_s1"], ["l2_l3", "l3_l4", "l4_l5"])}
METRICS = ["macro_qwk", "macro_qwk_l2l3_to_l4l5", "macro_auc_severe", "rsna_score"]
DEFAULT_VERDICTS = "outputs/task6/level_shift_review/level_shift_review.csv"


def level_of(condition_level: str) -> str:
    return "_".join(condition_level.rsplit("_", 2)[-2:])


def per_level_qwk(vp: pd.DataFrame) -> pd.Series:
    """Mean of the per-output QWK over the five outputs at each level."""
    per, _ = summarize(vp)
    q = per.qwk.astype(float)
    return q.groupby(q.index.map(level_of)).mean().reindex(LEVELS)


def boundary_readings(levels: pd.Series) -> dict:
    out = {}
    for name, (edge, rest) in READINGS.items():
        e, r = float(levels[edge].mean()), float(levels[rest].mean())
        out[name] = dict(boundary=e, other=r, drop=r - e, drop_at_least_0_05=bool(r - e >= BOUNDARY_DROP))
    return out


def load_verdicts(path, va_ids) -> pd.DataFrame:
    """Validation rows of the level-shift review: study_id, verdict (blank until reviewed)."""
    if path is None or not Path(path).is_file():
        return None
    v = pd.read_csv(path)
    v = v[v.study_id.isin(va_ids)][["study_id", "verdict"]].copy()
    v["verdict"] = v.verdict.fillna("").astype(str).str.strip()
    return v


def subsets(v: pd.DataFrame) -> dict:
    """{name: set of study_ids to drop}."""
    s = {"all validation studies": set()}
    if v is None or v.empty:
        return s
    s["without level-shift studies"] = set(v.study_id)
    for verdict, g in v[v.verdict != ""].groupby("verdict"):
        s[f"without verdict {verdict}"] = set(g.study_id)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--loss", default="dwce")
    ap.add_argument("--search", nargs="*", default=None, help="folders to search (default /kaggle/input and out_dir)")
    ap.add_argument("--verdicts", default=None, help=f"level-shift review CSV (default {DEFAULT_VERDICTS})")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_HEADLINE)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seeds = [int(s) for s in cfg["stage2"]["seeds"]]
    out_dir = Path(cfg["paths"]["out_dir"])
    roots = args.search if args.search is not None else [cfg["nnunet"].get("inputs_dir", "/kaggle/input"), out_dir]

    manifest_path = ROOT / cfg["split"]["manifest"]
    manifest_sha = file_sha256(manifest_path)
    va_ids = set(studies(load_manifest(manifest_path), "val"))
    lroot = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    n_ann = None
    if lroot is not None:
        lv = load_labels(lroot / "train.csv")
        lv = lv[lv.study_id.isin(va_ids)]
        n_ann = int((lv[LABEL_COLS].to_numpy() >= 0).sum())
    on_kaggle = Path("/kaggle").is_dir() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE")

    vpath = args.verdicts or (ROOT / DEFAULT_VERDICTS)
    verdicts = load_verdicts(vpath, va_ids)

    checks, rows, preds = [], [], {a: [] for a in ARMS}
    missing, unfinished, wrong_hash, smoke, mismatch, cover = [], [], [], [], [], []
    keyset = None
    for arm in ARMS:
        for seed in seeds:
            name = f"{arm}_{args.loss}_s{seed}"
            h, ri = find_run(roots, name)
            if h is None:
                missing.append(name)
                continue
            vp = validate_long(pd.read_csv(h / "val_predictions.csv"))
            if not set(vp.study_id) <= va_ids:
                sys.exit(f"{name}: predictions outside the validation partition")
            m = run_metrics(vp, pd.read_csv(h / "history.csv"), ri)
            if not ri.get("finished"):
                unfinished.append(name)
            if ri.get("smoke"):
                smoke.append(name)
            if ri.get("manifest_sha256") != manifest_sha:
                wrong_hash.append(name)
            if not np.isclose(m["macro_qwk"], ri["best"]["best"], atol=1e-6):
                mismatch.append(f"{name}: {m['macro_qwk']:.6f} vs logged {ri['best']['best']:.6f}")
            if n_ann is not None and len(vp) != n_ann:
                cover.append(f"{name}: {len(vp)} / {n_ann}")
            k = set(zip(vp.study_id, vp.condition_level))
            if keyset is None:
                keyset = k
            elif k != keyset:
                cover.append(f"{name}: different (study, output) rows from the first run")
            rows.append(dict(run=name, arm=arm, seed=seed, folder=str(h), **m))
            preds[arm].append(vp)

    n_runs = len(ARMS) * len(seeds)
    checks.append(("Every run found", not missing, f"{n_runs - len(missing)} / {n_runs}"
                   + (f"; missing {missing}" if missing else "")))
    checks.append(("Every run finished (early stop or max epochs)", not unfinished, ", ".join(unfinished)))
    checks.append(("No smoke runs", not smoke, ", ".join(smoke)))
    checks.append(("Split manifest hash matches in every run", not wrong_hash, ", ".join(wrong_hash)))
    if n_ann is None and on_kaggle:
        cover.append("LumbarDISC train.csv not found")
    checks.append(("Validation predictions cover every annotated label, same rows in both arms",
                   not cover, "; ".join(cover) or (f"{n_ann} labels" if n_ann is not None
                                                   else "same rows; label count not checked (no train.csv)")))
    checks.append(("Macro QWK recomputed from val_predictions = logged best", not mismatch, "; ".join(mismatch)))
    checks.append(("Level-shift review CSV read", verdicts is not None,
                   (f"{len(verdicts)} validation studies, {int((verdicts.verdict != '').sum())} with a verdict"
                    if verdicts is not None else f"not found: {vpath}")))

    res_dir = out_dir / "task5_localizer"
    res_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(res_dir / "runs.csv", index=False)
    pd.set_option("display.width", 200)
    if len(runs):
        print(runs.drop(columns=["folder"]).round(4).to_string(index=False))

    summary = dict(loss=args.loss, seeds=seeds, n_val_labels=n_ann,
                   checks=[dict(name=n, passed=bool(o), detail=d) for n, o, d in checks])
    complete = not missing
    if complete:
        g = runs.groupby("arm", sort=False)[METRICS]
        arms = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).loc[list(ARMS)]
        arms.to_csv(res_dir / "arms.csv")
        print("\nSeed mean (SD) per arm:")
        for a in ARMS:
            print(f"  {a:7s} macro QWK {arms.loc[a, 'macro_qwk_mean']:.4f} ({arms.loc[a, 'macro_qwk_sd']:.4f}), "
                  f"L2-L3..L4-L5 {arms.loc[a, 'macro_qwk_l2l3_to_l4l5_mean']:.4f}, "
                  f"Severe AUC {arms.loc[a, 'macro_auc_severe_mean']:.4f}, RSNA {arms.loc[a, 'rsna_score_mean']:.4f}")

        gap_rows = []
        print(f"\nnnU-Net minus coordinates (paired bootstrap, {args.n_boot} resamples, seed means):")
        for sname, drop in subsets(verdicts).items():
            sub = {a: [vp[~vp.study_id.isin(drop)] for vp in preds[a]] for a in ARMS}
            bs = paired_bootstrap(sub, n_headline=args.n_boot, n_per_output=0, reference="coords", progress=False)
            n_st = sub["coords"][0].study_id.nunique()
            for _, r in bs.diffs.iterrows():
                if r.metric in METRICS[:3]:
                    gap_rows.append(dict(subset=sname, n_studies=n_st, n_dropped=len(drop), metric=r.metric,
                                         coords=float(bs.point.loc["coords", r.metric]),
                                         nnunet=float(bs.point.loc["nnunet", r.metric]),
                                         diff=float(r["diff"]), lo=float(r.lo), hi=float(r.hi), p=float(r.p)))
            d = [x for x in gap_rows if x["subset"] == sname and x["metric"] == "macro_qwk"][0]
            print(f"  {sname:38s} ({n_st} studies) macro QWK {d['diff']:+.4f} (95% CI {d['lo']:+.4f} to {d['hi']:+.4f})")
        gap = pd.DataFrame(gap_rows)
        gap.to_csv(res_dir / "gap.csv", index=False)
        main_gap = gap[(gap.subset == "all validation studies") & (gap.metric == "macro_qwk")].iloc[0]
        limitation = bool(-main_gap["diff"] > GAP_LIMIT)

        pl = {a: pd.concat([per_level_qwk(vp) for vp in preds[a]], axis=1).mean(1) for a in ARMS}
        per_level = pd.DataFrame(pl)
        per_level.index.name = "level"
        per_level.to_csv(res_dir / "per_level.csv")
        boundary = {a: boundary_readings(pl[a]) for a in ARMS}
        print("\nPer-level QWK (mean of the five outputs, seed means):")
        print(per_level.T.round(3).to_string())
        print("\nBoundary-level drop (other levels minus boundary levels); definition pending, no rule applied:")
        for a in ARMS:
            print("  " + a + ": " + ", ".join(f"{k} {v['drop']:+.3f}" for k, v in boundary[a].items()))

        verdict = (f"Section 8: validation macro QWK gap {-main_gap['diff']:.3f} "
                   f"{'>' if limitation else '<='} {GAP_LIMIT} -> "
                   + ("headline limitation of the PAHS results, no deployment recommendation (on test, Task 6)."
                      if limitation else "no localization limitation on validation."))
        print("\n" + verdict)
        summary.update(arms=arms.reset_index().to_dict("records"), gap=gap.to_dict("records"),
                       localization_limitation=limitation, verdict=verdict,
                       per_level=per_level.reset_index().to_dict("records"), boundary_readings=boundary,
                       boundary_rule="not applied: boundary-adjacent levels not yet defined by the PI",
                       n_boot=args.n_boot)

    (res_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n" + "=" * 70 + "\nPHASE 2 TASK 5 CHECKS\n" + "=" * 70)
    for n, o, dd in checks:
        print(f"  [{'PASS' if o else 'FAIL'}] {n}" + (f"  ({dd})" if dd else ""))
    ok = all(o for _, o, _ in checks) and complete
    print(f"\nTASK 5 CHECKS {'PASSED' if ok else 'FAILED'}; tables in {res_dir}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
