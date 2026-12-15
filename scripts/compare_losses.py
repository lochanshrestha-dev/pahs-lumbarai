#!/usr/bin/env python3
"""Phase 2 Task 4: compare the four Stage 2 losses on validation (protocol step 4).

    python scripts/compare_losses.py [--source coords] [--n-boot 2000]

Finds the runs <source>_<loss>_s<seed> (config stage2.losses x stage2.seeds) in the
attached training outputs under /kaggle/input, or in out_dir/stage2, and reads each
run's run_info.json, history.csv and val_predictions.csv (best epoch). Validation
only; the test partition is never read.

Reports, in out_dir/task4_losses/:
  runs.csv             one row per run: best epoch, epochs run, hours, validation
                       macro QWK, Severe AUC, RSNA score, rank violations at the best epoch
  arms.csv             per loss: seed mean and SD of the same metrics
  bootstrap_ci.csv     paired patient-level bootstrap (seed means), 95% CI per arm
  bootstrap_diffs.csv  each loss minus distance-weighted cross-entropy (dwce)
  summary.json         checks, the Section 8 rule, and the tables above

Section 8 rule: CORN or CORAL is adopted if its mean macro QWK is at least 0.04
higher than dwce and the paired 95% interval excludes zero. CE + ordinal residual
(ce_ord) gets the same numbers but is reported only, never adopted under the rule,
even with a gain >= 0.04 and an interval excluding zero (PI, 15 Dec 2026, decided
before the Task 4 results: the rule names only CORN and CORAL).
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
from pahs_lumbarai.config import file_sha256, load_config  # noqa: E402
from pahs_lumbarai.constants import BOOTSTRAP_HEADLINE, LABEL_COLS  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.metrics import rsna_weighted_log_loss, summarize, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

REFERENCE = "dwce"
RULE_LOSSES = ("corn", "coral")
MIN_GAIN = 0.04
METRICS = ["macro_qwk", "macro_qwk_l2l3_to_l4l5", "macro_auc_severe", "rsna_score", "rank_violations"]


def find_run(roots: list, name: str):
    """The run folder for name: prefer a finished run, then the latest run_info time."""
    from pahs_lumbarai.nnunet import run
    hits = []
    for r in roots:
        r = Path(r)
        if (r / "stage2" / name).is_dir():
            hits.append(r / "stage2" / name)
        hits += run.find_all(r, f"stage2/{name}")
    best = None
    for h in dict.fromkeys(hits):
        if not ((h / "run_info.json").is_file() and (h / "val_predictions.csv").is_file()):
            continue
        ri = json.loads((h / "run_info.json").read_text())
        key = (bool(ri.get("finished")), ri.get("time_utc", ""))
        if best is None or key > best[0]:
            best = (key, h, ri)
    return (best[1], best[2]) if best else (None, None)


def run_metrics(vp: pd.DataFrame, hist: pd.DataFrame, ri: dict) -> dict:
    _, head = summarize(vp)
    be = int(ri["best"]["best_epoch"])
    row = hist[hist.epoch == be]
    return dict(macro_qwk=head["macro_qwk"], macro_qwk_l2l3_to_l4l5=head["macro_qwk_l2l3_to_l4l5"],
                macro_auc_severe=head["macro_auc_severe"], rsna_score=rsna_weighted_log_loss(vp)["score"],
                rank_violations=float(row.rank_violations.iloc[0]) if len(row) else np.nan,
                best_epoch=be, epochs_run=int(hist.epoch.max()) + 1, hours=float(ri.get("hours", np.nan)),
                commit=ri.get("git", {}).get("commit", "")[:7])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--source", default="coords", choices=("coords", "nnunet"))
    ap.add_argument("--search", nargs="*", default=None, help="folders to search (default /kaggle/input and out_dir)")
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_HEADLINE)
    args = ap.parse_args()
    cfg = load_config(args.config)
    sc = cfg["stage2"]
    losses, seeds = list(sc["losses"]), [int(s) for s in sc["seeds"]]
    if REFERENCE not in losses:
        sys.exit(f"reference loss {REFERENCE} not in config")
    losses = [REFERENCE] + [l for l in losses if l != REFERENCE]
    out_dir = Path(cfg["paths"]["out_dir"])
    roots = args.search if args.search is not None else [cfg["nnunet"].get("inputs_dir", "/kaggle/input"), out_dir]

    manifest_path = ROOT / cfg["split"]["manifest"]
    manifest_sha = file_sha256(manifest_path)
    lroot = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if lroot is None:
        sys.exit("LumbarDISC not found (needed to count the annotated validation labels)")
    labels = load_labels(lroot / "train.csv")
    va_ids = studies(load_manifest(manifest_path), "val")
    lv = labels[labels.study_id.isin(va_ids)]
    n_ann = int((lv[LABEL_COLS].to_numpy() >= 0).sum())

    checks, rows, preds = [], [], {}
    missing, unfinished, wrong_hash, smoke, mismatch, cover = [], [], [], [], [], []
    keyset = None
    for loss in losses:
        preds[loss] = []
        for seed in seeds:
            name = f"{args.source}_{loss}_s{seed}"
            h, ri = find_run(roots, name)
            if h is None:
                missing.append(name)
                continue
            vp = validate_long(pd.read_csv(h / "val_predictions.csv"))
            hist = pd.read_csv(h / "history.csv")
            m = run_metrics(vp, hist, ri)
            if not ri.get("finished"):
                unfinished.append(name)
            if ri.get("smoke"):
                smoke.append(name)
            if ri.get("manifest_sha256") != manifest_sha:
                wrong_hash.append(name)
            if not np.isclose(m["macro_qwk"], ri["best"]["best"], atol=1e-6):
                mismatch.append(f"{name}: {m['macro_qwk']:.6f} vs logged {ri['best']['best']:.6f}")
            if len(vp) != n_ann:
                cover.append(f"{name}: {len(vp)} / {n_ann}")
            k = set(zip(vp.study_id, vp.condition_level))
            if keyset is None:
                keyset = k
            elif k != keyset:
                cover.append(f"{name}: different (study, output) rows from the first run")
            rows.append(dict(run=name, loss=loss, seed=seed, folder=str(h), **m))
            preds[loss].append(vp)

    n_runs = len(losses) * len(seeds)
    checks.append(("Every run found", not missing, f"{n_runs - len(missing)} / {n_runs}"
                   + (f"; missing {missing}" if missing else "")))
    checks.append(("Every run finished (early stop or max epochs)", not unfinished,
                   ", ".join(unfinished) or f"{n_runs - len(missing)} finished"))
    checks.append(("No smoke runs", not smoke, ", ".join(smoke)))
    checks.append(("Split manifest hash matches in every run", not wrong_hash, ", ".join(wrong_hash)))
    checks.append(("Validation predictions cover every annotated label, same rows in every run",
                   not cover, "; ".join(cover) or f"{n_ann} labels"))
    checks.append(("Macro QWK recomputed from val_predictions = logged best", not mismatch, "; ".join(mismatch)))

    res_dir = out_dir / "task4_losses"
    res_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(res_dir / "runs.csv", index=False)
    pd.set_option("display.width", 200)
    print(runs.drop(columns=["folder"]).round(4).to_string(index=False))

    summary = dict(source=args.source, losses=losses, seeds=seeds, n_val_labels=n_ann,
                   checks=[dict(name=n, passed=bool(o), detail=d) for n, o, d in checks])
    complete = not missing and all(len(preds[l]) == len(seeds) for l in losses)
    if complete:
        g = runs.groupby("loss", sort=False)[METRICS]
        arms = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).loc[losses]
        arms.to_csv(res_dir / "arms.csv")
        print("\nSeed mean (SD) per loss:")
        for l in losses:
            print(f"  {l:7s} macro QWK {arms.loc[l, 'macro_qwk_mean']:.4f} ({arms.loc[l, 'macro_qwk_sd']:.4f}), "
                  f"L2-L3..L4-L5 {arms.loc[l, 'macro_qwk_l2l3_to_l4l5_mean']:.4f}, "
                  f"Severe AUC {arms.loc[l, 'macro_auc_severe_mean']:.4f}, "
                  f"RSNA {arms.loc[l, 'rsna_score_mean']:.4f}, "
                  f"rank violations {arms.loc[l, 'rank_violations_mean']:.4f}")

        bs = paired_bootstrap(preds, n_headline=args.n_boot, n_per_output=0, reference=REFERENCE)
        bs.ci.to_csv(res_dir / "bootstrap_ci.csv", index=False)
        bs.diffs.to_csv(res_dir / "bootstrap_diffs.csv", index=False)
        d = bs.diffs[bs.diffs.metric == "macro_qwk"].set_index("arm")
        print(f"\nMacro QWK minus {REFERENCE} (paired bootstrap, {args.n_boot} resamples, seed means):")
        rule = {}
        for l in losses[1:]:
            r = d.loc[l]
            adopt = bool(l in RULE_LOSSES and r["diff"] >= MIN_GAIN and r.lo > 0)
            rule[l] = dict(diff=float(r["diff"]), lo=float(r.lo), hi=float(r.hi), p=float(r.p),
                           gain_at_least_0_04=bool(r["diff"] >= MIN_GAIN), ci_excludes_zero=bool(r.ci_excludes_zero),
                           meets_rule=adopt, named_in_rule=l in RULE_LOSSES,
                           reported_only=l not in RULE_LOSSES)
            print(f"  {l:7s} {r['diff']:+.4f} (95% CI {r.lo:+.4f} to {r.hi:+.4f}, p {r.p:.3f})"
                  f"{'  -> meets the Section 8 rule' if adopt else ''}"
                  f"{'' if l in RULE_LOSSES else '  [reported only, not under the Section 8 rule]'}")
        qualifies = [l for l in RULE_LOSSES if rule.get(l, {}).get("meets_rule")]
        verdict = (f"Section 8: {' and '.join(qualifies)} meet(s) the rule; the PI picks the loss."
                   if qualifies else
                   f"Section 8: neither CORN nor CORAL meets the rule; keep {REFERENCE} "
                   "and report the ordinal losses as tested (PI confirms).")
        print("\n" + verdict)
        summary.update(arms=arms.reset_index().to_dict("records"), rule=rule, verdict=verdict,
                       n_boot=args.n_boot, bootstrap_ci=bs.ci.to_dict("records"))

    (res_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n" + "=" * 70 + "\nPHASE 2 TASK 4 CHECKS\n" + "=" * 70)
    for n, o, dd in checks:
        print(f"  [{'PASS' if o else 'FAIL'}] {n}" + (f"  ({dd})" if dd else ""))
    ok = all(o for _, o, _ in checks) and complete
    print(f"\nTASK 4 CHECKS {'PASSED' if ok else 'FAILED'}; tables in {res_dir}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
