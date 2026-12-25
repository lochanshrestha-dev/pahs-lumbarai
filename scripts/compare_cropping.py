#!/usr/bin/env python3
"""Cropping analysis, Task 4 (CPU): the comparison. Validation only.

    python scripts/compare_cropping.py [--n-boot 2000]

Plan docs/cropping_analysis_plan.md and amendment 1. Exploratory, unadjusted, planned after
the test evaluation.

First the reference check: arms 3 and 4 must give 0.477 and 0.552 and LumbarNet-25 0.274
(validation macro QWK, seed means), and the 12 new prediction files must have the SHA-256
recorded in the plan. If not: stop, and no new arm is scored.

Then, on seed means with 2,000 paired bootstrap resamples of studies
(bootstrap.paired_bootstrap, seed 42), all studies and again on the study-levels with all
four stacks in every arm. Each arm is bootstrapped in its own process: the draws depend only
on the seed and the studies, so every arm is scored on the same resamples.

Writes out_dir/cropping_compare/: arms.csv, runs.csv, per_level.csv, diffs.csv, share.csv,
summary.json.
"""
import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_localizer import level_of, per_level_qwk  # noqa: E402
from pahs_lumbarai.bootstrap import HEADLINE_KEYS, paired_bootstrap  # noqa: E402
from pahs_lumbarai.config import file_sha256, git_state, read_csv_exact, versions  # noqa: E402
from pahs_lumbarai.slices import STACKS  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

SEEDS = (42, 43, 44)
MARGIN = 0.04
REFERENCE = {"3": 0.477, "4": 0.552, "LN25": 0.274}
NEW = {"1": ("a", "uncropped"), "2": ("a", "naive"), "3L": ("b", "nnunet_lowres"),
       "1S": ("b", "uncropped_nnslices")}
NAMES = {"LN25": "LumbarNet-25", "1": "uncropped", "1S": "uncropped, arm 3 slices", "2": "naive crop",
         "3L": "low-detail nnU-Net crop", "3": "nnU-Net crop", "4": "coordinate crop"}
MAIN = ("3", "1")
SECONDARY = [("1", "LN25"), ("2", "1"), ("3", "2"), ("4", "1"), ("4", "2"), ("3L", "1"), ("3", "3L")]
AMENDMENT = [("1S", "1"), ("3", "1S"), ("3L", "1S")]
KEEP = ["macro_qwk", "macro_auc_severe", "pooled_sens", "pooled_spec"]
KEY = ["study_id", "condition_level", "true_label"]


def files(out: Path) -> dict:
    f = {a: [out / f"cropping_train/{s}/outputs/stage2/{n}_dwce_s{x}/val_predictions.csv" for x in SEEDS]
         for a, (s, n) in NEW.items()}
    f["3"] = [out / f"phase2_task5/stage2/nnunet_dwce_s{x}/val_predictions.csv" for x in SEEDS]
    f["4"] = [out / f"phase2_task4/session1/stage2/coords_dwce_s{x}/val_predictions.csv" for x in SEEDS]
    f["LN25"] = [out / "phase2_task6/baseline-val/outputs/lumbarnet25_val/val_set_predictions.csv"]
    return {a: f[a] for a in NAMES}


def reading(diff: float, lo: float, hi: float) -> str:
    """The plan's five readings of a macro QWK difference."""
    if lo > 0:
        return "gain" if diff >= MARGIN else "small gain"
    if hi < 0:
        return "worse"
    return "little difference" if hi < MARGIN else "inconclusive"


def share_reading(lo: float, hi: float) -> str:
    if lo > 0.5:
        return "most of the gain comes from the localized-crop input"
    if hi < 0.5:
        return "most comes from the rest"
    return "both may contribute; the split is not resolved"


def boot(job):
    name, seeds, n = job
    r = paired_bootstrap({name: seeds}, n_headline=n, n_per_output=0, progress=False)
    return name, r.point.loc[name].to_dict(), r.samples["headline"][name]


def analyse(preds: dict, n_boot: int, pool) -> dict:
    res = {a: (pt, s) for a, pt, s in pool.map(boot, [(a, v, n_boot) for a, v in preds.items()])}
    ix = {k: HEADLINE_KEYS.index(k) for k in KEEP}

    def interval(x):
        return np.nanpercentile(x, [2.5, 97.5])
    arms = []
    for a, (pt, s) in res.items():
        row = dict(arm=a, name=NAMES[a], runs=len(preds[a]))
        for k in KEEP:
            lo, hi = interval(s[:, ix[k]])
            row.update({k: pt[k], f"{k}_lo": lo, f"{k}_hi": hi})
        arms.append(row)
    diffs = []
    for kind, pairs in (("main", [MAIN]), ("secondary", SECONDARY), ("amendment 1", AMENDMENT)):
        for a, b in pairs:
            for k in KEEP:
                lo, hi = interval(res[a][1][:, ix[k]] - res[b][1][:, ix[k]])
                d = res[a][0][k] - res[b][0][k]
                diffs.append(dict(kind=kind, comparison=f"{a} - {b}", metric=k, diff=d, lo=lo, hi=hi,
                                  reading=reading(d, lo, hi) if k == "macro_qwk" else ""))
    q = {a: (res[a][0]["macro_qwk"], res[a][1][:, ix["macro_qwk"]]) for a in ("3", "1", "LN25")}
    total = q["3"][1] - q["LN25"][1]
    lo, hi = interval((q["3"][1] - q["1"][1]) / total)
    share = dict(share=(q["3"][0] - q["1"][0]) / (q["3"][0] - q["LN25"][0]), lo=lo, hi=hi,
                 resamples_with_total_gain_not_positive=int((total <= 0).sum()), reading=share_reading(lo, hi))
    return dict(arms=pd.DataFrame(arms), diffs=pd.DataFrame(diffs), share=share)


def claims(d: pd.DataFrame) -> dict:
    """The two conditional statements of the plan and amendment 1."""
    r = d[d.metric == "macro_qwk"].set_index("comparison").reading
    main = r["3 - 1"]
    why = {"gain": "finding the patient's own disc matters",
           "little difference": "a fixed window does as well; the gain is from the closer view, not localization"}
    return {"main (3 - 1)": main,
            "why (3 - 2), only if the main result shows a gain":
                why.get(r["3 - 2"], "not resolved") if main in ("gain", "small gain") else "not applicable",
            "cropping helps beyond added detail (needs the main gain and 3L - 1S)":
                bool(main == "gain" and r["3L - 1S"] == "gain")}


def complete_levels(out: Path, val: set) -> set:
    """Validation study-levels with all four stacks in arms 1, 1S, 2, 3, 3L and 4."""
    m = pd.concat([pd.read_csv(out / f, low_memory=False, usecols=["study_id", "level", "stack", "source", "status"])
                   for f in ("task7/stack_manifest.csv", "cropping_task1/review/stack_manifest.csv",
                             "cropping_1s/review/stack_manifest.csv")])
    m = m[m.study_id.isin(val)]
    n = m[m.status == "ok"].groupby(["study_id", "level"]).size()
    assert m.source.nunique() == 6 and not m.duplicated(["study_id", "level", "stack", "source"]).any()
    return set(n[n == 6 * len(STACKS)].index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    base = Path(args.out)
    out = base / "cropping_compare"
    out.mkdir(parents=True, exist_ok=True)
    fs = files(base)
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(name=name, passed=bool(ok), detail=detail))
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({detail})", flush=True)
        if not ok:
            (out / "summary.json").write_text(json.dumps(dict(stopped=name, checks=checks), indent=2))
            sys.exit(f"STOPPED: {name}")

    plan = (ROOT / "docs/cropping_analysis_plan.md").read_text()
    want = {(n, int(x)): h for n, x, h in
            re.findall(r"^\| \w+ \(`(\w+)`\) \| (\d\d) \|.*?`([0-9a-f]{64})` \|$", plan, re.M)}
    got = {(n, x): file_sha256(fs[a][i]) for a, (_, n) in NEW.items() for i, x in enumerate(SEEDS)}
    check("The 12 new prediction files have the hashes recorded in the plan", got == want and len(got) == 12,
          f"{len(got)} files")
    preds = {a: [read_csv_exact(f) for f in v] for a, v in fs.items()}
    val = {int(s) for s in studies(load_manifest(ROOT / "data/manifests/split_seed42.csv"), "val")}
    first = preds["3"][0][KEY].sort_values(KEY[:2]).reset_index(drop=True)
    same = all(df[KEY].sort_values(KEY[:2]).reset_index(drop=True).equals(first) for v in preds.values() for df in v)
    check("Every run has the same 7,286 validation labels and grades",
          same and len(first) == 7286 and set(first.study_id) == val, f"{len(first)}, {first.study_id.nunique()} studies")

    with ProcessPoolExecutor(max_workers=7) as pool:
        for a, w in REFERENCE.items():
            q = paired_bootstrap({a: preds[a]}, n_headline=1, n_per_output=0, progress=False).point.loc[a, "macro_qwk"]
            check(f"{NAMES[a]} reproduces {w}", round(q, 3) == w, f"{q:.4f}")

        print("\nReference check passed. Scoring the new arms.", flush=True)
        ok = complete_levels(base, val)
        sub = {a: [df[[(s, level_of(c)) in ok for s, c in zip(df.study_id, df.condition_level)]] for df in v]
               for a, v in preds.items()}
        res = {"all": analyse(preds, args.n_boot, pool), "complete": analyse(sub, args.n_boot, pool)}
    runs = []
    for a, v in preds.items():
        for s, df in zip(SEEDS if len(v) == 3 else ("-",), v):
            p = paired_bootstrap({a: [df]}, n_headline=1, n_per_output=0, progress=False).point.loc[a]
            runs.append(dict(arm=a, seed=s, **{k: p[k] for k in KEEP}))
    level = pd.DataFrame({a: np.mean([per_level_qwk(df) for df in v], axis=0) for a, v in preds.items()},
                         index=["L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"]).T.rename_axis("arm")
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    level.to_csv(out / "per_level.csv")
    for t in ("arms", "diffs"):
        pd.concat([r[t].assign(subset=k) for k, r in res.items()]).to_csv(out / f"{t}.csv", index=False)
    pd.DataFrame([dict(subset=k, **r["share"]) for k, r in res.items()]).to_csv(out / "share.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(
        git=git_state(), versions=versions(), n_boot=args.n_boot, margin=MARGIN, checks=checks,
        n_complete_study_levels=len(ok), n_complete_labels=len(sub["3"][0]),
        claims={k: claims(r["diffs"]) for k, r in res.items()}, share={k: r["share"] for k, r in res.items()}),
        indent=2, default=str))
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print("\nRuns\n", pd.DataFrame(runs).round(4).to_string(index=False))
    print("\nMacro QWK by level (seed means)\n", level.round(3).to_string())
    for k, r in res.items():
        n = len(first) if k == "all" else len(sub["3"][0])
        print(f"\n===== {k}: {n} labels{'' if k == 'all' else f', {len(ok)} of {5 * len(val)} study-levels'} =====")
        print(r["arms"].round(3).to_string(index=False))
        print(r["diffs"].round(3).to_string(index=False))
        print("share", r["share"])
        print("claims", json.dumps(claims(r["diffs"]), indent=1))


if __name__ == "__main__":
    main()
