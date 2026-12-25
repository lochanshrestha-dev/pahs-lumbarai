#!/usr/bin/env python3
"""Crossed-input analysis, Task 4 (CPU): the comparison. Validation only, run once.

    python scripts/compare_crossed.py --new outputs/crossed_task3/outputs/final/crossed

Plan docs/crossed_input_analysis_plan.md (signed 25 Dec 2026). Exploratory, unadjusted, run
after the test evaluation. A and B are the saved validation predictions named in freeze.json;
C and D are the six new files of Task 3 (predict_stage2.py --inputs other).

Before C and D are read: the six new files must have the SHA-256 recorded in the plan below
the signature, as rows "| C | 42 | `<sha256>` |", and A and B must give 0.552 and 0.477.
Then, on seed means with 2,000 paired bootstrap resamples of studies (seed 42): A - C (main),
B - C and D - B (secondary), on all study-levels and on those with all four stacks in both
pathways. A - B is already known and is shown because A - C = (A - B) + (B - C).

Writes out_dir/crossed_compare/: arms.csv, runs.csv, per_level.csv, diffs.csv, summary.json.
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

from compare_cropping import KEEP, KEY, boot, reading  # noqa: E402
from compare_localizer import level_of, per_level_qwk  # noqa: E402
from pahs_lumbarai.bootstrap import HEADLINE_KEYS, paired_bootstrap  # noqa: E402
from pahs_lumbarai.config import file_sha256, git_state, read_csv_exact, versions  # noqa: E402
from pahs_lumbarai.constants import LEVELS  # noqa: E402
from pahs_lumbarai.final_eval import load_freeze, run_name  # noqa: E402
from pahs_lumbarai.slices import STACKS  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

SEEDS = (42, 43, 44)
REFERENCE = {"A": 0.552, "B": 0.477}
MODEL = {"A": "coords", "B": "nnunet", "C": "coords", "D": "nnunet"}        # trained on
INPUT = {"A": "coords", "B": "nnunet", "C": "nnunet", "D": "coords"}        # applied to
SAVED = {"A": "phase2_task4/session1/stage2", "B": "phase2_task5/stage2"}
PAIRS = [("main", "A", "C"), ("secondary", "B", "C"), ("secondary, descriptive only", "D", "B"),
         ("already known", "A", "B")]
LOSS_REF = 0.05                              # a reference value, not a protocol rule
N_LABELS, N_COMPLETE = 7286, 1405
B_MINUS_C = {"gain": "Retraining on automatic crops improves agreement on them",
             "small gain": "A small gain, no larger than retraining noise can produce",
             "little difference": "Little difference: retraining adds little",
             "inconclusive": "Inconclusive",
             "worse": "The reference models do better on automatic crops than the retrained models"}


def loss_reading(lo: float, hi: float) -> str:
    """The plan's readings of A - C, from its 95% interval."""
    if lo > LOSS_REF:
        return "the loss is above 0.05"
    if hi < 0:
        return "the reference models scored higher on automatic crops than on reference crops"
    if lo <= 0:
        return "no loss is shown" + ("; a loss above 0.05 is not excluded" if hi > LOSS_REF else "")
    if hi < LOSS_REF:
        return "a loss is shown, and it is below 0.05"
    return "a loss is shown, but whether it exceeds 0.05 is not resolved"


def recorded(plan: str) -> dict:
    """{(C or D, seed): SHA-256} from the rows below the signature."""
    tail = plan.split("## Sign-off", 1)[1]
    rows = re.findall(r"^\| ([CD]) \| (\d\d) \| `([0-9a-f]{64})` \|$", tail, re.M)
    if len(rows) != len({r[:2] for r in rows}):
        raise ValueError("a file is recorded twice")
    return {(c, int(s)): h for c, s, h in rows}


def new_file(new: Path, c: str, seed: int) -> Path:
    return new / f"{run_name(MODEL[c], 'dwce', seed)}__on_{INPUT[c]}" / "predictions.csv"


def complete_levels(manifest: Path, val: set) -> set:
    """Validation study-levels with all four stacks in both pathways."""
    m = pd.read_csv(manifest, low_memory=False, usecols=["study_id", "level", "stack", "source", "status"])
    m = m[m.study_id.isin(val) & m.source.isin(["coords", "nnunet"]) & (m.status == "ok")]
    assert not m.duplicated(["study_id", "level", "stack", "source"]).any()
    n = m.groupby(["study_id", "level"]).size()
    return set(n[n == 2 * len(STACKS)].index)


def analyse(preds: dict, n_boot: int, pool) -> dict:
    res = {a: (pt, s) for a, pt, s in pool.map(boot, [(a, v, n_boot) for a, v in preds.items()])}
    ix = {k: HEADLINE_KEYS.index(k) for k in KEEP}

    def interval(x):
        return np.nanpercentile(x, [2.5, 97.5])
    arms, diffs = [], []
    for a, (pt, s) in res.items():
        row = dict(combination=a, model=MODEL[a], input=INPUT[a], runs=len(preds[a]))
        for k in KEEP:
            lo, hi = interval(s[:, ix[k]])
            row.update({k: pt[k], f"{k}_lo": lo, f"{k}_hi": hi})
        arms.append(row)
    for kind, a, b in PAIRS:
        for k in KEEP:
            lo, hi = interval(res[a][1][:, ix[k]] - res[b][1][:, ix[k]])
            d = res[a][0][k] - res[b][0][k]
            r = ""
            if k == "macro_qwk" and b == "C":
                r = loss_reading(lo, hi) if a == "A" else B_MINUS_C[reading(d, lo, hi)]
            diffs.append(dict(kind=kind, comparison=f"{a} - {b}", metric=k, diff=d, lo=lo, hi=hi, reading=r))
    return dict(arms=pd.DataFrame(arms), diffs=pd.DataFrame(diffs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="folder with the six <run>__on_<crops> folders of Task 3")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--plan", default=str(ROOT / "docs/crossed_input_analysis_plan.md"))
    ap.add_argument("--freeze", default=str(ROOT / "data/final_eval/freeze.json"))
    ap.add_argument("--split", default=str(ROOT / "data/manifests/split_seed42.csv"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    base, new = Path(args.out), Path(args.new)
    out = base / "crossed_compare"
    if (out / "arms.csv").exists():
        sys.exit(f"STOPPED: {out} already holds a result; the plan allows one run")
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(name=name, passed=bool(ok), detail=detail))
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({detail})", flush=True)
        if not ok:
            (out / "summary.json").write_text(json.dumps(dict(stopped=name, checks=checks), indent=2))
            sys.exit(f"STOPPED: {name}")

    fz = load_freeze(args.freeze)
    saved = {(c, s): base / SAVED[c] / run_name(MODEL[c], "dwce", s) / "val_predictions.csv" for c in "AB" for s in SEEDS}
    check("A and B are the saved predictions named in freeze.json",
          all(file_sha256(f) == fz["models"][f.parent.name]["val_predictions_sha256"] for f in saved.values()), "6 files")
    want = recorded(Path(args.plan).read_text())
    fresh = {(c, s): new_file(new, c, s) for c in "CD" for s in SEEDS}
    got = {k: file_sha256(f) if f.is_file() else None for k, f in fresh.items()}
    check("The six new files have the hashes recorded in the plan", got == want, f"{len(want)} recorded")
    infos = {k: json.loads((f.parent / "run_info.json").read_text()) for k, f in fresh.items()}
    check("Each new file is the frozen model on the other pathway's crops",
          all((i["model_crops"], i["input_crops"], i["partition"]) == (MODEL[c], INPUT[c], "val")
              and i["checkpoint_sha256"] == fz["models"][run_name(MODEL[c], "dwce", s)]["checkpoint_sha256"]
              and i["predictions_sha256"] == got[(c, s)] for (c, s), i in infos.items()), "run_info.json")

    preds = {c: [read_csv_exact(saved[(c, s)]) for s in SEEDS] for c in "AB"}
    for c, w in REFERENCE.items():
        q = paired_bootstrap({c: preds[c]}, n_headline=1, n_per_output=0, progress=False).point.loc[c, "macro_qwk"]
        check(f"{c} reproduces {w}", round(q, 3) == w, f"{q:.4f}")

    print("\nChecks passed. Reading C and D.", flush=True)
    preds.update({c: [read_csv_exact(fresh[(c, s)]) for s in SEEDS] for c in "CD"})
    val = {int(s) for s in studies(load_manifest(args.split), "val")}
    first = preds["A"][0][KEY].sort_values(KEY[:2]).reset_index(drop=True)
    same = all(df[KEY].sort_values(KEY[:2]).reset_index(drop=True).equals(first) for v in preds.values() for df in v)
    check(f"Every file has the same {N_LABELS:,} validation labels and grades",
          same and len(first) == N_LABELS and set(first.study_id) == val, f"{len(first)}, {first.study_id.nunique()} studies")
    ok = complete_levels(base / "task7/stack_manifest.csv", val)
    check(f"{N_COMPLETE:,} study-levels have all four stacks in both pathways", len(ok) == N_COMPLETE, f"{len(ok)}")
    sub = {a: [df[[(s, level_of(c)) in ok for s, c in zip(df.study_id, df.condition_level)]] for df in v]
           for a, v in preds.items()}
    with ProcessPoolExecutor(max_workers=4) as pool:
        res = {"all": analyse(preds, args.n_boot, pool), "complete": analyse(sub, args.n_boot, pool)}
    runs = []
    for a, v in preds.items():
        for s, df in zip(SEEDS, v):
            p = paired_bootstrap({a: [df]}, n_headline=1, n_per_output=0, progress=False).point.loc[a]
            runs.append(dict(combination=a, seed=s, **{k: p[k] for k in KEEP}))
    level = pd.DataFrame({a: np.mean([per_level_qwk(df) for df in v], axis=0) for a, v in preds.items()},
                         index=LEVELS).T.rename_axis("combination")
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
    level.to_csv(out / "per_level.csv")
    for t in ("arms", "diffs"):
        pd.concat([r[t].assign(subset=k) for k, r in res.items()]).to_csv(out / f"{t}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(dict(
        git=git_state(), versions=versions(), n_boot=args.n_boot, checks=checks, n_complete_study_levels=len(ok),
        n_complete_labels=len(sub["A"][0])), indent=2, default=str))
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 100)
    print("\nRuns\n", pd.DataFrame(runs).round(4).to_string(index=False))
    print("\nMacro QWK by level (seed means)\n", level.round(3).to_string())
    for k, r in res.items():
        print(f"\n===== {k}: {len(first) if k == 'all' else len(sub['A'][0])} labels =====")
        print(r["arms"].round(3).to_string(index=False))
        print(r["diffs"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
