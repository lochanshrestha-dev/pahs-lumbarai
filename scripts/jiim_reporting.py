#!/usr/bin/env python3
"""JIIM paper: test-set 95% intervals for Tables 3 and 5, and software versions. Reporting only.

    python scripts/jiim_reporting.py --baseline <LumbarNet-25 test_set_predictions.csv>
    python scripts/jiim_reporting.py --versions

Calculated after the test results were known (PI, 25 Dec 2026). No model is run: it reads the
test predictions saved by the 17 Dec 2026 evaluation. No endpoint, hypothesis or decision changes.

Gate first: headline_ci_argmax.csv and l4l5_canal_fpr_argmax.csv of 17 Dec must be reproduced
exactly (no tolerance), or it stops.
Table 3 (L4-L5 canal Severe sensitivity): copied from the per_output_ci_*.csv of 17 Dec, which
already hold it (1,000 resamples of the studies annotated for that output).
Table 5 (macro QWK by level and by condition): bootstrap.paired_bootstrap on that group's
outputs, 2,000 resamples (the protocol's number for headline metrics), seed 42.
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

from eval_final import read  # noqa: E402
from pahs_lumbarai import final_eval as fe  # noqa: E402
from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.config import file_sha256, git_state, versions  # noqa: E402

RUN = Path("outputs/phase2_task6/test/outputs")
SAVED = RUN / "final_eval_test"
BASELINE_SHA = "f6a27a4d5e371e1316069a51a0bbf9706ae0cac87b74e2773a6d89e45f7e0714"
SEEDS = (42, 43, 44)
MODELS = {"lumbarnet25": "single-stage (LumbarNet-25)", "coords": "reference pathway", "nnunet": "automatic pathway"}
# docs/phase2_report.md, signed 18 Dec 2026: (LumbarNet-25, coordinate arm, nnU-Net arm)
REPORT_SENS = {"argmax": (0.905, 0.762, 0.841), "threshold": (0.881, 0.881, 0.944)}
REPORT_QWK = {"l1_l2": (0.407, 0.533, 0.484), "l2_l3": (0.363, 0.547, 0.491), "l3_l4": (0.429, 0.636, 0.589),
              "l4_l5": (0.292, 0.634, 0.589), "l5_s1": (0.137, 0.498, 0.416),
              "spinal_canal_stenosis": (0.369, 0.674, 0.630), "left_neural_foraminal_narrowing": (0.252, 0.490, 0.433),
              "right_neural_foraminal_narrowing": (0.273, 0.562, 0.476),
              "left_subarticular_stenosis": (0.369, 0.564, 0.519), "right_subarticular_stenosis": (0.363, 0.557, 0.511)}


VERSION_FILES = [
    ("EfficientNet-B4, reference pathway", "phase2_task4/session1/stage2/coords_dwce_s4[234]/run_info.json"),
    ("EfficientNet-B4, automatic pathway", "phase2_task5/stage2/nnunet_dwce_s4[234]/run_info.json"),
    ("Loss comparison, dwce (same runs as the reference pathway)", "phase2_task4/session1/stage2/coords_dwce_s4[234]/run_info.json"),
    ("Loss comparison, ce_ord", "phase2_task4/session1/stage2/coords_ce_ord_s4[234]/run_info.json"),
    ("Loss comparison, CORN", "phase2_task4/session2/stage2/coords_corn_s4[234]/run_info.json"),
    ("Loss comparison, CORAL", "phase2_task4/session2/stage2/coords_coral_s4[234]/run_info.json"),
    ("nnU-Net training, first session (epochs 1-186 of 250)", "task5_train_run1/outputs/task5_train/run_info.json"),
    ("Test evaluation 17 Dec 2026, predictions", "phase2_task6/test/outputs/final/test/*/run_info.json"),
    ("Test evaluation 17 Dec 2026, metrics and bootstrap", "phase2_task6/test/outputs/final_eval_test/run_info.json"),
    ("Cropping training, arms 1 and 2", "cropping_train/a/outputs/stage2/*_s4[234]/run_info.json"),
    ("Cropping training, arms 3L and 1S", "cropping_train/b/outputs/stage2/*_s4[234]/run_info.json"),
    ("Cropping comparison and bootstrap", "cropping_compare/summary.json")]
PACKAGES = {"python": "Python", "torch": "PyTorch", "cuda": "CUDA", "timm": "timm", "numpy": "NumPy",
            "pandas": "pandas", "scipy": "SciPy", "sklearn": "scikit-learn"}


def versions_table() -> pd.DataFrame:
    """One row per run, as saved in its own file; anything absent is "not recorded"."""
    rows = []
    for what, pattern in VERSION_FILES:
        files = sorted(Path("outputs").glob(pattern))
        assert files, pattern
        for f in files:
            d = json.loads(f.read_text())
            v = {**d["versions"], "cuda": d.get("environment", {}).get("cuda")}
            rows.append(dict(run_group=what, run=f.parent.name,
                             **{n: v.get(k) or "not recorded" for k, n in PACKAGES.items()}, source_file=str(f)))
    rows.append(dict(run_group="nnU-Net training, resumed session (to epoch 250)", run="",
                     **{n: "not recorded" for n in PACKAGES.values()}, source_file="no saved copy on this Mac"))
    return pd.DataFrame(rows)


def boot(job):
    kind, name, arm, frames = job
    r = paired_bootstrap({arm: frames}, n_headline=2000, n_per_output=0, seed=42, progress=False)
    return kind, name, arm, r.ci, frames[0].study_id.nunique(), len(frames[0])


def undefined_resamples(d: pd.DataFrame, n: int = 2000) -> int:
    """Resamples in which at least one output has a single true grade, so its QWK is left out."""
    ids = np.sort(d.study_id.unique())
    rng = np.random.default_rng(42)
    C = np.stack([np.bincount(np.searchsorted(ids, rng.choice(ids, len(ids))), minlength=len(ids)) for _ in range(n)])
    bad = np.zeros(n, bool)
    for _, g in d.groupby("condition_level"):
        pos = np.searchsorted(ids, g.study_id)
        bad |= sum((C[:, pos[(g.true_label == k).to_numpy()]].sum(1) > 0).astype(int) for k in range(3)) < 2
    return int(bad.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline")
    ap.add_argument("--versions", action="store_true", help="write software_versions.csv and stop")
    ap.add_argument("--out", default="outputs/jiim_reporting")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.versions:
        if (out / "software_versions.csv").exists():
            sys.exit("STOPPED: software_versions.csv already exists; nothing is overwritten")
        versions_table().to_csv(out / "software_versions.csv", index=False)
        return
    if not a.baseline:
        ap.error("--baseline is required for the intervals")
    names = ["table3_l4l5_canal_sensitivity_ci.csv", "table5_macro_qwk_ci.csv", "intervals_run_info.json"]
    if any((out / n).exists() for n in names):
        sys.exit("STOPPED: an output file already exists; nothing is overwritten")

    if file_sha256(a.baseline) != BASELINE_SHA:
        sys.exit("STOPPED: LumbarNet-25 predictions are not the file used for the 17 Dec local rerun")
    arms = {"lumbarnet25": [read(a.baseline)], "coords": [], "nnunet": []}
    for arm in ("coords", "nnunet"):
        for s in SEEDS:
            d = RUN / f"final/test/{arm}_dwce_s{s}"
            if file_sha256(d / "predictions.csv") != json.loads((d / "run_info.json").read_text())["predictions_sha256"]:
                sys.exit(f"STOPPED: {d} changed since the test run")
            arms[arm].append(read(d / "predictions.csv"))

    groups = [(k, n, m) for k, n, m in fe._groups(arms["coords"][0]) if k != "overall"]
    jobs = [("overall", "all", arm, f) for arm, f in arms.items()]
    with ProcessPoolExecutor(8) as ex:
        head = pd.concat([r[3] for r in ex.map(boot, jobs)], ignore_index=True)
        old = pd.read_csv(SAVED / "headline_ci_argmax.csv", float_precision="round_trip")
        fpr = fe.fpr_pairs(arms, 1000, 42)
        old_fpr = pd.read_csv(SAVED / "l4l5_canal_fpr_argmax.csv", float_precision="round_trip")
        ok = (head[["arm", "metric"]].equals(old[["arm", "metric"]])
              and np.array_equal(head[["point", "lo", "hi"]], old[["point", "lo", "hi"]])
              and np.array_equal(fpr[["value", "lo", "hi"]], old_fpr[["value", "lo", "hi"]]))
        print(f"[{'PASS' if ok else 'MISMATCH'}] saved headline ({len(old)} rows) and L4-L5 FPR ({len(old_fpr)} rows) "
              "intervals reproduced exactly", flush=True)
        if not ok:
            sys.exit("STOPPED: saved intervals not reproduced")
        res = list(ex.map(boot, [(k, n, arm, [d[m] for d in f]) for k, n, m in groups for arm, f in arms.items()]))

    t3 = []
    for op, want in REPORT_SENS.items():
        p = pd.read_csv(SAVED / f"per_output_ci_{op}.csv", float_precision="round_trip")
        p = p[(p.output == fe.L4L5_CANAL) & (p.metric == "sens_severe")].set_index("arm")
        for arm, w in zip(MODELS, want):
            r = p.loc[arm]
            t3.append(dict(operating_point={"argmax": "highest-probability grade", "threshold": "validation threshold"}[op],
                           model=MODELS[arm], sensitivity=r.point, lo=r.lo, hi=r.hi, n_severe=42, resamples=1000,
                           reported=w, matches_report=f"{r.point:.3f}" == f"{w:.3f}",
                           source=f"already saved, per_output_ci_{op}.csv (17 Dec 2026)"))
    n_severe = int(((arms["coords"][0].condition_level == fe.L4L5_CANAL) & (arms["coords"][0].true_label == 2)).sum())
    assert n_severe == 42
    undef = {n: undefined_resamples(arms["coords"][0][m]) for _, n, m in groups}
    t5 = []
    for kind, name, arm, ci, n_st, n_lab in res:
        r = ci[ci.metric == "macro_qwk"].iloc[0]
        w = REPORT_QWK[name][list(MODELS).index(arm)]
        t5.append(dict(group=kind, name=name, model=MODELS[arm], macro_qwk=r.point, lo=r.lo, hi=r.hi, n_studies=n_st,
                       n_labels=n_lab, resamples=2000, resamples_with_an_undefined_output=undef[name],
                       reported=w, matches_report=f"{r.point:.3f}" == f"{w:.3f}"))
    t3, t5 = pd.DataFrame(t3), pd.DataFrame(t5)
    if not (t3.matches_report.all() and t5.matches_report.all()):
        print(t3.to_string(), t5.to_string(), sep="\n")
        sys.exit("STOPPED: a point estimate differs from the report; nothing written")
    print(f"[PASS] point estimates match the signed Phase 2 report to 3 decimals ({len(t3)} + {len(t5)})")
    t3.to_csv(out / names[0], index=False)
    t5.to_csv(out / names[1], index=False)
    (out / names[2]).write_text(json.dumps(dict(
        note="Calculated after the test results were known, for reporting only (PI, 25 Dec 2026).",
        git=git_state(), versions=versions(), seed=42, saved_intervals_reproduced_exactly=True), indent=1))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t3.drop(columns="source").round(4).to_string(index=False))
    print(t5.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
