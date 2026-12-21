#!/usr/bin/env python3
"""Objective 7 Task 5: ViT vs EfficientNet-B4 (nnU-Net arm) and the ensembles, on validation. CPU only.

    python scripts/compare_objective7.py [--b4-dir DIR] [--vit-dir DIR] [--out DIR] [--n-boot 2000]

Report only (plan, "Validation comparisons"): nothing here chooses anything.

Before anything is read, data/objective7/freeze.json must have the SHA-256 the PI signed
(SIGNED_FREEZE_SHA256) and carry the sign-off; on a mismatch the script stops. Every
prediction file and both temperature files must then have the hashes frozen there, and
each T must equal the frozen value.

Inputs: --b4-dir holds nnunet_dwce_s<seed>/val_predictions.csv (Phase 2 Task 5 runs);
--vit-dir holds nnunet_vit_dwce_s<seed>/predictions.csv (Task 4 regenerated reference
predictions; val_predictions.csv is accepted too, the hash decides).

Tables, in --out:
  runs.csv           per model: macro QWK, L2-L3..L4-L5 QWK, Severe AUC, RSNA weighted log loss
                     (corrected metric) raw, cross-fitted and with the frozen T (optimistic)
  arms.csv           per architecture: seed mean and SD of the same
  vit_vs_b4.csv      ViT minus B4 seed means, paired bootstrap over validation studies
  ensembles.csv      E1 / E2 / E3 (frozen T): the same metrics; RSNA cross-fitted (each member
                     scaled by its T from the other half) and with the frozen T (optimistic)
  ensembles_vs_e1.csv  E2 - E1 and E3 - E1, paired bootstrap
  per_level.csv      per architecture (seed means) and ensemble: mean QWK of the five outputs
                     at each level
  disagreement.csv   pairwise argmax disagreement between seeds, per architecture: labels
                     whose grades differ, and labels two grades apart (PI, 21 Dec 2026)
  summary.json       checks and the tables

All bootstraps use the same 2,000 study resamples (default_rng(42), as in
bootstrap.paired_bootstrap); RSNA log loss is resampled on those same draws.

Checks (plan, Task 5): 7,286 labels; hashes match the frozen files; the B4 seeds reproduce
Phase 2 Task 5 macro QWK (0.468 / 0.480 / 0.483; compared exactly with the stored values);
E1 reproduces the Phase 2 temperature-scaled 3-seed average with the corrected metric.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.calibration import apply_temperature, average_probs, cross_fit, study_halves  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run, read_csv_exact  # noqa: E402
from pahs_lumbarai.constants import BOOTSTRAP_HEADLINE, BOOTSTRAP_SEED, LABEL_COLS  # noqa: E402
from pahs_lumbarai.metrics import _EPS, PROB_COLS, RSNA_SAMPLE_WEIGHTS, rsna_weighted_log_loss, summarize, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

SIGNED_FREEZE_SHA256 = "2b5e075893d251a55634056869bd761234fe31253519bed5f58b07e8deaf6f47"   # PI, 21 Dec 2026
SEEDS = (42, 43, 44)
B4 = [f"nnunet_dwce_s{s}" for s in SEEDS]
VIT = [f"nnunet_vit_dwce_s{s}" for s in SEEDS]
N_LABELS = 7286
LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]
KEY = ["study_id", "condition_level"]
# Phase 2 reference values (corrected metric, 20 Dec 2026 erratum):
#  B4 seed macro QWK and the raw-average procedure: data/calibration/calibration_report_erratum_2026-12-20.csv
#  temperature-scaled 3-seed average (frozen T) = E1: outputs/hidden_test_metric_check/
#  metric_check_erratum_2026-12-20.csv, row nnunet_dwce_avg / scaled (ours = official there)
PHASE2_REPORT = ROOT / "data/calibration/calibration_report_erratum_2026-12-20.csv"
E1_RSNA_FROZEN_T = 0.5104435453277991


class Stop(SystemExit):
    pass


# --- inputs and the freeze gate --------------------------------------------------------
def check_freeze(path: Path) -> dict:
    h = file_sha256(path)
    if h != SIGNED_FREEZE_SHA256:
        raise Stop(f"STOP: {path} has SHA-256 {h}, not the signed {SIGNED_FREEZE_SHA256}")
    fz = json.loads(path.read_text())
    if not (isinstance(fz.get("signed_off"), dict) and fz["signed_off"].get("by")):
        raise Stop(f"STOP: {path} is not signed off")
    return fz


def find_pred(d: Path, name: str) -> Path | None:
    for f in ("predictions.csv", "val_predictions.csv"):
        if (d / name / f).is_file():
            return d / name / f
    return None


def load_models(fz: dict, b4_dir: Path, vit_dir: Path, checks: list) -> dict:
    for rel, h in fz["temperature_files"].items():
        checks.append((f"{rel}: hash as frozen", file_sha256(ROOT / rel) == h, h[:12] + "…"))
    temps = {rel: json.loads((ROOT / rel).read_text())["models"] for rel in fz["temperature_files"]}
    dfs = {}
    for n in B4 + VIT:
        m = fz["models"][n]
        p = find_pred(b4_dir if n in B4 else vit_dir, n)
        ok = p is not None and file_sha256(p) == m["val_predictions_sha256"]
        t_ok = temps[m["temperatures"]][n]["T"] == m["T"]
        checks.append((f"{n}: predictions hash and T as frozen", ok and t_ok, str(p)))
        if p is not None:
            dfs[n] = validate_long(read_csv_exact(p)).sort_values(KEY).reset_index(drop=True)
    return dfs


# --- metrics ---------------------------------------------------------------------------
def head(df: pd.DataFrame) -> dict:
    per, h = summarize(df)
    return dict(macro_qwk=h["macro_qwk"], qwk_l2l3_to_l4l5=h["macro_qwk_l2l3_to_l4l5"],
                macro_auc_severe=h["macro_auc_severe"], per_output_qwk=per["qwk"].to_dict())


def level_qwk(per_output: dict) -> dict:
    return {lv: float(np.nanmean([per_output[c] for c in LABEL_COLS if c.endswith(lv) and c in per_output]))
            for lv in LEVELS}


class RsnaArrays:
    """RSNA weighted log loss under study resampling, exactly as metrics.rsna_weighted_log_loss
    with each resampled copy of a study counted as its own study (counts per study)."""
    GROUPS = {"spinal": ("spinal_canal_stenosis",),
              "foraminal": ("left_neural_foraminal_narrowing", "right_neural_foraminal_narrowing"),
              "subarticular": ("left_subarticular_stenosis", "right_subarticular_stenosis")}

    def __init__(self, df: pd.DataFrame, studies_sorted: np.ndarray):
        cond = df.condition_level.str.rsplit("_", n=2).str[0].to_numpy()
        y = df.true_label.to_numpy(int)
        p = df[PROB_COLS].to_numpy(float)
        p = np.clip(p / p.sum(1, keepdims=True), _EPS, 1 - _EPS)
        w = RSNA_SAMPLE_WEIGHTS[y]
        pos = np.searchsorted(studies_sorted, df.study_id.to_numpy())
        n = len(studies_sorted)
        self.terms = []                                   # per group: (sum w*ll per study, sum w per study)
        for conds in self.GROUPS.values():
            m = np.isin(cond, conds)
            wl = np.bincount(pos[m], -(w[m] * np.log(p[m][np.arange(m.sum()), y[m]])), minlength=n)
            ws = np.bincount(pos[m], w[m], minlength=n)
            self.terms.append((wl, ws))
        sp = df[cond == "spinal_canal_stenosis"]
        g = sp.assign(w=RSNA_SAMPLE_WEIGHTS[sp.true_label.to_numpy(int)]).groupby("study_id").agg(
            label=("true_label", lambda v: int((v == 2).any())), p=("prob_severe", "max"), w=("w", "max"))
        sp_pos = np.searchsorted(studies_sorted, g.index.to_numpy())
        lab, pb, ww = g.label.to_numpy(), np.clip(g.p.to_numpy(float), _EPS, 1 - _EPS), g.w.to_numpy(float)
        wl = np.zeros(n)
        ws = np.zeros(n)
        wl[sp_pos] = -(ww * (lab * np.log(pb) + (1 - lab) * np.log(1 - pb)))
        ws[sp_pos] = ww
        self.terms.append((wl, ws))

    def score(self, counts: np.ndarray) -> float:
        return float(np.mean([(counts * wl).sum() / (counts * ws).sum() for wl, ws in self.terms]))


def draws(studies_sorted: np.ndarray, n_boot: int):
    """The study resamples of bootstrap.paired_bootstrap (same generator, same order)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(studies_sorted)
    for _ in range(n_boot):
        d = rng.choice(studies_sorted, n)
        yield np.bincount(np.searchsorted(studies_sorted, d), minlength=n)


def mean_sd(x) -> tuple[float, float]:
    """Seed mean and SD (n - 1) with exactly rounded sums (math.fsum), so the tables do not
    depend on the pandas / NumPy version or the processor."""
    import math
    x = [float(v) for v in x if np.isfinite(v)]
    if not x:
        return np.nan, np.nan
    m = math.fsum(x) / len(x)
    sd = math.sqrt(math.fsum((v - m) ** 2 for v in x) / (len(x) - 1)) if len(x) > 1 else np.nan
    return m, sd


def ci(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def rsna_diff(arms: dict, ref: str, studies_sorted, n_boot) -> list[dict]:
    """arms: {name: [df per seed]} -> RSNA seed-mean difference vs ref, paired, with CI."""
    ra = {k: [RsnaArrays(d, studies_sorted) for d in v] for k, v in arms.items()}
    ones = np.ones(len(studies_sorted))
    point = {k: float(np.mean([r.score(ones) for r in v])) for k, v in ra.items()}
    samples = {k: [] for k in ra}
    for c in draws(studies_sorted, n_boot):
        for k, v in ra.items():
            samples[k].append(np.mean([r.score(c) for r in v]))
    out = []
    for k in ra:
        if k == ref:
            continue
        d = np.array(samples[k]) - np.array(samples[ref])
        lo, hi = ci(d)
        out.append(dict(arm=k, reference=ref, diff=point[k] - point[ref], lo=lo, hi=hi,
                        ci_excludes_zero=bool(lo > 0 or hi < 0), point=point[k], point_reference=point[ref]))
    return out


def qwk_auc_diff(arms: dict, ref: str, n_boot: int) -> list[dict]:
    r = paired_bootstrap(arms, n_headline=n_boot, n_per_output=0, reference=ref, progress=False)
    d = r.diffs[r.diffs.metric.isin(["macro_qwk", "qwk_l2l3_to_l4l5", "macro_qwk_l2l3_to_l4l5", "macro_auc_severe"])]
    return d.to_dict("records")


def disagreement(dfs: dict, names: list) -> list[dict]:
    rows = []
    for a, b in combinations(names, 2):
        pa, pb = dfs[a].pred_label.to_numpy(), dfs[b].pred_label.to_numpy()
        diff = pa != pb
        rows.append(dict(model_a=a, model_b=b, n_labels=len(pa), n_differ=int(diff.sum()),
                         frac_differ=float(diff.mean()), n_two_apart=int((np.abs(pa - pb) == 2).sum()),
                         frac_two_apart=float((np.abs(pa - pb) == 2).mean())))
    return rows


# --- main ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--freeze", default=str(ROOT / "data/objective7/freeze.json"))
    ap.add_argument("--b4-dir", default=str(ROOT / "outputs/phase2_task5/stage2"))
    ap.add_argument("--vit-dir", default=str(ROOT / "outputs/objective7_task4/kaggle/outputs/final/val_pass1"))
    ap.add_argument("--out", default=str(ROOT / "outputs/objective7_task5"))
    ap.add_argument("--n-boot", type=int, default=BOOTSTRAP_HEADLINE)
    args = ap.parse_args()

    fz = check_freeze(Path(args.freeze))                     # before any prediction is read
    print(f"freeze.json: signed SHA-256 {SIGNED_FREEZE_SHA256[:12]}… matches; signed off by "
          f"{fz['signed_off']['by']}, {fz['signed_off']['date']}")
    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    manifest_path = ROOT / cfg["split"]["manifest"]
    checks = [("Split hash as frozen", file_sha256(manifest_path) == fz["split_sha256"], "")]
    dfs = load_models(fz, Path(args.b4_dir), Path(args.vit_dir), checks)
    if len(dfs) < 6 or not all(c[1] for c in checks):
        for c in checks:
            print(f"  [{'PASS' if c[1] else 'FAIL'}] {c[0]}  ({c[2]})")
        raise Stop("STOP: inputs do not match the frozen files")
    val = set(studies(load_manifest(manifest_path), "val"))
    base = dfs[B4[0]]
    same = all(d[KEY].equals(base[KEY]) and (d.true_label.values == base.true_label.values).all() for d in dfs.values())
    checks.append((f"{N_LABELS:,} validation labels, the same rows in all six models",
                   same and len(base) == N_LABELS and set(base.study_id) <= val,
                   f"{len(base)} labels, {base.study_id.nunique()} studies"))
    T = {n: fz["models"][n]["T"] for n in B4 + VIT}
    scaled = {n: apply_temperature(dfs[n], T[n]) for n in dfs}
    xfit = {n: cross_fit(dfs[n])[0] for n in dfs}
    studies_sorted = np.sort(base.study_id.unique())

    # per model and per architecture
    runs = []
    for n in B4 + VIT:
        h = head(dfs[n])
        runs.append(dict(model=n, arch="b4" if n in B4 else "vit", seed=int(n[-2:]),
                         macro_qwk=h["macro_qwk"], qwk_l2l3_to_l4l5=h["qwk_l2l3_to_l4l5"],
                         macro_auc_severe=h["macro_auc_severe"],
                         rsna_raw=rsna_weighted_log_loss(dfs[n])["score"],
                         rsna_cross_fitted=rsna_weighted_log_loss(xfit[n])["score"],
                         rsna_frozen_T_optimistic=rsna_weighted_log_loss(scaled[n])["score"],
                         T=T[n], **{f"qwk_{k}": v for k, v in level_qwk(h["per_output_qwk"]).items()}))
    runs = pd.DataFrame(runs)
    metric_cols = [c for c in runs.columns if c not in ("model", "arch", "seed", "T")]
    arms = pd.DataFrame({arch: {f"{c}_{k}": v for c in metric_cols
                                for k, v in zip(("mean", "std"), mean_sd(g[c].to_numpy(float)))}
                         for arch, g in runs.groupby("arch")}).T
    arms.index.name = "arch"

    print("bootstrap: ViT vs B4 ...", flush=True)
    vit_vs_b4 = qwk_auc_diff({"b4": [dfs[n] for n in B4], "vit": [dfs[n] for n in VIT]}, "b4", args.n_boot)
    for setting, src in (("raw", dfs), ("cross-fitted", xfit)):
        for r in rsna_diff({"b4": [src[n] for n in B4], "vit": [src[n] for n in VIT]}, "b4", studies_sorted, args.n_boot):
            vit_vs_b4.append(dict(r, metric=f"rsna_{setting}"))
    vit_vs_b4 = pd.DataFrame(vit_vs_b4)

    # ensembles (frozen T); cross-fitted: each member scaled by its other-half T, then averaged
    ens_def = {k: v["members"] for k, v in fz["ensembles"].items()}
    ens = {k: average_probs([scaled[n] for n in m]) for k, m in ens_def.items()}
    ens_x = {k: average_probs([xfit[n] for n in m]) for k, m in ens_def.items()}
    ens_rows = []
    for k in ens:
        h = head(ens[k])
        ens_rows.append(dict(ensemble=k, members=" ".join(ens_def[k]), macro_qwk=h["macro_qwk"],
                             qwk_l2l3_to_l4l5=h["qwk_l2l3_to_l4l5"], macro_auc_severe=h["macro_auc_severe"],
                             rsna_cross_fitted=rsna_weighted_log_loss(ens_x[k])["score"],
                             rsna_frozen_T_optimistic=rsna_weighted_log_loss(ens[k])["score"],
                             **{f"qwk_{lv}": v for lv, v in level_qwk(h["per_output_qwk"]).items()}))
    ens_rows = pd.DataFrame(ens_rows)
    print("bootstrap: ensembles vs E1 ...", flush=True)
    e_vs = qwk_auc_diff({k: ens[k] for k in ("E1", "E2", "E3")}, "E1", args.n_boot)
    for setting, src in (("cross-fitted", ens_x), ("frozen_T_optimistic", ens)):
        for r in rsna_diff({k: [src[k]] for k in ("E1", "E2", "E3")}, "E1", studies_sorted, args.n_boot):
            e_vs.append(dict(r, metric=f"rsna_{setting}"))
    e_vs = pd.DataFrame(e_vs)

    per_level = pd.concat([
        arms[[f"qwk_{lv}_mean" for lv in LEVELS]].rename(columns=lambda c: c[4:-5]).assign(source=lambda d: d.index + " seed mean"),
        ens_rows.set_index("ensemble")[[f"qwk_{lv}" for lv in LEVELS]].rename(columns=lambda c: c[4:]).assign(
            source=lambda d: d.index)]).reset_index(drop=True)

    dis = pd.DataFrame(disagreement(dfs, B4) + disagreement(dfs, VIT))
    dis.insert(0, "arch", ["b4"] * 3 + ["vit"] * 3)
    dis_mean = dis.groupby("arch")[["frac_differ", "frac_two_apart"]].mean()

    # Task 5 checks: Phase 2 reproduction
    p2 = read_csv_exact(PHASE2_REPORT)
    p2raw = p2[(p2.setting == "raw") & (p2.model.isin(B4))].set_index("model")
    for n in B4:
        got, want = float(runs.set_index("model").loc[n, "macro_qwk"]), float(p2raw.loc[n, "macro_qwk"])
        checks.append((f"{n}: macro QWK reproduces Phase 2 Task 5", got == want, f"{got:.16g} vs {want:.16g}"))
    e1 = rsna_weighted_log_loss(ens["E1"])["score"]
    checks.append(("E1 reproduces the Phase 2 temperature-scaled 3-seed average (corrected RSNA log loss)",
                   e1 == E1_RSNA_FROZEN_T, f"{e1:.16g} vs {E1_RSNA_FROZEN_T:.16g}, difference {e1 - E1_RSNA_FROZEN_T:.1e}"))
    # reported beside it: the calibration report's raw-probability average (another object than E1)
    avg_raw = average_probs([dfs[n] for n in B4])
    ref = p2[p2.model == "nnunet_dwce_seed_average"].set_index("setting")
    raw_avg = dict(qwk=head(avg_raw)["macro_qwk"], rsna_raw=rsna_weighted_log_loss(avg_raw)["score"],
                   rsna_cross_fitted=rsna_weighted_log_loss(cross_fit(avg_raw)[0])["score"])
    raw_avg_ref = dict(qwk=float(ref.loc["raw", "macro_qwk"]), rsna_raw=float(ref.loc["raw", "rsna_score"]),
                       rsna_cross_fitted=float(ref.loc["cross-fitted", "rsna_score"]))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    arms.to_csv(out / "arms.csv")
    vit_vs_b4.to_csv(out / "vit_vs_b4.csv", index=False)
    ens_rows.to_csv(out / "ensembles.csv", index=False)
    e_vs.to_csv(out / "ensembles_vs_e1.csv", index=False)
    per_level.to_csv(out / "per_level.csv", index=False)
    dis.to_csv(out / "disagreement.csv", index=False)
    passed = all(c[1] for c in checks)
    (out / "summary.json").write_text(json.dumps(dict(
        freeze_sha256=SIGNED_FREEZE_SHA256, n_boot=args.n_boot, passed=passed,
        checks=[dict(name=n, passed=o, detail=d) for n, o, d in checks],
        phase2_raw_average_reproduction=dict(ours=raw_avg, phase2=raw_avg_ref),
        e1_halves=list(map(len, study_halves(base.study_id)))), indent=2, default=float))
    log_run(out, cfg, seed=BOOTSTRAP_SEED, manifest_path=manifest_path,
            extra=dict(freeze_sha256=SIGNED_FREEZE_SHA256, b4_dir=args.b4_dir, vit_dir=args.vit_dir, n_boot=args.n_boot))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    r3 = lambda d: d.round(4).to_string(index=False)
    print("\nPer model\n" + r3(runs.drop(columns=[f"qwk_{lv}" for lv in LEVELS])))
    print("\nViT minus B4 (seed means), paired bootstrap\n" + r3(vit_vs_b4[["metric", "diff", "lo", "hi", "ci_excludes_zero"]]))
    print("\nEnsembles\n" + r3(ens_rows.drop(columns=["members"] + [f"qwk_{lv}" for lv in LEVELS])))
    print("\nE2, E3 minus E1, paired bootstrap\n" + r3(e_vs[["arm", "metric", "diff", "lo", "hi", "ci_excludes_zero"]]))
    print("\nPer-level QWK\n" + r3(per_level[["source"] + LEVELS]))
    print("\nSeed disagreement\n" + r3(dis))
    print("\nMean over pairs\n" + dis_mean.round(4).to_string())
    print(f"\nPhase 2 raw-probability seed average (calibration report; not E1): ours {raw_avg}, Phase 2 {raw_avg_ref}")
    print("\n" + "=" * 70 + "\nOBJECTIVE 7 TASK 5 CHECKS\n" + "=" * 70)
    for n, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f"  ({d})" if d else ""))
    print(f"\nTASK 5 COMPARISON {'PASSED' if passed else 'FAILED'}; tables in {out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
