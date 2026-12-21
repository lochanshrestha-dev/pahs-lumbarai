#!/usr/bin/env python3
"""Rehearsal for the hidden-test submission (plan Amendment 1): the --hidden pipeline,
pointed at our own 296 test studies, must reproduce the frozen Phase 1 test bundles
and Phase 2 test predictions of the nnU-Net arm.

    python scripts/hidden_rehearsal.py make-dir --lumbardisc ROOT --dest DIR
    python scripts/hidden_rehearsal.py compare --out-dir OUT --test-bundles DIR --test-predictions DIR

make-dir: DIR/test_images/<study> links to ROOT/train_images/<study> for the test
partition, and DIR/test_series_descriptions.csv with their rows of
train_series_descriptions.csv: the competition layout the --hidden scripts read.
No label file is read or linked.

compare (nnU-Net pathway only; no metric is computed, no label is used):
  1. same studies;
  2. nnU-Net stacks: same study x level x stack rows, status, series, slice indices,
     centre (within 1e-3 mm);
  3. same pixels in every nnU-Net stack;
  4. per seed, raw probabilities of every output in the Phase 2 test predictions:
     max difference <= PROB_TOL and no argmax change.
Passing all four was the first rule; nnU-Net GPU inference turned out not to be
reproducible run to run, so the plan's rule (d) replaces it:

    python scripts/hidden_rehearsal.py pairs --run P1 BUNDLES PREDS --run F2 BUNDLES PREDS \
        --run H1 BUNDLES PREDS --reference P1 F2 --test-predictions DIR [--out-csv FILE]

pairs (rule d): for every pair of runs, the four "worse when higher" measures (largest
nnU-Net stack-centre shift, stacks with centre shift > 1e-3 mm, stacks with pixels not
identical, grade changes per seed) plus median / 99th-percentile shift and series / slice
changes. Every pair that includes a hidden-mode run (name starting with "H") must have
each measure <= MARGIN x the reference pair's. PREDS is either a Phase 2 final/test
folder (<run>/predictions.csv) or a folder with wide_<run>.csv; grades are compared on
the outputs of the Phase 2 test prediction files (--test-predictions), label column not read.

Objective 7 (hidden-test plan Amendment 2), on the 296 validation studies, never test:

    python scripts/hidden_rehearsal.py make-dir --partition val --lumbardisc ROOT --dest DIR
    python scripts/hidden_rehearsal.py stage2-exact --res DIR --b4-preds DIR --vit-preds DIR

stage2-exact (rule a): predict_hidden.py --submit e3, run on the Phase 1 validation
bundles, must reproduce exactly (difference 0, no tolerance) on every annotated validation
output: each model's raw probabilities (wide_<run>.csv) against its frozen reference file
(B4: training-time val_predictions.csv; ViT: the regenerated predictions.csv), each model's
temperature-scaled probabilities (scaled_<run>.csv) against the frozen T applied to the
reference, E1-E3 (ens_<k>.csv) against the average of those, and the submission writer
(submission_<k>.csv) against the same normalisation applied to them. Reference files are
checked against the hashes in data/objective7/freeze.json; their label column is not read.

pairs with --o7-freeze: the grade measures cover the six models of the Objective 7 freeze
file plus E2 and E3 (temperature-scaled averages, frozen T), not only the B4 seeds.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai.config import load_config, read_csv_exact  # noqa: E402
from pahs_lumbarai.hidden import HIDDEN_SUFFIX  # noqa: E402

PROB_TOL = 1e-5
CENTRE_TOL_MM = 1e-3
SEEDS = (42, 43, 44)
MARGIN = 1.5          # rule (d): "same range" = at most 1.5 x frozen vs itself (plan, 19 Dec)
COLS = ["normal_mild", "moderate", "severe"]


def make_dir(lumbardisc: Path, dest: Path, manifest=None, partition: str = "test") -> int:
    from pahs_lumbarai.split import load_manifest, studies
    if partition not in ("test", "val"):
        raise ValueError(partition)
    ids = studies(load_manifest(manifest or ROOT / "data/manifests/split_seed42.csv"), partition,
                  allow_test=partition == "test")
    img = dest / "test_images"
    img.mkdir(parents=True, exist_ok=True)
    for s in ids:
        link = img / str(s)
        if not link.exists():
            os.symlink(lumbardisc / "train_images" / str(s), link)
    d = read_csv_exact(lumbardisc / "train_series_descriptions.csv")
    d[d.study_id.isin(ids)].to_csv(dest / "test_series_descriptions.csv", index=False)
    return len(ids)


def compare_bundles(out_dir: Path, test_bundles: Path, margin: int) -> list:
    """Checks 1-3: studies, nnU-Net stack geometry, pixels."""
    hid = out_dir / f"level_stacks_m{margin}{HIDDEN_SUFFIX}"
    a = read_csv_exact(hid / "stack_manifest.csv", low_memory=False)
    b = read_csv_exact(test_bundles / "stack_manifest.csv", low_memory=False)
    a, b = (d[d.source == "nnunet"].copy() for d in (a, b))
    checks = []
    sa, sb = set(a.study_id), set(b.study_id)
    checks.append(("Same studies", sa == sb, f"{len(sa)} hidden-mode, {len(sb)} Phase 1 test"))

    key = ["study_id", "level", "stack"]
    m = a.merge(b, on=key, how="outer", suffixes=("_h", "_t"), indicator=True)
    both = m[m._merge == "both"]
    same_status = (both.status_h.astype(str) == both.status_t.astype(str))
    ok = both[(both.status_h == "ok") & same_status]
    same_geo = ((ok.series_id_h == ok.series_id_t) & (ok.slice_indices_h.astype(str) == ok.slice_indices_t.astype(str))
                & np.isclose(ok.centre_x_mm_h, ok.centre_x_mm_t, atol=CENTRE_TOL_MM, rtol=0)
                & np.isclose(ok.centre_y_mm_h, ok.centre_y_mm_t, atol=CENTRE_TOL_MM, rtol=0)
                & np.isclose(ok.centre_z_mm_h, ok.centre_z_mm_t, atol=CENTRE_TOL_MM, rtol=0))
    checks.append(("nnU-Net stacks: same rows, status, series, slices and centre",
                   len(m) == len(both) and bool(same_status.all()) and bool(same_geo.all()),
                   f"{len(both)} rows matched of {len(m)}; status differs {int((~same_status).sum())}; "
                   f"geometry differs {int((~same_geo).sum())} of {len(ok)} stacks"))

    n_px, bad_px = 0, 0
    for s, g in ok.groupby("study_id"):
        za = np.load(hid / "stacks" / f"{s}.npz")
        zb = np.load(test_bundles / "stacks" / f"{s}.npz")
        for k in g.crop_key_h:
            n_px += 1
            if k not in za or k not in zb or not np.array_equal(za[k], zb[k]):
                bad_px += 1
    checks.append(("nnU-Net stacks: identical pixels", bad_px == 0 and n_px > 0, f"{n_px - bad_px} / {n_px} equal"))
    return checks


def compare_predictions(out_dir: Path, test_preds: Path) -> list:
    """Check 4: per seed, the Phase 2 test probabilities (raw) reproduced."""
    checks = []
    cols = ["normal_mild", "moderate", "severe"]
    for seed in SEEDS:
        n = f"nnunet_dwce_s{seed}"
        w = read_csv_exact(out_dir / "final" / "hidden" / f"wide_{n}.csv")
        p = read_csv_exact(test_preds / n / "predictions.csv",
                        usecols=["study_id", "condition_level", "prob_normal_mild", "prob_moderate", "prob_severe"])
        p = p.rename(columns={"condition_level": "output", **{f"prob_{c}": c for c in cols}})
        j = p.merge(w, on=["study_id", "output"], how="left", suffixes=("_t", "_h"))
        missing = int(j[[f"{c}_h" for c in cols]].isna().any(axis=1).sum())
        pt = j[[f"{c}_t" for c in cols]].to_numpy(float)
        ph = j[[f"{c}_h" for c in cols]].to_numpy(float)
        d = float(np.nanmax(np.abs(pt - ph))) if len(j) else float("nan")
        flips = int((pt.argmax(1) != ph.argmax(1)).sum())
        checks.append((f"{n}: Phase 2 test probabilities reproduced",
                       missing == 0 and d <= PROB_TOL and flips == 0,
                       f"{len(j)} outputs, {missing} missing, max difference {d:.1e}, {flips} grades changed"))
    return checks


def load_probs(preds: Path, run: str) -> pd.DataFrame:
    """study_id, output, normal_mild, moderate, severe from either layout; labels never read."""
    for fname in ("predictions.csv", "val_predictions.csv"):
        if not (preds / run / fname).is_file():
            continue
        p = read_csv_exact(preds / run / fname,
                        usecols=["study_id", "condition_level", "prob_normal_mild", "prob_moderate", "prob_severe"])
        return p.rename(columns={"condition_level": "output", **{f"prob_{c}": c for c in COLS}})
    return read_csv_exact(preds / f"wide_{run}.csv", usecols=["study_id", "output"] + COLS)


def nnunet_stacks(bundles: Path) -> pd.DataFrame:
    a = read_csv_exact(bundles / "stack_manifest.csv", low_memory=False)
    return a[a.source == "nnunet"].copy()


def grade_labels(models=None, ensembles=None) -> list[str]:
    """Measure suffixes: s42.. for the default B4 seeds (as on 19 Dec), else run and ensemble names."""
    if models is None:
        return [f"s{s}" for s in SEEDS]
    return [*models, *(ensembles or {})]


def pair_measures(a_dir: Path, b_dir: Path, a_preds: Path, b_preds: Path, keys: pd.DataFrame,
                  models=None, ensembles=None) -> dict:
    a, b = nnunet_stacks(a_dir), nnunet_stacks(b_dir)
    m = a.merge(b, on=["study_id", "level", "stack"], suffixes=("_a", "_b"))
    ok = m[(m.status_a == "ok") & (m.status_b == "ok")].copy()
    d = np.sqrt(sum((ok[f"centre_{x}_mm_a"] - ok[f"centre_{x}_mm_b"]) ** 2 for x in "xyz"))
    out = dict(stacks_compared=len(ok), status_differs=int((m.status_a.astype(str) != m.status_b.astype(str)).sum()),
               max_shift_mm=float(d.max()) if len(d) else 0.0,
               n_shift_gt_0001=int((d > CENTRE_TOL_MM).sum()),
               median_shift_mm=float(d.median()) if len(d) else 0.0,
               p99_shift_mm=float(d.quantile(.99)) if len(d) else 0.0,
               series_differs=int((ok.series_id_a.astype(str) != ok.series_id_b.astype(str)).sum()),
               slices_differ=int((ok.slice_indices_a.astype(str) != ok.slice_indices_b.astype(str)).sum()))
    bad = 0
    for s, g in ok.groupby("study_id"):
        za, zb = np.load(a_dir / "stacks" / f"{s}.npz"), np.load(b_dir / "stacks" / f"{s}.npz")
        for ka, kb in zip(g.crop_key_a, g.crop_key_b):
            if ka not in za or kb not in zb or not np.array_equal(za[ka], zb[kb]):
                bad += 1
    out["n_pixels_differ"] = bad
    runs = models if models is not None else [f"nnunet_dwce_s{seed}" for seed in SEEDS]
    probs = {}
    for r in runs:
        j = keys.merge(load_probs(a_preds, r), on=["study_id", "output"], how="left") \
                .merge(load_probs(b_preds, r), on=["study_id", "output"], how="left", suffixes=("_a", "_b"))
        pa, pb = j[[f"{c}_a" for c in COLS]].to_numpy(float), j[[f"{c}_b" for c in COLS]].to_numpy(float)
        if np.isnan(pa).any() or np.isnan(pb).any():
            raise ValueError(f"{r}: outputs missing in one run")
        probs[r] = (pa, pb)
    if ensembles:
        from pahs_lumbarai.calibration import scale_probs
        for e, members in ensembles.items():
            probs[e] = tuple(np.mean([scale_probs(probs[r][i], T) for r, T in members], axis=0) for i in (0, 1))
    for lab, r in zip(grade_labels(models, ensembles), [*runs, *(ensembles or {})]):
        pa, pb = probs[r]
        out[f"grade_changes_{lab}"] = int((pa.argmax(1) != pb.argmax(1)).sum())
        out[f"max_prob_diff_{lab}"] = float(np.abs(pa - pb).max())
    return out


GEOMETRY_MEASURES = ["max_shift_mm", "n_shift_gt_0001", "n_pixels_differ"]
RULE_MEASURES = GEOMETRY_MEASURES + [f"grade_changes_s{s}" for s in SEEDS]


def o7_models(freeze_path) -> tuple[list, dict]:
    """The six runs and E2 / E3 (members with their frozen T) of data/objective7/freeze.json."""
    import json
    fz = json.loads(Path(freeze_path).read_text())
    T = {n: float(m["T"]) for n, m in fz["models"].items()}
    models = list(fz["models"])
    ens = {e: [(n, T[n]) for n in fz["ensembles"][e]["members"]] for e in ("E2", "E3")}
    return models, ens


def rule_d(runs: dict, reference: tuple, test_preds: Path, models=None, ensembles=None) -> tuple[pd.DataFrame, bool]:
    """runs: name -> (bundles, preds). Returns the table of every pair and whether rule (d) passes."""
    measures = GEOMETRY_MEASURES + [f"grade_changes_{x}" for x in grade_labels(models, ensembles)]
    keys = load_probs(test_preds, (models or [f"nnunet_dwce_s{SEEDS[0]}"])[0])[["study_id", "output"]]
    names = list(runs)
    rows = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            r = pair_measures(Path(runs[x][0]), Path(runs[y][0]), Path(runs[x][1]), Path(runs[y][1]), keys,
                              models, ensembles)
            rows.append(dict(pair=f"{x}-{y}", **r))
    t = pd.DataFrame(rows).set_index("pair")
    ref = t.loc["-".join(reference)] if "-".join(reference) in t.index else t.loc["-".join(reference[::-1])]
    t["role"] = ["reference" if p in ("-".join(reference), "-".join(reference[::-1]))
                 else "hidden vs frozen" if any(n.startswith("H") for n in p.split("-")) else "other" for p in t.index]
    hid = t[t.role == "hidden vs frozen"]
    for mname in measures:
        t[f"{mname}_ok"] = t[mname] <= MARGIN * ref[mname]
    passed = len(hid) > 0 and bool(t.loc[hid.index, [f"{m}_ok" for m in measures]].all().all())
    t.attrs["measures"] = measures
    return t, passed


def stage2_exact(res: Path, b4_preds: Path, vit_preds: Path, o7_freeze: Path) -> list:
    """Rule (a), Objective 7: see the module docstring. Difference 0 everywhere; no tolerance."""
    import json

    from pahs_lumbarai.calibration import scale_probs
    from pahs_lumbarai.config import file_sha256
    fz = json.loads(o7_freeze.read_text())
    key = ["study_id", "output"]
    checks, ref_scaled = [], {}

    def diff(a, b):
        j = a.merge(b, on=key, how="left", suffixes=("_r", "_h"))
        ph = j[[f"{c}_h" for c in COLS]].to_numpy(float)
        pr = j[[f"{c}_r" for c in COLS]].to_numpy(float)
        miss = int(np.isnan(ph).any(axis=1).sum())
        d = float(np.nanmax(np.abs(pr - ph))) if len(j) else np.nan
        return miss, d, int((pr.argmax(1) != np.nan_to_num(ph).argmax(1)).sum()), j

    for n, m in fz["models"].items():
        folder = vit_preds if m["arch"] == "vit" else b4_preds
        f = next((folder / n / x for x in ("predictions.csv", "val_predictions.csv") if (folder / n / x).is_file()), None)
        ok_hash = f is not None and file_sha256(f) == m["val_predictions_sha256"]
        checks.append((f"{n}: reference file is the frozen one", ok_hash, str(f)))
        if not ok_hash:
            continue
        ref = load_probs(folder, n) if f.name == "predictions.csv" else load_probs(folder, n)
        miss, d, flips, _ = diff(ref, read_csv_exact(res / f"wide_{n}.csv"))
        checks.append((f"{n}: raw probabilities identical", miss == 0 and d == 0.0 and flips == 0,
                       f"{len(ref)} outputs, {miss} missing, max difference {d:.1e}, {flips} grades changed"))
        rs = ref.copy()
        rs[COLS] = scale_probs(ref[COLS].to_numpy(float), float(m["T"]))
        ref_scaled[n] = rs
        miss, d, flips, _ = diff(rs, read_csv_exact(res / f"scaled_{n}.csv"))
        checks.append((f"{n}: temperature-scaled probabilities identical (T {float(m['T']):.4f})",
                       miss == 0 and d == 0.0 and flips == 0, f"{miss} missing, max difference {d:.1e}"))
    ens = {"e1": fz["ensembles"]["E1"]["members"], "e2": fz["ensembles"]["E2"]["members"],
           "e3": fz["ensembles"]["E3"]["members"]}
    ref_ens = {}
    for k, members in ens.items():
        if not all(n in ref_scaled for n in members):
            checks.append((f"{k.upper()}: averaged probabilities identical", False, "a member is missing"))
            continue
        base = ref_scaled[members[0]].sort_values(key).reset_index(drop=True)
        for n in members[1:]:
            if not ref_scaled[n].sort_values(key).reset_index(drop=True)[key].equals(base[key]):
                raise ValueError("reference files do not share rows")
        e = base.copy()
        e[COLS] = np.mean([ref_scaled[n].sort_values(key)[COLS].to_numpy(float) for n in members], axis=0)
        ref_ens[k] = e
        miss, d, flips, _ = diff(e, read_csv_exact(res / f"ens_{k}.csv"))
        checks.append((f"{k.upper()}: averaged probabilities identical ({len(members)} models)",
                       miss == 0 and d == 0.0 and flips == 0, f"{miss} missing, max difference {d:.1e}"))
    # submission writer: the same normalisation (hidden.to_submission) applied to the reference rows
    subs = {"s42": "nnunet_dwce_s42", "s43": "nnunet_dwce_s43", "s44": "nnunet_dwce_s44",
            "avg": "e1", "e2": "e2", "e3": "e3"}
    for k, src in subs.items():
        r = ref_scaled.get(src) if src.startswith("nnunet") else ref_ens.get(src)
        if r is None:
            continue
        sub = read_csv_exact(res / f"submission_{k}.csv")
        r = r.copy()
        r["row_id"] = r.study_id.astype(str) + "_" + r.output
        tot = r[COLS].sum(axis=1)
        r[COLS] = r[COLS].div(tot, axis=0)
        j = r.merge(sub, on="row_id", how="left", suffixes=("_r", "_h"))
        ph, pr = j[[f"{c}_h" for c in COLS]].to_numpy(float), j[[f"{c}_r" for c in COLS]].to_numpy(float)
        miss = int(np.isnan(ph).any(axis=1).sum())
        d = float(np.nanmax(np.abs(pr - ph)))
        checks.append((f"submission_{k}.csv: rows identical to the reference, normalised",
                       miss == 0 and d == 0.0, f"{len(r)} rows, {miss} missing, max difference {d:.1e}"))
    return checks


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-dir")
    a.add_argument("--partition", default="test", choices=("test", "val"))
    a.add_argument("--lumbardisc", required=True)
    a.add_argument("--dest", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--config", default="configs/phase1.yaml")
    c.add_argument("--out-dir", default=None)
    c.add_argument("--test-bundles", required=True, help="Phase 1 level_stacks_m30_test folder")
    c.add_argument("--test-predictions", required=True, help="Phase 2 final/test folder (one subfolder per run)")
    q = sub.add_parser("pairs")
    q.add_argument("--run", nargs=3, action="append", required=True, metavar=("NAME", "BUNDLES", "PREDS"))
    q.add_argument("--reference", nargs=2, required=True)
    q.add_argument("--test-predictions", required=True, help="Phase 2 final/test folder: which outputs to compare")
    q.add_argument("--out-csv", default=None)
    q.add_argument("--o7-freeze", default=None, help="Objective 7: six models plus E2 / E3")
    e = sub.add_parser("stage2-exact")
    e.add_argument("--res", required=True, help="predict_hidden.py output (final/hidden) of a --submit e3 run")
    e.add_argument("--b4-preds", required=True, help="folder with nnunet_dwce_s<seed>/val_predictions.csv")
    e.add_argument("--vit-preds", required=True, help="folder with nnunet_vit_dwce_s<seed>/predictions.csv")
    e.add_argument("--o7-freeze", default=str(ROOT / "data/objective7/freeze.json"))
    args = ap.parse_args()
    if args.cmd == "stage2-exact":
        checks = stage2_exact(Path(args.res), Path(args.b4_preds), Path(args.vit_preds), Path(args.o7_freeze))
        print("\n" + "=" * 70 + "\nRULE (a): STAGE 2 AND SUBMISSION WRITER, EXACT (validation)\n" + "=" * 70)
        for name, ok, d in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({d})")
        ok = all(c[1] for c in checks)
        print(f"\nRULE (a) {'PASSED' if ok else 'FAILED'}")
        sys.exit(0 if ok else 1)
    if args.cmd == "pairs":
        models, ens = o7_models(args.o7_freeze) if args.o7_freeze else (None, None)
        t, ok = rule_d({n: (b, p) for n, b, p in args.run}, tuple(args.reference), Path(args.test_predictions),
                       models, ens)
        pd.set_option("display.width", 250)
        print("\n" + "=" * 70 + f"\nRULE (d): hidden vs frozen <= {MARGIN} x frozen vs itself ({'-'.join(args.reference)})\n" + "=" * 70)
        print(t.drop(columns=[c for c in t.columns if c.endswith("_ok")]).T.to_string())
        for p in t[t.role == "hidden vs frozen"].index:
            for mname in t.attrs["measures"]:
                ref = t.loc[t.role == "reference", mname].iloc[0]
                print(f"  [{'PASS' if t.loc[p, mname + '_ok'] else 'FAIL'}] {p} {mname}: {t.loc[p, mname]:.4g} <= {MARGIN} x {ref:.4g}")
        if args.out_csv:
            t.to_csv(args.out_csv)
        print(f"\nRULE (d) {'PASSED' if ok else 'FAILED'}")
        sys.exit(0 if ok else 1)
    if args.cmd == "make-dir":
        n = make_dir(Path(args.lumbardisc), Path(args.dest), partition=args.partition)
        print(f"{n} {args.partition} studies linked into {args.dest}")
        return
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir or cfg["paths"]["out_dir"])
    checks = (compare_bundles(out_dir, Path(args.test_bundles), int(float(cfg["crops"]["chosen_margin_mm"])))
              + compare_predictions(out_dir, Path(args.test_predictions)))
    print("\n" + "=" * 70 + "\nHIDDEN-MODE REHEARSAL CHECKS\n" + "=" * 70)
    for name, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  ({d})")
    ok = all(c[1] for c in checks)
    print(f"\nREHEARSAL {'PASSED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
