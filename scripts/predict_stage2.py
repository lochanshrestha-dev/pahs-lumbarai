#!/usr/bin/env python3
"""Phase 2 Task 6: predictions of the frozen Stage 2 models on one partition (GPU or CPU).

    python scripts/predict_stage2.py --partition val      # rehearsal
    python scripts/predict_stage2.py --partition test     # once, after the PI's sign-off

Runs best.pt of the six dwce models (two arms x three seeds) with the Task 3 code
(float32, no augmentation) and writes, in out_dir/final/<partition>/<run>/:
  predictions.csv   long format (metrics.py), raw probabilities
  run_info.json     checkpoint SHA-256, config, commit, split hash

val: every model must reproduce its saved val_predictions.csv (same rows and labels,
probabilities within PROB_TOL, macro QWK within QWK_TOL). This is the rehearsal.

test: refused unless data/final_eval/freeze.json is signed off by the PI, and each
checkpoint and val_predictions.csv has the SHA-256 recorded there. No metric is
computed or printed, only counts; scripts/eval_final.py does the scoring.

--arch vit (Objective 7): the three ViT seeds of the nnU-Net arm, validation only.
The test split stays closed to them (plan signed 20 Dec 2026): --partition test with
--arch vit stops before anything is read.

--run NAME (validation only, Objective 7 Task 2, PI 21 Dec 2026): predict one named run,
smoke runs included, and compare it with its saved val_predictions.csv on the rows that
file holds (a smoke run validated on 20 studies). --out-sub puts the output in
out_dir/final/<out-sub>/<run>/ so that two passes can be compared with
scripts/compare_predictions.py (ViT inference determinism check before Task 3).

--inputs own|other (validation only, the six frozen models; docs/crossed_input_analysis_plan.md,
signed 25 Dec 2026): choose the input crops separately from the model.
  own    Task 2: each model on the crops it was trained on (combinations A and B). It must
         reproduce its saved predictions. Writes rehearsal.json.
  other  Task 3: each model on the other pathway's crops (C and D). Needs --rehearsal, the
         rehearsal.json of a passed Task 2 with the same commit, environment and bundles.
         Prints counts and checks only: no score, and no comparison with saved predictions.
Both stop before predicting if a checkpoint or saved prediction file is not the one in
freeze.json, or if the environment is not that of the cropping runs. Output:
out_dir/final/crossed/<run>__on_<input crops>/. Without --inputs nothing changes.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_losses import find_run  # noqa: E402
from cropping_train import differences, environment, prediction_problems  # noqa: E402
from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import file_sha256, git_state, load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import EXPECTED_TEST_ANNOTATED  # noqa: E402
from pahs_lumbarai.final_eval import ARMS, load_freeze, require_signed_freeze, run_name  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.metrics import PROB_COLS, summarize, validate_long  # noqa: E402
from pahs_lumbarai.slices import STACKS, stack_key  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402
from pahs_lumbarai.stage2_data import BundleDataset, build_items, find_bundles  # noqa: E402

PROB_TOL = 1e-2
QWK_TOL = 2e-3
KEY = ["study_id", "condition_level"]
SAME = ("image", "gpu", "torch", "cuda", "timm", "numpy")      # Task 3 against Task 2


def not_frozen(fz: dict, name: str, ck: str, vp: str) -> bool:
    m = fz["models"].get(name, {})
    return (m.get("checkpoint_sha256"), m.get("val_predictions_sha256")) != (ck, vp)


def rehearsal_problems(old: dict, now: dict) -> list:
    """Task 3 may run only after a passed Task 2, in the same setup."""
    bad = [] if old.get("passed") is True and old.get("inputs") == "own" else ["Task 2 did not pass"]
    bad += [f"{k} differs from Task 2" for k in ("commit", "bundle_manifest_sha256", "split_sha256")
            if not now.get(k) or old.get(k) != now[k]]
    a, b = old.get("environment", {}), now["environment"]
    return bad + [f"{k} differs from Task 2" for k in SAME if not b.get(k) or a.get(k) != b[k]]


def wrong_crops(items: pd.DataFrame, source: str) -> int:
    """Crop keys that are not of this pathway."""
    return sum(k != stack_key(r["level"], s, source) for r in items.to_dict("records") for s in STACKS
               if isinstance(k := r[f"key_{s}"], str))


def compare(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Rehearsal: fresh predictions against the saved ones."""
    a, b = (d.sort_values(KEY).reset_index(drop=True) for d in (new, old))
    same = len(a) == len(b) and a[KEY].equals(b[KEY]) and bool((a.true_label.values == b.true_label.values).all())
    if not same:
        return dict(ok=False, detail="different rows or labels")
    d = float(np.abs(a[PROB_COLS].to_numpy() - b[PROB_COLS].to_numpy()).max())
    n = int((a.pred_label.values != b.pred_label.values).sum())
    dq = abs(summarize(a)[1]["macro_qwk"] - summarize(b)[1]["macro_qwk"])
    return dict(ok=bool(d <= PROB_TOL and dq <= QWK_TOL),
                detail=f"max probability difference {d:.1e}, {n} grades changed, macro QWK difference {dq:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--partition", required=True, choices=("val", "test"))
    ap.add_argument("--loss", default="dwce")
    ap.add_argument("--freeze", default=str(ROOT / "data/final_eval/freeze.json"))
    ap.add_argument("--search", nargs="*", default=None, help="folders holding stage2/<run> (default /kaggle/input)")
    ap.add_argument("--arch", default="b4", choices=("b4", "vit"))
    ap.add_argument("--run", default=None, help="only this run (validation only; smoke runs allowed)")
    ap.add_argument("--out-sub", default=None, help="write to out_dir/final/<out-sub>/ instead of <partition>/")
    ap.add_argument("--inputs", default=None, choices=("own", "other"),
                    help="crossed-input analysis: input crops of the model's own or the other pathway")
    ap.add_argument("--rehearsal", default=None, help="rehearsal.json of Task 2 (with --inputs other)")
    args = ap.parse_args()
    test = args.partition == "test"
    if args.inputs and (test or args.arch != "b4" or args.run or args.out_sub or args.loss != "dwce"):
        sys.exit("--inputs is for the six frozen models on validation only")
    if (args.inputs == "other") != bool(args.rehearsal):
        sys.exit("--inputs other needs --rehearsal (and only it takes one)")
    if test and (args.run or args.out_sub):
        sys.exit("--run and --out-sub are for validation only")
    if test and args.arch != "b4":
        sys.exit("Objective 7: no ViT model is run on the test split (plan signed 20 Dec 2026)")
    fz = None
    if test:                                   # before anything from test is touched
        fz = load_freeze(args.freeze)
        require_signed_freeze(fz)
    env = None
    if args.inputs:
        fz = load_freeze(args.freeze)
        env = environment()
        if bad := differences(env):
            sys.exit("STOPPED before predicting, another environment: " + "; ".join(bad))

    import torch

    from pahs_lumbarai.stage2_model import model_from, run_label, settings
    from pahs_lumbarai.stage2_train import collate, items_to_long, predict
    cfg = load_config(args.config)
    sc = settings(cfg, args.arch)
    out_dir = Path(cfg["paths"]["out_dir"])
    roots = args.search if args.search is not None else [cfg["nnunet"].get("inputs_dir", "/kaggle/input"), out_dir]
    manifest_path = ROOT / cfg["split"]["manifest"]
    sha = file_sha256(manifest_path)
    if fz and fz["split_sha256"] != sha:
        sys.exit("split manifest differs from the frozen one")
    arms = ARMS if args.arch == "b4" else ("nnunet",)
    names = [(a, run_label(a, args.loss, int(s), args.arch)) for a in arms for s in sc["seeds"]]
    if args.run:
        base = args.run.removeprefix("smoke_")
        names = [(a, args.run) for a, n in names if n == base]
        if not names:
            sys.exit(f"{args.run}: not one of this arch's runs")
    assert args.run or args.arch != "b4" or all(n == run_name(a, args.loss, int(n.rsplit("_s", 1)[1])) for a, n in names)
    if args.inputs and {n for _, n in names} != set(fz["models"]):
        sys.exit("the models are not the six in freeze.json")
    runs = {}
    for _, n in names:
        h, info = find_run(roots, n)
        if h is None or not (h / "best.pt").is_file():
            sys.exit(f"{n}: run folder with best.pt not found")
        if info.get("manifest_sha256") != sha:
            sys.exit(f"{n}: trained on another split")
        if not args.run and (not info.get("finished") or info.get("smoke")):
            sys.exit(f"{n}: unfinished or smoke")
        ck, vp = file_sha256(h / "best.pt"), file_sha256(h / "val_predictions.csv")
        if fz and not_frozen(fz, n, ck, vp):
            sys.exit(f"{n}: checkpoint or val_predictions.csv is not the frozen one")
        runs[n] = (h, ck, vp)
    print(f"{len(runs)} trained models found" + (", all equal to the frozen ones" if fz else ""), flush=True)

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    manifest = load_manifest(manifest_path)
    labels = load_labels(root / "train.csv")
    t7 = find_bundles(cfg, test=test)
    bundles = pd.read_csv(t7 / "bundle_manifest.csv")
    setup = None
    if args.inputs:
        setup = dict(inputs=args.inputs, commit=git_state()["commit"], environment=env, split_sha256=sha,
                     bundle_manifest_sha256=file_sha256(t7 / "bundle_manifest.csv"))
        if args.inputs == "other":
            if bad := rehearsal_problems(json.loads(Path(args.rehearsal).read_text()), setup):
                sys.exit("STOPPED before predicting: " + "; ".join(bad))
    n_studies = len(studies(manifest, args.partition, allow_test=test))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks, n_rows = [], set()
    for arm, n in names:
        h, ck, vp = runs[n]
        crops = next(a for a in ARMS if a != arm) if args.inputs == "other" else arm
        items = build_items(bundles, labels, manifest, args.partition, crops, allow_test=test)
        dl = torch.utils.data.DataLoader(BundleDataset(items, crops, t7 / "stacks"), batch_size=64, shuffle=False,
                                         num_workers=int(sc["workers"]), collate_fn=collate)
        model = model_from(sc, args.loss, pretrained=False).to(device)
        model.load_state_dict(torch.load(h / "best.pt", map_location=device, weights_only=True))
        probs, _ = predict(model, dl, args.loss, device)
        df = validate_long(items_to_long(items, probs))
        out = out_dir / "final" / (args.out_sub or args.partition) / n
        if args.inputs:
            out = out_dir / "final" / "crossed" / f"{n}__on_{crops}"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "predictions.csv", index=False)
        n_rows.add(len(df))
        checks.append((f"{n}: {n_studies} studies, every item predicted",
                       items.study_id.nunique() == n_studies and len(probs) == len(items),
                       f"{len(items)} items, {len(df)} annotated labels"))
        if args.inputs:
            bad = prediction_problems(df, items)
            checks.append((f"{n}: every annotated validation label once, no missing values", not bad, "; ".join(bad)))
            w = wrong_crops(items, crops)
            have = ", ".join(f"{s} {int(items[f'key_{s}'].notna().sum())}" for s in STACKS)
            checks.append((f"{n}: trained on {arm} crops, input crops are {crops}", w == 0,
                           f"{w} crop keys of another pathway; stacks: {have}"))
        if not test and args.inputs != "other":
            saved = pd.read_csv(h / "val_predictions.csv")
            c = compare(df[df.study_id.isin(saved.study_id)] if args.run else df, saved)
            checks.append((f"{n}: reproduces the saved validation predictions", c["ok"], c["detail"]))
        log_run(out, cfg, seed=int(n.rsplit("_s", 1)[1]), manifest_path=manifest_path,
                extra=dict(run=n, out_sub=args.out_sub, source=arm, arch=args.arch, loss=args.loss, partition=args.partition, device=str(device),
                           checkpoint_sha256=ck, val_predictions_sha256=vp, bundles=str(t7),
                           predictions_sha256=file_sha256(out / "predictions.csv"),
                           **(dict(model_crops=arm, input_crops=crops, crossed=setup) if args.inputs else {})))
        if args.inputs:
            print(f"  {n} on {crops}: predictions.csv SHA-256 {file_sha256(out / 'predictions.csv')}")
        print(f"  {n}: {len(df)} labels predicted", flush=True)
    checks.append(("Same number of labels in every model", len(n_rows) == 1, str(sorted(n_rows))))
    if test:
        checks.append((f"{EXPECTED_TEST_ANNOTATED:,} annotated test labels", n_rows == {EXPECTED_TEST_ANNOTATED}, ""))
    print("\n" + "=" * 70 + f"\nTASK 6 PREDICTION CHECKS ({args.partition})\n" + "=" * 70)
    for name, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""))
    ok = all(c[1] for c in checks)
    sub = "crossed" if args.inputs else args.out_sub or args.partition
    if args.inputs == "own":
        (out_dir / "final/crossed/rehearsal.json").write_text(json.dumps(dict(setup, passed=ok, checks=checks), indent=2))
    print(f"\nPREDICTIONS {'PASSED' if ok else 'FAILED'}; in {out_dir / 'final' / sub}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
