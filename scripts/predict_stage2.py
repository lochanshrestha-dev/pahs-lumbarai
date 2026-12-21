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
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_losses import find_run  # noqa: E402
from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import EXPECTED_TEST_ANNOTATED  # noqa: E402
from pahs_lumbarai.final_eval import ARMS, load_freeze, require_signed_freeze, run_name  # noqa: E402
from pahs_lumbarai.labels import load_labels  # noqa: E402
from pahs_lumbarai.metrics import PROB_COLS, summarize, validate_long  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402
from pahs_lumbarai.stage2_data import BundleDataset, build_items, find_bundles  # noqa: E402

PROB_TOL = 1e-2
QWK_TOL = 2e-3
KEY = ["study_id", "condition_level"]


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
    args = ap.parse_args()
    test = args.partition == "test"
    if test and (args.run or args.out_sub):
        sys.exit("--run and --out-sub are for validation only")
    if test and args.arch != "b4":
        sys.exit("Objective 7: no ViT model is run on the test split (plan signed 20 Dec 2026)")
    fz = None
    if test:                                   # before anything from test is touched
        fz = load_freeze(args.freeze)
        require_signed_freeze(fz)

    import torch

    from pahs_lumbarai.stage2_model import model_from, run_label, settings
    from pahs_lumbarai.stage2_train import collate, items_to_long, predict
    cfg = load_config(args.config)
    sc = settings(cfg, args.arch)
    out_dir = Path(cfg["paths"]["out_dir"])
    roots = args.search if args.search is not None else [cfg["nnunet"].get("inputs_dir", "/kaggle/input"), out_dir]
    manifest_path = ROOT / cfg["split"]["manifest"]
    sha = file_sha256(manifest_path)
    if test and fz["split_sha256"] != sha:
        sys.exit("split manifest differs from the frozen one")
    arms = ARMS if args.arch == "b4" else ("nnunet",)
    names = [(a, run_label(a, args.loss, int(s), args.arch)) for a in arms for s in sc["seeds"]]
    if args.run:
        base = args.run.removeprefix("smoke_")
        names = [(a, args.run) for a, n in names if n == base]
        if not names:
            sys.exit(f"{args.run}: not one of this arch's runs")
    assert args.run or args.arch != "b4" or all(n == run_name(a, args.loss, int(n.rsplit("_s", 1)[1])) for a, n in names)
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
        if test and (fz["models"][n]["checkpoint_sha256"], fz["models"][n]["val_predictions_sha256"]) != (ck, vp):
            sys.exit(f"{n}: checkpoint or val_predictions.csv is not the frozen one")
        runs[n] = (h, ck, vp)
    print(f"{len(runs)} trained models found" + (", all equal to the frozen ones" if test else ""), flush=True)

    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    manifest = load_manifest(manifest_path)
    labels = load_labels(root / "train.csv")
    t7 = find_bundles(cfg, test=test)
    bundles = pd.read_csv(t7 / "bundle_manifest.csv")
    n_studies = len(studies(manifest, args.partition, allow_test=test))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks, n_rows = [], set()
    for arm, n in names:
        h, ck, vp = runs[n]
        items = build_items(bundles, labels, manifest, args.partition, arm, allow_test=test)
        dl = torch.utils.data.DataLoader(BundleDataset(items, arm, t7 / "stacks"), batch_size=64, shuffle=False,
                                         num_workers=int(sc["workers"]), collate_fn=collate)
        model = model_from(sc, args.loss, pretrained=False).to(device)
        model.load_state_dict(torch.load(h / "best.pt", map_location=device, weights_only=True))
        probs, _ = predict(model, dl, args.loss, device)
        df = validate_long(items_to_long(items, probs))
        out = out_dir / "final" / (args.out_sub or args.partition) / n
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "predictions.csv", index=False)
        n_rows.add(len(df))
        checks.append((f"{n}: {n_studies} studies, every item predicted",
                       items.study_id.nunique() == n_studies and len(probs) == len(items),
                       f"{len(items)} items, {len(df)} annotated labels"))
        if not test:
            saved = pd.read_csv(h / "val_predictions.csv")
            c = compare(df[df.study_id.isin(saved.study_id)] if args.run else df, saved)
            checks.append((f"{n}: reproduces the saved validation predictions", c["ok"], c["detail"]))
        log_run(out, cfg, seed=int(n.rsplit("_s", 1)[1]), manifest_path=manifest_path,
                extra=dict(run=n, out_sub=args.out_sub, source=arm, arch=args.arch, loss=args.loss, partition=args.partition, device=str(device),
                           checkpoint_sha256=ck, val_predictions_sha256=vp, bundles=str(t7),
                           predictions_sha256=file_sha256(out / "predictions.csv")))
        print(f"  {n}: {len(df)} labels predicted", flush=True)
    checks.append(("Same number of labels in every model", len(n_rows) == 1, str(sorted(n_rows))))
    if test:
        checks.append((f"{EXPECTED_TEST_ANNOTATED:,} annotated test labels", n_rows == {EXPECTED_TEST_ANNOTATED}, ""))
    print("\n" + "=" * 70 + f"\nTASK 6 PREDICTION CHECKS ({args.partition})\n" + "=" * 70)
    for name, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({d})" if d else ""))
    ok = all(c[1] for c in checks)
    print(f"\nPREDICTIONS {'PASSED' if ok else 'FAILED'}; in {out_dir / 'final' / (args.out_sub or args.partition)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
