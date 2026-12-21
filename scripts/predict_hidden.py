#!/usr/bin/env python3
"""Hidden-test submission (plan Amendment 1): frozen nnU-Net-arm Stage 2 models -> submission.csv.

    python scripts/predict_hidden.py --hidden DIR --submit {s42,s43,s44,avg} [--out FILE]

Runs after segment_lumbardisc.py, make_seg_crops.py and make_level_stacks.py with
--hidden DIR. For every study in DIR/test_images: the three nnU-Net-arm dwce models
(best.pt, float32, no augmentation, the Task 3 code), each with its frozen temperature
from freeze.json, give probabilities for all 25 outputs. A study x output with no
prediction gets the frozen training-set class frequencies
(data/final_eval/hidden_fallback_priors.json).

Writes, in out_dir/final/hidden/:
  wide_<run>.csv          raw probabilities, one row per study x output
  submission_s42.csv ...  temperature-scaled, Kaggle format (S1-S3)
  submission_avg.csv      the three temperature-scaled models averaged (S4, exploratory)
  run_info.json
and copies the one named by --submit to --out (default /kaggle/working/submission.csv).

Stops before any prediction unless: freeze.json is signed; every checkpoint has its
frozen SHA-256; the temperature file is the frozen one and agrees with freeze.json.
No label is read anywhere. No metric is computed.

--submit e2 | e3 (Objective 7, hidden-test plan Amendment 2): the three ViT seeds
(nnunet_vit_dwce_s<seed>) are run as well, each with its frozen T from
stage2_vit_temperatures.json. E2 = the three ViT seeds, E3 = all six, temperature-scaled
probabilities averaged with equal weights. Before any prediction it also stops unless
data/objective7/freeze.json has the SHA-256 the PI signed, both temperature files have
the hashes recorded there, and all six checkpoints and T are the ones it froze. Also
written: scaled_<run>.csv (temperature-scaled, before the submission writer) and
ens_e1.csv / ens_e2.csv / ens_e3.csv (the averages), for the rehearsal's rule (a), and
submission_e2.csv / submission_e3.csv. The B4 choices (s42 ... avg) are unchanged.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

from compare_losses import find_run  # noqa: E402
from pahs_lumbarai import hidden as H  # noqa: E402
from pahs_lumbarai.config import file_sha256, load_config, log_run  # noqa: E402
from pahs_lumbarai.final_eval import load_freeze, require_signed_freeze, run_name  # noqa: E402
from pahs_lumbarai.stage2_data import BundleDataset  # noqa: E402

ARM = "nnunet"
TEMPERATURES_SHA256 = "e68166d85feee09a39137d25ccc2b9cf65b87802c4b75abf83a6aac172918472"
PRIORS = ROOT / "data/final_eval/hidden_fallback_priors.json"
CHOICES = ("s42", "s43", "s44", "avg")
O7_CHOICES = ("e2", "e3")
O7_FREEZE_SHA256 = "2b5e075893d251a55634056869bd761234fe31253519bed5f58b07e8deaf6f47"   # signed by the PI, 21 Dec 2026


def objective7_checks(path, roots, b4_names, vit_names) -> dict:
    """Objective 7 frozen parts; exits on any mismatch. Returns {run: T} for all six."""
    from pahs_lumbarai.config import file_sha256 as sha
    if sha(path) != O7_FREEZE_SHA256:
        sys.exit(f"{path} is not the signed Objective 7 freeze file")
    fz = json.loads(Path(path).read_text())
    if not (isinstance(fz.get("signed_off"), dict) and fz["signed_off"].get("by")):
        sys.exit("Objective 7 freeze file is not signed off")
    temps = {}
    for rel, h in fz["temperature_files"].items():
        if sha(ROOT / rel) != h:
            sys.exit(f"{rel} is not the frozen temperature file")
        temps[rel] = json.loads((ROOT / rel).read_text())["models"]
    out = {}
    for n in [*b4_names, *vit_names]:
        m = fz["models"].get(n)
        if m is None:
            sys.exit(f"{n}: not in the Objective 7 freeze file")
        h, _ = find_run(roots, n)
        if h is None or not (h / "best.pt").is_file():
            sys.exit(f"{n}: run folder with best.pt not found")
        if sha(h / "best.pt") != m["checkpoint_sha256"]:
            sys.exit(f"{n}: checkpoint is not the frozen one (Objective 7)")
        if temps[m["temperatures"]][n]["T"] != m["T"]:
            sys.exit(f"{n}: the Objective 7 freeze file and the temperature file disagree on T")
        out[n] = (h, m["checkpoint_sha256"], float(m["T"]))
    if set(fz["ensembles"]["E2"]["members"]) != set(vit_names) or \
            set(fz["ensembles"]["E3"]["members"]) != set(b4_names) | set(vit_names):
        sys.exit("ensemble members differ from the Objective 7 freeze file")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--hidden", required=True, metavar="DIR")
    ap.add_argument("--submit", required=True, choices=CHOICES + O7_CHOICES)
    ap.add_argument("--o7-freeze", default=str(ROOT / "data/objective7/freeze.json"))
    ap.add_argument("--out", default="/kaggle/working/submission.csv")
    ap.add_argument("--freeze", default=str(ROOT / "data/final_eval/freeze.json"))
    ap.add_argument("--temperatures", default=str(ROOT / "data/calibration/stage2_temperatures.json"))
    ap.add_argument("--search", nargs="*", default=None, help="folders holding stage2/<run> (default /kaggle/input)")
    ap.add_argument("--loss", default="dwce")
    args = ap.parse_args()

    # ---- frozen parts, before anything is predicted ----
    fz = load_freeze(args.freeze)
    require_signed_freeze(fz)
    if file_sha256(args.temperatures) != TEMPERATURES_SHA256:
        sys.exit("temperature file is not the frozen one")
    temps = json.loads(Path(args.temperatures).read_text())["models"]
    priors = json.loads(PRIORS.read_text())["priors"]

    import torch

    from pahs_lumbarai.stage2_model import Stage2Net
    from pahs_lumbarai.stage2_train import collate, predict
    cfg = load_config(args.config)
    sc = cfg["stage2"]
    out_dir = Path(cfg["paths"]["out_dir"])
    roots = args.search if args.search is not None else [cfg["nnunet"].get("inputs_dir", "/kaggle/input"), out_dir]
    names = [run_name(ARM, args.loss, int(s)) for s in sc["seeds"]]
    runs = {}
    for n in names:
        h, _ = find_run(roots, n)
        if h is None or not (h / "best.pt").is_file():
            sys.exit(f"{n}: run folder with best.pt not found")
        ck = file_sha256(h / "best.pt")
        if ck != fz["models"][n]["checkpoint_sha256"]:
            sys.exit(f"{n}: checkpoint is not the frozen one")
        T = float(fz["models"][n]["T"])
        if abs(T - float(temps[n]["T"])) > 1e-9:
            sys.exit(f"{n}: freeze.json and the temperature file disagree on T")
        runs[n] = (h, ck, T)
    o7 = args.submit in O7_CHOICES
    vit_names = []
    if o7:
        from pahs_lumbarai.stage2_model import run_label
        vit_names = [run_label(ARM, args.loss, int(s), "vit") for s in sc["seeds"]]
        o7_runs = objective7_checks(args.o7_freeze, roots, names, vit_names)
        for n in names:
            if o7_runs[n][1:] != runs[n][1:]:
                sys.exit(f"{n}: Phase 2 and Objective 7 freeze files disagree")
        runs.update({n: o7_runs[n] for n in vit_names})
    print(f"{len(runs)} frozen models, checkpoints and temperatures checked", flush=True)

    _, _, ids = H.hidden_source(args.hidden)
    margin = int(float(cfg["crops"]["chosen_margin_mm"]))
    t7 = out_dir / f"level_stacks_m{margin}{H.HIDDEN_SUFFIX}"
    if not (t7 / "bundle_manifest.csv").is_file():
        sys.exit(f"{t7}: run make_level_stacks.py --hidden first")
    bundles = pd.read_csv(t7 / "bundle_manifest.csv")
    items = H.unlabelled_items(bundles, ids, ARM)
    print(f"{len(ids)} studies, {len(items)} study x level items", flush=True)

    res = out_dir / "final" / "hidden"
    res.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaled, info, scaled_by = [], {}, {}
    for n in [*names, *vit_names]:
        h, ck, T = runs[n]
        dl = torch.utils.data.DataLoader(BundleDataset(items, ARM, t7 / "stacks"), batch_size=64, shuffle=False,
                                         num_workers=int(sc["workers"]), collate_fn=collate)
        if n in vit_names:
            from pahs_lumbarai.stage2_model import model_from, settings
            model = model_from(settings(cfg, "vit"), args.loss, pretrained=False).to(device)
        else:
            model = Stage2Net(args.loss, backbone=sc["backbone"], pretrained=False, level_dim=int(sc["level_dim"]),
                              hidden=int(sc["hidden"]), drop=float(sc["dropout"])).to(device)
        model.load_state_dict(torch.load(h / "best.pt", map_location=device, weights_only=True))
        probs, _ = predict(model, dl, args.loss, device)
        wide = H.items_to_wide(items, probs)
        wide.to_csv(res / f"wide_{n}.csv", index=False)
        sw = H.scale_wide(wide, T)
        scaled_by[n] = sw
        if o7:
            sw.to_csv(res / f"scaled_{n}.csv", index=False)
        if n in vit_names:
            info[n] = dict(run=n, checkpoint_sha256=ck, T=T)
            print(f"  {n}: T {T:.4f}", flush=True)
            continue
        scaled.append(sw)
        sub, filled = H.to_submission(sw, ids, priors)
        seed = n.rsplit("_", 1)[1]
        sub.sort_values("row_id").to_csv(res / f"submission_{seed}.csv", index=False)
        info[seed] = dict(run=n, checkpoint_sha256=ck, T=T, filled_with_priors=len(filled))
        print(f"  {n}: T {T:.4f}, {len(sub)} rows, {len(filled)} filled with priors", flush=True)
    sub, filled = H.to_submission(H.average_wide(scaled), ids, priors)
    sub.sort_values("row_id").to_csv(res / "submission_avg.csv", index=False)
    info["avg"] = dict(runs=names, filled_with_priors=len(filled))
    written = list(CHOICES)
    if o7:
        ens = {"e1": names, "e2": vit_names, "e3": [*names, *vit_names]}
        for k, members in ens.items():
            avg = H.average_wide([scaled_by[n] for n in members])
            avg.to_csv(res / f"ens_{k}.csv", index=False)
            if k in O7_CHOICES:
                sub, filled = H.to_submission(avg, ids, priors)
                sub.sort_values("row_id").to_csv(res / f"submission_{k}.csv", index=False)
                info[k] = dict(runs=members, filled_with_priors=len(filled))
                written.append(k)

    problems = {k: H.check_submission(pd.read_csv(res / f"submission_{k}.csv"), ids) for k in written}
    print("\n" + "=" * 70 + "\nHIDDEN SUBMISSION CHECKS\n" + "=" * 70)
    for k, p in problems.items():
        print(f"  [{'PASS' if not p else 'FAIL'}] submission_{k}.csv valid" + (f"  ({'; '.join(p)})" if p else ""))
    ok = not any(problems.values())
    if ok:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(res / f"submission_{args.submit}.csv", args.out)
    log_run(res, cfg, seed=None, manifest_path=None,
            extra=dict(hidden=args.hidden, n_studies=len(ids), submitted=args.submit if ok else None,
                       submission_sha256={k: file_sha256(res / f"submission_{k}.csv") for k in written},
                       objective7_freeze_sha256=O7_FREEZE_SHA256 if o7 else None,
                       models=info, priors_sha256=file_sha256(PRIORS),
                       temperatures_sha256=TEMPERATURES_SHA256))
    print(f"\nSUBMISSION {'WRITTEN' if ok else 'NOT WRITTEN'}: {args.submit} -> {args.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
