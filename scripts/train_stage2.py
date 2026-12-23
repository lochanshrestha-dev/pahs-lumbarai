#!/usr/bin/env python3
"""Phase 2: train one Stage 2 run (one loss, one seed, one pathway) on one GPU.

    python scripts/train_stage2.py --loss dwce --seed 42 --source coords
    python scripts/train_stage2.py --smoke --loss dwce --seed 42     # Task 3 check
    python scripts/train_stage2.py --arch vit --loss dwce --seed 42 --source nnunet   # Objective 7

--arch vit (Objective 7, plan signed 20 Dec 2026): ViT encoders from the stage2_vit
config block (backbone, input_size, lr); every other setting from stage2, unchanged.
The peak lr must equal MAE's linear-scaling rule at the batch size (5e-4 x batch / 256),
or the run stops. Run folders are <source>_vit_<loss>_s<seed>; b4 keeps the Phase 2 names.

Inputs: LumbarDISC (train.csv) and the Task 7 bundles (level_stacks_m30). Train
and validation only: the test partition is never read here.

Each run writes out_dir/stage2/<source>_<loss>_s<seed>/:
  history.csv            per epoch: train loss, validation macro QWK, Severe AUC,
                         L4-L5 canal FPR, RSNA score, rank violations, seconds
  best.pt                model weights at the best validation macro QWK
  last.pt                full state for resuming in a later Kaggle session
  val_predictions.csv    long format (metrics.py) at the best epoch
  run_info.json          config, seed, commit, split-manifest hash, result

Resume: if last.pt exists in the run folder, or in an attached earlier session's
output, training continues from it.

--smoke (Task 3 check): 50 train / 20 val studies, 2 epochs; first runs 10 training
steps twice from the same seed and compares the losses.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import EXPECTED_CLASS_WEIGHTS  # noqa: E402
from pahs_lumbarai.labels import class_weights, load_labels  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402
from pahs_lumbarai.stage2_data import CROPPING_SOURCES, BundleDataset, build_items, find_bundles  # noqa: E402
from pahs_lumbarai.stage2_losses import LOSSES  # noqa: E402


def seed_all(seed: int):
    import random

    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build(sc, loss, seed, train_items, val_items, source, stacks, device, epochs):
    import torch

    from pahs_lumbarai.stage2_model import model_from
    from pahs_lumbarai.stage2_train import collate, lr_lambda
    seed_all(seed)
    model = model_from(sc, loss).to(device)
    g = torch.Generator().manual_seed(seed)
    w = int(sc["workers"])
    tl = torch.utils.data.DataLoader(BundleDataset(train_items, source, stacks), batch_size=int(sc["batch_size"]),
                                     shuffle=True, drop_last=True, num_workers=w, collate_fn=collate,
                                     generator=g, pin_memory=device.type == "cuda",
                                     persistent_workers=w > 0)
    vl = torch.utils.data.DataLoader(BundleDataset(val_items, source, stacks), batch_size=64, shuffle=False,
                                     num_workers=w, collate_fn=collate, pin_memory=device.type == "cuda",
                                     persistent_workers=w > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=float(sc["lr"]), weight_decay=float(sc["weight_decay"]))
    steps = len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(int(sc["warmup_epochs"]) * steps, epochs * steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    return model, tl, vl, opt, sched, scaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--loss", required=True, choices=LOSSES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--source", default="coords", choices=("coords", "nnunet", *CROPPING_SOURCES))
    ap.add_argument("--arch", default="b4", choices=("b4", "vit"), help="vit: Objective 7 (stage2_vit block)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--hours", type=float, default=11.0, help="stop starting epochs after this")
    args = ap.parse_args()
    import torch

    from pahs_lumbarai.stage2_train import EarlyStop, evaluate, gpu_augment, predict, timer, train_steps
    clock = timer()
    cfg = load_config(args.config)
    from pahs_lumbarai.stage2_model import check_vit_lr, run_label, settings
    sc = settings(cfg, args.arch)
    if args.arch == "vit":
        try:
            check_vit_lr(sc)
        except ValueError as e:
            sys.exit(str(e))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    manifest_path = ROOT / cfg["split"]["manifest"]
    manifest = load_manifest(manifest_path)
    labels = load_labels(root / "train.csv")
    t7 = find_bundles(cfg, source=args.source)
    bundles = pd.read_csv(t7 / "bundle_manifest.csv")
    tr = build_items(bundles, labels, manifest, "train", args.source, drop_unlabelled=True)
    va = build_items(bundles, labels, manifest, "val", args.source)
    tr_ids = studies(manifest, "train")
    cw_np = class_weights(labels[labels.study_id.isin(tr_ids)])
    if not np.allclose(cw_np, EXPECTED_CLASS_WEIGHTS, atol=0.01):
        sys.exit(f"class weights {cw_np} differ from {EXPECTED_CLASS_WEIGHTS}")
    epochs = int(sc["max_epochs"])
    name = run_label(args.source, args.loss, args.seed, args.arch)
    n_full = (len(tr), len(va))
    if args.smoke:
        keep_tr = sorted(tr.study_id.unique())[:50]
        keep_va = sorted(va.study_id.unique())[:20]
        tr, va = tr[tr.study_id.isin(keep_tr)], va[va.study_id.isin(keep_va)]
        epochs, name = 2, f"smoke_{name}"
    out = Path(cfg["paths"]["out_dir"]) / "stage2" / name
    out.mkdir(parents=True, exist_ok=True)
    cw = torch.tensor(cw_np, dtype=torch.float32, device=device)
    print(f"{name}: {device} {torch.cuda.get_device_name(device) if device.type == 'cuda' else ''}; "
          f"train {len(tr)} items, val {len(va)} items; class weights {np.round(cw_np, 3)}", flush=True)

    checks, timing = [], {}
    if args.smoke:                                  # same seed twice -> same losses
        runs = []
        for _ in range(2):
            model, tl, vl, opt, sched, scaler = build(sc, args.loss, args.seed, tr, va, args.source,
                                                      t7 / "stacks", device, epochs)
            g = torch.Generator(device=device).manual_seed(args.seed)
            runs.append(train_steps(model, tl, args.loss, cw, opt, sched, scaler, device, g, max_steps=10)[1])
        a, b = np.array(runs[0]), np.array(runs[1])
        same = len(a) == len(b) > 0 and np.allclose(a, b, rtol=1e-3, atol=1e-4)
        checks.append((f"Same seed, same first {len(a)} training losses (rel. tol 1e-3)", same,
                       f"max abs diff {np.abs(a - b).max():.2e}"))
        print(f"  repeat check: {np.round(a, 4)} vs {np.round(b, 4)}", flush=True)

    model, tl, vl, opt, sched, scaler = build(sc, args.loss, args.seed, tr, va, args.source,
                                              t7 / "stacks", device, epochs)
    stop = EarlyStop(int(sc["patience"]))
    hist, start = [], 0
    last = out / "last.pt"
    if not last.is_file():                          # an earlier session's output attached?
        from pahs_lumbarai.nnunet import run
        prev = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")),
                                        f"stage2/{name}") if (h / "last.pt").is_file()]
        if prev:
            for f in prev[0].iterdir():
                if f.is_file():
                    shutil.copyfile(f, out / f.name)
            print(f"  resuming from {prev[0]}", flush=True)
    if last.is_file():
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        stop.load(st["stop"])
        start, hist = st["epoch"] + 1, st["history"]
        print(f"  resumed at epoch {start}, best QWK {stop.best:.4f} (epoch {stop.best_epoch})", flush=True)

    for ep in range(start, epochs):
        if stop.stop:
            break
        if clock() / 3600 > args.hours:
            print(f"  time budget reached before epoch {ep}; resume in the next session", flush=True)
            break
        t_ep = timer()
        g = torch.Generator(device=device).manual_seed(args.seed * 1000 + ep)
        tl.generator.manual_seed(args.seed * 1000 + ep)
        tr_loss, _ = train_steps(model, tl, args.loss, cw, opt, sched, scaler, device, g,
                                 log_every=20 if ep == 0 and not args.smoke else 0)
        t_train = t_ep()
        probs, viol = predict(model, vl, args.loss, device)
        m, df = evaluate(va, probs)
        best = stop.step(m["macro_qwk"], ep)
        row = dict(epoch=ep, train_loss=tr_loss, **m, rank_violations=viol,
                   lr=sched.get_last_lr()[0], s_train=t_train, s_epoch=t_ep(), best=best)
        hist.append(row)
        print(f"  epoch {ep}: loss {tr_loss:.4f}, val QWK {m['macro_qwk']:.4f}, AUC {m['macro_auc_severe']:.4f}, "
              f"RSNA {m['rsna_score']:.4f}{' *' if best else ''}; {t_train:.0f}+{t_ep() - t_train:.0f} s",
              flush=True)
        if best:
            torch.save(model.state_dict(), out / "best.pt")
            df.to_csv(out / "val_predictions.csv", index=False)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), stop=stop.state(), epoch=ep, history=hist), last)

    finished = stop.stop or (len(hist) and hist[-1]["epoch"] == epochs - 1)
    h = pd.DataFrame(hist)
    if args.smoke:
        checks.append(("Two epochs ran, history and validation predictions written",
                       len(h) == 2 and (out / "val_predictions.csv").is_file() and (out / "best.pt").is_file(),
                       f"{len(h)} epochs"))
        vp = pd.read_csv(out / "val_predictions.csv") if (out / "val_predictions.csv").is_file() else pd.DataFrame()
        n_ann = int((va[[c for c in va.columns if c.startswith("y_")]] >= 0).to_numpy().sum())
        checks.append(("Validation predictions cover every annotated label", len(vp) == n_ann,
                       f"{len(vp)} / {n_ann}"))
        x = torch.rand(4, 4, 5, 32, 32, device=device)
        y = gpu_augment(x, torch.tensor([[1, 1, 1, 0]] * 4, device=device).bool(),
                        torch.Generator(device=device).manual_seed(0))
        checks.append(("GPU augmentation in [0, 1], missing stack zero", bool(y.min() >= 0 and y.max() <= 1
                                                                              and (y[:, 3] == 0).all()), ""))
        if len(h):
            s_tr, s_va = float(h.s_train.mean()), float((h.s_epoch - h.s_train).mean())
            full = s_tr * n_full[0] / len(tr) + s_va * n_full[1] / len(va)
            # epoch 0 carries start-up costs (cuDNN autotune off, worker start); epoch 1 alone too
            s_tr1, s_va1 = float(h.s_train.iloc[-1]), float(h.s_epoch.iloc[-1] - h.s_train.iloc[-1])
            full1 = s_tr1 * n_full[0] / len(tr) + s_va1 * n_full[1] / len(va)
            timing = dict(min_per_full_epoch_mean=full / 60, min_per_full_epoch_last=full1 / 60,
                          h_for_max_epochs_mean=full * int(sc["max_epochs"]) / 3600,
                          h_for_max_epochs_last=full1 * int(sc["max_epochs"]) / 3600)
            print(f"\n  timing: {s_tr:.1f} s train + {s_va:.1f} s validation per smoke epoch "
                  f"-> about {full / 60:.1f} min per full epoch on this GPU "
                  f"({full1 / 60:.1f} min from the last epoch alone); "
                  f"{int(sc['max_epochs'])} epochs about {timing['h_for_max_epochs_mean']:.2f} h "
                  f"({timing['h_for_max_epochs_last']:.2f} h)", flush=True)
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 2**30
            total = torch.cuda.get_device_properties(device).total_memory / 2**30
            timing["peak_gpu_gib"], timing["gpu_total_gib"] = peak, total
            checks.append((f"Peak GPU memory at batch {sc['batch_size']} fits on this GPU", peak < 0.9 * total,
                           f"{peak:.1f} of {total:.1f} GiB"))
    log_run(out, cfg, seed=args.seed, manifest_path=manifest_path,
            extra=dict(loss=args.loss, source=args.source, arch=args.arch, backbone=sc["backbone"],
                       input_size=sc["input_size"], lr=float(sc["lr"]), smoke=args.smoke, task7_dir=str(t7),
                       n_train_items=len(tr), n_val_items=len(va), class_weights=cw_np.tolist(),
                       best=stop.state(), finished=bool(finished), hours=clock() / 3600, timing=timing,
                       checks=[dict(name=n, passed=bool(o), detail=d) for n, o, d in checks]))
    if checks:
        print("\n" + "=" * 70 + f"\nPHASE 2 TASK 3 CHECKS ({name})\n" + "=" * 70)
        for n, o, d in checks:
            print(f"  [{'PASS' if o else 'MISMATCH'}] {n}" + (f"  ({d})" if d else ""))
        passed = all(o for _, o, _ in checks)
        print(f"\nSMOKE {'PASSED' if passed else 'FAILED'}")
        sys.exit(0 if passed else 1)
    print(f"\n{name}: {'finished' if finished else 'paused'}; best validation macro QWK "
          f"{stop.best:.4f} at epoch {stop.best_epoch}; {clock() / 3600:.2f} h")


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
