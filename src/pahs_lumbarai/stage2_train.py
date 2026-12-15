"""Stage 2 training loop (Phase 2 Task 3).

PI decisions (15 Dec 2026): AdamW 3e-4, cosine decay after one warm-up epoch, batch 32,
up to 60 epochs, early stopping on validation macro QWK (patience 10), best
checkpoint kept; mixed precision for training, float32 for prediction. Augmentation on the GPU, same rules as
stage2_data.augment: rotation +/-10 degrees and intensity jitter, one transform per
stack, never a flip. Missing stacks stay zero.

Validation predictions are written in metrics.py's long format, and validation
macro QWK is computed by metrics.summarize, the same code as the final evaluation.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .constants import CONDITIONS, LABEL_COLS, LEVELS
from .metrics import rsna_weighted_log_loss, summarize, to_long
from .stage2_data import BRIGHTNESS, CONTRAST, ROT_DEG
from .stage2_losses import loss_fn, rank_violations, to_probs


def gpu_augment(x: torch.Tensor, present: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """x [B, S, C, H, W] in [0, 1]; one rotation (+/-ROT_DEG) and one contrast/brightness
    draw per stack, shared by its C slices. Pure rotations (determinant +1): no flip."""
    b, s, c, h, w = x.shape
    n = b * s
    dev = x.device
    ang = (torch.rand(n, generator=gen, device=dev) * 2 - 1) * math.radians(ROT_DEG)
    cos, sin = ang.cos(), ang.sin()
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = cos, -sin, sin, cos
    grid = F.affine_grid(theta, (n, c, h, w), align_corners=False)
    y = F.grid_sample(x.reshape(n, c, h, w).float(), grid, mode="bilinear",
                      padding_mode="zeros", align_corners=False)
    lo, hi = CONTRAST
    con = lo + (hi - lo) * torch.rand(n, 1, 1, 1, generator=gen, device=dev)
    bri = (torch.rand(n, 1, 1, 1, generator=gen, device=dev) * 2 - 1) * BRIGHTNESS
    y = (y * con + bri).clamp(0, 1).reshape(b, s, c, h, w)
    return y * present.reshape(b, s, 1, 1, 1).float()


def collate(batch):
    return {k: torch.as_tensor(np.stack([d[k] for d in batch]))
            for k in ("x", "present", "level", "y", "index")}


def lr_lambda(warmup_steps: int, total_steps: int, floor: float = 0.01):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    return f


def items_to_long(items: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    """Per-item probabilities [N, 5, 3] (CONDITIONS order) -> long frame, annotated rows only."""
    ids = np.sort(items.study_id.unique())
    row = {s: i for i, s in enumerate(ids)}
    y = np.full((len(ids), 25), -1)
    p = np.full((len(ids), 25, 3), 1 / 3)
    col = {c: i for i, c in enumerate(LABEL_COLS)}
    for k, r in enumerate(items.itertuples(index=False)):
        i = row[r.study_id]
        for j, c in enumerate(CONDITIONS):
            o = col[f"{c}_{r.level}"]
            y[i, o] = getattr(r, f"y_{c}")
            p[i, o] = probs[k, j]
    return to_long(ids, y, p)


@torch.no_grad()
def predict(model, loader, loss: str, device) -> tuple[np.ndarray, float]:
    """Validation / test predictions in float32. Not fp16: in eval mode (BatchNorm
    running statistics) EfficientNet-B4's late pointwise convolutions reach ~6e4,
    the fp16 limit, and overflowed to NaN in 3 of 6 runs of Task 4 session 1."""
    model.eval()
    probs, logits_all = [], []
    for b in loader:
        lg = model(b["x"].to(device, non_blocking=True), b["present"].to(device),
                   b["level"].to(device)).float()
        logits_all.append(lg.cpu())
        probs.append(to_probs(loss, lg).cpu())
    lg = torch.cat(logits_all)
    pr = torch.cat(probs).numpy()
    bad = ~np.isfinite(pr).all(axis=(1, 2))
    if bad.any():
        raise FloatingPointError(f"{int(bad.sum())} of {len(pr)} items have non-finite predicted probabilities")
    return pr, rank_violations(loss, lg)


def evaluate(items, probs) -> dict:
    df = items_to_long(items, probs)
    _, head = summarize(df)
    rs = rsna_weighted_log_loss(df)
    return dict(macro_qwk=head["macro_qwk"], macro_auc_severe=head["macro_auc_severe"],
                l4l5_canal_fpr=head.get("l4l5_canal_fpr"), rsna_score=rs["score"],
                pooled_sens=head["pooled_sens"], pooled_spec=head["pooled_spec"]), df


def train_steps(model, loader, loss, cw, opt, sched, scaler, device, gen, max_steps=None,
                log_every=0) -> tuple[float, list]:
    model.train()
    losses = []
    for k, b in enumerate(loader):
        if max_steps is not None and k >= max_steps:
            break
        x = gpu_augment(b["x"].to(device, non_blocking=True), b["present"].to(device), gen)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = model(x, b["present"].to(device), b["level"].to(device))
        l = loss_fn(loss, lg.float(), b["y"].to(device), cw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(l).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(float(l.detach()))
        if log_every and k % log_every == 0:
            print(f"    step {k}: loss {losses[-1]:.4f}", flush=True)
    return float(np.mean(losses)) if losses else float("nan"), losses


class EarlyStop:
    def __init__(self, patience: int):
        self.patience, self.best, self.best_epoch, self.bad = patience, -math.inf, -1, 0

    def step(self, value: float, epoch: int) -> bool:
        """True if this epoch is the new best. Sets .stop once patience runs out."""
        v = value if np.isfinite(value) else -math.inf
        if v > self.best or self.best_epoch < 0:        # the first epoch always counts
            self.best, self.best_epoch, self.bad = v, epoch, 0
            return True
        self.bad += 1
        return False

    @property
    def stop(self) -> bool:
        return self.bad >= self.patience

    def state(self) -> dict:
        return dict(best=self.best, best_epoch=self.best_epoch, bad=self.bad)

    def load(self, d: dict) -> None:
        self.best, self.best_epoch, self.bad = d["best"], d["best_epoch"], d["bad"]


def timer():
    t0 = time.time()
    return lambda: time.time() - t0


__all__ = ["gpu_augment", "collate", "lr_lambda", "items_to_long", "predict", "evaluate",
           "train_steps", "EarlyStop", "timer", "LEVELS"]
