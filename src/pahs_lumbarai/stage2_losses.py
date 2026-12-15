"""Stage 2 losses (protocol v5, Section 5, step 4) and their class probabilities.

Four arms, architecture and data held fixed:
  dwce    distance-weighted cross-entropy, the reference: LumbarNet-25's
          OrdinalCrossEntropyLoss, unchanged (class-weighted CE per label times
          the distance weight [true, argmax] from 1.0 / 1.5 / 2.0, averaged)
  corn    CORN (Shi et al.): 2 conditional binary tasks, P(y > 0) and
          P(y > 1 | y > 0), the second trained only on labels > 0
  coral   CORAL (Cao et al.): one shared score plus 2 ordered biases
  ce_ord  cross-entropy plus Tang et al. 2025's Ordinal Residual Loss,
          -sum_i log(1 - |P_i - O_i|) with O_i = 1 - |i - c| / (N - 1), added 1:1
          (Diagnostics 15:2949, eqs. 8-10)

Class weights (pooled inverse frequency, 0.43 / 2.08 / 5.32) weight every label
in every arm (protocol 5: "the same weighting is the default here"); in dwce
exactly as LumbarNet-25 applied them. Every loss takes the logits and targets of
the annotated labels only ([M, n_logits], [M]); missing labels (-1) are dropped
by masked().
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .constants import IGNORE_INDEX, N_CLASSES

LOSSES = ("dwce", "corn", "coral", "ce_ord")
N_LOGITS = {"dwce": 3, "ce_ord": 3, "corn": 2, "coral": 2}
DIST_WEIGHTS = torch.tensor([[1.0, 1.5, 2.0], [1.5, 1.0, 1.5], [2.0, 1.5, 1.0]])
EPS = 1e-7


def masked(logits: torch.Tensor, y: torch.Tensor):
    """[B, 5, k] logits and [B, 5] targets -> annotated rows only."""
    lg, t = logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
    keep = t != IGNORE_INDEX
    return lg[keep], t[keep]


def dwce(lg, t, cw):
    ce = F.cross_entropy(lg, t, weight=cw, reduction="none")
    return (ce * DIST_WEIGHTS.to(lg.device)[t, lg.argmax(dim=1)]).mean()


def ce_ord(lg, t, cw):
    p = lg.softmax(dim=1)
    i = torch.arange(N_CLASSES, device=lg.device)
    target = 1 - (i[None, :] - t[:, None]).abs().float() / (N_CLASSES - 1)
    orl = -torch.log((1 - (p - target).abs()).clamp_min(EPS)).sum(dim=1)
    ce = F.cross_entropy(lg, t, reduction="none")
    return (cw[t] * (ce + orl)).mean()


def corn(lg, t, cw):
    w = cw[t]
    l0 = F.binary_cross_entropy_with_logits(lg[:, 0], (t > 0).float(), reduction="none") * w
    sub = t > 0
    l1 = F.binary_cross_entropy_with_logits(lg[sub, 1], (t[sub] > 1).float(), reduction="none") * w[sub]
    return (l0.sum() + l1.sum()) / (len(t) + int(sub.sum()))


def coral(lg, t, cw):
    levels = torch.stack([t > 0, t > 1], dim=1).float()
    bce = F.binary_cross_entropy_with_logits(lg, levels, reduction="none").mean(dim=1)
    return (cw[t] * bce).mean()


FUNCS = {"dwce": dwce, "corn": corn, "coral": coral, "ce_ord": ce_ord}


def loss_fn(name: str, logits: torch.Tensor, y: torch.Tensor, cw: torch.Tensor) -> torch.Tensor:
    lg, t = masked(logits, y)
    if len(t) == 0:
        return logits.sum() * 0.0
    return FUNCS[name](lg.float(), t, cw.to(lg.device))


def to_probs(name: str, logits: torch.Tensor) -> torch.Tensor:
    """Logits [..., n_logits] -> class probabilities [..., 3], rows summing to 1."""
    lg = logits.float()
    if name in ("dwce", "ce_ord"):
        return lg.softmax(dim=-1)
    s = torch.sigmoid(lg)
    if name == "corn":
        gt0, gt1 = s[..., 0], s[..., 0] * s[..., 1]
    else:                                    # coral: P(y > 0), P(y > 1)
        gt0, gt1 = s[..., 0], s[..., 1]
    p = torch.stack([1 - gt0, (gt0 - gt1).clamp_min(0), gt1], dim=-1)
    return p / p.sum(dim=-1, keepdim=True)


def rank_violations(name: str, logits: torch.Tensor) -> float:
    """Share of rows with P(y > 1) > P(y > 0): 0 by construction for CORN, 0 for
    CORAL once its biases are ordered; reported on validation (protocol 5)."""
    if name not in ("corn", "coral"):
        return float("nan")
    s = torch.sigmoid(logits.float())
    gt0 = s[..., 0]
    gt1 = s[..., 0] * s[..., 1] if name == "corn" else s[..., 1]
    return float((gt1 > gt0 + 1e-6).float().mean())
