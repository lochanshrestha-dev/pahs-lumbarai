"""Stage 2 grading model (protocol v5, 4.3-4.4; Phase 2 plan, PI 15 Dec 2026).

One item = one study x level bundle (stage2_data): four stacks of 5 slices.

  midline sag T2        -> sag T2 encoder
  left / right sag T1   -> sag T1 encoder (shared weights), one pass per side
  level-matched ax T2   -> axial T2 encoder

Each encoder is an EfficientNet-B4 (timm, ImageNet weights) with the 5 slices as
input channels. A missing stack's features are zeroed and its presence flag is 0.

  shared = MLP([sag T2, ax T2, level embedding, presence of sag T2 and ax T2])
  canal                    <- head(shared)
  left / right foramen     <- one foramen head on [side T1, side presence, shared]
  left / right subarticular <- two heads on shared (both sides are in the axial image)

The foramen head is shared between sides and sees only its own side's T1 and
presence, so swapping the two T1 stacks swaps the two foramen predictions exactly:
laterality comes from which stack is which, never from a flip. Output: logits
[B, 5, n_logits] in constants.CONDITIONS order; n_logits depends on the loss
(stage2_losses.N_LOGITS). CORAL heads share one weight vector with 2 biases.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .constants import CONDITIONS, LEVELS
from .stage2_losses import N_LOGITS

MEAN, STD = 0.45, 0.225          # single grey channel, ImageNet-like scale


def _mask(f: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Zero a missing stack's features. torch.where, not multiplication by the flag:
    an inf or NaN feature times 0 is NaN (Phase 2 Task 4 run 1, fp16 overflow)."""
    return torch.where(present.bool()[:, None], f, torch.zeros_like(f))


class CoralLayer(nn.Module):
    def __init__(self, d: int, n_thresholds: int = 2):
        super().__init__()
        self.w = nn.Linear(d, 1, bias=False)
        self.b = nn.Parameter(torch.arange(n_thresholds, 0, -1).float() - (n_thresholds + 1) / 2)

    def forward(self, z):
        return self.w(z) + self.b


def head(d: int, loss: str, drop: float) -> nn.Module:
    last = CoralLayer(d) if loss == "coral" else nn.Linear(d, N_LOGITS[loss])
    return nn.Sequential(nn.Dropout(drop), last)


def encoder(backbone: str, pretrained: bool, in_chans: int) -> nn.Module:
    import timm
    return timm.create_model(backbone, pretrained=pretrained, in_chans=in_chans, num_classes=0)


class Stage2Net(nn.Module):
    def __init__(self, loss: str, backbone: str = "efficientnet_b4", pretrained: bool = True,
                 in_chans: int = 5, level_dim: int = 16, hidden: int = 512, drop: float = 0.3):
        super().__init__()
        self.loss = loss
        self.enc_t2 = encoder(backbone, pretrained, in_chans)
        self.enc_t1 = encoder(backbone, pretrained, in_chans)
        self.enc_ax = encoder(backbone, pretrained, in_chans)
        f = self.enc_t2.num_features
        self.level_emb = nn.Embedding(len(LEVELS), level_dim)
        self.shared = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * f + level_dim + 2, hidden), nn.GELU())
        self.h_canal = head(hidden, loss, drop)
        self.h_foramen = head(f + 1 + hidden, loss, drop)
        self.h_sub_left = head(hidden, loss, drop)
        self.h_sub_right = head(hidden, loss, drop)

    @staticmethod
    def _norm(x):
        return (x - MEAN) / STD

    def forward(self, x: torch.Tensor, present: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """x [B, 4, 5, H, W] in [0, 1] (stacks in slices.STACKS order), present [B, 4] bool,
        level [B] long -> logits [B, 5, n_logits]."""
        b = x.shape[0]
        p = present.float()
        f_mid = _mask(self.enc_t2(self._norm(x[:, 0])), present[:, 0])
        f_t1 = self.enc_t1(self._norm(torch.cat([x[:, 1], x[:, 2]])))
        f_left, f_right = _mask(f_t1[:b], present[:, 1]), _mask(f_t1[b:], present[:, 2])
        f_ax = _mask(self.enc_ax(self._norm(x[:, 3])), present[:, 3])
        s = self.shared(torch.cat([f_mid, f_ax, self.level_emb(level), p[:, [0, 3]]], dim=1))
        out = {
            "spinal_canal_stenosis": self.h_canal(s),
            "left_neural_foraminal_narrowing": self.h_foramen(torch.cat([f_left, p[:, 1:2], s], dim=1)),
            "right_neural_foraminal_narrowing": self.h_foramen(torch.cat([f_right, p[:, 2:3], s], dim=1)),
            "left_subarticular_stenosis": self.h_sub_left(s),
            "right_subarticular_stenosis": self.h_sub_right(s),
        }
        return torch.stack([out[c] for c in CONDITIONS], dim=1)
