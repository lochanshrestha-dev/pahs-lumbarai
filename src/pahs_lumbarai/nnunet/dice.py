"""Dice on held-out SPIDER, per structure, plus disc-vertebra boundary Dice.

Plain numpy/scipy on label arrays already on the same grid, so it is tested on
synthetic volumes and needs neither nnU-Net nor a GPU.

Per-structure Dice: for each target label, 2|P∩G| / (|P|+|G|) in one case.
A label absent from both prediction and reference is skipped (NaN), not
counted as 1; absent from the reference but predicted gives 0.

Boundary Dice (disc-vertebra interface): for each disc level, the interface
is the set of reference voxels of the disc that touch a reference voxel of
the vertebra directly above or below, and vice versa. The boundary band is
every voxel within ``band_mm`` of that interface (physical distance, so
anisotropic spacing is handled). Inside the band, Dice is computed for the
disc and for each of its two vertebrae, and averaged. A model that puts the
endplate in the wrong structure loses most of its score here even when its
whole-structure Dice is high, which is the failure the SPINEPS fallback is
for (protocol v5, threshold 0.85).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def dice(pred: np.ndarray, ref: np.ndarray, label: int, mask: np.ndarray | None = None) -> float:
    p, g = pred == label, ref == label
    if mask is not None:
        p, g = p & mask, g & mask
    s = int(p.sum()) + int(g.sum())
    if s == 0:
        return float("nan")
    return 2.0 * int((p & g).sum()) / s


def per_label_dice(pred, ref, labels) -> dict:
    return {int(l): dice(pred, ref, int(l)) for l in labels}


def interface(ref: np.ndarray, a: int, b: int) -> np.ndarray:
    """Reference voxels of label a touching label b, or b touching a (6-connectivity)."""
    st = ndimage.generate_binary_structure(ref.ndim, 1)
    ma, mb = ref == a, ref == b
    if not ma.any() or not mb.any():
        return np.zeros(ref.shape, bool)
    return (ma & ndimage.binary_dilation(mb, st)) | (mb & ndimage.binary_dilation(ma, st))


def band(surface: np.ndarray, spacing, band_mm: float) -> np.ndarray:
    """Voxels within band_mm (physical) of any surface voxel. spacing in array axis order."""
    if not surface.any():
        return surface.copy()
    d = ndimage.distance_transform_edt(~surface, sampling=spacing)
    return d <= band_mm


def boundary_dice(pred, ref, disc: int, above: int | None, below: int | None, spacing,
                  band_mm: float = 2.0) -> dict:
    """Boundary Dice for one disc and the vertebrae above and below it.

    Returns {"boundary_dice": mean over the structures scored, "disc": ...,
    "above": ..., "below": ..., "n_interface_voxels": ...}. NaN when the
    reference has no disc-vertebra contact at this level (e.g. disc absent).
    """
    surf = np.zeros(ref.shape, bool)
    for v in (above, below):
        if v is not None:
            surf |= interface(ref, disc, v)
    out = {"n_interface_voxels": int(surf.sum())}
    if not surf.any():
        out.update(boundary_dice=float("nan"), disc=float("nan"), above=float("nan"),
                   below=float("nan"))
        return out
    # work in a box around the interface, padded by the band width (saves the
    # distance transform over a whole 3D volume)
    nz = np.nonzero(surf)
    box = tuple(slice(max(int(i.min()) - int(np.ceil(band_mm / s)) - 1, 0),
                      int(i.max()) + int(np.ceil(band_mm / s)) + 2)
                for i, s in zip(nz, spacing))
    pred, ref = pred[box], ref[box]
    m = band(surf[box], spacing, band_mm)
    out["disc"] = dice(pred, ref, disc, m)
    out["above"] = dice(pred, ref, above, m) if above is not None else float("nan")
    out["below"] = dice(pred, ref, below, m) if below is not None else float("nan")
    vals = [v for v in (out["disc"], out["above"], out["below"]) if not np.isnan(v)]
    out["boundary_dice"] = float(np.mean(vals)) if vals else float("nan")
    return out
