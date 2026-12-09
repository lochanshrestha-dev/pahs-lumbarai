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


# ---------------------------------------------------------------------------
# Boundary surface Dice (PI, 9 Dec 2026; replaces the +/-2 mm band Dice above
# as the fallback criterion). The band Dice was shown to fail a near-perfect
# segmentation: the reference shifted by one 0.6 mm pixel scored 0.79-0.82.
#
# Endplate surface of structure a facing structure b: voxels of a whose
# in-plane (S-I or A-P) neighbour is not a, and that lie within ``near_mm``
# (in-plane) of b. In-plane only because SPIDER is sagittal with 3-5 mm
# slices: the lateral faces of the outer slices are not endplate. near_mm
# bridges the unlabelled gap SPIDER leaves between disc and vertebra (median
# ~1.3 mm, max ~2.2 mm in held-out SPIDER).
#
# Normalised surface Dice (Nikolov et al. 2021) at tolerance tol_mm: share of
# predicted and reference surface voxels lying within tol_mm of the other
# surface on the same sagittal slice. Per disc level: disc surface facing its
# vertebrae, vertebra above facing the disc, vertebra below facing the disc,
# averaged. Voxel counts stand in for surface area; endplate voxels all face
# roughly S-I, so this is close to area-weighted.
# ---------------------------------------------------------------------------

def _inplane_sampling(spacing, lr_axis: int):
    s = [float(x) for x in spacing]
    s[lr_axis] = 1e6                    # no distance across sagittal slices
    return tuple(s)


def inplane_boundary(mask: np.ndarray, lr_axis: int = 2) -> np.ndarray:
    """Voxels of mask with a non-mask neighbour along an in-plane axis (edge of the
    array counts as non-mask)."""
    st = np.zeros((3,) * mask.ndim, bool)
    c = (1,) * mask.ndim
    st[c] = True
    for ax in range(mask.ndim):
        if ax != lr_axis:
            for d in (0, 2):
                idx = list(c); idx[ax] = d; st[tuple(idx)] = True
    return mask & ~ndimage.binary_erosion(mask, st, border_value=0)


def facing_surface(lab: np.ndarray, a: int, others, spacing, near_mm: float = 3.0,
                   lr_axis: int = 2) -> np.ndarray:
    """In-plane boundary of label a within near_mm (in-plane) of any label in others."""
    ma = lab == a
    mo = np.isin(lab, [o for o in others if o is not None])
    if not ma.any() or not mo.any():
        return np.zeros(lab.shape, bool)
    d = ndimage.distance_transform_edt(~mo, sampling=_inplane_sampling(spacing, lr_axis))
    return inplane_boundary(ma, lr_axis) & (d <= near_mm)


def surface_dice(pred_surf: np.ndarray, ref_surf: np.ndarray, spacing, tol_mm: float = 1.0,
                 lr_axis: int = 2) -> float:
    """Normalised surface Dice of two surface masks, distances in-plane per slice.
    NaN if both empty; 0 if exactly one is empty."""
    n_p, n_r = int(pred_surf.sum()), int(ref_surf.sum())
    if n_p + n_r == 0:
        return float("nan")
    if n_p == 0 or n_r == 0:
        return 0.0
    smp = _inplane_sampling(spacing, lr_axis)
    d_to_ref = ndimage.distance_transform_edt(~ref_surf, sampling=smp)
    d_to_pred = ndimage.distance_transform_edt(~pred_surf, sampling=smp)
    hit = int((d_to_ref[pred_surf] <= tol_mm).sum()) + int((d_to_pred[ref_surf] <= tol_mm).sum())
    return hit / (n_p + n_r)


def boundary_surface_dice(pred, ref, disc: int, above: int | None, below: int | None, spacing,
                          tol_mm: float = 1.0, near_mm: float = 3.0, lr_axis: int = 2) -> dict:
    """Surface Dice of the disc-vertebra endplate surfaces at one disc level.

    Returns {"nsd": mean of the scored sides, "disc", "above", "below",
    "n_ref_surface"}. NaN when the reference has no disc, or the disc faces
    no vertebra, at this level (the level is then not scored).
    """
    verts = [v for v in (above, below) if v is not None]
    nan = float("nan")
    out = {"nsd": nan, "disc": nan, "above": nan, "below": nan, "n_ref_surface": 0}
    sel = (ref == disc) | (pred == disc)
    if not (ref == disc).any():
        return out
    # box around the disc in either labelling, padded by near_mm + tol_mm
    pad = near_mm + tol_mm
    nz = np.nonzero(sel)
    box = tuple(slice(max(int(i.min()) - int(np.ceil(pad / s)) - 1, 0), int(i.max()) + int(np.ceil(pad / s)) + 2)
                if ax != lr_axis else slice(None)
                for ax, (i, s) in enumerate(zip(nz, spacing)))
    p, r = pred[box], ref[box]
    sides = {"disc": (disc, verts)}
    if above is not None:
        sides["above"] = (above, [disc])
    if below is not None:
        sides["below"] = (below, [disc])
    n_ref = 0
    for k, (a, others) in sides.items():
        rs = facing_surface(r, a, others, spacing, near_mm, lr_axis)
        ps = facing_surface(p, a, others, spacing, near_mm, lr_axis)
        n_ref += int(rs.sum())
        out[k] = surface_dice(ps, rs, spacing, tol_mm, lr_axis) if rs.any() else nan
    out["n_ref_surface"] = n_ref
    vals = [out[k] for k in ("disc", "above", "below") if not np.isnan(out[k])]
    out["nsd"] = float(np.mean(vals)) if vals else nan
    return out


def touches_edge(mask: np.ndarray) -> bool:
    """True if any voxel of mask lies on a face of the array."""
    for ax in range(mask.ndim):
        if np.take(mask, 0, axis=ax).any() or np.take(mask, -1, axis=ax).any():
            return True
    return False


def fov_cut(pred: np.ndarray, ref: np.ndarray, label: int) -> bool:
    """Field-of-view rule (PI, 9 Dec 2026): a structure absent from the reference
    whose prediction touches the edge of the volume is not scored. Short-FOV
    series in SPIDER leave vertebrae cut by the edge unannotated (SPIDER_035_t2:
    L3-L5 only); a correct prediction there would otherwise score 0."""
    p = pred == label
    return bool(p.any()) and not bool((ref == label).any()) and touches_edge(p)
