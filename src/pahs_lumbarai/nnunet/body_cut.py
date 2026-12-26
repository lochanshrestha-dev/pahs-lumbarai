"""Cut the posterior elements off vertebra masks along the front of the predicted canal.

The rule is fixed in docs/cropping_analysis_amendment2.md (signed 26 Dec 2026,
with step 1 as corrected the same day):

1. keep every connected piece of the predicted canal that spans at least 10 mm of height; if none
   does, keep the largest piece;
2. at each height, on the three sagittal slices nearest the middle of the canal there (all of
   them if fewer), take the canal's front edge; the cut position is their median;
3. smooth with a running median over 10 mm of height;
4. use that position on every sagittal slice: vertebra voxels in front are kept, voxels at or
   behind it are removed;
5. the same cut goes on both masks. Discs are never cut.

Heights with no canal: a gap is bridged by a straight line; past either end the nearest position
is carried on. No canal at all: ``NoCanal`` (body Dice cannot be calculated for the study).

Details the amendment leaves open, fixed here before any real data: connected pieces share a
voxel face; a piece's height is its number of rows times the row spacing; the middle of the canal at a height is halfway between its outermost slices there; a
tie for the third slice goes to the lower slice index; smoothing uses measured heights only, and
gaps are filled after it.

Arrays are in canonical LPS order (numpy axes: S-I upwards, A-P backwards, L-R). ``find_cut``
takes only the canal's label map, so the PI's outlines cannot reach it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .dice import dice
from .spider import CANAL, VERTEBRAE

MIN_PIECE_MM = 10.0
SMOOTH_MM = 10.0
N_MIDDLE = 3


class NoCanal(ValueError):
    """No canal voxel anywhere in the volume."""


@dataclass(frozen=True)
class Cut:
    position: np.ndarray      # [heights] A-P index; voxels with index < position are kept
    source: np.ndarray        # [heights] "canal", "gap" (straight line) or "end" (carried on)

    def filled(self, heights) -> dict:
        """How many of these heights (boolean array) have a cut that was filled in."""
        s = self.source[np.asarray(heights, bool)]
        return {"heights": int(s.size), "gap": int((s == "gap").sum()), "end": int((s == "end").sum())}


def canal_pieces(mask: np.ndarray, si_mm: float) -> np.ndarray:
    """The connected pieces at least MIN_PIECE_MM high, or the largest piece if none is."""
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask.copy()
    keep = [i for i, box in enumerate(ndimage.find_objects(lab), 1)
            if (box[0].stop - box[0].start) * si_mm >= MIN_PIECE_MM - 1e-6]
    if not keep:
        keep = [1 + int(np.argmax(np.bincount(lab.ravel())[1:]))]
    return np.isin(lab, keep)


def find_cut(seg: np.ndarray, si_mm: float, smooth_mm: float = SMOOTH_MM) -> Cut:
    """The cut position at every height, from the canal in label map ``seg``."""
    canal = seg == CANAL
    if not canal.any():
        raise NoCanal("no canal in this label map")
    canal = canal_pieces(canal, si_mm)
    has = canal.any(axis=1)                        # [height, slice]
    front = canal.argmax(axis=1)                   # first canal voxel from the front
    raw = np.full(len(canal), np.nan)
    for z in np.nonzero(has.any(axis=1))[0]:
        ks = np.nonzero(has[z])[0]
        middle = (ks[0] + ks[-1]) / 2
        near = ks[np.argsort(np.abs(ks - middle), kind="stable")[:N_MIDDLE]]
        raw[z] = np.median(front[z, near])
    measured = np.nonzero(np.isfinite(raw))[0]
    half = int(np.floor(smooth_mm / 2 / si_mm + 1e-6))
    smooth = np.array([np.nanmedian(raw[max(z - half, 0): z + half + 1]) for z in measured])
    z = np.arange(len(raw))
    source = np.full(len(raw), "gap", dtype=object)
    source[measured] = "canal"
    source[(z < measured[0]) | (z > measured[-1])] = "end"
    return Cut(np.interp(z, measured, smooth), source)       # np.interp holds the end values


def apply_cut(seg: np.ndarray, cut: Cut) -> np.ndarray:
    """Copy of ``seg`` with the L1-L5 voxels at or behind the cut set to background."""
    if len(cut.position) != seg.shape[0]:
        raise ValueError("cut and mask have different heights")
    behind = np.arange(seg.shape[1])[None, :] >= cut.position[:, None]
    out = seg.copy()
    out[np.isin(seg, VERTEBRAE) & behind[:, :, None]] = 0
    return out


def body_dice(pred: np.ndarray, ref: np.ndarray, cut: Cut) -> dict:
    """Body Dice per vertebra with the same cut on both masks, and the share of each reference
    vertebra (all five together under "all") that the cut removed."""
    if pred.shape != ref.shape:
        raise ValueError("masks are on different grids")
    p, r = apply_cut(pred, cut), apply_cut(ref, cut)
    n0 = {v: int((ref == v).sum()) for v in VERTEBRAE}
    n1 = {v: int((r == v).sum()) for v in VERTEBRAE}
    share = {v: 1 - n1[v] / n0[v] if n0[v] else float("nan") for v in VERTEBRAE}
    total = sum(n0.values())
    share["all"] = 1 - sum(n1.values()) / total if total else float("nan")
    return {"dice": {v: dice(p, r, v) for v in VERTEBRAE}, "ref_removed": share}


# ---------------------------------------------------------------- SPIDER tests 1 and 2
def known_pieces(ref: np.ndarray, v: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Where the reference itself separates body from posterior elements.

    On each sagittal slice with reference canal at some height of vertebra ``v``, its connected
    pieces are sorted by the canal's centre line: wholly in front = body, wholly behind =
    posterior elements. A slice with a piece that crosses the line is left out.
    Returns (body mask, posterior mask, slices used, slices left out).
    """
    body, post = np.zeros(ref.shape, bool), np.zeros(ref.shape, bool)
    used = left_out = 0
    ap = np.arange(ref.shape[1])
    for k in np.nonzero((ref == v).any(axis=(0, 1)))[0]:
        vert, canal = ref[:, :, k] == v, ref[:, :, k] == CANAL
        rows = canal.any(axis=1)
        if not (rows & vert.any(axis=1)).any():
            continue
        zs = np.nonzero(rows)[0]
        centre = np.array([(np.nonzero(canal[z])[0][[0, -1]]).mean() for z in zs])
        line = np.interp(np.arange(len(rows)), zs, centre)
        ahead = ap[None, :] < line[:, None]
        lab, n = ndimage.label(vert)
        sides = [ahead[lab == i] for i in range(1, n + 1)]
        if any(s.any() and not s.all() for s in sides):
            left_out += 1
            continue
        used += 1
        body[:, :, k], post[:, :, k] = vert & ahead, vert & ~ahead
    return body, post, used, left_out


def cut_shares(ref: np.ndarray, cut: Cut) -> list[dict]:
    """Per vertebra: share of known body kept (test 1) and of known posterior elements left (test 2)."""
    after = apply_cut(ref, cut)
    rows = []
    for v in VERTEBRAE:
        if not (ref == v).any():
            continue
        body, post, used, left_out = known_pieces(ref, v)
        kept = after == v
        rows.append({"label": v, "slices_used": used, "slices_left_out": left_out,
                     "body_kept": float(kept[body].mean()) if body.any() else float("nan"),
                     "posterior_left": float(kept[post].mean()) if post.any() else float("nan")})
    return rows
