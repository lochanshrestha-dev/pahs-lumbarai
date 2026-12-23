"""Cropping vs localization (docs/cropping_analysis_plan.md, signed 23 Dec 2026): inputs.

Three new Stage 2 sources, laid out like the Task 7 bundles (slices.STACKS):

* ``uncropped`` (arm 1): the whole image, padded to a square and reduced to out_px,
  smoothed first (anti-aliasing).
* ``naive`` (arm 2): the locked +/-30 mm crop at an average position learned on the
  training studies.
* ``nnunet_lowres`` (arm 3L): the Task 7 nnU-Net crop reduced to arm 1's pixel size and
  enlarged back to out_px.

Amendment 1 (signed 23 Dec 2026) adds ``uncropped_nnslices`` (arm 1S): arm 1's whole-image
view at exactly arm 3's slices (scripts/make_cropping_1s.py).

Arms 1 and 2 share one slice selection (``place``), so they differ only in the in-plane
view. Positions are in patient millimetres, LPS axes: +x left, +y posterior, +z superior.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import seg_crops as S, slices as T
from .constants import LEVELS
from .coords_crops import neighbour_indices, sample_square

UNCROPPED, NAIVE, LOWRES = "uncropped", "naive", "nnunet_lowres"
ARMS = (UNCROPPED, NAIVE, LOWRES)
UNCROPPED_NN = "uncropped_nnslices"       # arm 1S, amendment 1


# ---------------------------------------------------------------- naive position
def series_centre(series) -> np.ndarray:
    """Patient mm of the middle of the imaged volume: image centre, midway between the
    first and last slice."""
    H, W = series.image_shape
    dr, dc = series.pixel_spacing
    iops = T._iops(series)
    c = [series.ipp[k] + (W - 1) / 2 * dc * iops[k][:3] + (H - 1) / 2 * dr * iops[k][3:] for k in (0, -1)]
    return np.mean(c, axis=0)


def pick_anchor(by_seq: dict, stack: str):
    """The sagittal series that anchors a stack: T1 for the foramina, T2 for canal and
    axial, the other if missing. Of several, the one with most slices, then the lowest
    series ID. ``by_seq``: {sequence: [(series_id, n_slices, centre)]}."""
    first = "sag_t1" if stack.startswith("sag_t1") else "sag_t2"
    for seq in (first, S.OTHER_SAGITTAL[first]):
        if by_seq.get(seq):
            sid, _, c = min(by_seq[seq], key=lambda e: (-e[1], e[0]))
            return sid, np.asarray(c, float)
    return None


def stack_of_condition(cond: str) -> str:
    return next(s for s, cs in T.STACK_CONDITIONS.items() if cond in cs)


def si_angle(frame) -> float:
    """Front-back tilt (degrees) of a level's S-I axis; 0 = straight up."""
    return float(np.degrees(np.arctan2(frame[2][1], frame[2][2])))


def si_axis(angle_deg: float) -> np.ndarray:
    a = np.radians(angle_deg)
    return np.array([0.0, np.sin(a), np.cos(a)])


def learn_naive(points: pd.DataFrame, angles: pd.DataFrame) -> pd.DataFrame:
    """Per output: median mm offset from the anchor centre (off_lr, off_ap, off_si) and
    the level's median S-I axis angle. Both inputs must hold training studies only."""
    out = S.learn_offsets(points)
    a = angles.groupby("level").angle_deg.agg(["median", "size"])
    out["si_angle_deg"] = out.level.map(a["median"])
    out["n_angle"] = out.level.map(a["size"])
    return out


def place(stack: str, level: str, anchor, off: dict, angle: dict, cands: list, p: dict):
    """The one slice selection shared by arms 1 and 2.

    cands: [(series_id, stack_no, Series, volume01)] of the stack's sequence. Returns
    (placement dict, None) or (None or partial, failure type)."""
    if anchor is None:
        return None, S.F_NO_SERIES
    if not cands:
        return None, T.F_NO_TARGET
    point = anchor + np.mean([off[f"{c}_{level}"] for c in T.STACK_CONDITIONS[stack]], axis=0)
    if stack != "ax_t2":
        best = None
        for e in cands:
            k, x, y, d = S.nearest_slice(e[2], point)
            if best is None or d < best[4]:
                best = (e, k, x, y, d)
        e, k, x, y, d = best
        idx, blank = neighbour_indices(e[2], k, p["neighbours"])
        return dict(entry=e, indices=idx, point=point, xy=(x, y), plane_dist_mm=d, n_blank=blank,
                    n_repeated=0), None
    ch = T.choose_axial([((e[0], e[1]), e[2]) for e in cands], point, si_axis(angle[level]),
                        p["axial_max_mm"], p["tie_deg"], p["gap_factor"])
    if ch is None:
        return None, T.F_NO_AXIAL
    e = next(e for e in cands if (e[0], e[1]) == ch["series_id"])
    idx, rep = T.block_stack(ch["block"], ch["centre_pos"], p["neighbours"])
    iops = T._iops(e[2])
    return dict(entry=e, indices=idx, point=point, xy=S.project_to_slice(e[2], idx[len(idx) // 2], point),
                plane_dist_mm=ch["dist_mm"], n_blank=0, n_repeated=rep, angle_deg=ch["angle_deg"],
                block_size=len(ch["block"]),
                one_block=bool(all(np.allclose(iops[j], iops[idx[0]], atol=1e-3) for j in idx))), None


# ---------------------------------------------------------------- pixels
def square_mm(series) -> float:
    """Side of the square that holds the whole image (mm)."""
    H, W = series.image_shape
    dr, dc = series.pixel_spacing
    return float(max(H * dr, W * dc))


def _smooth(image, factors):
    """Gaussian anti-aliasing before reducing by ``factors`` (rows, cols); the usual
    sigma (f - 1) / 2, none where the image is not being reduced."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(image, [max(0.0, (f - 1) / 2) for f in factors], mode="nearest")


def whole_image(series, volume01, indices, out_px: int) -> np.ndarray:
    """uint8 [len(indices), out_px, out_px]: each whole slice, padded with 0 to a square
    and reduced. A blank neighbour (None) stays 0, a repeated slice is repeated."""
    H, W = series.image_shape
    dr, dc = series.pixel_spacing
    side = square_mm(series)
    px = side / out_px
    done, out = {}, np.zeros((len(indices), out_px, out_px), np.float32)
    for i, j in enumerate(indices):
        if j is None:
            continue
        if j not in done:
            im = _smooth(volume01[j], (px / dr, px / dc))
            done[j] = sample_square(im, (W - 1) / 2, (H - 1) / 2, (dr, dc), side / 2, out_px)
        out[i] = done[j]
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def lower_detail(stack: np.ndarray, crop_px_mm: float, target_px_mm: float) -> np.ndarray:
    """A uint8 crop stack reduced to ``target_px_mm`` pixels (same smoothing and bilinear
    sampling as ``whole_image``) and enlarged back to its own size (bilinear). Same field
    of view, same centre. Unchanged if the target is not coarser."""
    from scipy.ndimage import map_coordinates
    f = target_px_mm / crop_px_mm
    if f <= 1:
        return stack.copy()
    n = stack.shape[-1]
    m = int(np.ceil(n / f))
    lo = (np.arange(m) - (m - 1) / 2) * f + (n - 1) / 2          # coarse pixel centres, in crop pixels
    hi = (np.arange(n) - (n - 1) / 2) / f + (m - 1) / 2          # crop pixel centres, in coarse pixels
    g_lo, g_hi = np.meshgrid(lo, lo, indexing="ij"), np.meshgrid(hi, hi, indexing="ij")
    out = np.zeros(stack.shape, np.float32)
    for i, s in enumerate(stack):
        if s.any():
            small = map_coordinates(_smooth(s.astype(np.float32), (f, f)), g_lo, order=1, mode="nearest")
            out[i] = map_coordinates(small, g_hi, order=1, mode="nearest")
    return np.round(np.clip(out, 0, 255)).astype(np.uint8)


def window_on_whole(x, y, rows, cols, spacing, half_mm, out_px):
    """(x0, y0, side) of the +/-half_mm window, in pixels of the uncropped input."""
    dr, dc = spacing
    px = max(rows * dr, cols * dc) / out_px
    cx = (x - (cols - 1) / 2) * dc / px + (out_px - 1) / 2
    cy = (y - (rows - 1) / 2) * dr / px + (out_px - 1) / 2
    return cx - half_mm / px, cy - half_mm / px, 2 * half_mm / px


# ---------------------------------------------------------------- sheets
STACK_NAMES = {"sag_t2_mid": "Midline sagittal T2", "sag_t1_left": "Left sagittal T1",
               "sag_t1_right": "Right sagittal T1", "ax_t2": "Axial T2"}
ROW_NAMES = {UNCROPPED: "1 uncropped", NAIVE: "2 naive", "nnunet": "3 nnU-Net", LOWRES: "3L low detail"}
ROW_NAMES_1S = {UNCROPPED_NN: "1S whole, arm 3 slices", UNCROPPED: "1 uncropped", "nnunet": "3 nnU-Net",
                LOWRES: "3L low detail"}


def study_sheet(study: int, images: dict, boxes: dict, reasons: dict, path, row_names=None,
                box_arm=UNCROPPED, note="Red box on row 1: the window that row 2 shows. Arms 1 and 2 use "
                "the same slice.", labels=None):
    """One page per study: four blocks (stacks), rows = arms, columns = levels, centre
    slice of each stack. images/reasons: {(arm, stack, level): array / text}; boxes:
    {(stack, level): (x0, y0, side)}, a crop's window drawn on ``box_arm``'s image. labels:
    optional {(arm, stack, level): text}, written in the corner of the image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    row_names, labels = row_names or ROW_NAMES, labels or {}
    arms = list(row_names)
    fig = plt.figure(figsize=(17, 15))
    head, body = fig.subfigures(2, 1, height_ratios=[0.03, 1])
    head.text(0.5, 0.4, f"Study {study} (validation). Centre slice of each stack. {note}",
              fontsize=12, ha="center")
    for b, (stack, sub) in enumerate(zip(T.STACKS, body.subfigures(2, 2, wspace=0.02, hspace=0.02).ravel())):
        sub.suptitle(STACK_NAMES[stack], fontsize=11)
        axes = sub.subplots(len(arms), len(LEVELS), gridspec_kw=dict(wspace=0.03, hspace=0.03, top=0.9,
                                                                  bottom=0.01, left=0.07, right=0.995))
        for i, arm in enumerate(arms):
            for j, lv in enumerate(LEVELS):
                ax = axes[i, j]
                ax.set_xticks([]), ax.set_yticks([])
                im = images.get((arm, stack, lv))
                if im is None:
                    ax.set_facecolor("#222")
                    ax.text(0.5, 0.5, reasons.get((arm, stack, lv), "missing"), color="w", ha="center",
                            va="center", fontsize=7, wrap=True, transform=ax.transAxes)
                else:
                    ax.imshow(im, cmap="gray", vmin=0, vmax=255)
                    if (arm, stack, lv) in labels:
                        ax.text(0.03, 0.97, labels[(arm, stack, lv)], color="yellow", fontsize=7, ha="left",
                                va="top", transform=ax.transAxes,
                                bbox=dict(fc="black", ec="none", pad=1))
                    if arm == box_arm and (stack, lv) in boxes:
                        x0, y0, side = boxes[(stack, lv)]
                        ax.add_patch(Rectangle((x0, y0), side, side, fill=False, ec="red", lw=1.1))
                        ax.set_xlim(-0.5, im.shape[1] - 0.5), ax.set_ylim(im.shape[0] - 0.5, -0.5)
                if i == 0:
                    ax.set_title(lv.replace("_", "-").upper(), fontsize=9)
                if j == 0:
                    ax.set_ylabel(row_names[arm], fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
