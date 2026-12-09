"""Task 7: per-level input bundles for Stage 2 (slice selection).

Design (PI, 9 Dec 2026):

* Unit: one bundle per study x disc level, shared by all five conditions at that
  level (Stage 2: one encoder per sequence, fused, with a level embedding). A
  bundle holds four stacks, each uint8 [2*neighbours+1, out_px, out_px] at the
  locked crop margin:

  - ``sag_t2_mid``   midline sagittal T2 (canal)
  - ``sag_t1_left``  left parasagittal sagittal T1 (left foramen)
  - ``sag_t1_right`` right parasagittal sagittal T1 (right foramen)
  - ``ax_t2``        level-matched axial T2 (subarticular zones and canal)

* Two pathways, built the same way, never mixed:
  - ``nnunet`` (the localizer): centres from the nnU-Net disc centroid plus the
    frozen Task 6 offsets (option A): canal offset for the midline stack,
    left/right foramen offsets for the parasagittal stacks, the midpoint of the
    left/right subarticular centres for the axial stack.
  - ``coords`` (reference): the RSNA coordinate of the same output; the axial
    stack uses the midpoint of the left/right subarticular coordinates and the
    axial block the annotator worked on. A missing coordinate leaves that stack
    missing; the localizer is never used to fill it.

* Sagittal stacks: the slice nearest the centre plus ``neighbours`` adjacent
  slices either side, cut with the Task 4/6 code (``crop_at``), so they are the
  Task 6 / Task 4 crops of the canal and foramen outputs.

* Axial stack: axial series often hold several blocks at different angles (disc-
  angled stacks). Slices are grouped into blocks (one orientation, regular
  spacing, ``axial_blocks``). For the nnU-Net pathway the block is chosen among
  those with a slice within ``axial_max_mm`` of the centre: the most parallel to
  the disc (smallest angle between the block normal and the level's S-I axis),
  ties within ``angle_tie_deg`` broken by the nearer slice. The stack is the
  nearest slice in that block and its neighbours **from the same block only**;
  where the block runs out, its edge slice is repeated. No block within reach:
  "no axial coverage", and Stage 2 masks the axial branch for that level.
"""
from __future__ import annotations

import numpy as np

from .coords_crops import crop_window, sample_square

STACKS = ("sag_t2_mid", "sag_t1_left", "sag_t1_right", "ax_t2")
STACK_SEQUENCE = {"sag_t2_mid": "sag_t2", "sag_t1_left": "sag_t1", "sag_t1_right": "sag_t1",
                  "ax_t2": "ax_t2"}
# the conditions whose centre (nnU-Net) or coordinate (reference) places each stack
STACK_CONDITIONS = {"sag_t2_mid": ("spinal_canal_stenosis",),
                    "sag_t1_left": ("left_neural_foraminal_narrowing",),
                    "sag_t1_right": ("right_neural_foraminal_narrowing",),
                    "ax_t2": ("left_subarticular_stenosis", "right_subarticular_stenosis")}
SOURCES = ("nnunet", "coords")

F_NO_AXIAL = "no axial coverage"
F_NO_COORD = "no reference coordinate"
F_NO_TARGET = "no target series"
F_OUTSIDE = "centre outside image"


def stack_key(level: str, stack: str, source: str) -> str:
    return f"{level}__{stack}__{source}"


def _iops(series) -> np.ndarray:
    return series.iops if series.iops is not None else np.tile(series.iop, (len(series.ipp), 1))


def _normal(iop) -> np.ndarray:
    iop = np.asarray(iop, float)
    n = np.cross(iop[:3], iop[3:])
    return n / np.linalg.norm(n)


def axial_blocks(series, gap_factor: float = 1.6, atol: float = 1e-3) -> list[list[int]]:
    """Slice indices of a series grouped into blocks: one orientation each, sorted
    along that orientation's normal, and split where a gap exceeds ``gap_factor``
    times the block's median gap (two parallel blocks far apart)."""
    iops = _iops(series)
    groups: list[tuple[np.ndarray, list[int]]] = []
    for k in range(len(series.ipp)):
        for g in groups:
            if np.allclose(g[0], iops[k], atol=atol):
                g[1].append(k)
                break
        else:
            groups.append((iops[k], [k]))
    out = []
    for iop, idx in groups:
        pos = np.asarray(series.ipp)[idx] @ _normal(iop)
        order = np.argsort(pos, kind="stable")
        idx = [idx[i] for i in order]
        pos = pos[order]
        gaps = np.diff(pos)
        pos_gaps = gaps[gaps > 1e-3]
        med = float(np.median(pos_gaps)) if len(pos_gaps) else 0.0
        cur = [idx[0]]
        for j in range(1, len(idx)):
            if med > 0 and gaps[j - 1] > gap_factor * med:
                out.append(cur)
                cur = []
            cur.append(idx[j])
        out.append(cur)
    return out


def plane_distance(series, k: int, point) -> float:
    """Unsigned distance (mm) of a patient point from slice k's plane."""
    return abs(float((np.asarray(point, float) - series.ipp[k]) @ _normal(_iops(series)[k])))


def block_angle_deg(series, block: list[int], axis) -> float:
    """Angle between the block's slice normal and an axis (degrees, 0-90)."""
    n = _normal(_iops(series)[block[0]])
    a = np.asarray(axis, float)
    c = abs(float(n @ a)) / float(np.linalg.norm(a))
    return float(np.degrees(np.arccos(min(1.0, c))))


def block_stack(block: list[int], centre_pos: int, neighbours: int) -> tuple[list[int], int]:
    """Slice indices for a stack centred at block[centre_pos], neighbours from the
    same block only, the edge slice repeated where the block runs out."""
    n = len(block)
    out, rep = [], 0
    for o in range(-neighbours, neighbours + 1):
        j = centre_pos + o
        rep += not (0 <= j < n)
        out.append(block[min(max(j, 0), n - 1)])
    return out, rep


def choose_axial(candidates, point, si_axis, max_mm: float, tie_deg: float, gap_factor: float = 1.6):
    """Pick the axial block for a level.

    candidates: list of (series_id, series). point: centre in patient mm. si_axis:
    the level's S-I unit vector (None: rank by distance only). Returns a dict
    (series_id, series, block, centre_pos, dist_mm, angle_deg) or None if no block
    has a slice within ``max_mm`` of the point.
    """
    opts = []
    for sid, st in candidates:
        for b in axial_blocks(st, gap_factor):
            d = [plane_distance(st, k, point) for k in b]
            j = int(np.argmin(d))
            if d[j] > max_mm:
                continue
            ang = block_angle_deg(st, b, si_axis) if si_axis is not None else 0.0
            opts.append(dict(series_id=sid, series=st, block=b, centre_pos=j, dist_mm=float(d[j]),
                             angle_deg=ang))
    if not opts:
        return None
    best_ang = min(o["angle_deg"] for o in opts)
    near = [o for o in opts if o["angle_deg"] <= best_ang + tie_deg]
    return min(near, key=lambda o: o["dist_mm"])


def block_of(series, k: int, gap_factor: float = 1.6) -> tuple[list[int], int]:
    """The block holding slice k, and k's position in it."""
    for b in axial_blocks(series, gap_factor):
        if k in b:
            return b, b.index(k)
    raise KeyError(k)


def cut_stack(series, volume01, indices, point, half_mm: float, out_px: int):
    """uint8 [len(indices), out_px, out_px]: each slice sampled around the point's own
    projection onto that slice (index None: blank). Also the window geometry on the
    centre slice."""
    from .seg_crops import project_to_slice

    H, W = series.image_shape
    sp = tuple(series.pixel_spacing)
    mid = indices[len(indices) // 2]
    cx, cy = project_to_slice(series, mid, point)
    g = crop_window(cx, cy, H, W, sp, half_mm)
    stack = np.zeros((len(indices), out_px, out_px), np.float32)
    if volume01 is not None:
        for i, j in enumerate(indices):
            if j is None:
                continue
            x, y = project_to_slice(series, j, point)
            stack[i] = sample_square(volume01[j], x, y, sp, half_mm, out_px)
    return np.round(np.clip(stack, 0, 1) * 255).astype(np.uint8), g, (cx, cy)


def plane_line_on_slice(sag, k: int, ax, j: int, centre=None, half_mm: float | None = None):
    """Where axial slice j of series ``ax`` cuts sagittal slice k of ``sag``: two
    (x, y) pixel points on the sagittal slice, at its left and right edges, or (with
    ``centre`` and ``half_mm``) ``half_mm`` either side of the point of the line
    nearest the centre's projection. None if the planes are parallel."""
    iop = _iops(sag)[k]
    r, c = np.asarray(iop[:3], float), np.asarray(iop[3:], float)
    dr, dc = sag.pixel_spacing
    n = _normal(_iops(ax)[j])
    o = sag.ipp[k] - ax.ipp[j]
    a, b, c0 = float(r @ n) * dc, float(c @ n) * dr, float(o @ n)
    if abs(b) < 1e-9:
        return None
    W = sag.image_shape[1]
    ends = [np.array([x, -(a * x + c0) / b]) for x in (0.0, float(W - 1))]
    if centre is None or half_mm is None:
        return [tuple(e) for e in ends]
    from .seg_crops import project_to_slice
    q = np.array(project_to_slice(sag, k, centre))
    u = ends[1] - ends[0]
    u /= np.linalg.norm(u)
    foot = ends[0] + ((q - ends[0]) @ u) * u
    mm_per_px = float(np.hypot(u[0] * dc, u[1] * dr))
    h = half_mm / mm_per_px
    return [tuple(foot - h * u), tuple(foot + h * u)]


LEVEL_COLOURS = {"l1_l2": "#e6194b", "l2_l3": "#f58231", "l3_l4": "#ffe119", "l4_l5": "#3cb44b",
                 "l5_s1": "#4363d8"}


def scout_panel(images_root, rows, half_mm: float):
    """A scout for one study and pathway: the middle level's midline sag T2 centre
    slice with each level's axial centre slice drawn over the crop's +/-half_mm.
    ``rows``: that study's stack_manifest rows for one source. None without a
    midline stack."""
    from .dicom_io import normalise
    from .seg_crops import load_series_any_shape

    mid = rows[(rows["stack"] == "sag_t2_mid") & (rows.status == "ok")]
    if mid.empty:
        return None
    ref = mid.iloc[len(mid) // 2]
    s = int(ref.study_id)
    sag = load_series_any_shape(images_root, s, int(ref.series_id))[int(ref.stack_no)]
    k = int(ref.slice_index)
    lines = []
    for r in rows[(rows["stack"] == "ax_t2") & (rows.status == "ok")].itertuples():
        ax = load_series_any_shape(images_root, s, int(r.series_id), read_pixels=False)[int(r.stack_no)]
        seg = plane_line_on_slice(sag, k, ax, int(r.slice_index),
                                  np.array([r.centre_x_mm, r.centre_y_mm, r.centre_z_mm]), half_mm)
        if seg:
            lines.append((seg, r.level.replace("_", "-").upper(), LEVEL_COLOURS[r.level]))
    return dict(image=normalise(sag.volume)[k], lines=lines,
                label=f"{s}: sag T2 slice {k + 1}, axial centre slices")
