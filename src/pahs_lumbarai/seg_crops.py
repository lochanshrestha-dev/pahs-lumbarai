"""Task 6: crops from nnU-Net disc centroids, same format as coords_crops.

Pathway (PI, 9 Dec 2026, option A):

1. The frozen Task 5 nnU-Net segments every sagittal series (T1 and T2/STIR).
   Each series is turned into a volume in LPS axis order first, exactly as
   SPIDER was for training (``series_to_image``).
2. Per series, the centroid of each label in patient millimetres.
3. Per level, a local frame aligned to the segmented spine (``level_frame``):
   S-I along the line joining the vertebrae above and below the disc, L-R the
   patient's left axis made orthogonal to it, A-P completing the frame.
4. The crop centre for each output (condition x level) is the disc centroid
   plus a fixed offset in that frame. The offsets are learned once, on the
   train partition, as the median of (RSNA coordinate - disc centroid) per
   output (``learn_offsets``); they are then frozen and used unchanged on
   validation, test and PAHS. No individual patient's coordinate is ever used
   to place that patient's crop.
5. The crop is cut on the series of the condition's sequence (canal: sag T2,
   foramina: sag T1, subarticular: axial T2), on the slice nearest the centre,
   with the Task 4 crop code (``crop_window``, ``sample_square``,
   ``neighbour_indices``).

The disc centroid for an output comes from the sagittal series named in
CENTROID_SEQUENCE (the other sagittal series if that one is missing).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CONDITIONS, LEVELS
from .coords_crops import EXPECTED_SEQUENCE, crop_window, neighbour_indices, sample_square
from .nnunet import spider

SOURCE = "nnunet"

# disc label (Task 5 target classes) per RSNA level, and its vertebrae
DISC_OF_LEVEL = dict(zip(LEVELS, spider.DISCS))          # l1_l2 -> 6 ... l5_s1 -> 10
TARGET_SEQUENCE = dict(EXPECTED_SEQUENCE)                # where each condition's crop is cut
CENTROID_SEQUENCE = {                                    # which sagittal series gives the centroid
    "spinal_canal_stenosis": "sag_t2",
    "left_neural_foraminal_narrowing": "sag_t1",
    "right_neural_foraminal_narrowing": "sag_t1",
    "left_subarticular_stenosis": "sag_t2",
    "right_subarticular_stenosis": "sag_t2",
}
OTHER_SAGITTAL = {"sag_t1": "sag_t2", "sag_t2": "sag_t1"}

# failure types (Task 6 check)
F_NO_SERIES = "no sagittal series segmented"
F_NO_DISC = "no disc found"
F_LEVEL_SHIFT = "level shift"
F_FAR = "distance over threshold"
F_NO_TARGET = "no target series"
F_NO_OFFSET = "no offset learned for this output"


# ---------------------------------------------------------------- volumes
def series_to_image(series, orient: bool = True):
    """A dicom_io.Series (pixels loaded) as a SimpleITK image in LPS axis order
    (``orient=False``: in the series' own (slice, row, col) order, for mapping a
    label map back onto the DICOM slices).

    Array axes of the series are (slice, row, col). Columns run along
    IOP[:3], rows along IOP[3:], slices along the normal. Returns (image,
    geometry dict with the slice gap and how far the slices depart from a
    regular grid; a large departure is flagged, not corrected).
    """
    import SimpleITK as sitk

    iop = np.asarray(series.iop, float)
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)
    normal /= np.linalg.norm(normal)
    n = len(series.positions)
    gaps = np.diff(series.positions) if n > 1 else np.array([1.0])
    gap = float(np.median(gaps)) if n > 1 else 1.0
    dr, dc = series.pixel_spacing
    img = sitk.GetImageFromArray(np.asarray(series.volume, np.float32))
    img.SetSpacing((float(dc), float(dr), max(gap, 1e-3)))
    img.SetOrigin(tuple(float(v) for v in series.ipp[0]))
    img.SetDirection(tuple(np.column_stack([row_dir, col_dir, normal]).ravel().tolist()))
    # departure of each slice's IPP from the regular grid the image assumes
    expected = series.ipp[0] + np.outer(np.arange(n) * gap, normal)
    dev = float(np.abs(series.ipp - expected).max()) if n else 0.0
    tilt = 0.0
    if series.iops is not None:
        tilt = float(np.abs(series.iops - iop).max())
    geom = {"n_slices": n, "slice_gap_mm": round(gap, 3),
            "gap_spread_mm": round(float(gaps.max() - gaps.min()), 3) if n > 1 else 0.0,
            "max_ipp_dev_mm": round(dev, 3), "max_iop_diff": round(tilt, 4),
            "regular_grid": bool(dev <= 1.0 and tilt <= 1e-3)}
    return (sitk.DICOMOrient(img, "LPS") if orient else img), geom


def mask_on_series(seg_img, series) -> np.ndarray:
    """An nnU-Net label map (LPS) resampled onto the series' own grid: uint8 array
    (slice, row, col) aligned with ``series.volume``."""
    import SimpleITK as sitk

    ref, _ = series_to_image(series, orient=False)
    out = sitk.Resample(seg_img, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(out)


def project_to_slice(series, k: int, point) -> tuple[float, float]:
    """(col x, row y) of a patient-mm point projected onto slice k."""
    iop = series.iops[k] if series.iops is not None else series.iop
    v = np.asarray(point, float) - series.ipp[k]
    dr, dc = series.pixel_spacing
    return float(v @ iop[:3] / dc), float(v @ iop[3:] / dr)


def label_centroids(seg_img, labels=range(1, 14)) -> dict:
    """{label: (centroid in patient mm as np.array(3), voxel count)} for labels present."""
    import SimpleITK as sitk

    arr = sitk.GetArrayFromImage(seg_img)
    out = {}
    for lab in labels:
        idx = np.argwhere(arr == lab)                      # (z, y, x)
        if len(idx) == 0:
            continue
        c = idx.mean(axis=0)[::-1]                         # (x, y, z) continuous index
        p = np.array(seg_img.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in c)))
        out[int(lab)] = (p, int(len(idx)))
    return out


# ---------------------------------------------------------------- frames and offsets
def level_frame(cents: dict, disc: int) -> np.ndarray | None:
    """3x3 matrix whose rows are the local (L-R, A-P, S-I) unit vectors at this disc,
    in LPS patient coordinates (+x left, +y posterior, +z superior).

    S-I points from the vertebra below to the vertebra above (from the disc to L5 at
    L5-S1, where SPIDER has no S1). None if the disc or both vertebrae are missing.
    """
    if disc not in cents:
        return None
    above, below = spider.DISC_NEIGHBOURS[disc]
    pa = cents[above][0] if above in cents else None
    pb = cents[below][0] if below is not None and below in cents else None
    pd_ = cents[disc][0]
    if pa is not None and pb is not None:
        si = pa - pb
    elif pa is not None:
        si = pa - pd_
    elif pb is not None:
        si = pd_ - pb
    else:
        return None
    if np.linalg.norm(si) < 1e-6:
        return None
    si = si / np.linalg.norm(si)
    if si[2] < 0:                       # superior must be +z in LPS
        si = -si
    lr = np.array([1.0, 0.0, 0.0]) - si[0] * si
    lr /= np.linalg.norm(lr)
    ap = np.cross(si, lr)
    if ap[1] < 0:                       # posterior must be +y
        ap = -ap
    return np.vstack([lr, ap, si])


def to_local(frame: np.ndarray, origin, point) -> np.ndarray:
    return frame @ (np.asarray(point, float) - np.asarray(origin, float))


def from_local(frame: np.ndarray, origin, local) -> np.ndarray:
    return np.asarray(origin, float) + frame.T @ np.asarray(local, float)


def learn_offsets(rows: pd.DataFrame) -> pd.DataFrame:
    """Median local offset (L-R, A-P, S-I mm) of the coordinate from the disc centroid,
    per output. ``rows`` has columns output, off_lr, off_ap, off_si (train only)."""
    g = rows.groupby("output")
    med = g[["off_lr", "off_ap", "off_si"]].median()
    iqr = g[["off_lr", "off_ap", "off_si"]].quantile(0.75) - g[["off_lr", "off_ap", "off_si"]].quantile(0.25)
    iqr.columns = [f"iqr_{c[4:]}" for c in iqr.columns]
    out = pd.concat([med, iqr, g.size().rename("n")], axis=1).reset_index()
    out["condition"] = out.output.str.rsplit("_", n=2).str[0]
    out["level"] = out.output.str.split("_").str[-2:].str.join("_")
    return out


def centre_for(cents: dict, output: str, offsets: dict):
    """Predicted crop centre (patient mm) for one output from one series' centroids,
    or (None, failure). ``offsets``: {output: np.array([lr, ap, si])}."""
    if output not in offsets:
        return None, F_NO_OFFSET
    level = "_".join(output.split("_")[-2:])
    disc = DISC_OF_LEVEL[level]
    if disc not in cents:
        return None, F_NO_DISC
    frame = level_frame(cents, disc)
    if frame is None:
        return None, F_NO_DISC
    return from_local(frame, cents[disc][0], offsets[output]), None


def nearest_level(cents: dict, condition: str, point, offsets: dict):
    """Level whose predicted centre for this condition is nearest to ``point``, and
    the distance. Used to detect level shifts."""
    best, dist = None, np.inf
    for lv in LEVELS:
        c, _ = centre_for(cents, f"{condition}_{lv}", offsets)
        if c is None:
            continue
        d = float(np.linalg.norm(c - np.asarray(point, float)))
        if d < dist:
            best, dist = lv, d
    return best, dist


# ---------------------------------------------------------------- slices
def nearest_slice(series, point) -> tuple[int, float, float, float]:
    """(slice index, col x, row y, distance of the point from that slice's plane, mm).

    Each slice is tested with its own orientation, so a series holding several
    tilted blocks (disc-angled axial stacks) is handled.
    """
    p = np.asarray(point, float)
    iops = series.iops if series.iops is not None else np.tile(series.iop, (len(series.ipp), 1))
    best = (None, np.inf)
    for k in range(len(series.ipp)):
        n = np.cross(iops[k][:3], iops[k][3:])
        n = n / np.linalg.norm(n)
        d = abs(float((p - series.ipp[k]) @ n))
        if d < best[1]:
            best = (k, d)
    k, d = best
    v = p - series.ipp[k]
    dr, dc = series.pixel_spacing
    return int(k), float(v @ iops[k][:3] / dc), float(v @ iops[k][3:] / dr), float(d)


def crop_at(series, volume01, idx: int, x: float, y: float, half_mm: float, out_px: int,
            neighbours: int):
    """Task 4 crop at (slice idx, x, y): uint8 [2*neighbours+1, out_px, out_px], window
    geometry, and the number of neighbour slices clipped."""
    H, W = series.image_shape
    sp = tuple(series.pixel_spacing)
    g = crop_window(x, y, H, W, sp, half_mm)
    nb, n_clipped = neighbour_indices(series, idx, neighbours)
    arr = None
    if volume01 is not None:
        stack = np.zeros((len(nb), out_px, out_px), np.float32)
        for k, j in enumerate(nb):
            if j is not None:
                stack[k] = sample_square(volume01[j], x, y, sp, half_mm, out_px)
        arr = np.round(np.clip(stack, 0, 1) * 255).astype(np.uint8)
    return arr, g, n_clipped


def load_series_any_shape(images_root, study_id: int, series_id: int, read_pixels=True) -> list:
    """All slices of a series as one Series per matrix size (most series have one)."""
    from .dicom_io import load_series

    try:
        return [load_series(images_root, study_id, series_id, read_pixels=read_pixels)]
    except ValueError as e:
        if "mixed slice shapes" not in str(e):
            raise
    import pydicom

    d = Path(images_root) / str(int(study_id)) / str(int(series_id))
    shapes = set()
    for f in d.glob("*.dcm"):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        shapes.add((int(ds.Rows), int(ds.Columns)))
    return [load_series(images_root, study_id, series_id, read_pixels=read_pixels, keep_shape=s)
            for s in sorted(shapes)]


def main_stack(stacks: list):
    """The stack with the most slices (used for segmentation of a mixed-size series)."""
    return max(stacks, key=lambda s: len(s.positions))


# ---------------------------------------------------------------- centroid tables
def pick_series(cent: pd.DataFrame) -> dict:
    """{(study, sequence): series_id} choosing, per study and sagittal sequence, the
    series with the most discs found (then the most disc voxels)."""
    discs = cent[cent.label.isin(spider.DISCS)]
    score = discs.groupby(["study_id", "sequence", "series_id"]).agg(n=("label", "nunique"),
                                                                     v=("n_vox", "sum"))
    score = score.reset_index().sort_values(["n", "v"], ascending=False)
    best = score.drop_duplicates(["study_id", "sequence"])
    return {(int(r.study_id), r.sequence): int(r.series_id) for r in best.itertuples()}


def cent_dicts(cent: pd.DataFrame) -> dict:
    out = {}
    for (st, se), g in cent[cent.status == "ok"].groupby(["study_id", "series_id"]):
        out[(int(st), int(se))] = {int(r.label): (np.array([r.x, r.y, r.z]), int(r.n_vox))
                                   for r in g.itertuples()}
    return out


def centroid_source(study, condition, chosen):
    seq = CENTROID_SEQUENCE[condition]
    for s in (seq, OTHER_SAGITTAL[seq]):
        if (study, s) in chosen:
            return s, chosen[(study, s)]
    return None, None


def case_name(study_id: int, series_id: int) -> str:
    return f"{int(study_id)}_{int(series_id)}"


def all_outputs():
    return [f"{c}_{lv}" for c in CONDITIONS for lv in LEVELS]
