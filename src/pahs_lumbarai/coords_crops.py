"""Reference crops from train_label_coordinates.csv (LumbarDISC only, never a localizer).

Each coordinate row gives a study, series, InstanceNumber and an (x, y) pixel
point. The crop is cut on that series, centred on that point:

* the annotated slice is found through its InstanceNumber, then the series is
  handled by physical position (dicom_io sorts by position, never by
  InstanceNumber), so neighbouring slices are anatomical neighbours;
* the crop is a square of +/- ``half_mm`` in millimetres, resampled to
  ``out_px`` x ``out_px`` pixels, on the annotated slice and ``neighbours``
  slices either side;
* nothing is shifted to stay inside the image. Where the square runs past the
  image edge it is filled with 0 and the fraction lost is recorded
  (``clip_frac``), so edge clipping can be reported per level.

Canal points are on sagittal T2, foraminal points on sagittal T1 and
subarticular points on axial T2. The series named in the coordinate file is
used as given; whether its description matches the expected sequence is
recorded, not corrected.

The margin is chosen on validation coverage and the PI's review of the contact
sheets (PI decision, 6 Dec 2026), then locked before Stage 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import COORD_CONDITION_MAP, COORD_LEVEL_MAP, IGNORE_INDEX, LABEL_COLS

SOURCE = "coords"

EXPECTED_SEQUENCE = {
    "spinal_canal_stenosis": "sag_t2",
    "left_neural_foraminal_narrowing": "sag_t1",
    "right_neural_foraminal_narrowing": "sag_t1",
    "left_subarticular_stenosis": "ax_t2",
    "right_subarticular_stenosis": "ax_t2",
}
DESCRIPTION_TO_SEQUENCE = {"Sagittal T1": "sag_t1", "Sagittal T2/STIR": "sag_t2",
                           "Axial T2": "ax_t2"}

# LumbarNet-25 kept rows 20%-80% of the sagittal image (crop_coverage.py in its repo)
OLD_CROP_ROWS = (0.20, 0.80)

MANIFEST_COLS = [
    "study_id", "series_id", "sequence", "series_description", "series_matches_expected",
    "condition", "level", "output", "coord_id", "instance_number", "slice_index",
    "n_slices_series", "x", "y", "rows", "cols", "pixel_spacing_row", "pixel_spacing_col",
    "centre_x_mm", "centre_y_mm", "centre_z_mm", "margin_mm", "out_px", "neighbours",
    "slices_clipped", "in_image", "clip_frac", "old_crop_inside", "source",
    "crop_file", "crop_key", "status",
]


# RSNA placeholder points (PI, 9 Dec 2026): coordinates within this many pixels of the
# top-left corner in both x and y mark no anatomy (8 canal points in train/val, all at
# about (5, 5)). They are treated as missing: no reference crop, not used for the
# Task 6 offsets or distances. The label's grade is kept.
PLACEHOLDER_PX = 6.0


def load_coordinates(path, descriptions: pd.DataFrame | None = None) -> pd.DataFrame:
    """Read the coordinate file and add our names.

    Adds ``coord_id`` (row number in the file, a stable key), ``condition``,
    ``level``, ``output`` (one of LABEL_COLS), ``placeholder`` (a corner point, see
    PLACEHOLDER_PX), ``expected_sequence`` and, if
    descriptions are given, ``series_description`` / ``sequence``.
    """
    raw = pd.read_csv(path)
    unknown_c = set(raw.condition) - set(COORD_CONDITION_MAP)
    unknown_l = set(raw.level) - set(COORD_LEVEL_MAP)
    if unknown_c or unknown_l:
        raise ValueError(f"unexpected coordinate labels: {unknown_c or ''} {unknown_l or ''}")
    df = pd.DataFrame({
        "coord_id": np.arange(len(raw)),
        "study_id": raw.study_id.astype(int).values,
        "series_id": raw.series_id.astype(int).values,
        "instance_number": raw.instance_number.astype(int).values,
        "condition": raw.condition.map(COORD_CONDITION_MAP).values,
        "level": raw.level.map(COORD_LEVEL_MAP).values,
        "x": raw.x.astype(float).values,
        "y": raw.y.astype(float).values,
    })
    df["output"] = df.condition + "_" + df.level
    assert df.output.isin(LABEL_COLS).all()
    df["placeholder"] = (df.x <= PLACEHOLDER_PX) & (df.y <= PLACEHOLDER_PX)
    df["expected_sequence"] = df.condition.map(EXPECTED_SEQUENCE)
    if descriptions is not None:
        d = descriptions[["study_id", "series_id", "series_description"]].drop_duplicates()
        df = df.merge(d, on=["study_id", "series_id"], how="left")
        df["sequence"] = df.series_description.map(DESCRIPTION_TO_SEQUENCE)
    return df


def annotated_targets(labels: pd.DataFrame, study_ids) -> pd.DataFrame:
    """Long frame (study_id, output) of every annotated label (grade != -1)."""
    sub = labels[labels.study_id.isin(set(int(s) for s in study_ids))]
    long = sub.melt(id_vars="study_id", value_vars=LABEL_COLS, var_name="output",
                    value_name="grade")
    long = long[long.grade != IGNORE_INDEX].copy()
    long["study_id"] = long.study_id.astype(int)
    return long.reset_index(drop=True)


def crop_window(x: float, y: float, rows: int, cols: int, spacing: tuple,
                half_mm: float) -> dict:
    """Geometry of a square crop of +/- half_mm around pixel (x, y).

    Pixel centres run 0..cols-1 and 0..rows-1, so the image covers
    [-0.5, cols-0.5] x [-0.5, rows-0.5] in pixel units. Returns the window in
    pixels, whether the point is in the image, and the fraction of the window
    area that falls outside it.
    """
    dr, dc = spacing
    hx, hy = half_mm / dc, half_mm / dr
    x0, x1, y0, y1 = x - hx, x + hx, y - hy, y + hy
    ix = max(0.0, min(x1, cols - 0.5) - max(x0, -0.5))
    iy = max(0.0, min(y1, rows - 0.5) - max(y0, -0.5))
    in_image = bool(-0.5 <= x <= cols - 0.5 and -0.5 <= y <= rows - 0.5)
    return {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "in_image": in_image,
            "clip_frac": float(1.0 - (ix * iy) / ((x1 - x0) * (y1 - y0)))}


def sample_square(image: np.ndarray, x: float, y: float, spacing: tuple, half_mm: float,
                  out_px: int) -> np.ndarray:
    """Bilinear resample of the +/- half_mm square around (x, y) to out_px^2.

    Outside the image is 0. The point sits at the centre of the output.
    """
    from scipy.ndimage import map_coordinates

    dr, dc = spacing
    off = ((np.arange(out_px) + 0.5) / out_px * 2.0 - 1.0) * half_mm      # mm from centre
    rr, cc = np.meshgrid(y + off / dr, x + off / dc, indexing="ij")
    return map_coordinates(image, [rr, cc], order=1, mode="constant", cval=0.0)


def neighbour_indices(series, idx: int, neighbours: int) -> tuple[list, int]:
    """Slice indices idx-k..idx+k in position order. A neighbour outside the
    series, or from a block with a different orientation (axial series can hold
    several tilted stacks), is returned as None and counted as clipped."""
    n = len(series.positions)
    ref = series.iops[idx] if series.iops is not None else None
    out, clipped = [], 0
    for j in range(idx - neighbours, idx + neighbours + 1):
        ok = 0 <= j < n
        if ok and ref is not None and not np.allclose(series.iops[j], ref, atol=1e-3):
            ok = False
        out.append(j if ok else None)
        clipped += not ok
    return out, clipped


def series_crops(series, coords: pd.DataFrame, margins, out_px: int = 128,
                 neighbours: int = 2, volume01: np.ndarray | None = None):
    """Crops for every coordinate row of one loaded series.

    ``coords`` rows must all belong to this series. ``volume01`` is the series
    volume scaled to [0, 1] (dicom_io.normalise); without it only the geometry
    is computed (coverage pass, no pixels).

    Returns (manifest rows, {crop_key: uint8 array [2*neighbours+1, out_px, out_px]}).
    """
    from .dicom_io import pixel_to_patient

    rows_out, arrays = [], {}
    H, W = series.image_shape
    sp = tuple(series.pixel_spacing)
    for r in coords.itertuples(index=False):
        base = dict(study_id=int(r.study_id), series_id=int(r.series_id),
                    sequence=getattr(r, "sequence", None),
                    series_description=getattr(r, "series_description", None),
                    condition=r.condition, level=r.level, output=r.output,
                    coord_id=int(r.coord_id), instance_number=int(r.instance_number),
                    x=float(r.x), y=float(r.y), rows=H, cols=W,
                    pixel_spacing_row=sp[0], pixel_spacing_col=sp[1],
                    n_slices_series=len(series.positions), out_px=out_px,
                    neighbours=neighbours, source=SOURCE)
        base["series_matches_expected"] = bool(base["sequence"] == r.expected_sequence)
        try:
            idx = series.index_of_instance(r.instance_number)
        except KeyError as e:
            for m in margins:
                rows_out.append({**base, "margin_mm": m, "status": f"error: {e}"})
            continue
        centre = pixel_to_patient(series, idx, r.x, r.y)
        nb, n_clipped = neighbour_indices(series, idx, neighbours)
        y_rel = r.y / H
        base.update(slice_index=idx, centre_x_mm=centre[0], centre_y_mm=centre[1],
                    centre_z_mm=centre[2], slices_clipped=n_clipped,
                    old_crop_inside=(bool(OLD_CROP_ROWS[0] <= y_rel <= OLD_CROP_ROWS[1])
                                     if base["sequence"] in ("sag_t1", "sag_t2") else None))
        for m in margins:
            g = crop_window(r.x, r.y, H, W, sp, m)
            key = f"{r.output}__c{int(r.coord_id)}__m{int(m)}"
            row = {**base, "margin_mm": m, "in_image": g["in_image"],
                   "clip_frac": g["clip_frac"], "crop_key": key,
                   "status": "ok" if g["in_image"] else "point outside image"}
            if volume01 is not None:
                stack = np.zeros((len(nb), out_px, out_px), np.float32)
                for k, j in enumerate(nb):
                    if j is not None:
                        stack[k] = sample_square(volume01[j], r.x, r.y, sp, m, out_px)
                arrays[key] = np.round(np.clip(stack, 0, 1) * 255).astype(np.uint8)
            rows_out.append(row)
    return rows_out, arrays


def annotated_shapes(images_root, study_id: int, series_id: int, coords: pd.DataFrame) -> pd.Series:
    """(rows, cols) of each coordinate's annotated slice, read from its header."""
    import pydicom

    d = Path(images_root) / str(int(study_id)) / str(int(series_id))
    cache = {}
    for inst in coords.instance_number.astype(int).unique():
        ds = pydicom.dcmread(d / f"{inst}.dcm", stop_before_pixels=True)
        cache[inst] = (int(ds.Rows), int(ds.Columns))
    return coords.instance_number.astype(int).map(cache)


def process_series(images_root, study_id: int, series_id: int, coords: pd.DataFrame,
                   margins, out_px: int, neighbours: int, crop_dir=None):
    """Load one series (pixels only if crop_dir is given), cut its crops and
    write them to crop_dir/<study>/<series>.npz. Never raises: failures come
    back as manifest rows with an error status."""
    from .dicom_io import load_series, normalise

    read_pixels = crop_dir is not None
    try:
        try:
            groups = [(load_series(images_root, study_id, series_id, read_pixels=read_pixels),
                       coords)]
        except ValueError as e:
            if "mixed slice shapes" not in str(e):
                raise
            # Some series hold stacks of different matrix sizes (seen in axial T2,
            # where the lower levels sit in a second stack). Each coordinate is cut
            # from the stack its own annotated slice belongs to.
            shapes = annotated_shapes(images_root, study_id, series_id, coords)
            groups = [(load_series(images_root, study_id, series_id, read_pixels=read_pixels,
                                   keep_shape=shp), coords[shapes == shp])
                      for shp in sorted(set(shapes))]
        rows, arrays = [], {}
        for s, c in groups:
            vol01 = normalise(s.volume) if read_pixels else None
            r, a = series_crops(s, c, margins, out_px, neighbours, vol01)
            rows += r
            arrays.update(a)
    except Exception as e:  # noqa: BLE001  (one bad series must not stop the run)
        rows = [dict(study_id=int(study_id), series_id=int(series_id), condition=r.condition,
                     level=r.level, output=r.output, coord_id=int(r.coord_id),
                     instance_number=int(r.instance_number), x=float(r.x), y=float(r.y),
                     margin_mm=m, source=SOURCE, status=f"error: {type(e).__name__}: {e}")
                for r in coords.itertuples(index=False) for m in margins]
        return rows
    if read_pixels and arrays:
        f = Path(crop_dir) / str(int(study_id)) / f"{int(series_id)}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **arrays)
        rel = f"{int(study_id)}/{int(series_id)}.npz"
        for row in rows:
            if row.get("crop_key") in arrays:
                row["crop_file"] = rel
    return rows


def coverage_table(targets: pd.DataFrame, manifest: pd.DataFrame,
                   partition_of: dict) -> pd.DataFrame:
    """Per partition x condition x level x margin: how many annotated labels
    have a coordinate, how many got a crop, and how much of the crop is clipped.

    ``targets`` from annotated_targets(); ``manifest`` the crop manifest.
    """
    t = targets.copy()
    t["partition"] = t.study_id.map(partition_of)
    ok = manifest[manifest.status == "ok"]
    rows = []
    for m in sorted(manifest.margin_mm.dropna().unique()):
        okm = ok[ok.margin_mm == m]
        withc = manifest[manifest.coord_id.notna()]
        has_coord = set(zip(withc.study_id, withc.output))
        has_crop = set(zip(okm.study_id, okm.output))
        tt = t.assign(has_coord=[k in has_coord for k in zip(t.study_id, t.output)],
                      has_crop=[k in has_crop for k in zip(t.study_id, t.output)])
        tt["condition"] = tt.output.str.rsplit("_", n=2).str[0]
        tt["level"] = tt.output.str.split("_").str[-2:].str.join("_")
        okm = okm.assign(partition=okm.study_id.map(partition_of))
        for (p, c, lv), g in tt.groupby(["partition", "condition", "level"]):
            cm = okm[(okm.partition == p) & (okm.condition == c) & (okm.level == lv)]
            rows.append(dict(
                partition=p, condition=c, level=lv, margin_mm=m,
                n_annotated=len(g), n_with_coord=int(g.has_coord.sum()),
                n_cropped=int(g.has_crop.sum()),
                pct_cropped=100.0 * g.has_crop.mean(),
                n_crops=len(cm),
                mean_clip_pct=100.0 * cm.clip_frac.mean() if len(cm) else np.nan,
                pct_any_clip=100.0 * (cm.clip_frac > 0).mean() if len(cm) else np.nan,
                pct_clip_over_25=100.0 * (cm.clip_frac > 0.25).mean() if len(cm) else np.nan,
                pct_slices_clipped=100.0 * (cm.slices_clipped > 0).mean() if len(cm) else np.nan,
                pct_old_crop_inside=(100.0 * cm.old_crop_inside.dropna().astype(bool).mean()
                                     if cm.old_crop_inside.notna().any() else np.nan),
            ))
    return pd.DataFrame(rows)
