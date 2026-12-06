"""DICOM series lookup and loading.

Lesson from LumbarNet-25: InstanceNumber does not reliably follow anatomy
across vendors. Here a series is chosen by its description
(train_series_descriptions.csv) and its slices are ordered by physical
position: ImagePositionPatient projected onto the slice normal from
ImageOrientationPatient. InstanceNumber is kept only to locate the slice a
coordinate annotation refers to.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SEQUENCES = {
    "sag_t1": "Sagittal T1",
    "sag_t2": "Sagittal T2/STIR",
    "ax_t2": "Axial T2",
}


@dataclass
class Series:
    study_id: int
    series_id: int
    description: str
    volume: np.ndarray            # [n_slices, H, W] float32, sorted by position
    positions: np.ndarray         # [n_slices] mm along the slice normal
    ipp: np.ndarray               # [n_slices, 3] ImagePositionPatient
    iop: np.ndarray               # [6] ImageOrientationPatient (first slice)
    pixel_spacing: tuple          # (row mm, col mm)
    instance_numbers: np.ndarray  # [n_slices] in sorted order
    files: list
    iops: np.ndarray | None = None    # [n_slices, 6] per slice; axial series can hold tilted blocks
    image_shape: tuple | None = None  # (rows, cols) from the header, set even without pixels

    @property
    def normal(self) -> np.ndarray:
        return slice_normal(self.iop)

    def index_of_instance(self, instance_number: int) -> int:
        hits = np.nonzero(self.instance_numbers == int(instance_number))[0]
        if len(hits) != 1:
            raise KeyError(f"instance {instance_number} found {len(hits)} times in "
                           f"{self.study_id}/{self.series_id}")
        return int(hits[0])

    def nearest_index(self, position_mm: float) -> int:
        return int(np.argmin(np.abs(self.positions - position_mm)))


def load_descriptions(path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["study_id"] = d.study_id.astype(int)
    d["series_id"] = d.series_id.astype(int)
    return d


def series_for(descriptions: pd.DataFrame, study_id: int, sequence: str) -> list[int]:
    """All series IDs of one sequence ('sag_t1', 'sag_t2', 'ax_t2') in a study.

    A study can have more than one axial T2 series (stacked blocks); callers
    decide which to use, usually the one containing the level.
    """
    desc = SEQUENCES[sequence]
    m = (descriptions.study_id == int(study_id)) & (descriptions.series_description == desc)
    return descriptions.loc[m, "series_id"].astype(int).tolist()


def slice_normal(iop) -> np.ndarray:
    iop = np.asarray(iop, dtype=float)
    n = np.cross(iop[:3], iop[3:])
    return n / (np.linalg.norm(n) + 1e-12)


def load_series(images_root, study_id: int, series_id: int, description: str = "",
                read_pixels: bool = True, keep_shape: tuple | None = None) -> Series:
    """Read one series, slices sorted by position along the slice normal.

    A few series mix slice sizes. By default that raises; with ``keep_shape``
    = (rows, cols) only slices of that size are kept (callers pass the size of
    the slice they need, so the annotated slice is never dropped).
    """
    import pydicom

    d = Path(images_root) / str(int(study_id)) / str(int(series_id))
    files = sorted(d.glob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"no DICOM files in {d}")
    recs = []
    for f in files:
        ds = pydicom.dcmread(f, stop_before_pixels=not read_pixels)
        ipp = np.array(ds.ImagePositionPatient, dtype=float)
        iop = np.array(ds.ImageOrientationPatient, dtype=float)
        img = None
        if read_pixels:
            img = ds.pixel_array.astype(np.float32)
            img = img * float(getattr(ds, "RescaleSlope", 1)) + float(getattr(ds, "RescaleIntercept", 0))
        recs.append(dict(f=f, ipp=ipp, iop=iop, inst=int(getattr(ds, "InstanceNumber", -1)),
                         sp=tuple(float(v) for v in ds.PixelSpacing), img=img,
                         shape=(int(ds.Rows), int(ds.Columns))))
    if keep_shape is not None:
        recs = [r for r in recs if r["shape"] == tuple(keep_shape)]
        if not recs:
            raise ValueError(f"no slices of shape {keep_shape} in {d}")
    shapes = {r["shape"] for r in recs}
    if len(shapes) != 1:
        raise ValueError(f"mixed slice shapes {shapes} in {d}")
    normal = slice_normal(recs[0]["iop"])
    for r in recs:
        r["pos"] = float(r["ipp"] @ normal)
    recs.sort(key=lambda r: r["pos"])
    vol = np.stack([r["img"] for r in recs]) if read_pixels else None
    return Series(
        study_id=int(study_id), series_id=int(series_id), description=description,
        volume=vol, positions=np.array([r["pos"] for r in recs]),
        ipp=np.stack([r["ipp"] for r in recs]), iop=recs[0]["iop"],
        pixel_spacing=recs[0]["sp"], instance_numbers=np.array([r["inst"] for r in recs]),
        files=[r["f"] for r in recs],
        iops=np.stack([r["iop"] for r in recs]), image_shape=recs[0]["shape"],
    )


def pixel_to_patient(series: Series, idx: int, x: float, y: float) -> np.ndarray:
    """(col x, row y) on slice idx -> patient coordinates in mm."""
    iop = series.iops[idx] if series.iops is not None else series.iop
    row_dir, col_dir = iop[:3], iop[3:]
    dr, dc = series.pixel_spacing
    return series.ipp[idx] + x * dc * row_dir + y * dr * col_dir


def patient_to_pixel(series: Series, point: np.ndarray) -> tuple[int, float, float]:
    """Patient mm -> (nearest slice index, col x, row y) in that slice."""
    iop = series.iop
    row_dir, col_dir = iop[:3], iop[3:]
    idx = series.nearest_index(float(np.asarray(point) @ series.normal))
    v = np.asarray(point) - series.ipp[idx]
    dr, dc = series.pixel_spacing
    return idx, float(v @ row_dir / dc), float(v @ col_dir / dr)


def normalise(volume: np.ndarray, lo: float = 1, hi: float = 99) -> np.ndarray:
    """Percentile clip to [0, 1], per series."""
    a, b = np.percentile(volume, [lo, hi])
    return np.clip((volume - a) / (b - a + 1e-8), 0, 1).astype(np.float32)
