"""Find the data on Kaggle (or wherever the config points).

Kaggle mounts inputs under slightly different paths depending on how they
were attached, so each finder tries the configured path first, then a short
list of known spellings, then a shallow search. It never walks the DICOM
folders, which would take minutes.
"""
from __future__ import annotations

from pathlib import Path

COMP = "rsna-2024-lumbar-spine-degenerative-classification"
KAGGLE_INPUT = Path("/kaggle/input")
LUMBARDISC_FILES = ["train.csv", "train_label_coordinates.csv", "train_series_descriptions.csv"]
BASELINE_PRED_NAME = "test_set_predictions.csv"


def _first_dir(cands):
    for c in cands:
        if c and Path(c).is_dir():
            return Path(c)
    return None


def find_lumbardisc(explicit: str | None = None) -> Path | None:
    """Folder holding train.csv, the coordinate file and train_images/."""
    cands = [explicit,
             KAGGLE_INPUT / "competitions" / COMP,
             KAGGLE_INPUT / COMP]
    for c in cands:
        if c and (Path(c) / "train.csv").is_file():
            return Path(c)
    if KAGGLE_INPUT.is_dir():
        for pat in ("*/train_label_coordinates.csv", "*/*/train_label_coordinates.csv"):
            hits = sorted(KAGGLE_INPUT.glob(pat))
            if hits:
                return hits[0].parent
    return None


def find_spider(explicit: str | None = None) -> Path | None:
    """SPIDER root: a folder with images/ and masks/ holding .mha volumes."""
    def ok(p: Path) -> bool:
        return (p / "images").is_dir() and (p / "masks").is_dir()

    if explicit and ok(Path(explicit)):
        return Path(explicit)
    if KAGGLE_INPUT.is_dir():
        for depth in ("*", "*/*", "*/*/*", "*/*/*/*"):
            for p in sorted(KAGGLE_INPUT.glob(depth)):
                if "spider" in str(p).lower() and p.is_dir() and ok(p):
                    return p
    return None


def spider_dirs(root: Path) -> tuple[Path, Path]:
    """(images dir, masks dir). Handles the nested images/images, masks/masks
    layout of the Kaggle upload as well as the flat published one."""
    root = Path(root)
    out = []
    for name in ("images", "masks"):
        d = root / name
        if (d / name).is_dir() and not any(d.glob("*.mha")):
            d = d / name
        out.append(d)
    return out[0], out[1]


def find_baseline_predictions(explicit: str | None = None) -> Path | None:
    cands = [explicit,
             KAGGLE_INPUT / "models/drlochanshrestha/lumbarnet-25/pytorch/default/2" / BASELINE_PRED_NAME]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    if KAGGLE_INPUT.is_dir():
        hits = sorted((KAGGLE_INPUT / "models").glob(f"**/{BASELINE_PRED_NAME}")) \
            if (KAGGLE_INPUT / "models").is_dir() else []
        hits += sorted(KAGGLE_INPUT.glob(f"*/{BASELINE_PRED_NAME}"))
        hits += sorted(KAGGLE_INPUT.glob(f"*/*/{BASELINE_PRED_NAME}"))
        if hits:
            return hits[0]
    return None


def lumbardisc_status(root: Path | None) -> dict:
    if root is None:
        return {"found": False}
    st = {"found": True, "root": str(root)}
    for f in LUMBARDISC_FILES:
        st[f] = (root / f).is_file()
    st["train_images"] = (root / "train_images").is_dir()
    return st
