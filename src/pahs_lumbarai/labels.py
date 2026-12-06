"""train.csv -> 25 outputs on the 0/1/2 scale, -1 where not annotated."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import IGNORE_INDEX, LABEL_COLS, LABEL_MAP


def load_labels(train_csv) -> pd.DataFrame:
    """Read the competition train.csv and map grades to integers.

    Returns a frame with ``study_id`` (int) and the 25 label columns as int8,
    using -1 for missing. Row order is the file's order, which the split
    depends on, so nothing here sorts or deduplicates silently.
    """
    raw = pd.read_csv(train_csv)
    missing = [c for c in ["study_id", *LABEL_COLS] if c not in raw.columns]
    if missing:
        raise ValueError(f"train.csv is missing columns: {missing}")
    return map_labels(raw)


def map_labels(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"study_id": raw["study_id"].astype(int).values})
    if out["study_id"].duplicated().any():
        raise ValueError("train.csv has duplicate study_id rows")
    for col in LABEL_COLS:
        vals = raw[col]
        unknown = set(vals.dropna().unique()) - set(LABEL_MAP)
        if unknown:
            # Guards against a four-grade file or a typo; the scale is fixed.
            raise ValueError(f"{col}: unexpected grade values {sorted(unknown)}")
        out[col] = vals.map(LABEL_MAP).fillna(IGNORE_INDEX).astype(np.int8)
    return out


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    """[n_studies, 25] int64 array, -1 for missing."""
    return df[LABEL_COLS].to_numpy(dtype=np.int64)


def class_weights(df: pd.DataFrame) -> np.ndarray:
    """Pooled inverse-frequency weights, total / (3 * count_k), as in LumbarNet-25."""
    y = label_matrix(df).ravel()
    y = y[y != IGNORE_INDEX]
    counts = np.bincount(y, minlength=3).astype(float)
    counts[counts == 0] = 1.0
    return counts.sum() / (3 * counts)


def label_summary(df: pd.DataFrame) -> dict:
    y = label_matrix(df)
    ann = y != IGNORE_INDEX
    return {
        "n_studies": int(len(df)),
        "n_annotated": int(ann.sum()),
        "n_per_class": np.bincount(y[ann], minlength=3).tolist(),
        "n_severe": int((y == 2).sum()),
    }
