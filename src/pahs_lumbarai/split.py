"""Seed-42 70/15/15 patient split, rebuilt exactly as LumbarNet-25 did it.

The algorithm is copied from make_patient_split() in the LumbarNet-25
train.py: take study_id.unique() in train.csv order, permute with
np.random.default_rng(42), test = first int(n*0.15), validation = the next
int(n*0.15), train = the rest. Changing any of that (sorting the IDs, a
different RNG, rounding) gives a different split, so don't.

The split is saved as a manifest CSV (study_id, partition). Later phases read
the manifest, not train.csv, and get study IDs through ``studies()``, which
refuses the test partition unless the caller says so explicitly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import (EXPECTED_SEVERE_COUNTS, EXPECTED_SPLIT_SIZES,
                        EXPECTED_TEST_ANNOTATED, SPLIT_SEED, TEST_FRAC, VAL_FRAC)

PARTITIONS = ("train", "val", "test")


class TestSetAccessError(RuntimeError):
    """Raised when code asks for test IDs without allow_test=True."""

    __test__ = False  # not a pytest class


def make_split(study_ids, val_frac: float = VAL_FRAC, test_frac: float = TEST_FRAC,
               seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Return a manifest with columns study_id, partition, in train.csv order.

    ``study_ids`` must be in train.csv row order.
    """
    unique_studies = pd.Series(study_ids).astype(int).unique()
    shuffled = np.random.default_rng(seed).permutation(unique_studies)
    n_total = len(shuffled)
    n_val = int(n_total * val_frac)
    n_test = int(n_total * test_frac)

    part = {}
    for s in shuffled[:n_test]:
        part[int(s)] = "test"
    for s in shuffled[n_test:n_test + n_val]:
        part[int(s)] = "val"
    for s in shuffled[n_test + n_val:]:
        part[int(s)] = "train"

    manifest = pd.DataFrame({"study_id": [int(s) for s in unique_studies]})
    manifest["partition"] = manifest["study_id"].map(part)
    assert_no_leakage(manifest)
    return manifest


def assert_no_leakage(manifest: pd.DataFrame) -> None:
    if manifest["partition"].isna().any():
        raise AssertionError("Some studies have no partition")
    if manifest["study_id"].duplicated().any():
        dup = manifest.loc[manifest["study_id"].duplicated(keep=False)]
        raise AssertionError(f"Leakage: studies in more than one partition:\n{dup}")
    sets = {p: set(manifest.loc[manifest.partition == p, "study_id"]) for p in PARTITIONS}
    for i, a in enumerate(PARTITIONS):
        for b in PARTITIONS[i + 1:]:
            overlap = sets[a] & sets[b]
            if overlap:
                raise AssertionError(f"Leakage: {len(overlap)} studies in both {a} and {b}")


def studies(manifest: pd.DataFrame, partition: str, allow_test: bool = False) -> list[int]:
    """Study IDs in one partition. The test partition needs allow_test=True."""
    if partition not in PARTITIONS:
        raise ValueError(partition)
    if partition == "test" and not allow_test:
        raise TestSetAccessError(
            "Test IDs requested without allow_test=True. The test set is for final "
            "metrics only (metrics.py at the end of a phase).")
    return manifest.loc[manifest.partition == partition, "study_id"].astype(int).tolist()


def save_manifest(manifest: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)
    return path


def load_manifest(path) -> pd.DataFrame:
    m = pd.read_csv(path)
    m["study_id"] = m["study_id"].astype(int)
    assert_no_leakage(m)
    return m


def check_split(manifest: pd.DataFrame, labels: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Task 2 checks against the published LumbarNet-25 split.

    Returns (name, passed, detail) tuples. Labels must be the mapped frame
    from labels.load_labels().
    """
    from .constants import LABEL_COLS

    sizes = manifest.partition.value_counts().to_dict()
    lab = labels.set_index("study_id").loc[manifest.study_id, LABEL_COLS].to_numpy()
    part = manifest.partition.to_numpy()
    severe = {p: int((lab[part == p] == 2).sum()) for p in PARTITIONS}
    test_ann = int((lab[part == "test"] >= 0).sum())

    checks = [
        ("Split sizes 1,383 / 296 / 296",
         all(sizes.get(p, 0) == EXPECTED_SPLIT_SIZES[p] for p in PARTITIONS),
         f"got {[sizes.get(p, 0) for p in PARTITIONS]}"),
        ("Severe labels per partition 2,146 / 438 / 505",
         all(severe[p] == EXPECTED_SEVERE_COUNTS[p] for p in PARTITIONS),
         f"got {[severe[p] for p in PARTITIONS]}"),
        ("Test set has 7,285 annotated labels", test_ann == EXPECTED_TEST_ANNOTATED,
         f"got {test_ann}"),
    ]
    try:
        assert_no_leakage(manifest)
        checks.append(("No patient in two partitions", True, ""))
    except AssertionError as e:
        checks.append(("No patient in two partitions", False, str(e)))
    return checks
