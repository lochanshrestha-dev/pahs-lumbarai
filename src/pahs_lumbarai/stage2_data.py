"""Stage 2 input: one item per study x disc level (Phase 2 Task 1).

An item is the Task 7 bundle of one pathway (source "coords" = reference, or
"nnunet" = localizer) plus the five grades of that level:

  x        float32 [4, 5, 128, 128] in [0, 1]; stacks in slices.STACKS order
           (midline sag T2, left sag T1, right sag T1, axial T2), 5 slices each
  present  bool [4]; a missing stack (typed Task 7 failure) is all zeros
  level    int, index into constants.LEVELS
  y        int64 [5], grades in constants.CONDITIONS order, -1 where not annotated

Augmentation (protocol v5, Section 5): rotation +/-10 degrees and intensity jitter
only, the same transform for the 5 slices of a stack. Never a flip: a flip would
swap left and right unless the labels were swapped with it.

Train and validation only; the test partition needs allow_test=True, which only
the end-of-phase evaluation passes.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CONDITIONS, IGNORE_INDEX, LEVELS
from .slices import SOURCES, STACKS, stack_key
from .split import studies

ROT_DEG = 10.0
CONTRAST = (0.9, 1.1)          # multiplicative
BRIGHTNESS = 0.1               # additive, on the [0, 1] scale
# Cropping analysis arms (docs/cropping_analysis_plan.md and amendment 1): source -> bundle
# folder. The Phase 2 sources (slices.SOURCES) are read from level_stacks_m30 as before.
CROPPING_SOURCES = {"uncropped": "level_stacks_m30_cropping", "naive": "level_stacks_m30_cropping",
                    "nnunet_lowres": "level_stacks_m30_cropping",
                    "uncropped_nnslices": "level_stacks_m30_cropping_1s"}


def level_outputs(level: str) -> list[str]:
    """The five label columns of one level, in CONDITIONS order."""
    return [f"{c}_{level}" for c in CONDITIONS]


def build_items(bundles: pd.DataFrame, labels: pd.DataFrame, manifest: pd.DataFrame,
                partition: str, source: str, allow_test: bool = False,
                drop_unlabelled: bool = False) -> pd.DataFrame:
    """One row per study x level of the partition: crop keys, presence, the 5 grades.

    Every study x level of the partition gets a row, even with no stack at all, so
    every annotated label is predicted. drop_unlabelled (training) removes rows
    whose five grades are all missing.
    """
    if source not in SOURCES and source not in CROPPING_SOURCES:
        raise ValueError(source)
    ids = set(studies(manifest, partition, allow_test=allow_test))
    b = bundles[(bundles.source == source) & bundles.study_id.isin(ids)]
    if len(b) != len(ids) * len(LEVELS) or b.duplicated(["study_id", "level"]).any():
        raise ValueError(f"bundle manifest: expected one row per {partition} study x level "
                         f"for {source}, got {len(b)} for {len(ids)} studies")
    lab = labels.set_index("study_id")
    rows = []
    for r in b.itertuples(index=False):
        y = lab.loc[int(r.study_id), level_outputs(r.level)].to_numpy(dtype=np.int64)
        keys = [getattr(r, s) if isinstance(getattr(r, s), str) else None for s in STACKS]
        rows.append(dict(study_id=int(r.study_id), level=r.level, level_idx=LEVELS.index(r.level),
                         **{f"key_{s}": k for s, k in zip(STACKS, keys)},
                         n_present=sum(k is not None for k in keys),
                         **{f"y_{c}": int(v) for c, v in zip(CONDITIONS, y)}))
    items = pd.DataFrame(rows).sort_values(["study_id", "level_idx"]).reset_index(drop=True)
    if drop_unlabelled:
        ycols = [f"y_{c}" for c in CONDITIONS]
        items = items[(items[ycols] != IGNORE_INDEX).any(axis=1)].reset_index(drop=True)
    return items


def augment(stack: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotation +/-ROT_DEG about the centre and intensity jitter; [5, H, W] float in [0, 1].
    No flip, no shift, no scale."""
    from scipy.ndimage import affine_transform
    h, w = stack.shape[1:]
    a = math.radians(rng.uniform(-ROT_DEG, ROT_DEG))
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c = np.array([(h - 1) / 2, (w - 1) / 2])
    off = c - rot @ c
    out = np.stack([affine_transform(s, rot, offset=off, order=1, mode="constant", cval=0.0)
                    for s in stack])
    out = out * rng.uniform(*CONTRAST) + rng.uniform(-BRIGHTNESS, BRIGHTNESS)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


class BundleDataset:
    """Map-style dataset (torch DataLoader compatible) over build_items() rows.

    stacks_dir holds the Task 7 stacks/<study>.npz files. With train=True each
    present stack is augmented; the generator is seeded from (seed, epoch, index),
    so a run is reproducible whatever the worker count.
    """

    def __init__(self, items: pd.DataFrame, source: str, stacks_dir, train: bool = False,
                 seed: int = 42):
        self.items = items.reset_index(drop=True)
        self.source = source
        self.stacks_dir = Path(stacks_dir)
        self.train = train
        self.seed = seed
        self.epoch = 0
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getstate__(self):
        # open npz handles never travel to DataLoader workers
        return {**self.__dict__, "_cache": {}}

    def _npz(self, study: int):
        import os
        if self._cache.get("_pid") != os.getpid():      # forked worker: own handles only
            self._cache = {"_pid": os.getpid()}
        if study not in self._cache:
            if len(self._cache) > 8:
                for k in [k for k in self._cache if k != "_pid"]:
                    self._cache.pop(k).close()
            self._cache[study] = np.load(self.stacks_dir / f"{study}.npz")
        return self._cache[study]

    def __getitem__(self, i: int) -> dict:
        r = self.items.iloc[i]
        z = self._npz(int(r.study_id))
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else None
        x = np.zeros((len(STACKS), 5, 128, 128), np.float32)
        present = np.zeros(len(STACKS), bool)
        for j, s in enumerate(STACKS):
            key = r[f"key_{s}"]
            if key is None or (isinstance(key, float) and np.isnan(key)):
                continue
            if key != stack_key(r.level, s, self.source):
                raise ValueError(f"crop key {key} is not {r.level} {s} {self.source}")
            a = z[key].astype(np.float32) / 255.0
            if a.shape != x.shape[1:]:
                raise ValueError(f"{r.study_id} {key}: shape {a.shape}, expected {x.shape[1:]}")
            x[j] = augment(a, rng) if self.train else a
            present[j] = True
        y = np.array([r[f"y_{c}"] for c in CONDITIONS], np.int64)
        return dict(x=x, present=present, level=int(r.level_idx), y=y,
                    study_id=int(r.study_id), index=i)


def find_bundles(cfg: dict, test: bool = False, source: str | None = None) -> Path:
    """The Task 7 bundle folder (level_stacks_m30, or _test): out_dir first, then
    attached Kaggle inputs. A cropping-analysis source has its own folder (train and
    validation only)."""
    import sys
    name = "level_stacks_m30" + ("_test" if test else "")
    if source in CROPPING_SOURCES:
        if test:
            raise ValueError(f"{source}: the cropping analysis never uses the test set")
        name = CROPPING_SOURCES[source]
    local = Path(cfg["paths"]["out_dir"]) / name
    if (local / "bundle_manifest.csv").is_file():
        return local
    from .nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")), name)
            if (h / "bundle_manifest.csv").is_file()]
    if not hits:
        sys.exit(f"{name} not found: attach the notebook output that has it")
    return hits[0]
