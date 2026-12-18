"""RSNA hidden test set via Kaggle late submission (docs/rsna_hidden_test_plan.md, Amendment 1).

Kaggle runs the submission notebook offline on its own copy of the competition folder,
where test_images/ holds the hidden studies. We never see them, their labels or the
per-study output: only the public and private scores come back.

The frozen Phase 1 / Phase 2 code runs unchanged; this module only supplies what the
split manifest supplied before (which studies, which images, which series), and turns
the Stage 2 probabilities into Kaggle's submission.csv. Nothing here reads a label.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import LABEL_COLS

SUBMISSION_COLS = ["row_id", "normal_mild", "moderate", "severe"]
HIDDEN_SUFFIX = "_hidden"


def hidden_source(folder) -> tuple[Path, Path, list[int]]:
    """(images_root, series_descriptions_csv, study_ids) of a competition-layout folder.

    Studies are the all-digit folder names under test_images/ (what Kaggle scores);
    the descriptions file is test_series_descriptions.csv beside it.
    """
    folder = Path(folder)
    images = folder / "test_images"
    desc = folder / "test_series_descriptions.csv"
    if not images.is_dir() or not desc.is_file():
        raise FileNotFoundError(f"{folder}: needs test_images/ and test_series_descriptions.csv")
    ids = sorted(int(p.name) for p in images.iterdir() if p.is_dir() and p.name.isdigit())
    if not ids:
        raise ValueError(f"{images}: no study folders")
    return images, desc, ids


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_model_hashes(model_dir, expected: dict) -> list[str]:
    """Mismatches between the nnU-Net model files and the frozen hashes (empty = all equal)."""
    bad = []
    for rel, want in expected.items():
        p = Path(model_dir) / rel
        got = file_sha256(p) if p.is_file() else None
        if got != want:
            bad.append(f"{rel}: {got and got[:12]}... expected {want[:12]}...")
    return bad


def unlabelled_items(bundles: pd.DataFrame, study_ids, source: str) -> pd.DataFrame:
    """stage2_data.build_items for studies without labels: same rows and columns, grades -1."""
    from .stage2_data import CONDITIONS, LEVELS, STACKS
    ids = {int(s) for s in study_ids}
    b = bundles[(bundles.source == source) & bundles.study_id.isin(ids)]
    if len(b) != len(ids) * len(LEVELS) or b.duplicated(["study_id", "level"]).any():
        raise ValueError(f"bundle manifest: expected one row per study x level for {source}, "
                         f"got {len(b)} for {len(ids)} studies")
    rows = []
    for r in b.itertuples(index=False):
        keys = [getattr(r, s) if isinstance(getattr(r, s), str) else None for s in STACKS]
        rows.append(dict(study_id=int(r.study_id), level=r.level, level_idx=LEVELS.index(r.level),
                         **{f"key_{s}": k for s, k in zip(STACKS, keys)},
                         n_present=sum(k is not None for k in keys),
                         **{f"y_{c}": -1 for c in CONDITIONS}))
    return pd.DataFrame(rows).sort_values(["study_id", "level_idx"]).reset_index(drop=True)


def items_to_wide(items: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    """Per-item probabilities [N, 5, 3] -> one row per study x output (all 25), no labels."""
    from .stage2_data import CONDITIONS
    rows = []
    for k, r in enumerate(items.itertuples(index=False)):
        for j, c in enumerate(CONDITIONS):
            rows.append(dict(study_id=int(r.study_id), output=f"{c}_{r.level}",
                             normal_mild=float(probs[k, j, 0]), moderate=float(probs[k, j, 1]),
                             severe=float(probs[k, j, 2])))
    return pd.DataFrame(rows)


def scale_wide(wide: pd.DataFrame, T: float) -> pd.DataFrame:
    """Temperature scaling of a wide frame (calibration.scale_probs: logits / T)."""
    from .calibration import scale_probs
    out = wide.copy()
    cols = ["normal_mild", "moderate", "severe"]
    out[cols] = scale_probs(wide[cols].to_numpy(float), T)
    return out


def average_wide(frames: list[pd.DataFrame]) -> pd.DataFrame:
    cols = ["normal_mild", "moderate", "severe"]
    base = frames[0].sort_values(["study_id", "output"]).reset_index(drop=True)
    for f in frames[1:]:
        g = f.sort_values(["study_id", "output"]).reset_index(drop=True)
        if not base[["study_id", "output"]].equals(g[["study_id", "output"]]):
            raise ValueError("frames do not cover the same study x output rows")
    out = base.copy()
    out[cols] = np.mean([f.sort_values(["study_id", "output"])[cols].to_numpy(float) for f in frames], axis=0)
    return out


def fallback_priors(labels: pd.DataFrame) -> dict:
    """Class frequencies per condition (5 conditions x 3 grades) over the given label rows."""
    from .stage2_data import CONDITIONS
    pri = {}
    for c in CONDITIONS:
        cols = [o for o in LABEL_COLS if o.rsplit("_", 2)[0] == c]
        v = labels[cols].to_numpy().ravel()
        v = v[v >= 0]
        n = np.bincount(v.astype(int), minlength=3)[:3]
        pri[c] = (n / n.sum()).round(6).tolist()
    return pri


def to_submission(wide: pd.DataFrame, study_ids, priors: dict) -> tuple[pd.DataFrame, list[str]]:
    """Kaggle submission: one row per study x output, row_id '<study>_<output>'.

    A study x output with no model prediction (the study fell out of the pipeline) gets
    its condition's training-set class frequencies; those row_ids are returned.
    """
    have = {(int(s), o): (a, b, c) for s, o, a, b, c in
            wide[["study_id", "output", "normal_mild", "moderate", "severe"]].itertuples(index=False)}
    rows, filled = [], []
    for s in sorted(int(x) for x in study_ids):
        for o in LABEL_COLS:
            rid = f"{s}_{o}"
            p = have.get((s, o))
            if p is None or not np.isfinite(p).all():
                p = tuple(priors[o.rsplit("_", 2)[0]])
                filled.append(rid)
            rows.append((rid, *p))
    sub = pd.DataFrame(rows, columns=SUBMISSION_COLS)
    tot = sub[SUBMISSION_COLS[1:]].sum(axis=1)
    sub[SUBMISSION_COLS[1:]] = sub[SUBMISSION_COLS[1:]].div(tot, axis=0)
    return sub, filled


def check_submission(sub: pd.DataFrame, study_ids) -> list[str]:
    """Problems with a submission frame (empty = valid)."""
    bad = []
    want = {f"{int(s)}_{o}" for s in study_ids for o in LABEL_COLS}
    if list(sub.columns) != SUBMISSION_COLS:
        bad.append(f"columns {list(sub.columns)}")
    if set(sub.row_id) != want or len(sub) != len(want):
        bad.append(f"{len(sub)} rows, {len(set(sub.row_id) ^ want)} row_ids differ from the expected {len(want)}")
    p = sub[SUBMISSION_COLS[1:]].to_numpy(float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        bad.append("probabilities not finite, negative or not summing to 1")
    return bad


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2))
