"""SPIDER -> nnU-Net v2 raw dataset.

What the SPIDER masks hold (checked on all 447 Kaggle volumes, 7 Dec 2026):

* vertebrae 1-9, numbered from the bottom: 1 = L5, 2 = L4, ... 5 = L1, 6 = T12
  and up (labels 1-3 in every volume, 7-9 only when the field of view reaches);
* discs 201-209, disc 200+k directly *below* vertebra k: 201 = L5-S1,
  202 = L4-L5, ... 205 = L1-L2, 206 = T12-L1 and up;
* spinal canal 100;
* no sacrum. Nothing below the L5-S1 disc is labelled in any volume, so there
  is no S1 class. The handover asked for vertebrae L1-S1; the PI accepted
  L1-L5 (7 Dec 2026). The L5-S1 disc is still a class, and its boundary Dice
  is scored on the L5 side only.

SPIDER counts from the bottom, so a patient with a transitional vertebra is
labelled by that count; nothing in the data marks transitional anatomy.

Target classes (contiguous, as nnU-Net needs them):

    0 background
    1-5   vertebrae L1..L5
    6-10  discs L1-L2..L5-S1
    11    spinal canal
    12    other vertebra (T12 and above)
    13    other disc (T12-L1 and above)

The two "other" classes keep thoracic structures out of background, so the
model has to learn where L1 starts rather than being told a vertebra is not
one.

Orientation. 73 volumes are stored with permuted axes (non-identity direction).
nnU-Net does not reorient, and it resamples along array axes, so every image
and mask is put into one orientation first (``CANONICAL``, identity direction:
numpy axes = superior-inferior, anterior-posterior, left-right). The same must
be done to LumbarDISC volumes before inference (Task 6).

Held-out set: SPIDER's own ``validation`` subset (overview.csv), never
trained on. Cross-validation folds are drawn from the ``training`` subset,
grouped by patient, because a patient's T1 and T2 often share one grid and
one mask.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LEVEL_NAMES = ["L1", "L2", "L3", "L4", "L5"]
DISC_NAMES = ["L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1"]

# target label -> name, in nnU-Net's dataset.json order
TARGET_LABELS = {0: "background",
                 **{i + 1: v for i, v in enumerate(LEVEL_NAMES)},
                 **{i + 6: d for i, d in enumerate(DISC_NAMES)},
                 11: "canal", 12: "vertebra_other", 13: "disc_other"}
VERTEBRAE = [1, 2, 3, 4, 5]
DISCS = [6, 7, 8, 9, 10]
CANAL = 11
OTHER_VERTEBRA, OTHER_DISC = 12, 13

# disc target label -> (vertebra above, vertebra below); no S1 below L5-S1
DISC_NEIGHBOURS = {6: (1, 2), 7: (2, 3), 8: (3, 4), 9: (4, 5), 10: (5, None)}

SPIDER_CANAL = 100
CANONICAL = "LPS"            # SimpleITK DICOMOrient code; gives an identity direction
SEQUENCES = ("t1", "t2", "t2_SPACE")


def spider_to_target(label: int) -> int:
    """Map one SPIDER mask value to the target class. Raises on anything unknown."""
    label = int(label)
    if label == 0:
        return 0
    if label == SPIDER_CANAL:
        return CANAL
    if 1 <= label <= 25:                         # vertebra, 1 = L5
        return 6 - label if label <= 5 else OTHER_VERTEBRA
    if 201 <= label <= 225:                      # disc 200+k below vertebra k, 201 = L5-S1
        k = label - 200
        return 11 - k if k <= 5 else OTHER_DISC
    raise ValueError(f"unknown SPIDER label {label}")


def relabel(mask: np.ndarray) -> np.ndarray:
    """SPIDER mask array -> uint8 target array. Raises on unknown values."""
    vals = np.unique(mask)
    lut = {int(v): spider_to_target(int(v)) for v in vals}
    out = np.zeros(mask.shape, np.uint8)
    for v, t in lut.items():
        if t:
            out[mask == v] = t
    return out


@dataclass(frozen=True)
class Case:
    name: str           # SPIDER file stem, e.g. "100_t2_SPACE"
    patient: int
    sequence: str
    subset: str         # "training" or "validation"

    @property
    def case_id(self) -> str:      # nnU-Net identifier
        return f"SPIDER_{self.patient:03d}_{self.sequence}"


def parse_name(stem: str) -> tuple[int, str]:
    pid, seq = stem.split("_", 1)
    if seq not in SEQUENCES:
        raise ValueError(f"unexpected SPIDER file name {stem!r}")
    return int(pid), seq


def list_cases(overview_csv, image_dir, mask_dir) -> list[Case]:
    """One Case per image, with its subset from overview.csv. Checks that every
    image has a mask and an overview row, and that no patient is in both subsets."""
    ov = pd.read_csv(overview_csv)
    subset = dict(zip(ov.new_file_name.astype(str).str.strip(), ov.subset.astype(str).str.strip()))
    imgs = sorted(p.name[:-4] for p in Path(image_dir).glob("*.mha"))
    msks = sorted(p.name[:-4] for p in Path(mask_dir).glob("*.mha"))
    if imgs != msks:
        raise ValueError(f"image and mask names differ: {sorted(set(imgs) ^ set(msks))[:10]}")
    missing = [s for s in imgs if s not in subset]
    if missing:
        raise ValueError(f"images without an overview.csv row: {missing[:10]}")
    cases = []
    for s in imgs:
        pid, seq = parse_name(s)
        cases.append(Case(s, pid, seq, subset[s]))
    by_pat: dict[int, set] = {}
    for c in cases:
        by_pat.setdefault(c.patient, set()).add(c.subset)
    mixed = [p for p, v in by_pat.items() if len(v) > 1]
    if mixed:
        raise ValueError(f"patients in both SPIDER subsets: {mixed}")
    return cases


def patient_folds(patients, n_folds: int = 5, seed: int = 42) -> list[list[int]]:
    """Patients shuffled with a fixed seed and dealt into n_folds groups."""
    pats = np.array(sorted(set(int(p) for p in patients)))
    rng = np.random.default_rng(seed)
    pats = pats[rng.permutation(len(pats))]
    return [sorted(int(p) for p in f) for f in np.array_split(pats, n_folds)]


def nnunet_splits(cases: list[Case], n_folds: int = 5, seed: int = 42) -> list[dict]:
    """splits_final.json content: folds over the training subset, grouped by patient."""
    train = [c for c in cases if c.subset == "training"]
    folds = patient_folds([c.patient for c in train], n_folds, seed)
    out = []
    for f in folds:
        fs = set(f)
        out.append({"train": sorted(c.case_id for c in train if c.patient not in fs),
                    "val": sorted(c.case_id for c in train if c.patient in fs)})
    return out


def dataset_json(n_training: int, file_ending: str = ".nii.gz") -> dict:
    return {
        "channel_names": {"0": "MRI"},       # not "CT", so nnU-Net z-scores each image
        "labels": {name: i for i, name in TARGET_LABELS.items()},
        "numTraining": int(n_training),
        "file_ending": file_ending,
        "name": "SPIDER lumbar MRI, PAHS-LumbarAI Task 5",
        "description": "SPIDER masks relabelled to L1-L5, L1-L2..L5-S1, canal, other "
                       "vertebra, other disc; all volumes reoriented to LPS.",
        "pahs_label_source": "pahs_lumbarai.nnunet.spider",
    }


def level_order(centroid_si: dict[int, float]) -> bool:
    """True if, from bottom to top, the target labels present come in anatomical
    order: L5-S1 disc, L5, L4-L5, L4, ... L1-L2, L1. centroid_si maps target label
    to the superior-inferior coordinate of its centroid (larger = higher)."""
    seq = [10, 5, 9, 4, 8, 3, 7, 2, 6, 1]          # bottom to top
    present = [l for l in seq if l in centroid_si]
    zs = [centroid_si[l] for l in present]
    return all(a < b for a, b in zip(zs, zs[1:]))


def convert_case(case: Case, image_dir, mask_dir, out_image: Path, out_label: Path) -> dict:
    """Read, reorient, relabel and write one case. Returns a summary row."""
    import SimpleITK as sitk

    img = sitk.ReadImage(str(Path(image_dir) / f"{case.name}.mha"))
    msk = sitk.ReadImage(str(Path(mask_dir) / f"{case.name}.mha"))
    orig_dir = tuple(round(d, 3) for d in img.GetDirection())
    img = sitk.DICOMOrient(img, CANONICAL)
    msk = sitk.DICOMOrient(msk, CANONICAL)
    same = (img.GetSize() == msk.GetSize()
            and np.allclose(img.GetSpacing(), msk.GetSpacing(), atol=1e-4)
            and np.allclose(img.GetOrigin(), msk.GetOrigin(), atol=1e-3)
            and np.allclose(img.GetDirection(), msk.GetDirection(), atol=1e-4))
    if not same:
        raise ValueError(f"{case.name}: image and mask geometry differ")
    raw = sitk.GetArrayFromImage(msk)
    spider_labels = sorted(int(v) for v in np.unique(raw))
    arr = relabel(raw)
    out_msk = sitk.GetImageFromArray(arr)
    out_msk.CopyInformation(img)
    out_image.parent.mkdir(parents=True, exist_ok=True)
    out_label.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_image), useCompression=True)
    sitk.WriteImage(out_msk, str(out_label), useCompression=True)

    # superior-inferior centroid per target label (numpy axis 0 = z, identity direction)
    sp = img.GetSpacing()
    zc = {}
    for t in [*VERTEBRAE, *DISCS]:
        idx = np.nonzero(arr == t)[0]
        if idx.size:
            zc[t] = img.GetOrigin()[2] + sp[2] * float(idx.mean())
    present = sorted(int(v) for v in np.unique(arr) if v)
    return {
        "case_id": case.case_id, "spider_name": case.name, "patient": case.patient,
        "sequence": case.sequence, "subset": case.subset,
        "size_xyz": list(img.GetSize()), "spacing_xyz": [round(s, 4) for s in sp],
        "original_direction": list(orig_dir),
        "reoriented": not np.allclose(orig_dir, (1, 0, 0, 0, 1, 0, 0, 0, 1), atol=1e-3),
        **axis_check(img.GetDirection()),
        "spider_labels": spider_labels, "target_labels": present,
        "level_order_ok": level_order(zc),
        **{f"has_{TARGET_LABELS[t]}": t in present for t in range(1, 14)},
    }


def axis_check(direction) -> dict:
    """After reorientation each image axis must point mainly along its own LPS axis,
    in the positive direction. Oblique acquisitions keep their small tilt (DICOMOrient
    only permutes and flips axes), so the direction is not exactly the identity."""
    d = np.asarray(direction, float).reshape(3, 3)            # column j = image axis j
    ok = all(int(np.argmax(np.abs(d[:, j]))) == j and d[j, j] > 0 for j in range(3))
    tilt = float(np.degrees(np.arccos(np.clip(np.diag(d).min(), -1, 1))))
    return {"written_lps": bool(ok), "max_tilt_deg": round(tilt, 2)}


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
