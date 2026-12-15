"""Phase 2 Task 1: Stage 2 items and augmentation."""
import numpy as np
import pandas as pd
import pytest

from pahs_lumbarai.constants import CONDITIONS, LABEL_COLS, LEVELS
from pahs_lumbarai.slices import STACKS, stack_key
from pahs_lumbarai.split import TestSetAccessError
from pahs_lumbarai.stage2_data import BundleDataset, augment, build_items, level_outputs


def make(tmp_path):
    ids = {"train": [11, 12], "val": [21], "test": [31]}
    manifest = pd.DataFrame([(s, p) for p, v in ids.items() for s in v], columns=["study_id", "partition"])
    rng = np.random.default_rng(0)
    lab = pd.DataFrame({"study_id": [s for v in ids.values() for s in v]})
    for c in LABEL_COLS:
        lab[c] = rng.integers(-1, 3, len(lab)).astype(np.int8)
    lab.loc[lab.study_id == 12, level_outputs("l1_l2")] = -1          # one unlabelled level
    rows = []
    (tmp_path / "stacks").mkdir()
    for p, v in ids.items():
        for s in v:
            arrs = {}
            for lv in LEVELS:
                for src in ("coords", "nnunet"):
                    keys = {}
                    for st in STACKS:
                        if st == "ax_t2" and lv == "l1_l2":                # no axial coverage
                            keys[st] = np.nan
                            continue
                        k = stack_key(lv, st, src)
                        arrs[k] = np.full((5, 128, 128), STACKS.index(st) * 50 + 10, np.uint8)
                        keys[st] = k
                    rows.append(dict(study_id=s, partition=p, level=lv, source=src, **keys))
            np.savez_compressed(tmp_path / "stacks" / f"{s}.npz", **arrs)
    return manifest, lab, pd.DataFrame(rows)


def test_items_and_labels(tmp_path):
    manifest, lab, b = make(tmp_path)
    it = build_items(b, lab, manifest, "train", "coords")
    assert len(it) == 2 * 5 and list(it.level[:5]) == LEVELS
    r = it[(it.study_id == 11) & (it.level == "l3_l4")].iloc[0]
    want = lab.set_index("study_id").loc[11, [f"{c}_l3_l4" for c in CONDITIONS]].tolist()
    assert [r[f"y_{c}"] for c in CONDITIONS] == want
    assert (it[it.level == "l1_l2"].n_present == 3).all() and it[it.level == "l1_l2"].key_ax_t2.isna().all()
    assert len(build_items(b, lab, manifest, "train", "coords", drop_unlabelled=True)) == 9
    with pytest.raises(TestSetAccessError):
        build_items(b, lab, manifest, "test", "coords")
    assert len(build_items(b, lab, manifest, "test", "coords", allow_test=True)) == 5
    with pytest.raises(ValueError):                                    # a bundle row missing
        build_items(b.iloc[1:], lab, manifest, "train", "coords")


def test_dataset_items(tmp_path):
    manifest, lab, b = make(tmp_path)
    it = build_items(b, lab, manifest, "val", "nnunet")
    ds = BundleDataset(it, "nnunet", tmp_path / "stacks")
    d = ds[0]                                                          # l1_l2: no axial
    assert d["x"].shape == (4, 5, 128, 128) and d["x"].dtype == np.float32
    assert d["present"].tolist() == [True, True, True, False] and (d["x"][3] == 0).all()
    assert np.allclose(d["x"][1], 60 / 255) and d["level"] == 0
    assert d["y"].tolist() == [lab.set_index("study_id").loc[21, f"{c}_l1_l2"] for c in CONDITIONS]
    with pytest.raises(ValueError):                                    # wrong pathway's keys
        BundleDataset(build_items(b, lab, manifest, "val", "coords"), "nnunet", tmp_path / "stacks")[1]


def test_augmentation_reproducible(tmp_path):
    manifest, lab, b = make(tmp_path)
    ds = BundleDataset(build_items(b, lab, manifest, "train", "coords"), "coords", tmp_path / "stacks",
                       train=True, seed=7)
    a1, a2 = ds[3]["x"], ds[3]["x"]
    assert np.array_equal(a1, a2)
    ds.set_epoch(1)
    assert not np.array_equal(a1, ds[3]["x"])


def test_augment_never_flips():
    """A bright spot on one side stays on that side under every augmentation draw."""
    left = np.zeros((5, 128, 128), np.float32)
    left[:, 60:68, 10:20] = 1.0                      # left of the image (columns 10-19)
    top = np.zeros((5, 128, 128), np.float32)
    top[:, 10:18, 60:68] = 1.0                       # top of the image (rows 10-17)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = augment(left, rng), augment(top, rng)
        assert np.nonzero(a[2] > 0.5)[1].max() < 40  # never mirrored left-right
        assert np.nonzero(b[2] > 0.5)[0].max() < 40  # never mirrored top-bottom
        assert a.min() >= 0 and a.max() <= 1 and a.dtype == np.float32
    # rotation is at most 10 degrees: a point 54 px right of centre moves <= ~9.5 px vertically
    pt = np.zeros((5, 128, 128), np.float32)
    pt[:, 62:66, 116:120] = 1.0
    for _ in range(100):
        r = np.nonzero(augment(pt, rng)[0] > 0.6)[0]
        assert abs(r.mean() - 63.5) < 11


def test_dataset_pickles_without_open_files(tmp_path):
    import os
    import pickle
    manifest, lab, b = make(tmp_path)
    ds = BundleDataset(build_items(b, lab, manifest, "train", "coords"), "coords", tmp_path / "stacks")
    ds[0]
    ds2 = pickle.loads(pickle.dumps(ds))                 # what a spawned worker receives
    assert ds2._cache == {} and np.array_equal(ds2[0]["x"], ds[0]["x"])
    ds._cache["_pid"] = -1                               # as if forked: handles are reopened
    assert np.array_equal(ds[1]["x"], ds2[1]["x"]) and ds._cache["_pid"] == os.getpid()
