import numpy as np
import pandas as pd
import pytest

import reference_lumbarnet25 as ref
from pahs_lumbarai.constants import LABEL_COLS
from pahs_lumbarai.labels import class_weights, map_labels
from pahs_lumbarai.split import (TestSetAccessError, assert_no_leakage, make_split,
                                 studies)


def test_label_mapping(fake_train_csv):
    lab = map_labels(fake_train_csv)
    for c in LABEL_COLS:
        expected = fake_train_csv[c].map(ref.LABEL_MAP).fillna(-1).astype(int)
        assert (lab[c].astype(int).values == expected.values).all()
    assert set(np.unique(lab[LABEL_COLS].values)) <= {-1, 0, 1, 2}


def test_four_grade_file_rejected(fake_train_csv):
    bad = fake_train_csv.copy()
    bad.loc[0, LABEL_COLS[0]] = "Mild"
    with pytest.raises(ValueError, match="unexpected grade"):
        map_labels(bad)


def test_split_matches_lumbarnet25(fake_train_csv):
    lab = map_labels(fake_train_csv)
    m = make_split(lab.study_id)
    old = fake_train_csv.copy()
    for c in LABEL_COLS:
        old[c] = old[c].map(ref.LABEL_MAP)
    tr, va, te = ref.make_patient_split(old)
    for name, d in [("train", tr), ("val", va), ("test", te)]:
        assert set(studies(m, name, allow_test=True)) == set(d.study_id)
    assert m.partition.value_counts().to_dict() == {"train": 1383, "val": 296, "test": 296}


def test_split_depends_on_file_order(fake_train_csv):
    """Sorting the IDs must change the split: guards against a 'harmless' sort."""
    lab = map_labels(fake_train_csv)
    a = make_split(lab.study_id)
    b = make_split(lab.study_id.sort_values())
    assert set(studies(a, "test", allow_test=True)) != set(studies(b, "test", allow_test=True))


def test_test_set_guard(fake_train_csv):
    m = make_split(map_labels(fake_train_csv).study_id)
    with pytest.raises(TestSetAccessError):
        studies(m, "test")
    assert len(studies(m, "val")) == 296


def test_leakage_assertion():
    m = pd.DataFrame({"study_id": [1, 2, 2], "partition": ["train", "train", "test"]})
    with pytest.raises(AssertionError, match="Leakage"):
        assert_no_leakage(m)


def test_class_weights_match_old(fake_train_csv):
    lab = map_labels(fake_train_csv)
    old = fake_train_csv.copy()
    for c in LABEL_COLS:
        old[c] = old[c].map(ref.LABEL_MAP)
    np.testing.assert_allclose(class_weights(lab), ref.compute_class_weights_np(old), rtol=1e-6)
