import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from pahs_lumbarai.constants import LABEL_COLS  # noqa: E402

GRADES = ["Normal/Mild", "Moderate", "Severe"]


@pytest.fixture
def fake_train_csv():
    """A train.csv-shaped frame: 1,975 shuffled study IDs, ~5% missing labels,
    class mix roughly like LumbarDISC."""
    rng = np.random.default_rng(0)
    ids = np.unique(rng.integers(4_000_000, 4_290_000_000, 3000))[:1975]
    rng.shuffle(ids)
    df = pd.DataFrame({"study_id": ids})
    for c in LABEL_COLS:
        g = rng.choice(GRADES, 1975, p=[0.75, 0.17, 0.08]).astype(object)
        g[rng.random(1975) < 0.05] = np.nan
        df[c] = g
    return df


def make_long(n_studies=120, seed=1, skill=1.5, missing=0.05):
    """Synthetic long-format predictions with some signal."""
    from pahs_lumbarai.metrics import to_long
    rng = np.random.default_rng(seed)
    y = rng.choice(3, (n_studies, 25), p=[0.75, 0.17, 0.08])
    y[rng.random(y.shape) < missing] = -1
    logits = rng.normal(size=(n_studies, 25, 3))
    yy = np.clip(y, 0, 2)
    logits[np.arange(n_studies)[:, None], np.arange(25)[None, :], yy] += skill
    probs = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    ids = np.arange(1000, 1000 + n_studies)
    return to_long(ids, y, probs)
