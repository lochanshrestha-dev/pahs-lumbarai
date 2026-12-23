"""Cropping analysis, Task 2: the zero-tolerance comparison and the new input sources."""
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import cropping_smoke as K  # noqa: E402
from pahs_lumbarai import cropping as C, slices as T  # noqa: E402
from pahs_lumbarai.constants import CONDITIONS, LEVELS  # noqa: E402
from pahs_lumbarai.stage2_data import CROPPING_SOURCES, build_items, find_bundles  # noqa: E402

GOOD = [f"    step {s}: loss {v}" for s, v in K.WANT.items()]


def test_the_expected_losses_are_the_signed_ones():
    plan = (ROOT / "docs/cropping_analysis_plan.md").read_text()
    m = re.search(r"must equal the 16 Dec log: ([0-9., ]+?)\.\n", plan)
    assert m[1].split(", ") == list(K.WANT.values())


def test_zero_tolerance():
    assert K.compare(["x", *GOOD])[1]
    assert not K.compare([*GOOD[:-1], "    step 100: loss 1.3599"])[1]      # last printed digit
    rows, same = K.compare(GOOD[:-1])
    assert not same and rows[-1][2] == "missing"


def test_until_step_stops_the_run(tmp_path):
    code = "import time\nfor s in range(0, 400, 20):\n print(f'    step {s}: loss 1.0000', flush=True); time.sleep(0.1)\ntime.sleep(60)"
    t = time.time()
    lines = K.until_step([sys.executable, "-c", code], None, tmp_path / "a.log", 100, 30)
    assert any("step 100:" in x for x in lines) and time.time() - t < 15


def test_sources(tmp_path):
    assert set(CROPPING_SOURCES) == {*C.ARMS, C.UNCROPPED_NN}
    assert set(K.ARMS) == {"nnunet", *CROPPING_SOURCES}
    cfg = {"paths": {"out_dir": str(tmp_path)}, "nnunet": {"inputs_dir": str(tmp_path / "none")}}
    for d in ("level_stacks_m30", *set(CROPPING_SOURCES.values())):
        (tmp_path / d).mkdir()
        (tmp_path / d / "bundle_manifest.csv").touch()
    assert find_bundles(cfg) == find_bundles(cfg, source="nnunet") == tmp_path / "level_stacks_m30"
    for s, d in CROPPING_SOURCES.items():
        assert find_bundles(cfg, source=s) == tmp_path / d
        with pytest.raises(ValueError):
            find_bundles(cfg, test=True, source=s)


def test_every_arm_gets_the_same_items():
    man = pd.DataFrame(dict(study_id=[1, 2], partition=["train", "val"]))
    lab = pd.DataFrame([dict(study_id=s, **{f"{c}_{lv}": 0 for c in CONDITIONS for lv in LEVELS}) for s in (1, 2)])
    items = {}
    for src in K.ARMS:
        b = pd.DataFrame([dict(study_id=s, level=lv, source=src, **{t: T.stack_key(lv, t, src) for t in T.STACKS})
                          for s in (1, 2) for lv in LEVELS])
        it = build_items(b, lab, man, "train", src)
        items[src] = it[[c for c in it.columns if not c.startswith("key_")]]
        assert it.key_ax_t2.str.endswith(src).all()
    assert all(items[s].equals(items["nnunet"]) for s in K.ARMS)
