"""Cropping vs localization, Task 1: inputs for arms 1, 2 and 3L (synthetic, CPU)."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("pydicom")
pytest.importorskip("SimpleITK")

from pahs_lumbarai import cropping as C, slices as T  # noqa: E402
from pahs_lumbarai.config import file_sha256  # noqa: E402
from pahs_lumbarai.constants import LEVELS  # noqa: E402
from test_slices import test_make_level_stacks_end_to_end as build_trainval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAG = [0, 1, 0, 0, 0, -1]


def series(shape=(100, 60), spacing=(1.0, 1.0), n=3, iop=SAG):
    ipp = np.array([[4.0 * k, 0, 0] for k in range(n)])
    return SimpleNamespace(image_shape=shape, pixel_spacing=spacing, ipp=ipp, iop=np.array(iop, float),
                           iops=None, positions=np.arange(n) * 4.0)


def test_series_centre():
    # columns run +y, rows run -z, slices +x
    assert np.allclose(C.series_centre(series()), [4.0, 29.5, -49.5])


def test_anchor_falls_back_and_breaks_ties():
    a, b = np.zeros(3), np.ones(3)
    assert C.pick_anchor({"sag_t1": [(9, 15, a)], "sag_t2": [(5, 15, b)]}, "sag_t1_left")[0] == 9
    assert C.pick_anchor({"sag_t2": [(5, 15, b)]}, "sag_t1_left")[0] == 5
    assert C.pick_anchor({"sag_t1": [(9, 15, a)]}, "ax_t2")[0] == 9
    assert C.pick_anchor({"sag_t2": [(7, 15, a), (5, 15, b), (3, 11, a)]}, "sag_t2_mid")[0] == 5
    assert C.pick_anchor({}, "sag_t2_mid") is None


def test_si_axis_round_trip():
    f = np.vstack([[1, 0, 0], [0, 1, 0], C.si_axis(-20.0)])
    assert C.si_angle(f) == pytest.approx(-20.0)


def test_whole_image_pads_to_a_square_and_keeps_the_mean():
    s = series(shape=(256, 128))
    out = C.whole_image(s, np.full((3, 256, 128), 0.5, np.float32), [None, 0, 1, 2, 2], 128)
    assert out.shape == (5, 128, 128) and not out[0].any()             # blank neighbour stays blank
    assert (out[2][4:124, 36:92] == 128).all()                         # image in the middle half
    assert not out[2][:, :30].any() and not out[2][:, 98:].any()       # padding either side
    assert (out[3] == out[4]).all()


def test_reducing_smooths_fine_stripes():
    """Stripes finer than the new pixels become flat grey, not a false pattern."""
    v = np.tile((np.arange(512) % 2).astype(np.float32), (1, 512, 1))
    out = C.whole_image(series(shape=(512, 512), n=1), v, [0], 128)[0][8:-8, 8:-8].astype(int)
    assert abs(out.mean() - 127.5) < 2 and out.std() < 12


def test_lower_detail():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (5, 128, 128)).astype(np.uint8)
    a[0] = 0
    b = C.lower_detail(a, 0.46875, 2.19)
    assert b.shape == a.shape and b.dtype == np.uint8 and not b[0].any()
    assert b[1].std() < 0.4 * a[1].std() and abs(b[1].mean() - a[1].mean()) < 3
    assert (C.lower_detail(a, 0.46875, 0.46875) == a).all()            # not coarser: unchanged
    # nothing moves: a symmetric blob stays centred
    y, x = np.mgrid[:128, :128] - 63.5
    g = np.round(255 * np.exp(-(x ** 2 + y ** 2) / 800)).astype(np.uint8)[None]
    c = C.lower_detail(g, 0.46875, 2.19)[0].astype(float)
    assert abs((c * x).sum() / c.sum()) < 0.05 and abs((c * y).sum() / c.sum()) < 0.05


def test_arm1_and_arm3l_have_the_same_detail():
    """The same scene through both paths, at one pixel size: a sharp edge ends equally wide."""
    px, crop_px = 2.0, 60 / 128
    s = series(shape=(512, 512), spacing=(0.5, 0.5), n=1)              # 256 mm: arm 1 pixel 2 mm
    v = np.zeros((1, 512, 512), np.float32)
    v[:, :, 256:] = 1
    arm1 = C.whole_image(s, v, [0], 128)[0][64].astype(float) / 255
    crop = np.zeros((1, 128, 128), np.uint8)
    crop[:, :, 64:] = 255
    low = C.lower_detail(crop, crop_px, px)[0][64].astype(float) / 255

    def width(profile, step):                                          # 10-90% rise, mm
        xs = np.arange(len(profile)) * step
        return np.interp(0.9, profile, xs) - np.interp(0.1, profile, xs)
    a, b = width(arm1[50:78], px), width(low[20:108], crop_px)
    assert abs(a - b) < 0.5 and b > 0.9 * px         # both about one coarse pixel; it was < 0.47 mm


def test_window_on_whole():
    # centre of the image: the window is centred in the input
    x0, y0, side = C.window_on_whole(127.5, 255.5, 512, 256, (0.5, 0.5), 30, 128)
    assert side == pytest.approx(30) and x0 + side / 2 == pytest.approx(63.5)
    assert y0 + side / 2 == pytest.approx(63.5)


def run(cfg, cwd, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts/make_cropping_stacks.py"), "--config", str(cfg),
                           *extra], capture_output=True, text=True, cwd=cwd)


def test_end_to_end(tmp_path):
    build_trainval(tmp_path)
    data, out, cfg_f = tmp_path / "lumbardisc", tmp_path / "out", tmp_path / "cfg.yaml"
    split = pd.read_csv(data / "split.csv")
    ids = {q: set(split[split.partition == q].study_id) for q in ("train", "val", "test")}
    # Subarticular points at every level (all on the L3-L4 / L4-L5 planes the data has)
    cf = data / "train_label_coordinates.csv"
    c = pd.read_csv(cf)
    sub = c[c.condition.str.contains("Subarticular")]
    extra = [sub[sub.level == "L3/L4"].assign(level=lv) for lv in ("L1/L2", "L2/L3")]
    extra.append(sub[sub.level == "L4/L5"].assign(level="L5/S1"))
    pd.concat([c, *extra], ignore_index=True).to_csv(cf, index=False)

    r = run(cfg_f, tmp_path)
    assert r.returncode == 0 and "TASK 1 PASSED" in r.stdout, r.stdout[-4000:] + r.stderr[-3000:]
    assert r.stdout.index("FROZEN") < r.stdout.index("Building stacks")
    res = out / "level_stacks_m30_cropping"
    man = pd.read_csv(res / "stack_manifest.csv")
    assert set(man.study_id) == ids["train"] | ids["val"]
    assert len(man) == 3 * 5 * 3 * 4 and set(man.source) == set(C.ARMS)
    info = json.loads((res / "run_info.json").read_text())
    assert all(k["passed"] for k in info["checks"])
    assert info["naive_offsets_sha256"] == file_sha256(res / "naive_offsets.csv")

    # identical studies: the average position is each patient's own, so arm 2 = arm 4's crop
    t7 = out / "level_stacks_m30"
    a, b = np.load(res / "stacks/201.npz"), np.load(t7 / "stacks/201.npz")
    for lv in LEVELS:
        for st in ("sag_t2_mid", "sag_t1_left", "sag_t1_right"):
            d = a[T.stack_key(lv, st, C.NAIVE)].astype(int) - b[T.stack_key(lv, st, "coords")]
            assert np.abs(d).max() <= 1
    # arm 3L comes from arm 3's saved crop
    q = T.stack_key("l3_l4", "sag_t2_mid", "nnunet")
    want = C.lower_detail(b[q], 60 / 128, 80 / 128)                    # 80 mm field
    assert (a[T.stack_key("l3_l4", "sag_t2_mid", C.LOWRES)] == want).all()
    assert len(list((res / "sheets").glob("*.png"))) == len(ids["val"])

    # validation coordinates have no influence: moving them all changes nothing
    c = pd.read_csv(cf)
    c.loc[c.study_id.isin(ids["val"] | ids["test"]), ["x", "y"]] += 25
    c.to_csv(cf, index=False)
    before = {f.name: file_sha256(f) for f in (res / "naive_offsets.csv", res / "stack_manifest.csv")}
    assert run(cfg_f, tmp_path).returncode == 0
    assert before == {f.name: file_sha256(f) for f in (res / "naive_offsets.csv", res / "stack_manifest.csv")}


def test_there_is_no_test_option(tmp_path):
    r = run(ROOT / "configs/phase1.yaml", tmp_path, "--test")
    assert r.returncode == 2 and "unrecognized arguments" in r.stderr
    assert "allow_test" not in (ROOT / "scripts/make_cropping_stacks.py").read_text()


def test_arm_1s_end_to_end(tmp_path):
    """Amendment 1: whole images at arm 3's slices; a wrong slice, or a changed arm 3, fails."""
    build_trainval(tmp_path)
    cfg_f, out = tmp_path / "cfg.yaml", tmp_path / "out"
    cf = tmp_path / "lumbardisc/train_label_coordinates.csv"
    c = pd.read_csv(cf)
    sub = c[c.condition.str.contains("Subarticular")]
    extra = [sub[sub.level == "L3/L4"].assign(level=lv) for lv in ("L1/L2", "L2/L3")]
    extra.append(sub[sub.level == "L4/L5"].assign(level="L5/S1"))
    pd.concat([c, *extra], ignore_index=True).to_csv(cf, index=False)
    assert run(cfg_f, tmp_path).returncode == 0

    def run_1s():
        r = subprocess.run([sys.executable, str(ROOT / "scripts/make_cropping_1s.py"), "--config", str(cfg_f),
                            "--limit", "50"], capture_output=True, text=True, cwd=tmp_path)
        return r, r.stdout[-4000:] + r.stderr[-3000:]
    r, log = run_1s()
    assert r.returncode == 0 and "MISMATCH" not in r.stdout, log
    res, t7 = out / "level_stacks_m30_cropping_1s", out / "level_stacks_m30"
    man = pd.read_csv(res / "stack_manifest.csv")
    three = pd.read_csv(t7 / "stack_manifest.csv").query("source == 'nnunet'")
    k = ["study_id", "level", "stack"]
    j = man.merge(three, on=k, suffixes=("", "_3"), validate="1:1")
    assert len(j) == len(man) == len(three) and set(man.source) == {C.UNCROPPED_NN}
    assert (j.status == j.status_3).all() and (j.slice_indices.dropna() == j.slice_indices_3.dropna()).all()
    assert len(list((res / "sheets").glob("*.png"))) > 0

    # arm 3's crops now come from other slices than its manifest says: the recut must catch it
    f = next((t7 / "stacks").glob("*.npz"))
    good = dict(np.load(f))
    key = next(k for k in good if k.endswith("sag_t2_mid__nnunet"))
    np.savez_compressed(f, **{**good, key: np.roll(good[key], 1, axis=0)})
    r, log = run_1s()
    assert r.returncode == 1 and "[MISMATCH] Arm 3's crops cut again" in r.stdout, log
    np.savez_compressed(f, **good)

    # a manifest that is not the one Task 1 used
    mf = t7 / "stack_manifest.csv"
    mf.write_text(mf.read_text() + "\n")
    r, log = run_1s()
    assert r.returncode == 1 and "[MISMATCH] Arm 3 manifest" in r.stdout, log


def test_arm_1s_has_no_test_option():
    assert "allow_test" not in (ROOT / "scripts/make_cropping_1s.py").read_text()
