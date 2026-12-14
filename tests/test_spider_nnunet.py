"""Task 5: SPIDER conversion, folds, Dice. Synthetic volumes only, no nnU-Net run."""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pahs_lumbarai.nnunet import dice as D
from pahs_lumbarai.nnunet import run, spider

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- label map
def test_label_map_counts_from_the_bottom():
    m = spider.spider_to_target
    assert [m(v) for v in (1, 2, 3, 4, 5)] == [5, 4, 3, 2, 1]          # L5..L1
    assert m(6) == m(9) == m(25) == spider.OTHER_VERTEBRA               # T12 and up
    assert [m(v) for v in (201, 202, 203, 204, 205)] == [10, 9, 8, 7, 6]  # L5-S1..L1-L2
    assert m(206) == m(225) == spider.OTHER_DISC
    assert m(100) == spider.CANAL and m(0) == 0
    assert spider.TARGET_LABELS[10] == "L5-S1" and spider.TARGET_LABELS[1] == "L1"
    for bad in (26, 99, 101, 200, 226, 300):
        with pytest.raises(ValueError):
            m(bad)


def test_relabel_and_unknown_value():
    a = np.array([[0, 1, 5, 6], [100, 201, 205, 209]])
    assert spider.relabel(a).tolist() == [[0, 5, 1, 12], [11, 10, 6, 13]]
    with pytest.raises(ValueError):
        spider.relabel(np.array([0, 150]))


def test_dataset_json_labels_contiguous():
    dj = spider.dataset_json(10)
    assert sorted(dj["labels"].values()) == list(range(14))
    assert dj["labels"]["background"] == 0 and dj["channel_names"] == {"0": "MRI"}


def test_disc_neighbours_no_s1():
    assert spider.DISC_NEIGHBOURS[10] == (5, None)         # L5-S1: L5 above, no S1
    assert spider.DISC_NEIGHBOURS[6] == (1, 2)             # L1-L2


# ---------------------------------------------------------------- cases, folds
def _touch_cases(tmp_path, names, subsets):
    img, msk = tmp_path / "images", tmp_path / "masks"
    img.mkdir(), msk.mkdir()
    for n in names:
        (img / f"{n}.mha").write_text("x"), (msk / f"{n}.mha").write_text("x")
    pd.DataFrame({"new_file_name": names, "subset": subsets}).to_csv(tmp_path / "overview.csv", index=False)
    return tmp_path / "overview.csv", img, msk


def test_list_cases_and_subset_mixing(tmp_path):
    ov, img, msk = _touch_cases(tmp_path, ["1_t1", "1_t2", "2_t2_SPACE"],
                                ["training", "training", "validation"])
    cases = spider.list_cases(ov, img, msk)
    assert [c.case_id for c in cases] == ["SPIDER_001_t1", "SPIDER_001_t2", "SPIDER_002_t2_SPACE"]
    assert cases[2].sequence == "t2_SPACE" and cases[2].subset == "validation"
    pd.DataFrame({"new_file_name": ["1_t1", "1_t2", "2_t2_SPACE"],
                  "subset": ["training", "validation", "validation"]}).to_csv(ov, index=False)
    with pytest.raises(ValueError, match="both SPIDER subsets"):
        spider.list_cases(ov, img, msk)


def test_folds_grouped_by_patient_and_deterministic():
    cases = [spider.Case(f"{p}_{s}", p, s, "validation" if p > 40 else "training")
             for p in range(1, 51) for s in ("t1", "t2")]
    a, b = spider.nnunet_splits(cases, 5, 42), spider.nnunet_splits(cases, 5, 42)
    assert a == b and len(a) == 5
    pid = lambda cid: int(cid.split("_")[1])  # noqa: E731
    val_pats = [{pid(c) for c in f["val"]} for f in a]
    assert set().union(*val_pats) == set(range(1, 41))                 # held-out never in a fold
    for i, f in enumerate(a):
        assert not ({pid(c) for c in f["train"]} & val_pats[i])         # T1/T2 never split
        for j in range(i + 1, 5):
            assert not (val_pats[i] & val_pats[j])
    assert sorted(len(v) for v in val_pats) == [8] * 5


def test_level_order():
    good = {10: 0.0, 5: 1.0, 9: 2.0, 4: 3.0, 8: 4.0, 3: 5.0}
    assert spider.level_order(good)
    assert not spider.level_order({**good, 9: 0.5})


# ---------------------------------------------------------------- conversion
def _synthetic_spider(tmp_path, name="7_t2"):
    """A small spine along physical S-I, stored with permuted axes like 73 SPIDER
    volumes: disc 201 at the bottom, then vertebra 1, disc 202, ... vertebra 6."""
    sitk = pytest.importorskip("SimpleITK")
    nz, ny, nx = 64, 20, 9                            # canonical (S-I, A-P, L-R)
    lab = np.zeros((nz, ny, nx), np.int16)
    z = 2
    for k in range(1, 7):
        lab[z:z + 2, 4:12, 2:7] = 200 + k; z += 2      # disc 200+k below vertebra k
        lab[z:z + 7, 4:12, 2:7] = k; z += 7
    lab[2:z, 13:16, 3:6] = 100                         # canal behind
    img = (lab > 0).astype(np.int16) * 300 + 50
    canon = []
    for a in (img, lab):
        im = sitk.GetImageFromArray(a)
        im.SetSpacing((3.3, 0.6, 0.6)), im.SetOrigin((0.0, 0.0, 0.0))
        canon.append(im)
    # store with permuted axes: direction as in the permuted SPIDER volumes
    perm = []
    for im in canon:
        p = sitk.PermuteAxes(im, (1, 2, 0))
        p = sitk.Image(p)
        p.SetDirection((0, 0, 1, 1, 0, 0, 0, 1, 0))
        p.SetOrigin((0.0, 0.0, 0.0))
        p.SetSpacing((0.6, 0.6, 3.3))
        perm.append(p)
    (tmp_path / "images").mkdir(exist_ok=True), (tmp_path / "masks").mkdir(exist_ok=True)
    sitk.WriteImage(perm[0], str(tmp_path / "images" / f"{name}.mha"))
    sitk.WriteImage(perm[1], str(tmp_path / "masks" / f"{name}.mha"))
    return lab


def test_convert_case_reorients_and_relabels(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    _synthetic_spider(tmp_path)
    case = spider.Case("7_t2", 7, "t2", "training")
    oi, ol = tmp_path / "out" / "img_0000.nii.gz", tmp_path / "out" / "lab.nii.gz"
    row = spider.convert_case(case, tmp_path / "images", tmp_path / "masks", oi, ol)
    assert row["reoriented"] and row["written_lps"] and row["level_order_ok"]
    assert row["spider_labels"] == [0, 1, 2, 3, 4, 5, 6, 100, 201, 202, 203, 204, 205, 206]
    assert row["target_labels"] == list(range(1, 14))
    out = sitk.ReadImage(str(ol))
    assert np.allclose(out.GetDirection(), np.eye(3).ravel())
    a = sitk.GetArrayFromImage(out)
    # L-R (3.3 mm) is the last numpy axis after reorientation, as the trainer assumes
    assert np.isclose(out.GetSpacing()[0], 3.3)
    # bottom (low z) to top: L5-S1 disc, L5, ..., L1, T12-L1 disc, T12
    zs = [np.nonzero(a == t)[0].mean() for t in (10, 5, 9, 4, 8, 3, 7, 2, 6, 1, 13, 12)]
    assert all(x < y for x, y in zip(zs, zs[1:]))
    img = sitk.ReadImage(str(oi))
    assert img.GetSize() == out.GetSize() and np.allclose(img.GetOrigin(), out.GetOrigin())


def test_axis_check_accepts_oblique_tilt_only():
    assert spider.axis_check((1, 0, 0, 0, 1, 0, 0, 0, 1)) == {"written_lps": True, "max_tilt_deg": 0.0}
    c, s = np.cos(np.radians(6)), np.sin(np.radians(6))
    tilted = spider.axis_check((1, 0, 0, 0, c, s, 0, -s, c))     # 6 deg oblique, like SPIDER
    assert tilted["written_lps"] and abs(tilted["max_tilt_deg"] - 6) < 0.01
    assert not spider.axis_check((0, 0, 1, 1, 0, 0, 0, 1, 0))["written_lps"]   # permuted
    assert not spider.axis_check((-1, 0, 0, 0, 1, 0, 0, 0, 1))["written_lps"]  # flipped


# ---------------------------------------------------------------- Dice
def test_dice_basics():
    ref = np.zeros((10, 10, 10), np.uint8)
    ref[2:5] = 1
    assert D.dice(ref, ref, 1) == 1.0
    assert np.isnan(D.dice(ref, ref, 7))
    assert D.dice(np.zeros_like(ref), ref, 1) == 0.0
    pred = ref.copy(); pred[4] = 0
    assert np.isclose(D.dice(pred, ref, 1), 2 * 20 / (20 + 30) * 1.0)  # 200 vs 300 voxels


def _stack():
    """vertebra 5 (z 0-9) / disc 10 (z 10-13) / vertebra... L5 above? Keep simple:
    below = 5 at z 20-29, disc 9 at z 16-19, above = 4 at z 0-15 (z = numpy axis 0)."""
    ref = np.zeros((30, 12, 12), np.uint8)
    ref[0:16, 2:10, 2:10] = 4
    ref[16:20, 2:10, 2:10] = 9
    ref[20:30, 2:10, 2:10] = 5
    return ref


def test_boundary_dice_perfect_and_endplate_error():
    ref = _stack()
    sp = (1.0, 1.0, 1.0)
    b = D.boundary_dice(ref, ref, 9, 4, 5, sp, 2.0)
    assert b["boundary_dice"] == 1.0 and b["n_interface_voxels"] > 0
    # move the lower endplate: 2 slices of disc labelled as vertebra 5
    pred = ref.copy()
    pred[18:20][pred[18:20] == 9] = 5
    whole = np.mean([D.dice(pred, ref, l) for l in (4, 9, 5)])
    b2 = D.boundary_dice(pred, ref, 9, 4, 5, sp, 2.0)
    assert b2["boundary_dice"] < whole < 1.0          # the band sees the error more
    assert b2["above"] == 1.0 and b2["disc"] < 1.0 and b2["below"] < 1.0


def test_boundary_dice_one_side_and_absent():
    ref = _stack()
    b = D.boundary_dice(ref, ref, 9, None, 5, (1.0, 1.0, 1.0), 2.0)    # like L5-S1
    assert np.isnan(b["above"]) and b["boundary_dice"] == 1.0
    empty = D.boundary_dice(ref, ref, 7, 2, 3, (1.0, 1.0, 1.0), 2.0)
    assert np.isnan(empty["boundary_dice"]) and empty["n_interface_voxels"] == 0


def test_band_uses_physical_spacing():
    s = np.zeros((1, 1, 21), bool)
    s[0, 0, 10] = True
    assert D.band(s, (1.0, 1.0, 1.0), 2.0).sum() == 5
    assert D.band(s, (1.0, 1.0, 0.5), 2.0).sum() == 9


# ---------------------------------------------------------------- run helpers
def test_fold_state_and_previous_results(tmp_path):
    ds, tr = "Dataset501_SPIDER", "nnUNetTrainer_PAHS250"
    a = run.model_dir(tmp_path / "in" / "v1" / "nnUNet_results", ds, tr) / "fold_0"
    b = run.model_dir(tmp_path / "in" / "v2" / "nnUNet_results", ds, tr) / "fold_0"
    a.mkdir(parents=True), b.mkdir(parents=True)
    assert run.fold_state(a) == "none"
    (a / "checkpoint_latest.pth").write_text("x")
    (b / "checkpoint_best.pth").write_text("x")
    assert run.fold_state(a) == "latest" and run.fold_state(b) == "best"
    assert run.find_previous_results(tmp_path / "in", ds, tr) == a.parent
    (b / "checkpoint_final.pth").write_text("x")
    assert run.find_previous_results(tmp_path / "in", ds, tr) == b.parent
    assert run.find_previous_results(tmp_path / "nowhere", ds, tr) is None


def test_find_input_and_link_tree(tmp_path):
    src = tmp_path / "input" / "prep-notebook" / "nnunet" / "nnUNet_preprocessed" / "Dataset501_SPIDER"
    (src / "sub").mkdir(parents=True)
    (src / "plans.json").write_text("{}"), (src / "sub" / "a.b2nd").write_text("x")
    found = run.find_input(tmp_path / "input", "nnUNet_preprocessed/Dataset501_SPIDER")
    assert found == src
    dst = tmp_path / "link" / "Dataset501_SPIDER"
    assert run.link_tree(found, dst) == 2
    assert (dst / "sub" / "a.b2nd").is_symlink() and not (dst / "sub").is_symlink()
    (dst / "splits_final.json").write_text("[]")          # nnU-Net can add files
    assert not (src / "splits_final.json").exists()


def test_set_env(tmp_path, monkeypatch):
    for k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        monkeypatch.delenv(k, raising=False)
    env = run.set_env(tmp_path / "w")
    assert os.environ["nnUNet_results"] == env["nnUNet_results"] and Path(env["nnUNet_raw"]).is_dir()


# ---------------------------------------------------------------- trainer, config
def test_config_names_the_trainer_in_the_file():
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "phase1.yaml").read_text())["nnunet"]
    src = run.TRAINER_FILE.read_text()
    assert re.search(rf"class {cfg['trainer']}\(nnUNetTrainer\)", src)
    assert "import pahs_lumbarai" not in src and "from pahs_lumbarai" not in src
    assert f"EXIT_PAUSED = {run.EXIT_PAUSED}" in src
    assert "self.num_epochs = 250" in src
    assert cfg["folds"] == [0] and cfg["boundary_band_mm"] == 2.0


def test_trainer_imports_with_nnunet():
    pytest.importorskip("nnunetv2")
    import importlib.util
    spec = importlib.util.spec_from_file_location("pahs_trainer", run.TRAINER_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.LR_NUMPY_AXIS == 2
    tf = [2, 0, 1]                                    # nnU-Net puts the coarse L-R axis first
    assert tf.index(mod.LR_NUMPY_AXIS) == 0


# --- boundary surface Dice (PI, 9 Dec 2026) ---------------------------------

SP = (0.6, 0.6, 3.3)     # S-I, A-P, L-R (mm), like sagittal SPIDER


def _sag_stack(gap=1, disc_rows=(20, 30)):
    """Vertebra 1 above the disc (rows < disc), disc 6, vertebra 2 below, with an
    unlabelled gap of `gap` rows on each side of the disc. Axis 0 is S-I (row index
    increasing = superior is irrelevant here), axis 2 is L-R with 7 slices."""
    a = np.zeros((50, 30, 7), np.uint8)
    d0, d1 = disc_rows
    a[5:d0 - gap, 5:25, 1:6] = 1
    a[d0:d1, 5:25, 1:6] = 6
    a[d1 + gap:45, 5:25, 1:6] = 2
    return a


def test_surface_dice_perfect_and_subpixel_shift_pass():
    ref = _sag_stack()
    assert D.boundary_surface_dice(ref, ref, 6, 1, 2, SP)["nsd"] == pytest.approx(1.0)
    shifted = np.roll(ref, 1, axis=0)                     # 0.6 mm, under the 1 mm tolerance
    assert D.boundary_surface_dice(shifted, ref, 6, 1, 2, SP)["nsd"] == pytest.approx(1.0)


def test_surface_dice_fails_endplate_in_wrong_structure():
    ref = _sag_stack()
    pred = ref.copy()
    pred[14:20, 5:25, 1:6] = 6       # disc grown 3.6 mm into the vertebra above
    pred[30:36, 5:25, 1:6] = 6       # and into the vertebra below
    r = D.boundary_surface_dice(pred, ref, 6, 1, 2, SP)
    assert r["nsd"] < 0.5


def test_surface_dice_missing_disc_and_absent_level():
    ref = _sag_stack()
    pred = ref.copy()
    pred[pred == 6] = 0
    assert D.boundary_surface_dice(pred, ref, 6, 1, 2, SP)["disc"] == 0.0
    no_disc = ref.copy()
    no_disc[no_disc == 6] = 0
    assert np.isnan(D.boundary_surface_dice(ref, no_disc, 6, 1, 2, SP)["nsd"])


def test_surface_ignores_lateral_faces_and_bridges_gap():
    ref = _sag_stack(gap=2)                                     # 1.2 mm unlabelled gap
    s = D.facing_surface(ref, 6, [1, 2], SP)
    assert s.sum() > 0
    # the S-I-facing rows of the disc (first and last) are surface; the disc's
    # middle rows (over 3 mm from either vertebra) and its lateral faces are not
    rows = np.unique(np.nonzero(s)[0]).tolist()
    assert {20, 29} <= set(rows) and not set(rows) & {23, 24, 25, 26}
    assert s[21:29, 6:24, :].sum() == 0                    # interior, incl. outer L-R slices
    assert D.boundary_surface_dice(ref, ref, 6, 1, 2, SP)["nsd"] == pytest.approx(1.0)


def test_surface_dice_l5_s1_scores_upper_side_only():
    ref = _sag_stack()
    r = D.boundary_surface_dice(ref, ref, 6, 1, None, SP)
    assert np.isnan(r["below"]) and r["nsd"] == pytest.approx(1.0)


def test_fov_rule_only_skips_edge_structures_missing_from_reference():
    ref = np.zeros((20, 10, 10), np.uint8)
    ref[8:14, 2:8, 2:8] = 3
    pred = ref.copy()
    pred[0:5, 2:8, 2:8] = 2            # touches the top face; absent from reference
    pred[15:18, 2:8, 2:8] = 4          # absent from reference, inside the volume
    assert D.fov_cut(pred, ref, 2)
    assert not D.fov_cut(pred, ref, 4)                 # a false positive still scores 0
    assert not D.fov_cut(pred, ref, 3)                 # present in the reference
    edge_ref = ref.copy(); edge_ref[0:2, 2:8, 2:8] = 2
    assert not D.fov_cut(pred, edge_ref, 2)            # annotated at the edge: scored


def test_find_all_skips_dicom_trees(tmp_path):
    (tmp_path / "notebooks/u/k/outputs/seg_lumbardisc/seg").mkdir(parents=True)
    (tmp_path / "competitions/rsna/train_images/1/2/seg_lumbardisc/seg").mkdir(parents=True)
    hits = run.find_all(tmp_path, "seg_lumbardisc/seg")
    assert hits == [tmp_path / "notebooks/u/k/outputs/seg_lumbardisc/seg"]
    assert run.find_all(tmp_path / "missing", "x") == []


def test_predict_with_fallback_isolates_a_bad_case(tmp_path):
    from pahs_lumbarai.nnunet import run
    calls = []

    def predict(inp, outp, n):
        calls.append(len(inp))
        if any("bad" in i[0] for i in inp):
            raise RuntimeError("Background workers died")
        for o in outp:
            (Path(o + ".nii.gz")).write_text("x")

    cases = ["a", "bad", "c"]
    errs = run.predict_with_fallback(predict, cases, lambda k: tmp_path / f"{k}_0000.nii.gz",
                                     lambda k: tmp_path / k, lambda k: (tmp_path / f"{k}.nii.gz").is_file())
    assert list(errs) == ["bad"] and errs["bad"].startswith("error: nnU-Net: RuntimeError")
    assert (tmp_path / "a.nii.gz").is_file() and (tmp_path / "c.nii.gz").is_file()
    assert calls == [3, 1, 1, 1]
    # a clean chunk is predicted once, no errors
    calls.clear()
    assert run.predict_with_fallback(predict, ["d"], lambda k: k, lambda k: tmp_path / k,
                                     lambda k: False) == {} and calls == [1]
