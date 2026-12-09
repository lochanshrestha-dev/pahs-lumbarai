"""Task 6: nnU-Net crop centres and crops, on synthetic DICOM and hand-made
segmentations (no nnU-Net, no downloads)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")

from pahs_lumbarai import seg_crops as S  # noqa: E402
from pahs_lumbarai.dicom_io import load_series, pixel_to_patient  # noqa: E402
from test_coords_crops import AX, LEVEL_Y, SAG, make_lumbardisc, write_series  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- geometry
@pytest.mark.parametrize("iop", [SAG, AX, [0, 0.9962, 0.0872, 0, 0.0872, -0.9962]])
def test_series_to_image_keeps_patient_coordinates(tmp_path, iop):
    write_series(tmp_path, 1, 2, 12, iop, 3.0, instance_order=list(range(12, 0, -1)))
    s = load_series(tmp_path, 1, 2)
    lab = np.zeros(s.volume.shape, np.float32)
    k, r, c = 7, 40, 95
    lab[k, r, c] = 5
    s.volume = lab
    img, geom = S.series_to_image(s)
    assert geom["regular_grid"]
    d = np.asarray(img.GetDirection()).reshape(3, 3)
    assert all(int(np.argmax(np.abs(d[:, j]))) == j and d[j, j] > 0 for j in range(3))  # LPS order
    cent = S.label_centroids(img)
    assert np.allclose(cent[5][0], pixel_to_patient(s, k, c, r), atol=1e-4)


def test_level_frame_axes():
    cents = {6: (np.array([0, 0, 0.0]), 1), 1: (np.array([0, -2, 20.0]), 1),
             2: (np.array([0, 2, -20.0]), 1)}
    fr = S.level_frame(cents, 6)
    assert np.allclose(fr @ fr.T, np.eye(3), atol=1e-9)
    assert fr[0, 0] > 0.99 and fr[1, 1] > 0.99 and fr[2, 2] > 0.99     # L-R, A-P, S-I
    # L5-S1: no S1, frame from the disc to L5
    c2 = {10: (np.array([0, 0, 0.0]), 1), 5: (np.array([0, 0, 25.0]), 1)}
    assert S.level_frame(c2, 10)[2, 2] > 0.99
    assert S.level_frame({10: c2[10]}, 10) is None


def test_offsets_round_trip_and_level_shift():
    rng = np.random.default_rng(0)
    cents = {}
    for i, (d, v) in enumerate(zip([6, 7, 8, 9, 10], [1, 2, 3, 4, 5])):
        z = 100 - 35 * i
        cents[d] = (np.array([0, 0, z - 17.5]), 1)
        cents[v] = (np.array([0, 0, z]), 1)
    off = {f"spinal_canal_stenosis_{lv}": np.array([0, 20.0, 0]) for lv in S.LEVELS}
    c, fail = S.centre_for(cents, "spinal_canal_stenosis_l3_l4", off)
    assert fail is None and np.allclose(c, cents[8][0] + [0, 20, 0])
    rows = pd.DataFrame({"output": ["x_l1_l2"] * 5, "off_lr": rng.normal(0, 1, 5),
                         "off_ap": [1, 2, 3, 4, 100], "off_si": 0.0})
    assert S.learn_offsets(rows).off_ap.iloc[0] == 3                    # median, robust
    lv, _ = S.nearest_level(cents, "spinal_canal_stenosis", cents[9][0] + [0, 20, 0], off)
    assert lv == "l4_l5"
    del cents[8]
    assert S.centre_for(cents, "spinal_canal_stenosis_l3_l4", off) == (None, S.F_NO_DISC)


def test_nearest_slice_tilted_block(tmp_path):
    write_series(tmp_path, 1, 3, 20, AX, 4.0, tilt_from=10)
    s = load_series(tmp_path, 1, 3)
    p = pixel_to_patient(s, 14, 30.0, 50.0)
    k, x, y, d = S.nearest_slice(s, p)
    assert k == 14 and d < 1e-3 and abs(x - 30) < 1e-2 and abs(y - 50) < 1e-2


# ---------------------------------------------------------------- end to end
VERT_ROWS = {1: (8, 27), 2: (33, 52), 3: (58, 77), 4: (83, 102), 5: (108, 147)}


def fake_seg(series, shift=False):
    """Label map in the series' own array order: discs at the RSNA level rows,
    vertebrae between, canal behind. shift=True labels every level one too high."""
    lab = np.zeros(series.volume.shape, np.float32)
    discs = dict(zip(S.DISC_OF_LEVEL.values(), [LEVEL_Y[lv] for lv in S.LEVELS]))
    vrows = dict(VERT_ROWS)
    if shift:
        discs = {13: LEVEL_Y["l1_l2"], 6: LEVEL_Y["l2_l3"], 7: LEVEL_Y["l3_l4"],
                 8: LEVEL_Y["l4_l5"], 9: LEVEL_Y["l5_s1"]}
        vrows = {12: VERT_ROWS[1], 1: VERT_ROWS[2], 2: VERT_ROWS[3], 3: VERT_ROWS[4], 4: VERT_ROWS[5]}
    for d, r in discs.items():
        lab[:, r - 2:r + 3, 40:96] = d
    for v, (a, b) in vrows.items():
        lab[:, a:b + 1, 40:96] = v
    lab[:, 5:155, 98:106] = 11
    series.volume = lab
    img, _ = S.series_to_image(series)
    return sitk.Cast(img, sitk.sitkUInt8)


def test_make_seg_crops_end_to_end(tmp_path):
    data = tmp_path / "lumbardisc"
    data.mkdir()
    ids = make_lumbardisc(data)
    out = tmp_path / "out"
    seg_dir = out / "seg_lumbardisc" / "seg"
    seg_dir.mkdir(parents=True)
    desc = pd.read_csv(data / "train_series_descriptions.csv")
    for r in desc[desc.series_description.str.startswith("Sagittal")].itertuples():
        if r.study_id in ids["test"]:
            continue
        s = load_series(data / "train_images", r.study_id, r.series_id)
        shift = r.study_id == 201 and r.series_description == "Sagittal T2/STIR"
        sitk.WriteImage(fake_seg(s, shift), str(seg_dir / f"{r.study_id}_{r.series_id}.nii.gz"))

    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(lumbardisc=str(data), out_dir=str(out))
    cfg["split"]["manifest"] = str(data / "split.csv")
    cfg["crops"].update(workers=1, review_n_studies=1, review_n_worst=4)
    cfg["nnunet"]["inputs_dir"] = str(tmp_path / "none")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_seg_crops.py"),
                        "--config", str(tmp_path / "cfg.yaml")],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TASK 6 PASSED" in r.stdout

    res = out / "seg_crops_m30"
    d = pd.read_csv(res / "distances.csv")
    assert set(d.study_id) == set(ids["train"] + ids["val"])          # test never touched
    # train studies are identical, so the learned offsets put every centre on its coordinate
    tr = d[d.partition == "train"]
    assert tr.failure.isna().all() and (tr.dist_mm < 1e-3).all()
    # validation study 201: T2 labelled one level high -> canal and subarticular (T2
    # centroids) shift; foramina (T1 centroids) stay right
    v = d[d.study_id == 201]
    canal = v[v.condition == "spinal_canal_stenosis"].set_index("level")
    assert list(canal.loc[["l2_l3", "l3_l4", "l4_l5"]].failure) == [S.F_LEVEL_SHIFT] * 3
    assert canal.loc["l5_s1", "failure"] == S.F_NO_DISC
    assert v[v.condition.str.contains("foraminal")].failure.isna().all()

    man = pd.read_csv(res / "crop_manifest.csv")
    assert len(man) == 3 * 25 and (man.source == "nnunet").all()
    ok = man[man.status == "ok"]
    assert len(ok) == 3 * 25 - 3                  # 201's L5-S1 canal + 2 subarticular: no disc
    # crops on the right series and slice: canal on sag T2 at the coordinate's slice (7)
    c = ok[(ok.condition == "spinal_canal_stenosis") & (ok.study_id == 101)]
    assert (c.series_id == 1011).all() and (c.slice_index == 7).all()
    a = ok[(ok.condition == "left_subarticular_stenosis") & (ok.study_id == 101)].set_index("level")
    assert (a.series_id == 1013).all() and a.loc["l3_l4", "instance_number"] == 13
    arr = np.load(res / "crops" / ok.iloc[0].crop_file)[ok.iloc[0].crop_key]
    assert arr.shape == (5, 128, 128) and arr.dtype == np.uint8
    off = pd.read_csv(res / "offsets.csv")
    assert len(off) == 25 and (off.n == 2).all()                       # two train studies
    info = json.loads((res / "run_info.json").read_text())
    assert all(ch["passed"] for ch in info["checks"])
    assert list((res / "sheets").glob("*.png"))

    # level-shift review: study 201 (T2 one level high, 3 levels shifted) is listed with
    # the shift on its T2 centroids only, and drawn
    r = subprocess.run([sys.executable, str(ROOT / "scripts/review_level_shifts.py"),
                        "--config", str(tmp_path / "cfg.yaml"), "--partitions", "val,train",
                        "--min-levels", "3"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    rev = pd.read_csv(out / "level_shift_review" / "level_shift_review.csv",
                      keep_default_na=False)
    assert list(rev.study_id) == [201] and rev.iloc[0].partition == "val"
    assert rev.iloc[0].shifted_t1_centroid.startswith("0/")
    assert rev.iloc[0].pattern == "T2-placed conditions only"
    assert rev.iloc[0].error == "" and rev.iloc[0].verdict == ""
    assert (out / "level_shift_review" / "sheets" / "val_p1.png").is_file()
    bad = subprocess.run([sys.executable, str(ROOT / "scripts/review_level_shifts.py"),
                          "--config", str(tmp_path / "cfg.yaml"), "--partitions", "test"],
                         capture_output=True, text=True, cwd=tmp_path)
    assert bad.returncode != 0 and "never read" in (bad.stdout + bad.stderr)


def test_mask_on_series_round_trip(tmp_path):
    """A label written in series voxels survives LPS reorientation and comes back
    on the same DICOM slice, row and column."""
    write_series(tmp_path, 3, 31, 10, SAG, 4.0, instance_order=list(range(10, 0, -1)))
    s = load_series(tmp_path, 3, 31)
    lab = np.zeros(s.volume.shape, np.float32)
    lab[6, 30, 70] = 8
    s.volume = lab
    img, _ = S.series_to_image(s)
    seg = sitk.Cast(img, sitk.sitkUInt8)
    back = S.mask_on_series(seg, s)
    assert back.shape == lab.shape and back[6, 30, 70] == 8 and back.sum() == 8
    p = pixel_to_patient(s, 6, 70, 30)
    assert np.allclose(S.project_to_slice(s, 6, p), (70, 30), atol=1e-4)


def test_segment_script_conversion(tmp_path):
    """The GPU script's conversion step: LPS NIfTI, same patient coordinates."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import segment_lumbardisc as G
    write_series(tmp_path, 7, 71, 15, SAG, 3.5, instance_order=list(range(15, 0, -1)))
    row = G.convert((str(tmp_path), 7, 71, "sag_t2", str(tmp_path / "7_71_0000.nii.gz")))
    assert row["status"] == "converted" and row["regular_grid"] and row["n_slices"] == 15
    img = sitk.ReadImage(str(tmp_path / "7_71_0000.nii.gz"))
    s = load_series(tmp_path, 7, 71)
    # voxel (slice 3, row 20, col 50) of the series lands at the same patient point
    arr = sitk.GetArrayFromImage(img)
    p = pixel_to_patient(s, 3, 50, 20)
    idx = img.TransformPhysicalPointToIndex(tuple(p))
    assert arr[idx[2], idx[1], idx[0]] == s.volume[3, 20, 50]
    bad = G.convert((str(tmp_path), 7, 99, "sag_t2", str(tmp_path / "x.nii.gz")))
    assert bad["status"].startswith("error")


def test_shift_pattern():
    sys.path.insert(0, str(ROOT / "scripts"))
    import review_level_shifts as R
    z = dict.fromkeys(R.SHORT, 0)
    assert R.shift_pattern({**z, "left_neural_foraminal_narrowing": 4}) == R.P_ONE_SIDE
    assert R.shift_pattern({**z, "right_subarticular_stenosis": 4}) == R.P_ONE_SIDE
    assert R.shift_pattern({**z, "spinal_canal_stenosis": 4}) == R.P_T2
    assert R.shift_pattern({**z, "spinal_canal_stenosis": 4, "left_subarticular_stenosis": 4}) == R.P_T2
    assert R.shift_pattern({**z, "left_neural_foraminal_narrowing": 2,
                            "right_neural_foraminal_narrowing": 3}) == R.P_T1
    assert R.shift_pattern({**z, "spinal_canal_stenosis": 3,
                            "right_neural_foraminal_narrowing": 4}) == R.P_BOTH
