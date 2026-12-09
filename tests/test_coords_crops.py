"""Task 4: coordinate crops on synthetic DICOM (no downloads)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pydicom = pytest.importorskip("pydicom")

from pahs_lumbarai.constants import CONDITIONS, LABEL_COLS, LEVELS  # noqa: E402
from pahs_lumbarai.coords_crops import (annotated_targets, crop_window,  # noqa: E402
                                        neighbour_indices, sample_square)
from pahs_lumbarai.dicom_io import load_series  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAG = [0, 1, 0, 0, 0, -1]          # rows down the patient (feet), cols anterior->posterior
AX = [1, 0, 0, 0, 1, 0]
ROWS = COLS = 160                   # 0.5 mm pixels -> 80 mm field
LEVEL_Y = {"l1_l2": 30, "l2_l3": 55, "l3_l4": 80, "l4_l5": 105, "l5_s1": 150}


def write_series(root, study, series, n, iop, step, instance_order=None, tilt_from=None,
                 shape=(ROWS, COLS)):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d = Path(root) / str(study) / str(series)
    d.mkdir(parents=True)
    order = instance_order or list(range(1, n + 1))
    normal = np.cross(iop[:3], iop[3:])
    for k, inst in enumerate(order):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(d / f"{inst}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.InstanceNumber = inst
        ds.ImagePositionPatient = [float(v) for v in normal * k * step + np.array([-40, -40, 60])]
        o = list(iop)
        if tilt_from is not None and k >= tilt_from:      # a second, tilted block
            o = [1, 0, 0, 0, 0.995, 0.0998]
        ds.ImageOrientationPatient = o
        ds.PixelSpacing = [0.5, 0.5]
        ds.Rows, ds.Columns = shape
        ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 16, 16, 15
        ds.PixelRepresentation = 0
        ds.PhotometricInterpretation = "MONOCHROME2"
        img = (np.add.outer(np.arange(shape[0]), np.arange(shape[1])) % 50 + 10 * k).astype(np.uint16)
        ds.PixelData = img.tobytes()
        try:
            ds.save_as(d / f"{inst}.dcm", enforce_file_format=True)     # pydicom 3
        except TypeError:
            ds.save_as(d / f"{inst}.dcm", write_like_original=False)    # pydicom 2


# ---------------------------------------------------------------- unit tests
def test_crop_window_clip():
    g = crop_window(80, 80, 160, 160, (0.5, 0.5), 20)        # 40 mm square in an 80 mm image
    assert g["in_image"] and g["clip_frac"] == pytest.approx(0.0)
    g = crop_window(159.5, 80, 160, 160, (0.5, 0.5), 20)     # right edge: half the width lost
    assert g["clip_frac"] == pytest.approx(0.5)
    g = crop_window(80, 200, 160, 160, (0.5, 0.5), 20)
    assert not g["in_image"]


def test_crop_window_anisotropic_spacing():
    # 1 mm rows, 0.5 mm cols: +/-10 mm is 10 rows but 20 cols
    g = crop_window(50, 50, 100, 100, (1.0, 0.5), 10)
    assert (g["x1"] - g["x0"], g["y1"] - g["y0"]) == (40, 20)


def test_sample_square_centred_on_point():
    img = np.zeros((100, 100), np.float32)
    img[30, 70] = 1.0                                        # row 30, col 70 -> point x=70, y=30
    crop = sample_square(img, 70, 30, (1.0, 1.0), half_mm=5, out_px=10)
    # the point sits between the four centre pixels of an even-sized crop
    assert crop[4:6, 4:6].sum() > 0.9 and crop[:3].sum() == 0 and crop[:, :3].sum() == 0
    # outside the image is zero-filled, not shifted
    edge = sample_square(np.ones((100, 100), np.float32), 99, 50, (1, 1), 10, 20)
    assert edge[:, :10].min() > 0.4 and edge[:, -5:].max() == 0


def test_neighbours_stop_at_series_end_and_tilted_block(tmp_path):
    write_series(tmp_path, 1, 2, 8, AX, 4.0, tilt_from=5)
    s = load_series(tmp_path, 1, 2)
    nb, clipped = neighbour_indices(s, 0, 2)
    assert nb[:2] == [None, None] and clipped == 2
    nb, clipped = neighbour_indices(s, 4, 2)                 # slices 5,6 belong to the tilted block
    assert nb == [2, 3, 4, None, None] and clipped == 2


def test_mixed_shapes_keep_shape(tmp_path):
    write_series(tmp_path, 1, 2, 3, SAG, 4.0)
    write_series(tmp_path / "x", 1, 2, 1, SAG, 4.0, instance_order=[9], shape=(64, 64))
    (tmp_path / "x/1/2/9.dcm").rename(tmp_path / "1/2/9.dcm")
    with pytest.raises(ValueError, match="mixed"):
        load_series(tmp_path, 1, 2)
    s = load_series(tmp_path, 1, 2, keep_shape=(ROWS, COLS))
    assert len(s.positions) == 3 and s.image_shape == (ROWS, COLS)


def test_annotated_targets_skip_missing():
    lab = pd.DataFrame({"study_id": [1, 2], **{c: [0, -1] for c in LABEL_COLS}})
    lab.loc[0, LABEL_COLS[3]] = -1
    t = annotated_targets(lab, [1, 2])
    assert len(t) == 24 and set(t.study_id) == {1}


# ---------------------------------------------------------------- end to end
def make_lumbardisc(root: Path):
    """4 studies: 2 train, 1 val, 1 test. Every label annotated, every one with a coordinate."""
    img = root / "train_images"
    ids = {"train": [101, 102], "val": [201], "test": [301]}
    desc, coords, labels = [], [], []
    for part, sids in ids.items():
        for s in sids:
            # sag T2 instance numbers run backwards, as on some vendors
            write_series(img, s, s * 10 + 1, 15, SAG, 3.5, instance_order=list(range(15, 0, -1)))
            write_series(img, s, s * 10 + 2, 15, SAG, 3.5)
            write_series(img, s, s * 10 + 3, 25, AX, 4.0)
            desc += [(s, s * 10 + 1, "Sagittal T2/STIR"), (s, s * 10 + 2, "Sagittal T1"),
                     (s, s * 10 + 3, "Axial T2")]
            row = {"study_id": s}
            for c in CONDITIONS:
                for lv in LEVELS:
                    row[f"{c}_{lv}"] = "Normal/Mild"
                    cname = {"spinal": "Spinal Canal Stenosis",
                             "left_neural": "Left Neural Foraminal Narrowing",
                             "right_neural": "Right Neural Foraminal Narrowing",
                             "left_subarticular": "Left Subarticular Stenosis",
                             "right_subarticular": "Right Subarticular Stenosis"}
                    key = next(k for k in cname if c.startswith(k))
                    se, inst = ((s * 10 + 1, 8) if c.startswith("spinal") else
                                (s * 10 + 2, 4 if "left" in c else 12) if "neural" in c else
                                (s * 10 + 3, 3 + 5 * LEVELS.index(lv)))
                    x = 80 if c.startswith("spinal") else (60 if "left" in c else 100)
                    coords.append((s, se, inst, cname[key], lv.upper().replace("_", "/"),
                                   x, LEVEL_Y[lv]))
            labels.append(row)
    pd.DataFrame(labels).to_csv(root / "train.csv", index=False)
    pd.DataFrame(desc, columns=["study_id", "series_id", "series_description"]).to_csv(
        root / "train_series_descriptions.csv", index=False)
    pd.DataFrame(coords, columns=["study_id", "series_id", "instance_number", "condition",
                                  "level", "x", "y"]).to_csv(
        root / "train_label_coordinates.csv", index=False)
    split = pd.DataFrame([(s, p) for p, sids in ids.items() for s in sids],
                         columns=["study_id", "partition"])
    split.to_csv(root / "split.csv", index=False)
    return ids


def test_make_coord_crops_end_to_end(tmp_path):
    data = tmp_path / "lumbardisc"
    data.mkdir()
    ids = make_lumbardisc(data)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(lumbardisc=str(data), out_dir=str(tmp_path / "out"))
    cfg["split"]["manifest"] = str(data / "split.csv")
    cfg["crops"].update(margins_mm=[20, 30], workers=1, review_n_studies=1, review_n_worst=3,
                        expected_missing_coordinates={"train": 0, "val": 0},
                        expected_placeholder_coordinates={"train": 0, "val": 0})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))

    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_coord_crops.py"),
                        "--config", str(tmp_path / "cfg.yaml")],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TASK 4 PASSED" in r.stdout

    out = tmp_path / "out/coord_crops"
    man = pd.read_csv(out / "crop_manifest.csv")
    assert set(man.study_id) == set(ids["train"] + ids["val"])        # test study never touched
    assert len(man) == 3 * 25 * 2 and (man.status == "ok").all()
    assert man.series_matches_expected.all()

    # sag T2 instance 8 of 15 with reversed numbering sits at position index 7
    canal = man[man.condition == "spinal_canal_stenosis"]
    assert (canal.slice_index == 15 - 8).all()

    # L5-S1 at y=150 of 160 rows: clipped, but in the image, and outside the old 20-80% crop
    l5 = man[(man.level == "l5_s1") & (man.condition == "spinal_canal_stenosis")]
    assert (l5.clip_frac > 0).all() and l5.in_image.all() and not l5.old_crop_inside.any()
    assert (man[man.level == "l3_l4"].query("margin_mm == 20").clip_frac == 0).all()

    # axial L1-L2 at instance 3 (index 2) still has two slices below it -> none clipped
    ax = man[(man.condition == "left_subarticular_stenosis") & (man.level == "l1_l2")]
    assert (ax.slices_clipped == 0).all()

    # pixels only for validation, centred crops of the configured size
    val = man[man.study_id.isin(ids["val"])]
    assert val.crop_file.notna().all() and man[man.study_id.isin(ids["train"])].crop_file.isna().all()
    r0 = val.iloc[0]
    arr = np.load(out / "crops" / r0.crop_file)[r0.crop_key]
    assert arr.shape == (5, 128, 128) and arr.dtype == np.uint8

    cov = pd.read_csv(out / "coverage_by_level.csv")
    assert (cov.n_cropped == cov.n_annotated).all() and set(cov.partition) == {"train", "val"}
    assert len(list((out / "sheets").glob("*.png"))) == 2 * 5 + 1 + 3
    info = json.loads((out / "run_info.json").read_text())
    assert info["manifest_sha256"] and all(c["passed"] for c in info["checks"])


def run_with_one_missing(tmp_path, expected):
    data = tmp_path / "lumbardisc"
    data.mkdir()
    make_lumbardisc(data)
    c = pd.read_csv(data / "train_label_coordinates.csv")
    c = c.drop(c.index[(c.study_id == 101) & (c.level == "L5/S1")][:1])
    c.to_csv(data / "train_label_coordinates.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(lumbardisc=str(data), out_dir=str(tmp_path / "out"))
    cfg["split"]["manifest"] = str(data / "split.csv")
    cfg["crops"].update(margins_mm=[20], workers=1, save_pixels_for=[], review_n_studies=0,
                        expected_missing_coordinates=expected,
                        expected_placeholder_coordinates={"train": 0, "val": 0})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    return subprocess.run([sys.executable, str(ROOT / "scripts/make_coord_crops.py"),
                           "--config", str(tmp_path / "cfg.yaml")],
                          capture_output=True, text=True, cwd=tmp_path)


def test_corner_placeholder_treated_as_missing(tmp_path):
    """PI, 9 Dec 2026: an RSNA point at the image corner (x, y <= 6 px) is a placeholder:
    no crop, listed with its own status, counted apart from the 'no coordinate' gap."""
    data = tmp_path / "lumbardisc"
    data.mkdir()
    make_lumbardisc(data)
    c = pd.read_csv(data / "train_label_coordinates.csv")
    i = c.index[(c.study_id == 101) & (c.level == "L2/L3")
                & (c.condition == "Spinal Canal Stenosis")][0]
    c.loc[i, ["x", "y"]] = [5.0, 5.0]
    c.to_csv(data / "train_label_coordinates.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(lumbardisc=str(data), out_dir=str(tmp_path / "out"))
    cfg["split"]["manifest"] = str(data / "split.csv")
    cfg["crops"].update(margins_mm=[20], workers=1, save_pixels_for=[], review_n_studies=0,
                        expected_missing_coordinates={"train": 0, "val": 0},
                        expected_placeholder_coordinates={"train": 1, "val": 0})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_coord_crops.py"),
                        "--config", str(tmp_path / "cfg.yaml")],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0 and "TASK 4 PASSED" in r.stdout, r.stdout + r.stderr
    out = tmp_path / "out/coord_crops"
    man = pd.read_csv(out / "crop_manifest.csv")
    ph = man[man.status == "placeholder coordinate in RSNA file"]
    assert len(ph) == 1 and ph.iloc[0].output == "spinal_canal_stenosis_l2_l3"
    assert ph.crop_key.isna().all() and ph.coord_id.isna().all()
    assert not ((man.study_id == 101) & (man.output == "spinal_canal_stenosis_l2_l3")
                & (man.status == "ok")).any()
    assert len(pd.read_csv(out / "placeholder_coordinates.csv")) == 1
    # a wrong expected count fails the check
    cfg["crops"]["expected_placeholder_coordinates"] = {"train": 0, "val": 0}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_coord_crops.py"),
                        "--config", str(tmp_path / "cfg.yaml")],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0 and "TASK 4 FAILED" in r.stdout


def test_known_coordinate_gap_accepted_and_listed(tmp_path):
    """PI decision (a), 6 Dec 2026: labels without a coordinate get no crop, are
    listed, and the check passes while their count matches the known gap."""
    r = run_with_one_missing(tmp_path, {"train": 1, "val": 0})
    assert r.returncode == 0 and "TASK 4 PASSED" in r.stdout, r.stdout + r.stderr
    out = tmp_path / "out/coord_crops"
    assert len(pd.read_csv(out / "missing_coordinates.csv")) == 1
    man = pd.read_csv(out / "crop_manifest.csv")
    gap = man[man.status == "no coordinate in RSNA file"]
    assert len(gap) == 1 and gap.coord_id.isna().all() and gap.crop_key.isna().all()
    raw = (out / "crop_manifest.csv").read_text().splitlines()[1]
    assert ".0," not in raw.split(",", 3)[1] + ","          # series_id written as an integer
    assert gap.iloc[0].output.endswith("l5_s1") and gap.iloc[0].partition == "train"
    assert len(pd.read_csv(out / "errors.csv")) == 0
    cov = pd.read_csv(out / "coverage_by_level.csv")
    assert cov.n_annotated.sum() - cov.n_with_coord.sum() == 1
    assert (cov.n_cropped == cov.n_with_coord).all()


def test_coordinate_gap_changed_fails_check(tmp_path):
    r = run_with_one_missing(tmp_path, {"train": 0, "val": 0})
    assert r.returncode == 1 and "TASK 4 FAILED" in r.stdout
    assert "[MISMATCH] Labels without a coordinate = the known RSNA gap" in r.stdout

def test_two_stacks_of_different_size_in_one_series(tmp_path):
    """Seen on Kaggle: axial T2 series of two stacks with different matrix sizes,
    the lower levels in the second stack. Coordinates in both must be cropped."""
    from pahs_lumbarai.coords_crops import process_series
    write_series(tmp_path, 1, 2, 10, AX, 4.0)                                  # instances 1-10
    write_series(tmp_path / "b", 1, 2, 10, AX, 4.0, instance_order=list(range(11, 21)),
                 shape=(128, 128))
    for f in (tmp_path / "b/1/2").glob("*.dcm"):                              # stack 2 sits lower
        ds = pydicom.dcmread(f)
        ds.ImagePositionPatient = [ds.ImagePositionPatient[0], ds.ImagePositionPatient[1],
                                   float(ds.ImagePositionPatient[2]) - 60.0]
        ds.save_as(tmp_path / "1/2" / f.name)
    coords = pd.DataFrame({
        "coord_id": [0, 1], "study_id": 1, "series_id": 2, "instance_number": [3, 15],
        "condition": "left_subarticular_stenosis", "level": ["l2_l3", "l5_s1"],
        "output": ["left_subarticular_stenosis_l2_l3", "left_subarticular_stenosis_l5_s1"],
        "x": 60.0, "y": 60.0, "expected_sequence": "ax_t2", "sequence": "ax_t2",
        "series_description": "Axial T2"})
    rows = process_series(tmp_path, 1, 2, coords, [20], 32, 2, crop_dir=tmp_path / "crops")
    rows = pd.DataFrame(rows).set_index("coord_id")
    assert (rows.status == "ok").all(), rows.status.tolist()
    assert (rows.loc[0, "rows"], rows.loc[1, "rows"]) == (160, 128)
    assert rows.loc[1, "slice_index"] == 4 and rows.loc[1, "slices_clipped"] == 0
    arr = np.load(tmp_path / "crops" / rows.loc[1, "crop_file"])
    assert set(arr.files) == set(rows.crop_key)


def test_final_mode_uses_locked_margin_and_saves_train(tmp_path):
    data = tmp_path / "lumbardisc"
    data.mkdir()
    ids = make_lumbardisc(data)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    assert cfg["crops"]["chosen_margin_mm"] == 30                  # PI decision, 6 Dec 2026
    cfg["paths"].update(lumbardisc=str(data), out_dir=str(tmp_path / "out"))
    cfg["split"]["manifest"] = str(data / "split.csv")
    cfg["crops"].update(workers=1, review_n_studies=1, review_n_worst=3,
                        expected_missing_coordinates={"train": 0, "val": 0},
                        expected_placeholder_coordinates={"train": 0, "val": 0})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run = lambda c: subprocess.run([sys.executable, str(ROOT / "scripts/make_coord_crops.py"),  # noqa: E731
                                    "--config", str(c), "--final"],
                                   capture_output=True, text=True, cwd=tmp_path)
    r = run(tmp_path / "cfg.yaml")
    assert r.returncode == 0 and "TASK 4 PASSED" in r.stdout, r.stdout + r.stderr
    man = pd.read_csv(tmp_path / "out/coord_crops_m30/crop_manifest.csv")
    assert set(man.margin_mm) == {30} and man.crop_file.notna().all()
    assert set(man.study_id) == set(ids["train"] + ids["val"])

    cfg["crops"]["chosen_margin_mm"] = 25                          # not in the sweep
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(cfg))
    r = run(tmp_path / "bad.yaml")
    assert r.returncode != 0 and "not in the validation sweep" in r.stderr
