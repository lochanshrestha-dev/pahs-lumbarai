"""Task 7: per-level bundles (slice selection) on synthetic geometry and DICOM."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")

from pahs_lumbarai import slices as T  # noqa: E402
from pahs_lumbarai.dicom_io import load_series  # noqa: E402
from test_coords_crops import AX, ROWS, COLS, make_lumbardisc  # noqa: E402
from test_seg_crops import fake_seg  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
C15, S15 = np.cos(np.radians(15)), np.sin(np.radians(15))
AX15 = [1, 0, 0, 0, C15, S15]                     # axial tilted 15 deg about L-R


def fake_series(ipps, iops, spacing=(0.5, 0.5), shape=(ROWS, COLS)):
    ipps = np.asarray(ipps, float)
    iops = np.asarray(iops, float)
    return SimpleNamespace(ipp=ipps, iops=iops, iop=iops[0], pixel_spacing=spacing, image_shape=shape,
                           positions=ipps @ np.cross(iops[0][:3], iops[0][3:]))


def tilted_normal(iop):
    return np.cross(np.asarray(iop[:3], float), np.asarray(iop[3:], float))


# ---------------------------------------------------------------- unit tests
def test_axial_blocks_split_by_orientation_and_gap():
    ipps = [[0, 0, z] for z in (0, 4, 8, 30, 34)] + [[0, 0, 60 + 4 * k] for k in range(3)]
    iops = [AX] * 5 + [AX15] * 3
    s = fake_series(ipps, iops)
    b = T.axial_blocks(s)
    assert sorted(map(sorted, b)) == [[0, 1, 2], [3, 4], [5, 6, 7]]


def test_block_stack_repeats_edge():
    assert T.block_stack([10, 11, 12], 1, 2) == ([10, 10, 11, 12, 12], 2)
    assert T.block_stack([10, 11, 12, 13, 14], 2, 2) == ([10, 11, 12, 13, 14], 0)
    assert T.block_stack([7], 0, 2) == ([7] * 5, 4)


def test_choose_axial_prefers_parallel_block_then_distance():
    p = np.array([0.0, 0.0, 20.0])
    si = np.array([0, 0, 1.0])
    # straight block: nearest slice 2 mm away; tilted block: passes through the point
    straight = fake_series([[0, 0, z] for z in (14, 18, 22)], [AX] * 3)
    n15 = tilted_normal(AX15)
    tilted = fake_series([p + (k - 1) * 4 * n15 for k in range(3)], [AX15] * 3)
    ch = T.choose_axial([("a", straight), ("b", tilted)], p, si, max_mm=6, tie_deg=3)
    assert ch["series_id"] == "a" and ch["dist_mm"] == pytest.approx(2) and ch["angle_deg"] < 1e-6
    # without an S-I axis the nearer block wins
    ch = T.choose_axial([("a", straight), ("b", tilted)], p, None, max_mm=6, tie_deg=3)
    assert ch["series_id"] == "b"
    # two parallel blocks: the nearer one
    near = fake_series([[0, 0, z] for z in (19, 23)], [AX] * 2)
    ch = T.choose_axial([("a", straight), ("c", near)], p, si, max_mm=6, tie_deg=3)
    assert ch["series_id"] == "c"
    # nothing within reach
    assert T.choose_axial([("a", straight)], np.array([0, 0, 40.0]), si, 6, 3) is None


def test_plane_line_on_sagittal():
    # sagittal slice: cols run anterior->posterior (+y), rows run downwards (-z), 1 mm pixels
    sag = fake_series([[0, -50, 60]], [[0, 1, 0, 0, 0, -1]], spacing=(1.0, 1.0), shape=(100, 100))
    ax = fake_series([[0, 0, 20]], [AX])
    (x0, y0), (x1, y1) = T.plane_line_on_slice(sag, 0, ax, 0)
    assert y0 == pytest.approx(40) and y1 == pytest.approx(40)        # z = 60 - row -> row 40
    # clipped to +/-10 mm around the centre's projection (row 40, col 30)
    (x0, y0), (x1, y1) = T.plane_line_on_slice(sag, 0, ax, 0, np.array([0, -20.0, 25]), 10)
    assert (x0, y0, x1, y1) == pytest.approx((20, 40, 40, 40))
    tilt = fake_series([[0, 0, 20]], [AX15])
    (x0, y0), (x1, y1) = T.plane_line_on_slice(sag, 0, tilt, 0)
    assert abs((y1 - y0) / (x1 - x0)) == pytest.approx(np.tan(np.radians(15)), rel=1e-6)


# ---------------------------------------------------------------- end to end
def write_slices(root, study, series, ipps, iops):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    d = Path(root) / str(study) / str(series)
    d.mkdir(parents=True)
    for k, (ipp, iop) in enumerate(zip(ipps, iops)):
        inst = k + 1
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(d / f"{inst}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.InstanceNumber = inst
        ds.ImagePositionPatient = [float(v) for v in ipp]
        ds.ImageOrientationPatient = [float(v) for v in iop]
        ds.PixelSpacing = [0.5, 0.5]
        ds.Rows, ds.Columns = ROWS, COLS
        ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 16, 16, 15
        ds.PixelRepresentation = 0
        ds.PhotometricInterpretation = "MONOCHROME2"
        img = (np.add.outer(np.arange(ROWS), np.arange(COLS)) % 50 + 10 * k).astype(np.uint16)
        ds.PixelData = img.tobytes()
        try:
            ds.save_as(d / f"{inst}.dcm", enforce_file_format=True)
        except TypeError:
            ds.save_as(d / f"{inst}.dcm", write_like_original=False)


# synthetic sagittal geometry (test_coords_crops.write_series, SAG): z = 60 - 0.5 * row,
# y = -40 + 0.5 * col; discs at z 45, 32.5, 20, 7.5, -15; disc x centroid -64.5
AX_X0, AX_Y0 = -105.0, -50.0                     # axial pixel (col, row) -> x = -105 + 0.5 col
POINT = np.array([-64.5, -50 + 0.5 * 90, 21.0])   # midpoint of the two subarticular points


def make_consistent_axial(data: Path, ids):
    """Replace each study's axial series with three blocks that pass through the
    sagittal discs: A straight through L3-L4 (z 17, 21, 25), B tilted 15 deg through
    the L3-L4 subarticular midpoint, C straight at L4-L5 (z 3.5, 7.5). Subarticular
    coordinates: L3-L4 on A's middle slice, L4-L5 on C's upper slice; none elsewhere."""
    img = data / "train_images"
    c = pd.read_csv(data / "train_label_coordinates.csv")
    c = c[~c.condition.str.contains("Subarticular")]
    n15 = tilted_normal(AX15)
    rows = []
    for s in [x for v in ids.values() for x in v]:
        se = s * 10 + 3
        shutil.rmtree(img / str(s) / str(se))
        ipps, iops = [], []
        for z in (17, 21, 25):                                         # A: instances 1-3
            ipps.append([AX_X0, AX_Y0, z]), iops.append(AX)
        r15, c15 = np.array(AX15[:3], float), np.array(AX15[3:], float)
        mid = POINT - 0.5 * 80 * r15 - 0.5 * 80 * c15                  # point at pixel (80, 80)
        for k in range(3):                                             # B: instances 4-6
            ipps.append(mid + (k - 1) * 4 * n15), iops.append(AX15)
        for z in (3.5, 7.5):                                           # C: instances 7-8
            ipps.append([AX_X0, AX_Y0, z]), iops.append(AX)
        write_slices(img, s, se, ipps, iops)
        for side, col in (("Left", 94), ("Right", 68)):
            rows.append((s, se, 2, f"{side} Subarticular Stenosis", "L3/L4", col, 90))
            rows.append((s, se, 8, f"{side} Subarticular Stenosis", "L4/L5", col, 90))
    c = pd.concat([c, pd.DataFrame(rows, columns=c.columns)], ignore_index=True)
    c.to_csv(data / "train_label_coordinates.csv", index=False)


def test_make_level_stacks_end_to_end(tmp_path):
    data = tmp_path / "lumbardisc"
    data.mkdir()
    ids = make_lumbardisc(data)
    make_consistent_axial(data, ids)
    out = tmp_path / "out"
    seg_dir = out / "seg_lumbardisc" / "seg"
    seg_dir.mkdir(parents=True)
    desc = pd.read_csv(data / "train_series_descriptions.csv")
    for r in desc[desc.series_description.str.startswith("Sagittal")].itertuples():
        if r.study_id in ids["test"]:
            continue
        s = load_series(data / "train_images", r.study_id, r.series_id)
        sitk.WriteImage(fake_seg(s), str(seg_dir / f"{r.study_id}_{r.series_id}.nii.gz"))
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(lumbardisc=str(data), out_dir=str(out))
    cfg["split"]["manifest"] = str(data / "split.csv")
    cfg["crops"].update(workers=1, review_n_studies=1, review_n_worst=2)
    cfg["slices"].update(review_n_studies=1)
    cfg["nnunet"]["inputs_dir"] = str(tmp_path / "none")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_seg_crops.py"), "--config",
                        str(tmp_path / "cfg.yaml")], capture_output=True, text=True, cwd=tmp_path)
    # Task 6 fails its own "all 25 offsets" check here (no subarticular coordinates at three
    # levels); its tables are written. Zero offsets for those outputs put the axial centre
    # on the disc, where no axial block reaches.
    assert "TASK 6 CHECKS" in r.stdout, r.stdout + r.stderr
    t6 = out / "seg_crops_m30"
    off = pd.read_csv(t6 / "offsets.csv")
    miss = [f"{c}_{lv}" for c in ("left_subarticular_stenosis", "right_subarticular_stenosis")
            for lv in ("l1_l2", "l2_l3", "l5_s1")]
    assert not set(miss) & set(off.output)
    off = pd.concat([off, pd.DataFrame({"output": miss, "off_lr": 0.0, "off_ap": 0.0, "off_si": 0.0})])
    off.to_csv(t6 / "offsets.csv", index=False)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_level_stacks.py"), "--config",
                        str(tmp_path / "cfg.yaml")], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "TASK 7 PASSED" in r.stdout

    res = out / "level_stacks_m30"
    man = pd.read_csv(res / "stack_manifest.csv")
    assert set(man.study_id) == set(ids["train"] + ids["val"])                 # test never touched
    assert len(man) == 3 * 5 * 2 * 4
    ax = man[man["stack"] == "ax_t2"].set_index(["study_id", "level", "source"])
    for s in ids["train"] + ids["val"]:
        for src in ("nnunet", "coords"):
            a = ax.loc[(s, "l3_l4", src)]
            # block A (straight, instances 1-3), not the tilted block B through the same point
            assert a.status == "ok" and a.block_size == 3 and a.instance_number == 2
            i = int(a.slice_index)
            assert a.slice_indices == f"{i - 1};{i - 1};{i};{i + 1};{i + 1}" and a.n_repeated == 2
            b = ax.loc[(s, "l4_l5", src)]
            assert b.status == "ok" and b.block_size == 2 and b.instance_number == 8 and b.n_repeated == 3
            for lv in ("l1_l2", "l2_l3", "l5_s1"):
                want = T.F_NO_AXIAL if src == "nnunet" else T.F_NO_COORD
                assert ax.loc[(s, lv, src)].status == want
        assert ax.loc[(s, "l3_l4", "nnunet")].angle_deg < 1e-3
    # sagittal stacks: every level, both pathways
    sag = man[man["stack"] != "ax_t2"]
    assert (sag.status == "ok").all()
    mid = sag[(sag["stack"] == "sag_t2_mid") & (sag.source == "coords")]
    assert (mid.slice_index == 7).all()                       # canal coordinate on instance 8 of 15, reversed
    # nnU-Net and reference stacks agree here (identical studies, offsets reproduce the points)
    f = np.load(res / "stacks" / "201.npz")
    for lv in ("l3_l4", "l4_l5"):
        for st in T.STACKS:
            a, b = f[T.stack_key(lv, st, "nnunet")], f[T.stack_key(lv, st, "coords")]
            assert a.shape == (5, 128, 128) and a.dtype == np.uint8
            assert np.abs(a.astype(int) - b.astype(int)).max() <= 1
    # the repeated edge slice is a copy, not a blank
    e = f[T.stack_key("l4_l5", "ax_t2", "nnunet")]
    assert all(e[i].any() for i in range(5))
    assert (e[0] == e[1]).all() and (e[3] == e[4]).all() and (e[2] == e[3]).all()
    bundle = pd.read_csv(res / "bundle_manifest.csv")
    assert len(bundle) == 3 * 5 * 2
    full = bundle[bundle.n_stacks == 4]
    assert set(full.level) == {"l3_l4", "l4_l5"}
    info = json.loads((res / "run_info.json").read_text())
    assert all(c["passed"] for c in info["checks"])
    assert len(list((res / "sheets").glob("*.png"))) == 2 * 4 + 1


def test_qc_page_after_task7(tmp_path):
    """Task 8: the QC page on the synthetic Task 7 run: one validation study, both
    pathways, all cells present, script syntax valid."""
    test_make_level_stacks_end_to_end(tmp_path)
    cfg = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    cfg["qc"] = {"n_studies": 1, "seed": 1}
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_qc_pages.py"), "--config",
                        str(tmp_path / "cfg.yaml")], capture_output=True, text=True, cwd=tmp_path)
    # the only validation study (201) was on the Task 7 sheets, so it is excluded and the
    # QC set is empty: that fails
    assert r.returncode != 0 and "0 validation studies" in r.stdout, r.stdout + r.stderr
    q = tmp_path / "out" / "qc_m30"
    info = json.loads((tmp_path / "out" / "level_stacks_m30" / "run_info.json").read_text())
    assert info["review_studies"] == [201]
    # without the exclusion (no Task 7 run_info), study 201 gets two screens
    (tmp_path / "out" / "level_stacks_m30" / "run_info.json").unlink()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_qc_pages.py"), "--config",
                        str(tmp_path / "cfg.yaml")], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    cs = pd.read_csv(q / "qc_cases.csv")
    assert sorted(cs.source) == ["coords", "nnunet"] and set(cs.study_id) == {201}
    html = (q / "qc.html").read_text()
    data = json.loads(html.split("const DATA = ", 1)[1].split(";\nconst KEY", 1)[0])
    assert len(data["screens"]) == 2
    for s in data["screens"]:
        assert set(s["cells"]) == set(data["levels"]) and len(data["levels"]) == 5
        for lv, row in s["cells"].items():
            assert set(row) == set(T.STACKS)
            for c in row.values():
                assert ("img" in c and (q / c["img"]).is_file()) or "missing" in c
        assert s["scout"] and (q / s["scout"]).is_file()
    # the hidden pathway is not printed anywhere on screen
    assert "nnunet" not in html.split("<script>")[0]
    js = html.split("<script>", 1)[1].split("</script>", 1)[0]
    node = shutil.which("node")
    if node:
        (tmp_path / "page.js").write_text(js)
        assert subprocess.run([node, "--check", str(tmp_path / "page.js")]).returncode == 0
