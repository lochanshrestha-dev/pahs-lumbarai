"""Test crops at the end of Phase 1 (PI, 14 Dec 2026, after the QC sign-off).

The three crop sets are cut for the test partition with the frozen train/val code:
only test studies are touched, labels are never read, the Task 6 offsets are the
frozen train ones (SHA-256 checked), and every check is structural.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")

from pahs_lumbarai.dicom_io import load_series  # noqa: E402
from test_seg_crops import fake_seg  # noqa: E402
from test_slices import test_make_level_stacks_end_to_end as build_trainval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def run(script, cfg, *extra, cwd):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *extra],
                          capture_output=True, text=True, cwd=cwd)


def test_test_crops_end_to_end(tmp_path):
    build_trainval(tmp_path)                          # train/val Task 6 + Task 7 runs, offsets frozen
    data, out, cfg_f = tmp_path / "lumbardisc", tmp_path / "out", tmp_path / "cfg.yaml"
    split = pd.read_csv(data / "split.csv")
    test_ids = set(split[split.partition == "test"].study_id)
    assert test_ids

    # test segmentations, as segment_lumbardisc.py --test would write them
    seg_dir = out / "seg_lumbardisc_test" / "seg"
    seg_dir.mkdir(parents=True)
    desc = pd.read_csv(data / "train_series_descriptions.csv")
    for r in desc[desc.series_description.str.startswith("Sagittal") & desc.study_id.isin(test_ids)].itertuples():
        s = load_series(data / "train_images", r.study_id, r.series_id)
        sitk.WriteImage(fake_seg(s), str(seg_dir / f"{r.study_id}_{r.series_id}.nii.gz"))

    # labels must not be read on test: make train.csv unreadable as labels
    (data / "train.csv").write_text("not,a,label,file\n1,2,3,4\n")
    cfg = yaml.safe_load(cfg_f.read_text())
    sha = hashlib.sha256((out / "seg_crops_m30" / "offsets.csv").read_bytes()).hexdigest()
    cfg["seg"]["offsets_sha256"] = sha
    cfg_f.write_text(yaml.safe_dump(cfg))

    # Task 4 code: reference crops
    r = run("make_coord_crops.py", cfg_f, "--test", cwd=tmp_path)
    assert r.returncode == 0 and "TEST CROPS PASSED" in r.stdout, r.stdout + r.stderr
    man = pd.read_csv(out / "coord_crops_m30_test" / "crop_manifest.csv")
    assert set(man.study_id) == test_ids and (man.margin_mm == 30).all()
    c = man[man.coord_id.notna()]
    assert len(c) and (c.status == "ok").all() and c.crop_file.notna().all()
    assert (man[man.coord_id.isna()].status == "no coordinate in RSNA file").all()
    assert not (out / "coord_crops_m30_test" / "sheets").exists()
    assert not (out / "coord_crops_m30_test" / "coverage_by_level.csv").exists()

    # Task 6 code: nnU-Net crops with the frozen offsets
    r = run("make_seg_crops.py", cfg_f, "--test", cwd=tmp_path)
    assert r.returncode == 0 and "TEST CROPS PASSED" in r.stdout, r.stdout + r.stderr
    t6 = out / "seg_crops_m30_test"
    man = pd.read_csv(t6 / "crop_manifest.csv")
    assert set(man.study_id) == test_ids and len(man) == 25 * len(test_ids)
    assert (man.partition == "test").all() and man.annotated.isna().all()
    assert (t6 / "offsets.csv").read_bytes() == (out / "seg_crops_m30" / "offsets.csv").read_bytes()
    for f in ("distances.csv", "distance_by_level.csv", "t1_t2_agreement.csv", "failures.csv", "sheets"):
        assert not (t6 / f).exists()
    assert json.loads((t6 / "run_info.json").read_text())["offsets_sha256"] == sha

    # Task 7 code: bundles
    r = run("make_level_stacks.py", cfg_f, "--test", cwd=tmp_path)
    assert r.returncode == 0 and "TEST BUNDLES PASSED" in r.stdout, r.stdout + r.stderr
    res = out / "level_stacks_m30_test"
    man = pd.read_csv(res / "stack_manifest.csv")
    assert set(man.study_id) == test_ids and len(man) == len(test_ids) * 5 * 2 * 4
    assert (man.partition == "test").all() and not (res / "sheets").exists()
    # train/val outputs untouched
    tv = pd.read_csv(out / "level_stacks_m30" / "stack_manifest.csv")
    assert not set(tv.study_id) & test_ids


def test_test_crops_refuse_changed_offsets_and_limit(tmp_path):
    build_trainval(tmp_path)
    out, cfg_f = tmp_path / "out", tmp_path / "cfg.yaml"
    (out / "seg_lumbardisc_test" / "seg").mkdir(parents=True)
    cfg = yaml.safe_load(cfg_f.read_text())
    cfg["seg"]["offsets_sha256"] = "0" * 64          # not the offsets on disk
    cfg_f.write_text(yaml.safe_dump(cfg))
    r = run("make_seg_crops.py", cfg_f, "--test", cwd=tmp_path)
    assert r.returncode != 0 and "not the frozen train offsets" in r.stderr, r.stdout + r.stderr
    assert not (out / "seg_crops_m30_test" / "crop_manifest.csv").exists()
    for script in ("make_coord_crops.py", "make_seg_crops.py", "make_level_stacks.py",
                   "segment_lumbardisc.py"):
        r = run(script, cfg_f, "--test", "--limit", "1", cwd=tmp_path)
        assert r.returncode != 0 and "without --limit" in r.stderr, script
