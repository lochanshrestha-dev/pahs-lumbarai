"""Objective 7 rehearsal F2: --val-only on the train/val path (synthetic, CPU).

With the same segmentations, the validation-only run must give exactly the validation
bundles of the full train/val run (frozen offsets instead of relearned ones)."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("pydicom")
pytest.importorskip("SimpleITK")

from test_slices import test_make_level_stacks_end_to_end as build_trainval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def run(script, cfg, *extra, cwd):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *extra],
                          capture_output=True, text=True, cwd=cwd)


def test_val_only_reproduces_the_validation_bundles(tmp_path):
    build_trainval(tmp_path)
    data, out, cfg_f = tmp_path / "lumbardisc", tmp_path / "out", tmp_path / "cfg.yaml"
    split = pd.read_csv(data / "split.csv")
    val_ids = set(split[split.partition == "val"].study_id)
    assert val_ids

    out2 = tmp_path / "out2"
    cfg = yaml.safe_load(cfg_f.read_text())
    cfg["seg"]["offsets_sha256"] = hashlib.sha256((out / "seg_crops_m30" / "offsets.csv").read_bytes()).hexdigest()
    cfg["paths"]["out_dir"] = str(out2)
    cfg["nnunet"]["inputs_dir"] = str(tmp_path / "inputs")          # the frozen Task 6 run, "attached"
    (tmp_path / "inputs").mkdir()
    shutil.copytree(out / "seg_crops_m30", tmp_path / "inputs" / "seg_crops_m30")
    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text(yaml.safe_dump(cfg))

    # the validation segmentations, as segment_lumbardisc.py --val-only would write them
    (out2 / "seg_lumbardisc" / "seg").mkdir(parents=True)
    for f in (out / "seg_lumbardisc" / "seg").glob("*.nii.gz"):
        if int(f.name.split("_")[0]) in val_ids:
            shutil.copyfile(f, out2 / "seg_lumbardisc" / "seg" / f.name)
    if (out / "seg_lumbardisc" / "series_info.csv").is_file():
        si = pd.read_csv(out / "seg_lumbardisc" / "series_info.csv")
        si[si.case.str.split("_").str[0].astype(int).isin(val_ids)].to_csv(
            out2 / "seg_lumbardisc" / "series_info.csv", index=False)

    r = run("make_seg_crops.py", cfg2, "--val-only", cwd=tmp_path)
    assert r.returncode == 0 and "TASK 6 PASSED" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    assert (out2 / "seg_crops_m30" / "offsets.csv").read_bytes() == (out / "seg_crops_m30" / "offsets.csv").read_bytes()
    r = run("make_level_stacks.py", cfg2, "--val-only", cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]

    a = pd.read_csv(out / "level_stacks_m30" / "stack_manifest.csv")
    b = pd.read_csv(out2 / "level_stacks_m30" / "stack_manifest.csv")
    assert set(b.study_id) == val_ids
    a = a[a.study_id.isin(val_ids)].sort_values(["study_id", "level", "source", "stack"]).reset_index(drop=True)
    b = b.sort_values(["study_id", "level", "source", "stack"]).reset_index(drop=True)
    cols = ["study_id", "level", "source", "stack", "status", "series_id", "slice_indices",
            "centre_x_mm", "centre_y_mm", "centre_z_mm", "crop_key"]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    for s in val_ids:
        za, zb = np.load(out / "level_stacks_m30" / "stacks" / f"{s}.npz"), np.load(out2 / "level_stacks_m30" / "stacks" / f"{s}.npz")
        assert set(za) == set(zb) and all(np.array_equal(za[k], zb[k]) for k in za)


def test_val_only_refuses_other_modes(tmp_path):
    cfg_f = tmp_path / "cfg.yaml"
    cfg_f.write_text(yaml.safe_dump(yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())))
    for script in ("segment_lumbardisc.py", "make_seg_crops.py", "make_level_stacks.py"):
        for extra in (["--test"], ["--hidden", str(tmp_path)], ["--limit", "1"]):
            r = run(script, cfg_f, "--val-only", *extra, cwd=tmp_path)
            assert r.returncode != 0 and "--val-only" in r.stderr, (script, extra, r.stderr[-500:])
