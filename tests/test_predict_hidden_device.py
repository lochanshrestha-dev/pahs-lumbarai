"""predict_hidden_device.py: the frozen script with only its device line changed."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pahs_lumbarai.config import read_csv_exact

pytest.importorskip("pydicom")
pytest.importorskip("SimpleITK")
torch = pytest.importorskip("torch")

from test_predict_hidden_o7 import COLS, ROOT, run, setup, sha  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import predict_hidden_device as W  # noqa: E402

OUTS = ["wide_nnunet_dwce_s42", "wide_nnunet_vit_dwce_s44", "ens_e1", "ens_e2", "submission_e2"]


def run_wrapped(device, cfg_f, hid, runs, b4_t, p2, o7, tmp_path):
    code = ("import sys; sys.argv = sys.argv[1:]; "
            f"sys.path.insert(0, r'{ROOT}/scripts'); import predict_hidden_device as W; m = W.load('{device}'); "
            f"m.TEMPERATURES_SHA256 = '{sha(b4_t)}'; m.O7_FREEZE_SHA256 = '{sha(o7)}'; m.main()")
    args = [sys.executable, "-c", code, "predict_hidden.py", "--config", str(cfg_f), "--hidden", str(hid),
            "--submit", "e2", "--out", str(tmp_path / "submission.csv"), "--freeze", str(p2),
            "--temperatures", str(b4_t), "--o7-freeze", str(o7), "--search", str(runs)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(args, capture_output=True, text=True, cwd=tmp_path, env=env)


def test_only_the_device_line_changes():
    src = W.SCRIPT.read_text(encoding="utf-8")
    new = src.replace(W.DEVICE_LINE, 'device = torch.device("mps")')
    diff = [(a, b) for a, b in zip(src.split("\n"), new.split("\n")) if a != b]
    assert len(src.split("\n")) == len(new.split("\n")) and len(diff) == 1
    assert diff[0][0].strip() == W.DEVICE_LINE and diff[0][1].strip() == 'device = torch.device("mps")'


def test_a_changed_script_or_unknown_device_is_refused(tmp_path):
    f = tmp_path / "predict_hidden.py"
    f.write_bytes(W.SCRIPT.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="not the frozen version"):
        W.load("cpu", f)
    with pytest.raises(ValueError):
        W.load("cuda")


def test_wrapper_gives_the_frozen_scripts_outputs(tmp_path):
    cfg_f, hid, runs, b4_t, p2, o7, ids, out, T, b4, vit = setup(tmp_path)
    res = out / "final" / "hidden"
    # the frozen script itself, kept off CUDA so that both runs are on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"], old = "", os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        r = run(cfg_f, hid, runs, b4_t, p2, o7, "e2", tmp_path)
    finally:
        os.environ.pop("CUDA_VISIBLE_DEVICES") if old is None else os.environ.update(CUDA_VISIBLE_DEVICES=old)
    assert r.returncode == 0, r.stderr[-3000:]
    ref = {k: (res / f"{k}.csv").read_bytes() for k in OUTS}
    refp = {k: read_csv_exact(res / f"{k}.csv")[COLS].to_numpy() for k in OUTS}
    for k in OUTS:
        (res / f"{k}.csv").unlink()
    r = run_wrapped("cpu", cfg_f, hid, runs, b4_t, p2, o7, tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    assert all((res / f"{k}.csv").read_bytes() == ref[k] for k in OUTS)
    if torch.backends.mps.is_available():
        for k in OUTS:
            (res / f"{k}.csv").unlink()
        r = run_wrapped("mps", cfg_f, hid, runs, b4_t, p2, o7, tmp_path)
        assert r.returncode == 0, r.stderr[-3000:]
        for k in OUTS:
            np.testing.assert_allclose(read_csv_exact(res / f"{k}.csv")[COLS].to_numpy(), refp[k], rtol=0, atol=1e-4)
