"""Objective 7 Task 4: calibration on regenerated predictions, and the freeze file (synthetic, CPU)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import make_long
from pahs_lumbarai.config import file_sha256
from pahs_lumbarai.metrics import PROB_COLS, to_long
from pahs_lumbarai.split import load_manifest, studies

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
MANIFEST = ROOT / "data/manifests/split_seed42.csv"
pytestmark = pytest.mark.skipif(not MANIFEST.is_file(), reason="split manifest not present")


def val_long(seed, n=60, shift=0.0):
    """Synthetic predictions on real validation study IDs (the scripts check the split)."""
    ids = np.array(sorted(studies(load_manifest(MANIFEST), "val"))[:n])
    base = make_long(n, seed=7, missing=0.0)                # same labels for every model
    rng = np.random.default_rng(seed)
    y = base.true_label.to_numpy().reshape(n, 25)
    z = rng.normal(size=(n, 25, 3)) * 2
    z[np.arange(n)[:, None], np.arange(25)[None, :], y] += 3
    p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    df = to_long(ids, y, p)
    df[PROB_COLS[0]] = df[PROB_COLS[0]] + shift
    return df


def write_run(d: Path, df, info: dict, ckpt=b"weights"):
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "val_predictions.csv", index=False)
    (d / "best.pt").write_bytes(ckpt)
    (d / "run_info.json").write_text(json.dumps(info))


def write_pred(d: Path, df, run, train_dir: Path):
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "predictions.csv", index=False)
    (d / "run_info.json").write_text(json.dumps(dict(
        run=run, partition="val", checkpoint_sha256=file_sha256(train_dir / "best.pt"),
        val_predictions_sha256=file_sha256(train_dir / "val_predictions.csv"),
        predictions_sha256=file_sha256(d / "predictions.csv"), git=dict(commit="abc"))))


def setup(tmp_path, pass2_shift=0.0):
    sha = file_sha256(MANIFEST)
    vit = [f"nnunet_vit_dwce_s{s}" for s in (42, 43, 44)]
    b4 = [f"nnunet_dwce_s{s}" for s in (42, 43, 44)]
    runs, p1, p2 = tmp_path / "runs", tmp_path / "final/val_pass1", tmp_path / "final/val_pass2"
    for i, n in enumerate(vit):
        train = val_long(i)
        regen = train.copy()
        regen[PROB_COLS] = regen[PROB_COLS] * (1 + 1e-7)            # differs a little from training time
        write_run(runs / n, train, dict(manifest_sha256=sha, seed=42 + i, loss="dwce", source="nnunet",
                                        arch="vit", git=dict(commit="c0"), best=dict(best_epoch=3, best=0.5)),
                  ckpt=f"ckpt{i}".encode())
        write_pred(p1 / n, regen, n, runs / n)
        r2 = regen.copy()
        r2[PROB_COLS[0]] = r2[PROB_COLS[0]] + pass2_shift
        write_pred(p2 / n, r2, n, runs / n)
    bt, bf = {}, {}
    for i, n in enumerate(b4):
        df = val_long(10 + i)
        (runs / n).mkdir(parents=True)
        df.to_csv(runs / n / "val_predictions.csv", index=False)
        h = file_sha256(runs / n / "val_predictions.csv")
        bt[n] = dict(T=2.0 + i, val_predictions_sha256=h)
        bf[n] = dict(seed=42 + i, checkpoint_sha256=f"b4ck{i}", val_predictions_sha256=h, T=2.0 + i,
                     commit="c1", best_epoch=5)
    (tmp_path / "b4_t.json").write_text(json.dumps(dict(split_sha256=sha, models=bt)))
    (tmp_path / "b4_freeze.json").write_text(json.dumps(dict(split_sha256=sha, models=bf,
                                                             signed_off=dict(by="PI", date="2026-12-17"))))
    return runs, p1, p2, vit


def calibrate(tmp_path, runs, p1, vit, freeze):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/calibrate_stage2.py"),
                        "--runs", *[str(runs / n) for n in vit], "--predictions", *[str(p1 / n) for n in vit],
                        "--out", str(tmp_path / "cal"), "--freeze", str(freeze)],
                       capture_output=True, text=True, cwd=ROOT)
    return r


def test_calibration_fits_on_regenerated_predictions(tmp_path):
    runs, p1, p2, vit = setup(tmp_path)
    fz = tmp_path / "vit_t.json"
    r = calibrate(tmp_path, runs, p1, vit, fz)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    m = json.loads(fz.read_text())["models"][vit[0]]
    assert m["val_predictions_sha256"] == file_sha256(p1 / vit[0] / "predictions.csv")
    assert m["training_val_predictions_sha256"] == file_sha256(runs / vit[0] / "val_predictions.csv")
    assert m["checkpoint_sha256"] == file_sha256(runs / vit[0] / "best.pt")
    # frozen: a second fit never overwrites the file
    r2 = calibrate(tmp_path, runs, p1, vit, fz)
    assert r2.returncode != 0 and "never refitted" in (r2.stdout + r2.stderr)


def test_calibration_refuses_predictions_from_another_checkpoint(tmp_path):
    runs, p1, p2, vit = setup(tmp_path)
    (runs / vit[0] / "best.pt").write_bytes(b"something else")
    r = calibrate(tmp_path, runs, p1, vit, tmp_path / "vit_t.json")
    assert r.returncode != 0 and not (tmp_path / "vit_t.json").exists()
    assert "[FAIL] nnunet_vit_dwce_s42: regenerated predictions are this run's" in r.stdout


def build(tmp_path, runs, p1, p2):
    from freeze_objective7 import build as b
    return b(p1, p2, tmp_path / "vit_t.json", tmp_path / "b4_t.json", tmp_path / "b4_freeze.json",
             runs, file_sha256(MANIFEST), set(studies(load_manifest(MANIFEST), "val")))


def test_freeze_written_when_everything_matches(tmp_path):
    runs, p1, p2, vit = setup(tmp_path)
    assert calibrate(tmp_path, runs, p1, vit, tmp_path / "vit_t.json").returncode == 0
    payload, checks = build(tmp_path, runs, p1, p2)
    assert payload is not None, [c for c in checks if not c[1]]
    assert len(payload["models"]) == 6 and payload["signed_off"] is None
    assert payload["ensembles"]["E3"]["weight"] == pytest.approx(1 / 6)
    assert set(payload["ensembles"]["E3"]["members"]) == set(payload["models"])
    v = payload["models"][vit[1]]
    assert v["val_predictions_sha256"] == file_sha256(p1 / vit[1] / "predictions.csv")
    assert payload["temperature_files"]["data/calibration/stage2_vit_temperatures.json"] == file_sha256(tmp_path / "vit_t.json")


def test_freeze_refused_if_second_pass_differs_at_all(tmp_path):
    runs, p1, p2, vit = setup(tmp_path, pass2_shift=1e-12)
    assert calibrate(tmp_path, runs, p1, vit, tmp_path / "vit_t.json").returncode == 0
    payload, checks = build(tmp_path, runs, p1, p2)
    assert payload is None
    assert any("second inference pass" in n and not ok for n, ok, _ in checks)


def test_freeze_refused_if_b4_file_unsigned_or_t_disagrees(tmp_path):
    runs, p1, p2, vit = setup(tmp_path)
    assert calibrate(tmp_path, runs, p1, vit, tmp_path / "vit_t.json").returncode == 0
    f = json.loads((tmp_path / "b4_freeze.json").read_text())
    f["signed_off"] = None
    f["models"]["nnunet_dwce_s43"]["T"] = 9.9
    (tmp_path / "b4_freeze.json").write_text(json.dumps(f))
    payload, checks = build(tmp_path, runs, p1, p2)
    failed = {n for n, ok, _ in checks if not ok}
    assert payload is None
    assert "B4 freeze.json is the signed Phase 2 file" in failed
    assert "nnunet_dwce_s43: checkpoint, predictions hash and T agree" in failed


def test_sign_adds_only_the_sign_off(tmp_path):
    out = tmp_path / "freeze.json"
    out.write_text(json.dumps(dict(signed_off=None, models={"a": 1})))
    cmd = [sys.executable, str(ROOT / "scripts/freeze_objective7.py"), "--out", str(out)]
    assert subprocess.run(cmd + ["--sign", "PI", "--date", "2026-12-21"], cwd=ROOT).returncode == 0
    d = json.loads(out.read_text())
    assert d == dict(signed_off=dict(by="PI", date="2026-12-21"), models={"a": 1})
    assert subprocess.run(cmd + ["--sign", "PI", "--date", "2026-12-22"], cwd=ROOT, capture_output=True).returncode != 0
