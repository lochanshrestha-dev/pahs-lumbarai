"""Phase 2 Task 4 comparison script, end to end on synthetic runs."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
GRADES = np.array(["Normal/Mild", "Moderate", "Severe"], dtype=object)


def _setup(tmp_path, skills):
    from pahs_lumbarai.config import file_sha256
    from pahs_lumbarai.constants import LABEL_COLS
    from pahs_lumbarai.metrics import summarize, to_long
    from pahs_lumbarai.split import load_manifest, studies
    man = ROOT / "data/manifests/split_seed42.csv"
    va = np.array(sorted(studies(load_manifest(man), "val")))
    rng = np.random.default_rng(0)
    y = rng.choice(3, (len(va), 25), p=[0.75, 0.17, 0.08])
    y[rng.random(y.shape) < 0.05] = -1
    data = tmp_path / "lumbardisc"
    data.mkdir()
    tc = pd.DataFrame({"study_id": va})
    for j, c in enumerate(LABEL_COLS):
        g = GRADES[np.clip(y[:, j], 0, 2)]
        g[y[:, j] < 0] = np.nan
        tc[c] = g
    tc.to_csv(data / "train.csv", index=False)
    inputs = tmp_path / "input"
    sha = file_sha256(man)
    for loss, skill in skills.items():
        for seed in (42, 43, 44):
            r = np.random.default_rng(seed * 7 + len(loss))
            lg = r.normal(size=(len(va), 25, 3))
            lg[np.arange(len(va))[:, None], np.arange(25)[None], np.clip(y, 0, 2)] += skill
            p = np.exp(lg) / np.exp(lg).sum(-1, keepdims=True)
            vp = to_long(va, y, p)
            # session 1 and 2 outputs attached as separate inputs
            d = inputs / ("s1" if loss in ("dwce", "ce_ord") else "s2") / "outputs/stage2" / f"coords_{loss}_s{seed}"
            d.mkdir(parents=True)
            vp.to_csv(d / "val_predictions.csv", index=False)
            q = summarize(vp)[1]["macro_qwk"]
            pd.DataFrame(dict(epoch=range(12), rank_violations=0.0)).to_csv(d / "history.csv", index=False)
            (d / "run_info.json").write_text(json.dumps(dict(
                finished=True, smoke=False, manifest_sha256=sha, time_utc="2026-12-15T00:00:00",
                hours=2.0, git=dict(commit="abcdef0"), best=dict(best=q, best_epoch=1, bad=10))))
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"]["out_dir"] = str(tmp_path / "out")
    cfg["paths"]["lumbardisc"] = str(data)
    cfg_f = tmp_path / "cfg.yaml"
    cfg_f.write_text(yaml.safe_dump(cfg))
    return cfg_f, inputs


def _run(cfg_f, inputs, tmp_path):
    return subprocess.run([sys.executable, str(ROOT / "scripts/compare_losses.py"), "--config", str(cfg_f),
                           "--search", str(inputs), "--n-boot", "200"],
                          capture_output=True, text=True, cwd=ROOT)


def test_compare_losses_end_to_end(tmp_path):
    cfg_f, inputs = _setup(tmp_path, dict(dwce=0.8, corn=2.0, coral=0.8, ce_ord=0.8))
    r = _run(cfg_f, inputs, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((tmp_path / "out/task4_losses/summary.json").read_text())
    assert all(c["passed"] for c in s["checks"])
    assert s["rule"]["corn"]["meets_rule"] and not s["rule"]["coral"]["meets_rule"]
    assert not s["rule"]["ce_ord"]["named_in_rule"]
    assert "corn meet(s) the rule" in s["verdict"]
    assert len(pd.read_csv(tmp_path / "out/task4_losses/runs.csv")) == 12


def test_compare_losses_fails_on_missing_run(tmp_path):
    import shutil
    cfg_f, inputs = _setup(tmp_path, dict(dwce=0.8, corn=0.8, coral=0.8, ce_ord=0.8))
    shutil.rmtree(inputs / "s2/outputs/stage2/coords_coral_s44")
    r = _run(cfg_f, inputs, tmp_path)
    assert r.returncode == 1
    assert "[FAIL] Every run found" in r.stdout


def test_ce_ord_is_reported_only(tmp_path):
    """PI, 15 Dec 2026: ce_ord never meets the Section 8 rule, however large its gain."""
    cfg_f, inputs = _setup(tmp_path, dict(dwce=0.8, corn=0.8, coral=0.8, ce_ord=2.0))
    r = _run(cfg_f, inputs, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((tmp_path / "out/task4_losses/summary.json").read_text())
    ce = s["rule"]["ce_ord"]
    assert ce["gain_at_least_0_04"] and ce["ci_excludes_zero"]
    assert ce["reported_only"] and not ce["meets_rule"]
    assert "neither CORN nor CORAL meets the rule" in s["verdict"]
