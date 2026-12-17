"""Phase 2 Task 5 comparison script (coordinates vs nnU-Net), end to end on synthetic runs."""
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
    m = load_manifest(man)
    va = np.array(sorted(studies(m, "val")))
    tr = np.array(sorted(studies(m, "train")))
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
    for arm, skill in skills.items():
        for seed in (42, 43, 44):
            r = np.random.default_rng(seed * 7 + len(arm))
            lg = r.normal(size=(len(va), 25, 3))
            lg[np.arange(len(va))[:, None], np.arange(25)[None], np.clip(y, 0, 2)] += skill
            p = np.exp(lg) / np.exp(lg).sum(-1, keepdims=True)
            vp = to_long(va, y, p)
            d = inputs / arm / "outputs/stage2" / f"{arm}_dwce_s{seed}"
            d.mkdir(parents=True)
            vp.to_csv(d / "val_predictions.csv", index=False)
            q = summarize(vp)[1]["macro_qwk"]
            pd.DataFrame(dict(epoch=range(12), rank_violations=np.nan)).to_csv(d / "history.csv", index=False)
            (d / "run_info.json").write_text(json.dumps(dict(
                finished=True, smoke=False, manifest_sha256=sha, time_utc="2026-12-16T00:00:00",
                hours=1.0, git=dict(commit="abcdef0"), best=dict(best=q, best_epoch=1, bad=10))))
    verdicts = tmp_path / "level_shift_review.csv"
    pd.DataFrame(dict(study_id=list(va[:4]) + list(tr[:3]),
                      partition=["val"] * 4 + ["train"] * 3,
                      verdict=["transitional", "transitional", "nnunet_error", None, "rsna_error", None, None],
                      note=None)).to_csv(verdicts, index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"]["out_dir"] = str(tmp_path / "out")
    cfg["paths"]["lumbardisc"] = str(data)
    cfg_f = tmp_path / "cfg.yaml"
    cfg_f.write_text(yaml.safe_dump(cfg))
    return cfg_f, inputs, verdicts


def _run(cfg_f, inputs, verdicts):
    return subprocess.run([sys.executable, str(ROOT / "scripts/compare_localizer.py"), "--config", str(cfg_f),
                           "--search", str(inputs), "--verdicts", str(verdicts), "--n-boot", "200"],
                          capture_output=True, text=True, cwd=ROOT)


def test_compare_localizer_end_to_end(tmp_path):
    cfg_f, inputs, verdicts = _setup(tmp_path, dict(coords=2.0, nnunet=0.8))
    r = _run(cfg_f, inputs, verdicts)
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "out/task5_localizer"
    s = json.loads((out / "summary.json").read_text())
    assert all(c["passed"] for c in s["checks"])
    assert s["localization_limitation"] and "headline limitation" in s["verdict"]
    b = pd.read_csv(out / "boundary.csv").set_index(["arm", "boundary"])
    assert len(b) == 9 and b.index[b.rule].tolist() == [("nnunet", "outer_pair")]
    pl = pd.read_csv(out / "per_level.csv").set_index("level")
    for arm in ("coords", "nnunet"):
        q = pl[arm]
        mid = q[["l2_l3", "l3_l4", "l4_l5"]].mean()
        assert np.isclose(b.loc[(arm, "outer_pair"), "drop"], mid - q[["l1_l2", "l5_s1"]].mean())
        assert np.isclose(b.loc[(arm, "l5_s1"), "drop"], mid - q["l5_s1"])
        assert np.isclose(b.loc[(arm, "l1_l2"), "drop"], mid - q["l1_l2"])
    assert (b.lo <= b["drop"]).all() and (b["drop"] <= b.hi).all()
    assert s["boundary_triggered"] == bool(b.loc[("nnunet", "outer_pair"), "drop"] >= 0.05)
    gap = pd.read_csv(out / "gap.csv")
    q = gap[gap.metric == "macro_qwk"].set_index("subset")
    # only validation studies are dropped; train rows of the review are ignored
    assert q.loc["all validation studies", "n_dropped"] == 0
    assert q.loc["without level-shift studies", "n_dropped"] == 4
    assert q.loc["without verdict transitional", "n_dropped"] == 2
    assert q.loc["without verdict nnunet_error", "n_dropped"] == 1
    assert "without verdict rsna_error" not in q.index
    assert (q["diff"] < 0).all()
    assert list(pd.read_csv(out / "per_level.csv").level) == ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]


def test_no_limitation_when_arms_match(tmp_path):
    cfg_f, inputs, verdicts = _setup(tmp_path, dict(coords=1.0, nnunet=1.0))
    r = _run(cfg_f, inputs, verdicts)
    assert r.returncode == 0, r.stdout + r.stderr
    s = json.loads((tmp_path / "out/task5_localizer/summary.json").read_text())
    assert not s["localization_limitation"]


def test_fails_on_missing_run(tmp_path):
    import shutil
    cfg_f, inputs, verdicts = _setup(tmp_path, dict(coords=1.0, nnunet=1.0))
    shutil.rmtree(inputs / "nnunet/outputs/stage2/nnunet_dwce_s43")
    r = _run(cfg_f, inputs, verdicts)
    assert r.returncode == 1
    assert "[FAIL] Every run found" in r.stdout


def test_boundary_rule_triggers_on_worse_outer_levels():
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare_localizer import boundary_bootstrap
    from pahs_lumbarai.constants import LABEL_COLS
    rng = np.random.default_rng(1)
    n = 120
    ids = np.repeat(np.arange(n), 25)
    cols = np.tile(LABEL_COLS, n)
    y = rng.integers(0, 3, n * 25)
    outer = np.array([c.endswith(("l1_l2", "l5_s1")) for c in cols])

    def arm(err_outer):
        p = y.copy()
        bad = rng.random(len(y)) < np.where(outer, err_outer, 0.1)
        p[bad] = rng.integers(0, 3, bad.sum())
        return pd.DataFrame(dict(study_id=ids, condition_level=cols, true_label=y, pred_label=p))
    b = boundary_bootstrap(dict(coords=[arm(0.1)], nnunet=[arm(0.5)]), 200).set_index(["arm", "boundary"])
    assert b.loc[("nnunet", "outer_pair"), "lo"] > 0.05
    assert abs(b.loc[("coords", "outer_pair"), "drop"]) < 0.05
    assert b.loc[("nnunet_minus_coords", "outer_pair"), "lo"] > 0
