"""Hidden-test submission (plan Amendment 1): --hidden mode and submission.csv.

The --hidden scripts run the frozen test-path code on a competition-layout folder.
Pointed at the test studies, they must give exactly the --test outputs (the rehearsal
the plan requires before any submission). No label is read.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pahs_lumbarai import hidden as H
from pahs_lumbarai.constants import LABEL_COLS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

PRI = {c: [0.8, 0.15, 0.05] for c in {o.rsplit("_", 2)[0] for o in LABEL_COLS}}


def wide_for(ids, rng):
    rows = []
    for s in ids:
        for o in LABEL_COLS:
            p = rng.dirichlet([1, 1, 1])
            rows.append(dict(study_id=s, output=o, normal_mild=p[0], moderate=p[1], severe=p[2]))
    return pd.DataFrame(rows)


def test_submission_format_and_fallback():
    rng = np.random.default_rng(0)
    w = wide_for([11111, 22222], rng)
    w = w[~((w.study_id == 22222) & (w.output == LABEL_COLS[3]))]       # one output missing
    sub, filled = H.to_submission(w, [11111, 22222, 33333], PRI)           # one study missing
    assert list(sub.columns) == ["row_id", "normal_mild", "moderate", "severe"]
    assert len(sub) == 75 and sub.row_id.iloc[0] == f"11111_{LABEL_COLS[0]}"
    assert len(filled) == 26 and f"22222_{LABEL_COLS[3]}" in filled
    assert np.allclose(sub[sub.row_id == f"33333_{LABEL_COLS[0]}"].iloc[0, 1:].astype(float), [0.8, 0.15, 0.05])
    assert H.check_submission(sub, [11111, 22222, 33333]) == []
    assert H.check_submission(sub.iloc[:-1], [11111, 22222, 33333])        # a row short


def test_scale_and_average_keep_argmax_and_sum():
    rng = np.random.default_rng(1)
    w = wide_for([11111], rng)
    cols = ["normal_mild", "moderate", "severe"]
    s = H.scale_wide(w, 3.0)
    assert np.allclose(s[cols].sum(axis=1), 1)
    assert (s[cols].to_numpy().argmax(1) == w[cols].to_numpy().argmax(1)).all()
    a = H.average_wide([w, w.iloc[::-1]])
    assert np.allclose(a.sort_values(["study_id", "output"])[cols].to_numpy(),
                       w.sort_values(["study_id", "output"])[cols].to_numpy())


def test_hidden_source_and_model_hashes(tmp_path):
    (tmp_path / "test_images" / "44036939").mkdir(parents=True)
    (tmp_path / "test_images" / "notastudy").mkdir()
    (tmp_path / "test_series_descriptions.csv").write_text("study_id,series_id,series_description\n")
    imgs, desc, ids = H.hidden_source(tmp_path)
    assert ids == [44036939] and imgs.name == "test_images"
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "plans.json").write_text("{}")
    good = {"plans.json": H.file_sha256(tmp_path / "m" / "plans.json")}
    assert H.check_model_hashes(tmp_path / "m", good) == []
    assert H.check_model_hashes(tmp_path / "m", {"plans.json": "0" * 64, "x.pth": "1" * 64})


def test_priors_frozen_file():
    import json
    d = json.loads((ROOT / "data/final_eval/hidden_fallback_priors.json").read_text())
    assert d["train_studies"] == 1383 and len(d["priors"]) == 5
    assert all(abs(sum(v) - 1) < 1e-5 for v in d["priors"].values())


def run(script, cfg, *extra, cwd):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg), *extra],
                          capture_output=True, text=True, cwd=cwd)


def test_hidden_mode_reproduces_test_outputs(tmp_path):
    pytest.importorskip("pydicom")
    pytest.importorskip("SimpleITK")
    from test_test_crops import test_test_crops_end_to_end as build_test
    import hidden_rehearsal as R
    build_test(tmp_path)                                # --test crops and bundles, frozen offsets
    data, out, cfg_f = tmp_path / "lumbardisc", tmp_path / "out", tmp_path / "cfg.yaml"
    n = R.make_dir(data, tmp_path / "hiddencomp", manifest=data / "split.csv")
    assert n and not (tmp_path / "hiddencomp" / "train.csv").exists()
    # the test segmentations, as segment_lumbardisc.py --hidden would write them
    (out / "seg_lumbardisc_hidden" / "seg").mkdir(parents=True)
    for f in (out / "seg_lumbardisc_test" / "seg").glob("*.nii.gz"):
        (out / "seg_lumbardisc_hidden" / "seg" / f.name).write_bytes(f.read_bytes())
    (data / "train_label_coordinates.csv").write_text("not,coordinates\n")   # never read in --hidden

    r = run("make_seg_crops.py", cfg_f, "--hidden", str(tmp_path / "hiddencomp"), cwd=tmp_path)
    assert r.returncode == 0 and "HIDDEN CROPS PASSED" in r.stdout, r.stdout + r.stderr
    r = run("make_level_stacks.py", cfg_f, "--hidden", str(tmp_path / "hiddencomp"), cwd=tmp_path)
    assert r.returncode == 0 and "HIDDEN BUNDLES PASSED" in r.stdout, r.stdout + r.stderr

    hm = pd.read_csv(out / "level_stacks_m30_hidden" / "stack_manifest.csv")
    assert (hm[hm.source == "coords"].status != "ok").all()          # no coordinates, reference pathway empty
    checks = R.compare_bundles(out, out / "level_stacks_m30_test", 30)
    assert all(c[1] for c in checks), checks
    b = pd.read_csv(out / "level_stacks_m30_hidden" / "bundle_manifest.csv")
    ids = sorted(set(hm.study_id))
    items = H.unlabelled_items(b, ids, "nnunet")
    assert len(items) == 5 * len(ids) and (items.filter(regex="^y_") == -1).all().all()


def test_hidden_refuses_limit_and_test(tmp_path):
    cfg_f = tmp_path / "cfg.yaml"
    cfg_f.write_text(yaml.safe_dump(yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())))
    for script in ("segment_lumbardisc.py", "make_seg_crops.py", "make_level_stacks.py"):
        r = run(script, cfg_f, "--hidden", str(tmp_path), "--limit", "1", cwd=tmp_path)
        assert r.returncode != 0 and "without --limit" in r.stderr, script
        r = run(script, cfg_f, "--hidden", str(tmp_path), "--test", cwd=tmp_path)
        assert r.returncode != 0 and "exclusive" in r.stderr, script


def _fake_run(root, shift, flip_pix, probs, name, labelled=False):
    """One run: nnU-Net stack manifest + stacks (2 studies x 4 stacks), and predictions."""
    rows, stacks = [], {}
    rng = np.random.default_rng(0)
    for s in (1000001, 1000002):
        z = {}
        for k, st in enumerate(["sag_t2_mid", "sag_t1_left", "sag_t1_right", "ax_t2"]):
            key = f"l4_l5__{st}__nnunet"
            i = (s % 10 - 1) * 4 + k
            rows.append(dict(study_id=s, level="l4_l5", stack=st, source="nnunet", status="ok", crop_key=key,
                             series_id=7, slice_indices="[1, 2, 3, 4, 5]",
                             centre_x_mm=10.0 + shift[i], centre_y_mm=0.0, centre_z_mm=0.0))
            px = rng.integers(0, 255, (5, 8, 8), dtype=np.uint8)
            if i in flip_pix:
                px[0, 0, 0] ^= 1
            z[key] = px
        stacks[s] = z
    b = root / name / "bundles"
    (b / "stacks").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(b / "stack_manifest.csv", index=False)
    for s, z in stacks.items():
        np.savez(b / "stacks" / f"{s}.npz", **z)
    p = root / name / "preds"
    for seed in (42, 43, 44):
        r = f"nnunet_dwce_s{seed}"
        w = probs.copy()
        if labelled:
            (p / r).mkdir(parents=True, exist_ok=True)
            w.rename(columns={"output": "condition_level", **{c: f"prob_{c}" for c in ["normal_mild", "moderate", "severe"]}}) \
             .assign(true_label=0).to_csv(p / r / "predictions.csv", index=False)
        else:
            p.mkdir(parents=True, exist_ok=True)
            w.to_csv(p / f"wide_{r}.csv", index=False)
    return b, p


def test_rule_d_pairs(tmp_path):
    import hidden_rehearsal as R
    outs = [f"o{j}" for j in range(10)]
    base = pd.DataFrame([dict(study_id=s, output=o, normal_mild=.6, moderate=.3, severe=.1)
                         for s in (1000001, 1000002) for o in outs])

    def flipped(n):
        w = base.copy()
        w.loc[:n - 1, ["normal_mild", "moderate"]] = [.3, .6]
        return w
    z = np.zeros(8)
    s_small = z.copy(); s_small[[1, 2]] = [0.01, 0.02]
    p1 = _fake_run(tmp_path, z, set(), base, "P1", labelled=True)
    f2 = _fake_run(tmp_path, s_small, {1, 2}, flipped(2), "F2")
    h_ok = _fake_run(tmp_path, s_small * 1.2, {1, 2}, flipped(3), "Hok")
    t, ok = R.rule_d({"P1": p1, "F2": f2, "H1": h_ok}, ("P1", "F2"), p1[1])
    assert ok, t
    assert t.loc["P1-F2", "grade_changes_s42"] == 2 and t.loc["P1-F2", "n_pixels_differ"] == 2
    assert t.loc["P1-F2", "n_shift_gt_0001"] == 2 and abs(t.loc["P1-F2", "max_shift_mm"] - 0.02) < 1e-9
    assert t.loc["P1-F2", "role"] == "reference" and t.loc["P1-H1", "role"] == "hidden vs frozen"
    # too many grade changes -> fails
    s_big = z.copy(); s_big[[1, 2, 3, 4]] = 0.01
    h_bad = _fake_run(tmp_path, s_big, {1, 2, 3, 4, 5}, flipped(8), "Hbad")
    t, ok = R.rule_d({"P1": p1, "F2": f2, "H1": h_bad}, ("P1", "F2"), p1[1])
    assert not ok and not t.loc["P1-H1", "grade_changes_s42_ok"] and not t.loc["P1-H1", "n_pixels_differ_ok"]


def test_rule_d_with_named_models_and_ensembles(tmp_path):
    import hidden_rehearsal as R
    outs = [f"o{j}" for j in range(10)]
    base = pd.DataFrame([dict(study_id=s, output=o, normal_mild=.6, moderate=.3, severe=.1)
                         for s in (1000001, 1000002) for o in outs])
    w = base.copy()
    w.loc[:1, ["normal_mild", "moderate"]] = [.3, .6]
    z = np.zeros(8)
    p1 = _fake_run(tmp_path, z, set(), base, "P1", labelled=True)
    f2 = _fake_run(tmp_path, z, set(), w, "F2")
    h1 = _fake_run(tmp_path, z, set(), w, "H1")
    models = [f"nnunet_dwce_s{s}" for s in (42, 43, 44)]
    ens = {"E2": [(m, 2.0) for m in models]}
    t, ok = R.rule_d({"P1": p1, "F2": f2, "H1": h1}, ("P1", "F2"), p1[1], models, ens)
    assert ok and t.attrs["measures"][-1] == "grade_changes_E2"
    assert t.loc["P1-F2", "grade_changes_nnunet_dwce_s43"] == 2 and t.loc["P1-F2", "grade_changes_E2"] == 2
    assert t.loc["F2-H1", "grade_changes_E2"] == 0
