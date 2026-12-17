"""Phase 2 Task 6: prediction, freeze and scoring scripts, on synthetic data only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from pahs_lumbarai import final_eval as fe  # noqa: E402
from pahs_lumbarai.bootstrap import paired_bootstrap  # noqa: E402
from pahs_lumbarai.calibration import fit_temperature  # noqa: E402
from pahs_lumbarai.config import file_sha256  # noqa: E402
from pahs_lumbarai.constants import LABEL_COLS, LEVELS  # noqa: E402
from pahs_lumbarai.metrics import summarize, to_long, tune_severe_thresholds  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402

MAN = ROOT / "data/manifests/split_seed42.csv"
SEEDS = (42, 43, 44)


def _labels(n, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(3, (n, 25), p=[0.75, 0.17, 0.08])
    y[rng.random(y.shape) < 0.05] = -1
    return y


def _frame(ids, y, skill, seed):
    lg = np.random.default_rng(seed).normal(size=(len(ids), 25, 3)) * 1.5
    lg[np.arange(len(ids))[:, None], np.arange(25)[None], np.clip(y, 0, 2)] += skill
    e = np.exp(lg)
    return to_long(ids, y, e / e.sum(-1, keepdims=True))


def _script(name, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Six fake runs, their rehearsal output, temperatures and a baseline, on validation IDs."""
    tmp = tmp_path_factory.mktemp("final")
    ids = np.array(sorted(studies(load_manifest(MAN), "val")))
    y = _labels(len(ids))
    sha, temps = file_sha256(MAN), {}
    for arm, skill in dict(coords=2.2, nnunet=1.6).items():
        for s in SEEDS:
            n = fe.run_name(arm, "dwce", s)
            df = _frame(ids, y, skill, s + len(arm))
            d = tmp / "runs/stage2" / n
            d.mkdir(parents=True)
            df.to_csv(d / "val_predictions.csv", index=False)
            (d / "run_info.json").write_text(json.dumps(dict(finished=True, smoke=False, manifest_sha256=sha)))
            vp = file_sha256(d / "val_predictions.csv")
            temps[n] = dict(T=fit_temperature(df)["T"], val_predictions_sha256=vp, commit="abc", best_epoch=1)
            p = tmp / "pred" / n
            p.mkdir(parents=True)
            df.to_csv(p / "predictions.csv", index=False)
            (p / "run_info.json").write_text(json.dumps(dict(
                partition="val", checkpoint_sha256=f"ck-{n}", val_predictions_sha256=vp,
                predictions_sha256=file_sha256(p / "predictions.csv"))))
    (tmp / "temps.json").write_text(json.dumps(dict(split_sha256=sha, models=temps)))
    _frame(ids, y, 0.8, 7).to_csv(tmp / "base.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"]["out_dir"] = str(tmp / "out")
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = _script("freeze_final.py", "--config", tmp / "cfg.yaml", "--pred-dir", tmp / "pred", "--runs-dir",
                tmp / "runs", "--temperatures", tmp / "temps.json", "--baseline-val", tmp / "base.csv",
                "--out", tmp / "freeze.json")
    assert r.returncode == 0, r.stdout + r.stderr
    return tmp


def test_rehearsal_end_to_end(world):
    r = _script("eval_final.py", "--config", world / "cfg.yaml", "--partition", "val", "--pred-dir", world / "pred",
                "--baseline", world / "base.csv", "--extra", f"ablation={world / 'base.csv'}",
                "--freeze", world / "freeze.json", "--n-boot", 60)
    assert r.returncode == 0, r.stdout + r.stderr
    out = world / "out/final_eval_val"
    s = json.loads((out / "summary.json").read_text())
    assert s["rehearsal"] and all(c["passed"] for c in s["checks"])
    assert {(h["hypothesis"], h["arm"]) for h in s["hypotheses"]} == {(h, a) for h in ("H1", "H2") for a in fe.ARMS}
    assert all(h["supported"] for h in s["hypotheses"] if h["hypothesis"] == "H1")
    hd = pd.read_csv(out / "headline_diffs_argmax.csv").set_index(["arm", "reference", "metric"])
    assert hd.loc[("ablation", "lumbarnet25", "macro_qwk"), "diff"] == 0      # same predictions
    assert np.isclose(hd.loc[("coords", "ablation", "macro_qwk"), "diff"],
                      hd.loc[("coords", "lumbarnet25", "macro_qwk"), "diff"])
    assert {h["arm"] for h in s["hypotheses"] if h["primary"]} == {"coords"}
    assert s["threshold_arms"] == ["lumbarnet25", "coords", "nnunet"]
    # tables agree with metrics.summarize, and seed means with the bootstrap point estimates
    g = pd.read_csv(out / "metrics_argmax.csv")
    d = pd.read_csv(world / "pred/coords_dwce_s42/predictions.csv")
    row = g[(g.model == "coords_dwce_s42") & (g.group == "overall")].iloc[0]
    assert np.isclose(row.macro_qwk, summarize(d)[1]["macro_qwk"])
    ci = pd.read_csv(out / "headline_ci_argmax.csv").set_index(["arm", "metric"])
    sm = pd.read_csv(out / "seed_means_argmax.csv")
    assert np.isclose(ci.loc[("coords", "macro_qwk"), "point"],
                      sm[(sm.arm == "coords") & (sm.group == "overall")].macro_qwk.iloc[0])
    f = pd.read_csv(out / "l4l5_canal_fpr_argmax.csv")
    assert np.isclose(f[(f.arm == "coords") & f.reference.isna()].value.iloc[0],
                      sm[(sm.arm == "coords") & (sm.group == "overall")].l4l5_canal_fpr.iloc[0])
    cm = pd.read_csv(out / "confusion_argmax.csv")
    cm = cm[(cm.model == "coords_dwce_s42") & (cm.group == "overall")]
    assert cm[["pred_normal_mild", "pred_moderate", "pred_severe"]].to_numpy().sum() == len(d)
    # validation-tuned thresholds reach 0.90 Severe sensitivity per output on validation itself
    po = pd.read_csv(out / "per_output_threshold.csv")
    assert (po.sens_severe.dropna() >= 0.90 - 1e-9).all()
    cal = pd.read_csv(out / "calibration.csv")
    w = cal[~cal.exploratory].pivot(index="model", columns="setting", values="log_loss").dropna()
    assert len(w) == 6 and (w.scaled <= w.raw + 1e-9).all()


def test_test_set_closed_without_signoff(world, tmp_path):
    for script, extra in (("eval_final.py", ["--pred-dir", world / "pred"]), ("predict_stage2.py", [])):
        r = _script(script, "--config", world / "cfg.yaml", "--partition", "test",
                    "--freeze", world / "freeze.json", *extra)
        assert r.returncode != 0 and "not signed off" in r.stderr
        r = _script(script, "--config", world / "cfg.yaml", "--partition", "test",
                    "--freeze", tmp_path / "none.json", *extra)
        assert r.returncode != 0 and "not found" in r.stderr
    assert not (world / "out/final_eval_test").exists() and not (world / "out/final/test").exists()


def test_signed_freeze_is_never_overwritten(world, tmp_path):
    f = tmp_path / "freeze.json"
    f.write_text((world / "freeze.json").read_text())
    before = json.loads(f.read_text())
    assert _script("freeze_final.py", "--out", f, "--sign", "PI", "--date", "2026-12-18").returncode == 0
    after = json.loads(f.read_text())
    assert after.pop("signed_off") == dict(by="PI", date="2026-12-18")
    before.pop("signed_off")
    assert after == before
    assert _script("freeze_final.py", "--out", f, "--sign", "PI", "--date", "2026-12-19").returncode != 0
    r = _script("freeze_final.py", "--config", world / "cfg.yaml", "--pred-dir", world / "pred", "--runs-dir",
                world / "runs", "--temperatures", world / "temps.json", "--baseline-val", world / "base.csv",
                "--out", f)
    assert r.returncode != 0 and "not overwritten" in r.stderr


def test_changed_predictions_fail(world, tmp_path):
    import shutil
    shutil.copytree(world / "pred", tmp_path / "pred")
    p = tmp_path / "pred/nnunet_dwce_s43/predictions.csv"
    d = pd.read_csv(p)
    d.loc[0, ["prob_normal_mild", "prob_moderate", "prob_severe"]] = [0.2, 0.3, 0.5]
    d.loc[0, "pred_label"] = 2
    d.to_csv(p, index=False)
    cfg = yaml.safe_load((world / "cfg.yaml").read_text())
    cfg["paths"]["out_dir"] = str(tmp_path / "out")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    r = _script("eval_final.py", "--config", tmp_path / "cfg.yaml", "--partition", "val", "--pred-dir",
                tmp_path / "pred", "--freeze", world / "freeze.json", "--n-boot", 20)
    assert r.returncode == 1 and "file changed" in r.stdout


def test_pairs_match_paired_bootstrap():
    ids = np.arange(80)
    y = _labels(80, 3)
    arms = {a: [_frame(ids, y, k, s) for s in (1, 2)] for a, k in (("b", 0.5), ("coords", 2.0), ("nnunet", 1.5))}
    got = fe.all_pairs(arms, 100, 0, 42)["diffs"].set_index(["arm", "reference", "metric"])
    want = paired_bootstrap(arms, 100, 0, 42, reference="coords", progress=False).diffs.set_index(["arm", "metric"])
    for c in ("diff", "lo", "hi"):
        assert np.isclose(got.loc[("nnunet", "coords", "macro_qwk"), c], want.loc[("nnunet", "macro_qwk"), c])


def test_fpr_by_hand():
    ids = np.arange(4)
    y = np.full((4, 25), -1)
    k = LABEL_COLS.index("spinal_canal_stenosis_l4_l5")
    y[:, k] = [0, 1, 0, 2]
    p = np.full((4, 25, 3), 1 / 3)
    p[:, k] = [[.1, .1, .8], [.1, .8, .1], [.8, .1, .1], [.1, .1, .8]]
    t = fe.fpr_pairs({"coords": [to_long(ids, y, p)]}, 50, 0)
    assert np.isclose(t.value.iloc[0], 1 / 3)


def test_thresholds_only_move_severe_calls():
    ids = np.arange(150)
    df = _frame(ids, _labels(150, 5), 1.0, 9)
    t = fe.at_threshold(df, tune_severe_thresholds(df))
    p = df[["prob_normal_mild", "prob_moderate", "prob_severe"]].to_numpy()
    assert ((t.pred_label != 2) <= (t.pred_label == p[:, :2].argmax(1))).all()
    assert list(t.columns) == list(df.columns)


def test_rehearsal_comparison_detects_a_wrong_model():
    from predict_stage2 import compare
    ids = np.arange(60)
    y = _labels(60, 2)
    a = _frame(ids, y, 1.0, 1)
    assert compare(a, a.sample(frac=1, random_state=0))["ok"]
    assert not compare(a, _frame(ids, y, 1.0, 2))["ok"]
    assert not compare(a.iloc[1:], a)["ok"]


def test_predict_script_reproduces_saved_predictions(tmp_path):
    """Real checkpoints of a tiny network: the script must give back the predictions made in
    training code, and fail when a checkpoint is not the one that made them."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from pahs_lumbarai.labels import load_labels
    from pahs_lumbarai.slices import STACKS, stack_key
    from pahs_lumbarai.stage2_data import BundleDataset, build_items
    from pahs_lumbarai.stage2_model import Stage2Net
    from pahs_lumbarai.stage2_train import collate, items_to_long, predict
    ids = [1, 2, 3]
    man = pd.DataFrame(dict(study_id=[*ids, 8, 9], partition=["val"] * 3 + ["train", "test"]))
    man.to_csv(tmp_path / "man.csv", index=False)
    y = _labels(3, 4)
    tc = pd.DataFrame(dict(study_id=ids))
    for j, c in enumerate(LABEL_COLS):
        tc[c] = [["Normal/Mild", "Moderate", "Severe"][v] if v >= 0 else np.nan for v in y[:, j]]
    (tmp_path / "lumb").mkdir()
    tc.to_csv(tmp_path / "lumb/train.csv", index=False)
    b = tmp_path / "out/level_stacks_m30"
    (b / "stacks").mkdir(parents=True)
    rng, rows = np.random.default_rng(0), []
    for s in ids:
        arr = {}
        for lv in LEVELS:
            for src in fe.ARMS:
                keys = {st: stack_key(lv, st, src) for st in STACKS}
                arr.update({k: rng.integers(0, 255, (5, 128, 128)).astype(np.uint8) for k in keys.values()})
                rows.append(dict(study_id=s, partition="val", level=lv, source=src, **keys))
        np.savez(b / "stacks" / f"{s}.npz", **arr)
    pd.DataFrame(rows).to_csv(b / "bundle_manifest.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(out_dir=str(tmp_path / "out"), lumbardisc=str(tmp_path / "lumb"))
    cfg["split"]["manifest"] = str(tmp_path / "man.csv")
    cfg["stage2"].update(backbone="test_efficientnet", workers=0)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    sc, labels = cfg["stage2"], load_labels(tmp_path / "lumb/train.csv")
    for arm in fe.ARMS:
        items = build_items(pd.DataFrame(rows), labels, man, "val", arm)
        dl = torch.utils.data.DataLoader(BundleDataset(items, arm, b / "stacks"), batch_size=8, collate_fn=collate)
        for s in SEEDS:
            torch.manual_seed(s)
            m = Stage2Net("dwce", backbone=sc["backbone"], pretrained=False, level_dim=int(sc["level_dim"]),
                          hidden=int(sc["hidden"]), drop=float(sc["dropout"]))
            d = tmp_path / "runs/stage2" / fe.run_name(arm, "dwce", s)
            d.mkdir(parents=True)
            torch.save(m.state_dict(), d / "best.pt")
            items_to_long(items, predict(m, dl, "dwce", torch.device("cpu"))[0]).to_csv(
                d / "val_predictions.csv", index=False)
            (d / "run_info.json").write_text(json.dumps(dict(
                finished=True, smoke=False, manifest_sha256=file_sha256(tmp_path / "man.csv"))))

    def run():
        return _script("predict_stage2.py", "--config", tmp_path / "cfg.yaml", "--partition", "val",
                       "--search", tmp_path / "runs")
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    info = json.loads((tmp_path / "out/final/val/nnunet_dwce_s43/run_info.json").read_text())
    assert info["checkpoint_sha256"] == file_sha256(tmp_path / "runs/stage2/nnunet_dwce_s43/best.pt")
    m = torch.load(tmp_path / "runs/stage2/coords_dwce_s42/best.pt", weights_only=True)
    torch.save({k: v * 3 if v.is_floating_point() else v for k, v in m.items()},
               tmp_path / "runs/stage2/coords_dwce_s42/best.pt")
    r = run()
    assert r.returncode == 1 and "[FAIL] coords_dwce_s42: reproduces" in r.stdout
