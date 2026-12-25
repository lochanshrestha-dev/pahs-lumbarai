"""Crossed-input analysis, Task 1: the --inputs option and the comparison script, synthetic data only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import compare_crossed as X  # noqa: E402
import cropping_train  # noqa: E402
import predict_stage2 as P  # noqa: E402
from pahs_lumbarai.config import file_sha256  # noqa: E402
from pahs_lumbarai.constants import LABEL_COLS, LEVELS  # noqa: E402
from pahs_lumbarai.slices import STACKS, stack_key  # noqa: E402

ARMS, SEEDS = ("coords", "nnunet"), (42, 43, 44)
ENV = {k: cropping_train.SMOKE[k] for k in P.SAME}
PLAN = (ROOT / "docs/crossed_input_analysis_plan.md").read_text()


# ---------------------------------------------------------------- the option
def call(mp, *args):
    """main() in this process; the exit code or message."""
    mp.setattr(sys, "argv", ["predict_stage2.py", *map(str, args)])
    with pytest.raises(SystemExit) as e:
        P.main()
    return e.value.code


@pytest.mark.parametrize("inputs", ["own", "other"])
def test_option_refuses_the_test_partition(monkeypatch, inputs):
    """Stopped before the config, the freeze file or any data is opened."""
    monkeypatch.setattr(P, "load_freeze", lambda *_: pytest.fail("freeze file read"))
    monkeypatch.setattr(P, "load_config", lambda *_: pytest.fail("config read"))
    r = call(monkeypatch, "--partition", "test", "--inputs", inputs, "--rehearsal", "x.json")
    assert "validation only" in r


@pytest.mark.parametrize("extra", [["--arch", "vit"], ["--run", "coords_dwce_s42"], ["--out-sub", "x"], ["--loss", "corn"]])
def test_option_is_for_the_six_frozen_models(monkeypatch, extra):
    assert "six frozen models" in call(monkeypatch, "--partition", "val", "--inputs", "own", *extra)


def test_other_needs_a_rehearsal(monkeypatch):
    assert "--rehearsal" in call(monkeypatch, "--partition", "val", "--inputs", "other")


def test_rehearsal_problems():
    now = dict(commit="c", bundle_manifest_sha256="b", split_sha256="s", environment=ENV)
    old = dict(now, inputs="own", passed=True)
    assert P.rehearsal_problems(old, now) == []
    assert P.rehearsal_problems(dict(old, passed=False), now)
    assert P.rehearsal_problems(dict(old, commit="d"), now)
    for k in P.SAME:
        assert P.rehearsal_problems(dict(old, environment={**ENV, k: "x"}), now) == [f"{k} differs from Task 2"]


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """Six tiny trained models, their saved predictions, a freeze file and both sets of bundles."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from pahs_lumbarai.labels import load_labels
    from pahs_lumbarai.stage2_data import BundleDataset, build_items
    from pahs_lumbarai.stage2_model import Stage2Net
    from pahs_lumbarai.stage2_train import collate, items_to_long, predict
    rng, ids = np.random.default_rng(0), [1, 2, 3]
    man = pd.DataFrame(dict(study_id=[*ids, 8, 9], partition=["val"] * 3 + ["train", "test"]))
    man.to_csv(tmp_path / "man.csv", index=False)
    tc = pd.DataFrame(dict(study_id=ids))
    for c in LABEL_COLS:
        tc[c] = rng.choice(["Normal/Mild", "Moderate", "Severe"], 3)
    tc.loc[0, LABEL_COLS[0]] = np.nan
    (tmp_path / "lumb").mkdir()
    tc.to_csv(tmp_path / "lumb/train.csv", index=False)
    b = tmp_path / "out/level_stacks_m30"
    (b / "stacks").mkdir(parents=True)
    rows = []
    for s in ids:
        arr = {}
        for lv in LEVELS:
            for src in ARMS:
                keys = {st: stack_key(lv, st, src) for st in STACKS}
                if src == "coords" and s == 1 and lv == LEVELS[0]:
                    keys["sag_t2_mid"] = np.nan                    # missing in one pathway only
                arr.update({k: rng.integers(0, 255, (5, 128, 128)).astype(np.uint8) for k in keys.values() if isinstance(k, str)})
                rows.append(dict(study_id=s, partition="val", level=lv, source=src, **keys))
        np.savez(b / "stacks" / f"{s}.npz", **arr)
    pd.DataFrame(rows).to_csv(b / "bundle_manifest.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    cfg["paths"].update(out_dir=str(tmp_path / "out"), lumbardisc=str(tmp_path / "lumb"))
    cfg["split"]["manifest"] = str(tmp_path / "man.csv")
    cfg["stage2"].update(backbone="test_efficientnet", workers=0)
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    sc, labels, sha = cfg["stage2"], load_labels(tmp_path / "lumb/train.csv"), file_sha256(tmp_path / "man.csv")
    models, expect = {}, {}
    for arm in ARMS:
        for s in SEEDS:
            torch.manual_seed(s)
            m = Stage2Net("dwce", backbone=sc["backbone"], pretrained=False, level_dim=int(sc["level_dim"]),
                          hidden=int(sc["hidden"]), drop=float(sc["dropout"]))
            n = f"{arm}_dwce_s{s}"
            for src in ARMS:                                       # the right answer for each combination
                items = build_items(pd.DataFrame(rows), labels, man, "val", src)
                dl = torch.utils.data.DataLoader(BundleDataset(items, src, b / "stacks"), batch_size=8, collate_fn=collate)
                expect[f"{n}__on_{src}"] = items_to_long(items, predict(m, dl, "dwce", torch.device("cpu"))[0])
            d = tmp_path / "runs/stage2" / n
            d.mkdir(parents=True)
            torch.save(m.state_dict(), d / "best.pt")
            expect[f"{n}__on_{arm}"].to_csv(d / "val_predictions.csv", index=False)
            (d / "run_info.json").write_text(json.dumps(dict(finished=True, smoke=False, manifest_sha256=sha)))
            models[n] = dict(checkpoint_sha256=file_sha256(d / "best.pt"),
                             val_predictions_sha256=file_sha256(d / "val_predictions.csv"))
    (tmp_path / "freeze.json").write_text(json.dumps(dict(split_sha256=sha, models=models)))
    monkeypatch.setattr(P, "environment", lambda: dict(ENV))
    monkeypatch.setattr(cropping_train, "N_LABELS", 74)

    def go(inputs, *extra):
        return call(monkeypatch, "--config", tmp_path / "cfg.yaml", "--partition", "val", "--inputs", inputs,
                    "--search", tmp_path / "runs", "--freeze", tmp_path / "freeze.json", *extra)
    return tmp_path, go, expect


def test_rehearsal_then_crossed(runs, capsys):
    tmp, go, expect = runs
    out = tmp / "out/final/crossed"
    assert go("own") == 0
    assert capsys.readouterr().out.count("[PASS]") == 6 * 4 + 1
    own = {p.name: file_sha256(p / "predictions.csv") for p in out.iterdir() if p.is_dir()}
    assert set(own) == {f"{a}_dwce_s{s}__on_{a}" for a in ARMS for s in SEEDS}
    assert json.loads((out / "rehearsal.json").read_text())["passed"] is True

    assert go("other", "--rehearsal", out / "rehearsal.json") == 0
    log = capsys.readouterr().out.lower()
    assert not any(w in log for w in ("qwk", "auc", "reproduces", "difference", "changed", "sens"))
    crossed = {f"{a}_dwce_s{s}__on_{b}" for a, b in (ARMS, ARMS[::-1]) for s in SEEDS}
    assert {p.name for p in out.iterdir() if p.is_dir()} == set(own) | crossed
    assert all(file_sha256(out / n / "predictions.csv") == h for n, h in own.items())      # not overwritten
    for n in crossed:
        got = pd.read_csv(out / n / "predictions.csv")
        assert P.compare(got, expect[n])["ok"]                     # the other pathway's crops were used
        i = json.loads((out / n / "run_info.json").read_text())
        assert n == f"{i['run']}__on_{i['input_crops']}" and i["model_crops"] != i["input_crops"]


def test_stops_before_predicting(runs, monkeypatch, capsys):
    tmp, go, _ = runs
    out = tmp / "out/final/crossed"
    monkeypatch.setattr(P, "environment", lambda: {**ENV, "gpu": "Tesla P100-PCIE-16GB"})
    assert "another environment" in go("own")
    monkeypatch.setattr(P, "environment", lambda: dict(ENV))
    (tmp / "failed.json").write_text(json.dumps(dict(inputs="own", passed=False)))
    assert "Task 2 did not pass" in go("other", "--rehearsal", tmp / "failed.json")
    f = tmp / "runs/stage2/nnunet_dwce_s44/val_predictions.csv"
    f.write_text(f.read_text() + "\n")
    assert "not the frozen one" in go("own")
    assert not out.exists()


def test_wrong_crops_counts_the_other_pathway():
    items = pd.DataFrame([dict(level=LEVELS[0], **{f"key_{s}": stack_key(LEVELS[0], s, "coords") for s in STACKS})])
    assert P.wrong_crops(items, "coords") == 0 and P.wrong_crops(items, "nnunet") == len(STACKS)


# ---------------------------------------------------------------- the comparison
def test_loss_readings_are_the_signed_ones():
    cases = {(0.051, 0.12): "the loss is above 0.05",
             (0.01, 0.09): "a loss is shown, but whether it exceeds 0.05 is not resolved",
             (0.05, 0.09): "a loss is shown, but whether it exceeds 0.05 is not resolved",
             (0.01, 0.049): "a loss is shown, and it is below 0.05",
             (-0.01, 0.04): "no loss is shown",
             (-0.09, -0.01): "the reference models scored higher on automatic crops than on reference crops"}
    for (lo, hi), want in cases.items():
        assert X.loss_reading(lo, hi) == want and f'"{want}"' in PLAN
    assert X.loss_reading(-0.01, 0.06) == "no loss is shown; a loss above 0.05 is not excluded"
    assert '"a loss above 0.05 is not excluded"' in PLAN


def test_retraining_readings_are_the_signed_ones():
    assert all(f"| {v} |" in PLAN for v in X.B_MINUS_C.values())


def test_hashes_are_read_only_below_the_signature():
    h = "a" * 64
    assert X.recorded(f"| C | 42 | `{h}` |\n## Sign-off\n| D | 43 | `{h}` |\n") == {("D", 43): h}
    with pytest.raises(ValueError):
        X.recorded(f"## Sign-off\n| D | 43 | `{h}` |\n| D | 43 | `{h}` |\n")


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng, ids = np.random.default_rng(1), list(range(1, 13))
    pd.DataFrame(dict(study_id=[*ids, 90, 91], partition=["val"] * 12 + ["train", "test"])).to_csv(tmp_path / "man.csv", index=False)
    key = pd.DataFrame([dict(study_id=s, condition_level=c, true_label=(s + i) % 3) for s in ids for i, c in enumerate(LABEL_COLS)])

    def save(f, skill):
        p = rng.dirichlet([1, 1, 1], len(key))
        p[np.arange(len(key)), key.true_label] += skill
        p /= p.sum(1, keepdims=True)
        f.parent.mkdir(parents=True)
        key.assign(pred_label=p.argmax(1), prob_normal_mild=p[:, 0], prob_moderate=p[:, 1], prob_severe=p[:, 2]).to_csv(f, index=False)
        return file_sha256(f)
    models, rows = {}, []
    for c, skill in dict(A=0.8, B=0.5).items():
        for s in SEEDS:
            n = X.run_name(X.MODEL[c], "dwce", s)
            models[n] = dict(val_predictions_sha256=save(tmp_path / "out" / X.SAVED[c] / n / "val_predictions.csv", skill),
                             checkpoint_sha256=f"ck-{n}")
    for c, skill in dict(C=0.3, D=0.4).items():
        for s in SEEDS:
            f = X.new_file(tmp_path / "new", c, s)
            h = save(f, skill)
            rows.append(f"| {c} | {s} | `{h}` |")
            (f.parent / "run_info.json").write_text(json.dumps(dict(
                model_crops=X.MODEL[c], input_crops=X.INPUT[c], partition="val", predictions_sha256=h,
                checkpoint_sha256=f"ck-{X.run_name(X.MODEL[c], 'dwce', s)}")))
    (tmp_path / "freeze.json").write_text(json.dumps(dict(models=models)))
    (tmp_path / "plan.md").write_text("## Sign-off\n" + "\n".join(rows) + "\n")
    st = [dict(study_id=s, level=lv, stack=k, source=a, status="ok") for s in ids for lv in LEVELS for k in STACKS for a in ARMS]
    st[0]["status"] = "no reference coordinate"
    (tmp_path / "out/task7").mkdir()
    pd.DataFrame(st).to_csv(tmp_path / "out/task7/stack_manifest.csv", index=False)
    q = {c: X.paired_bootstrap({c: [pd.read_csv(tmp_path / "out" / X.SAVED[c] / X.run_name(X.MODEL[c], "dwce", s) / "val_predictions.csv")
                                   for s in SEEDS]}, n_headline=1, n_per_output=0, progress=False).point.loc[c, "macro_qwk"] for c in "AB"}
    monkeypatch.setattr(X, "REFERENCE", {c: round(v, 3) for c, v in q.items()})
    monkeypatch.setattr(X, "N_LABELS", 300)
    monkeypatch.setattr(X, "N_COMPLETE", 59)

    def go():
        monkeypatch.setattr(sys, "argv", ["compare_crossed.py", "--new", str(tmp_path / "new"), "--out", str(tmp_path / "out"),
                                          "--plan", str(tmp_path / "plan.md"), "--freeze", str(tmp_path / "freeze.json"),
                                          "--split", str(tmp_path / "man.csv"), "--n-boot", "40"])
        X.main()
    return tmp_path, go


def test_comparison_end_to_end(world):
    tmp, go = world
    go()
    d = pd.read_csv(tmp / "out/crossed_compare/diffs.csv")
    for _, g in d.groupby(["subset", "metric"]):
        g = g.set_index("comparison")["diff"]
        assert g["A - C"] == pytest.approx(g["A - B"] + g["B - C"])
    q = d[d.metric == "macro_qwk"].set_index(["subset", "comparison"])
    assert q.loc[("all", "A - C"), "reading"] == X.loss_reading(*q.loc[("all", "A - C"), ["lo", "hi"]])
    assert q.loc[("all", "D - B"), "reading"] != q.loc[("all", "D - B"), "reading"]        # empty: descriptive only
    assert d[d.metric != "macro_qwk"].reading.isna().all()
    assert json.loads((tmp / "out/crossed_compare/summary.json").read_text())["n_complete_labels"] == 295
    arms = pd.read_csv(tmp / "out/crossed_compare/arms.csv")
    from pahs_lumbarai.bootstrap import paired_bootstrap
    load = {c: [pd.read_csv(tmp / "out" / X.SAVED[c] / X.run_name(X.MODEL[c], "dwce", s) / "val_predictions.csv") if c in "AB"
                else pd.read_csv(X.new_file(tmp / "new", c, s)) for s in SEEDS] for c in "ABCD"}
    joint = paired_bootstrap(load, n_headline=40, n_per_output=0, progress=False)
    k = X.HEADLINE_KEYS.index("macro_qwk")
    x = joint.samples["headline"]["A"][:, k] - joint.samples["headline"]["C"][:, k]
    assert q.loc[("all", "A - C"), ["lo", "hi"]].tolist() == pytest.approx(np.percentile(x, [2.5, 97.5]).tolist())
    assert arms[arms.subset == "all"].macro_qwk.tolist() == pytest.approx(joint.point.macro_qwk.tolist())
    with pytest.raises(SystemExit, match="one run"):
        go()


@pytest.mark.parametrize("what", ["hash", "reference", "input"])
def test_comparison_stops_before_reading_c_and_d(world, monkeypatch, what):
    tmp, go = world
    f = X.new_file(tmp / "new", "D", 43)
    if what == "hash":
        f.write_text(f.read_text() + "\n")
    elif what == "input":
        i = json.loads((f.parent / "run_info.json").read_text())
        (f.parent / "run_info.json").write_text(json.dumps(dict(i, input_crops="nnunet")))
    else:
        monkeypatch.setattr(X, "REFERENCE", {"A": 0.111, "B": 0.111})
    real = X.read_csv_exact
    monkeypatch.setattr(X, "read_csv_exact", lambda p, **k: pytest.fail("C or D read") if "__on_" in str(p) else real(p, **k))
    with pytest.raises(SystemExit, match="STOPPED"):
        go()
    assert not (tmp / "out/crossed_compare/arms.csv").exists()
