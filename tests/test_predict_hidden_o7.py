"""predict_hidden.py --submit e2 / e3 (Objective 7) on synthetic bundles, CPU, random models."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pahs_lumbarai.config import read_csv_exact

pytest.importorskip("pydicom")
pytest.importorskip("SimpleITK")
torch = pytest.importorskip("torch")

from test_slices import test_make_level_stacks_end_to_end as build_trainval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLS = ["normal_mild", "moderate", "severe"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setup(tmp_path):
    build_trainval(tmp_path)
    out = tmp_path / "out"
    cfg = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    cfg["stage2"].update(workers=0)
    cfg["stage2_vit"].update(backbone="vit_tiny_patch16_224")         # quick; same code path as ViT-S
    cfg_f = tmp_path / "cfg_o7.yaml"
    cfg_f.write_text(yaml.safe_dump(cfg))
    man = read_csv_exact(out / "level_stacks_m30" / "bundle_manifest.csv")
    ids = sorted(set(man[man.partition == "val"].study_id))
    hid = tmp_path / "hiddencomp"
    for s in ids:
        (hid / "test_images" / str(s)).mkdir(parents=True)
    pd.DataFrame(dict(study_id=ids, series_id=0, series_description="x")).to_csv(hid / "test_series_descriptions.csv", index=False)
    os.symlink(out / "level_stacks_m30", out / "level_stacks_m30_hidden")

    sys.path.insert(0, str(ROOT / "src"))
    from pahs_lumbarai.stage2_model import model_from, settings
    runs = tmp_path / "runs" / "stage2"
    b4 = [f"nnunet_dwce_s{s}" for s in (42, 43, 44)]
    vit = [f"nnunet_vit_dwce_s{s}" for s in (42, 43, 44)]
    torch.manual_seed(0)
    for n in b4 + vit:
        (runs / n).mkdir(parents=True)
        m = model_from(settings(cfg, "vit" if "vit" in n else "b4"), "dwce", pretrained=False)
        torch.save(m.state_dict(), runs / n / "best.pt")
        (runs / n / "run_info.json").write_text(json.dumps(dict(finished=True)))
        (runs / n / "val_predictions.csv").write_text("x\n")
    T = {n: 1.5 + 0.25 * i for i, n in enumerate(b4 + vit)}
    b4_t, vit_t = tmp_path / "b4_t.json", tmp_path / "vit_t.json"
    b4_t.write_text(json.dumps(dict(models={n: dict(T=T[n]) for n in b4})))
    vit_t.write_text(json.dumps(dict(models={n: dict(T=T[n]) for n in vit})))
    p2 = tmp_path / "freeze_p2.json"
    p2.write_text(json.dumps(dict(signed_off=dict(by="PI", date="d"),
                                  models={n: dict(checkpoint_sha256=sha(runs / n / "best.pt"), T=T[n]) for n in b4})))
    o7 = tmp_path / "freeze_o7.json"
    o7.write_text(json.dumps(dict(
        signed_off=dict(by="PI", date="d"),
        temperature_files={str(b4_t): sha(b4_t), str(vit_t): sha(vit_t)},
        models={n: dict(checkpoint_sha256=sha(runs / n / "best.pt"), T=T[n],
                        temperatures=str(vit_t if "vit" in n else b4_t)) for n in b4 + vit},
        ensembles=dict(E1=dict(members=b4), E2=dict(members=vit), E3=dict(members=b4 + vit)))))
    return cfg_f, hid, runs.parent, b4_t, p2, o7, ids, out, T, b4, vit


def run(cfg_f, hid, runs, b4_t, p2, o7, submit, tmp_path, o7_sha=None):
    code = ("import sys, runpy; sys.argv = sys.argv[1:]; "
            "g = {'__name__': '__main__'}; import importlib.util as u; "
            f"spec = u.spec_from_file_location('ph', r'{ROOT}/scripts/predict_hidden.py'); m = u.module_from_spec(spec); "
            "sys.modules['ph'] = m; spec.loader.exec_module(m); "
            f"m.TEMPERATURES_SHA256 = '{sha(b4_t)}'; m.O7_FREEZE_SHA256 = '{o7_sha or sha(o7)}'; m.main()")
    args = [sys.executable, "-c", code, "predict_hidden.py", "--config", str(cfg_f), "--hidden", str(hid),
            "--submit", submit, "--out", str(tmp_path / "submission.csv"), "--freeze", str(p2),
            "--temperatures", str(b4_t), "--o7-freeze", str(o7), "--search", str(runs)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(args, capture_output=True, text=True, cwd=tmp_path, env=env)


def test_e3_writes_all_six_and_the_ensembles(tmp_path):
    cfg_f, hid, runs, b4_t, p2, o7, ids, out, T, b4, vit = setup(tmp_path)
    r = run(cfg_f, hid, runs, b4_t, p2, o7, "e3", tmp_path)
    assert r.returncode == 0 and "SUBMISSION WRITTEN: e3" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    res = out / "final" / "hidden"
    key = ["study_id", "output"]
    sc = {n: read_csv_exact(res / f"scaled_{n}.csv").sort_values(key).reset_index(drop=True) for n in b4 + vit}
    for n in b4 + vit:
        w = read_csv_exact(res / f"wide_{n}.csv").sort_values(key).reset_index(drop=True)
        assert len(w) == 25 * len(ids)
        sys.path.insert(0, str(ROOT / "src"))
        from pahs_lumbarai.calibration import scale_probs
        np.testing.assert_array_equal(sc[n][COLS].to_numpy(), scale_probs(w[COLS].to_numpy(float), T[n]))
    for k, members in (("e1", b4), ("e2", vit), ("e3", b4 + vit)):
        e = read_csv_exact(res / f"ens_{k}.csv").sort_values(key).reset_index(drop=True)
        np.testing.assert_allclose(e[COLS].to_numpy(), np.mean([sc[n][COLS].to_numpy() for n in members], axis=0),
                                   rtol=0, atol=1e-15)
    sub = read_csv_exact(tmp_path / "submission.csv")
    assert sub.equals(read_csv_exact(res / "submission_e3.csv")) and len(sub) == 25 * len(ids)
    info = json.loads((res / "run_info.json").read_text())
    assert set(info["submission_sha256"]) == {"s42", "s43", "s44", "avg", "e2", "e3"}


def test_e2_stops_on_a_changed_checkpoint_or_freeze(tmp_path):
    cfg_f, hid, runs, b4_t, p2, o7, ids, out, T, b4, vit = setup(tmp_path)
    r = run(cfg_f, hid, runs, b4_t, p2, o7, "e2", tmp_path, o7_sha="0" * 64)
    assert r.returncode != 0 and "not the signed Objective 7 freeze file" in r.stderr
    p = runs / "stage2" / vit[1] / "best.pt"
    p.write_bytes(p.read_bytes() + b"x")
    r = run(cfg_f, hid, runs, b4_t, p2, o7, "e2", tmp_path)
    assert r.returncode != 0 and "checkpoint is not the frozen one (Objective 7)" in r.stderr
    assert not (tmp_path / "submission.csv").exists()


def test_rule_a_stage2_exact_on_the_e3_outputs(tmp_path):
    cfg_f, hid, runs, b4_t, p2, o7, ids, out, T, b4, vit = setup(tmp_path)
    assert run(cfg_f, hid, runs, b4_t, p2, o7, "e3", tmp_path).returncode == 0
    sys.path.insert(0, str(ROOT / "scripts"))
    import hidden_rehearsal as R
    res = out / "final" / "hidden"
    refs, models = tmp_path / "refs", {}
    for n in b4 + vit:
        w = read_csv_exact(res / f"wide_{n}.csv").iloc[::3]                      # annotated subset
        f = refs / n / ("predictions.csv" if n in vit else "val_predictions.csv")
        f.parent.mkdir(parents=True)
        w.rename(columns={"output": "condition_level", **{c: f"prob_{c}" for c in COLS}}) \
         .assign(true_label=0, pred_label=0).to_csv(f, index=False)
        models[n] = dict(arch="vit" if n in vit else "b4", T=T[n], val_predictions_sha256=sha(f))
    fz = tmp_path / "o7_refs.json"
    fz.write_text(json.dumps(dict(models=models, ensembles=dict(E1=dict(members=b4), E2=dict(members=vit),
                                                                E3=dict(members=b4 + vit)))))
    checks = R.stage2_exact(res, refs, refs, fz)
    assert len(checks) == 6 * 3 + 3 + 6 and all(c[1] for c in checks), [c for c in checks if not c[1]]
    # any difference at all fails
    f = refs / vit[0] / "predictions.csv"
    d = read_csv_exact(f)
    d.loc[0, "prob_moderate"] += 1e-12
    d.to_csv(f, index=False)
    models[vit[0]]["val_predictions_sha256"] = sha(f)
    fz.write_text(json.dumps(dict(models=models, ensembles=dict(E1=dict(members=b4), E2=dict(members=vit),
                                                                E3=dict(members=b4 + vit)))))
    bad = {c[0] for c in R.stage2_exact(res, refs, refs, fz) if not c[1]}
    assert f"{vit[0]}: raw probabilities identical" in bad and "E2: averaged probabilities identical (3 models)" in bad
