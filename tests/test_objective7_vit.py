"""Objective 7, Task 1 check: the ViT encoder option (plan signed by the PI, 20 Dec 2026).

All offline: the configured ViT-S/16 is built with pretrained=False. 128 x 128 stacks,
as in the real bundles.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from pahs_lumbarai import stage2_losses as L
from pahs_lumbarai.final_eval import run_name
from pahs_lumbarai.stage2_model import (MAE_BASE_LR, Resized, Stage2Net, check_vit_lr, model_from,
                                        run_label, settings)

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
PX = int(CFG["crops"]["out_px"])


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    return model_from(settings(CFG, "vit"), "dwce", pretrained=False).eval()


def batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(b, 4, 5, PX, PX, generator=g), torch.ones(b, 4, dtype=torch.bool),
            torch.tensor([0, 4][:b]))


# ---------------------------------------------------------------- settings
def test_settings_vit_differs_from_b4_only_in_backbone_input_and_lr():
    b4, v = settings(CFG, "b4"), settings(CFG, "vit")
    assert {k: b4[k] for k in CFG["stage2"]} == CFG["stage2"]          # frozen Phase 2 block, untouched
    assert b4["input_size"] is None and b4["arch"] == "b4"
    diff = {k for k in v if v[k] != b4.get(k)}
    assert diff == {"backbone", "input_size", "lr", "arch"}
    assert v["backbone"] == "vit_small_patch16_224.augreg_in21k_ft_in1k" and v["input_size"] == 224
    assert v["lr"] == MAE_BASE_LR * 32 / 256 == 6.25e-5 and int(v["batch_size"]) == 32


def test_vit_lr_must_follow_mae_rule():
    v = settings(CFG, "vit")
    check_vit_lr(v)
    with pytest.raises(ValueError):
        check_vit_lr({**v, "lr": 1e-4})
    with pytest.raises(ValueError):
        check_vit_lr({**v, "lr": 3e-4})


def test_run_names_b4_unchanged_vit_separate():
    for arm in ("coords", "nnunet"):
        assert run_label(arm, "dwce", 42) == run_name(arm, "dwce", 42) == f"{arm}_dwce_s42"
    assert run_label("nnunet", "dwce", 43, "vit") == "nnunet_vit_dwce_s43"


# ---------------------------------------------------------------- B4 path untouched
def test_b4_network_has_no_resize_and_same_keys():
    net = Stage2Net("dwce", backbone="efficientnet_b0", pretrained=False)
    assert not any(isinstance(m, Resized) for m in net.modules())
    keys = list(net.state_dict())
    assert "enc_t2.conv_stem.weight" in keys and not any(".enc." in k for k in keys)
    with pytest.raises(ValueError):
        Stage2Net("dwce", backbone="efficientnet_b0", pretrained=False, input_size=224)


# ---------------------------------------------------------------- ViT encoder
def test_vit_encoder_5_channels_384_features_resized_only_inside(vit):
    for enc in (vit.enc_t2, vit.enc_t1, vit.enc_ax):
        assert isinstance(enc, Resized) and enc.size == 224 and enc.num_features == 384
        assert enc.enc.patch_embed.proj.in_channels == 5
        assert enc.enc.patch_embed.num_patches == 196
    seen = {}
    h1 = vit.enc_ax.register_forward_pre_hook(lambda m, a: seen.__setitem__("wrapper", tuple(a[0].shape)))
    h2 = vit.enc_ax.enc.patch_embed.register_forward_pre_hook(lambda m, a: seen.__setitem__("patch", tuple(a[0].shape)))
    try:
        x, pr, lv = batch()
        with torch.no_grad():
            vit(x, pr, lv)
    finally:
        h1.remove()
        h2.remove()
    assert seen["wrapper"] == (2, 5, PX, PX) and seen["patch"] == (2, 5, 224, 224)


def test_vit_native_128_fallback_builds_without_resize():
    sc = {**settings(CFG, "vit"), "input_size": None}
    net = model_from(sc, "dwce", pretrained=False).eval()
    assert not any(isinstance(m, Resized) for m in net.modules())
    assert net.enc_t2.patch_embed.num_patches == (PX // 16) ** 2 == 64
    x, pr, lv = batch()
    with torch.no_grad():
        assert net(x, pr, lv).shape == (2, 5, 3)


def test_vit_shapes(vit):
    x, pr, lv = batch()
    with torch.no_grad():
        out = vit(x, pr, lv)
    assert out.shape == (2, 5, L.N_LOGITS["dwce"]) == (2, 5, 3) and torch.isfinite(out).all()


def test_vit_swapping_t1_stacks_swaps_foramen_predictions(vit):
    x, pr, lv = batch()
    pr[0, 2] = False
    xs, ps = x.clone(), pr.clone()
    xs[:, [1, 2]] = x[:, [2, 1]]
    ps[:, [1, 2]] = pr[:, [2, 1]]
    with torch.no_grad():
        a, b = vit(x, pr, lv), vit(xs, ps, lv)
    assert torch.allclose(a[:, 1], b[:, 2], atol=1e-5) and torch.allclose(a[:, 2], b[:, 1], atol=1e-5)
    assert torch.allclose(a[:, [0, 3, 4]], b[:, [0, 3, 4]], atol=1e-5)


def test_vit_missing_stack_pixels_ignored_and_level_matters(vit):
    x, pr, lv = batch()
    pr[:, 3] = False
    x2 = x.clone()
    x2[:, 3] = torch.rand_like(x2[:, 3])
    with torch.no_grad():
        assert torch.allclose(vit(x, pr, lv), vit(x2, pr, lv), atol=1e-6)
        assert not torch.allclose(vit(x, pr, lv), vit(x, pr, torch.tensor([1, 2])))


def test_vit_missing_stack_with_non_finite_features_gives_finite_logits(vit):
    x, pr, lv = batch()
    pr[:, 3] = False
    with torch.no_grad():
        ref = vit(x, pr, lv)
        h = vit.enc_ax.register_forward_hook(lambda m, i, o: torch.full_like(o, float("nan")))
        try:
            out = vit(x, pr, lv)
        finally:
            h.remove()
    assert torch.isfinite(out).all() and torch.allclose(out, ref, atol=1e-6)


def test_vit_one_training_step():
    torch.manual_seed(1)
    sc = settings(CFG, "vit")
    net = model_from(sc, "dwce", pretrained=False)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=float(sc["lr"]), weight_decay=float(sc["weight_decay"]))
    x, pr, lv = batch(seed=3)
    y = torch.tensor([[0, 1, 2, -1, 0], [2, 2, 1, 0, -1]])
    cw = torch.tensor([0.43, 2.08, 5.32])
    before = net.enc_t1.enc.patch_embed.proj.weight.detach().clone()
    loss = L.loss_fn("dwce", net(x, pr, lv), y, cw)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss) and not torch.equal(before, net.enc_t1.enc.patch_embed.proj.weight)


# ---------------------------------------------------------------- scripts
def test_predict_refuses_vit_on_test():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/predict_stage2.py"), "--partition", "test",
                        "--arch", "vit", "--config", "/nonexistent.yaml"], capture_output=True, text=True)
    assert r.returncode != 0 and "no ViT model is run on the test split" in r.stderr


def test_calibration_arm_key_keeps_b4_and_separates_vit():
    sys.path.insert(0, str(ROOT / "scripts"))
    from calibrate_stage2 import arm_key
    assert arm_key(dict(source="nnunet", loss="dwce")) == "nnunet_dwce"
    assert arm_key(dict(source="nnunet", loss="dwce", arch="b4")) == "nnunet_dwce"
    assert arm_key(dict(source="nnunet", loss="dwce", arch="vit")) == "nnunet_vit_dwce"


def test_train_script_vit_smoke_on_synthetic(tmp_path):
    """train_stage2.py --arch vit end to end on the synthetic Task 7 bundles (CPU). ViT-Tiny with
    the same 224 resize, to keep it quick; the configured ViT-S is covered above."""
    from test_slices import test_make_level_stacks_end_to_end as build
    build(tmp_path)
    cfg_f = tmp_path / "cfg.yaml"
    cfg = yaml.safe_load(cfg_f.read_text())
    cfg["stage2"].update(pretrained=False, workers=0, batch_size=4)
    cfg["stage2_vit"].update(backbone="vit_tiny_patch16_224", lr=MAE_BASE_LR * 4 / 256)
    cfg_f.write_text(yaml.safe_dump(cfg))
    code = ("import sys, runpy; sys.argv=sys.argv[1:]; import numpy as np; "
            "import pahs_lumbarai.constants as C; import pahs_lumbarai.labels as Lb; "
            "C.EXPECTED_CLASS_WEIGHTS = (1.0, 1.0, 1.0); Lb.class_weights = lambda df: np.ones(3); "
            f"runpy.run_path('{ROOT}/scripts/train_stage2.py', run_name='__main__')")
    args = [sys.executable, "-c", code, "train_stage2.py", "--config", str(cfg_f), "--arch", "vit",
            "--loss", "dwce", "--seed", "1", "--smoke"]
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    r = subprocess.run(args, capture_output=True, text=True, cwd=tmp_path, env=env)
    assert r.returncode == 0 and "SMOKE PASSED" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    out = tmp_path / "out" / "stage2" / "smoke_coords_vit_dwce_s1"
    h = pd.read_csv(out / "history.csv")
    assert len(h) == 2 and (out / "best.pt").is_file() and np.isfinite(h.train_loss).all()
    info = yaml.safe_load((out / "run_info.json").read_text())
    assert info["arch"] == "vit" and info["input_size"] == 224 and info["lr"] == MAE_BASE_LR * 4 / 256
    assert "timm" in info["versions"]
    cfg["stage2_vit"]["lr"] = 1e-4                                         # not the MAE rule -> refused
    cfg_f.write_text(yaml.safe_dump(cfg))
    r = subprocess.run(args, capture_output=True, text=True, cwd=tmp_path, env=env)
    assert r.returncode != 0 and "is not" in r.stderr


def test_parallel_runner_names_match_train_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("launcher", ROOT / "scripts/run_stage2_parallel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.run_name("dwce:42", "nnunet", False) == run_label("nnunet", "dwce", 42) == "nnunet_dwce_s42"
    assert m.run_name("dwce:42", "nnunet", False, "vit") == run_label("nnunet", "dwce", 42, "vit")
    assert m.run_name("dwce:43", "nnunet", True, "vit") == "smoke_nnunet_vit_dwce_s43"
