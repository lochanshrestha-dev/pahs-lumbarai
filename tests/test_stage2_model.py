"""Phase 2 Task 2: Stage 2 model, the four losses, the RSNA weighted log loss."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from pahs_lumbarai import stage2_losses as L  # noqa: E402
from pahs_lumbarai.constants import LABEL_COLS  # noqa: E402
from pahs_lumbarai.metrics import PROB_COLS, rsna_weighted_log_loss, to_long  # noqa: E402
from pahs_lumbarai.stage2_model import Stage2Net  # noqa: E402

CW = torch.tensor([0.43, 2.08, 5.32])


# ---------------------------------------------------------------- losses
def test_dwce_is_lumbarnet25_loss_verbatim():
    from reference_lumbarnet25 import OrdinalCrossEntropyLoss
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(8, 5, 3, generator=g)
    y = torch.randint(-1, 3, (8, 5), generator=g)
    ref = OrdinalCrossEntropyLoss(class_weights=CW)(logits.view(-1, 3), y.view(-1))
    assert torch.allclose(L.loss_fn("dwce", logits, y, CW), ref)


def test_ce_ord_by_hand():
    lg = torch.log(torch.tensor([[0.7, 0.2, 0.1]]))           # softmax gives back these probabilities
    t = torch.tensor([0])
    # O = [1, 0.5, 0]; d = [0.3, 0.3, 0.1]; ORL = -(log .7 + log .7 + log .9); CE = -log .7
    want = 0.43 * (-math.log(0.7) - 2 * math.log(0.7) - math.log(0.9))
    got = L.ce_ord(lg, t, CW)
    assert abs(float(got) - want) < 1e-5


def test_corn_second_task_only_on_labels_above_zero():
    lg = torch.zeros(3, 2, requires_grad=True)
    t = torch.tensor([0, 1, 2])
    L.corn(lg, t, torch.ones(3)).backward()
    assert lg.grad[0, 1] == 0 and lg.grad[1, 1] != 0 and lg.grad[2, 1] != 0
    assert (lg.grad[:, 0] != 0).all()
    # by hand, unit weights, all logits 0: every BCE = log 2, 3 + 2 terms over 5
    assert abs(float(L.corn(torch.zeros(3, 2), t, torch.ones(3))) - math.log(2)) < 1e-6


def test_probs_sum_to_one_and_rank_consistency():
    g = torch.Generator().manual_seed(1)
    for name in L.LOSSES:
        lg = torch.randn(50, 5, L.N_LOGITS[name], generator=g) * 3
        p = L.to_probs(name, lg)
        assert p.shape == (50, 5, 3) and torch.allclose(p.sum(-1), torch.ones(50, 5), atol=1e-6)
        assert (p >= 0).all()
    assert L.rank_violations("corn", torch.randn(100, 2, generator=g) * 5) == 0.0
    ordered = torch.randn(100, 1, generator=g) + torch.tensor([1.0, -1.0])    # coral, b0 > b1
    assert L.rank_violations("coral", ordered) == 0.0
    assert math.isnan(L.rank_violations("dwce", torch.randn(4, 3)))


def test_missing_labels_are_ignored():
    g = torch.Generator().manual_seed(2)
    for name in L.LOSSES:
        lg = torch.randn(4, 5, L.N_LOGITS[name], generator=g, requires_grad=True)
        y = torch.full((4, 5), -1)
        loss = L.loss_fn(name, lg, y, CW)
        loss.backward()
        assert float(loss) == 0.0 and (lg.grad == 0).all()
        y2 = y.clone()
        y2[0, 0] = 2
        lg2 = lg.detach().clone()
        lg2[1:] += 100                                   # unannotated rows cannot move the loss
        assert torch.allclose(L.loss_fn(name, lg, y2, CW), L.loss_fn(name, lg2, y2, CW))


# ---------------------------------------------------------------- model
@pytest.fixture(scope="module")
def nets():
    torch.manual_seed(0)
    return {n: Stage2Net(n, backbone="efficientnet_b0", pretrained=False).eval() for n in L.LOSSES}


def batch(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(b, 4, 5, 64, 64, generator=g), torch.ones(b, 4, dtype=torch.bool),
            torch.tensor([0, 4][:b]))


def test_shapes_and_backward(nets):
    x, pr, lv = batch()
    y = torch.tensor([[0, 1, 2, -1, 0], [2, 2, 1, 0, -1]])
    for name, net in nets.items():
        out = net(x, pr, lv)
        assert out.shape == (2, 5, L.N_LOGITS[name])
        net.train()
        L.loss_fn(name, net(x, pr, lv), y, CW).backward()
        assert net.h_canal[1].weight.grad is not None if name != "coral" else net.h_canal[1].w.weight.grad is not None
        net.zero_grad()
        net.eval()


def test_swapping_t1_stacks_swaps_foramen_predictions(nets):
    x, pr, lv = batch()
    pr[0, 2] = False                                   # right T1 missing in the first item
    xs, ps = x.clone(), pr.clone()
    xs[:, [1, 2]] = x[:, [2, 1]]
    ps[:, [1, 2]] = pr[:, [2, 1]]
    for net in nets.values():
        with torch.no_grad():
            a, b = net(x, pr, lv), net(xs, ps, lv)
        assert torch.allclose(a[:, 1], b[:, 2], atol=1e-5) and torch.allclose(a[:, 2], b[:, 1], atol=1e-5)
        assert torch.allclose(a[:, [0, 3, 4]], b[:, [0, 3, 4]], atol=1e-5)


def test_missing_stack_pixels_are_ignored_and_level_matters(nets):
    x, pr, lv = batch()
    pr[:, 3] = False                                   # no axial coverage
    x2 = x.clone()
    x2[:, 3] = torch.rand_like(x2[:, 3])
    net = nets["dwce"]
    with torch.no_grad():
        assert torch.allclose(net(x, pr, lv), net(x2, pr, lv), atol=1e-6)
        assert not torch.allclose(net(x, pr, lv), net(x, pr, torch.tensor([1, 2])))


def test_missing_stack_with_non_finite_features_gives_finite_logits(nets):
    """Task 4 session 1: an encoder overflow on a missing stack must not reach the heads."""
    x, pr, lv = batch()
    pr[:, 3] = False
    net = nets["dwce"]
    with torch.no_grad():
        ref = net(x, pr, lv)
        enc = net.enc_ax
        h = enc.register_forward_hook(lambda m, i, o: torch.full_like(o, float("nan")))
        try:
            out = net(x, pr, lv)
        finally:
            h.remove()
    assert torch.isfinite(out).all() and torch.allclose(out, ref, atol=1e-6)


def test_predict_is_float32_and_refuses_nan(nets):
    from pahs_lumbarai.stage2_train import predict
    x, pr, lv = batch()
    loader = [dict(x=x, present=pr, level=lv)]
    p, _ = predict(nets["dwce"], loader, "dwce", torch.device("cpu"))
    assert p.dtype == np.float32 and np.isfinite(p).all()
    h = nets["dwce"].h_canal.register_forward_hook(lambda m, i, o: o * float("nan"))
    try:
        with pytest.raises(FloatingPointError):
            predict(nets["dwce"], loader, "dwce", torch.device("cpu"))
    finally:
        h.remove()


# ---------------------------------------------------------------- RSNA metric
def test_rsna_weighted_log_loss_by_hand():
    y = np.full((2, 25), -1)
    p = np.full((2, 25, 3), 1 / 3)
    canal = LABEL_COLS.index("spinal_canal_stenosis_l4_l5")
    lfor = LABEL_COLS.index("left_neural_foraminal_narrowing_l4_l5")
    y[0, canal], y[1, canal], y[0, lfor] = 0, 2, 1
    p[0, canal], p[1, canal] = [0.8, 0.1, 0.1], [0.2, 0.3, 0.5]
    p[0, lfor] = [0.25, 0.5, 0.25]
    r = rsna_weighted_log_loss(to_long([1, 2], y, p))
    spinal = -(1 * math.log(0.8) + 4 * math.log(0.5)) / 5
    any_sev = -(1 * math.log(1 - 0.1) + 4 * math.log(0.5)) / 5
    assert abs(r["spinal"] - spinal) < 1e-9 and abs(r["foraminal"] + math.log(0.5)) < 1e-9
    assert np.isnan(r["subarticular"]) and np.isnan(r["score"])  # no subarticular rows
    assert abs(r["any_severe_spinal"] - any_sev) < 1e-9
    # unnormalised rows are renormalised, as in the challenge metric
    df = to_long([1, 2], y, p)
    df2 = df.assign(**{c: df[c] * 3 for c in PROB_COLS})
    assert abs(rsna_weighted_log_loss(df2)["spinal"] - spinal) < 1e-9


def test_rsna_any_severe_weight_is_max_sample_weight():
    """Official metric: a study's any-severe-spinal weight is the largest sample weight
    among its canal labels, so a study whose worst canal grade is Moderate gets 2
    (erratum, 20 Dec 2026; it used to get 1)."""
    y = np.full((3, 25), -1)
    p = np.full((3, 25, 3), 1 / 3)
    c34 = LABEL_COLS.index("spinal_canal_stenosis_l3_l4")
    c45 = LABEL_COLS.index("spinal_canal_stenosis_l4_l5")
    y[0, c34], y[0, c45] = 0, 0          # worst Normal/Mild -> weight 1
    y[1, c34], y[1, c45] = 0, 1          # worst Moderate    -> weight 2
    y[2, c34], y[2, c45] = 1, 2          # Severe            -> weight 4
    p[0, c34], p[0, c45] = [0.9, 0.05, 0.05], [0.7, 0.2, 0.1]
    p[1, c34], p[1, c45] = [0.6, 0.2, 0.2], [0.3, 0.4, 0.3]
    p[2, c34], p[2, c45] = [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]
    r = rsna_weighted_log_loss(to_long([1, 2, 3], y, p))
    want = -(1 * math.log(1 - 0.1) + 2 * math.log(1 - 0.3) + 4 * math.log(0.6)) / 7
    assert abs(r["any_severe_spinal"] - want) < 1e-9


# ---------------------------------------------------------------- training (Task 3)
def test_gpu_augment_no_flip_and_masking():
    from pahs_lumbarai.stage2_train import gpu_augment
    x = torch.zeros(1, 2, 5, 64, 64)
    x[:, :, :, 28:36, 4:12] = 1.0                            # left
    x[:, 1, :, 4:12, 28:36] = 0.0
    x[:, 1, :, 28:36, 4:12] = 0.0
    x[:, 1, :, 4:12, 28:36] = 1.0                            # second stack: top
    g = torch.Generator().manual_seed(0)
    for _ in range(100):
        y = gpu_augment(x, torch.tensor([[True, True]]), g)
        assert torch.nonzero(y[0, 0, 2] > 0.5)[:, 1].max() < 24
        assert torch.nonzero(y[0, 1, 2] > 0.5)[:, 0].max() < 24
        assert y.min() >= 0 and y.max() <= 1
    assert (gpu_augment(x, torch.tensor([[True, False]]), g)[0, 1] == 0).all()
    a = gpu_augment(x, torch.tensor([[True, True]]), torch.Generator().manual_seed(5))
    b = gpu_augment(x, torch.tensor([[True, True]]), torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


def test_items_to_long_and_early_stop():
    from pahs_lumbarai.stage2_train import EarlyStop, items_to_long
    items = pd.DataFrame([dict(study_id=7, level="l4_l5", **{f"y_{c}": v for c, v in
                                zip(["spinal_canal_stenosis", "left_neural_foraminal_narrowing",
                                     "right_neural_foraminal_narrowing", "left_subarticular_stenosis",
                                     "right_subarticular_stenosis"], [2, -1, 0, 1, 1])})])
    p = np.tile([0.1, 0.2, 0.7], (1, 5, 1))
    df = items_to_long(items, p)
    assert len(df) == 4 and set(df.condition_level) == {"spinal_canal_stenosis_l4_l5",
                                                         "right_neural_foraminal_narrowing_l4_l5",
                                                         "left_subarticular_stenosis_l4_l5",
                                                         "right_subarticular_stenosis_l4_l5"}
    assert (df.pred_label == 2).all()
    es = EarlyStop(2)
    assert es.step(0.3, 0) and not es.step(0.2, 1) and not es.stop and not es.step(float("nan"), 2) and es.stop
    assert es.best == 0.3 and es.best_epoch == 0
    es = EarlyStop(2)
    assert es.step(float("nan"), 0) and es.best_epoch == 0 and es.step(0.1, 1)   # first epoch always saved


def test_train_script_smoke_on_synthetic(tmp_path):
    """The training script end to end on the synthetic Task 7 bundles (CPU, tiny backbone)."""
    import subprocess
    import sys

    import yaml
    from test_slices import test_make_level_stacks_end_to_end as build
    build(tmp_path)
    cfg_f = tmp_path / "cfg.yaml"
    cfg = yaml.safe_load(cfg_f.read_text())
    cfg["stage2"].update(backbone="efficientnet_b0", pretrained=False, workers=0, batch_size=4)
    cfg_f.write_text(yaml.safe_dump(cfg))
    root = Path(__file__).resolve().parents[1]
    # class weights of the synthetic labels are not the LumbarDISC ones: patch the expectation
    code = ("import sys, runpy; sys.argv=sys.argv[1:]; import numpy as np; "
            "import pahs_lumbarai.constants as C; import pahs_lumbarai.labels as Lb; "
            "C.EXPECTED_CLASS_WEIGHTS = (1.0, 1.0, 1.0); Lb.class_weights = lambda df: np.ones(3); "
            f"runpy.run_path('{root}/scripts/train_stage2.py', run_name='__main__')")
    for loss in ("dwce", "coral"):
        r = subprocess.run([sys.executable, "-c", code, "train_stage2.py", "--config", str(cfg_f),
                            "--loss", loss, "--seed", "1", "--smoke"], capture_output=True, text=True,
                           cwd=tmp_path, env={**__import__("os").environ, "PYTHONPATH": str(root / "src")})
        assert r.returncode == 0 and "SMOKE PASSED" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
        out = tmp_path / "out" / "stage2" / f"smoke_coords_{loss}_s1"
        h = pd.read_csv(out / "history.csv")
        assert len(h) == 2 and (out / "best.pt").is_file() and (out / "last.pt").is_file()
