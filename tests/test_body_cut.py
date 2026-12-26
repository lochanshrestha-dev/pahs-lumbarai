"""The posterior-element cut (amendment 2). Synthetic spines only; no image, no nnU-Net result."""
import inspect

import numpy as np
import pytest

from pahs_lumbarai.nnunet import body_cut as B
from pahs_lumbarai.nnunet.spider import CANAL, DISCS, VERTEBRAE

SI = 1.0


def spine(tilt=0.0, canal_slices=range(4, 9)):
    """[height, A-P, L-R]. Bodies on slices 1-11, canal and spinous process in the middle,
    a pedicle joining body and posterior part on slices 3 and 9. L5 at the bottom."""
    a = np.zeros((130, 90, 13), np.uint8)
    shift = np.round(tilt * np.arange(130)).astype(int)
    for z in range(130):
        i, r = divmod(z - 5, 24)                     # 18 rows of vertebra, 6 of disc
        s = shift[z]
        if 0 <= i < 5:
            v = 5 - i
            if r < 18:
                a[z, 20 + s:50 + s, 1:12] = v
                a[z, 65 + s:80 + s, 5:8] = v
                if 8 <= r < 16:
                    for k in (3, 9):
                        a[z, 50 + s:75 + s, k] = v
            elif i < 4:
                a[z, 20 + s:51 + s, 1:12] = 5 + v - 1    # disc above vertebra v
        a[z, 52 + s:63 + s, list(canal_slices)] = CANAL
    return a


def test_cut_follows_the_canal_and_removes_only_the_back():
    a = spine()
    c = B.find_cut(a, SI)
    assert (c.position == 52).all() and (c.source == "canal").all()
    out = B.apply_cut(a, c)
    vert = np.isin(a, VERTEBRAE)
    ap = np.broadcast_to(np.arange(90)[None, :, None], a.shape)
    assert (out[vert & (ap < 52)] == a[vert & (ap < 52)]).all()
    assert (out[vert & (ap >= 52)] == 0).all()       # "at or behind": index 52 itself goes
    assert (out[~vert] == a[~vert]).all()            # discs and canal untouched


def test_discs_are_never_cut():
    a = spine()
    a[:, 40:52][a[:, 40:52] == 0] = CANAL
    a[60, 52:70, :] = DISCS[2]
    out = B.apply_cut(a, B.Cut(np.full(130, 10.0), np.full(130, "canal", object)))
    assert not np.isin(out, VERTEBRAE).any()
    for d in DISCS:
        assert ((out == d) == (a == d)).all()


def test_tilted_canal_is_followed():
    a = spine(tilt=0.15)
    out = B.apply_cut(a, B.find_cut(a, SI))
    rows = B.cut_shares(a, B.find_cut(a, SI))
    assert [r["label"] for r in rows] == VERTEBRAE
    assert all(r["body_kept"] == 1.0 and r["posterior_left"] == 0.0 for r in rows)
    assert np.isin(out, VERTEBRAE).any()


def test_three_middle_slices_and_their_median():
    a = spine()
    for k, f in {4: 30, 5: 53, 6: 55, 7: 58, 8: 31}.items():     # outer canal slices are ignored
        a[:, 25:63, k][a[:, 25:63, k] == CANAL] = 0
        a[:, f:63, k] = CANAL
    assert (B.find_cut(a, SI).position == 55).all()
    # four slices: middle at 5.5, so 5 and 6, then the tie between 4 and 7 goes to 4
    b = np.zeros((20, 90, 13), np.uint8)
    for k, f in {4: 40, 5: 44, 6: 46, 7: 60}.items():
        b[:, f:70, k] = CANAL
    assert (B.find_cut(b, SI).position == 44).all()
    # two slices: both
    b = np.zeros((20, 90, 13), np.uint8)
    b[:, 40:70, 5] = CANAL; b[:, 44:70, 6] = CANAL
    assert (B.find_cut(b, SI).position == 42).all()


def test_middle_is_found_at_each_height():
    b = np.zeros((40, 90, 13), np.uint8)             # canal drifts sideways (scoliosis)
    b[:20, 50:60, 2:5] = CANAL
    b[20:, 50:60, 4:9] = CANAL
    b[20:, 40:50, 4] = CANAL                         # outermost slice at the upper heights only
    assert (B.find_cut(b, SI).position == 50).all()


def test_stray_piece_is_ignored():
    a = spine()
    a[10:14, 5:9, 6] = CANAL
    assert (B.find_cut(a, SI).position == 52).all()


@pytest.mark.parametrize("si,rows", [(1.0, 5), (0.625, 8), (2.0, 2)])
def test_smoothing_spans_10_mm(si, rows):
    b = np.zeros((101, 90, 5), np.uint8)
    b[:, 50:70, 1:4] = CANAL
    window = 2 * rows + 1
    lo = 50 - rows // 2
    short, long = b.copy(), b.copy()
    short[lo:lo + rows, 40:50, 1:4] = CANAL          # shorter than half the window: removed
    long[30:30 + window, 40:50, 1:4] = CANAL         # a full window: kept at its centre
    assert (B.find_cut(short, si).position == 50).all()
    assert B.find_cut(long, si).position[30 + rows] == 40
    assert B.find_cut(long, si).position[30 + window + rows + 1] == 50


def test_ends_are_carried_on():
    d = np.zeros((100, 90, 5), np.uint8)
    d[20:80, 30:60, 1:4] = CANAL
    e = B.find_cut(d, SI)
    assert (e.source[:20] == "end").all() and (e.source[80:] == "end").all()
    assert (e.source[20:80] == "canal").all() and (e.position == 30).all()
    assert e.filled(np.arange(100) < 50) == {"heights": 50, "gap": 0, "end": 20}


def test_broken_canal_is_bridged_by_a_straight_line():
    b = np.zeros((100, 90, 5), np.uint8)
    b[:30, 30:60, 1:4] = CANAL
    b[40:, 52:80, 1:4] = CANAL                       # rows 30-39 have no canal
    c = B.find_cut(b, SI)
    assert (c.position[:30] == 30).all() and (c.position[40:] == 52).all()
    assert np.allclose(c.position[29:41], 30 + 2 * np.arange(12))
    assert (c.source[30:40] == "gap").all() and (c.source == "gap").sum() == 10
    assert c.filled(np.ones(100, bool)) == {"heights": 100, "gap": 10, "end": 0}


def test_broken_canal_on_a_curved_spine_keeps_the_body():
    a = spine(tilt=0.15)
    a[40:52][a[40:52] == CANAL] = 0                  # canal lost over 12 mm, two pieces left
    c = B.find_cut(a, SI)
    assert (c.source == "gap").sum() == 12
    assert all(r["body_kept"] == 1.0 and r["posterior_left"] == 0.0 for r in B.cut_shares(a, c))


@pytest.mark.parametrize("si,rows,kept", [(1.0, 10, True), (1.0, 9, False), (0.625, 16, True), (0.625, 15, False)])
def test_pieces_need_10_mm_of_height(si, rows, kept):
    b = np.zeros((100, 90, 5), np.uint8)
    b[50:, 50:80, 1:4] = CANAL
    b[10:10 + rows, 20:80, 1:4] = CANAL              # large in area either way: only height counts
    c = B.find_cut(b, si)
    assert (c.position[10] == 20) == kept
    assert (c.source[10] == "canal") == kept


def test_no_piece_of_10_mm_keeps_the_largest():
    b = np.zeros((100, 90, 5), np.uint8)
    b[20:28, 50:80, 1:4] = CANAL
    b[60:69, 30:35, 1:4] = CANAL                     # taller but smaller
    c = B.find_cut(b, SI)
    assert (c.position == 50).all() and (c.source == "canal").sum() == 8


def test_no_canal():
    a = spine()
    a[a == CANAL] = 0
    with pytest.raises(B.NoCanal):
        B.find_cut(a, SI)


def test_rule_cannot_see_the_outlines():
    assert list(inspect.signature(B.find_cut).parameters) == ["seg", "si_mm", "smooth_mm"]
    a = spine()
    b = np.where(a == CANAL, a, 0)                   # vertebrae and discs do not matter
    assert (B.find_cut(a, SI).position == B.find_cut(b, SI).position).all()


def test_body_dice_same_cut_on_both():
    pred = spine()
    ref = pred.copy()
    ap = np.broadcast_to(np.arange(90)[None, :, None], ref.shape)
    ref[np.isin(ref, VERTEBRAE) & (ap >= 50)] = 0    # bodies only, as the PI outlines them
    ref[ref == CANAL] = 0
    d = B.body_dice(pred, ref, B.find_cut(pred, SI))
    stub = 2 * 8 * 2                                 # two pedicles, 8 rows, 2 voxels in front of the canal
    n = 18 * 30 * 11
    for v in VERTEBRAE:
        assert d["dice"][v] == pytest.approx(2 * n / (2 * n + stub))
    assert d["ref_removed"]["all"] == 0
    # canal predicted 10 voxels too far forward: Dice stays high, the removed share shows it
    bad = B.Cut(np.full(130, 40.0), np.full(130, "canal", object))
    d = B.body_dice(pred, ref, bad)
    assert all(x == 1.0 for x in d["dice"].values())
    assert d["ref_removed"]["all"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        B.body_dice(pred, ref[:, :, :-1], bad)


def test_known_pieces_and_shares():
    a = spine(canal_slices=range(3, 10))             # canal also drawn on the pedicle slices ...
    for k in (3, 9):                                 # ... where the bone runs past it
        m = a[:, 52:63, k]
        for z in range(130):
            i, r = divmod(z - 5, 24)
            if 0 <= i < 5 and 8 <= r < 16:
                m[z] = 5 - i
    body, post, used, out = B.known_pieces(a, 3)
    assert (used, out) == (5, 2)
    assert body.sum() == 5 * 18 * 30 and post.sum() == 3 * 18 * 15
    assert not body[:, :, [1, 2, 3, 9, 10, 11]].any()
    r = [x for x in B.cut_shares(a, B.Cut(np.full(130, 47.0), np.full(130, "canal", object))) if x["label"] == 3][0]
    assert r["body_kept"] == pytest.approx(27 / 30) and r["posterior_left"] == 0
    r = [x for x in B.cut_shares(a, B.Cut(np.full(130, 68.0), np.full(130, "canal", object))) if x["label"] == 3][0]
    assert r["body_kept"] == 1 and r["posterior_left"] == pytest.approx(3 / 15)
