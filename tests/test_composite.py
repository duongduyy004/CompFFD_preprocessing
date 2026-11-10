import cv2
import numpy as np

from compsynth_ff.composite import (DEFAULT_T, composite, feather, item_seed, jpeg, pick_borrowed_method,
                                    sample_sigma_q, selfblend)
from compsynth_ff.config import Config

CFG = Config(data_root=".", out_root=".", splits_dir=".")


def _img(seed, h=64, w=64):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _disk(n, r):
    m = np.zeros((n, n), np.uint8)
    cv2.circle(m, (n // 2, n // 2), r, 1, -1)
    return m.astype(bool)


def _erode(m, k):
    return cv2.erode(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)


def test_feather_range_and_core():
    m = _disk(64, 20)
    M = feather(m, 2.0)
    assert M.dtype == np.float32 and M.min() >= 0 and M.max() <= 1
    assert (M[_erode(m, 4)] == 1).all() and M[0, 0] == 0


def test_composite_outside_mask_is_real():
    real, src = _img(0), _img(1)
    r = _disk(64, 20)
    out, M = composite(real, src, r, np.ones_like(r), sigma=2.0, q=None)
    far = ~cv2.dilate(r.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    assert (out[far] == real[far]).all()
    core = _erode(r, 6)
    assert (out[core] == src[core]).all()


def test_composite_respects_dm():
    real, src = _img(0), _img(1)
    r = _disk(64, 20)
    out, M = composite(real, src, r, np.zeros_like(r), 2.0, None)
    assert (out == real).all() and M.max() == 0


def test_empty_mask_returns_real():
    real = _img(2, 32, 32)
    out, M = composite(real, _img(3, 32, 32), np.zeros((32, 32), bool), np.ones((32, 32), bool), 3.0, None)
    assert (out == real).all() and M.max() == 0


def test_jpeg_changes_but_keeps_shape():
    a = _img(4)
    b = jpeg(a, 75)
    assert b.shape == a.shape and b.dtype == np.uint8 and not (a == b).all()


def test_sample_ranges():
    rng = np.random.default_rng(0)
    s = [sample_sigma_q(rng, 100.0, CFG) for _ in range(500)]
    assert all(1.0 <= a <= 12.0 and 75 <= q <= 95 and isinstance(q, int) for a, q in s)


def test_item_seed_and_borrow_deterministic():
    assert item_seed("003", "7", "mouth|NT", "render") == item_seed("003", "7", "mouth|NT", "render")
    assert item_seed("003", "7", "mouth|NT", "render") != item_seed("003", "8", "mouth|NT", "render")
    a = pick_borrowed_method(np.random.default_rng(1), ["DF", "NT"])
    assert a in ("DF", "NT") and a == pick_borrowed_method(np.random.default_rng(1), ["DF", "NT"])


def test_selfblend_only_inside_mask_and_changes_inside():
    real = _img(5)
    m = _disk(64, 20)
    out = selfblend(real, m, 2.0, None, np.random.default_rng(0), DEFAULT_T)
    far = ~cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    assert (out[far] == real[far]).all()
    core = _erode(m, 6)
    assert np.abs(out[core].astype(int) - real[core].astype(int)).mean() > 1


def test_selfblend_empty_mask_returns_real():
    real = _img(6)
    out = selfblend(real, np.zeros(real.shape[:2], bool), 2.0, None, np.random.default_rng(0), DEFAULT_T)
    assert (out == real).all()
