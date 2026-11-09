import numpy as np
import pytest

from compsynth_ff.diff import bg_hist, decode_de, delta_e, dm_mask, encode_de, o_r, tau_from_hist


def _img(seed=0, h=64, w=64):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_delta_e_zero_and_positive():
    a = _img()
    assert delta_e(a, a, 1.0).max() < 1e-4
    b = a.copy()
    b[20:40, 20:40] = 255 - b[20:40, 20:40]
    assert delta_e(a, b, 1.0)[30, 30] > 10


def test_encode_decode_roundtrip_and_clip():
    de = np.array([[0.0, 2.5, 100.0]], np.float32)
    u8 = encode_de(de, 4)
    assert u8.dtype == np.uint8 and u8.tolist() == [[0, 10, 255]]
    assert decode_de(u8, 4)[0, 1] == pytest.approx(2.5)


def test_bg_hist_counts_only_mask():
    u8 = np.array([[0, 5, 9, 255]], np.uint8)
    m = np.array([[True, True, False, True]])
    h = bg_hist(u8, m)
    assert h.shape == (64,) and h.sum() == 3 and h[0] == 1 and h[1] == 1 and h[63] == 1


def test_tau_from_hist():
    h = np.zeros(64, np.int64)
    h[0], h[2], h[10] = 98, 1, 1  # 99% nằm ở bin ≤ 2
    assert tau_from_hist(h, 99, 4) == pytest.approx(12 / 4)  # mép trên bin 2 = 12 → ΔE 3.0


def test_dm_removes_specks_keeps_block():
    u8 = np.zeros((100, 100), np.uint8)
    u8[10, 10] = 200
    u8[50:70, 50:70] = 200
    m = dm_mask(u8, tau=5.0)
    assert not m[10, 10] and m[60, 60]


def test_o_r():
    r = np.zeros((10, 10), bool)
    r[:5] = True
    d = np.zeros_like(r)
    d[:2] = True
    assert o_r(r, d) == pytest.approx(0.4) and o_r(np.zeros_like(r), d) == 0.0
