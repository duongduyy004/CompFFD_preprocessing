"""Mask mềm kiểu SBI và dán (spec can_bang_duong_noi §3 bước 3). Dữ liệu MINH HỌA."""
import numpy as np

from compsynth_ff.aug_blend import paste, soft_mask
from compsynth_ff.config import Config

CFG = Config(data_root=".", out_root=".", splits_dir=".")


def _m0():
    m = np.zeros((336, 336), bool)
    m[120:200, 130:210] = True
    return m


def test_soft_mask_range_and_support():
    for s in range(30):
        M, pr = soft_mask(_m0(), np.random.default_rng(s), CFG)
        assert M.dtype == np.float32 and M.min() >= 0 and abs(float(M.max()) - pr["r"]) < 1e-5
        far = 3 * max(pr["blur1"], pr["blur2_k"])
        assert (M[: max(0, 120 - far)] == 0).all() and (M[200 + far:] == 0).all()
        assert pr["blur1"] % 2 == 1 and pr["blur2_k"] % 2 == 1 and 5 <= pr["blur2_sigma"] <= 45


def test_soft_mask_r_distribution():
    rs = [soft_mask(_m0(), np.random.default_rng(s), CFG)[1]["r"] for s in range(6000)]
    assert abs(np.mean(np.isclose(rs, 1.0)) - 0.5) < 0.03
    assert set(np.round(rs, 2)) == {0.25, 0.5, 0.75, 1.0}


def test_soft_mask_deterministic():
    a, pa = soft_mask(_m0(), np.random.default_rng(7), CFG)
    b, pb = soft_mask(_m0(), np.random.default_rng(7), CFG)
    assert (a == b).all() and pa == pb


def test_paste_outside_is_base():
    base = np.full((336, 336, 3), 10, np.uint8)
    src = np.full((336, 336, 3), 200, np.uint8)
    M = np.zeros((336, 336), np.float32)
    M[:10] = 1.0
    out = paste(base, src, M)
    assert out.dtype == np.uint8 and (out[10:] == 10).all() and (out[:10] == 200).all()


def test_empty_m0():
    M, pr = soft_mask(np.zeros((336, 336), bool), np.random.default_rng(0), CFG)
    assert (M == 0).all() and np.isfinite(M).all()
