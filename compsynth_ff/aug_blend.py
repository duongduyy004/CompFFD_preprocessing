"""Mask mềm kiểu SBI và dán (spec augmentation can_bang_duong_noi §3 bước 3; T3, T4).

Trạng thái: chưa chạy thử trên FF++.
Theo code SBI (`blend.py`: get_blend_mask, dynamic_blend): blur hai tầng rồi nhân độ đậm r.
"""
from __future__ import annotations

import cv2
import numpy as np


def _odd(rng: np.random.Generator, lo_hi: tuple) -> int:
    lo, hi = int(lo_hi[0]), int(lo_hi[1])
    return int(rng.choice(np.arange(lo | 1, hi + 1, 2)))


def soft_mask(m0: np.ndarray, rng: np.random.Generator, cfg) -> tuple:
    """M float32 ∈ [0, 1] (max = r) và params {blur1, blur2_k, blur2_sigma, r}. Thứ tự rng: k1, k2, σ, r."""
    k1 = _odd(rng, cfg.blur1_k)
    k2 = _odd(rng, cfg.blur2_k)
    s = float(rng.uniform(cfg.blur2_sigma[0], cfg.blur2_sigma[1]))
    r = float(cfg.blend_r[int(rng.integers(0, len(cfg.blend_r)))])
    M = cv2.GaussianBlur(m0.astype(np.float32), (k1, k1), 0)
    mx = float(M.max())
    if mx > 0:
        M = M / mx
    M[M < 1] = 0  # SBI: chỉ giữ lõi sau blur tầng 1 (co biên)
    M = cv2.GaussianBlur(M, (k2, k2), s)
    mx = float(M.max())
    M = (M / mx if mx > 0 else M) * r
    return M.astype(np.float32), {"blur1": k1, "blur2_k": k2, "blur2_sigma": s, "r": r}


def paste(base: np.ndarray, src: np.ndarray, M: np.ndarray) -> np.ndarray:
    m = M[..., None].astype(np.float32)
    out = np.round(m * src.astype(np.float32) + (1.0 - m) * base.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)
