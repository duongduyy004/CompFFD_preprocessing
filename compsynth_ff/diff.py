"""ΔE (Lab) giữa src và real, histogram nền, τ, D_m, o_r.

Trạng thái: chưa chạy thử trên FF++.
Quyết định D9/D12: D_m chỉ từ diff, cùng cách cho 5 method; τ = phân vị 99 của ΔE ở nền (ngoài hull)
của chính cặp real–fake, gộp trên val.
"""
from __future__ import annotations

import cv2
import numpy as np

N_BINS = 64
BIN_W = 4  # 64 bin × 4 = 256 giá trị uint8


def delta_e(a_bgr: np.ndarray, b_bgr: np.ndarray, blur_sigma: float) -> np.ndarray:
    def lab(x):
        x = x.astype(np.float32) / 255.0
        if blur_sigma > 0:
            x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
        return cv2.cvtColor(x, cv2.COLOR_BGR2Lab)

    d = lab(a_bgr) - lab(b_bgr)
    return np.sqrt((d * d).sum(axis=2)).astype(np.float32)


def encode_de(de: np.ndarray, scale: int = 4) -> np.ndarray:
    return np.clip(np.round(de * scale), 0, 255).astype(np.uint8)


def decode_de(u8: np.ndarray, scale: int = 4) -> np.ndarray:
    return u8.astype(np.float32) / scale


def bg_hist(de_u8: np.ndarray, bg_mask: np.ndarray) -> np.ndarray:
    v = de_u8[bg_mask].astype(np.int64) // BIN_W
    return np.bincount(v, minlength=N_BINS)[:N_BINS].astype(np.int64)


def tau_from_hist(hist: np.ndarray, percentile: float = 99.0, scale: int = 4) -> float:
    h = np.asarray(hist, np.float64)
    if h.sum() <= 0:
        raise ValueError("Histogram nền rỗng; không tính được τ")
    cum = np.cumsum(h) / h.sum()
    b = int(np.searchsorted(cum, percentile / 100.0 - 1e-12))
    return float((b + 1) * BIN_W) / scale


def dm_mask(de_u8: np.ndarray, tau: float, scale: int = 4, min_blob: int = 20) -> np.ndarray:
    m = (de_u8.astype(np.float32) > tau * scale).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_blob
    return keep[cc]


def o_r(region: np.ndarray, dm: np.ndarray) -> float:
    n = int(region.sum())
    return float((region & dm).sum()) / n if n else 0.0
