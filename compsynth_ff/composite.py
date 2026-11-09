"""Hàm ghép thuần, dùng chung cho train (online) và eval (render): feather, ghép, JPEG, A0-FF, self-blend.

Trạng thái: chưa chạy thử trên FF++.
I = M·src + (1−M)·real, M = feather_σ(M_r ∩ D_m). Không Poisson, không alpha < 1 (D-quyết định trong pipeline).
"""
from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np

# Tham số mặc định của T cho self-blend (spec preprocessing §9; nguồn spec detector §5.1)
DEFAULT_T = {"hue": 5.0, "sat": 0.10, "val": 0.10, "brightness": 10.0, "contrast": 0.10, "scale": 0.05, "shift": 2.0}


def feather(mask: np.ndarray, sigma: float) -> np.ndarray:
    m = mask.astype(np.float32)
    if sigma <= 0 or not mask.any():
        return m
    k = 2 * int(math.ceil(3 * sigma)) + 1  # cắt đuôi Gaussian: ngoài 3σ là đúng real
    blur = cv2.GaussianBlur(m, (k, k), sigma)
    r = int(math.ceil(2 * sigma))
    core = cv2.erode(mask.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(np.float32)
    return np.clip(np.maximum(blur, core), 0.0, 1.0)


def jpeg_bytes(img: np.ndarray, q: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        raise IOError("Không mã hóa được JPEG")
    return buf.tobytes()


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg_bytes(img, q), np.uint8), cv2.IMREAD_COLOR)


def composite(real: np.ndarray, src: np.ndarray, region_mask: np.ndarray, dm: np.ndarray, sigma: float,
              q: int | None) -> tuple:
    M = feather(region_mask & dm, sigma)
    out = np.round(M[..., None] * src.astype(np.float32) + (1.0 - M[..., None]) * real.astype(np.float32))
    out = np.clip(out, 0, 255).astype(np.uint8)
    if q is not None:
        out = jpeg(out, q)
    return out, M


def sample_sigma_q(rng: np.random.Generator, eye_dist: float, cfg) -> tuple:
    u = rng.uniform(cfg.u_range[0], cfg.u_range[1])
    q = int(rng.integers(cfg.jpeg_q[0], cfg.jpeg_q[1] + 1))
    return float(u * eye_dist), q


def pick_borrowed_method(rng: np.random.Generator, available: list) -> str:
    return str(available[int(rng.integers(0, len(available)))])


def item_seed(*parts: str) -> int:
    return int(hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:8], 16)


def _transform(real: np.ndarray, rng: np.random.Generator, t: dict) -> np.ndarray:
    hsv = cv2.cvtColor(real, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-t["hue"], t["hue"]) / 2.0) % 180  # OpenCV hue 0..180
    hsv[..., 1] *= 1 + rng.uniform(-t["sat"], t["sat"])
    hsv[..., 2] *= 1 + rng.uniform(-t["val"], t["val"])
    x = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    mean = x.mean()
    x = (x - mean) * (1 + rng.uniform(-t["contrast"], t["contrast"])) + mean
    x = x + rng.uniform(-t["brightness"], t["brightness"])
    x = np.clip(x, 0, 255).astype(np.uint8)
    h, w = x.shape[:2]
    s = 1 + rng.uniform(-t["scale"], t["scale"])
    A = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, s)
    A[:, 2] += rng.uniform(-t["shift"], t["shift"], size=2)
    return cv2.warpAffine(x, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def selfblend(real: np.ndarray, M: np.ndarray, sigma: float, q: int | None, rng: np.random.Generator,
              t_params: dict = DEFAULT_T) -> np.ndarray:
    """Self-blend nội mặt: nguồn là T(real), cùng đường ghép với composite. M = M_r ∩ D_m' (bool)."""
    src = _transform(real, rng, t_params)
    out, _ = composite(real, src, M.astype(bool), np.ones(M.shape, bool), sigma, q)
    return out
