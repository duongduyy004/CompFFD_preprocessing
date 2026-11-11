"""Bộ bốc mask cho ảnh ghép (hướng B, spec augmentation 11/11 §2).

Trạng thái: chưa chạy thử trên FF++.
Hai tầng:
- `sample_plan`: chỉ đọc bảng cells.parquet (qua `CellIndex`), đủ nhanh để mô phỏng trong select/QC.
- `build_m0`: dựng M₀ = (∪ vùng đã bốc) ∩ D_m từ ảnh parse + ΔE.
Bất biến: các vùng rời nhau và o_r = |vùng ∩ D_m| / |vùng| nên |M₀| = Σ round(o_r × area_px).
"""
from __future__ import annotations

import math

import cv2
from typing import NamedTuple

import numpy as np
import pandas as pd

from .align import EYE_DIST_336
from .diff import dm_mask
from .regions import build_regions, region_mask

SAMPLE_REGIONS = ("eyes", "nose", "mouth", "skin")  # bỏ boundary: không method FF++ nào sửa viền mặt


class Plan(NamedTuple):
    method: str
    regions: tuple
    area: int


class MaskSample(NamedTuple):
    method: str
    regions: tuple
    M0: np.ndarray  # bool, crop × crop
    m0_frac: float


class CellIndex:
    """(tid, frame, method) -> {vùng đủ điều kiện: diện tích artifact a_r (px)}."""

    def __init__(self, table: dict):
        self._t = table

    @classmethod
    def from_cells(cls, cells: pd.DataFrame, cfg) -> "CellIndex":
        c = cells[cells.region.isin(SAMPLE_REGIONS) & ~cells.lost.astype(bool)
                  & (cells.geo_iou >= cfg.geo_iou_min)]
        a = np.rint(c.o_r.to_numpy(float) * c.area_px.to_numpy(float)).astype(np.int64)
        table: dict = {}
        for tid, f, m, r, ar in zip(c.tid, c.frame_idx, c.method, c.region, a):
            if ar > 0:
                table.setdefault((str(tid), int(f), str(m)), {})[str(r)] = int(ar)
        return cls(table)

    def areas(self, tid, f, m) -> dict:
        return dict(self._t.get((str(tid), int(f), str(m)), {}))


def area_threshold(cfg) -> int:
    return int(math.ceil(cfg.min_mask_frac * cfg.crop_size * cfg.crop_size))


def sample_plan(index: CellIndex, tid, f, usable: list, rng: np.random.Generator, cfg,
                method: str | None = None) -> Plan | None:
    """Bốc (method, tập vùng) theo spec §2 chỉ từ bảng; None khi không có mask đủ lớn."""
    if method is None:
        if not usable:
            return None
        method = str(usable[int(rng.integers(0, len(usable)))])
    elig = index.areas(tid, f, method)
    thr = area_threshold(cfg)
    if sum(elig.values()) < thr:
        return None
    names = [r for r in SAMPLE_REGIONS if r in elig]
    if rng.random() < getattr(cfg, "p_full_face", 0.0):  # k_reg = 4: mọi vùng đủ điều kiện (cả mặt)
        return Plan(method, tuple(names), int(sum(elig.values())))
    ks = list(cfg.k_choices)
    for _ in range(cfg.max_tries):
        k = min(int(ks[int(rng.integers(0, len(ks)))]), len(names))
        pick = set(rng.choice(names, size=k, replace=False).tolist())
        regs = tuple(r for r in SAMPLE_REGIONS if r in pick)
        area = sum(elig[r] for r in regs)
        if area >= thr:
            return Plan(method, regs, int(area))
    return None


def build_m0(parse_real: np.ndarray, parse_fake: np.ndarray, de_u8: np.ndarray, regions: tuple, tau: float,
             c: float, cfg) -> np.ndarray:
    labels = build_regions(parse_real, parse_fake, EYE_DIST_336, c, cfg).labels
    union = np.zeros(labels.shape, bool)
    for r in regions:
        union |= region_mask(labels, r)
    return union & dm_mask(de_u8, tau, cfg.de_scale)


def erode_mask(m0: np.ndarray, rng: np.random.Generator, cfg) -> tuple:
    """Erode ngẫu nhiên (p = erode_p, kernel ellipse lẻ ~ U{erode_k}); chỉ thu mask vào trong M₀.
    Nếu kết quả dưới ngưỡng diện tích thì trả M₀ gốc. Trả (mask, có_erode)."""
    if rng.random() >= cfg.erode_p:
        return m0, False
    lo, hi = cfg.erode_k
    k = int(rng.choice(np.arange(lo | 1, hi + 1, 2)))
    out = cv2.erode(m0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if int(out.sum()) < area_threshold(cfg):
        return m0, False
    return out, True
