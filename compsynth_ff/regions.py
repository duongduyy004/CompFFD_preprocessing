"""5 vùng rời nhau (eyes, nose, mouth, skin, boundary) từ bản đồ nhãn parsing.

Trạng thái: chưa chạy thử trên FF++.
Quyết định: R6 (định nghĩa vùng chung mọi method), D2 (mouth/eyes = real ∪ fake), D5 (boundary theo
khoảng cách hai mắt), D11 (che khuất: trừ khỏi vùng, mất > 50% thì bỏ vùng).
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .align import EYE_DIST_336
from .parsing import EYES, FACE, MOUTH, NOSE, OCCLUDERS

REGIONS = ("eyes", "nose", "mouth", "skin", "boundary")
REGION_ID = {r: i + 1 for i, r in enumerate(REGIONS)}
IGNORE = 255


class RegionMaps(NamedTuple):
    labels: np.ndarray
    lost: dict
    lost_frac: dict


def _k(r: int) -> np.ndarray:
    r = max(0, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), _k(r)).astype(bool) if r > 0 else m.copy()


def _ero(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.erode(m.astype(np.uint8), _k(r)).astype(bool) if r > 0 else m.copy()


def _isin(lab: np.ndarray, s: set) -> np.ndarray:
    return np.isin(lab, list(s))


def face_hull(parse: np.ndarray) -> np.ndarray:
    m = _isin(parse, FACE).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(parse.shape, np.uint8)
    if n <= 1:
        return out.astype(bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.column_stack(np.nonzero(cc == big))[:, ::-1].astype(np.int32)
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def background_mask(hull: np.ndarray, valid: np.ndarray, cfg) -> np.ndarray:
    r = int(round(cfg.bg_dilate_frac * hull.shape[0]))
    return valid & ~_dil(hull, r)


def build_regions(parse_real: np.ndarray, parse_fake: np.ndarray, eye_dist: float, c: float, cfg) -> RegionMaps:
    hull = face_hull(parse_real)
    w = max(1, int(round(c * eye_dist)))
    a, b = w // 2, w - w // 2
    boundary = _dil(hull, a) & ~_ero(hull, b)
    inner = _ero(hull, b)
    eyes = _dil(_isin(parse_real, EYES) | _isin(parse_fake, EYES), _eyes_dil(eye_dist)) & inner
    mouth = (_isin(parse_real, MOUTH) | _isin(parse_fake, MOUTH)) & inner & ~eyes
    nose = _isin(parse_real, NOSE) & inner & ~eyes & ~mouth
    skin = inner & ~eyes & ~mouth & ~nose
    occl = _isin(parse_real, OCCLUDERS) | _isin(parse_fake, OCCLUDERS)

    masks = {"eyes": eyes, "nose": nose, "mouth": mouth, "skin": skin, "boundary": boundary}
    labels = np.zeros(parse_real.shape, np.uint8)
    lost, lost_frac = {}, {}
    area_total = parse_real.size
    for r in REGIONS:
        m = masks[r]
        n = int(m.sum())
        lf = float((m & occl).sum()) / n if n else 1.0
        kept = m & ~occl
        is_lost = lf > cfg.region_lost_max or not kept.any() or (
            r == "nose" and kept.sum() < cfg.nose_min_frac * area_total)
        lost[r], lost_frac[r] = bool(is_lost), lf
        labels[kept] = IGNORE if is_lost else REGION_ID[r]
        labels[m & occl] = IGNORE
    return RegionMaps(labels=labels, lost=lost, lost_frac=lost_frac)


_PART_LABELS = {"eyes": EYES, "nose": NOSE, "mouth": MOUTH}
EYES_DIL_FRAC = 0.03  # nới vùng eyes theo khoảng cách hai mắt (dùng chung cho build_regions và geo_iou)


def _eyes_dil(eye_dist: float) -> int:
    return max(1, int(round(EYES_DIL_FRAC * eye_dist)))


def geo_iou(parse_a: np.ndarray, parse_b: np.ndarray, region: str, eye_dist: float = EYE_DIST_336) -> float:
    """Độ khớp hình học giữa hai mặt đã căn template (lọc (1), nhật ký 10/11): IoU mask bộ phận cho
    eyes/nose/mouth, IoU hull mặt cho skin/boundary. Eyes đo trên mask đã nới như định nghĩa vùng eyes
    (lông mày/mắt mỏng: lệch vài px đã làm IoU thô sụt mạnh). Cả hai rỗng → 0."""
    if region in _PART_LABELS:
        a, b = _isin(parse_a, _PART_LABELS[region]), _isin(parse_b, _PART_LABELS[region])
        if region == "eyes":
            a, b = _dil(a, _eyes_dil(eye_dist)), _dil(b, _eyes_dil(eye_dist))
    else:
        a, b = face_hull(parse_a), face_hull(parse_b)
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def region_mask(labels: np.ndarray, region: str) -> np.ndarray:
    return labels == REGION_ID[region]


def contour_out_frac(parse_fake: np.ndarray, labels: np.ndarray) -> float:
    hf = face_hull(parse_fake)
    if not hf.any():
        return 1.0
    contour = hf & ~_ero(hf, 1)
    band = labels == REGION_ID["boundary"]
    return float((contour & ~band).sum()) / float(contour.sum())
