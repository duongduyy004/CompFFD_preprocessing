"""Mặt tổng hợp vẽ bằng hình học — MINH HỌA, CHỈ ĐỂ CHẠY THỬ PIPELINE (máy chưa có FF++).

Sinh ảnh 336×336, 81 landmark theo bố cục dlib-81 và parse map 19 lớp theo quy ước BiSeNet, rồi đi qua
đúng hàm P1 build_record (gộp vùng + QC) như dữ liệu thật. Không dùng cho bất kỳ kết luận nào.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .p1_face import FaceRecord, build_record

P = C.PARSING_CLASSES


def _ellipse_pts(c, rx, ry, n, t0=0.0, t1=2 * np.pi, endpoint=False):
    t = np.linspace(t0, t1, n, endpoint=endpoint)
    return np.stack([c[0] + rx * np.cos(t), c[1] + ry * np.sin(t)], 1)


def synthetic_landmarks(rng, S=C.IMG_SIZE):
    cx, cy = S / 2 + rng.uniform(-6, 6), S / 2 + 12 + rng.uniform(-6, 6)
    a, b = 92 + rng.uniform(-6, 6), 118 + rng.uniform(-6, 6)
    lm = np.zeros((81, 2), np.float32)
    th = np.pi - np.arange(17) * np.pi / 16                         # hàm: trái → cằm → phải
    lm[0:17] = np.stack([cx + a * np.cos(th), cy + b * np.sin(th)], 1)
    th = np.pi - (np.arange(13) + 1) * np.pi / 14                   # trán
    lm[68:81] = np.stack([cx + a * np.cos(th), cy - b * 0.95 * np.sin(th)], 1)
    ey = cy - 28 + rng.uniform(-3, 3)
    for k, ex in enumerate((cx - 36, cx + 36)):
        bx = np.linspace(ex - 20, ex + 20, 5)
        lm[17 + 5 * k:22 + 5 * k] = np.stack([bx, ey - 20 - 5 * np.cos((bx - ex) / 20 * np.pi / 2)], 1)
        lm[36 + 6 * k:42 + 6 * k] = _ellipse_pts((ex, ey), 14, 6, 6, np.pi, 3 * np.pi)
    lm[27:31] = np.stack([np.full(4, cx), np.linspace(cy - 30, cy + 8, 4)], 1)
    lm[31:36] = np.stack([np.linspace(cx - 16, cx + 16, 5), np.full(5, cy + 16)], 1)
    my = cy + 52 + rng.uniform(-3, 3)
    lm[48:60] = _ellipse_pts((cx, my), 28, 12, 12, np.pi, 3 * np.pi)
    lm[60:68] = _ellipse_pts((cx, my), 18, 4, 8, np.pi, 3 * np.pi)
    return lm, (cx, cy, a, b)


def synthetic_face(seed: int, frame_id: str | None = None, subset: str = "test") -> FaceRecord:
    rng = np.random.default_rng(seed)
    S = C.IMG_SIZE
    lm, (cx, cy, a, b) = synthetic_landmarks(rng, S)
    parse = np.zeros((S, S), np.uint8)
    yy, xx = np.mgrid[0:S, 0:S]
    face = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1
    parse[(yy > cy + b * 0.6) & (np.abs(xx - cx) < a * 0.55)] = P["neck"]
    parse[(yy < cy - b * 0.3) & ~face & (((xx - cx) / (a * 1.15)) ** 2 + ((yy - cy + 10) / (b * 1.1)) ** 2 <= 1)] = P["hair"]
    parse[face] = P["skin"]
    ip = lambda pts: np.round(pts).astype(np.int32)
    cv2.polylines(parse, [ip(lm[17:22])], False, P["r_brow"], 6)
    cv2.polylines(parse, [ip(lm[22:27])], False, P["l_brow"], 6)
    cv2.fillPoly(parse, [ip(lm[36:42])], P["r_eye"])
    cv2.fillPoly(parse, [ip(lm[42:48])], P["l_eye"])
    nose_poly = np.concatenate([lm[27:28] + (-9, 0), lm[31:36] + (0, 3), lm[27:28] + (9, 0)])
    cv2.fillPoly(parse, [ip(nose_poly)], P["nose"])
    lip = np.zeros((S, S), np.uint8)
    cv2.fillPoly(lip, [ip(lm[48:60])], 1)
    inner = np.zeros((S, S), np.uint8)
    cv2.fillPoly(inner, [ip(lm[60:68])], 1)
    my = lm[48:60, 1].mean()
    parse[(lip > 0) & (inner == 0) & (yy < my)] = P["u_lip"]
    parse[(lip > 0) & (inner == 0) & (yy >= my)] = P["l_lip"]
    parse[inner > 0] = P["mouth"]

    # ảnh: nền + da có texture tần số cao để A3/A4 có dấu vết đo được
    base = {P["background"]: (90, 110, 130), P["skin"]: (205, 160, 135), P["hair"]: (50, 35, 25),
            P["neck"]: (195, 150, 128), P["l_brow"]: (70, 50, 40), P["r_brow"]: (70, 50, 40),
            P["l_eye"]: (240, 240, 235), P["r_eye"]: (240, 240, 235), P["nose"]: (200, 150, 125),
            P["u_lip"]: (170, 85, 85), P["l_lip"]: (175, 90, 90), P["mouth"]: (90, 30, 35)}
    img = np.zeros((S, S, 3), np.float32)
    for k, col in base.items():
        img[parse == k] = col
    img += rng.normal(0, 1, 3) * 8
    shade = 1.0 - 0.25 * (((xx - cx) / a) ** 2)[..., None]
    img *= np.clip(shade, 0.6, 1.0)
    img += cv2.GaussianBlur(rng.normal(0, 14, (S, S, 3)).astype(np.float32), (0, 0), 0.8)
    for k in range(2):                                       # đồng tử
        c = lm[36 + 6 * k:42 + 6 * k].mean(0)
        cv2.circle(img, (int(c[0]), int(c[1])), 4, (40, 30, 25), -1)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = np.clip(img, 0, 255).astype(np.uint8)
    fid = frame_id or f"syn_{seed:05d}_f000"
    meta = {"dataset": "SYNTHETIC-MINH-HOA", "video": f"syn{seed:05d}", "frame": 0,
            "identity": f"syn{seed:05d}", "subset": subset}
    return build_record(fid, img, lm, parse, meta)
