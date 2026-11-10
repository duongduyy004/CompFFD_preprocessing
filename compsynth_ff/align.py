"""Detect mặt trên frame REAL, căn similarity 5 điểm về template 336×336, áp cùng ma trận cho mọi src.

Trạng thái: chưa chạy thử trên FF++. Hệ số margin 1.6 của template cần kiểm bằng overlay ở `smoke`.
"""
from __future__ import annotations

from typing import NamedTuple, Protocol

import cv2
import numpy as np

ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)
TEMPLATE_336 = (ARCFACE_112 - 56.0) * (336 / 112) / 1.6 + 168.0
EYE_DIST_336 = float(np.linalg.norm(TEMPLATE_336[1] - TEMPLATE_336[0]))


class FaceDet(NamedTuple):
    box: np.ndarray  # (4,) x1, y1, x2, y2
    score: float
    kps: np.ndarray  # (5,2): mắt trái, mắt phải, mũi, khóe miệng trái, khóe miệng phải


class FaceDetector(Protocol):
    def detect(self, img_bgr: np.ndarray) -> list: ...


def _area(d: FaceDet) -> float:
    x1, y1, x2, y2 = d.box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def choose_primary(dets: list, cfg) -> tuple:
    if not dets:
        return None, "no_face"
    ds = sorted(dets, key=_area, reverse=True)
    main = ds[0]
    if len(ds) > 1 and _area(ds[1]) > cfg.second_face_ratio * _area(main):
        return None, "second_face"
    x1, y1, x2, y2 = main.box
    if min(x2 - x1, y2 - y1) < cfg.min_face_px:
        return None, "small_face"
    return main, "ok"


def estimate_yaw_deg(kps: np.ndarray) -> float:
    el, er, nose = kps[0], kps[1], kps[2]
    half = abs(er[0] - el[0]) / 2.0
    if half < 1e-6:
        return 90.0
    r = (nose[0] - (el[0] + er[0]) / 2.0) / half
    return float(np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))))


def similarity_to_template(kps: np.ndarray) -> np.ndarray:
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), TEMPLATE_336.astype(np.float32),
                                       method=cv2.LMEDS)
    if M is None:
        raise ValueError("Không ước lượng được phép similarity từ 5 điểm")
    return M


def warp(img: np.ndarray, M: np.ndarray, size: int = 336) -> np.ndarray:
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_valid(frame_hw: tuple, M: np.ndarray, size: int = 336) -> np.ndarray:
    ones = np.ones(frame_hw[:2], np.uint8)
    v = cv2.warpAffine(ones, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=0)
    return v.astype(bool)


class RetinaFaceDetector:
    """RetinaFace (facexlib). Chỉ chạy trên máy có torch/facexlib."""

    def __init__(self, device: str = "cuda", score_thr: float = 0.9):
        import warnings

        from facexlib.detection import init_detection_model  # noqa: import muộn

        # facexlib gọi torchvision resnet50(pretrained=False) — tương đương weights=None, trọng số nạp ngay sau
        # từ checkpoint của facexlib, nên hai cảnh báo deprecated này vô hại; chỉ chặn đúng chúng, lúc khởi tạo.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"The parameter 'pretrained' is deprecated", category=UserWarning)
            warnings.filterwarnings("ignore", message=r"Arguments other than a weight enum", category=UserWarning)
            self.model = init_detection_model("retinaface_resnet50", half=False, device=device)
        self.score_thr = score_thr

    def detect(self, img_bgr: np.ndarray) -> list:
        import torch

        with torch.no_grad():
            bboxes = self.model.detect_faces(img_bgr, self.score_thr)
        out = []
        for b in bboxes:
            b = np.asarray(b, np.float64)
            out.append(FaceDet(box=b[:4], score=float(b[4]), kps=b[5:15].reshape(5, 2)))
        return out
