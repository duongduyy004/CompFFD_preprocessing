"""Tiện ích dùng chung: seed tất định theo item và nén JPEG.

Trạng thái: chưa chạy thử trên FF++.
Phép dán của ffpp_aug nằm ở `aug_blend.py` (mask mềm kiểu SBI). Các hàm ghép cũ (feather, composite, selfblend)
đã bỏ cùng lệnh render (12/11).
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np


def jpeg_bytes(img: np.ndarray, q: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        raise IOError("Không mã hóa được JPEG")
    return buf.tobytes()


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg_bytes(img, q), np.uint8), cv2.IMREAD_COLOR)


def item_seed(*parts: str) -> int:
    return int(hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:8], 16)
