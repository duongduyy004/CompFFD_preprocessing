"""Overlay kiểm tay: mỗi vùng một màu, có tên vùng; IGNORE màu xám.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import cv2
import numpy as np

from .regions import IGNORE, REGION_ID

COLORS = {"eyes": (255, 80, 80), "nose": (80, 220, 80), "mouth": (60, 60, 255), "skin": (0, 200, 255),
          "boundary": (255, 0, 255)}


def draw_regions(img_bgr: np.ndarray, labels: np.ndarray, dm: np.ndarray | None = None) -> np.ndarray:
    out = img_bgr.astype(np.float32).copy()
    for r, rid in REGION_ID.items():
        m = labels == rid
        if m.any():
            out[m] = 0.55 * out[m] + 0.45 * np.array(COLORS[r], np.float32)
    g = labels == IGNORE
    out[g] = 0.5 * out[g] + 0.5 * 128
    out = np.clip(out, 0, 255).astype(np.uint8)
    for r, rid in REGION_ID.items():
        ys, xs = np.nonzero(labels == rid)
        if len(xs):
            cv2.putText(out, r, (int(xs.mean()) - 12, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1, cv2.LINE_AA)
    if dm is not None and dm.any():
        cnts, _ = cv2.findContours(dm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 1)
    return out
