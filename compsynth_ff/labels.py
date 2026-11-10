"""Nhãn từng vùng (L1) cho ảnh real/ghép. Text chỉ còn câu chung (spec augmentation 11/11 §4.3).

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import numpy as np

from .regions import REGION_ID, REGIONS

L1_CODE = {"pristine": 0, "DF": 2, "F2F": 3, "FS": 4, "NT": 5, "FSh": 6, "ignore": -100}  # giữ số cũ
TEXT_REAL = {"sentence": "Real."}
TEXT_FAKE = {"sentence": "Fake."}


def region_labels(labels_map: np.ndarray, M: np.ndarray, target_regions: tuple, target_label: str,
                  cfg) -> dict:
    """Vùng trong target_regions mang target_label; vùng khác bị M tràn > ignore_spill_frac → ignore;
    vùng không còn pixel → ignore; còn lại pristine. target_regions=() cho ảnh real."""
    out = {}
    for r in REGIONS:
        mask = labels_map == REGION_ID[r]
        if not mask.any():
            out[r] = "ignore"
        elif r in target_regions:
            out[r] = target_label
        elif float((M[mask] > 0.1).mean()) > cfg.ignore_spill_frac:
            out[r] = "ignore"
        else:
            out[r] = "pristine"
    return out
