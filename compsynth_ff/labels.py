"""Nhãn L0–L3 và câu text template hai tầng (D4): câu chính nêu (vùng, cơ chế); trường riêng nêu method.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import numpy as np

from .regions import REGION_ID, REGIONS

MECHANISM = {"DF": "swap", "FS": "swap", "FSh": "swap", "F2F": "reenact", "NT": "reenact"}
L1_CODE = {"pristine": 0, "a0ff": 1, "DF": 2, "F2F": 3, "FS": 4, "NT": 5, "FSh": 6, "xid": 7, "ignore": -100}
REGION_NAME = {"eyes": "the eyes", "nose": "the nose", "mouth": "the mouth", "skin": "the facial skin",
               "boundary": "the face boundary"}
PLURAL = {"eyes"}
REAL_SENTENCE = "Real. No facial region shows signs of manipulation."
# Đối chứng XID (nhật ký 10/11): bộ phận lấy từ người real khác; chỉ dùng khi đánh giá, không train.
XID_SENTENCE = "Control. {name} {verb} from another real person; no generator was used."


def region_labels(labels_map: np.ndarray, M: np.ndarray, target_region: str | None, target_label: str,
                  cfg) -> dict:
    out = {}
    for r in REGIONS:
        mask = labels_map == REGION_ID[r]
        if not mask.any():
            out[r] = "ignore"
        elif r == target_region:
            out[r] = target_label
        elif float((M[mask] > 0.1).mean()) > cfg.ignore_spill_frac:
            out[r] = "ignore"
        else:
            out[r] = "pristine"
    return out


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def template_text(target_region: str | None, method: str | None, pristine_regions: list) -> dict:
    negs = [f"{_cap(REGION_NAME[r])} {'appear' if r in PLURAL else 'appears'} unaltered." for r in pristine_regions]
    if target_region is None or method is None:
        return {"sentence": REAL_SENTENCE, "negatives": negs, "method": None, "mechanism": None}
    mech = MECHANISM[method]
    name = _cap(REGION_NAME[target_region])
    pl = target_region in PLURAL
    if mech == "swap":
        s = f"Fake. {name} {'come' if pl else 'comes'} from a different identity."
    else:
        s = f"Fake. {name} {'were' if pl else 'was'} re-enacted."
    return {"sentence": s, "negatives": negs, "method": method, "mechanism": mech}
