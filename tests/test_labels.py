import numpy as np

from compsynth_ff.config import Config
from compsynth_ff.labels import MECHANISM, region_labels, template_text
from compsynth_ff.regions import IGNORE, REGION_ID

CFG = Config(data_root=".", out_root=".", splits_dir=".")


def _labels():
    lab = np.zeros((100, 100), np.uint8)
    lab[0:20] = REGION_ID["mouth"]
    lab[20:60] = REGION_ID["skin"]
    lab[60:70] = REGION_ID["eyes"]
    lab[70:80] = IGNORE  # vùng nose bị mất → không còn pixel nose
    return lab


def test_region_labels_spill_rule():
    lab = _labels()
    M = np.zeros((100, 100), np.float32)
    M[0:20] = 1.0
    M[20:26] = 0.5  # 6/40 hàng skin = 15% > 5%
    out = region_labels(lab, M, "mouth", "NT", CFG)
    assert out["mouth"] == "NT" and out["skin"] == "ignore" and out["eyes"] == "pristine"
    assert out["nose"] == "ignore"  # vùng không còn pixel → ignore
    M[20:26] = 0.0
    M[20:21] = 0.5  # 1/40 = 2.5% ≤ 5%
    assert region_labels(lab, M, "mouth", "NT", CFG)["skin"] == "pristine"


def test_real_labels_all_pristine_except_lost():
    out = region_labels(_labels(), np.zeros((100, 100), np.float32), None, "pristine", CFG)
    assert out["skin"] == "pristine" and out["nose"] == "ignore"


def test_texts():
    assert MECHANISM == {"DF": "swap", "FS": "swap", "FSh": "swap", "F2F": "reenact", "NT": "reenact"}
    t = template_text("eyes", "DF", ["nose"])
    assert t["sentence"] == "Fake. The eyes come from a different identity."
    assert t["method"] == "DF" and t["mechanism"] == "swap" and t["negatives"] == ["The nose appears unaltered."]
    assert template_text("mouth", "NT", [])["sentence"] == "Fake. The mouth was re-enacted."
    assert template_text("eyes", "F2F", [])["sentence"] == "Fake. The eyes were re-enacted."
    assert template_text("skin", "FS", [])["sentence"] == "Fake. The facial skin comes from a different identity."
    r = template_text(None, None, ["eyes", "boundary"])
    assert r["sentence"] == "Real. No facial region shows signs of manipulation."
    assert r["negatives"] == ["The eyes appear unaltered.", "The face boundary appears unaltered."]
