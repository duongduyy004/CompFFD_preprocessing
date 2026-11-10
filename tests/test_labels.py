import numpy as np

from compsynth_ff.config import Config
from compsynth_ff import labels as L
from compsynth_ff.labels import region_labels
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
    out = region_labels(lab, M, ("mouth",), "NT", CFG)
    assert out["mouth"] == "NT" and out["skin"] == "ignore" and out["eyes"] == "pristine"
    assert out["nose"] == "ignore"  # vùng không còn pixel → ignore
    M[20:26] = 0.0
    M[20:21] = 0.5  # 1/40 = 2.5% ≤ 5%
    assert region_labels(lab, M, ("mouth",), "NT", CFG)["skin"] == "pristine"


def test_real_labels_all_pristine_except_lost():
    out = region_labels(_labels(), np.zeros((100, 100), np.float32), (), "pristine", CFG)
    assert out["skin"] == "pristine" and out["nose"] == "ignore"


def test_region_labels_multi():
    lab = _labels()
    M = np.zeros((100, 100), np.float32)
    M[0:20] = 1.0
    M[60:70] = 1.0
    out = region_labels(lab, M, ("eyes", "mouth"), "DF", CFG)
    assert out["eyes"] == "DF" and out["mouth"] == "DF" and out["skin"] == "pristine" and out["nose"] == "ignore"


def test_no_two_tier_text():
    assert not hasattr(L, "template_text") and not hasattr(L, "MECHANISM")
    assert L.TEXT_REAL == {"sentence": "Real."} and L.TEXT_FAKE == {"sentence": "Fake."}
    assert "a0ff" not in L.L1_CODE and "xid" not in L.L1_CODE and L.L1_CODE["DF"] == 2
