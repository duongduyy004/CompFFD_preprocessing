import numpy as np

from compsynth_ff.align import (EYE_DIST_336, TEMPLATE_336, FaceDet, choose_primary, estimate_yaw_deg,
                                similarity_to_template, warp, warp_valid)
from compsynth_ff.config import Config

CFG = Config(data_root=".", out_root=".", splits_dir=".")


def _apply(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


def _det(size, x=100.0, y=100.0):
    box = np.array([x, y, x + size, y + size], float)
    return FaceDet(box=box, score=0.99, kps=np.zeros((5, 2)))


def test_template_shape_and_eye_dist():
    assert TEMPLATE_336.shape == (5, 2)
    assert abs(EYE_DIST_336 - np.linalg.norm(TEMPLATE_336[1] - TEMPLATE_336[0])) < 1e-6
    assert TEMPLATE_336[:, 1].min() > 100  # chừa trán phía trên


def test_similarity_recovers_template():
    th = np.deg2rad(12)
    s = 1.4
    A = np.array([[s * np.cos(th), -s * np.sin(th), 40.0], [s * np.sin(th), s * np.cos(th), -25.0]])
    kps = _apply(A, TEMPLATE_336)
    M = similarity_to_template(kps)
    assert np.allclose(_apply(M, kps), TEMPLATE_336, atol=0.5)


def test_same_M_aligns_all_sources():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    M = similarity_to_template(TEMPLATE_336 * 1.3 + 50)
    a, b = warp(img, M), warp(img.copy(), M)
    assert a.shape == (336, 336, 3) and (a == b).all()


def test_warp_valid_marks_outside():
    M = np.array([[1.0, 0, -300.0], [0, 1.0, 0]])  # dịch ra ngoài frame 100×100
    v = warp_valid((100, 100), M)
    assert v.dtype == bool and v.shape == (336, 336) and not v.any()
    assert warp_valid((400, 400), np.array([[1.0, 0, 0], [0, 1.0, 0]])).all()


def test_yaw_sign_and_zero():
    assert abs(estimate_yaw_deg(TEMPLATE_336)) < 2
    k = TEMPLATE_336.copy()
    k[2, 0] += 0.4 * (k[1, 0] - k[0, 0]) / 2
    assert 15 < estimate_yaw_deg(k) < 35
    k2 = TEMPLATE_336.copy()
    k2[2, 0] -= 0.4 * (k2[1, 0] - k2[0, 0]) / 2
    assert estimate_yaw_deg(k2) < -15


def test_choose_primary_rules():
    big = _det(200)
    assert choose_primary([], CFG)[1] == "no_face"
    assert choose_primary([big, _det(120, 400)], CFG)[1] == "second_face"  # 0.36 > 0.25
    d, why = choose_primary([_det(80, 400), big], CFG)
    assert why == "ok" and d is big  # 0.16 ≤ 0.25, chọn mặt lớn nhất
    assert choose_primary([_det(60)], CFG)[1] == "small_face"


def test_retinaface_init_silences_torchvision_pretrained_warning(monkeypatch):
    import sys
    import types
    import warnings

    from compsynth_ff.align import RetinaFaceDetector

    def fake_init(*a, **kw):  # mô phỏng facexlib gọi resnet50(pretrained=False)
        warnings.warn("The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, "
                      "please use 'weights' instead.", UserWarning)
        warnings.warn("Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may "
                      "be removed in the future.", UserWarning)
        warnings.warn("cảnh báo khác vẫn phải hiện", UserWarning)
        return object()

    pkg = types.ModuleType("facexlib")
    det = types.ModuleType("facexlib.detection")
    det.init_detection_model = fake_init
    monkeypatch.setitem(sys.modules, "facexlib", pkg)
    monkeypatch.setitem(sys.modules, "facexlib.detection", det)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        RetinaFaceDetector(device="cpu")
    assert [str(x.message) for x in w] == ["cảnh báo khác vẫn phải hiện"]
