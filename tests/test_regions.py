import itertools

import numpy as np

from conftest import draw_label_face
from compsynth_ff.align import EYE_DIST_336
from compsynth_ff.config import Config
from compsynth_ff.regions import (IGNORE, REGIONS, background_mask, build_regions, contour_out_frac, face_hull,
                                  region_mask)

CFG = Config(data_root=".", out_root=".", splits_dir=".")


def test_regions_disjoint_and_no_outer_skin():
    real = draw_label_face()
    rm = build_regions(real, real, EYE_DIST_336, 0.15, CFG)
    hull = face_hull(real)
    assert not (region_mask(rm.labels, "skin") & ~hull).any()
    for a, b in itertools.combinations(REGIONS, 2):
        assert not (region_mask(rm.labels, a) & region_mask(rm.labels, b)).any()
    for r in REGIONS:
        assert region_mask(rm.labels, r).any() and not rm.lost[r]


def test_boundary_grows_with_c():
    real = draw_label_face()
    areas = [region_mask(build_regions(real, real, EYE_DIST_336, c, CFG).labels, "boundary").sum()
             for c in (0.10, 0.15, 0.20)]
    assert areas[0] < areas[1] < areas[2]


def test_mouth_union_includes_fake_only_pixels():
    real, fake = draw_label_face(mouth_h=10), draw_label_face(mouth_h=24)
    a = region_mask(build_regions(real, fake, EYE_DIST_336, 0.15, CFG).labels, "mouth").sum()
    b = region_mask(build_regions(real, real, EYE_DIST_336, 0.15, CFG).labels, "mouth").sum()
    assert a > b


def test_occlusion_over_half_marks_lost():
    real = draw_label_face(glasses=True)
    rm = build_regions(real, real, EYE_DIST_336, 0.15, CFG)
    assert rm.lost["eyes"] and not region_mask(rm.labels, "eyes").any()
    assert rm.lost_frac["eyes"] > 0.5 and (rm.labels == IGNORE).any()


def test_contour_out_frac():
    real, big = draw_label_face(), draw_label_face(scale=1.25)
    labels = build_regions(real, real, EYE_DIST_336, 0.15, CFG).labels
    assert contour_out_frac(real, labels) < 0.05 and contour_out_frac(big, labels) > 0.5


def test_background_mask_excludes_face_and_invalid():
    real = draw_label_face()
    hull = face_hull(real)
    valid = np.ones_like(hull)
    valid[:, :20] = False
    bg = background_mask(hull, valid, CFG)
    assert not (bg & hull).any() and not bg[:, :20].any() and bg.sum() > 1000


def test_geo_iou_parts_and_hull():
    import pytest

    from compsynth_ff.regions import geo_iou

    real = draw_label_face()
    for r in REGIONS:
        assert geo_iou(real, real, r) == pytest.approx(1.0)
    open_mouth = draw_label_face(mouth_h=40)
    assert geo_iou(real, open_mouth, "mouth") < 0.6
    assert geo_iou(real, open_mouth, "eyes") == pytest.approx(1.0)
    shifted = np.roll(real, 12, axis=1)  # cả mặt lệch 12 px
    assert geo_iou(real, shifted, "eyes") < 0.5 and geo_iou(real, shifted, "nose") < 0.7  # dưới ngưỡng lọc 0.5
    small = draw_label_face(scale=0.7)
    assert geo_iou(real, small, "skin") < 0.75 and geo_iou(real, small, "skin") == geo_iou(real, small, "boundary")
    assert geo_iou(np.zeros_like(real), np.zeros_like(real), "nose") == 0.0


def test_geo_iou_eyes_tolerates_small_shift_like_region_definition():
    from compsynth_ff.regions import geo_iou

    real = draw_label_face()
    down3 = np.roll(real, 3, axis=0)  # lệch 3 px: lông mày mỏng (cao ~7 px) gần như không còn trùng nếu không nới
    assert geo_iou(real, down3, "eyes") >= 0.5
