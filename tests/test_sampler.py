"""Bộ bốc mask hướng B (spec 11/11 §2). Dữ liệu bảng và ảnh nhãn ở đây là MINH HỌA."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chisquare

from conftest import draw_label_face
from compsynth_ff.align import EYE_DIST_336
from compsynth_ff.config import Config
from compsynth_ff.diff import dm_mask, o_r
from compsynth_ff.regions import build_regions, region_mask
from compsynth_ff.sampler import SAMPLE_REGIONS, CellIndex, Plan, build_m0, sample_plan

CFG = Config(data_root=".", out_root=".", splits_dir=".")
THR = int(np.ceil(0.01 * 336 * 336))  # 1129 px


def _rows(tid="000", f=0, m="DF", **over):
    base = {"eyes": (0.6, 3000), "nose": (0.8, 2500), "mouth": (0.9, 2000), "skin": (0.3, 20000),
            "boundary": (0.5, 5000)}
    rows = []
    for r, (orv, area) in base.items():
        d = dict(tid=tid, subset="train", frame_idx=f, method=m, region=r, o_r=orv, area_px=area, lost=False,
                 geo_iou=0.9)
        d.update(over.get(r, {}))
        rows.append(d)
    return rows


def _index(rows):
    return CellIndex.from_cells(pd.DataFrame(rows), CFG)


def test_areas_filters_lost_geo_and_zero():
    idx = _index(_rows(eyes={"lost": True}, nose={"geo_iou": 0.4}, mouth={"o_r": 0.0}))
    a = idx.areas("000", 0, "DF")
    assert set(a) == {"skin"} and a["skin"] == 6000
    assert "boundary" not in _index(_rows()).areas("000", 0, "DF")


def test_plan_none_when_total_area_too_small():
    rows = _rows(eyes={"o_r": 0.01}, nose={"o_r": 0.01}, mouth={"o_r": 0.01}, skin={"o_r": 0.01})
    assert sample_plan(_index(rows), "000", 0, ["DF"], np.random.default_rng(0), CFG) is None


def test_plan_none_for_missing_row():
    idx = _index(_rows())
    assert sample_plan(idx, "000", 0, ["F2F"], np.random.default_rng(0), CFG) is None
    assert sample_plan(idx, "999", 3, ["DF"], np.random.default_rng(0), CFG) is None
    assert sample_plan(idx, "000", 0, [], np.random.default_rng(0), CFG) is None


def test_plan_area_threshold_and_subset():
    rows = _rows(eyes={"o_r": 0.2}, nose={"o_r": 0.2}, mouth={"o_r": 0.2})  # 600, 500, 400 px: một mình không đủ
    idx = _index(rows)
    elig = idx.areas("000", 0, "DF")
    import dataclasses

    cfg0 = dataclasses.replace(CFG, p_full_face=0.0)  # nhánh k ∈ k_choices; nhánh cả mặt có test riêng
    for s in range(200):
        p = sample_plan(idx, "000", 0, ["DF"], np.random.default_rng(s), cfg0)
        assert isinstance(p, Plan) and p.method == "DF"
        assert p.area >= THR and p.area == sum(elig[r] for r in p.regions)
        assert set(p.regions) <= set(elig) and 1 <= len(p.regions) <= 3
        assert list(p.regions) == [r for r in SAMPLE_REGIONS if r in p.regions]


def test_plan_method_fixed_and_uniform():
    ms = ["DF", "F2F", "FS", "NT", "FSh"]
    idx = _index([r for m in ms for r in _rows(m=m)])
    assert all(sample_plan(idx, "000", 0, ms, np.random.default_rng(s), CFG, method="NT").method == "NT"
               for s in range(20))
    got = [sample_plan(idx, "000", 0, ms, np.random.default_rng(s), CFG).method for s in range(5000)]
    assert chisquare([got.count(m) for m in ms]).pvalue > 0.01


def test_plan_deterministic():
    idx = _index(_rows())
    a = sample_plan(idx, "000", 0, ["DF"], np.random.default_rng(7), CFG)
    b = sample_plan(idx, "000", 0, ["DF"], np.random.default_rng(7), CFG)
    assert a == b


def test_build_m0_equals_union_and_dm_and_area():
    pr, pf = draw_label_face(), draw_label_face(mouth_h=20)
    de = np.zeros((336, 336), np.uint8)
    de[100:260, 110:230] = 80  # vùng khác biệt MINH HỌA, ΔE = 20 > τ = 5
    tau, c = 5.0, 0.20
    labels = build_regions(pr, pf, EYE_DIST_336, c, CFG).labels
    dm = dm_mask(de, tau, CFG.de_scale)
    regs = ("eyes", "mouth", "skin")
    m0 = build_m0(pr, pf, de, regs, tau, c, CFG)
    union = np.zeros_like(dm)
    for r in regs:
        union |= region_mask(labels, r)
    assert m0.dtype == bool and (m0 == (union & dm)).all()
    table = sum(round(o_r(region_mask(labels, r), dm) * int(region_mask(labels, r).sum())) for r in regs)
    assert int(m0.sum()) == table


def _rows_big():  # mỗi vùng một mình đã vượt ngưỡng 1% (MINH HỌA)
    return _rows(eyes={"o_r": 0.6, "area_px": 3000}, nose={"o_r": 0.8, "area_px": 2500},
                 mouth={"o_r": 0.9, "area_px": 2000}, skin={"o_r": 0.3, "area_px": 20000})


def test_full_face_prob():
    idx = _index(_rows_big())
    n4 = sum(len(sample_plan(idx, "000", 0, ["DF"], np.random.default_rng(s), CFG).regions) == 4 for s in range(5000))
    assert abs(n4 / 5000 - 0.2) < 0.03


def test_full_face_uses_all_eligible():
    import dataclasses

    idx = _index(_rows(eyes={"lost": True}, nose={"lost": True}))
    cfg = dataclasses.replace(CFG, p_full_face=1.0)
    p = sample_plan(idx, "000", 0, ["DF"], np.random.default_rng(0), cfg)
    assert p.regions == ("mouth", "skin")


def test_erode_shrinks_within_mask():
    from compsynth_ff.sampler import erode_mask
    import dataclasses

    m0 = np.zeros((336, 336), bool)
    m0[100:220, 100:220] = True
    cfg = dataclasses.replace(CFG, erode_p=1.0)
    out, er = erode_mask(m0, np.random.default_rng(0), cfg)
    assert er and out.sum() < m0.sum() and not (out & ~m0).any()


def test_erode_respects_area():
    from compsynth_ff.sampler import erode_mask
    import dataclasses

    m0 = np.zeros((336, 336), bool)
    m0[0:34, 0:34] = True  # 1156 px, sát ngưỡng 1129
    out, er = erode_mask(m0, np.random.default_rng(0), dataclasses.replace(CFG, erode_p=1.0))
    assert not er and (out == m0).all()


def test_erode_prob():
    from compsynth_ff.sampler import erode_mask

    m0 = np.zeros((336, 336), bool)
    m0[60:280, 60:280] = True
    hits = sum(erode_mask(m0, np.random.default_rng(s), CFG)[1] for s in range(3000))
    assert abs(hits / 3000 - 0.3) < 0.03
