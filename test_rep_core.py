"""Test cho rep_core.py (vùng, ΔE, mask, sampler cân bằng, ngưỡng val, build_aug_target). Không cần torch."""
import dataclasses
import itertools
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

import common as C
import rep_core as R
from _synth import (FAKE_METHODS, PARAMS_SYNTH, FakeDet, FakeParser, fd, geo_of, make_cfg, parse_map,
                    static_frame, target_from, write_mouth_video, write_rect, write_wh)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture
def parse_synth():
    return parse_map()


# ---------------- vùng, ΔE, nền, lệch pha ----------------


def test_frame_and_pair_lagged():
    assert not R.frame_lagged(np.array([1.0, 1.0, 1.1, 1.2, 1.1, 1.0, 1.0]), 0.5)
    assert R.frame_lagged(np.array([3.0, 0.4, 3.0, 3.0, 3.0, 3.0, 3.0]), 0.5)
    assert R.pair_lagged([True, True, False], 0.5)
    assert not R.pair_lagged([True, False], 0.5) and not R.pair_lagged([], 0.5)


def test_geo_iou_and_hull_cache(parse_synth):
    assert R.geo_iou(parse_synth, parse_synth, "nose", 60.0) == 1.0
    h = R.face_hull(parse_synth)
    assert R.geo_iou(parse_synth, parse_synth, "skin", 60.0, (h, h)) == R.geo_iou(parse_synth, parse_synth, "skin", 60.0)


def test_odd_scaled_and_scale_px(cfg):
    assert R.odd_scaled(25, 2.0) == 51 and R.odd_scaled(5, 0.3) == 3
    assert R.odd_scaled(5, 1.0) == 5 and R.odd_scaled(19, 1.0) == 19
    assert R.scale_px(66.07, cfg) == pytest.approx(1.0)


def test_delta_e_and_lab_cache():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (32, 40, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (32, 40, 3), dtype=np.uint8)
    de = R.delta_e(a, a, 1.0)
    assert de.dtype == np.float32 and de.shape == (32, 40) and not de.any()
    d = R.lab_of(a, 1.0) - R.lab_of(b, 1.0)
    assert np.allclose(R.de_lab(R.lab_of(a, 1.0), R.lab_of(b, 1.0)), np.sqrt((d * d).sum(axis=2)), atol=1e-5)


def test_dm_mask_float_threshold_and_blob():
    de = np.zeros((60, 60), np.float32)
    de[10:30, 10:30] = 5.0
    de[45:47, 45:47] = 5.0
    m = R.dm_mask(de, 2.0, 1.0)
    assert m[20, 20] and not m[45, 45]
    assert not R.dm_mask(de, 6.0, 1.0).any()


def test_build_regions_synth(parse_synth, cfg):
    rm = R.build_regions(parse_synth, parse_synth, 32.0, cfg)
    for r in ("eyes", "nose", "mouth", "skin"):
        assert not rm.lost[r] and (rm.labels == R.REGION_ID[r]).any(), r
    lab = R.region_labels(parse_synth, parse_synth, 32.0, cfg)
    assert np.array_equal(lab, rm.labels)  # parse giống nhau: geo_iou = 1, không vùng nào bị bỏ


def test_background_mask_and_ctx_box(parse_synth, cfg):
    hull = R.face_hull(parse_synth)
    bg = R.background_mask(hull, cfg)
    assert not (bg & hull).any() and bg[0, 0]
    assert R.ctx_box((40, 40, 60, 60), 100, 100, 2.0) == (30, 30, 70, 70)
    x0, y0, x1, y1 = R.ctx_box((0, 0, 40, 40), 100, 100, 2.0)
    assert (x0, y0) == (0, 0) and 40 < x1 <= 100 and y1 <= 100


# ---------------- mask và ghép ----------------


def disk(h, w, center, radius):
    yy, xx = np.ogrid[:h, :w]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def ellipse(h, w, center, axes):
    yy, xx = np.ogrid[:h, :w]
    return ((xx - center[1]) / axes[0]) ** 2 + ((yy - center[0]) / axes[1]) ** 2 <= 1


def test_soft_mask_keeps_blotchy_m0(cfg):
    region = disk(224, 224, (112, 112), 40)
    m0 = region & (np.random.default_rng(0).random((224, 224)) < 0.4)
    for seed in range(20):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        assert R.mask_frac_final(M, p["r"]) >= 0.5 * m0.mean()
        assert M.dtype == np.float32 and M.min() >= 0 and M.max() <= p["r"] + 1e-6 and p["r"] in cfg.blend_r


def test_soft_mask_empty_m0(cfg):
    z = np.zeros((64, 64), bool)
    assert R.soft_mask(z, z, np.random.default_rng(0), cfg, s=1.0)[0].max() == 0


def test_soft_mask_thin_region_and_two_blobs(cfg):
    region = ellipse(128, 128, (64, 64), (20, 6))
    m0 = region & (np.random.default_rng(0).random((128, 128)) < 0.4)
    cov = []
    for seed in range(30):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        cov.append(((M > 0.5 * p["r"]) & region).sum() / region.sum())
    assert min(cov) >= 0.3 and np.median(cov) >= 0.5
    a, b = ellipse(128, 128, (64, 44), (7.5, 4)), ellipse(128, 128, (64, 84), (7.5, 4))
    m0 = (a | b) & (np.random.default_rng(0).random((128, 128)) < 0.5)
    for seed in range(30):
        M, p = R.soft_mask(m0, a | b, np.random.default_rng(seed), cfg, s=1.0)
        assert ((M > 0.5 * p["r"]) & a).sum() / a.sum() >= 0.3 and ((M > 0.5 * p["r"]) & b).sum() / b.sum() >= 0.3


def test_soft_mask_drops_stray_pixels(cfg):
    region = disk(224, 224, (112, 112), 60)
    m0 = ellipse(224, 224, (112, 112), (20, 8)) & (np.random.default_rng(0).random((224, 224)) < 0.6)
    strays = [(57, 112), (167, 122)]
    for (y, x) in strays:
        m0[y, x] = True
    for seed in range(20):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        for (y, x) in strays:
            assert M[y - 7:y + 8, x - 7:x + 8].max() < 0.5 * p["r"]


def test_paste():
    img = np.random.default_rng(1).integers(0, 256, (50, 60, 3), np.uint8)
    M = np.random.default_rng(2).random((50, 60)).astype(np.float32)
    assert np.array_equal(R.paste(img, img, M), img)
    a, b = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 200, np.uint8)
    assert np.array_equal(R.paste(a, b, np.ones((8, 8), np.float32)), b)


def test_erode_mask_thr_too_large_returns_m0(cfg):
    cfg2 = dataclasses.replace(cfg, erode_p=1.0)
    m0 = disk(100, 100, (50, 50), 30)
    out, k = R.erode_mask(m0, np.random.default_rng(0), cfg2, 1.0, thr_px=int(m0.sum()))
    assert k == 0 and np.array_equal(out, m0)
    out, k = R.erode_mask(m0, np.random.default_rng(0), cfg2, 1.0)
    assert k >= 3 and out.sum() < m0.sum()


def test_visible_de_basic():
    a = np.full((40, 40, 3), 100, np.uint8)
    b = a.copy()
    b[10:30, 10:30] = 200
    M = np.zeros((40, 40), np.float32)
    M[10:30, 10:30] = 1.0
    assert R.visible_de(a, b, M, 1.0, 0.0) > 20 and R.visible_de(a, a, M, 1.0, 0.0) == 0.0
    assert R.visible_de(a, b, np.zeros_like(M), 1.0, 0.0) == 0.0
    assert R.visible_de(a, b, M * 0.2, 0.25, 0.0) > 20
    assert R.visible_de_map(R.delta_e(a, b, 1.0), M, 1.0) == R.visible_de(a, b, M, 1.0, 1.0)


def test_region_cover_and_eligible():
    lab = np.zeros((10, 10), np.uint8)
    lab[:3] = R.REGION_ID["eyes"]
    lab[3:6] = R.REGION_ID["skin"]
    lab[6:] = R.IGNORE
    dm = np.zeros((10, 10), bool)
    dm[:2] = True
    dm[6:] = True
    cov = R.region_cover(lab, dm)
    assert cov == {"eyes": (20, 30), "skin": (0, 30)}
    assert R.eligible_regions(cov, 0.5, 1) == {"eyes": 20}
    assert R.eligible_regions(cov, 0.7, 1) == {}  # 20/30 < 0.7
    assert R.eligible_regions(cov, 0.5, 21) == {}  # dưới sàn px
    assert R.floor_px(make_cfg(Path(".")), 90000) == 90


# ---------------- bốc vùng cân bằng ----------------
ALL4 = {"eyes": 500, "nose": 500, "mouth": 500, "skin": 500}


def test_region_subsets():
    s = R.region_subsets(["skin", "eyes", "mouth", "nose"])
    assert len(s) == 15 and s[0] == ("eyes",) and s[-1] == R.SAMPLE_REGIONS
    assert all(list(x) == [r for r in R.SAMPLE_REGIONS if r in x] for x in s)


def test_sample_regions_basic(cfg):
    assert R.sample_regions({}, np.random.default_rng(0), cfg) is None
    el = {"skin": 500, "eyes": 300, "mouth": 200}
    for seed in range(30):
        got = R.sample_regions(el, np.random.default_rng(seed), cfg)
        assert got and set(got) <= set(el) and list(got) == [r for r in R.SAMPLE_REGIONS if r in got]


def test_sample_regions_exclude_never_picked(cfg):
    excl = {("skin",), ("eyes", "skin"), ("eyes",)}
    for seed in range(300):
        assert R.sample_regions(ALL4, np.random.default_rng(seed), cfg, exclude=excl) not in excl
    allx = set(R.region_subsets(ALL4))
    assert R.sample_regions(ALL4, np.random.default_rng(0), cfg, exclude=allx) is None


def test_sample_regions_uniform_when_all_feasible(cfg):
    """Đủ 15 tổ hợp, không đếm: cỡ k theo phân bố thiết kế, trong cùng cỡ thì đều (chi-square)."""
    from scipy.stats import chisquare
    n = 12000
    got = [R.sample_regions(ALL4, np.random.default_rng(s), cfg) for s in range(n)]
    ks = Counter(len(g) for g in got)
    assert ks[4] / n == pytest.approx(0.2, abs=0.02)
    for k in (1, 2, 3):
        assert ks[k] / n == pytest.approx(0.8 / 3, abs=0.02)
        obs = Counter(g for g in got if len(g) == k)
        assert len(obs) == len(list(itertools.combinations(R.SAMPLE_REGIONS, k)))
        assert chisquare(list(obs.values())).pvalue > 0.001
    rate = {r: np.mean([r in g for g in got]) for r in R.SAMPLE_REGIONS}
    assert all(v == pytest.approx(0.6, abs=0.03) for v in rate.values())


def _old_sample(areas, thr_px, rng, cfg, max_tries=30):
    """Sampler trước 18/12/2026 (preprocess_ffpp.sample_regions, commit 104430c): ngưỡng tổng diện tích theo crop."""
    names = [r for r in R.SAMPLE_REGIONS if r in areas]
    if sum(areas[r] for r in names) < thr_px:
        return None
    if rng.random() < cfg.p_full_face:
        return tuple(names)
    ks = list(cfg.k_choices)
    for _ in range(max_tries):
        k = min(int(ks[int(rng.integers(0, len(ks)))]), len(names))
        pick = set(rng.choice(names, size=k, replace=False).tolist())
        regs = tuple(r for r in R.SAMPLE_REGIONS if r in pick)
        if sum(areas[r] for r in regs) >= thr_px:
            return regs
    return None


# Mô phỏng (MINH HỌA, không phải số đo FF++): crop 90 000 px, vùng eyes/nose/mouth nhỏ, skin lớn; D_m phủ mỗi vùng
# một tỉ lệ ngẫu nhiên U(0.3, 0.9). Bản cũ: ngưỡng tổng 0.75% crop = 675 px. Bản mới: rho = 0.25, sàn 0.1% crop.
SIZES = {"eyes": 700, "nose": 500, "mouth": 400, "skin": 20000}


def _simulate(cfg, n_t=150, n_f=32, p_part=1.0):
    old, new = [], []
    for t in range(n_t):
        counts = dict.fromkeys(R.SAMPLE_REGIONS, 0)
        rng0 = np.random.default_rng(t)
        for f in range(n_f):
            cover = {r: (int(rng0.uniform(0.3, 0.9) * n), n) for r, n in SIZES.items()
                     if r == "skin" or rng0.random() < p_part}
            o = _old_sample({r: a for r, (a, _) in cover.items()}, 675,
                            np.random.default_rng(C.item_seed(t, f, "old")), cfg)
            if o:
                old.append(o)
            g = R.sample_regions(R.eligible_regions(cover, 0.25, 90),
                                 np.random.default_rng(C.item_seed(t, f, "new")), cfg, counts)
            for r in g:
                counts[r] += 1
            new.append(g)
    rate = lambda xs: {r: float(np.mean([r in g for g in xs])) for r in R.SAMPLE_REGIONS}  # noqa: E731
    return rate(old), rate(new)


def test_region_relative_threshold_removes_skin_bias(cfg):
    """Ngưỡng theo crop buộc bộ phận nhỏ đi kèm skin; ngưỡng tương đối theo vùng + sampler cân bằng thì không."""
    ro, rn = _simulate(cfg)
    lo, hi = R.BALANCE_RANGE
    assert ro["skin"] > 0.8
    assert all(lo <= v <= hi for v in rn.values()), rn
    assert max(rn.values()) - min(rn.values()) < 0.06


def test_sampler_compensates_missing_parts(cfg):
    """Bộ phận chỉ đủ điều kiện ở 60% frame: sampler bù ở frame có lựa chọn, mọi vùng vẫn trong BALANCE_RANGE."""
    _, rn = _simulate(cfg, p_part=0.6)
    lo, hi = R.BALANCE_RANGE
    assert all(lo <= v <= hi for v in rn.values()), rn


def _lab4():
    lab = np.full((64, 64), R.REGION_ID["skin"], np.uint8)
    lab[:16] = R.REGION_ID["eyes"]
    lab[16:24] = R.REGION_ID["nose"]
    lab[24:32] = R.REGION_ID["mouth"]
    return lab, np.full((64, 64), 10.0, np.float32)


def _spy_sampler(monkeypatch):
    seen = []
    orig = R.sample_regions

    def spy(*a, **k):
        g = orig(*a, **k)
        seen.append((g, set(k.get("exclude", a[4] if len(a) > 4 else ()))))
        return g
    monkeypatch.setattr(R, "sample_regions", spy)
    return seen


def test_build_mask_excludes_invisible_subset(cfg, monkeypatch):
    """Tổ hợp trượt invisible không được bốc lại ở lượt sau."""
    lab, de = _lab4()
    seen = _spy_sampler(monkeypatch)
    monkeypatch.setattr(R, "visible_de_map", lambda *a, **k: 0.0)
    res = R._build_mask(lab, de, 1.0, np.random.default_rng(0), cfg, PARAMS_SYNTH, None, src_vis=True)
    assert res == "invisible" and len(seen) == cfg.mask_tries
    picks = [g for g, _ in seen]
    assert len(set(picks)) == len(picks)
    for i, (g, ex) in enumerate(seen):
        assert ex == set(picks[:i])


def test_build_mask_small_mask_may_retry_same_subset(cfg, monkeypatch):
    """small_mask không loại tổ hợp: vùng nhỏ chỉ có một tổ hợp vẫn được thử lại với tham số mask mới."""
    lab, de = _lab4()
    seen = _spy_sampler(monkeypatch)
    monkeypatch.setattr(R, "soft_mask", lambda m0, u, rng, cfg, s: (np.zeros(m0.shape, np.float32),
                                                                    {"r": 1.0, "blur1_k": 3, "blur2_k": 3,
                                                                     "blur2_sigma": 1.0}))
    res = R._build_mask(lab, de, 1.0, np.random.default_rng(0), cfg, PARAMS_SYNTH, None)
    assert res == "small_mask" and len(seen) == cfg.mask_tries and all(ex == set() for _, ex in seen)


def test_build_mask_counts_steer_choice_and_columns(cfg):
    """counts: vùng đang thiếu được chọn trước (k = 1); kết quả có region_px, mask_frac_region ≥ rho."""
    cfg1 = dataclasses.replace(cfg, p_full_face=0.0, k_choices=(1,), erode_p=0.0)
    lab, de = _lab4()
    counts = {"eyes": 3, "nose": 0, "mouth": 3, "skin": 3}
    res = R._build_mask(lab, de, 1.0, np.random.default_rng(0), cfg1, PARAMS_SYNTH, counts)
    assert isinstance(res, dict) and res["regs"] == ("nose",)
    assert res["region_px"] == 8 * 64 and res["mask_frac_region"] >= PARAMS_SYNTH["region_frac"]


def test_build_mask_small_part_not_forced_with_skin(cfg):
    """Mắt chiếm 1% crop nhưng D_m phủ hết mắt: vẫn được dán riêng (ngưỡng cũ 0.75% crop cũng cần gần sát)."""
    cfg1 = dataclasses.replace(cfg, p_full_face=0.0, k_choices=(1,), erode_p=0.0)
    lab = np.full((200, 200), R.REGION_ID["skin"], np.uint8)
    lab[90:110, 80:100] = R.REGION_ID["eyes"]  # 400 px = 1% crop
    de = np.zeros((200, 200), np.float32)
    de[90:110, 80:100] = 10.0  # chỉ mắt bị sửa
    res = R._build_mask(lab, de, 1.0, np.random.default_rng(0), cfg1, {**PARAMS_SYNTH, "region_frac": 0.25})
    assert isinstance(res, dict) and res["regs"] == ("eyes",)


# ---------------- ngưỡng val ----------------


def _entry(m, frac, eye=66.07, size=100):
    """D_m phủ đúng `frac` diện tích vùng skin (toàn ảnh là skin)."""
    de = np.zeros((size, size), np.uint8)
    de[:int(round(frac * size)), :] = 40
    return (m, de, np.full((size, size), R.REGION_ID["skin"], np.uint8), eye)


@pytest.fixture
def stats_synth():
    h = np.zeros(256, np.int64)
    h[20] = 100  # tau = 5.25 < 10
    covers = [0.12] * 10 + [0.2] * 5 + [0.3] * 15 + [0.6] * 70  # DF fail 0/10/15/30/30% ở rho 0.1/.15/.25/.35/.5
    regs = [_entry("DF", c) for c in covers] + [_entry("FSh", 0.6) for _ in range(100)]
    return [{"tid": "001", "bg_hist": h, "pair_medians": {"DF": 1.0}, "regions": regs}]


def test_thresholds_rule(cfg, stats_synth):
    rates = R.fallback_rates(stats_synth, 5.0, cfg)
    assert rates[0.1]["DF"] == 0 and rates[0.15]["DF"] == pytest.approx(0.10)
    assert rates[0.25]["DF"] == pytest.approx(0.15) and rates[0.35]["DF"] == pytest.approx(0.30)
    assert rates[0.35]["FSh"] == 0
    t = R.thresholds(stats_synth, cfg)
    assert t["region_frac"] == 0.25 and t["region_frac_rule_met"]
    assert t["eligibility"]["0.25"]["skin"] == pytest.approx(185 / 200) and t["eligibility"]["0.25"]["eyes"] == 0
    assert t["misaligned_thr"] == pytest.approx(3.0)
    json.dumps(t)


def test_thresholds_rule_not_met_and_tau(cfg):
    t = R.thresholds([{"tid": "x", "bg_hist": np.eye(256, dtype=np.int64)[20] * 5, "pair_medians": {"DF": 1.0},
                       "regions": [_entry("DF", 0.05) for _ in range(10)]}], cfg)
    assert t["region_frac"] == 0.1 and not t["region_frac_rule_met"]
    h = np.zeros(256)
    h[4], h[40] = 99, 1
    t = R.thresholds([{"tid": "a", "bg_hist": h, "pair_medians": {"DF": 0.2}, "regions": []}], cfg)
    assert t["tau"] == pytest.approx(1.25) and t["n_val_targets"] == 1
    with pytest.raises(ValueError):
        R.thresholds([], cfg)
    with pytest.raises(C.GateError):
        R.thresholds([{"tid": "x", "bg_hist": np.eye(256, dtype=np.int64)[20], "pair_medians": {},
                       "regions": []}], cfg)


def test_valstats_roundtrip_and_streaming(tmp_path, stats_synth, cfg):
    st2 = {"tid": "002", "bg_hist": np.eye(256, dtype=np.int64)[40] * 3, "pair_medians": {"DF": 2.0, "NT": 0.5},
           "regions": [_entry("NT", c) for c in (0.03, 0.2, 0.4)] + [_entry("DF", 0.5)]}
    stats = stats_synth + [st2]
    paths = []
    for s in stats:
        p = tmp_path / f"{s['tid']}.npz"
        R.save_valstats(p, s)
        paths.append(p)
    got = R.load_valstats(paths[1])
    assert got["tid"] == "002" and got["pair_medians"] == st2["pair_medians"]
    for a, b in zip(got["regions"], st2["regions"]):
        assert a[0] == b[0] and a[3] == b[3] and np.array_equal(a[1], b[1]) and a[1].dtype == np.uint8
    assert R.load_valstats(paths[0], regions=False)["regions"] == []
    assert R.thresholds_from_files(paths, cfg) == R.thresholds(stats, cfg)
    assert not list(tmp_path.glob("*.tmp*"))


def test_val_target_stats_integration(tmp_path, cfg):
    real = C.Video("071", "071", "val", "real", write_rect(tmp_path / "real.avi", 60, False))
    fake = C.Video("071_002", "071", "val", "DF", write_rect(tmp_path / "fake.avi", 60, True))
    tid, real, fakes, keep, geo = target_from(tmp_path, cfg, real, {"DF": fake})
    out = tmp_path / "vs" / "071.npz"
    st = R.val_target_stats(tid, real, fakes, keep, geo, cfg, FakeParser(), out)
    assert st["bg_hist"].sum() > 0 and st["pair_medians"]["DF"] == pytest.approx(0.0, abs=0.5)
    assert len(st["regions"]) == len(keep)
    m, de, lab, eye = st["regions"][0]
    assert m == "DF" and de.dtype == np.uint8 and de.shape == lab.shape and eye == pytest.approx(40.0)
    assert de.max() > 0 and len(R.load_valstats(out)["regions"]) == len(keep)
    with pytest.raises(C.GateError, match="val"):
        bad = C.Video("071", "071", "train", "real", real.path)
        R.val_target_stats(tid, bad, fakes, keep, geo, cfg, FakeParser())


def _garbage(path: Path) -> Path:
    path.write_bytes(np.random.default_rng(0).integers(0, 256, 1024, dtype=np.uint8).tobytes())
    return path


def test_val_stats_unreadable_method(tmp_path, cfg):
    real = C.Video("071", "071", "val", "real", write_rect(tmp_path / "real.avi", 60, False))
    fakes = {"DF": C.Video("071_DF", "071", "val", "DF", write_rect(tmp_path / "fake.avi", 60, True)),
             "FSh": C.Video("071_FSh", "071", "val", "FSh", _garbage(tmp_path / "FSh.avi"))}
    st = R.val_target_stats(*target_from(tmp_path, cfg, real, fakes), cfg, FakeParser())
    assert "FSh" not in st["pair_medians"] and {r[0] for r in st["regions"]} == {"DF"}


# ---------------- build_aug_target ----------------


@pytest.fixture
def synth_target(tmp_path, cfg):
    real = C.Video("071", "071", "train", "real", write_mouth_video(tmp_path / "real.avi", 60, rect=False))
    fakes = {m: C.Video(f"071_{m}", "071", "train", m, write_mouth_video(tmp_path / f"{m}.avi", 60))
             for m in FAKE_METHODS}
    return target_from(tmp_path, cfg, real, fakes)


@pytest.fixture
def synth_target_static(tmp_path, cfg):
    real = C.Video("071", "071", "train", "real",
                   write_wh(tmp_path / "real_s.avi", 60, lambda i: static_frame(i, False, every7=True)))
    fakes = {m: C.Video(f"071_{m}", "071", "train", m,
                        write_wh(tmp_path / f"{m}_s.avi", 60, lambda i: static_frame(i, True)))
             for m in FAKE_METHODS}
    return target_from(tmp_path, cfg, real, fakes)


def _aug(tgt, cfg, out, parser=None, params=PARAMS_SYNTH, **kw):
    return R.build_aug_target(*tgt, cfg, parser or FakeParser(), params, out, **kw)


def test_aug_target_counts(tmp_path, synth_target_static, cfg):
    keep = synth_target_static[3]
    rows, drops = _aug(synth_target_static, cfg, tmp_path / "o")
    assert rows and {r["kind"] for r in rows} == {"rep"} and all(r["label"] == 1 for r in rows)
    fd_ = [d for d in drops if d["kind"] == "rep" and d["level"] == "frame"]
    assert {d["reason"] for d in fd_} <= {"small_mask", "no_mask", "invisible"}
    assert len(rows) + len(fd_) == 5 * len(keep)  # mẫu rep không mất âm thầm
    for d in fd_:
        assert not (tmp_path / "o/aug/train/rep" / d["method"] / "071" / f"{d['frame_idx']:05d}.jpg").exists()
    r0 = rows[0]
    assert set(r0) == set(R.AUG_COLS) and r0["jpeg_q"] == 95
    im = cv2.imread(str(tmp_path / "o" / r0["path"]))
    mk = cv2.imread(str(tmp_path / "o" / r0["mask_path"]), cv2.IMREAD_UNCHANGED)
    assert im.shape[:2] == mk.shape == (r0["h"], r0["w"])
    assert r0["path"].startswith(f"aug/train/rep/{r0['method']}/071/")
    assert r0["mask_path"].startswith(f"aug/train/masks/rep_{r0['method']}/071/")
    assert r0["seed"] == C.item_seed("071", r0["frame_idx"], r0["method"], "rep")
    assert not [d for d in drops if d["level"] == "video"]


def test_aug_lag_detected(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    fakes = dict(fakes)
    fakes["NT"] = C.Video("071_NT", "071", "train", "NT", write_mouth_video(tmp_path / "NT_lag.avi", 58, shift=2))
    rows, drops = _aug((tid, real, fakes, keep, geo), cfg, tmp_path / "o")
    vd = [d for d in drops if d["level"] == "video"]
    assert [(d["method"], d["reason"], d["frame_idx"], d["kind"]) for d in vd] == [("NT", "lag", -1, "rep")]
    assert not [r for r in rows if r["method"] == "NT"]
    assert len(rows) + len([d for d in drops if d["level"] == "frame"]) == 4 * len(keep)


def test_aug_deterministic(tmp_path, synth_target, cfg):
    r1, d1 = _aug(synth_target, cfg, tmp_path / "a")
    r2, d2 = _aug(synth_target, cfg, tmp_path / "b")
    assert repr(r1) == repr(r2) and d1 == d2
    p = r1[0]["path"]
    assert (tmp_path / "a" / p).read_bytes() == (tmp_path / "b" / p).read_bytes()


def test_aug_rejects_wrong_split(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    bad = C.Video(real.video_id, tid, "test", "real", real.path)
    with pytest.raises(C.GateError, match="train"):
        _aug((tid, bad, fakes, keep, geo), cfg, tmp_path / "o")
    with pytest.raises(C.GateError, match="val/test"):
        _aug(synth_target, cfg, tmp_path / "o", eval_split=True)


def test_aug_eval_split_emit(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    rv = C.Video(real.video_id, tid, "val", "real", real.path)
    fv = {m: C.Video(v.video_id, tid, "val", m, v.path) for m, v in fakes.items()}
    emit = keep[:3]
    rows, _ = _aug((tid, rv, fv, keep, geo), cfg, tmp_path / "o", eval_split=True, emit_frames=emit)
    assert rows and {r["frame_idx"] for r in rows} <= set(emit)
    assert all(r["path"].startswith("aug/val/rep/") for r in rows)
    assert rows[0]["seed"] == C.item_seed(tid, rows[0]["frame_idx"], rows[0]["method"], "rep_val")


def test_rep_mask_retry(tmp_path, synth_target, cfg):
    pr = {**PARAMS_SYNTH, "region_frac": 0.5}  # sát ngưỡng: lần bốc đầu thường small_mask
    r1, _ = _aug(synth_target, dataclasses.replace(cfg, mask_tries=1), tmp_path / "a", params=pr)
    r5, _ = _aug(synth_target, dataclasses.replace(cfg, mask_tries=5), tmp_path / "b", params=pr)
    assert len(r5) > len(r1)
    assert all(r["mask_tries"] == 1 for r in r1) and max(r["mask_tries"] for r in r5) > 1
    assert all(1 <= r["mask_tries"] <= 5 for r in r5)


class _EmptyBgParser(FakeParser):
    """Lời gọi chỉ gồm crop ngữ cảnh (batch nền) trả toàn nhãn mặt → nền rỗng."""

    def __init__(self, n_ctx):
        super().__init__()
        self.n_ctx = n_ctx

    def parse(self, imgs_bgr):
        if len(imgs_bgr) == self.n_ctx:
            return [np.ones(im.shape[:2], np.uint8) for im in imgs_bgr]
        return super().parse(imgs_bgr)


def test_aug_empty_background_keeps_reps(tmp_path, synth_target, cfg):
    rows, drops = _aug(synth_target, cfg, tmp_path / "o", parser=_EmptyBgParser(len(synth_target[3])))
    assert rows and not [d for d in drops if d["level"] == "video"]


def _offset_real_frame():
    fr = np.zeros((128, 192, 3), np.uint8)
    fr[:] = (40 + np.arange(192)).astype(np.uint8)[None, :, None]
    return fr


def _offset_fake_frame(crop: bool):
    fr = _offset_real_frame()
    fr[50:115, 20:170] = 255  # nửa dưới mặt: D_m phủ đủ tỉ lệ vùng miệng/skin ở cả hai vị trí mặt
    return fr[:, 8:184].copy() if crop else fr


def _synth_offset(tmp_path, cfg, split, face_x=46):
    real = C.Video("071", "071", split, "real", write_wh(tmp_path / "real.avi", 60, lambda i: _offset_real_frame()))
    fakes = {m: C.Video(f"071_{m}", "071", split, m,
                        write_wh(tmp_path / f"{m}.avi", 60, lambda i, c=(m == "F2F"): _offset_fake_frame(c)))
             for m in FAKE_METHODS}
    return target_from(tmp_path, cfg, real, fakes, det=FakeDet(face=fd(x=face_x)))


def test_align_dx_and_cols():
    assert R.align_dx((720, 576), (704, 576)) == 8 and R.align_dx((720, 576), (720, 560)) is None
    assert R.align_cols((34, 0, 159, 123), 8, 176) == (0, 125)
    assert R.align_cols((0, 0, 100, 50), 8, 176) == (8, 100)
    assert R.align_cols((180, 0, 190, 50), 8, 176) == (0, 4)
    assert R.align_cols((185, 0, 190, 50), 8, 176) is None
    assert R.align_cols((0, 0, 50, 10), -4, 120) == (0, 50)
    assert R.align_cols((100, 0, 130, 10), -4, 120) == (0, 16)


def test_aug_offset_f2f_kept(tmp_path, cfg):
    tgt = _synth_offset(tmp_path, cfg, "train")
    assert C.frame_size(tgt[2]["F2F"].path) == (176, 128)
    rows, drops = _aug(tgt, cfg, tmp_path / "o")
    assert not [d for d in drops if d["level"] == "video"]
    assert not [d for d in drops if d["method"] == "F2F" and d["reason"] == "out_of_frame"]
    assert [r for r in rows if r["method"] == "F2F"]


def test_val_offset_bg_zero(tmp_path, cfg):
    st = R.val_target_stats(*_synth_offset(tmp_path, cfg, "val"), cfg, FakeParser())
    assert st["pair_medians"]["F2F"] == pytest.approx(0.0, abs=0.5)
    assert len([r for r in st["regions"] if r[0] == "F2F"]) == len([r for r in st["regions"] if r[0] == "DF"])


def test_aug_offset_out_of_frame(tmp_path, cfg):
    tgt = _synth_offset(tmp_path, cfg, "train", face_x=0)
    rows, drops = _aug(tgt, cfg, tmp_path / "o")
    assert {d["reason"] for d in drops if d["method"] == "F2F"} == {"out_of_frame"}
    assert len([d for d in drops if d["method"] == "F2F"]) == len(tgt[3])
    assert not [r for r in rows if r["method"] == "F2F"] and [r for r in rows if r["method"] == "DF"]


def test_aug_size_mismatch(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    fakes = dict(fakes)
    fakes["NT"] = C.Video("071_NT", "071", "train", "NT",
                          write_wh(tmp_path / "NT_h.avi", 60, lambda i: np.full((96, 128, 3), 4 * i, np.uint8)))
    rows, drops = _aug((tid, real, fakes, keep, geo), cfg, tmp_path / "o")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("NT", "size_mismatch")]
    assert "NT" not in {r["method"] for r in rows} and rows


def test_aug_unreadable_and_zero_size(tmp_path, synth_target, cfg, monkeypatch):
    tid, real, fakes, keep, geo = synth_target
    f2 = dict(fakes)
    f2["FSh"] = C.Video("071_FSh", "071", "train", "FSh", _garbage(tmp_path / "FSh_bad.avi"))
    rows, drops = _aug((tid, real, f2, keep, geo), cfg, tmp_path / "o")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("FSh", "unreadable")]
    assert {r["method"] for r in rows} == {"DF", "F2F", "FS", "NT"}
    orig = R.frame_size
    monkeypatch.setattr(R, "frame_size", lambda p: (0, 0) if Path(p) == Path(fakes["FSh"].path) else orig(p))
    _, drops = _aug(synth_target, cfg, tmp_path / "o2")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("FSh", "unreadable")]


def test_aug_short_fake_frames_recorded(tmp_path, synth_target_static, cfg):
    tid, real, fakes, keep, geo = synth_target_static
    fakes = dict(fakes)
    fakes["DF"] = C.Video("071_DF", "071", "train", "DF",
                          write_wh(tmp_path / "DF_short.avi", 40, lambda i: static_frame(i, True)))
    rows, drops = _aug((tid, real, fakes, keep, geo), cfg, tmp_path / "o")
    late = [f for f in keep if f >= 40]
    short = [d for d in drops if d["reason"] == "fake_short"]
    assert late and sorted(d["frame_idx"] for d in short) == late
    assert {(d["method"], d["kind"]) for d in short} == {("DF", "rep")}
    assert len(rows) + len([d for d in drops if d["level"] == "frame"]) == 5 * len(keep)


def test_rep_visible_and_invisible(tmp_path, synth_target, cfg, monkeypatch):
    rows, _ = _aug(synth_target, cfg, tmp_path / "o")
    assert rows and all(r["de_vis"] >= PARAMS_SYNTH["tau"] for r in rows)
    monkeypatch.setattr(R, "visible_de_map", lambda *a, **k: 0.0)
    rows, drops = _aug(synth_target, cfg, tmp_path / "o2")
    fd_ = [d for d in drops if d["level"] == "frame"]
    assert not rows and "invisible" in {d["reason"] for d in fd_}
    assert {d["reason"] for d in fd_} <= {"invisible", "no_mask", "small_mask"}


def test_rep_visibility_after_paste(tmp_path, cfg):
    """ΔE nội dung > tau nhưng sau paste với r = 0.25 thì < tau: đo sau paste nên rep r = 0.25 bị loại là invisible,
    còn r = 1.0 vẫn giữ và de_vis phản ánh ΔE sau paste."""
    real = C.Video("071", "071", "train", "real",
                   write_wh(tmp_path / "real_m.avi", 60, lambda i: np.full((128, 128, 3), 100, np.uint8)))

    def fk(i):
        fr = np.full((128, 128, 3), 100, np.uint8)
        fr[80:96, 48:80] = 118
        return fr
    fakes = {m: C.Video(f"071_{m}", "071", "train", m, write_wh(tmp_path / f"{m}_m.avi", 60, fk))
             for m in FAKE_METHODS}
    tgt = target_from(tmp_path, cfg, real, fakes)
    rows_low, drops_low = _aug(tgt, dataclasses.replace(cfg, blend_r=(0.25,)), tmp_path / "o_low")
    assert not rows_low and "invisible" in {d["reason"] for d in drops_low}
    rows_hi, drops_hi = _aug(tgt, dataclasses.replace(cfg, blend_r=(1.0,)), tmp_path / "o_hi")
    assert rows_hi and all(r["de_vis"] >= PARAMS_SYNTH["tau"] for r in rows_hi)
    assert "invisible" not in {d["reason"] for d in drops_hi}


def test_region_rates_ci_cluster_bootstrap():
    rng = np.random.default_rng(1)
    tids = [f"t{i}" for i in range(30) for _ in range(10)]
    # tid chẵn: luôn có skin; tid lẻ: không. Trong cụm không đổi → CI phải rộng (cỡ hiệu dụng = 30 target)
    man = pd.DataFrame({"tid": tids, "method": "DF",
                        "regions": ["skin" if int(t[1:]) % 2 == 0 else "eyes" for t in tids]})
    out = R.region_rates_ci(man, n_boot=500, seed=0)
    assert out["n"].iloc[0] == 300 and out["n_tid"].iloc[0] == 30
    cell = out["skin"].iloc[0]
    p, rest = cell.split(" [")
    lo, hi = (float(x) for x in rest.rstrip("]").split(", "))
    assert float(p) == 0.5 and lo < 0.4 and hi > 0.6  # nếu coi 300 ảnh độc lập thì CI chỉ ±0.06
    assert R.region_rates_ci(man, n_boot=500, seed=0).equals(out)  # cùng seed → cùng kết quả
    by = R.region_rates_ci(man.assign(method=["A", "B"] * 150), "method", n_boot=200)
    assert list(by["method"]) == ["A", "B"] and list(by["n"]) == [150, 150]
    one = R.region_rates_ci(man[man.tid == "t0"], n_boot=50)
    assert one["n_tid"].iloc[0] == 1 and "n/a" in one["skin"].iloc[0]
    assert R.region_rates_ci(man.iloc[0:0]).empty


def test_region_rates_and_balance():
    man = pd.DataFrame({"regions": ["eyes", "skin", "eyes+nose+mouth+skin", "mouth+nose"],
                        "method": ["DF", "DF", "NT", "NT"]})
    rr = R.region_rates(man)
    assert rr["n"].iloc[0] == 4 and rr["eyes"].iloc[0] == 0.5 and rr["skin"].iloc[0] == 0.5
    assert R.region_rates(man, "method").loc["NT", "mouth"] == 1.0
    ok, rates = R.balance_ok(man)
    assert ok and rates["nose"] == 0.5
    assert not R.balance_ok(pd.DataFrame({"regions": ["skin"] * 4}))[0]


def test_downstream_report_and_stratified_filter():
    """Median toàn cục theo crop làm rớt rep một bộ phận; lọc theo median từng tổ hợp vùng thì giữ cân bằng."""
    rows = []
    for i in range(400):
        g = ["eyes", "nose", "mouth", "skin"][i % 4]
        mf = 0.2 if g == "skin" else 0.01 + 0.001 * (i % 7)
        rows.append({"regions": g, "k_reg": 1, "r": 1.0, "mask_frac_final": mf + 1e-6 * i, "m0_frac": mf})
    man = pd.DataFrame(rows)
    rep = R.downstream_report(man).set_index("bước")
    g = rep.loc["filter_aug hiện tại (median toàn cục)"]
    assert g["skin"] > 0.45 and g["eyes"] < 0.2  # rep skin giữ hết, rep một bộ phận rớt phần lớn
    b = rep.loc["lọc theo median từng tổ hợp vùng (đề xuất)"]
    assert all(b[r] == pytest.approx(0.25, abs=0.03) for r in R.SAMPLE_REGIONS)
    assert list(rep.index) == ["không lọc", "filter_aug hiện tại (median toàn cục)",
                               "lọc theo median từng tổ hợp vùng (đề xuất)"]
    med = R.median_by_regions(man)
    assert set(med) == {"eyes", "nose", "mouth", "skin", "*"}
