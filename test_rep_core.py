"""Test cho rep_core.py (chuyển từ test_preprocess_ffpp.py của bản v2). Không cần torch/facexlib."""
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import common as C
import rep_core as R
from _synth import (FAKE_METHODS, PARAMS_SYNTH, FakeDet, FakeParser, fd, geo_of, make_cfg, parse_map, static_frame,
                    tmp_cfg, write_mouth_video, write_rect, write_wh)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture
def parse_synth():
    return parse_map()


def test_frame_lagged_static_scene():
    assert not R.frame_lagged(np.array([1.0, 1.0, 1.1, 1.2, 1.1, 1.0, 1.0]), 0.5)


def test_frame_lagged_offset():
    assert R.frame_lagged(np.array([3.0, 0.4, 3.0, 3.0, 3.0, 3.0, 3.0]), 0.5)


def test_pair_lagged():
    assert R.pair_lagged([True, True, False], 0.5)
    assert not R.pair_lagged([True, False], 0.5)
    assert not R.pair_lagged([], 0.5)


def test_geo_iou_identical(parse_synth):
    assert R.geo_iou(parse_synth, parse_synth, "nose", 60.0) == 1.0


def test_odd_scaled():
    assert R.odd_scaled(25, 2.0) == 51 and R.odd_scaled(5, 0.3) == 3
    assert R.odd_scaled(5, 1.0) == 5 and R.odd_scaled(19, 1.0) == 19


def test_scale_px(cfg):
    assert R.scale_px(66.07, cfg) == pytest.approx(1.0)


def test_delta_e_identical_zero():
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    de = R.delta_e(img, img, 1.0)
    assert de.dtype == np.float32 and de.shape == (32, 32) and not de.any()


def test_dm_mask_float_threshold_and_blob():
    de = np.zeros((60, 60), np.float32)
    de[10:30, 10:30] = 5.0   # khối lớn
    de[45:47, 45:47] = 5.0   # khối nhỏ bị loại
    m = R.dm_mask(de, 2.0, 1.0)
    assert m[20, 20] and not m[45, 45]
    assert not R.dm_mask(de, 6.0, 1.0).any()  # ngưỡng theo ΔE float, không nhân 4


def test_build_regions_synth(parse_synth):
    rm = R.build_regions(parse_synth, parse_synth, 32.0, tmp_cfg())
    for r in ("eyes", "nose", "mouth", "skin"):
        assert not rm.lost[r], r
        assert (rm.labels == R.REGION_ID[r]).any(), r


def test_background_mask_excludes_hull(parse_synth, cfg):
    hull = R.face_hull(parse_synth)
    bg = R.background_mask(hull, cfg)
    assert not (bg & hull).any() and bg[0, 0]


def test_ctx_box_double_and_clamp():
    assert R.ctx_box((40, 40, 60, 60), 100, 100, 2.0) == (30, 30, 70, 70)
    x0, y0, x1, y1 = R.ctx_box((0, 0, 40, 40), 100, 100, 2.0)
    assert (x0, y0) == (0, 0) and x1 <= 100 and y1 <= 100 and x1 > 40


def disk(h, w, center, radius):
    yy, xx = np.ogrid[:h, :w]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def test_soft_mask_keeps_blotchy_m0(cfg):  # TEST BẮT BUỘC 1 của file chốt
    rng0 = np.random.default_rng(0)
    region = disk(224, 224, center=(112, 112), radius=40)
    m0 = region & (rng0.random((224, 224)) < 0.4)  # lốm đốm 40%
    for seed in range(20):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        assert R.mask_frac_final(M, p["r"]) >= 0.5 * m0.mean()


def test_soft_mask_range_and_params(cfg):
    region = disk(224, 224, (112, 112), 40)
    m0 = region & (np.random.default_rng(0).random((224, 224)) < 0.4)
    for seed in range(5):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        assert M.dtype == np.float32 and M.min() >= 0 and M.max() <= p["r"] + 1e-6
        assert p["blur1_k"] % 2 == 1 and p["blur2_k"] % 2 == 1
        assert p["r"] in cfg.blend_r


def test_soft_mask_empty_m0(cfg):
    z = np.zeros((64, 64), bool)
    M, p = R.soft_mask(z, z, np.random.default_rng(0), cfg, s=1.0)
    assert M.max() == 0


def test_paste_identity():  # TEST BẮT BUỘC 2 (phần 1)
    img = np.random.default_rng(1).integers(0, 256, (50, 60, 3), np.uint8)
    M = np.random.default_rng(2).random((50, 60)).astype(np.float32)
    assert np.array_equal(R.paste(img, img, M), img)


def test_paste_full_mask_gives_src():  # TEST BẮT BUỘC 2 (phần 2)
    a, b = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 200, np.uint8)
    assert np.array_equal(R.paste(a, b, np.ones((8, 8), np.float32)), b)


def test_sample_regions_none_eligible(cfg):
    assert R.sample_regions({}, 100, np.random.default_rng(0), cfg) is None


def test_sample_regions_order_and_threshold(cfg):
    areas = {"skin": 500, "eyes": 300, "mouth": 200}
    for seed in range(30):
        got = R.sample_regions(areas, 100, np.random.default_rng(seed), cfg)
        assert got is not None
        assert list(got) == [r for r in R.SAMPLE_REGIONS if r in got]
    assert R.sample_regions(areas, 5000, np.random.default_rng(0), cfg) is None


def test_region_areas():
    lab = np.zeros((10, 10), np.uint8)
    lab[:3] = R.REGION_ID["eyes"]
    lab[3:6] = R.REGION_ID["skin"]
    lab[6:] = R.IGNORE
    dm = np.zeros((10, 10), bool)
    dm[:2] = True
    dm[6:] = True
    assert R.region_areas(lab, dm) == {"eyes": 20}


def test_erode_mask_thr_too_large_returns_m0(cfg):
    cfg2 = dataclasses.replace(cfg, erode_p=1.0)
    m0 = disk(100, 100, (50, 50), 30)
    out, k = R.erode_mask(m0, np.random.default_rng(0), cfg2, 1.0, thr_px=int(m0.sum()))
    assert k == 0 and np.array_equal(out, m0)
    out, k = R.erode_mask(m0, np.random.default_rng(0), cfg2, 1.0)
    assert k >= 3 and out.sum() < m0.sum()


def ellipse(h, w, center, axes):
    """Elip đặc; axes = (nửa trục x, nửa trục y)."""
    yy, xx = np.ogrid[:h, :w]
    return ((xx - center[1]) / axes[0]) ** 2 + ((yy - center[0]) / axes[1]) ** 2 <= 1


def test_soft_mask_thin_region(cfg):
    region = ellipse(128, 128, (64, 64), (20, 6))  # kiểu miệng 40x12
    m0 = region & (np.random.default_rng(0).random((128, 128)) < 0.4)
    cov = []
    for seed in range(50):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        cov.append(((M > 0.5 * p["r"]) & region).sum() / region.sum())
    print("thin", min(cov), np.median(cov))
    assert min(cov) >= 0.3 and np.median(cov) >= 0.5


def test_soft_mask_two_blobs_both_kept(cfg):
    a = ellipse(128, 128, (64, 44), (7.5, 4))
    b = ellipse(128, 128, (64, 84), (7.5, 4))
    region = a | b
    m0 = region & (np.random.default_rng(0).random((128, 128)) < 0.5)
    ca, cb = [], []
    for seed in range(50):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        ca.append(((M > 0.5 * p["r"]) & a).sum() / a.sum())
        cb.append(((M > 0.5 * p["r"]) & b).sum() / b.sum())
    print("blobs", min(ca), min(cb))
    assert min(ca) >= 0.3 and min(cb) >= 0.3


def test_soft_mask_drops_stray_pixels(cfg):
    region = disk(224, 224, (112, 112), 60)
    ell = ellipse(224, 224, (112, 112), (20, 8))  # 40x16
    m0 = ell & (np.random.default_rng(0).random((224, 224)) < 0.6)
    strays = [(112 - 55, 112), (112 + 55, 112 + 10)]
    for (y, x) in strays:
        assert region[y, x] and not ell[max(0, y - 40):y + 41, max(0, x - 40):x + 41].any()
        m0[y, x] = True
    for seed in range(20):
        M, p = R.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        for (y, x) in strays:
            assert M[y - 7:y + 8, x - 7:x + 8].max() < 0.5 * p["r"]


def _entry(m, area, eye=66.07, size=100):
    """Entry regions tổng hợp: ΔE = 10 (uint8 40) trong khối area px, toàn ảnh nhãn skin."""
    de = np.zeros((size, size), np.uint8)
    de[:area // 10, :10] = 40
    lab = np.full((size, size), R.REGION_ID["skin"], np.uint8)
    return (m, de, lab, eye)


@pytest.fixture
def stats_synth():
    h = np.zeros(256, np.int64)
    h[20] = 100  # tau = 5.25 < 10
    # DF: 10 ca diện tích 40, 5 ca 60, 15 ca 90, 70 ca 200 -> fail 10/15/30% ở 0.5/0.75/1%
    areas = [40] * 10 + [60] * 5 + [90] * 15 + [200] * 70
    regs = [_entry("DF", a) for a in areas] + [_entry("FSh", 200) for _ in range(100)]
    return [{"tid": "001", "bg_hist": h, "pair_medians": {"DF": 1.0}, "regions": regs}]


def test_thresholds_rule(cfg, stats_synth):
    rates = R.fallback_rates(stats_synth, 5.0, cfg)
    assert rates[0.005]["DF"] == pytest.approx(0.10) and rates[0.0075]["DF"] == pytest.approx(0.15)
    assert rates[0.01]["DF"] == pytest.approx(0.30) and rates[0.01]["FSh"] == 0
    t = R.thresholds(stats_synth, cfg)
    assert t["min_mask_frac"] == 0.0075 and t["min_mask_frac_rule_met"]
    assert t["misaligned_thr"] == pytest.approx(3.0) and "seam_bg_thr" not in t
    json.dumps(t)


def test_thresholds_rule_not_met(cfg):
    regs = [_entry("DF", 40) for _ in range(10)]
    t = R.thresholds([{"tid": "x", "bg_hist": np.eye(256, dtype=np.int64)[20] * 5, "pair_medians": {"DF": 1.0},
                         "regions": regs}], cfg)
    assert t["min_mask_frac"] == 0.005 and not t["min_mask_frac_rule_met"]


def test_tau_percentile(cfg):
    h = np.zeros(256)
    h[4] = 99
    h[40] = 1  # 99% ở bin 1.0–1.25
    t = R.thresholds([{"tid": "a", "bg_hist": h, "pair_medians": {"DF": 0.2},
                         "regions": []}], cfg)
    assert t["tau"] == pytest.approx(1.25) and t["n_val_targets"] == 1


def test_thresholds_empty(cfg):
    with pytest.raises(ValueError):
        R.thresholds([], cfg)


def test_valstats_roundtrip(tmp_path, stats_synth):
    st = dict(stats_synth[0])
    st["regions"] = st["regions"][:3]
    R.save_valstats(tmp_path / "s" / "001.npz", st)
    got = R.load_valstats(tmp_path / "s" / "001.npz")
    assert got["tid"] == "001" and got["pair_medians"] == st["pair_medians"]
    assert np.array_equal(got["bg_hist"], st["bg_hist"])
    for a, b in zip(got["regions"], st["regions"]):
        assert a[0] == b[0] and a[3] == b[3] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        assert a[1].dtype == np.uint8


def test_val_target_stats_integration(tmp_path, cfg):
    rp = write_rect(tmp_path / "real.avi", 60, False)
    fp = write_rect(tmp_path / "fake.avi", 60, True)
    real = C.Video("071", "071", "val", "real", rp)
    fake = C.Video("071_002", "071", "val", "DF", fp)
    raw = C.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    st = R.val_target_stats("071", real, {"DF": fake}, raw.keep, geo_of(raw), cfg, FakeParser(), tmp_path / "vs" / "071.npz")
    assert set(st) == {"tid", "bg_hist", "pair_medians", "regions"}
    assert st["bg_hist"].sum() > 0 and st["bg_hist"].dtype == np.int64
    assert st["pair_medians"]["DF"] == pytest.approx(0.0, abs=0.5)
    assert len(st["regions"]) == len(raw.keep)
    m, de, lab, eye = st["regions"][0]
    assert m == "DF" and de.dtype == np.uint8 and de.shape == lab.shape and eye == pytest.approx(40.0)
    assert de.max() > 0  # hình chữ nhật miệng tạo ΔE lớn
    p = tmp_path / "vs" / "071.npz"
    assert p.exists() and len(R.load_valstats(p)["regions"]) == len(st["regions"])


@pytest.fixture
def synth_target(tmp_path, cfg):
    real_p = write_mouth_video(tmp_path / "real.avi", 60, rect=False)
    real = C.Video("071", "071", "train", "real", real_p)
    fakes = {m: C.Video(f"071_{m}", "071", "train", m, write_mouth_video(tmp_path / f"{m}.avi", 60))
             for m in FAKE_METHODS}
    raw = C.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    return ("071", real, fakes, raw.keep, geo_of(raw))


@pytest.fixture
def synth_target_static(tmp_path, cfg):
    """Real tĩnh (xám 100); riêng frame i % 7 == 3 có chữ nhật miệng. Fake tĩnh: real + chữ nhật miệng mọi frame."""
    real_p = write_wh(tmp_path / "real_s.avi", 60, lambda i: static_frame(i, False, every7=True))
    real = C.Video("071", "071", "train", "real", real_p)
    fakes = {m: C.Video(f"071_{m}", "071", "train", m, write_wh(tmp_path / f"{m}_s.avi", 60,
                                                                    lambda i: static_frame(i, True)))
             for m in FAKE_METHODS}
    raw = C.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    return ("071", real, fakes, raw.keep, geo_of(raw))


def test_aug_target_counts(tmp_path, synth_target_static, cfg):
    synth_target = synth_target_static
    keep = synth_target[3]
    rows, drops = R.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert rows and {r["kind"] for r in rows} == {"rep"}
    reps = rows
    fd_ = [d for d in drops if d["kind"] == "rep" and d["level"] == "frame"]
    assert {d["reason"] for d in fd_} <= {"small_mask", "no_mask", "invisible"}
    assert len(reps) + len(fd_) == 5 * len(keep)  # mẫu rep không mất âm thầm
    for d in fd_:  # mẫu bị bỏ thì không có file rep trên đĩa
        assert not (tmp_path / "o" / "aug" / "train" / "rep" / d["method"] / "071" / f"{d['frame_idx']:05d}.jpg").exists()
    assert all(r["label"] == 1 for r in reps) and {d["kind"] for d in drops} <= {"rep"}
    r0 = reps[0]
    assert r0["path"].endswith(".jpg") and r0["mask_path"].endswith(".png") and r0["jpeg_q"] == 95
    im = cv2.imread(str(tmp_path / "o" / r0["path"]))
    mk = cv2.imread(str(tmp_path / "o" / r0["mask_path"]), cv2.IMREAD_UNCHANGED)
    assert im.shape[:2] == mk.shape == (r0["h"], r0["w"])
    assert r0["path"].startswith(f"aug/train/rep/{r0['method']}/071/")
    assert r0["mask_path"].startswith(f"aug/train/masks/rep_{r0['method']}/071/")
    assert set(r0) == {"path", "mask_path", "kind", "label", "tid", "video_id", "frame_idx", "method", "regions",
                       "k_reg", "r", "erode_k", "blur1_k", "blur2_k", "blur2_sigma", "m0_frac",
                       "mask_frac_final", "seed", "mask_tries", "de_vis", "w", "h", "jpeg_q"}
    assert set(r0) == set(R.AUG_COLS)
    assert r0["seed"] == C.item_seed("071", r0["frame_idx"], r0["method"], "rep")
    assert not [d for d in drops if d["level"] == "video"]


def test_aug_lag_detected(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    fakes = dict(fakes)
    fakes["NT"] = C.Video("071_NT", "071", "train", "NT",
                            write_mouth_video(tmp_path / "NT_lag.avi", 58, shift=2))
    rows, drops = R.build_aug_target(tid, real, fakes, keep, geo, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    vd = [d for d in drops if d["level"] == "video"]
    assert [(d["method"], d["reason"], d["frame_idx"], d["kind"]) for d in vd] == [("NT", "lag", -1, "rep")]
    assert not [r for r in rows if r["method"] == "NT" and r["kind"] == "rep"]
    nrep = len([r for r in rows if r["kind"] == "rep"])
    nfd = len([d for d in drops if d["kind"] == "rep" and d["level"] == "frame"])
    assert nrep + nfd == 4 * len(keep)


def test_aug_deterministic(tmp_path, synth_target, cfg):
    r1, d1 = R.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "a")
    r2, d2 = R.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "b")
    assert repr(r1) == repr(r2) and d1 == d2  # repr: NaN != NaN
    p = next(r["path"] for r in r1 if r["kind"] == "rep")
    assert (tmp_path / "a" / p).read_bytes() == (tmp_path / "b" / p).read_bytes()


def test_aug_rejects_test_tid(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    bad = C.Video(real.video_id, tid, "test", "real", real.path)
    with pytest.raises(C.GateError, match="train"):
        R.build_aug_target(tid, bad, fakes, keep, geo, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")


def test_rep_mask_retry(tmp_path, synth_target, cfg):
    pr = {**PARAMS_SYNTH, "min_mask_frac": 0.015}  # sát ngưỡng: lần bốc đầu thường small_mask
    r1, _ = R.build_aug_target(*synth_target, dataclasses.replace(cfg, mask_tries=1), FakeParser(), pr, tmp_path / "a")
    r5, _ = R.build_aug_target(*synth_target, dataclasses.replace(cfg, mask_tries=5), FakeParser(), pr, tmp_path / "b")
    n1 = len([r for r in r1 if r["kind"] == "rep"])
    n5 = len([r for r in r5 if r["kind"] == "rep"])
    assert n5 > n1
    assert all(r["mask_tries"] == 1 for r in r1) and max(r["mask_tries"] for r in r5) > 1
    assert all(1 <= r["mask_tries"] <= 5 for r in r5)
    # hành vi cũ giữ nguyên: bản mask_tries=5 chứa mọi dòng rep của bản mask_tries=1 với mask_tries=1 giống hệt
    k5 = {(r["frame_idx"], r["method"]): r for r in r5 if r["kind"] == "rep"}
    for r in r1:
        if r["kind"] == "rep":
            assert k5[(r["frame_idx"], r["method"])]["mask_frac_final"] == r["mask_frac_final"]


class _EmptyBgParser(FakeParser):
    """Lời gọi một ảnh (crop ngữ cảnh) trả toàn nhãn mặt → hull phủ hết → nền rỗng."""

    def parse(self, imgs_bgr):
        if len(imgs_bgr) == 1:
            return [np.ones(im.shape[:2], np.uint8) for im in imgs_bgr]
        return super().parse(imgs_bgr)


def test_aug_empty_background_keeps_reps(tmp_path, synth_target, cfg):
    rows, drops = R.build_aug_target(*synth_target, cfg, _EmptyBgParser(), PARAMS_SYNTH, tmp_path / "o")
    assert rows and {r["kind"] for r in rows} == {"rep"}
    assert not [d for d in drops if d["level"] == "video"]  # không method nào bị bỏ vì lag/misaligned


def test_val_target_stats_rejects_train(synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    with pytest.raises(C.GateError, match="val"):
        R.val_target_stats(tid, real, fakes, keep, geo, cfg, FakeParser())


def test_thresholds_nonfinite_gate(cfg):
    with pytest.raises(C.GateError):
        R.thresholds([{"tid": "x", "bg_hist": np.eye(256, dtype=np.int64)[20], "pair_medians": {},
                         "regions": []}], cfg)


def test_thresholds_streaming_equal(tmp_path, stats_synth, cfg):
    st2 = {"tid": "002", "bg_hist": np.eye(256, dtype=np.int64)[40] * 3, "pair_medians": {"DF": 2.0, "NT": 0.5},
           "regions": [_entry("NT", a) for a in (30, 90, 300)] + [_entry("DF", 50)]}
    stats = stats_synth + [st2]
    paths = []
    for s in stats:
        p = tmp_path / f"{s['tid']}.npz"
        R.save_valstats(p, s)
        paths.append(p)
    assert R.load_valstats(paths[0], regions=False)["regions"] == []
    assert R.thresholds_from_files(paths, cfg) == R.thresholds(stats, cfg)


def test_align_dx_and_cols():
    assert R.align_dx((720, 576), (704, 576)) == 8
    assert R.align_dx((720, 576), (720, 560)) is None
    assert R.align_cols((34, 0, 159, 123), 8, 176) == (0, 125)
    assert R.align_cols((0, 0, 100, 50), 8, 176) == (8, 100)  # 8 cột đầu ngoài khung fake
    assert R.align_cols((180, 0, 190, 50), 8, 176) == (0, 4)
    assert R.align_cols((185, 0, 190, 50), 8, 176) is None


def test_align_cols_negative_dx():
    assert R.align_cols((0, 0, 50, 10), -4, 120) == (0, 50)
    assert R.align_cols((100, 0, 130, 10), -4, 120) == (0, 16)


def _offset_real_frame():
    fr = np.zeros((128, 192, 3), np.uint8)
    fr[:] = (40 + np.arange(192)).astype(np.uint8)[None, :, None]  # gradient ngang: lệch cột lộ ra ở ΔE nền
    return fr


def _offset_fake_frame(crop: bool):
    fr = _offset_real_frame()
    fr[80:96, 80:112] = 255  # vùng miệng theo toạ độ real
    return fr[:, 8:184].copy() if crop else fr


def _synth_offset(tmp_path, cfg, split, face_x=46):
    real_p = write_wh(tmp_path / "real.avi", 60, lambda i: _offset_real_frame())
    real = C.Video("071", "071", split, "real", real_p)
    fakes = {m: C.Video(f"071_{m}", "071", split, m,
                          write_wh(tmp_path / f"{m}.avi", 60, lambda i, c=(m == "F2F"): _offset_fake_frame(c)))
             for m in FAKE_METHODS}
    raw = C.process_raw_video(real, cfg, FakeDet(face=fd(x=face_x)), tmp_path / "raw_out")
    return ("071", real, fakes, raw.keep, geo_of(raw))


def test_aug_offset_f2f_kept(tmp_path, cfg):
    tgt = _synth_offset(tmp_path, cfg, "train")
    assert R.frame_size(tgt[2]["F2F"].path) == (176, 128)
    rows, drops = R.build_aug_target(*tgt, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert not [d for d in drops if d["level"] == "video"]
    assert not [d for d in drops if d["method"] == "F2F" and d["reason"] == "out_of_frame"]
    assert [r for r in rows if r["kind"] == "rep" and r["method"] == "F2F"]


def test_val_offset_bg_zero(tmp_path, cfg):
    tid, real, fakes, keep, geo = _synth_offset(tmp_path, cfg, "val")
    st = R.val_target_stats(tid, real, fakes, keep, geo, cfg, FakeParser())
    assert st["pair_medians"]["F2F"] == pytest.approx(0.0, abs=0.5)
    assert len([r for r in st["regions"] if r[0] == "F2F"]) == len(keep)


def test_aug_size_mismatch(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    fakes = dict(fakes)
    fakes["NT"] = C.Video("071_NT", "071", "train", "NT",
                            write_wh(tmp_path / "NT_h.avi", 60, lambda i: np.full((96, 128, 3), 4 * i, np.uint8)))
    rows, drops = R.build_aug_target(tid, real, fakes, keep, geo, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    vd = [d for d in drops if d["level"] == "video"]
    assert [(d["method"], d["reason"], d["frame_idx"], d["kind"]) for d in vd] == [("NT", "size_mismatch", -1, "rep")]
    reps = {r["method"] for r in rows if r["kind"] == "rep"}
    assert "NT" not in reps and reps


def test_aug_offset_out_of_frame(tmp_path, cfg):
    tgt = _synth_offset(tmp_path, cfg, "train", face_x=0)  # hộp crop x0 = 0: 8 cột đầu không có trong fake F2F
    rows, drops = R.build_aug_target(*tgt, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert {d["reason"] for d in drops if d["method"] == "F2F"} == {"out_of_frame"}
    assert len([d for d in drops if d["method"] == "F2F"]) == len(tgt[3])
    assert not [r for r in rows if r["kind"] == "rep" and r["method"] == "F2F"]
    assert [r for r in rows if r["kind"] == "rep" and r["method"] == "DF"]


def _garbage(path: Path) -> Path:
    path.write_bytes(np.random.default_rng(0).integers(0, 256, 1024, dtype=np.uint8).tobytes())
    return path


def test_val_stats_unreadable_method(tmp_path, cfg):
    rp = write_rect(tmp_path / "real.avi", 60, False)
    real = C.Video("071", "071", "val", "real", rp)
    fakes = {"DF": C.Video("071_DF", "071", "val", "DF", write_rect(tmp_path / "fake.avi", 60, True)),
             "FSh": C.Video("071_FSh", "071", "val", "FSh", _garbage(tmp_path / "FSh.avi"))}
    raw = C.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    st = R.val_target_stats("071", real, fakes, raw.keep, geo_of(raw), cfg, FakeParser())
    assert "FSh" not in st["pair_medians"] and "DF" in st["pair_medians"]
    assert {r[0] for r in st["regions"]} == {"DF"}


def test_aug_unreadable_method(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, geo = synth_target
    fakes = dict(fakes)
    fakes["FSh"] = C.Video("071_FSh", "071", "train", "FSh", _garbage(tmp_path / "FSh_bad.avi"))
    rows, drops = R.build_aug_target(tid, real, fakes, keep, geo, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("FSh", "unreadable")]
    assert {r["method"] for r in rows if r["kind"] == "rep"} == {"DF", "F2F", "FS", "NT"}


def test_visible_de_basic():
    a = np.full((40, 40, 3), 100, np.uint8)
    b = a.copy()
    b[10:30, 10:30] = 200
    M = np.zeros((40, 40), np.float32)
    M[10:30, 10:30] = 1.0
    assert R.visible_de(a, b, M, 1.0, 0.0) > 20
    assert R.visible_de(a, a, M, 1.0, 0.0) == 0.0
    assert R.visible_de(a, b, np.zeros_like(M), 1.0, 0.0) == 0.0
    M2 = M * 0.2  # r = 0.25: vùng đo là M > 0.125 → vẫn là ô giữa
    assert R.visible_de(a, b, M2, 0.25, 0.0) > 20


def test_rep_visible_recorded(tmp_path, synth_target, cfg):
    rows, _ = R.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    reps = [r for r in rows if r["kind"] == "rep"]
    assert reps and all(r["de_vis"] >= PARAMS_SYNTH["tau"] for r in reps)


def test_rep_invisible_dropped(tmp_path, synth_target, cfg, monkeypatch):
    monkeypatch.setattr(R, "visible_de", lambda *a, **k: 0.0)
    rows, drops = R.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert not [r for r in rows if r["kind"] == "rep"]
    fd_ = [d for d in drops if d["kind"] == "rep" and d["level"] == "frame"]
    assert fd_ and "invisible" in {d["reason"] for d in fd_}
    assert {d["reason"] for d in fd_} <= {"invisible", "no_mask", "small_mask"}  # lý do của lượt bốc cuối


def test_aug_zero_size_fake_is_unreadable(tmp_path, synth_target, cfg, monkeypatch):
    """Container mở được nhưng báo kích thước 0x0 (không có frame) → unreadable, không phải size_mismatch."""
    tid, real, fakes, keep, geo = synth_target
    orig = R.frame_size
    monkeypatch.setattr(R, "frame_size", lambda p: (0, 0) if Path(p) == Path(fakes["FSh"].path) else orig(p))
    rows, drops = R.build_aug_target(tid, real, fakes, keep, geo, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("FSh", "unreadable")]


def test_aug_short_fake_frames_recorded(tmp_path, synth_target_static, cfg):
    """Fake ngắn hơn real: frame keep ≥ số frame fake được ghi drop fake_short, không mất âm thầm."""
    tid, real, fakes, keep, geo = synth_target_static
    fakes = dict(fakes)
    fakes["DF"] = C.Video("071_DF", "071", "train", "DF",
                            write_wh(tmp_path / "DF_short.avi", 40, lambda i: static_frame(i, True)))
    rows, drops = R.build_aug_target(tid, real, fakes, keep, geo, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    late = [f for f in keep if f >= 40]
    assert late
    short = [d for d in drops if d["reason"] == "fake_short"]
    assert sorted(d["frame_idx"] for d in short) == late and {(d["method"], d["kind"]) for d in short} == {("DF", "rep")}
    nrep = len([r for r in rows if r["kind"] == "rep"])
    nfd = len([d for d in drops if d["kind"] == "rep" and d["level"] == "frame"])
    assert nrep + nfd == 5 * len(keep)


def test_rep_visibility_independent_of_r(tmp_path, cfg):
    """Fake khác real vừa phải (miệng 100 → 118): ΔE nội dung > tau nhưng sau paste với r = 0.25 thì < tau.
    Đo trên nội dung → rep r = 0.25 vẫn được giữ (phân bố r không bị lệch theo nhãn)."""
    real_p = write_wh(tmp_path / "real_m.avi", 60, lambda i: np.full((128, 128, 3), 100, np.uint8))
    real = C.Video("071", "071", "train", "real", real_p)

    def fk(i):
        fr = np.full((128, 128, 3), 100, np.uint8)
        fr[80:96, 48:80] = 118
        return fr
    fakes = {m: C.Video(f"071_{m}", "071", "train", m, write_wh(tmp_path / f"{m}_m.avi", 60, fk))
             for m in FAKE_METHODS}
    raw = C.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    rows, drops = R.build_aug_target("071", real, fakes, raw.keep, geo_of(raw), cfg, FakeParser(), PARAMS_SYNTH,
                                       tmp_path / "o")
    reps = [r for r in rows if r["kind"] == "rep"]
    assert reps and any(r["r"] == 0.25 for r in reps)
    assert all(r["de_vis"] >= PARAMS_SYNTH["tau"] for r in reps)
    assert "invisible" not in {d["reason"] for d in drops}
