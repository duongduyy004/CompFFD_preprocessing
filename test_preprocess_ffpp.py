"""Test cho preprocess_ffpp.py (một file test duy nhất). Không import torch/retinaface/facexlib."""
import dataclasses
import json
from pathlib import Path

import os
import numpy as np
import pytest

import preprocess_ffpp as ppf

HERE = Path(__file__).parent


def make_cfg(tmp_path, **kw):
    """Config tạm trỏ vào tmp_path (data_root/out_root/splits_dir)."""
    kw.setdefault("data_root", tmp_path / "data")
    kw.setdefault("out_root", tmp_path / "out")
    kw.setdefault("splits_dir", tmp_path / "splits")
    return ppf.Config(**kw)


def write_splits(d: Path, train, val=(), test=()):
    d.mkdir(parents=True, exist_ok=True)
    for name, pairs in (("train", train), ("val", val), ("test", test)):
        (d / f"{name}.json").write_text(json.dumps([list(p) for p in pairs]), encoding="utf-8")


def touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_load_splits_official():
    s = ppf.load_splits(HERE / "ffpp_splits")
    assert len(s) == 1000 and sum(v == "test" for v in s.values()) == 140


def test_load_splits_duplicate_id(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("02", "03")])
    with pytest.raises(ValueError):
        ppf.load_splits(tmp_path / "splits")


def test_split_fake_b_other_split(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path, methods=("DF",))
    touch(cfg.data_root / "original" / "01.mp4")
    touch(cfg.data_root / "Deepfakes" / "01_03.mp4")
    with pytest.raises(ValueError, match="khác split"):
        ppf.ffpp_videos(cfg)


def test_ffpp_videos_ok(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "01.mp4")
    touch(cfg.data_root / "Deepfakes" / "01_02.mp4")
    touch(cfg.data_root / "FaceShifter" / "03_04.mp4")
    for m, d in ppf.METHOD_DIRS.items():  # mọi method đều phải có video (thiếu → GateError)
        if m not in ("DF", "FSh"):
            touch(cfg.data_root / d / "01_02.mp4")
    got = {(v.video_id, v.method): v for v in ppf.ffpp_videos(cfg)}
    assert got["01", "real"].split == "train"
    assert got["01_02", "DF"].tid == "01" and got["01_02", "DF"].split == "train"
    assert got["03_04", "FSh"].split == "val"


def test_ffpp_videos_unknown_id(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "99.mp4")
    with pytest.raises(ValueError):
        ppf.ffpp_videos(cfg)


def test_item_seed_stable():
    assert ppf.item_seed("071", 5, "DF", "rep") == ppf.item_seed("071", 5, "DF", "rep")
    assert ppf.item_seed("071", 5, "DF", "rep") != ppf.item_seed("071", 5, "seam")


def test_load_config_example():
    cfg = ppf.load_config(HERE / "config.example.yaml")
    assert isinstance(cfg.data_root, Path) and cfg.celebdf_root is None
    assert cfg.blend_r == (0.25, 0.5, 0.75, 1, 1, 1) and cfg.methods == ("DF", "F2F", "FS", "NT", "FSh")
    assert cfg.n_keep == 32 and cfg.eye_dist_ref == 66.07


def test_load_config_unknown_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("data_root: a\nout_root: b\nsplits_dir: c\nbogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ppf.load_config(p)


# ---------------- Task 2: video, chọn frame, crop SBI, save_img ----------------
import cv2  # noqa: E402
import numpy as np  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


def _write_synth(path_stem: Path, n: int, size: int = 128):
    """Video n frame size x size; frame i có giá trị xám = 4*i (đủ margin chịu nén)."""
    for ext, fourcc in (("mp4", "mp4v"), ("avi", "MJPG")):
        p = path_stem.with_suffix("." + ext)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), 10, (size, size))
        if not w.isOpened():
            continue
        for i in range(n):
            w.write(np.full((size, size, 3), 4 * i, np.uint8))
        w.release()
        cap = cv2.VideoCapture(str(p))
        ok = cap.isOpened() and cap.grab()
        cap.release()
        if ok:
            return p
    pytest.skip("OpenCV build không ghi/đọc được video tổng hợp")


@pytest.fixture
def synth_video(tmp_path):
    """Video 60 frame 128x128 (đủ chứa mặt giả 100 px)."""
    return _write_synth(tmp_path / "synth", 60)


@pytest.fixture
def synth_video_10(tmp_path):
    """Video 10 frame, ít hơn min_keep."""
    return _write_synth(tmp_path / "synth10", 10)


def fd(w=100, h=100, x=10, y=10, yaw_off=0.0, score=0.99):
    box = np.array([x, y, x + w, y + h], float)
    kps = np.array([[x + w * .3, y + h * .4], [x + w * .7, y + h * .4], [x + w * (.5 + yaw_off), y + h * .6],
                    [x + w * .35, y + h * .8], [x + w * .65, y + h * .8]], float)
    return ppf.FaceDet(box, score, kps)


def test_crop_box_sbi():
    assert ppf.crop_box(np.array([100, 50, 180, 150.]), 640, 480) == (90, 37, 191, 163)


def test_crop_box_clamped():
    assert ppf.crop_box(np.array([2, 3, 60, 90.]), 64, 80) == (0, 0, 64, 80)


def test_select_frames_rules(cfg):
    dets = {i: [fd()] for i in range(48)}
    for i in range(10):
        dets[i] = [fd(w=50, h=50)]
    keep, why = ppf.select_frames(dets, cfg)
    assert len(keep) == 32 and why[0] == "small_face" and set(why) == set(range(48))
    assert all(why[i] == "ok" for i in keep) and keep == sorted(keep)
    assert sum(v == "not_selected" for v in why.values()) == 6


def test_select_frames_too_few(cfg):
    dets = {i: [fd()] if i < 10 else [] for i in range(48)}
    keep, why = ppf.select_frames(dets, cfg)
    assert keep == [] and why[0] == "ok" and why[20] == "no_face"


def test_judge_face_reasons(cfg):
    assert ppf.judge_face([], cfg) == (None, "no_face")
    assert ppf.judge_face([fd(), fd(w=60, h=60, x=200)], cfg)[1] == "second_face"
    d, r = ppf.judge_face([fd(), fd(w=20, h=20, x=200)], cfg)
    assert r == "ok" and d is not None
    assert ppf.judge_face([fd(w=70, h=70)], cfg)[1] == "small_face"
    assert ppf.judge_face([fd(yaw_off=0.45)], cfg)[1] == "yaw"


def test_select_candidates_keep_evenly():
    assert ppf.select_candidates(10, 48) == list(range(10))
    c = ppf.select_candidates(300, 48)
    assert len(c) == 48 and c[0] == 0 and c[-1] == 299
    assert ppf.keep_evenly([5, 6], 32) == [5, 6]
    k = ppf.keep_evenly(list(range(48)), 32)
    assert len(k) == 32 and k[0] == 0 and k[-1] == 47


def test_save_img_native_jpeg(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (301, 257, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    ppf.save_img(tmp_path / "sub" / "a.jpg", img, 95)
    got = cv2.imread(str(tmp_path / "sub" / "a.jpg"))
    assert got.shape == (301, 257, 3)
    assert np.abs(got.astype(int) - img).mean() < 2.0
    assert [p.name for p in (tmp_path / "sub").iterdir()] == ["a.jpg"]


def test_save_img_deterministic(tmp_path):
    img = np.full((50, 60, 3), 120, np.uint8)
    ppf.save_img(tmp_path / "a.jpg", img, 95)
    ppf.save_img(tmp_path / "b.jpg", img, 95)
    assert (tmp_path / "a.jpg").read_bytes() == (tmp_path / "b.jpg").read_bytes()


def test_save_mask_lossless(tmp_path):
    m = np.zeros((100, 70), np.uint8)
    m[:, 35:] = 255
    ppf.save_mask(tmp_path / "m.png", m)
    got = cv2.imread(str(tmp_path / "m.png"), cv2.IMREAD_UNCHANGED)
    assert got.shape == (100, 70) and np.array_equal(got, m)
    assert [p.name for p in tmp_path.iterdir()] == ["m.png"]


def test_read_frames_sequential(synth_video):
    assert ppf.count_frames(synth_video) == 60
    fr = ppf.read_frames(synth_video, [0, 30, 59])
    assert set(fr) == {0, 30, 59}
    for i in fr:
        assert abs(int(fr[i].mean()) - 4 * i) <= 6
    with pytest.raises(IndexError):
        ppf.read_frames(synth_video, [60])


def test_adapters_exist_without_torch():
    assert callable(getattr(ppf.RetinaFaceSBI, "detect_batch"))
    assert callable(getattr(ppf.BiSeNetParser, "parse"))
    assert ppf.FACE >= ppf.EYES | ppf.NOSE | ppf.MOUTH
    assert ppf.OCCLUDERS == {6, 17, 18}


def test_faces_from_jsons_filters_invalid():
    lm = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    items = [
        {"bbox": [10, 20, 110, 140], "score": 0.99, "landmarks": lm},
        {"bbox": [], "score": 0.9, "landmarks": lm},
        {"bbox": [1, 2, 3, 4], "score": -1, "landmarks": lm},
        {"score": 0.9, "landmarks": lm},
    ]
    got = ppf._faces_from_jsons(items)
    assert len(got) == 1 and got[0].kps.shape == (5, 2) and got[0].box.tolist() == [10, 20, 110, 140]
    assert ppf._faces_from_jsons([]) == [] and ppf._faces_from_jsons(None) == []


class FakeDet:
    """Detector giả: mặt cố định (100 px, chính diện), trừ các vị trí trong batch ở `no_face_pos` (trả []).

    Khóa theo vị trí trong batch (= thứ tự ứng viên) nên không phụ thuộc nội dung frame sau nén codec.
    """

    def __init__(self, no_face_pos=(), face=None):
        self.no_face_pos = set(no_face_pos)
        self.face = face if face is not None else fd()

    def detect_batch(self, imgs_bgr):
        return [[] if k in self.no_face_pos else [self.face] for k in range(len(imgs_bgr))]


def test_raw_video_outputs(tmp_path, synth_video, cfg):
    r = ppf.process_raw_video(ppf.Video("071", "071", "val", "real", synth_video), cfg, FakeDet(), tmp_path)
    assert len(r.keep) == 32 and len(r.rows) == 32
    assert set(r.rows[0]) == {"path", "split", "label", "method", "tid", "video_id", "frame_idx",
                              "crop_x0", "crop_y0", "crop_x1", "crop_y1", "src_w", "src_h", "det_score",
                              "face_px", "yaw", "eye_dist", "w", "h", "jpeg_q"}
    assert set(r.dets) == set(r.keep)
    r0 = r.rows[0]
    assert r0["path"] == f"raw/val/real/071/{r.keep[0]:05d}.jpg"
    assert cv2.imread(str(tmp_path / r0["path"])).shape[:2] == (r0["crop_y1"] - r0["crop_y0"], r0["crop_x1"] - r0["crop_x0"])
    assert (r0["w"], r0["h"], r0["jpeg_q"]) == (r0["crop_x1"] - r0["crop_x0"], r0["crop_y1"] - r0["crop_y0"], 95)
    assert r.rows[0]["label"] == 0 and r.rows[0]["src_w"] == 128
    assert r.rows[0]["face_px"] == pytest.approx(100.0)
    assert r.rows[0]["eye_dist"] == pytest.approx(40.0, abs=1e-3)
    # video sạch: not_selected không phải drop
    assert r.drops == []


def test_raw_video_no_face_drops(tmp_path, synth_video, cfg):
    cands = ppf.select_candidates(60, cfg.n_candidates)
    marked = [0, 5, 20]
    r = ppf.process_raw_video(ppf.Video("071_054", "071", "val", "DF", synth_video), cfg, FakeDet(marked), tmp_path)
    want = sorted(cands[k] for k in marked)
    assert r.rows[0]["label"] == 1
    assert [d["frame_idx"] for d in r.drops] == want
    assert all(d["reason"] == "no_face" and d["level"] == "frame" and d["kind"] == "" for d in r.drops)
    assert not set(want) & set(r.keep) and len(r.keep) == 32


def test_raw_video_short_fake(tmp_path, synth_video_10, cfg):  # 10 frame < min_keep
    r = ppf.process_raw_video(ppf.Video("071_054", "071", "val", "DF", synth_video_10), cfg, FakeDet(), tmp_path)
    assert r.rows == [] and r.keep == [] and r.dets == {} and r.drops[-1]["reason"] == "too_few_frames"
    assert r.drops[-1]["level"] == "video" and r.drops[-1]["frame_idx"] == -1


def test_raw_video_unreadable(tmp_path, cfg):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    r = ppf.process_raw_video(ppf.Video("1", "1", "train", "real", bad), cfg, FakeDet(), tmp_path)
    assert r.rows == [] and r.keep == [] and r.dets == {}
    assert [d["reason"] for d in r.drops] == ["too_few_frames"]


def test_raw_video_celebdf(tmp_path, synth_video, cfg):
    v = ppf.Video("Celeb-real__id0_0000", "id0", "test", "real", synth_video)
    r = ppf.process_raw_video(v, cfg, FakeDet(), tmp_path, dataset="celebdf")
    assert set(r.rows[0]) == {"path", "label", "source_dir", "video_id", "frame_idx", "crop_x0", "crop_y0",
                              "crop_x1", "crop_y1", "src_w", "src_h", "det_score", "face_px", "yaw", "w", "h", "jpeg_q"}
    assert r.rows[0]["path"].endswith(".jpg") and set(r.rows[0]) == set(ppf.CELEB_COLS)
    assert r.rows[0]["source_dir"] == "Celeb-real" and r.rows[0]["label"] == 0
    assert r.rows[0]["path"].startswith("test/real/Celeb-real__id0_0000/")
    assert (tmp_path / r.rows[0]["path"]).exists()


def test_raw_video_celebdf_fake_label(tmp_path, synth_video, cfg):
    v = ppf.Video("Celeb-synthesis__id0_id1_0000", "id0", "test", "fake", synth_video)
    r = ppf.process_raw_video(v, cfg, FakeDet(), tmp_path, dataset="celebdf")
    assert r.rows[0]["label"] == 1 and r.rows[0]["source_dir"] == "Celeb-synthesis"
    assert r.rows[0]["path"].startswith("test/fake/Celeb-synthesis__id0_id1_0000/")


# ---------------- Task 5: vùng, ΔE, nền, lệch pha ----------------
@pytest.fixture
def parse_synth():
    """Bản đồ nhãn 128x128 tổng hợp: mặt elip (da=1), hai mắt (4,5), mũi (10), miệng (11-13)."""
    p = np.zeros((128, 128), np.uint8)
    cv2.ellipse(p, (64, 64), (40, 50), 0, 0, 360, 1, -1)
    cv2.circle(p, (48, 50), 5, 4, -1)
    cv2.circle(p, (80, 50), 5, 5, -1)
    p[60:76, 57:71] = 10
    p[84:92, 52:76] = 12
    return p


def test_frame_lagged_static_scene():
    assert not ppf.frame_lagged(np.array([1.0, 1.0, 1.1, 1.2, 1.1, 1.0, 1.0]), 0.5)


def test_frame_lagged_offset():
    assert ppf.frame_lagged(np.array([3.0, 0.4, 3.0, 3.0, 3.0, 3.0, 3.0]), 0.5)


def test_pair_lagged():
    assert ppf.pair_lagged([True, True, False], 0.5)
    assert not ppf.pair_lagged([True, False], 0.5)
    assert not ppf.pair_lagged([], 0.5)


def test_geo_iou_identical(parse_synth):
    assert ppf.geo_iou(parse_synth, parse_synth, "nose", 60.0) == 1.0


def test_odd_scaled():
    assert ppf.odd_scaled(25, 2.0) == 51 and ppf.odd_scaled(5, 0.3) == 3
    assert ppf.odd_scaled(5, 1.0) == 5 and ppf.odd_scaled(19, 1.0) == 19


def test_scale_px(cfg):
    assert ppf.scale_px(66.07, cfg) == pytest.approx(1.0)


def test_delta_e_identical_zero():
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    de = ppf.delta_e(img, img, 1.0)
    assert de.dtype == np.float32 and de.shape == (32, 32) and not de.any()


def test_dm_mask_float_threshold_and_blob():
    de = np.zeros((60, 60), np.float32)
    de[10:30, 10:30] = 5.0   # khối lớn
    de[45:47, 45:47] = 5.0   # khối nhỏ bị loại
    m = ppf.dm_mask(de, 2.0, 1.0)
    assert m[20, 20] and not m[45, 45]
    assert not ppf.dm_mask(de, 6.0, 1.0).any()  # ngưỡng theo ΔE float, không nhân 4


def test_build_regions_synth(parse_synth):
    rm = ppf.build_regions(parse_synth, parse_synth, 32.0, make_cfg_default())
    for r in ("eyes", "nose", "mouth", "skin"):
        assert not rm.lost[r], r
        assert (rm.labels == ppf.REGION_ID[r]).any(), r


def make_cfg_default():
    return ppf.Config(**{f.name: f.default for f in dataclasses.fields(ppf.Config)
                         if f.default is not dataclasses.MISSING}) if False else ppf_cfg()


def ppf_cfg():
    import tempfile
    return make_cfg(Path(tempfile.mkdtemp()))


def test_background_mask_excludes_hull(parse_synth, cfg):
    hull = ppf.face_hull(parse_synth)
    bg = ppf.background_mask(hull, cfg)
    assert not (bg & hull).any() and bg[0, 0]


def test_ctx_box_double_and_clamp():
    assert ppf.ctx_box((40, 40, 60, 60), 100, 100, 2.0) == (30, 30, 70, 70)
    x0, y0, x1, y1 = ppf.ctx_box((0, 0, 40, 40), 100, 100, 2.0)
    assert (x0, y0) == (0, 0) and x1 <= 100 and y1 <= 100 and x1 > 40


# ---------- Task 6: mask và ghép ----------

def disk(h, w, center, radius):
    yy, xx = np.ogrid[:h, :w]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def test_soft_mask_keeps_blotchy_m0(cfg):  # TEST BẮT BUỘC 1 của file chốt
    rng0 = np.random.default_rng(0)
    region = disk(224, 224, center=(112, 112), radius=40)
    m0 = region & (rng0.random((224, 224)) < 0.4)  # lốm đốm 40%
    for seed in range(20):
        M, p = ppf.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        assert ppf.mask_frac_final(M, p["r"]) >= 0.5 * m0.mean()


def test_soft_mask_range_and_params(cfg):
    region = disk(224, 224, (112, 112), 40)
    m0 = region & (np.random.default_rng(0).random((224, 224)) < 0.4)
    for seed in range(5):
        M, p = ppf.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        assert M.dtype == np.float32 and M.min() >= 0 and M.max() <= p["r"] + 1e-6
        assert p["blur1_k"] % 2 == 1 and p["blur2_k"] % 2 == 1
        assert p["r"] in cfg.blend_r


def test_soft_mask_empty_m0(cfg):
    z = np.zeros((64, 64), bool)
    M, p = ppf.soft_mask(z, z, np.random.default_rng(0), cfg, s=1.0)
    assert M.max() == 0


def test_paste_identity():  # TEST BẮT BUỘC 2 (phần 1)
    img = np.random.default_rng(1).integers(0, 256, (50, 60, 3), np.uint8)
    M = np.random.default_rng(2).random((50, 60)).astype(np.float32)
    assert np.array_equal(ppf.paste(img, img, M), img)


def test_paste_full_mask_gives_src():  # TEST BẮT BUỘC 2 (phần 2)
    a, b = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 200, np.uint8)
    assert np.array_equal(ppf.paste(a, b, np.ones((8, 8), np.float32)), b)


def test_sample_regions_none_eligible(cfg):
    assert ppf.sample_regions({}, 100, np.random.default_rng(0), cfg) is None


def test_sample_regions_order_and_threshold(cfg):
    areas = {"skin": 500, "eyes": 300, "mouth": 200}
    for seed in range(30):
        got = ppf.sample_regions(areas, 100, np.random.default_rng(seed), cfg)
        assert got is not None
        assert list(got) == [r for r in ppf.SAMPLE_REGIONS if r in got]
    assert ppf.sample_regions(areas, 5000, np.random.default_rng(0), cfg) is None


def test_region_areas():
    lab = np.zeros((10, 10), np.uint8)
    lab[:3] = ppf.REGION_ID["eyes"]
    lab[3:6] = ppf.REGION_ID["skin"]
    lab[6:] = ppf.IGNORE
    dm = np.zeros((10, 10), bool)
    dm[:2] = True
    dm[6:] = True
    assert ppf.region_areas(lab, dm) == {"eyes": 20}


def test_erode_mask_thr_too_large_returns_m0(cfg):
    cfg2 = dataclasses.replace(cfg, erode_p=1.0)
    m0 = disk(100, 100, (50, 50), 30)
    out, k = ppf.erode_mask(m0, np.random.default_rng(0), cfg2, 1.0, thr_px=int(m0.sum()))
    assert k == 0 and np.array_equal(out, m0)
    out, k = ppf.erode_mask(m0, np.random.default_rng(0), cfg2, 1.0)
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
        M, p = ppf.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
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
        M, p = ppf.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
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
        M, p = ppf.soft_mask(m0, region, np.random.default_rng(seed), cfg, s=1.0)
        for (y, x) in strays:
            assert M[y - 7:y + 8, x - 7:x + 8].max() < 0.5 * p["r"]


# ---------------- Task 7: thống kê val và ngưỡng ----------------
def _entry(m, area, eye=66.07, size=100):
    """Entry regions tổng hợp: ΔE = 10 (uint8 40) trong khối area px, toàn ảnh nhãn skin."""
    de = np.zeros((size, size), np.uint8)
    de[:area // 10, :10] = 40
    lab = np.full((size, size), ppf.REGION_ID["skin"], np.uint8)
    return (m, de, lab, eye)


@pytest.fixture
def stats_synth():
    h = np.zeros(256, np.int64)
    h[20] = 100  # tau = 5.25 < 10
    # DF: 10 ca diện tích 40, 5 ca 60, 15 ca 90, 70 ca 200 -> fail 10/15/30% ở 0.5/0.75/1%
    areas = [40] * 10 + [60] * 5 + [90] * 15 + [200] * 70
    regs = [_entry("DF", a) for a in areas] + [_entry("FSh", 200) for _ in range(100)]
    return [{"tid": "001", "bg_hist": h, "pair_medians": {"DF": 1.0}, "reenc_median": 0.5, "regions": regs}]


def test_thresholds_rule(cfg, stats_synth):
    rates = ppf.fallback_rates(stats_synth, 5.0, cfg)
    assert rates[0.005]["DF"] == pytest.approx(0.10) and rates[0.0075]["DF"] == pytest.approx(0.15)
    assert rates[0.01]["DF"] == pytest.approx(0.30) and rates[0.01]["FSh"] == 0
    t = ppf.thresholds(stats_synth, cfg)
    assert t["min_mask_frac"] == 0.0075 and t["min_mask_frac_rule_met"]
    assert t["misaligned_thr"] == pytest.approx(3.0) and t["seam_bg_thr"] == pytest.approx(1.5)
    json.dumps(t)


def test_thresholds_rule_not_met(cfg):
    regs = [_entry("DF", 40) for _ in range(10)]
    t = ppf.thresholds([{"tid": "x", "bg_hist": np.eye(256, dtype=np.int64)[20] * 5, "pair_medians": {"DF": 1.0},
                         "reenc_median": 0.0, "regions": regs}], cfg)
    assert t["min_mask_frac"] == 0.005 and not t["min_mask_frac_rule_met"]


def test_tau_percentile(cfg):
    h = np.zeros(256)
    h[4] = 99
    h[40] = 1  # 99% ở bin 1.0–1.25
    t = ppf.thresholds([{"tid": "a", "bg_hist": h, "pair_medians": {"DF": 0.2}, "reenc_median": 0.1,
                         "regions": []}], cfg)
    assert t["tau"] == pytest.approx(1.25) and t["n_val_targets"] == 1


def test_thresholds_empty(cfg):
    with pytest.raises(ValueError):
        ppf.thresholds([], cfg)


def test_valstats_roundtrip(tmp_path, stats_synth):
    st = dict(stats_synth[0])
    st["regions"] = st["regions"][:3]
    ppf.save_valstats(tmp_path / "s" / "001.npz", st)
    got = ppf.load_valstats(tmp_path / "s" / "001.npz")
    assert got["tid"] == "001" and got["pair_medians"] == st["pair_medians"] and got["reenc_median"] == 0.5
    assert np.array_equal(got["bg_hist"], st["bg_hist"])
    for a, b in zip(got["regions"], st["regions"]):
        assert a[0] == b[0] and a[3] == b[3] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        assert a[1].dtype == np.uint8


class FakeParser:
    """Parser giả: nhãn cố định (mặt elip, mắt, mũi, miệng) resize nearest về cỡ từng ảnh vào."""

    def __init__(self):
        p = np.zeros((128, 128), np.uint8)
        cv2.ellipse(p, (64, 64), (40, 50), 0, 0, 360, 1, -1)
        cv2.circle(p, (48, 50), 5, 4, -1)
        cv2.circle(p, (80, 50), 5, 5, -1)
        p[60:76, 57:71] = 10
        p[84:92, 52:76] = 12
        self.p = p

    def parse(self, imgs_bgr):
        return [cv2.resize(self.p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                for im in imgs_bgr]


def _write_rect(path: Path, n: int, rect: bool, size: int = 128):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (size, size))
    for i in range(n):
        fr = np.full((size, size, 3), 100, np.uint8)
        if rect:
            fr[80:96, 48:80] = 255  # vùng miệng
        w.write(fr)
    w.release()
    return path


def test_val_target_stats_integration(tmp_path, cfg):
    rp = _write_rect(tmp_path / "real.avi", 60, False)
    fp = _write_rect(tmp_path / "fake.avi", 60, True)
    real = ppf.Video("071", "071", "val", "real", rp)
    fake = ppf.Video("071_002", "071", "val", "DF", fp)
    raw = ppf.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    st = ppf.val_target_stats("071", real, {"DF": fake}, raw.keep, raw.dets, cfg, FakeParser(), rp)
    assert set(st) == {"tid", "bg_hist", "pair_medians", "reenc_median", "regions"}
    assert st["bg_hist"].sum() > 0 and st["bg_hist"].dtype == np.int64
    assert st["pair_medians"]["DF"] == pytest.approx(0.0, abs=0.5) and st["reenc_median"] == pytest.approx(0.0)
    assert len(st["regions"]) == len(raw.keep)
    m, de, lab, eye = st["regions"][0]
    assert m == "DF" and de.dtype == np.uint8 and de.shape == lab.shape and eye == pytest.approx(40.0)
    assert de.max() > 0  # hình chữ nhật miệng tạo ΔE lớn
    p = cfg.out_root / "ffpp" / "_state" / "valstats" / "071.npz"
    assert p.exists() and len(ppf.load_valstats(p)["regions"]) == len(st["regions"])


# ---------- Task 8: nhánh tăng cường rep/seam ----------
def _write_mouth_video(path: Path, n: int, shift: int = 0, rect: bool = True, size: int = 128):
    """Video gray-ramp 4*i; fake = real (lệch `shift` frame) + hình chữ nhật sáng/tối vùng miệng."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (size, size))
    for i in range(n):
        g = min(4 * (i + shift), 255)
        fr = np.full((size, size, 3), g, np.uint8)
        if rect:
            fr[80:96, 48:80] = 255 if g < 128 else 0
        w.write(fr)
    w.release()
    return path


PARAMS_SYNTH = {"tau": 2.0, "misaligned_thr": 5.0, "seam_bg_thr": 1000.0, "min_mask_frac": 0.005}
FAKE_METHODS = ("DF", "F2F", "FS", "NT", "FSh")


@pytest.fixture
def synth_target(tmp_path, cfg):
    real_p = _write_mouth_video(tmp_path / "real.avi", 60, rect=False)
    real = ppf.Video("071", "071", "train", "real", real_p)
    fakes = {m: ppf.Video(f"071_{m}", "071", "train", m, _write_mouth_video(tmp_path / f"{m}.avi", 60))
             for m in FAKE_METHODS}
    raw = ppf.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    return ("071", real, fakes, raw.keep, raw.dets)


def _static_frame(i: int, rect: bool, every7: bool = False):
    fr = np.full((128, 128, 3), 100, np.uint8)
    if rect or (every7 and i % 7 == 3):
        fr[80:96, 48:80] = 255
    return fr


@pytest.fixture
def synth_target_static(tmp_path, cfg):
    """Real tĩnh (xám 100); riêng frame i % 7 == 3 có chữ nhật miệng → láng giềng đó thấy được khi dán seam.
    Fake tĩnh: real + chữ nhật miệng ở mọi frame."""
    real_p = _write_wh(tmp_path / "real_s.avi", 60, lambda i: _static_frame(i, False, every7=True))
    real = ppf.Video("071", "071", "train", "real", real_p)
    fakes = {m: ppf.Video(f"071_{m}", "071", "train", m, _write_wh(tmp_path / f"{m}_s.avi", 60,
                                                                    lambda i: _static_frame(i, True)))
             for m in FAKE_METHODS}
    raw = ppf.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    return ("071", real, fakes, raw.keep, raw.dets)


def test_choose_seam():
    assert ppf.choose_seam([], 9.0) == "no_neighbor"
    assert ppf.choose_seam([(1, 5, 12.0), (2, -7, 9.0)], 9.0) == "seam_visible"
    assert ppf.choose_seam([(1, 5, 4.0), (2, -7, 1.5), (3, 6, 1.5)], 9.0) == (2, -7, 1.5)


def test_aug_seam_min_visible(tmp_path, synth_target_static, cfg):
    rows, drops = ppf.build_aug_target(*synth_target_static, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    seams = [r for r in rows if r["kind"] == "seam"]
    assert seams and all(r["de_vis"] < PARAMS_SYNTH["tau"] for r in seams)
    # frame không có chữ nhật: không bao giờ lấy láng giềng có chữ nhật (thấy được)
    assert all((r["frame_idx"] + r["delta"]) % 7 != 3 for r in seams if r["frame_idx"] % 7 != 3)
    # có ít nhất một frame mà ứng viên đầu tiên là láng giềng có chữ nhật → chọn ứng viên sau
    assert any(r["tries"] > 1 for r in seams)


def test_aug_seam_visible_keeps_reps(tmp_path, synth_target, cfg):  # real ramp 4/frame: mọi láng giềng thấy được
    rows, drops = ppf.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    keep = synth_target[3]
    # chỉ seam có r nhỏ (phần dán bị làm mờ dưới tau) mới lọt; đa số láng giềng thấy được → seam_visible
    assert all(r["de_vis"] < PARAMS_SYNTH["tau"] for r in rows if r["kind"] == "seam")
    sd = [d for d in drops if d["kind"] == "seam"]
    assert {d["reason"] for d in sd} <= {"seam_visible", "no_mask", "small_mask"}
    vis_frames = {d["frame_idx"] for d in sd if d["reason"] == "seam_visible"}
    assert len(vis_frames) > len(keep) // 2
    rep_frames = {r["frame_idx"] for r in rows if r["kind"] == "rep"}
    assert vis_frames & rep_frames == vis_frames  # frame hỏng seam vẫn có rep
    nrep = len([r for r in rows if r["kind"] == "rep"])
    nfd = len([d for d in drops if d["kind"] == "rep" and d["level"] == "frame"])
    assert nrep > 0 and nrep + nfd == 5 * len(keep)
    assert "no_seam_pair" not in {d["reason"] for d in drops}


def test_aug_target_counts(tmp_path, synth_target_static, cfg):
    synth_target = synth_target_static
    keep = synth_target[3]
    rows, drops = ppf.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    reps = [r for r in rows if r["kind"] == "rep"]
    seams = [r for r in rows if r["kind"] == "seam"]
    fd_ = [d for d in drops if d["kind"] == "rep" and d["level"] == "frame"]
    assert {d["reason"] for d in fd_} <= {"small_mask", "no_mask", "invisible"}
    assert len(reps) + len(fd_) == 5 * len(keep)  # mẫu rep không mất âm thầm
    for d in fd_:  # mẫu bị bỏ thì không có file rep trên đĩa
        assert not (tmp_path / "o" / "aug" / "train" / "rep" / d["method"] / "071" / f"{d['frame_idx']:05d}.jpg").exists()
    assert len(seams) + len([d for d in drops if d["kind"] == "seam"]) == len(keep)
    assert all(r["label"] == 1 for r in reps) and all(r["label"] == 0 for r in seams)
    assert seams and all(5 <= abs(r["delta"]) <= 10 and 1 <= r["tries"] <= cfg.seam_tries for r in seams)
    assert all(r["delta"] == 0 and np.isnan(r["de_bg"]) for r in reps)
    r0 = reps[0]
    assert r0["path"].endswith(".jpg") and r0["mask_path"].endswith(".png") and r0["jpeg_q"] == 95
    im = cv2.imread(str(tmp_path / "o" / r0["path"]))
    mk = cv2.imread(str(tmp_path / "o" / r0["mask_path"]), cv2.IMREAD_UNCHANGED)
    assert im.shape[:2] == mk.shape == (r0["h"], r0["w"])
    assert r0["path"].startswith(f"aug/train/rep/{r0['method']}/071/")
    assert r0["mask_path"].startswith(f"aug/train/masks/rep_{r0['method']}/071/")
    assert seams[0]["path"].startswith("aug/train/seam/071/")
    assert set(r0) == {"path", "mask_path", "kind", "label", "tid", "video_id", "frame_idx", "method", "regions",
                       "k_reg", "r", "erode_k", "blur1_k", "blur2_k", "blur2_sigma", "m0_frac",
                       "mask_frac_final", "delta", "tries", "de_bg", "geo_min", "seed", "mask_tries",
                       "de_vis", "w", "h", "jpeg_q"}
    assert r0["seed"] == ppf.item_seed("071", r0["frame_idx"], r0["method"], "rep")
    assert not [d for d in drops if d["level"] == "video"]


def test_aug_no_neighbor_keeps_reps(tmp_path, synth_target_static, cfg):
    rows, drops = ppf.build_aug_target(*synth_target_static, cfg, FakeParser(),
                                       {**PARAMS_SYNTH, "seam_bg_thr": -1.0}, tmp_path / "o")
    assert not [r for r in rows if r["kind"] == "seam"] and [r for r in rows if r["kind"] == "rep"]
    assert "no_neighbor" in {d["reason"] for d in drops} and "no_seam_pair" not in {d["reason"] for d in drops}


def test_aug_lag_detected(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, dets = synth_target
    fakes = dict(fakes)
    fakes["NT"] = ppf.Video("071_NT", "071", "train", "NT",
                            _write_mouth_video(tmp_path / "NT_lag.avi", 58, shift=2))
    rows, drops = ppf.build_aug_target(tid, real, fakes, keep, dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    vd = [d for d in drops if d["level"] == "video"]
    assert [(d["method"], d["reason"], d["frame_idx"], d["kind"]) for d in vd] == [("NT", "lag", -1, "rep")]
    assert not [r for r in rows if r["method"] == "NT" and r["kind"] == "rep"]
    nrep = len([r for r in rows if r["kind"] == "rep"])
    nfd = len([d for d in drops if d["kind"] == "rep" and d["level"] == "frame"])
    assert nrep + nfd == 4 * len(keep)


def test_aug_deterministic(tmp_path, synth_target, cfg):
    r1, d1 = ppf.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "a")
    r2, d2 = ppf.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "b")
    assert repr(r1) == repr(r2) and d1 == d2  # repr: NaN != NaN
    p = next(r["path"] for r in r1 if r["kind"] == "rep")
    assert (tmp_path / "a" / p).read_bytes() == (tmp_path / "b" / p).read_bytes()


def test_aug_rejects_test_tid(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, dets = synth_target
    bad = ppf.Video(real.video_id, tid, "test", "real", real.path)
    with pytest.raises(ppf.GateError, match="train"):
        ppf.build_aug_target(tid, bad, fakes, keep, dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")


def test_seam_balance_synthetic():  # TEST BẮT BUỘC 3
    raw = {"real": 32, "fake": 160}
    aug = {"seam": 32, "rep": 160}
    f = ppf.seam_fraction(raw, aug)
    assert abs(f["real"] - f["fake"]) < 1e-9
    assert ppf.seam_fraction({"real": 0, "fake": 0}, {"seam": 0, "rep": 0}) == {"real": 0.0, "fake": 0.0}


# ---------- hướng A: bốc lại mask + cân bằng toàn cục ----------
def _bal_manifests(R, F, S, P, ntid=8):
    """MINH HỌA: manifest tổng hợp (không phải dữ liệu thật) để thử balance_aug."""
    raw = pd.DataFrame({"split": "train", "label": [0] * R + [1] * F,
                        "tid": [f"{i % ntid:03d}" for i in range(R)] + [f"{i % ntid:03d}" for i in range(F)]})
    seam = [{"kind": "seam", "tid": f"{i % ntid:03d}", "video_id": f"{i % ntid:03d}", "frame_idx": i, "method": "DF"}
            for i in range(S)]
    rep = [{"kind": "rep", "tid": f"{i % ntid:03d}", "video_id": f"{i % ntid:03d}", "frame_idx": i // 5,
            "method": FAKE_METHODS[i % 5]} for i in range(P)]
    return raw, pd.DataFrame(seam + rep)


def _frac(raw, aug):
    R, F = int((raw.label == 0).sum()), int((raw.label == 1).sum())
    S, P = int((aug.kind == "seam").sum()), int((aug.kind == "rep").sum())
    return S / (R + S), P / (F + P)


def _frac_by_tid(raw, aug):
    out = {}
    for t in sorted(set(raw.tid)):
        r, a = raw[raw.tid == t], aug[aug.tid == t]
        out[t] = _frac(r, a)
    return out


def test_balance_drops_seams_when_real_higher():
    raw, aug = _bal_manifests(96, 480, 57, 195)
    kept, drops = ppf.balance_aug(raw, aug)
    assert drops and {(d["reason"], d["kind"], d["level"], d["split"]) for d in drops} == {("balance", "seam", "sample", "train")}
    assert set(drops[0]) == set(ppf.DROP_COLS)
    assert (kept.kind == "rep").sum() == 195
    for t, (pr, pf) in _frac_by_tid(raw, kept).items():  # mỗi target: chênh ≤ 1 mẫu
        assert abs(pr - pf) <= 1 / 12, t
    # trong mỗi target, seam bị bỏ là những seam có seed "balance" nhỏ nhất
    dropped = {(d["tid"], d["frame_idx"]) for d in drops}
    for t in set(aug.tid):
        seeds = {(r.tid, r.frame_idx): ppf.item_seed(r.tid, r.frame_idx, "balance")
                 for r in aug[(aug.kind == "seam") & (aug.tid == t)].itertuples()}
        dk = [v for k, v in seeds.items() if k in dropped]
        kk = [v for k, v in seeds.items() if k not in dropped]
        if dk and kk:
            assert max(dk) <= min(kk)


def test_balance_drops_reps_when_fake_higher():
    raw, aug = _bal_manifests(96, 480, 20, 400)
    kept, drops = ppf.balance_aug(raw, aug)
    assert drops and {(d["reason"], d["kind"]) for d in drops} == {("balance", "rep")}
    assert {d["method"] for d in drops} <= set(FAKE_METHODS)
    assert (kept.kind == "seam").sum() == 20
    for t, (pr, pf) in _frac_by_tid(raw, kept).items():
        assert abs(pr - pf) <= 1 / 60, t


def test_balance_per_target_size_skew():
    """Target ít seam (mặt nhỏ) bị bớt rep; target nhiều seam bị bớt seam → seam/rep cùng phân bố target."""
    raw = pd.DataFrame({"split": "train", "label": [0] * 64 + [1] * 320,
                        "tid": ["A"] * 32 + ["B"] * 32 + ["A"] * 160 + ["B"] * 160})
    seam = [{"kind": "seam", "tid": "A", "video_id": "A", "frame_idx": i, "method": "DF"} for i in range(30)]
    seam += [{"kind": "seam", "tid": "B", "video_id": "B", "frame_idx": i, "method": "DF"} for i in range(4)]
    rep_ = [{"kind": "rep", "tid": t, "video_id": t, "frame_idx": i // 5, "method": FAKE_METHODS[i % 5]}
            for t in ("A", "B") for i in range(100)]
    aug = pd.DataFrame(seam + rep_)
    kept, drops = ppf.balance_aug(raw, aug)
    k = kept.groupby(["tid", "kind"]).size()
    assert k[("B", "rep")] == 4 * 160 // 32  # B: giữ P' = S·F/R = 20 rep
    assert k[("A", "seam")] == 100 * 32 // 160  # A: giữ S' = P·R/F = 20 seam
    assert k[("A", "rep")] == 100 and k[("B", "seam")] == 4


def test_balance_deterministic_and_idempotent():
    raw, aug = _bal_manifests(96, 480, 57, 195)
    k1, d1 = ppf.balance_aug(raw, aug)
    k2, d2 = ppf.balance_aug(raw, aug)
    assert d1 == d2 and k1.equals(k2)
    k3, d3 = ppf.balance_aug(raw, k1)
    assert d3 == [] and len(k3) == len(k1)
    raw, aug = _bal_manifests(96, 480, 20, 400)
    k1, d1 = ppf.balance_aug(raw, aug)
    k3, d3 = ppf.balance_aug(raw, k1)
    assert d3 == [] and len(k3) == len(k1)
    e, de = ppf.balance_aug(raw, aug.iloc[0:0])
    assert de == [] and len(e) == 0


def test_rep_mask_retry(tmp_path, synth_target, cfg):
    import dataclasses
    pr = {**PARAMS_SYNTH, "min_mask_frac": 0.015}  # sát ngưỡng: lần bốc đầu thường small_mask
    r1, _ = ppf.build_aug_target(*synth_target, dataclasses.replace(cfg, mask_tries=1), FakeParser(), pr, tmp_path / "a")
    r5, _ = ppf.build_aug_target(*synth_target, dataclasses.replace(cfg, mask_tries=5), FakeParser(), pr, tmp_path / "b")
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


def test_aug_empty_background_fails_seam(tmp_path, synth_target, cfg):
    rows, drops = ppf.build_aug_target(*synth_target, cfg, _EmptyBgParser(), PARAMS_SYNTH, tmp_path / "o")
    assert not [r for r in rows if r["kind"] == "seam"] and [r for r in rows if r["kind"] == "rep"]
    reasons = {d["reason"] for d in drops}
    assert "no_neighbor" in reasons and "no_seam_pair" not in reasons
    assert not [d for d in drops if d["level"] == "video"]  # không method nào bị bỏ vì lag/misaligned


def test_read_frames_crop(synth_video):
    full = ppf.read_frames(synth_video, [3, 7])
    cr = ppf.read_frames(synth_video, [3, 7], crop={7: (10, 20, 50, 60)})
    assert np.array_equal(cr[3], full[3]) and cr[3].shape == full[3].shape
    assert cr[7].shape == (40, 40, 3) and np.array_equal(cr[7], full[7][20:60, 10:50])
    assert cr[7].base is None  # bản copy, không giữ cả frame


# ---------- Task 9: main, chạy tiếp, chốt kiểm, Celeb-DF ----------
import hashlib  # noqa: E402
import shutil  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pandas as pd  # noqa: E402

E2E_SPLITS = {"train": [("000", "001"), ("002", "003")], "val": [("100", "101"), ("102", "103")],
              "test": [("200", "201"), ("202", "203")]}


def _write_flat_mp4(path: Path, n: int, gray: int, rect: bool, size: int = 128):
    """Video tĩnh nền xám `gray` (mỗi id một mức → SHA-256 khác nhau); fake = real + chữ nhật sáng vùng miệng.

    Cảnh tĩnh: frame lân cận trùng nhau (seam có láng giềng ΔE nền 0), không lệch pha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (size, size))
    if not w.isOpened():
        pytest.skip("OpenCV build không ghi được mp4")
    fr = np.full((size, size, 3), gray, np.uint8)
    if rect:
        fr[80:96, 48:80] = 255
    for _ in range(n):
        w.write(fr)
    w.release()
    return path


def copy_reenc(src, dst, crf):
    """Reencoder giả: chép file (máy test không có ffmpeg)."""
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


@pytest.fixture
def synth_ffpp(tmp_path):
    """Cây FF++ tổng hợp: 2 cặp/split, original + 5 method cho cả hai chiều a_b, b_a; Celeb-DF 2 video."""
    data, splits = tmp_path / "data", tmp_path / "splits"
    write_splits(splits, **E2E_SPLITS)
    ids = [i for pairs in E2E_SPLITS.values() for p in pairs for i in p]
    gray = {i: 40 + 7 * k for k, i in enumerate(ids)}
    for pairs in E2E_SPLITS.values():
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                _write_flat_mp4(data / "original" / f"{x}.mp4", 40, gray[x], False)
                for d in ppf.METHOD_DIRS.values():
                    _write_flat_mp4(data / d / f"{x}_{y}.mp4", 40, gray[x], True)
    celeb = tmp_path / "celeb"
    _write_flat_mp4(celeb / "Celeb-real" / "id0_0000.mp4", 40, 150, False)
    _write_flat_mp4(celeb / "Celeb-synthesis" / "id0_id1_0000.mp4", 40, 150, True)
    (celeb / "List_of_testing_videos.txt").write_text(
        "1 Celeb-real/id0_0000.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n", encoding="utf-8")
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text("\n".join([f"data_root: '{data.as_posix()}'", f"out_root: '{tmp_path.as_posix()}'",
                               f"splits_dir: '{splits.as_posix()}'", f"celebdf_root: '{celeb.as_posix()}'",
                               "device: cpu", "n_candidates: 16", "n_keep: 8", "min_keep: 4", ""]),
                    encoding="utf-8")
    return SimpleNamespace(cfg=cfgp, root=tmp_path)


def _run(synth, *extra):
    return ppf.main(["--config", str(synth.cfg), *extra], det=FakeDet(), parser=FakeParser(), reencoder=copy_reenc)


def test_e2e_synthetic(tmp_path, synth_ffpp):
    assert _run(synth_ffpp) == 0
    raw = pd.read_parquet(tmp_path / "ffpp/manifest_raw.parquet")
    aug = pd.read_parquet(tmp_path / "ffpp/manifest_aug.parquet")
    assert set(raw.split) == {"train", "val", "test"} and set(aug.tid) <= set(raw[raw.split == "train"].tid)
    assert set(aug.kind) == {"rep", "seam"} and len(raw) == 72 * 8
    params = json.loads((tmp_path / "ffpp/params.json").read_text())
    assert params["tau"] > 0 and params["n_val_targets"] == 4
    assert {"config", "config_sha256", "stamp_sha256", "versions", "git_commit", "fallback"} <= set(params)
    assert params["versions"]["torch"] is None or isinstance(params["versions"]["torch"], str)
    assert (tmp_path / "ffpp/drops.parquet").exists() and (tmp_path / "ffpp/summary_grid.png").exists()
    summ = (tmp_path / "ffpp/summary.md").read_text(encoding="utf-8")
    assert "summary_grid.png" in summ and "pHash" in summ
    assert "sau cân bằng" in summ and "trước cân bằng" in summ
    assert "mask_tries" in aug.columns and (aug.mask_tries >= 1).all()
    tmpd = tmp_path / "ffpp/_state/tmp"
    assert not tmpd.exists() or not list(tmpd.iterdir())  # mp4 reenc tạm đã xóa
    cel = pd.read_parquet(tmp_path / "celebdf/manifest.parquet")
    assert set(cel.label) == {0, 1} and (tmp_path / "celebdf/drops.parquet").exists()
    h = hashlib.sha256((tmp_path / "ffpp/params.json").read_bytes()).hexdigest()
    assert h in (tmp_path / "celebdf/summary.md").read_text(encoding="utf-8")


def _imgs(root: Path) -> set:
    return {p.relative_to(root).as_posix() for sub in ("raw", "aug") for ext in ("*.jpg", "*.png")
            for p in (root / sub).rglob(ext)}


def test_resume_no_duplicates(tmp_path, synth_ffpp):
    assert _run(synth_ffpp) == 0
    ff = tmp_path / "ffpp"
    raw1 = pd.read_parquet(ff / "manifest_raw.parquet")
    aug1 = pd.read_parquet(ff / "manifest_aug.parquet")
    # giả lập target train chạy dở: mất .done, còn file thừa trong thư mục ảnh của nó
    (ff / "_state/train/000.done").unlink()
    ppf.save_img(ff / "aug/train/seam/000/09999.jpg", np.zeros((10, 10, 3), np.uint8), 95)
    ppf.save_img(ff / "raw/train/DF/000_001/09999.jpg", np.zeros((10, 10, 3), np.uint8), 95)
    (ff / "aug/train/seam/000/00001.tmp.jpg").write_bytes(b"x")  # file tạm sót lại
    assert _run(synth_ffpp) == 0
    raw2 = pd.read_parquet(ff / "manifest_raw.parquet")
    aug2 = pd.read_parquet(ff / "manifest_aug.parquet")
    assert len(raw2) == len(raw1) and raw2.path.is_unique and len(aug2) == len(aug1) and aug2.path.is_unique
    assert _imgs(ff) == set(raw2.path) | set(aug2.path) | set(aug2.mask_path)  # không thừa, không thiếu


def _fail_aug_002(monkeypatch):
    """Lỗi giữa chừng ở bước aug của target train 002 (v2: fake hỏng không còn làm lỗi cả target)."""
    orig = ppf.build_aug_target

    def bad(tid, *a, **k):
        if tid == "002":
            raise IOError("lỗi giả ở aug 002")
        return orig(tid, *a, **k)
    monkeypatch.setattr(ppf, "build_aug_target", bad)


def test_main_target_error_continues(tmp_path, synth_ffpp, monkeypatch):
    _fail_aug_002(monkeypatch)
    assert _run(synth_ffpp) == 1
    err = json.loads((tmp_path / "ffpp/_state/errors/002.json").read_text(encoding="utf-8"))
    assert {"type", "message", "traceback"} <= set(err)
    raw = pd.read_parquet(tmp_path / "ffpp/manifest_raw.parquet")
    assert "002" not in set(raw.tid) and "000" in set(raw.tid)
    assert not (tmp_path / "ffpp/raw/train/real/002").exists()  # dọn phần dở của target lỗi
    assert _run(synth_ffpp) == 1  # không --retry-failed: bỏ qua target lỗi, vẫn báo mã 1


def test_main_workers_with_injected_models(synth_ffpp):
    with pytest.raises(ValueError, match="workers"):
        _run(synth_ffpp, "--workers", "2")


def _ok_raw():
    rows = []
    for sp, tid in (("train", "000"), ("val", "100"), ("test", "200")):
        rows += [(f"raw/{sp}/real/{tid}/{f:05d}.png", sp, 0, "real", tid, tid, f) for f in range(4)]
        rows += [(f"raw/{sp}/DF/{tid}_x/{f:05d}.png", sp, 1, "DF", tid, f"{tid}_x", f) for f in range(4)]
    return pd.DataFrame(rows, columns=["path", "split", "label", "method", "tid", "video_id", "frame_idx"])


def _ok_aug(n_seam=4, n_rep=4, tid="000"):
    rows = [{"kind": k, "tid": tid, "m0_frac": 0.1, "mask_frac_final": 0.09}
            for k, n in (("seam", n_seam), ("rep", n_rep)) for _ in range(n)]
    return pd.DataFrame(rows)


@pytest.fixture
def man_raw_leak():
    r = _ok_raw()
    extra = r[r.video_id == "100"].copy()
    extra["split"] = "test"
    return pd.concat([r, extra], ignore_index=True)


def test_final_checks_ok(cfg):
    ppf.final_checks(_ok_raw(), _ok_aug(), cfg, {})


def test_final_checks_leak(man_raw_leak, cfg):
    with pytest.raises(ppf.GateError, match="split"):
        ppf.final_checks(man_raw_leak, _ok_aug(), cfg, {})


def test_final_checks_aug_not_train(cfg):
    with pytest.raises(ppf.GateError, match="train"):
        ppf.final_checks(_ok_raw(), _ok_aug(tid="200"), cfg, {})


def test_final_checks_sha256(tmp_path, cfg):
    write_splits(cfg.splits_dir, train=[("000", "001")], test=[("200", "201")])
    hashes = {str(tmp_path / "original/000.mp4"): "ab", str(tmp_path / "Deepfakes/200_201.mp4"): "ab"}
    with pytest.raises(ppf.GateError, match="sha256"):
        ppf.final_checks(_ok_raw(), _ok_aug(), cfg, hashes)


def test_final_checks_mask_ratio(cfg):
    aug = _ok_aug()
    aug["mask_frac_final"] = 0.02
    with pytest.raises(ppf.GateError, match="mask"):
        ppf.final_checks(_ok_raw(), aug, cfg, {})


def test_final_checks_seam_imbalance(cfg):
    with pytest.raises(ppf.GateError, match="seam"):
        ppf.final_checks(_ok_raw(), _ok_aug(n_seam=1, n_rep=4), cfg, {})


def test_phash_near_duplicates():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ha, hb = ppf.phash64(a), ppf.phash64(b)
    assert isinstance(ha, np.uint64) and ha == ppf.phash64(a.copy()) and ha != hb
    got = ppf.near_duplicates({"t/0": ha, "t/1": hb}, {"x/0": ppf.phash64(a.copy())}, 8)
    assert ("t/0", "x/0", 0) in got and all(h <= 8 for _, _, h in got)


def test_celebdf_list_parse(tmp_path):
    n = iter(range(100))

    def write(s):
        p = tmp_path / f"l{next(n)}.txt"
        p.write_text(s, encoding="utf-8")
        return p
    ok = "1 Celeb-real/id0_0000.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n"  # nhãn file đảo toàn bộ
    vs = ppf.parse_celebdf_list(write(ok), tmp_path)
    assert [v.method for v in vs] == ["real", "fake"]
    assert vs[0].video_id == "Celeb-real__id0_0000" and vs[0].split == "test" and vs[0].tid == vs[0].video_id
    assert vs[1].path == tmp_path / "Celeb-synthesis/id0_id1_0000.mp4"
    same = "0 YouTube-real/00001.mp4\n1 Celeb-synthesis/id0_id1_0000.mp4\n"
    assert [v.method for v in ppf.parse_celebdf_list(write(same), tmp_path)] == ["real", "fake"]
    with pytest.raises(ValueError):
        ppf.parse_celebdf_list(write("Celeb-real/x.mp4\n"), tmp_path)
    with pytest.raises(ValueError):  # nhãn file lẫn lộn
        ppf.parse_celebdf_list(write("0 Celeb-real/a.mp4\n0 Celeb-synthesis/b.mp4\n"), tmp_path)


def test_celebdf_needs_params(synth_ffpp):
    cfg = ppf.load_config(synth_ffpp.cfg)
    with pytest.raises(ppf.GateError, match="params"):
        ppf.run_celebdf(cfg, FakeDet(), limit=None, workers=1, retry_failed=False)


# R16: các sửa mang theo
def test_ffpp_videos_empty_gate(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")])
    with pytest.raises(ppf.GateError, match="không tìm thấy video"):
        ppf.ffpp_videos(make_cfg(tmp_path))


def test_val_target_stats_rejects_train(synth_target, cfg):
    tid, real, fakes, keep, dets = synth_target
    with pytest.raises(ppf.GateError, match="val"):
        ppf.val_target_stats(tid, real, fakes, keep, dets, cfg, FakeParser(), real.path)


def test_thresholds_nonfinite_gate(cfg):
    with pytest.raises(ppf.GateError):
        ppf.thresholds([{"tid": "x", "bg_hist": np.eye(256, dtype=np.int64)[20], "pair_medians": {},
                         "reenc_median": 0.0, "regions": []}], cfg)


def test_read_frames_crop_too_small(synth_video):
    with pytest.raises(IOError):
        ppf.read_frames(synth_video, [3], crop={3: (100, 100, 200, 200)})  # frame chỉ 128x128


# ---------- Fix R17: .done có hash config/params, ngưỡng streaming, gate ----------
def _done_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def test_is_done_stamp(tmp_path):
    d = tmp_path / "x.done"
    st = {"stamp_sha256": "a", "params_sha256": "b"}
    assert not ppf._is_done(d, st)  # thiếu
    d.write_text("ok\n", encoding="utf-8")
    assert not ppf._is_done(d, st)  # định dạng cũ
    d.write_text("", encoding="utf-8")
    assert not ppf._is_done(d, st)  # rỗng
    d.write_text(json.dumps({"stamp_sha256": "a", "params_sha256": "c"}), encoding="utf-8")
    assert not ppf._is_done(d, st)  # params lệch
    d.write_text(json.dumps(st), encoding="utf-8")
    assert ppf._is_done(d, st) and ppf._is_done(d, {"stamp_sha256": "a"})


def test_params_change_rebuilds_train(tmp_path, synth_ffpp):
    assert _run(synth_ffpp) == 0
    ff = tmp_path / "ffpp"
    p1 = json.loads((ff / "params.json").read_text())
    # đổi dữ liệu val (fake lệch nền nhẹ +12 mức xám) và bỏ .done val → ngưỡng đổi
    ids = [i for pairs in E2E_SPLITS.values() for p in pairs for i in p]
    gray = {i: 40 + 7 * k for k, i in enumerate(ids)}  # như fixture synth_ffpp
    for a, b in [p for p in E2E_SPLITS["val"]] + [(b, a) for a, b in E2E_SPLITS["val"]]:
        for d in ppf.METHOD_DIRS.values():
            _write_flat_mp4(tmp_path / "data" / d / f"{a}_{b}.mp4", 40, gray[a] + 12, True)
        (ff / f"_state/val/{a}.done").unlink()
    stray = ff / "aug/train/seam/000/09999.jpg"
    ppf.save_img(stray, np.zeros((10, 10, 3), np.uint8), 95)
    assert _run(synth_ffpp) == 0
    p2 = json.loads((ff / "params.json").read_text())
    assert ppf.params_sha256(p2) != ppf.params_sha256(p1)
    for a, b in E2E_SPLITS["train"]:
        for t in (a, b):
            assert _done_json(ff / f"_state/train/{t}.done")["params_sha256"] == ppf.params_sha256(p2)
    assert not stray.exists()  # target train đã bị dọn và chạy lại
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    assert _imgs(ff) == set(pd.read_parquet(ff / "manifest_raw.parquet").path) | set(aug.path) | set(aug.mask_path)


def test_config_change_invalidates(tmp_path, synth_ffpp):
    assert _run(synth_ffpp) == 0
    ff = tmp_path / "ffpp"
    with open(synth_ffpp.cfg, "a", encoding="utf-8") as fh:
        fh.write("crop_margin_w: 0.13\n")  # trường ảnh hưởng nội dung (hộp crop)
    stray = ff / "raw/test/real/200/09999.jpg"
    ppf.save_img(stray, np.zeros((10, 10, 3), np.uint8), 95)
    assert _run(synth_ffpp) == 0
    sha = json.loads((ff / "params.json").read_text())["stamp_sha256"]
    assert sha == ppf.stamp_sha256(ppf.load_config(synth_ffpp.cfg))
    dones = list((ff / "_state").rglob("*.done")) + list((tmp_path / "celebdf/_state").rglob("*.done"))
    assert len(dones) == 12 + 2 and all(_done_json(d)["stamp_sha256"] == sha for d in dones)
    assert not stray.exists()


def test_gate_failure_writes_summary(tmp_path, synth_ffpp):
    with open(synth_ffpp.cfg, "a", encoding="utf-8") as fh:
        fh.write("seam_balance_max: -1.0\n")
    assert _run(synth_ffpp) == 2
    first = (tmp_path / "ffpp/summary.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("GATE FAILED:") and "seam" in first


def test_final_checks_aug_empty(cfg):
    with pytest.raises(ppf.GateError, match="aug"):
        ppf.final_checks(_ok_raw(), pd.DataFrame(columns=ppf.AUG_COLS), cfg, {})


def test_thresholds_streaming_equal(tmp_path, stats_synth, cfg):
    st2 = {"tid": "002", "bg_hist": np.eye(256, dtype=np.int64)[40] * 3, "pair_medians": {"DF": 2.0, "NT": 0.5},
           "reenc_median": 0.7, "regions": [_entry("NT", a) for a in (30, 90, 300)] + [_entry("DF", 50)]}
    stats = stats_synth + [st2]
    paths = []
    for s in stats:
        p = tmp_path / f"{s['tid']}.npz"
        ppf.save_valstats(p, s)
        paths.append(p)
    assert ppf.load_valstats(paths[0], regions=False)["regions"] == []
    assert ppf.thresholds_from_files(paths, cfg) == ppf.thresholds(stats, cfg)


def test_excluded_config_change_keeps_units(tmp_path, synth_ffpp):
    # lần 1 không có Celeb-DF; lần 2 bật celebdf_root và đổi phash_max_hamming → không đơn vị FF++ nào chạy lại
    lines = synth_ffpp.cfg.read_text(encoding="utf-8").splitlines()
    synth_ffpp.cfg.write_text("\n".join(x for x in lines if not x.startswith("celebdf_root")) + "\n", encoding="utf-8")
    assert _run(synth_ffpp) == 0
    ff = tmp_path / "ffpp"
    assert not (tmp_path / "celebdf").exists()
    before = {d: (d.stat().st_mtime_ns, d.read_bytes()) for d in (ff / "_state").rglob("*.done")}
    assert len(before) == 12
    synth_ffpp.cfg.write_text("\n".join(lines) + "\nphash_max_hamming: 7\n", encoding="utf-8")
    assert _run(synth_ffpp) == 0
    after = {d: (d.stat().st_mtime_ns, d.read_bytes()) for d in (ff / "_state").rglob("*.done")}
    assert after == before  # .done giữ nguyên (không chạy lại)
    assert (tmp_path / "celebdf/manifest.parquet").exists()
    assert ppf.STAMP_EXCLUDE <= {f.name for f in dataclasses.fields(ppf.Config)}


# ---------- Sửa theo review cuối ----------
def _tree_all_methods(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "01.mp4")
    for d in ppf.METHOD_DIRS.values():
        touch(cfg.data_root / d / "01_02.mp4")
    return cfg


def test_ffpp_videos_missing_method_dir(tmp_path):
    cfg = _tree_all_methods(tmp_path)
    assert ppf.video_counts(ppf.ffpp_videos(cfg)) == {"real": 1, **{m: 1 for m in ppf.METHOD_DIRS}}
    shutil.rmtree(cfg.data_root / "FaceShifter")
    with pytest.raises(ppf.GateError, match="FaceShifter"):
        ppf.ffpp_videos(cfg)


def test_ffpp_videos_empty_method_dir(tmp_path):
    cfg = _tree_all_methods(tmp_path)
    (cfg.data_root / "NeuralTextures" / "01_02.mp4").unlink()
    with pytest.raises(ppf.GateError, match="NeuralTextures"):
        ppf.ffpp_videos(cfg)


def test_ffpp_videos_missing_real_dir(tmp_path):
    cfg = _tree_all_methods(tmp_path)
    shutil.rmtree(cfg.data_root / "original")
    with pytest.raises(ppf.GateError, match="original"):
        ppf.ffpp_videos(cfg)


def test_reenc_frame_mismatch_isolated_error(tmp_path, synth_ffpp):
    def short_reenc(src, dst, crf):
        if Path(src).stem == "100":
            _write_flat_mp4(Path(dst), 20, 40, False)  # ngắn hơn real (40 frame)
        else:
            copy_reenc(src, dst, crf)
    rc = ppf.main(["--config", str(synth_ffpp.cfg)], det=FakeDet(), parser=FakeParser(), reencoder=short_reenc)
    assert rc == 1
    err = json.loads((tmp_path / "ffpp/_state/errors/100.json").read_text(encoding="utf-8"))
    assert err["type"] == "OSError" and "reenc" in err["message"]
    assert not (tmp_path / "ffpp/_state/errors/101.json").exists()
    params = json.loads((tmp_path / "ffpp/params.json").read_text())
    assert params["n_val_targets"] == 3  # target val khác vẫn chạy
    summ = (tmp_path / "ffpp/summary.md").read_text(encoding="utf-8")
    assert "reenc" in summ and "pair_all" in summ and "real=" not in summ and "| real |" in summ


def test_collect_broken_pool_no_error_files():
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    broken, pending = Future(), Future()
    broken.set_exception(BrokenProcessPool("chết"))
    finished = []
    with pytest.raises(ppf.WorkerCrash, match="BrokenProcessPool"):
        ppf._collect({broken: "u1", pending: "u2"}, lambda u, res: finished.append(u))
    assert finished == [] and pending.cancelled()  # không ghi lỗi cho đơn vị nào, future chờ bị hủy


def test_collect_normal_error_recorded():
    from concurrent.futures import Future
    f1, f2 = Future(), Future()
    f1.set_result({"type": "X", "message": "m", "traceback": ""})
    f2.set_result(None)
    got = []
    ppf._collect({f1: "a", f2: "b"}, lambda u, res: got.append((u, res is None)))
    assert sorted(got) == [("a", False), ("b", True)]


def test_main_worker_crash_exit_code_1(synth_ffpp, monkeypatch):
    def boom(*a, **k):
        raise ppf.WorkerCrash("worker crash (BrokenProcessPool) — rerun; consider --workers 1")
    monkeypatch.setattr(ppf, "run_ffpp", boom)
    assert _run(synth_ffpp) == 1


# ---------- v2: bù lệch F2F/NT (fake = real cắt giữa theo chiều rộng) ----------
def test_align_dx_and_cols():
    assert ppf.align_dx((720, 576), (704, 576)) == 8
    assert ppf.align_dx((720, 576), (720, 560)) is None
    assert ppf.align_cols((34, 0, 159, 123), 8, 176) == (0, 125)
    assert ppf.align_cols((0, 0, 100, 50), 8, 176) == (8, 100)  # 8 cột đầu ngoài khung fake
    assert ppf.align_cols((180, 0, 190, 50), 8, 176) == (0, 4)
    assert ppf.align_cols((185, 0, 190, 50), 8, 176) is None


def test_align_cols_negative_dx():
    assert ppf.align_cols((0, 0, 50, 10), -4, 120) == (0, 50)
    assert ppf.align_cols((100, 0, 130, 10), -4, 120) == (0, 16)


def _write_wh(path: Path, n: int, frame_fn):
    """Video MJPG n frame từ frame_fn(i) -> ảnh BGR (kích thước tùy ý)."""
    f0 = frame_fn(0)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (f0.shape[1], f0.shape[0]))
    for i in range(n):
        w.write(frame_fn(i))
    w.release()
    return path


def _offset_real_frame():
    fr = np.zeros((128, 192, 3), np.uint8)
    fr[:] = (40 + np.arange(192)).astype(np.uint8)[None, :, None]  # gradient ngang: lệch cột lộ ra ở ΔE nền
    return fr


def _offset_fake_frame(crop: bool):
    fr = _offset_real_frame()
    fr[80:96, 80:112] = 255  # vùng miệng theo toạ độ real
    return fr[:, 8:184].copy() if crop else fr


def _synth_offset(tmp_path, cfg, split, face_x=46):
    real_p = _write_wh(tmp_path / "real.avi", 60, lambda i: _offset_real_frame())
    real = ppf.Video("071", "071", split, "real", real_p)
    fakes = {m: ppf.Video(f"071_{m}", "071", split, m,
                          _write_wh(tmp_path / f"{m}.avi", 60, lambda i, c=(m == "F2F"): _offset_fake_frame(c)))
             for m in FAKE_METHODS}
    raw = ppf.process_raw_video(real, cfg, FakeDet(face=fd(x=face_x)), tmp_path / "raw_out")
    return ("071", real, fakes, raw.keep, raw.dets)


def test_aug_offset_f2f_kept(tmp_path, cfg):
    tgt = _synth_offset(tmp_path, cfg, "train")
    assert ppf.frame_size(tgt[2]["F2F"].path) == (176, 128)
    rows, drops = ppf.build_aug_target(*tgt, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert not [d for d in drops if d["level"] == "video"]
    assert not [d for d in drops if d["method"] == "F2F" and d["reason"] == "out_of_frame"]
    assert [r for r in rows if r["kind"] == "rep" and r["method"] == "F2F"]


def test_val_offset_bg_zero(tmp_path, cfg):
    tid, real, fakes, keep, dets = _synth_offset(tmp_path, cfg, "val")
    st = ppf.val_target_stats(tid, real, fakes, keep, dets, cfg, FakeParser(), real.path)
    assert st["pair_medians"]["F2F"] == pytest.approx(0.0, abs=0.5)
    assert len([r for r in st["regions"] if r[0] == "F2F"]) == len(keep)


def test_aug_size_mismatch(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, dets = synth_target
    fakes = dict(fakes)
    fakes["NT"] = ppf.Video("071_NT", "071", "train", "NT",
                            _write_wh(tmp_path / "NT_h.avi", 60, lambda i: np.full((96, 128, 3), 4 * i, np.uint8)))
    rows, drops = ppf.build_aug_target(tid, real, fakes, keep, dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    vd = [d for d in drops if d["level"] == "video"]
    assert [(d["method"], d["reason"], d["frame_idx"], d["kind"]) for d in vd] == [("NT", "size_mismatch", -1, "rep")]
    reps = {r["method"] for r in rows if r["kind"] == "rep"}
    assert "NT" not in reps and reps


def test_aug_offset_out_of_frame(tmp_path, cfg):
    tgt = _synth_offset(tmp_path, cfg, "train", face_x=0)  # hộp crop x0 = 0: 8 cột đầu không có trong fake F2F
    rows, drops = ppf.build_aug_target(*tgt, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert {d["reason"] for d in drops if d["method"] == "F2F"} == {"out_of_frame"}
    assert len([d for d in drops if d["method"] == "F2F"]) == len(tgt[3])
    assert not [r for r in rows if r["kind"] == "rep" and r["method"] == "F2F"]
    assert [r for r in rows if r["kind"] == "rep" and r["method"] == "DF"]


# ---------- v2: lỗi theo từng method ----------
def _garbage(path: Path) -> Path:
    path.write_bytes(np.random.default_rng(0).integers(0, 256, 1024, dtype=np.uint8).tobytes())
    return path


def test_val_stats_unreadable_method(tmp_path, cfg):
    rp = _write_rect(tmp_path / "real.avi", 60, False)
    real = ppf.Video("071", "071", "val", "real", rp)
    fakes = {"DF": ppf.Video("071_DF", "071", "val", "DF", _write_rect(tmp_path / "fake.avi", 60, True)),
             "FSh": ppf.Video("071_FSh", "071", "val", "FSh", _garbage(tmp_path / "FSh.avi"))}
    raw = ppf.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    st = ppf.val_target_stats("071", real, fakes, raw.keep, raw.dets, cfg, FakeParser(), rp)
    assert "FSh" not in st["pair_medians"] and "DF" in st["pair_medians"]
    assert {r[0] for r in st["regions"]} == {"DF"}


def test_aug_unreadable_method(tmp_path, synth_target, cfg):
    tid, real, fakes, keep, dets = synth_target
    fakes = dict(fakes)
    fakes["FSh"] = ppf.Video("071_FSh", "071", "train", "FSh", _garbage(tmp_path / "FSh_bad.avi"))
    rows, drops = ppf.build_aug_target(tid, real, fakes, keep, dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("FSh", "unreadable")]
    assert {r["method"] for r in rows if r["kind"] == "rep"} == {"DF", "F2F", "FS", "NT"}


# ---------- v2: rep phải thấy được ----------
def test_visible_de_basic():
    a = np.full((40, 40, 3), 100, np.uint8)
    b = a.copy()
    b[10:30, 10:30] = 200
    M = np.zeros((40, 40), np.float32)
    M[10:30, 10:30] = 1.0
    assert ppf.visible_de(a, b, M, 1.0, 0.0) > 20
    assert ppf.visible_de(a, a, M, 1.0, 0.0) == 0.0
    assert ppf.visible_de(a, b, np.zeros_like(M), 1.0, 0.0) == 0.0
    M2 = M * 0.2  # r = 0.25: vùng đo là M > 0.125 → vẫn là ô giữa
    assert ppf.visible_de(a, b, M2, 0.25, 0.0) > 20


def test_rep_visible_recorded(tmp_path, synth_target, cfg):
    rows, _ = ppf.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    reps = [r for r in rows if r["kind"] == "rep"]
    assert reps and all(r["de_vis"] >= PARAMS_SYNTH["tau"] for r in reps)


def test_rep_invisible_dropped(tmp_path, synth_target, cfg, monkeypatch):
    monkeypatch.setattr(ppf, "visible_de", lambda *a, **k: 0.0)
    rows, drops = ppf.build_aug_target(*synth_target, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert not [r for r in rows if r["kind"] == "rep"]
    fd_ = [d for d in drops if d["kind"] == "rep" and d["level"] == "frame"]
    assert fd_ and "invisible" in {d["reason"] for d in fd_}
    assert {d["reason"] for d in fd_} <= {"invisible", "no_mask", "small_mask"}  # lý do của lượt bốc cuối


# ---------- v2: lỗi nhỏ sau review ----------
def test_aug_zero_size_fake_is_unreadable(tmp_path, synth_target, cfg, monkeypatch):
    """Container mở được nhưng báo kích thước 0x0 (không có frame) → unreadable, không phải size_mismatch."""
    tid, real, fakes, keep, dets = synth_target
    orig = ppf.frame_size
    monkeypatch.setattr(ppf, "frame_size", lambda p: (0, 0) if Path(p) == Path(fakes["FSh"].path) else orig(p))
    rows, drops = ppf.build_aug_target(tid, real, fakes, keep, dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    assert [(d["method"], d["reason"]) for d in drops if d["level"] == "video"] == [("FSh", "unreadable")]


def test_aug_short_fake_frames_recorded(tmp_path, synth_target_static, cfg):
    """Fake ngắn hơn real: frame keep ≥ số frame fake được ghi drop fake_short, không mất âm thầm."""
    tid, real, fakes, keep, dets = synth_target_static
    fakes = dict(fakes)
    fakes["DF"] = ppf.Video("071_DF", "071", "train", "DF",
                            _write_wh(tmp_path / "DF_short.avi", 40, lambda i: _static_frame(i, True)))
    rows, drops = ppf.build_aug_target(tid, real, fakes, keep, dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
    late = [f for f in keep if f >= 40]
    assert late
    short = [d for d in drops if d["reason"] == "fake_short"]
    assert sorted(d["frame_idx"] for d in short) == late and {(d["method"], d["kind"]) for d in short} == {("DF", "rep")}
    nrep = len([r for r in rows if r["kind"] == "rep"])
    nfd = len([d for d in drops if d["kind"] == "rep" and d["level"] == "frame"])
    assert nrep + nfd == 5 * len(keep)


def test_summary_lists_new_video_drop_reasons(tmp_path, cfg):
    drops = pd.DataFrame([{"level": "video", "split": "train", "method": m, "tid": "071", "video_id": "071",
                           "frame_idx": -1, "kind": "rep", "reason": r}
                          for m, r in (("NT", "size_mismatch"), ("FSh", "unreadable"), ("DF", "lag"))])
    params = {"tau": 9.0, "misaligned_thr": 2.7, "seam_bg_thr": 3.0, "min_mask_frac": 0.0075,
              "min_mask_frac_rule_met": True, "n_val_targets": 1, "fallback": {}}
    ppf.write_ffpp_summary(tmp_path, pd.DataFrame(columns=ppf.RAW_COLS), pd.DataFrame(columns=ppf.AUG_COLS), drops,
                           params, [], [], 0, cfg)
    txt = (tmp_path / "summary.md").read_text(encoding="utf-8")
    sec = txt.split("## Cặp (tid, method) bị loại khỏi rep", 1)[1].split("\n## ", 1)[0]
    for t in ("071/NT/size_mismatch", "071/FSh/unreadable", "071/DF/lag"):
        assert t in sec


# ---------- v2 sau smoke: kiểm "thấy được" đo trên nội dung, trước khi dán ----------
def test_rep_visibility_independent_of_r(tmp_path, cfg):
    """Fake khác real vừa phải (miệng 100 → 118): ΔE nội dung > tau nhưng sau paste với r = 0.25 thì < tau.
    Đo trên nội dung → rep r = 0.25 vẫn được giữ (phân bố r không bị lệch theo nhãn)."""
    real_p = _write_wh(tmp_path / "real_m.avi", 60, lambda i: np.full((128, 128, 3), 100, np.uint8))
    real = ppf.Video("071", "071", "train", "real", real_p)

    def fk(i):
        fr = np.full((128, 128, 3), 100, np.uint8)
        fr[80:96, 48:80] = 118
        return fr
    fakes = {m: ppf.Video(f"071_{m}", "071", "train", m, _write_wh(tmp_path / f"{m}_m.avi", 60, fk))
             for m in FAKE_METHODS}
    raw = ppf.process_raw_video(real, cfg, FakeDet(), tmp_path / "raw_out")
    rows, drops = ppf.build_aug_target("071", real, fakes, raw.keep, raw.dets, cfg, FakeParser(), PARAMS_SYNTH,
                                       tmp_path / "o")
    reps = [r for r in rows if r["kind"] == "rep"]
    assert reps and any(r["r"] == 0.25 for r in reps)
    assert all(r["de_vis"] >= PARAMS_SYNTH["tau"] for r in reps)
    assert "invisible" not in {d["reason"] for d in drops}


def test_params_has_git_dirty(tmp_path, synth_ffpp):
    assert _run(synth_ffpp) == 0
    params = json.loads((tmp_path / "ffpp/params.json").read_text())
    assert "git_dirty" in params and params["git_dirty"] in (True, False, None)


# ---- thanh tiến trình (chỉ giao diện) ----


def test_progress_counts():
    c = ppf._ProgressCounts()
    assert c.postfix() == {"ok": 0, "lỗi": 0}
    seq = [None, None, {"type": "X", "message": "m"}, None, {"type": "Y", "message": "n"}]
    out = [c.add(r) for r in seq]
    assert out[0] == {"ok": 1, "lỗi": 0} and out[2] == {"ok": 2, "lỗi": 1}
    assert out[-1] == {"ok": 3, "lỗi": 2} and c.postfix() == out[-1]


class _FakeBar:
    """Thanh giả thay tqdm: ghi lại total và các lần update (bật cưỡng bức, không cần TTY)."""

    bars: list = []

    def __init__(self, *a, total=None, **kw):
        self.total, self.updates, self.disable = total, [], False
        _FakeBar.bars.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n=1):
        self.updates.append(n)

    def set_postfix(self, *a, **k):
        pass

    def refresh(self):
        pass

    @staticmethod
    def write(*a, **k):
        pass


@pytest.fixture
def fake_bars(monkeypatch):
    _FakeBar.bars = []
    monkeypatch.setattr(ppf, "tqdm", _FakeBar)
    return _FakeBar.bars


def test_unit_n_steps(synth_ffpp, monkeypatch):
    cfg = ppf.load_config(synth_ffpp.cfg)
    targets = ppf.ffpp_targets(ppf.ffpp_videos(cfg))
    steps = {s: {u.n_steps for u in ppf._target_units(cfg, targets[s], None, copy_reenc)} for s in targets}
    # 1 real + 5 fake; val/train thêm 1 bước hậu xử lý, test thì không
    assert steps == {"val": {7}, "train": {7}, "test": {6}}
    seen = []
    orig = ppf._run_units
    monkeypatch.setattr(ppf, "_run_units", lambda units, *a, **k: (seen.append(units), orig(units, *a, **k))[1])
    assert _run(synth_ffpp, "--no-progress") == 0
    celeb = [u for us in seen for u in us if u.kind == "celebdf"]
    assert len(celeb) == 2 and {u.n_steps for u in celeb} == {1}


def test_progress_ticks_total(synth_ffpp, fake_bars):
    assert _run(synth_ffpp) == 0
    assert len(fake_bars) == 4  # val, test, train, celebdf
    for b in fake_bars:
        assert sum(b.updates) == b.total and b.total > 0
        assert set(b.updates) == {1}  # mọi bước đến từ _tick, không cần bù
    assert ppf._PROGRESS_CB is None  # đã khôi phục


def test_progress_topup_on_error(tmp_path, synth_ffpp, fake_bars, monkeypatch):
    _fail_aug_002(monkeypatch)  # target train 002 lỗi giữa chừng
    assert _run(synth_ffpp) == 1
    for b in fake_bars:
        assert sum(b.updates) == b.total
    train = fake_bars[2]
    assert train.total == 4 * 7  # 002 lỗi ở bước aug: bước thiếu được bù khi finish (bù nhiều bước: test_step_progress)
    assert ppf._PROGRESS_CB is None


def test_step_progress_ignores_late_ticks():
    bar = _FakeBar(total=3)
    u = ppf._Unit("a", "celebdf", (), Path("d"), Path("e"), False, {}, 3)
    p = ppf._StepProgress(bar, [u])
    p.tick("a")
    p.finish("a")  # bù 2 bước còn lại
    p.tick("a")  # tick muộn: bỏ qua
    p.tick("zzz")  # key lạ: bỏ qua
    assert sum(bar.updates) == 3


def test_e2e_progress_same_outputs(tmp_path, synth_ffpp):
    # lần 1: --no-progress ghi vào out_root gốc; lần 2: mặc định ghi vào out_root khác (cùng data/splits)
    out2 = tmp_path / "out2"
    out2.mkdir()
    cfg2 = tmp_path / "cfg2.yaml"
    txt = synth_ffpp.cfg.read_text(encoding="utf-8")
    cfg2.write_text(txt.replace(f"out_root: '{tmp_path.as_posix()}'", f"out_root: '{out2.as_posix()}'"),
                    encoding="utf-8")
    assert str(out2.as_posix()) in cfg2.read_text(encoding="utf-8")
    assert _run(synth_ffpp, "--no-progress") == 0
    assert ppf.main(["--config", str(cfg2)], det=FakeDet(), parser=FakeParser(), reencoder=copy_reenc) == 0
    for name in ("manifest_raw", "manifest_aug", "drops"):
        a = pd.read_parquet(tmp_path / f"ffpp/{name}.parquet")
        b = pd.read_parquet(out2 / f"ffpp/{name}.parquet")
        key = "path" if "path" in a.columns else list(a.columns)
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)


def test_quiet_model_load_silences_all_warnings():
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with ppf._quiet_model_load():
            warnings.warn("The parameter 'pretrained' is deprecated since 0.13", UserWarning)
            warnings.warn("Falling back to the old format < 1.6.", FutureWarning)
            warnings.warn("bất kỳ", DeprecationWarning)
        warnings.warn("ngoài khối nạp model", UserWarning)
    assert [str(w.message) for w in rec] == ["ngoài khối nạp model"]


def test_main_silences_warnings_unless_flag(monkeypatch, tmp_path):
    import warnings

    calls = []
    monkeypatch.setattr(ppf, "_silence_warnings", lambda: calls.append(1))
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    bad = tmp_path / "missing.yaml"
    with pytest.raises(Exception):
        ppf.main(["--config", str(bad), "--no-progress"])
    assert calls == [1] and os.environ.get("PYTHONWARNINGS") == "ignore"
    calls.clear()
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    with pytest.raises(Exception):
        ppf.main(["--config", str(bad), "--no-progress", "--show-warnings"])
    assert calls == [] and "PYTHONWARNINGS" not in os.environ
