"""Test cho preprocess_ffpp.py (một file test duy nhất). Không import torch/retinaface/facexlib."""
import json
from pathlib import Path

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
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "Deepfakes" / "01_03.mp4")
    with pytest.raises(ValueError, match="khác split"):
        ppf.ffpp_videos(cfg)


def test_ffpp_videos_ok(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "01.mp4")
    touch(cfg.data_root / "Deepfakes" / "01_02.mp4")
    touch(cfg.data_root / "FaceShifter" / "03_04.mp4")
    got = {v.video_id: v for v in ppf.ffpp_videos(cfg)}
    assert got["01"].method == "real" and got["01"].split == "train"
    assert got["01_02"].method == "DF" and got["01_02"].tid == "01" and got["01_02"].split == "train"
    assert got["03_04"].method == "FSh" and got["03_04"].split == "val"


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


# ---------------- Task 2: video, chọn frame, crop SBI, save_224 ----------------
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


def test_save_224_shape(tmp_path):
    ppf.save_224(tmp_path / "sub" / "a.png", np.zeros((301, 257, 3), np.uint8))
    assert cv2.imread(str(tmp_path / "sub" / "a.png")).shape == (224, 224, 3)
    assert [p.name for p in (tmp_path / "sub").iterdir()] == ["a.png"]


def test_save_224_mask_nearest(tmp_path):
    m = np.zeros((100, 100), np.uint8)
    m[:, 50:] = 255
    ppf.save_224(tmp_path / "m.png", m, nearest=True)
    got = cv2.imread(str(tmp_path / "m.png"), cv2.IMREAD_UNCHANGED)
    assert got.shape == (224, 224) and set(np.unique(got)) == {0, 255}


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

    def __init__(self, no_face_pos=()):
        self.no_face_pos = set(no_face_pos)

    def detect_batch(self, imgs_bgr):
        return [[] if k in self.no_face_pos else [fd()] for k in range(len(imgs_bgr))]


def test_raw_video_outputs(tmp_path, synth_video, cfg):
    r = ppf.process_raw_video(ppf.Video("071", "071", "val", "real", synth_video), cfg, FakeDet(), tmp_path)
    assert len(r.keep) == 32 and len(r.rows) == 32
    assert set(r.rows[0]) == {"path", "split", "label", "method", "tid", "video_id", "frame_idx",
                              "crop_x0", "crop_y0", "crop_x1", "crop_y1", "src_w", "src_h", "det_score",
                              "face_px", "yaw", "eye_dist"}
    assert set(r.dets) == set(r.keep)
    assert r.rows[0]["path"] == f"raw/val/real/071/{r.keep[0]:05d}.png"
    assert cv2.imread(str(tmp_path / r.rows[0]["path"])).shape == (224, 224, 3)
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
                              "crop_x1", "crop_y1", "src_w", "src_h", "det_score", "face_px", "yaw"}
    assert r.rows[0]["source_dir"] == "Celeb-real" and r.rows[0]["label"] == 0
    assert r.rows[0]["path"].startswith("test/real/Celeb-real__id0_0000/")
    assert (tmp_path / r.rows[0]["path"]).exists()


def test_raw_video_celebdf_fake_label(tmp_path, synth_video, cfg):
    v = ppf.Video("Celeb-synthesis__id0_id1_0000", "id0", "test", "fake", synth_video)
    r = ppf.process_raw_video(v, cfg, FakeDet(), tmp_path, dataset="celebdf")
    assert r.rows[0]["label"] == 1 and r.rows[0]["source_dir"] == "Celeb-synthesis"
    assert r.rows[0]["path"].startswith("test/fake/Celeb-synthesis__id0_id1_0000/")
