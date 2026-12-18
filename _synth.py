"""Dữ liệu và model giả cho test (không cần torch/GPU): video tổng hợp, detector/parser giả."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import common as C

HERE = Path(__file__).parent
FAKE_METHODS = ("DF", "F2F", "FS", "NT", "FSh")
PARAMS_SYNTH = {"tau": 2.0, "misaligned_thr": 5.0, "region_frac": 0.1}


def make_cfg(tmp_path, **kw):
    kw.setdefault("data_root", tmp_path / "data")
    kw.setdefault("out_root", tmp_path / "out")
    kw.setdefault("splits_dir", tmp_path / "splits")
    return C.Config(**kw)


def tmp_cfg(**kw):
    return make_cfg(Path(tempfile.mkdtemp()), **kw)


def write_splits(d: Path, train, val=(), test=()):
    d.mkdir(parents=True, exist_ok=True)
    for name, pairs in (("train", train), ("val", val), ("test", test)):
        (d / f"{name}.json").write_text(json.dumps([list(p) for p in pairs]), encoding="utf-8")


def touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def write_synth(path_stem: Path, n: int, size: int = 128):
    """Video n frame size x size; frame i có giá trị xám = 4*i."""
    for ext, fourcc in (("mp4", "mp4v"), ("avi", "MJPG")):
        p = path_stem.with_suffix("." + ext)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*fourcc), 10, (size, size))
        if not w.isOpened():
            continue
        for i in range(n):
            w.write(np.full((size, size, 3), (4 * i) % 256, np.uint8))
        w.release()
        cap = cv2.VideoCapture(str(p))
        ok = cap.isOpened() and cap.grab()
        cap.release()
        if ok:
            return p
    pytest.skip("OpenCV build không ghi/đọc được video tổng hợp")


def write_wh(path: Path, n: int, frame_fn):
    """Video MJPG n frame từ frame_fn(i) -> ảnh BGR."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f0 = frame_fn(0)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (f0.shape[1], f0.shape[0]))
    for i in range(n):
        w.write(frame_fn(i))
    w.release()
    return path


def write_mouth_video(path: Path, n: int, shift: int = 0, rect: bool = True, size: int = 128):
    """Video gray-ramp 4*i; fake = real (lệch `shift` frame) + hình chữ nhật sáng/tối vùng miệng."""
    def fr(i):
        g = min(4 * (i + shift), 255)
        x = np.full((size, size, 3), g, np.uint8)
        if rect:
            x[80:96, 48:80] = 255 if g < 128 else 0
        return x
    return write_wh(path, n, fr)


def write_rect(path: Path, n: int, rect: bool, size: int = 128):
    def fr(i):
        x = np.full((size, size, 3), 100, np.uint8)
        if rect:
            x[80:96, 48:80] = 255
        return x
    return write_wh(path, n, fr)


def static_frame(i: int, rect: bool, every7: bool = False):
    fr = np.full((128, 128, 3), 100, np.uint8)
    if rect or (every7 and i % 7 == 3):
        fr[80:96, 48:80] = 255
    return fr


def fd(w=100, h=100, x=10, y=10, yaw_off=0.0, score=0.99):
    box = np.array([x, y, x + w, y + h], float)
    kps = np.array([[x + w * .3, y + h * .4], [x + w * .7, y + h * .4], [x + w * (.5 + yaw_off), y + h * .6],
                    [x + w * .35, y + h * .8], [x + w * .65, y + h * .8]], float)
    return C.FaceDet(box, score, kps)


class FakeDet:
    """Detector giả: mặt cố định (100 px, chính diện), trừ các vị trí trong batch ở `no_face_pos` (trả [])."""

    def __init__(self, no_face_pos=(), face=None):
        self.no_face_pos = set(no_face_pos)
        self.face = face if face is not None else fd()

    def detect_batch(self, imgs_bgr):
        return [[] if k in self.no_face_pos else [self.face] for k in range(len(imgs_bgr))]


def parse_map(size=128):
    p = np.zeros((size, size), np.uint8)
    cv2.ellipse(p, (64, 64), (40, 50), 0, 0, 360, 1, -1)
    cv2.circle(p, (48, 50), 5, 4, -1)
    cv2.circle(p, (80, 50), 5, 5, -1)
    p[60:76, 57:71] = 10
    p[84:92, 52:76] = 12
    return p


class FakeParser:
    """Parser giả: nhãn cố định (mặt elip, mắt, mũi, miệng) resize nearest về cỡ từng ảnh vào."""

    def __init__(self):
        self.p = parse_map()

    def parse(self, imgs_bgr):
        return [cv2.resize(self.p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                for im in imgs_bgr]


def geo_of(raw: C.RawResult) -> dict:
    """crop_geo {frame: (box, eye_dist)} từ kết quả process_raw_video (như đọc từ manifest_raw)."""
    out = {}
    for r in raw.rows:
        out[int(r["frame_idx"])] = ((r["crop_x0"], r["crop_y0"], r["crop_x1"], r["crop_y1"]), r["eye_dist"])
    return out


def target_from(tmp_path, cfg, real: C.Video, fakes: dict, det=None):
    raw = C.process_raw_video(real, cfg, det or FakeDet(), tmp_path / "raw_out")
    return (real.tid, real, fakes, raw.keep, geo_of(raw))


# ---- cây FF++ + Celeb-DF tổng hợp cho test end-to-end ----
E2E_SPLITS = {"train": [("000", "001"), ("002", "003")], "val": [("100", "101"), ("102", "103")],
              "test": [("200", "201"), ("202", "203")]}


def write_flat_mp4(path: Path, n: int, gray: int, rect: bool, size: int = 128):
    """Video tĩnh nền xám `gray`; fake = real + chữ nhật sáng vùng miệng. Cảnh tĩnh: không lệch pha."""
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


def synth_tree(tmp_path) -> SimpleNamespace:
    data, splits = tmp_path / "data", tmp_path / "splits"
    write_splits(splits, **E2E_SPLITS)
    ids = [i for pairs in E2E_SPLITS.values() for p in pairs for i in p]
    gray = {i: 40 + 7 * k for k, i in enumerate(ids)}
    for pairs in E2E_SPLITS.values():
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                write_flat_mp4(data / "original" / f"{x}.mp4", 40, gray[x], False)
                for d in C.METHOD_DIRS.values():
                    write_flat_mp4(data / d / f"{x}_{y}.mp4", 40, gray[x], True)
    celeb = tmp_path / "celeb"
    write_flat_mp4(celeb / "Celeb-real" / "id0_0000.mp4", 40, 150, False)
    write_flat_mp4(celeb / "Celeb-synthesis" / "id0_id1_0000.mp4", 40, 150, True)
    (celeb / "List_of_testing_videos.txt").write_text(
        "1 Celeb-real/id0_0000.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n", encoding="utf-8")
    cfgp = tmp_path / "cfg.yaml"
    out = tmp_path / "out"
    cfgp.write_text("\n".join([f"data_root: '{data.as_posix()}'", f"out_root: '{out.as_posix()}'",
                               f"splits_dir: '{splits.as_posix()}'", f"celebdf_root: '{celeb.as_posix()}'",
                               "device: cpu", "n_candidates: 16", "n_keep: 8", "min_keep: 4",
                               "eval_frames_per_tid: 4", ""]), encoding="utf-8")
    return SimpleNamespace(cfg=cfgp, root=tmp_path, out=out, gray=gray)
