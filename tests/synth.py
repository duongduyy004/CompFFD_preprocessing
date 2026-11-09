"""Dữ liệu giả lập FF++ cho test — MINH HỌA, không dùng cho bất kỳ con số nào của paper.

Mặt vẽ bằng màu phẳng theo PALETTE trên nền có texture. Fake chỉ sửa vùng định sẵn theo kiểu từng method:
DF, FS: cả mặt trong; FSh: cả mặt trong + viền da to hơn 15%; F2F: miệng mở + đổi nhẹ da; NT: chỉ miệng.
Kịch bản lỗi: 001 NT ngắn 40 frame; 002 frame < 30 có mặt phụ; 003 FS dịch 4 px; 005 không có FSh.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from conftest import write_mp4
from compsynth_ff.align import ARCFACE_112, FaceDet

H, W = 256, 320
N_FRAMES = 60
K = 1.7  # pixel / đơn vị arcface → khoảng cách hai mắt ≈ 60 px

# BGR; cách nhau đủ xa để phân lớp màu gần nhất vẫn đúng sau nén mp4v
PALETTE = {
    "bg": ((60, 110, 60), 0),
    "skin": ((140, 170, 225), 1),
    "brow": ((40, 40, 70), 2),
    "eye": ((230, 200, 150), 4),
    "nose": ((70, 120, 230), 10),
    "lip": ((60, 40, 190), 12),
}
FAKE_SHIFT = np.array([25, -15, 0], np.int16)
METHOD_DIRS = {"DF": "Deepfakes", "F2F": "Face2Face", "FS": "FaceSwap", "NT": "NeuralTextures", "FSh": "FaceShifter"}
SPLITS = {"train": ["000", "001"], "val": ["002", "003"], "test": ["004", "005"]}


def _src(t: str) -> str:
    return f"{int(t) + 50:03d}"


def _center(tid: str, frame: int):
    k = int(tid)
    return 140 + 8 * np.sin(frame / 7 + k), 125 + 5 * np.cos(frame / 9 + k)


def _to_img(pts, cx, cy, s=1.0):
    return (np.asarray(pts, float) - 56.0) * K * s + np.array([cx, cy])


def _bg(seed=7):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (H, W, 1)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 2.0)[..., None]
    n = n / (np.abs(n).max() + 1e-6) * 20
    return np.clip(np.array(PALETTE["bg"][0], np.float32) + n, 0, 255).astype(np.uint8)


_BG = _bg()


def _draw_face(img, cx, cy, s=1.0, skin_scale=1.0, mouth_open=0.0, shift_mask=None, region_mod=None):
    """Vẽ một mặt. region_mod: tập vùng cần cộng FAKE_SHIFT ('inner' | 'mouth' | 'skin_faint')."""
    def P(x, y):
        return tuple(int(round(v)) for v in _to_img([[x, y]], cx, cy, s)[0])

    def ax(a, b):
        return (max(1, int(round(a * K * s))), max(1, int(round(b * K * s))))

    col = {k: v[0] for k, v in PALETTE.items()}
    cv2.ellipse(img, P(56, 70), ax(40 * skin_scale, 52 * skin_scale), 0, 0, 360, col["skin"], -1)
    e = ARCFACE_112
    for i in (0, 1):
        cv2.ellipse(img, P(e[i][0], e[i][1] - 8), ax(9, 2), 0, 0, 360, col["brow"], -1)
        cv2.ellipse(img, P(e[i][0], e[i][1]), ax(6, 3), 0, 0, 360, col["eye"], -1)
    cv2.ellipse(img, P(e[2][0], e[2][1]), ax(6, 10), 0, 0, 360, col["nose"], -1)
    mx, my = (e[3][0] + e[4][0]) / 2, (e[3][1] + e[4][1]) / 2
    half = (e[4][0] - e[3][0]) / 2
    cv2.ellipse(img, P(mx, my - 2), ax(half, 2.5), 0, 0, 360, col["lip"], -1)
    cv2.ellipse(img, P(mx, my + 2 + mouth_open), ax(half, 2.5), 0, 0, 360, col["lip"], -1)
    for name in sorted(region_mod or ()):
        m = np.zeros(img.shape[:2], np.uint8)
        if name == "inner":
            cv2.ellipse(m, P(56, 70), ax(40 * skin_scale, 52 * skin_scale), 0, 0, 360, 1, -1)
            amt = FAKE_SHIFT
        elif name == "mouth":
            cv2.ellipse(m, P(mx, my + mouth_open / 2), ax(half + 2, 6 + mouth_open), 0, 0, 360, 1, -1)
            amt = FAKE_SHIFT
        else:  # skin_faint: nửa độ lệch trên cả da (không chồng lên miệng đã sửa)
            cv2.ellipse(m, P(56, 70), ax(40, 52), 0, 0, 360, 1, -1)
            cv2.ellipse(m, P(mx, my + mouth_open / 2), ax(half + 2, 6 + mouth_open), 0, 0, 360, 0, -1)
            amt = FAKE_SHIFT // 2
        sel = m.astype(bool)
        img[sel] = np.clip(img[sel].astype(np.int16) + amt, 0, 255).astype(np.uint8)


def render_face_frame(tid: str, frame: int, method: str | None = None, second_face: bool = False,
                      shift: int = 0, return_geometry: bool = False):
    img = _BG.copy()
    cx, cy = _center(tid, frame)
    if second_face:
        _draw_face(img, 275, 70, s=0.6)
    kw = {}
    if method in ("DF", "FS"):
        kw = dict(region_mod={"inner"})
    elif method == "FSh":
        kw = dict(region_mod={"inner"}, skin_scale=1.15)
    elif method == "F2F":
        kw = dict(region_mod={"mouth", "skin_faint"}, mouth_open=3.0)
    elif method == "NT":
        kw = dict(region_mod={"mouth"}, mouth_open=2.0)
    _draw_face(img, cx, cy, **kw)
    if shift:
        img = np.roll(img, shift, axis=1)
    if not return_geometry:
        return img
    e = _to_img(ARCFACE_112, cx, cy)
    rc = lambda p: (int(round(p[1])), int(round(p[0])))  # noqa: E731
    geo = {"eye_l": rc(e[0]), "nose": rc(e[2]), "mouth": rc((e[3] + e[4]) / 2 + [0, -2 * K]),
           "cheek": rc(_to_img([[38, 80]], cx, cy)[0])}
    return img, geo


@dataclass
class SynthTruth:
    root: Path

    def kps(self, tid: str, frame: int) -> np.ndarray:
        return _to_img(ARCFACE_112, *_center(tid, frame))

    def boxes(self, tid: str, frame: int) -> list:
        cx, cy = _center(tid, frame)
        return [np.array([cx - 40 * K, cy - 38 * K, cx + 40 * K, cy + 66 * K])]


def make_synth_ffpp(root: Path, n_targets: int = 6, n_frames: int = N_FRAMES, seed: int = 0) -> SynthTruth:
    root = Path(root)
    data = root / "data"
    tids = [f"{i:03d}" for i in range(n_targets)]
    for t in tids:
        sec = (lambda f: f < 30) if t == "002" else (lambda f: False)
        write_mp4(data / "original" / f"{t}.mp4",
                  [render_face_frame(t, f, None, second_face=sec(f)) for f in range(n_frames)])
        for m, d in METHOD_DIRS.items():
            if m == "FSh" and t == "005":
                continue
            n = 40 if (m == "NT" and t == "001") else n_frames
            sh = 4 if (m == "FS" and t == "003") else 0
            write_mp4(data / d / f"{t}_{_src(t)}.mp4",
                      [render_face_frame(t, f, m, second_face=sec(f), shift=sh) for f in range(n)])
    sd = root / "splits"
    sd.mkdir(parents=True, exist_ok=True)
    for sub, ts in SPLITS.items():
        (sd / f"{sub}.json").write_text(json.dumps([[t, _src(t)] for t in ts if t in tids]), encoding="utf-8")
    return SynthTruth(root)


def _classify(img: np.ndarray) -> np.ndarray:
    x = cv2.medianBlur(img, 5).astype(np.float32)
    names = list(PALETTE)
    cols = np.array([PALETTE[n][0] for n in names], np.float32)
    d = ((x[:, :, None, :] - cols[None, None]) ** 2).sum(-1)
    return np.argmin(d, axis=2), names


class FakeParser:
    """Phân lớp màu gần nhất trong PALETTE → nhãn CelebAMask-HQ."""

    def parse(self, imgs_bgr: list) -> list:
        out = []
        for img in imgs_bgr:
            idx, names = _classify(img)
            lut = np.array([PALETTE[n][1] for n in names], np.uint8)
            out.append(lut[idx])
        return out


class FakeDetector:
    """Detect từ màu: mỗi thành phần liên thông (da + bộ phận) là một mặt; 5 điểm từ blob mắt, mũi, môi."""

    def detect(self, img_bgr: np.ndarray) -> list:
        idx, names = _classify(img_bgr)
        lab = {n: idx == i for i, n in enumerate(names)}
        face = (~lab["bg"]).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(face, connectivity=8)
        dets = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 300:
                continue
            x, y, w, h = stats[i, :4]
            reg = cc == i
            kps = self._kps(lab, reg)
            if kps is None:
                continue
            dets.append(FaceDet(box=np.array([x, y, x + w, y + h], float), score=0.99, kps=kps))
        return dets

    @staticmethod
    def _kps(lab, reg):
        def blobs(mask, k):
            m = (mask & reg).astype(np.uint8)
            n, cc, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
            order = np.argsort(-st[1:, cv2.CC_STAT_AREA])[:k] + 1
            return [cen[j] for j in order]

        eyes = blobs(lab["eye"], 2)
        nose = blobs(lab["nose"], 1)
        lips = np.column_stack(np.nonzero(lab["lip"] & reg))
        if len(eyes) < 2 or not nose or len(lips) == 0:
            return None
        eyes = sorted(eyes, key=lambda c: c[0])
        ys, xs = lips[:, 0], lips[:, 1]
        my = float(ys.mean())
        left = np.array([xs.min(), my])
        right = np.array([xs.max(), my])
        return np.array([eyes[0], eyes[1], nose[0], left, right], float)
