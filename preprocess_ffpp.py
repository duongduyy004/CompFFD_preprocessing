"""Tiền xử lý FF++ (và Celeb-DF) thành một script duy nhất.

Trạng thái: chưa chạy thử trên FF++/GPU.

Task 1: khung script, cấu hình (Config/load_config), split chính thức, item_seed.
Task 2: đọc video, chọn frame, crop SBI, save_img (JPEG kích thước gốc).
Task 8: nhánh tăng cường rep/seam (build_aug_target, seam_fraction).
Task 9: main (CLI), chạy tiếp theo target, params.json, gộp manifest, chốt kiểm, summary, Celeb-DF.
Nguồn tham khảo: compsynth_ff/config.py, pairs.py, composite.py, video.py, align.py (commit 7b8df72).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol, Sequence

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

METHOD_DIRS = {"DF": "Deepfakes", "F2F": "Face2Face", "FS": "FaceSwap", "NT": "NeuralTextures", "FSh": "FaceShifter"}
REAL_DIR = "original"
SPLITS = ("train", "val", "test")


class GateError(RuntimeError):
    """Một cổng kiểm tra (gate) của pipeline không đạt."""


@dataclass(frozen=True)
class Config:
    data_root: Path
    out_root: Path
    splits_dir: Path
    celebdf_root: Path | None = None
    methods: tuple = ("DF", "F2F", "FS", "NT", "FSh")
    device: str = "cuda"
    # extract
    n_candidates: int = 48
    n_keep: int = 32
    min_keep: int = 16
    min_face_px: int = 80
    max_yaw_deg: float = 60.0
    second_face_ratio: float = 0.25
    crop_margin_w: float = 1 / 8  # margin crop theo w
    crop_margin_h: float = 1 / 8  # margin crop theo h
    jpeg_quality: int = 95
    crf: int = 23
    # diff / mask
    de_blur_sigma: float = 1.0
    bg_dilate_frac: float = 0.10
    region_lost_max: float = 0.5
    nose_min_frac: float = 0.01
    boundary_c: float = 0.20
    geo_iou_min: float = 0.5
    tau_percentile: float = 99.0
    bg_factor: float = 3.0
    min_mask_frac_grid: tuple = (0.005, 0.0075, 0.01)
    fallback_max: float = 0.20
    # bốc mẫu / augmentation
    k_choices: tuple = (1, 2, 3)
    p_full_face: float = 0.2
    max_tries: int = 30
    erode_p: float = 0.3
    erode_k: tuple = (3, 19)
    blur1_k: tuple = (5, 25)
    blur2_k: tuple = (5, 25)
    blur2_sigma: tuple = (5, 45)
    blend_r: tuple = (0.25, 0.5, 0.75, 1, 1, 1)
    seam_delta: tuple = (5, 10)
    seam_tries: int = 8
    mask_tries: int = 5  # số lần bốc lại vùng/mask khi small_mask (1 = hành vi cũ)
    # lag / context
    lag_shifts: int = 3
    lag_margin: float = 0.5
    lag_frac: float = 0.5
    ctx_scale: float = 2.0
    eye_dist_ref: float = 66.07  # khoảng cách hai mắt template 336 cũ
    # gate
    phash_max_hamming: int = 8
    mask_keep_ratio_min: float = 0.5
    seam_balance_max: float = 0.05


_PATH_FIELDS = ("data_root", "out_root", "splits_dir")
_OPT_PATH_FIELDS = ("celebdf_root",)


def load_config(path: Path) -> Config:
    """Đọc YAML thành Config. Khóa lạ -> ValueError; Path từ chuỗi; list -> tuple."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config phải là mapping YAML: {path}")
    names = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(set(raw) - names)
    if unknown:
        raise ValueError(f"Khóa lạ trong config: {unknown}")
    kw = {}
    for k, v in raw.items():
        if k in _PATH_FIELDS:
            v = Path(v)
        elif k in _OPT_PATH_FIELDS:
            v = None if v is None else Path(v)
        elif isinstance(v, list):
            v = tuple(v)
        kw[k] = v
    return Config(**kw)


def item_seed(*parts) -> int:
    """Seed ổn định từ SHA-1 của '|'.join(parts), lấy 8 hex đầu (như code cũ)."""
    return int(hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:8], 16)


@dataclass
class Video:
    video_id: str
    tid: str
    split: str
    method: str  # "real" cho video gốc
    path: Path


def load_splits(splits_dir: Path) -> dict[str, str]:
    """id -> split từ train/val/test.json (mỗi file là list cặp [target, source])."""
    out: dict[str, str] = {}
    for sub in SPLITS:
        for pair in json.loads((Path(splits_dir) / f"{sub}.json").read_text(encoding="utf-8")):
            for i in pair:
                i = str(i)
                if i in out and out[i] != sub:
                    raise ValueError(f"id {i} xuất hiện ở hai split: {out[i]} và {sub}")
                out[i] = sub
    return out


def ffpp_videos(cfg: Config) -> list[Video]:
    """Liệt kê video FF++ (real + fake). Fake a_b lấy split của a; b phải cùng split."""
    splits = load_splits(cfg.splits_dir)
    root = Path(cfg.data_root)
    vids: list[Video] = []
    # thư mục real hoặc BẤT KỲ method nào trong cfg.methods thiếu/rỗng → GateError (không bỏ qua âm thầm)
    d = root / REAL_DIR
    files = sorted(d.glob("*.mp4")) if d.is_dir() else []
    if not files:
        raise GateError(f"không tìm thấy video FF++ trong thư mục real {d} (thiếu hoặc không có .mp4)")
    for p in files:
        if p.stem not in splits:
            raise ValueError(f"video_id {p.stem} không có trong split ({p})")
        vids.append(Video(p.stem, p.stem, splits[p.stem], "real", p))
    for m in cfg.methods:
        d = root / METHOD_DIRS[m]
        files = sorted(d.glob("*.mp4")) if d.is_dir() else []
        if not files:
            raise GateError(f"không tìm thấy video FF++ trong thư mục method {m} {d} (thiếu hoặc không có .mp4)")
        for p in files:
            a, _, b = p.stem.partition("_")
            if not b:
                raise ValueError(f"Tên fake không có dạng a_b: {p}")
            for i in (a, b):
                if i not in splits:
                    raise ValueError(f"video_id {p.stem}: id {i} không có trong split")
            if splits[a] != splits[b]:
                raise ValueError(f"Fake {p.stem}: {b} khác split với {a} ({splits[b]} != {splits[a]})")
            vids.append(Video(p.stem, a, splits[a], m, p))
    return vids


def video_counts(vids: list) -> dict:
    """Số video theo method ("real" + từng method), theo thứ tự xuất hiện."""
    out: dict = {}
    for v in vids:
        out[v.method] = out.get(v.method, 0) + 1
    return out


# ---------------- Video IO ----------------
# Nguồn: compsynth_ff/video.py (7b8df72). Đọc tuần tự, không seek: seek H.264 bằng OpenCV có thể trả sai frame
# và CAP_PROP_FRAME_COUNT có thể lệch.


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Không mở được video: {path}")
    return cap


def count_frames(path: Path) -> int:
    """Đếm frame thật bằng grab() tuần tự. Video rỗng/hỏng -> IOError."""
    cap = _open(path)
    n = 0
    try:
        while cap.grab():
            n += 1
    finally:
        cap.release()
    if n == 0:
        raise IOError(f"Video không có frame nào (hỏng?): {path}")
    return n


def frame_size(path: Path) -> tuple[int, int]:
    """(W, H) của video theo thuộc tính của capture (không decode)."""
    cap = _open(path)
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def read_frames(path: Path, indices: Sequence[int], crop: dict | None = None) -> dict[int, np.ndarray]:
    """Đọc các frame theo chỉ số, tuần tự (chỉ decode frame cần lấy). Chỉ số vượt độ dài -> IndexError.

    `crop` (tùy chọn): idx -> (x0, y0, x1, y1); chỉ số có trong crop thì lưu bản copy của
    frame[y0:y1, x0:x1] thay vì cả frame (giảm bộ nhớ đỉnh). Mặc định giữ nguyên hành vi cũ."""
    want = sorted(set(int(i) for i in indices))
    out: dict[int, np.ndarray] = {}
    if not want:
        return out
    cap = _open(path)
    try:
        i, k = 0, 0
        while k < len(want):
            if not cap.grab():
                break
            if i == want[k]:
                ok, fr = cap.retrieve()
                if not ok:
                    raise IOError(f"Không giải mã được frame {i} của {path}")
                if crop is not None and i in crop:
                    x0, y0, x1, y1 = crop[i]
                    fr = fr[y0:y1, x0:x1].copy()
                    if fr.shape[:2] != (y1 - y0, x1 - x0):  # frame nhỏ hơn hộp crop dự kiến
                        raise IOError(f"Frame {i} của {path} nhỏ hơn hộp crop {crop[i]}: {fr.shape[:2]}")
                out[i] = fr
                k += 1
            i += 1
    finally:
        cap.release()
    missing = [j for j in want if j not in out]
    if missing:
        raise IndexError(f"Chỉ số frame vượt quá độ dài video {path}: {missing[:5]}")
    return out


def reencode_x264(src: Path, dst: Path, crf: int) -> None:
    """Encode lại bằng ffmpeg libx264 (giữ nguyên số frame: -fps_mode passthrough, bỏ audio)."""
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise RuntimeError("Không tìm thấy ffmpeg trong PATH; cài ffmpeg có libx264 rồi chạy lại.")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(src), "-fps_mode", "passthrough", "-c:v", "libx264",
           "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi khi encode lại {src}: {r.stderr.strip()[:500]}")


def select_candidates(n_usable: int, n: int) -> list[int]:
    """n chỉ số cách đều trong [0, n_usable); nếu n_usable <= n thì lấy hết."""
    if n_usable <= n:
        return list(range(n_usable))
    return [int(x) for x in np.unique(np.round(np.linspace(0, n_usable - 1, n)).astype(int))]


def keep_evenly(passing: list, n_keep: int) -> list:
    """Giữ tối đa n_keep phần tử cách đều (giữ thứ tự) từ danh sách đã qua kiểm tra."""
    if len(passing) <= n_keep:
        return list(passing)
    idx = np.unique(np.round(np.linspace(0, len(passing) - 1, n_keep)).astype(int))
    return [passing[i] for i in idx]


# ---------------- Mặt: detect protocol, judge ----------------
# Nguồn: compsynth_ff/align.py (choose_primary + estimate_yaw_deg gộp thành judge_face).


class FaceDet(NamedTuple):
    box: np.ndarray  # (4,) x1, y1, x2, y2
    score: float
    kps: np.ndarray  # (5,2): mắt trái, mắt phải, mũi, khóe miệng trái, khóe miệng phải


class FaceDetector(Protocol):
    def detect_batch(self, imgs_bgr: list) -> list[list[FaceDet]]: ...


def _area(d: FaceDet) -> float:
    x1, y1, x2, y2 = d.box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _yaw_deg(kps: np.ndarray) -> float:
    """Yaw xấp xỉ từ vị trí mũi so với trung điểm hai mắt (độ)."""
    el, er, nose = kps[0], kps[1], kps[2]
    half = abs(er[0] - el[0]) / 2.0
    if half < 1e-6:
        return 90.0
    r = (nose[0] - (el[0] + er[0]) / 2.0) / half
    return float(np.degrees(np.arcsin(np.clip(r, -1.0, 1.0))))


def judge_face(dets: list[FaceDet], cfg: Config) -> tuple[FaceDet | None, str]:
    """Chọn mặt chính và lý do: ok | no_face | second_face | small_face | yaw."""
    if not dets:
        return None, "no_face"
    ds = sorted(dets, key=_area, reverse=True)
    main = ds[0]
    if len(ds) > 1 and _area(ds[1]) > cfg.second_face_ratio * _area(main):
        return None, "second_face"
    x1, y1, x2, y2 = main.box
    if min(x2 - x1, y2 - y1) < cfg.min_face_px:
        return None, "small_face"
    if abs(_yaw_deg(main.kps)) > cfg.max_yaw_deg:
        return None, "yaw"
    return main, "ok"


def select_frames(dets_by_idx: dict[int, list[FaceDet]], cfg: Config) -> tuple[list[int], dict[int, str]]:
    """Từ detect của các frame ứng viên: trả (frame giữ, lý do mọi ứng viên).

    Giữ <= n_keep frame `ok` cách đều; frame `ok` không được giữ có lý do `not_selected`.
    Ít hơn min_keep frame `ok` -> keep = [] (lý do giữ nguyên, không có `not_selected`).
    """
    reasons = {i: judge_face(d, cfg)[1] for i, d in dets_by_idx.items()}
    ok = sorted(i for i, r in reasons.items() if r == "ok")
    if len(ok) < cfg.min_keep:
        return [], reasons
    keep = keep_evenly(ok, cfg.n_keep)
    kept = set(keep)
    for i in ok:
        if i not in kept:
            reasons[i] = "not_selected"
    return keep, reasons


# ---------------- Crop SBI, lưu ảnh ----------------


def crop_box(box, W: int, H: int, cfg: Config | None = None) -> tuple[int, int, int, int]:
    """Hộp crop đúng công thức SBI phase='test' (margin w/8, h/8; x1/y1 +1 vì slice nửa mở).

    Nguồn: SelfBlendedImages retina crop; margin lấy từ cfg.crop_margin_w/h (mặc định 1/8).
    """
    mw = cfg.crop_margin_w if cfg else 1 / 8
    mh = cfg.crop_margin_h if cfg else 1 / 8
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    w, h = x1 - x0, y1 - y0
    return (max(0, int(x0 - w * mw)), max(0, int(y0 - h * mh)),
            min(W, int(x1 + w * mw) + 1), min(H, int(y1 + h * mh) + 1))


def _atomic_imwrite(path: Path, img: np.ndarray, params: list) -> None:
    """Ghi ảnh nguyên tử: file tạm cùng thư mục (giữ đuôi để cv2 chọn codec), rồi os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        if not cv2.imwrite(str(tmp), img, params):
            raise IOError(f"Không ghi được ảnh: {path}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_img(path: Path, img: np.ndarray, quality: int) -> None:
    """Ghi ảnh BGR ở đúng kích thước (không resize): JPEG chất lượng `quality`, lấy mẫu màu 4:4:4."""
    _atomic_imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, int(quality),
                                cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])


def save_mask(path: Path, mask: np.ndarray) -> None:
    """Ghi mask uint8 0/255 dạng PNG (lossless), đúng kích thước."""
    _atomic_imwrite(path, mask, [])


# ---------------- Adapter GPU (chỉ chạy trên máy có torch) ----------------
# Mọi import nặng nằm trong __init__/method để `import preprocess_ffpp` chạy được khi không có torch.
# Trạng thái: chưa chạy thử (không có torch/retinaface/facexlib trên máy local).


def _faces_from_jsons(items) -> list[FaceDet]:
    """Đổi một kết quả `predict_jsons` thành list[FaceDet]; bỏ phần tử bbox rỗng/thiếu hoặc score < 0.

    Đầu ra của thư viện khi không có mặt CHƯA KIỂM CHỨNG (có thể là [] hoặc một dict bbox=[], score=-1)
    nên xử lý phòng thủ cả hai dạng.
    """
    out: list[FaceDet] = []
    for it in items or []:
        bbox = it.get("bbox") if isinstance(it, dict) else None
        if bbox is None or len(bbox) < 4:
            continue
        score = float(it.get("score", -1.0))
        if score < 0:
            continue
        lm = it.get("landmarks")
        if lm is None or len(lm) < 5:
            continue
        out.append(FaceDet(np.asarray(bbox[:4], np.float32), score, np.asarray(lm[:5], np.float32).reshape(5, 2)))
    return out


def _silence_warnings() -> None:
    """Tắt mọi cảnh báo Python trong tiến trình hiện tại (gọi ở main và ở mỗi worker vì spawn không kế thừa filter).

    Script không dùng warnings để báo lỗi (lỗi thật là exception/GateError, ghi vào _state/errors và summary);
    các cảnh báo còn lại đến từ thư viện (torchvision, torch.hub, retinaface, facexlib, albumentations...) và chỉ
    làm rối console, vỡ thanh tqdm. Dùng `--show-warnings` để bật lại khi cần gỡ lỗi.
    """
    warnings.simplefilter("ignore")


@contextlib.contextmanager
def _quiet_model_load():
    """Tắt mọi cảnh báo trong lúc nạp model (deprecation của torchvision / torch.hub...); trọng số vẫn nạp đúng."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


class RetinaFaceSBI:
    """RetinaFace đúng như SelfBlendedImages (package `retinaface-pytorch`), KHÔNG dùng facexlib.

    `get_model("resnet50_2020-07-20", max_size=2048, device=device)`.
    Thứ tự 5 landmark (mắt trái, mắt phải, mũi, mép trái, mép phải) CHƯA KIỂM CHỨNG: kiểm ở smoke.
    Thư viện dự đoán từng ảnh một nên `detect_batch` lặp từng ảnh (hành vi batch chưa kiểm chứng).
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        with _quiet_model_load():
            from retinaface.pre_trained_models import get_model  # noqa: import muộn

            self.model = get_model("resnet50_2020-07-20", max_size=2048, device=device)
        self.model.eval()

    def detect_batch(self, imgs_bgr: list) -> list[list[FaceDet]]:
        import torch

        res = []
        with torch.no_grad():
            for im in imgs_bgr:
                rgb = np.ascontiguousarray(im[:, :, ::-1])
                res.append(_faces_from_jsons(self.model.predict_jsons(rgb)))
        return res


# Nguồn: compsynth_ff/parsing.py (git show 7b8df72). Nhãn CelebAMask-HQ 19 lớp:
# 0 nền, 1 skin, 2 l_brow, 3 r_brow, 4 l_eye, 5 r_eye, 6 eye_g, 7 l_ear, 8 r_ear, 9 ear_r, 10 nose,
# 11 mouth, 12 u_lip, 13 l_lip, 14 neck, 15 neck_l, 16 cloth, 17 hair, 18 hat.
# Thứ tự nhãn của facexlib bisenet CHƯA KIỂM CHỨNG; kiểm ở smoke.
FACE = {1, 2, 3, 4, 5, 10, 11, 12, 13}
EYES = {2, 3, 4, 5}
NOSE = {10}
MOUTH = {11, 12, 13}
OCCLUDERS = {6, 17, 18}


class FaceParser(Protocol):
    def parse(self, imgs_bgr: list) -> list[np.ndarray]: ...


class BiSeNetParser:
    """BiSeNet (facexlib), chép từ compsynth_ff/parsing.py: resize 512, nearest về cỡ ảnh vào."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        with _quiet_model_load():
            from facexlib.parsing import init_parsing_model  # noqa: import muộn

            self.model = init_parsing_model(model_name="bisenet", device=device)
        self.model.eval()

    def parse(self, imgs_bgr: list) -> list[np.ndarray]:
        import torch

        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        batch = []
        for im in imgs_bgr:
            x = cv2.resize(im, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
            batch.append(((x - mean) / std).transpose(2, 0, 1))
        with torch.no_grad():
            t = torch.from_numpy(np.stack(batch)).to(self.device)
            lab = self.model(t)[0].argmax(1).cpu().numpy().astype(np.uint8)
        return [cv2.resize(l, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                for l, im in zip(lab, imgs_bgr)]


# ---------------- Nhánh raw cho một video ----------------


class RawResult(NamedTuple):
    rows: list  # dòng manifest cho từng frame giữ
    drops: list  # dòng drops (mức frame và mức video)
    keep: list  # chỉ số frame giữ
    dets: dict  # frame_idx -> FaceDet, chỉ frame giữ


def _drop(v: Video, frame_idx: int, level: str, reason: str) -> dict:
    return {"level": level, "split": v.split, "method": v.method, "tid": v.tid, "video_id": v.video_id,
            "frame_idx": frame_idx, "kind": "", "reason": reason}


def process_raw_video(v: Video, cfg: Config, det: FaceDetector, out_dir: Path, dataset: str = "ffpp") -> RawResult:
    """Nhánh raw: đếm frame của chính video, 48 ứng viên, chọn frame, crop bbox của chính frame, lưu JPEG kích thước gốc.

    `out_dir` là gốc dataset. FF++: raw/{split}/{method}/{video_id}/{f:05d}.jpg;
    Celeb-DF: test/{real|fake}/{video_id}/{f:05d}.jpg. `path` trong row là posix tương đối so với out_dir.
    """
    out_dir = Path(out_dir)
    try:
        n = count_frames(v.path)
        cands = select_candidates(n, cfg.n_candidates)
        frames = read_frames(v.path, cands)
    except (IOError, IndexError):
        return RawResult([], [_drop(v, -1, "video", "too_few_frames")], [], {})
    dets_all = det.detect_batch([frames[i] for i in cands])
    dets_by_idx = {i: d for i, d in zip(cands, dets_all)}
    keep, reasons = select_frames(dets_by_idx, cfg)
    drops = [_drop(v, i, "frame", r) for i, r in sorted(reasons.items()) if r not in ("ok", "not_selected")]
    if not keep:
        drops.append(_drop(v, -1, "video", "too_few_frames"))
        return RawResult([], drops, [], {})
    celeb = dataset == "celebdf"
    rel_dir = Path("test") / v.method / v.video_id if celeb else Path("raw") / v.split / v.method / v.video_id
    rows, kept = [], {}
    for f in keep:
        img = frames[f]
        H, W = img.shape[:2]
        main, _ = judge_face(dets_by_idx[f], cfg)
        x0, y0, x1, y1 = crop_box(main.box, W, H, cfg)
        rel = rel_dir / f"{f:05d}.jpg"
        save_img(out_dir / rel, img[y0:y1, x0:x1], cfg.jpeg_quality)
        bx0, by0, bx1, by1 = (float(t) for t in main.box[:4])
        row = {"path": rel.as_posix()}
        if celeb:
            row.update(label=0 if v.method == "real" else 1, source_dir=v.video_id.split("__", 1)[0])
        else:
            row.update(split=v.split, label=0 if v.method == "real" else 1, method=v.method, tid=v.tid)
        row.update(video_id=v.video_id, frame_idx=f, crop_x0=x0, crop_y0=y0, crop_x1=x1, crop_y1=y1,
                   src_w=W, src_h=H, det_score=float(main.score), face_px=min(bx1 - bx0, by1 - by0),
                   yaw=_yaw_deg(main.kps), w=x1 - x0, h=y1 - y0, jpeg_q=cfg.jpeg_quality)
        if not celeb:
            row["eye_dist"] = float(np.linalg.norm(main.kps[1] - main.kps[0]))
        rows.append(row)
        kept[f] = main
    return RawResult(rows, drops, list(keep), kept)


# ---------------- Vùng, ΔE, nền, lệch pha (Task 5) ----------------
# Chép từ commit 7b8df72: compsynth_ff/diff.py (delta_e, dm_mask) và compsynth_ff/regions.py
# (face_hull, background_mask, build_regions, geo_iou, helper _k/_dil/_ero/_isin).
# Khác code cũ: boundary_c lấy từ cfg; background_mask không có `valid` (crop đã cắt trong khung);
# geo_iou bắt buộc eye_dist; dm_mask nhận ΔE float (Ruling R1) và min_blob = round(20 × scale_px²).
REGIONS = ("eyes", "nose", "mouth", "skin", "boundary")
REGION_ID = {r: i + 1 for i, r in enumerate(REGIONS)}
IGNORE = 255
EYES_DIL_FRAC = 0.03  # nới vùng eyes theo khoảng cách hai mắt (dùng chung build_regions và geo_iou)


class RegionMaps(NamedTuple):
    labels: np.ndarray
    lost: dict
    lost_frac: dict


def delta_e(a_bgr: np.ndarray, b_bgr: np.ndarray, blur_sigma: float) -> np.ndarray:
    """ΔE (Euclid trong Lab) sau blur Gaussian; trả float32 [H,W]."""
    def lab(x):
        x = x.astype(np.float32) / 255.0
        if blur_sigma > 0:
            x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
        return cv2.cvtColor(x, cv2.COLOR_BGR2Lab)

    d = lab(a_bgr) - lab(b_bgr)
    return np.sqrt((d * d).sum(axis=2)).astype(np.float32)


def scale_px(eye_dist: float, cfg: Config) -> float:
    """Tỉ lệ so với template 336 cũ (kernel/blob px đều nhân hệ số này)."""
    return float(eye_dist) / cfg.eye_dist_ref


def odd_scaled(k336: float, s: float) -> int:
    """Số lẻ >= 3 gần nhất với k336 × s; hòa thì lấy số lẻ lớn hơn (Ruling R4)."""
    x = k336 * s
    lo = 2 * int(np.floor((x - 1) / 2)) + 1
    hi = lo + 2
    k = hi if (x - lo) >= (hi - x) else lo
    return max(3, int(k))


def dm_mask(de: np.ndarray, tau: float, scale_px: float) -> np.ndarray:
    """D_m: ΔE float > tau, đóng rồi mở 3×3, giữ thành phần liên thông >= round(20 × scale_px²) px."""
    m = (de > tau).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    min_blob = int(round(20 * scale_px ** 2))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_blob
    return keep[cc]


def _k(r: int) -> np.ndarray:
    r = max(0, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), _k(r)).astype(bool) if r > 0 else m.copy()


def _ero(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.erode(m.astype(np.uint8), _k(r)).astype(bool) if r > 0 else m.copy()


def _isin(lab: np.ndarray, s: set) -> np.ndarray:
    return np.isin(lab, list(s))


def face_hull(parse: np.ndarray) -> np.ndarray:
    """Bao lồi của thành phần liên thông lớn nhất của nhãn FACE."""
    m = _isin(parse, FACE).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(parse.shape, np.uint8)
    if n <= 1:
        return out.astype(bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.column_stack(np.nonzero(cc == big))[:, ::-1].astype(np.int32)
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def background_mask(hull: np.ndarray, cfg: Config) -> np.ndarray:
    """Nền = ngoài hull nới bg_dilate_frac × H (mọi pixel trong crop đều hợp lệ)."""
    r = int(round(cfg.bg_dilate_frac * hull.shape[0]))
    return ~_dil(hull, r)


def _eyes_dil(eye_dist: float) -> int:
    return max(1, int(round(EYES_DIL_FRAC * eye_dist)))


def build_regions(parse_real: np.ndarray, parse_fake: np.ndarray, eye_dist: float, cfg: Config) -> RegionMaps:
    """5 vùng rời nhau; vật che khuất bị trừ, mất > region_lost_max thì bỏ vùng (IGNORE)."""
    hull = face_hull(parse_real)
    w = max(1, int(round(cfg.boundary_c * eye_dist)))
    a, b = w // 2, w - w // 2
    boundary = _dil(hull, a) & ~_ero(hull, b)
    inner = _ero(hull, b)
    eyes = _dil(_isin(parse_real, EYES) | _isin(parse_fake, EYES), _eyes_dil(eye_dist)) & inner
    mouth = (_isin(parse_real, MOUTH) | _isin(parse_fake, MOUTH)) & inner & ~eyes
    nose = _isin(parse_real, NOSE) & inner & ~eyes & ~mouth
    skin = inner & ~eyes & ~mouth & ~nose
    occl = _isin(parse_real, OCCLUDERS) | _isin(parse_fake, OCCLUDERS)

    masks = {"eyes": eyes, "nose": nose, "mouth": mouth, "skin": skin, "boundary": boundary}
    labels = np.zeros(parse_real.shape, np.uint8)
    lost, lost_frac = {}, {}
    area_total = parse_real.size
    for r in REGIONS:
        m = masks[r]
        n = int(m.sum())
        lf = float((m & occl).sum()) / n if n else 1.0
        kept = m & ~occl
        is_lost = lf > cfg.region_lost_max or not kept.any() or (
            r == "nose" and kept.sum() < cfg.nose_min_frac * area_total)
        lost[r], lost_frac[r] = bool(is_lost), lf
        labels[kept] = IGNORE if is_lost else REGION_ID[r]
        labels[m & occl] = IGNORE
    return RegionMaps(labels=labels, lost=lost, lost_frac=lost_frac)


_PART_LABELS = {"eyes": EYES, "nose": NOSE, "mouth": MOUTH}


def geo_iou(parse_a: np.ndarray, parse_b: np.ndarray, region: str, eye_dist: float) -> float:
    """IoU mask bộ phận (eyes/nose/mouth; eyes đo trên mask đã nới) hoặc IoU hull mặt (skin/boundary).
    Cả hai rỗng → 0."""
    if region in _PART_LABELS:
        a, b = _isin(parse_a, _PART_LABELS[region]), _isin(parse_b, _PART_LABELS[region])
        if region == "eyes":
            a, b = _dil(a, _eyes_dil(eye_dist)), _dil(b, _eyes_dil(eye_dist))
    else:
        a, b = face_hull(parse_a), face_hull(parse_b)
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def ctx_box(box_crop, W: int, H: int, ctx_scale: float) -> tuple[int, int, int, int]:
    """Hộp ngữ cảnh: cùng tâm với hộp crop, cạnh × ctx_scale, cắt vào [0,W]×[0,H]."""
    x0, y0, x1, y1 = box_crop
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) * ctx_scale / 2.0, (y1 - y0) * ctx_scale / 2.0
    return (max(0, int(round(cx - hw))), max(0, int(round(cy - hh))),
            min(W, int(round(cx + hw))), min(H, int(round(cy + hh))))


def frame_lagged(e: np.ndarray, margin: float) -> bool:
    """e có 7 phần tử cho s = −3..3 (e[3] là s=0): lệch pha khi e[3] > min(e[s≠0]) + margin."""
    others = np.delete(np.asarray(e, np.float64), 3)
    return bool(e[3] > others.min() + margin)


def pair_lagged(flags: list[bool], frac: float) -> bool:
    """Cặp bị lệch pha khi tỉ lệ frame lệch > frac (rỗng → False)."""
    return bool(len(flags) > 0 and float(np.mean(flags)) > frac)


# ---------- Task 6: mask và ghép ----------
SAMPLE_REGIONS = ("eyes", "nose", "mouth", "skin")  # bỏ boundary: không method FF++ nào sửa viền mặt


def region_areas(labels: np.ndarray, dm: np.ndarray) -> dict[str, int]:
    """Diện tích |vùng ∩ D_m| (px) cho từng vùng trong SAMPLE_REGIONS; chỉ giữ vùng > 0.
    Vùng mất đã là IGNORE trong labels nên tự bị loại."""
    out: dict[str, int] = {}
    for r in SAMPLE_REGIONS:
        n = int(((labels == REGION_ID[r]) & dm).sum())
        if n > 0:
            out[r] = n
    return out


def sample_regions(areas: dict, thr_px: int, rng: np.random.Generator, cfg: Config) -> tuple[str, ...] | None:
    """Bốc tập vùng. Chép logic từ `sample_plan` cũ (git show 7b8df72:compsynth_ff/sampler.py),
    bỏ phần chọn method và CellIndex. None khi không có tập đủ diện tích."""
    names = [r for r in SAMPLE_REGIONS if r in areas]
    if sum(areas[r] for r in names) < thr_px:
        return None
    if rng.random() < cfg.p_full_face:  # k_reg = 4: mọi vùng đủ điều kiện (cả mặt)
        return tuple(names)
    ks = list(cfg.k_choices)
    for _ in range(cfg.max_tries):
        k = min(int(ks[int(rng.integers(0, len(ks)))]), len(names))
        pick = set(rng.choice(names, size=k, replace=False).tolist())
        regs = tuple(r for r in SAMPLE_REGIONS if r in pick)
        if sum(areas[r] for r in regs) >= thr_px:
            return regs
    return None


def _odd(rng: np.random.Generator, lo_hi) -> int:
    """Số lẻ ngẫu nhiên trong [lo, hi] (chép từ aug_blend._odd, commit 7b8df72)."""
    lo, hi = int(lo_hi[0]), int(lo_hi[1])
    return int(rng.choice(np.arange(lo | 1, hi + 1, 2)))


def erode_mask(m0: np.ndarray, rng: np.random.Generator, cfg: Config, s: float,
               thr_px: int = 0) -> tuple[np.ndarray, int]:
    """Erode ngẫu nhiên (xác suất erode_p; kernel ellipse odd_scaled(lẻ ~ U{erode_k}, s)).
    Chép từ sampler.erode_mask cũ (7b8df72). Nếu diện tích sau erode < thr_px thì trả (m0, 0)
    (Ruling R2). Trả (mask, erode_k thực dùng; 0 nếu không erode)."""
    if rng.random() >= cfg.erode_p:
        return m0, 0
    k = odd_scaled(_odd(rng, cfg.erode_k), s)
    out = cv2.erode(m0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if int(out.sum()) < thr_px:
        return m0, 0
    return out, k


def _fill_holes(m: np.ndarray) -> np.ndarray:
    """Lấp lỗ: đệm viền 1 px nền, floodFill nền từ góc; điểm không tới được là lỗ."""
    p = np.pad(m.astype(np.uint8), 1)
    inv = (1 - p).astype(np.uint8)
    ff_mask = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
    cv2.floodFill(inv, ff_mask, (0, 0), 2)
    return (inv != 2)[1:-1, 1:-1]


def soft_mask(m0: np.ndarray, region_union: np.ndarray, rng: np.random.Generator, cfg: Config,
              s: float) -> tuple[np.ndarray, dict]:
    """Mask mềm kiểu SBI, đã SỬA LỖI: M₀ lốm đốm mức pixel phải đặc TRƯỚC blur tầng 1.
    Bản cũ (aug_blend.soft_mask, 7b8df72) blur thẳng rồi `M[M<1]=0` nên không cửa sổ nào kín số 1
    và M co về ~1 px. Tầng 1 của SBI (blur rồi giữ pixel == max) thực chất là erode bằng kernel k1;
    ở đây làm đúng bằng erode ellipse k1 áp dụng riêng từng thành phần liên thông (8-liên thông),
    vì vùng mỏng (miệng 40x12, mắt 15x8) không chứa cửa sổ k1×k1 nào nên blur-ngưỡng-max chỉ còn
    1 pixel hoặc mất một mắt. Trước đó bỏ thành phần nhiễu có diện tích < max(round(20 s²), 0.1 × thành phần lớn nhất)
    (sàn tuyệt đối như min_blob của dm_mask; sàn tương đối vẫn giữ hai mắt vì cỡ gần nhau; không có
    thì pixel lẻ thành ô vuông k2×k2 ở cường độ r). Thành phần mà erode rỗng thì giữ nguyên.
    Blur tầng 2 và chuẩn hóa max cũng làm riêng từng thành phần rồi lấy max theo pixel: nếu chuẩn hóa
    chung thì blob mạnh kéo blob yếu (vd một mắt) xuống dưới 0.5·r. Thứ tự rng: k1, k2, σ, r. Trả (M float32 ∈ [0, r], params thực dùng)."""
    k1_raw = _odd(rng, cfg.blur1_k)
    k2_raw = _odd(rng, cfg.blur2_k)
    sig_raw = float(rng.uniform(cfg.blur2_sigma[0], cfg.blur2_sigma[1]))
    r = float(cfg.blend_r[int(rng.integers(0, len(cfg.blend_r)))])
    k1, k2, sig = odd_scaled(k1_raw, s), odd_scaled(k2_raw, s), sig_raw * s

    # (1) làm đặc M₀: close rồi lấp lỗ
    kc = odd_scaled(13, s)
    solid = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    solid = _fill_holes(solid.astype(bool))
    # (2) không tràn ra ngoài vùng đã bốc (nới nhẹ)
    solid &= _dil(region_union, kc // 2)
    # (2b) bỏ thành phần nhiễu: diện tích < max(round(20 s²), 0.1 × thành phần lớn nhất)
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    areas = np.bincount(cc.ravel(), minlength=n)[1:]
    if areas.size == 0:
        return np.zeros(solid.shape, np.float32), {"r": r, "blur1_k": k1, "blur2_k": k2, "blur2_sigma": sig}
    floor = max(round(20 * s ** 2), 0.1 * areas.max())
    keep = np.flatnonzero(areas >= floor) + 1
    solid = np.isin(cc, keep)
    # (3)-(5) theo từng thành phần 8-liên thông: lõi = erode(solid_c, k1); blur tầng 2; chuẩn hóa max = 1
    ker1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    M = np.zeros(solid.shape, np.float32)
    for i in range(1, n):
        sc = (cc == i).astype(np.uint8)
        ec = cv2.erode(sc, ker1)
        core_c = ec if ec.any() else sc
        Mc = cv2.GaussianBlur(core_c.astype(np.float32), (k2, k2), sig)
        mx = float(Mc.max())
        if mx > 0:
            M = np.maximum(M, Mc / mx)
    M = M * r
    return M.astype(np.float32), {"r": r, "blur1_k": k1, "blur2_k": k2, "blur2_sigma": sig}


def paste(base: np.ndarray, src: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Ghép src vào base theo M (chép từ aug_blend.paste, 7b8df72)."""
    m = M[..., None].astype(np.float32)
    out = np.round(m * src.astype(np.float32) + (1.0 - m) * base.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_frac_final(M: np.ndarray, r: float) -> float:
    """Tỉ lệ pixel có M > 0.5·r (r > 0)."""
    return float(np.mean(M > 0.5 * r))


def visible_de(base: np.ndarray, src: np.ndarray, M: np.ndarray, r: float, blur_sigma: float) -> float:
    """Khác biệt NỘI DUNG giữa ảnh nền và ảnh nguồn sắp dán: median ΔE(base, src) trên {M > 0.5·r}. Rỗng → 0.0.

    Đo trước paste nên r (độ đậm khi dán) không tham gia chọn lọc: phân bố r của seam và rep giữ như lúc bốc
    (smoke v2: đo sau paste làm rep mất gần hết r = 0.25 còn seam thì không → tín hiệu nhãn).
    Dùng chung cho rep (phải ≥ tau) và seam (phải < tau)."""
    region = M > 0.5 * r
    if not region.any():
        return 0.0
    return float(np.median(delta_e(base, src, blur_sigma)[region]))


# ---------- Task 7: thống kê val và ngưỡng ----------
# Ngưỡng chỉ tính trên FF++ val (không dùng test). ΔE lưu uint8 = ΔE × 4, giải mã /4 trước dm_mask (Ruling R1).
HIST_BINS = 256
HIST_W = 0.25  # 256 bin rộng 0.25 trên [0, 64)


def _valstats_path(cfg: Config, tid: str) -> Path:
    return Path(cfg.out_root) / "ffpp" / "_state" / "valstats" / f"{tid}.npz"


def save_valstats(path: Path, stats: dict) -> None:
    """Lưu nén một dict thống kê val; `load_valstats` đọc lại đúng từng phần tử."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    regs = stats["regions"]
    pm = stats["pair_medians"]
    arrs = {
        "tid": np.array(str(stats["tid"])),
        "bg_hist": np.asarray(stats["bg_hist"], np.int64),
        "pm_keys": np.array(list(pm.keys()), dtype=str),
        "pm_vals": np.array(list(pm.values()), np.float64),
        "reenc_median": np.array(float(stats["reenc_median"]), np.float64),
        "reg_method": np.array([r[0] for r in regs], dtype=str),
        "reg_eye": np.array([float(r[3]) for r in regs], np.float64),
    }
    for i, (_, de, lab, _) in enumerate(regs):
        arrs[f"de_{i}"] = np.asarray(de, np.uint8)
        arrs[f"lab_{i}"] = np.asarray(lab, np.uint8)
    np.savez_compressed(path, **arrs)


def load_valstats(path: Path, regions: bool = True) -> dict:
    """Đọc npz thống kê val. regions=False: chỉ phần nhẹ (bg_hist, pair_medians, reenc_median), regions = []."""
    with np.load(Path(path), allow_pickle=False) as z:
        methods, eyes = z["reg_method"], z["reg_eye"]
        regions = ([(str(methods[i]), z[f"de_{i}"], z[f"lab_{i}"], float(eyes[i])) for i in range(len(methods))]
                   if regions else [])
        return {"tid": str(z["tid"]), "bg_hist": z["bg_hist"].astype(np.int64),
                "pair_medians": {str(k): float(v) for k, v in zip(z["pm_keys"], z["pm_vals"])},
                "reenc_median": float(z["reenc_median"]), "regions": regions}


def _crop(img: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


# ---- v2: căn fake bị cắt giữa theo chiều rộng (F2F/NT: W làm tròn xuống bội 16, vd 720 -> 704) ----
def align_dx(real_size: tuple[int, int], fake_size: tuple[int, int]) -> int | None:
    """Độ lệch cột real -> fake (x_fake = x_real − dx) khi fake là real cắt giữa theo W. Khác H → None."""
    (wr, hr), (wf, hf) = real_size, fake_size
    return (wr - wf) // 2 if hr == hf else None


def align_cols(box, dx: int, W_f: int) -> tuple[int, int] | None:
    """Cột [a, b) (tương đối trong `box`, toạ độ real) mà fake phủ được. Rỗng → None.

    Mọi cắt fake theo hộp real phải qua hàm này: numpy không báo lỗi với chỉ số âm."""
    x0, _, x1, _ = box
    a, b = max(x0, dx), min(x1, dx + W_f)
    return (a - x0, b - x0) if b > a else None


def _fake_box(box, cols: tuple[int, int], dx: int) -> tuple[int, int, int, int]:
    """Hộp trong toạ độ fake ứng với cột [a, b) của `box` real."""
    a, b = cols
    return (box[0] + a - dx, box[1], box[0] + b - dx, box[3])


def _full(box, cols) -> bool:
    return cols is not None and cols == (0, box[2] - box[0])


def _hist_add(hist: np.ndarray, de_vals: np.ndarray) -> None:
    b = np.minimum((de_vals / HIST_W).astype(np.int64), HIST_BINS - 1)
    hist += np.bincount(b, minlength=HIST_BINS).astype(np.int64)


def val_target_stats(tid: str, real: Video, fakes: dict, keep: list, dets: dict, cfg: Config,
                     parser: FaceParser, reenc_path: Path) -> dict:
    """Thống kê val cho một target. `keep`/`dets` lấy từ process_raw_video của video real.

    Nền: trên crop ngữ cảnh (ΔE real↔fake, real↔reenc, chỉ pixel nền). Mask: trên crop thường
    (ΔE uint8 và labels vùng đủ điều kiện). Mỗi video đọc tuần tự một lần. Lưu `_state/valstats/{tid}.npz`.
    """
    if real.split != "val":
        raise GateError(f"val_target_stats chỉ chạy cho target thuộc val, nhận split={real.split!r} (tid={tid})")
    keep = [int(f) for f in keep]
    real_fr = read_frames(real.path, keep)
    reenc_fr = read_frames(Path(reenc_path), keep)
    sz_real = frame_size(real.path)
    dxs, fake_fr = {}, {}
    for m, v in fakes.items():
        try:
            dx = align_dx(sz_real, frame_size(v.path))
            if dx is None:  # khác H: không căn được, bỏ method
                continue
            try:
                fr = read_frames(v.path, keep)
            except IndexError:  # fake thiếu frame: đọc phần có được, bỏ các (frame, method) thiếu
                n = count_frames(v.path)
                fr = read_frames(v.path, [f for f in keep if f < n])
        except (IOError, IndexError):  # video fake hỏng/không có frame: chỉ bỏ method này, không bỏ cả target
            continue
        dxs[m], fake_fr[m] = dx, fr
    fakes = {m: fakes[m] for m in fake_fr}
    bg_hist = np.zeros(HIST_BINS, np.int64)
    pair_vals: dict[str, list] = {m: [] for m in fakes}
    reenc_vals: list = []
    regions: list = []
    for f in keep:
        img = real_fr[f]
        H, W = img.shape[:2]
        det = dets[f]
        box = crop_box(det.box, W, H, cfg)
        cbox = ctx_box(box, W, H, cfg.ctx_scale)
        eye_dist = float(np.linalg.norm(np.asarray(det.kps[1], float) - np.asarray(det.kps[0], float)))
        real_ctx, real_crop = _crop(img, cbox), _crop(img, box)
        avail = [m for m in fakes if f in fake_fr[m]]
        # nền trên crop ngữ cảnh (fake lệch: chỉ phần cột fake phủ được)
        parse_ctx = parser.parse([real_ctx])[0]
        bg = background_mask(face_hull(parse_ctx), cfg)
        if bg.any():
            de_r = delta_e(real_ctx, _crop(reenc_fr[f], cbox), cfg.de_blur_sigma)
            reenc_vals.append(float(np.median(de_r[bg])))
            for m in avail:
                W_f = fake_fr[m][f].shape[1]
                cols = align_cols(cbox, dxs[m], W_f)
                if cols is None or not bg[:, cols[0]:cols[1]].any():
                    continue
                bgm = bg[:, cols[0]:cols[1]]
                de = delta_e(real_ctx[:, cols[0]:cols[1]], _crop(fake_fr[m][f], _fake_box(cbox, cols, dxs[m])),
                             cfg.de_blur_sigma)
                _hist_add(bg_hist, de[bgm])
                pair_vals[m].append(float(np.median(de[bgm])))
        # vùng trên crop thường: chỉ method mà hộp crop nằm trọn trong khung fake
        avail = [m for m in avail if _full(box, align_cols(box, dxs[m], fake_fr[m][f].shape[1]))]
        if not avail:
            continue
        crops = [_crop(fake_fr[m][f], _fake_box(box, (0, box[2] - box[0]), dxs[m])) for m in avail]
        parsed = parser.parse([real_crop] + crops)
        parse_real = parsed[0]
        for m, crop, parse_fake in zip(avail, crops, parsed[1:]):
            labels = build_regions(parse_real, parse_fake, eye_dist, cfg).labels.copy()
            for r in SAMPLE_REGIONS:
                if geo_iou(parse_real, parse_fake, r, eye_dist) < cfg.geo_iou_min:
                    labels[labels == REGION_ID[r]] = IGNORE
            de = delta_e(real_crop, crop, cfg.de_blur_sigma)
            de_u8 = np.clip(np.round(de * 4), 0, 255).astype(np.uint8)
            regions.append((m, de_u8, labels, eye_dist))
    stats = {"tid": tid, "bg_hist": bg_hist,
             "pair_medians": {m: float(np.median(v)) for m, v in pair_vals.items() if v},
             "reenc_median": float(np.median(reenc_vals)) if reenc_vals else float("nan"),
             "regions": regions}
    save_valstats(_valstats_path(cfg, tid), stats)
    return stats


def fallback_rates(valstats: list, tau: float, cfg: Config) -> dict:
    """Với mỗi ngưỡng trong lưới: tỉ lệ (frame, method) mà tổng diện tích vùng ∩ D_m < ngưỡng × diện tích crop."""
    fails: dict = {thr: {} for thr in cfg.min_mask_frac_grid}
    count: dict[str, int] = {}
    for st in valstats:
        _fallback_accumulate(st["regions"], tau, cfg, fails, count)
    return _fallback_finish(fails, count, cfg)


def _fallback_accumulate(regions: list, tau: float, cfg: Config, fails: dict, count: dict) -> None:
    """Cộng dồn số ca fail/tổng theo method cho từng ngưỡng (dùng chung bản trong bộ nhớ và bản streaming)."""
    for m, de_u8, labels, eye_dist in regions:
        dm = dm_mask(de_u8.astype(np.float32) / 4.0, tau, scale_px(eye_dist, cfg))  # giải mã uint8/4 (R1)
        tot = sum(region_areas(labels, dm).values())
        count[m] = count.get(m, 0) + 1
        for thr in cfg.min_mask_frac_grid:
            fails[thr][m] = fails[thr].get(m, 0) + int(tot < thr * labels.size)


def _fallback_finish(fails: dict, count: dict, cfg: Config) -> dict:
    return {thr: {m: fails[thr][m] / count[m] for m in count} for thr in cfg.min_mask_frac_grid}


def _median_finite(vals: list) -> float:
    v = [x for x in vals if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def thresholds(stats: list, cfg: Config) -> dict:
    """Ngưỡng từ thống kê val: tau, misaligned_thr, seam_bg_thr, min_mask_frac (+ bảng fallback)."""
    if not stats:
        raise ValueError("Không có thống kê val để tính ngưỡng")
    tau, pair, reenc = _light_thresholds(stats, cfg)
    return _finish_thresholds(tau, pair, reenc, fallback_rates(stats, tau, cfg), len(stats), cfg)


def thresholds_from_files(paths, cfg: Config) -> dict:
    """Như `thresholds` nhưng streaming: lượt 1 chỉ đọc phần nhẹ của mọi npz (tính tau), lượt 2 đọc regions
    từng file một, cộng dồn fail/tổng. Kết quả trùng `thresholds([load_valstats(p) ...], cfg)`."""
    paths = list(paths)
    if not paths:
        raise ValueError("Không có thống kê val để tính ngưỡng")
    tau, pair, reenc = _light_thresholds([load_valstats(p, regions=False) for p in paths], cfg)
    fails: dict = {thr: {} for thr in cfg.min_mask_frac_grid}
    count: dict[str, int] = {}
    for p in paths:
        _fallback_accumulate(load_valstats(p)["regions"], tau, cfg, fails, count)
    return _finish_thresholds(tau, pair, reenc, _fallback_finish(fails, count, cfg), len(paths), cfg)


def _light_thresholds(stats: list, cfg: Config) -> tuple:
    """tau (phân vị histogram nền), list median nền theo cặp, list median reenc."""
    hist = np.sum([np.asarray(s["bg_hist"], np.int64) for s in stats], axis=0)
    cum = np.cumsum(hist) / max(1, hist.sum())
    b = int(np.argmax(cum >= cfg.tau_percentile / 100.0 - 1e-12))
    tau = (b + 1) * HIST_W
    pair = [v for s in stats for v in s.get("pair_medians", {}).values()]
    reenc = [s.get("reenc_median", float("nan")) for s in stats]
    return tau, pair, reenc


def _finish_thresholds(tau: float, pair: list, reenc: list, rates: dict, n: int, cfg: Config) -> dict:
    ok = [thr for thr in cfg.min_mask_frac_grid if all(r <= cfg.fallback_max for r in rates[thr].values())]
    mis, seam_bg = cfg.bg_factor * _median_finite(pair), cfg.bg_factor * _median_finite(reenc)
    bad = {k: v for k, v in (("tau", tau), ("misaligned_thr", mis), ("seam_bg_thr", seam_bg)) if not np.isfinite(v)}
    if bad:
        raise GateError(f"Ngưỡng không hữu hạn (thiếu thống kê nền trên val?): {bad}")
    return {"tau": float(tau),
            "misaligned_thr": float(mis),
            "seam_bg_thr": float(seam_bg),
            "min_mask_frac": float(max(ok)) if ok else float(min(cfg.min_mask_frac_grid)),
            "min_mask_frac_rule_met": bool(ok),
            "n_val_targets": n,
            "fallback": {str(thr): {m: float(r) for m, r in d.items()} for thr, d in rates.items()}}


# ---------- Task 8: nhánh tăng cường rep/seam cho một target train ----------
# rep (label FAKE): dán một bộ phận mặt của fake_m[f] lên real[f]. seam (label REAL): dán đúng loại bộ phận đó
# từ frame lân cận real[f±δ] lên real[f], nên đường ghép xuất hiện ở cả hai lớp.


def _adrop(real: Video, frame_idx: int, level: str, kind: str, reason: str, method: str = "") -> dict:
    return {"level": level, "split": real.split, "method": method, "tid": real.tid, "video_id": real.video_id,
            "frame_idx": frame_idx, "kind": kind, "reason": reason}


def _median_bg(de: np.ndarray, bg: np.ndarray) -> float:
    """Median ΔE trên nền (người gọi phải bảo đảm bg không rỗng; nền rỗng → inf)."""
    return float(np.median(de[bg])) if bg.any() else float("inf")


def _read_cropped(path: Path, need: dict) -> dict:
    """need: idx -> list hộp. Đọc một lượt, mỗi idx lưu crop hợp của các hộp: idx -> (hộp_hợp, mảng)."""
    ub = {i: (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
          for i, bs in need.items()}
    fr = read_frames(path, list(need), crop=ub)
    return {i: (ub[i], fr[i]) for i in need}


def _view(store: dict, idx: int, box) -> np.ndarray:
    """Cắt hộp `box` (toạ độ frame gốc) từ crop hợp đã lưu của chỉ số idx."""
    (ux0, uy0, _, _), arr = store[idx]
    x0, y0, x1, y1 = box
    return arr[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0]


def _build_mask(parse_real, parse_other, real_crop, other_crop, eye_dist, s, rng, cfg, params,
                src_vis: bool = False):
    """Bước 5: mask từ cặp (real, nguồn). Trả str (lý do bỏ) hoặc dict kết quả. Thứ tự rng: [vùng, erode, soft_mask] × (≤ mask_tries).

    src_vis=True (rep): nội dung dán phải khác real thấy được, visible_de(real, nguồn) ≥ tau; không thì bốc lại.
    Hết lượt → lý do của lượt cuối ("small_mask" hoặc "invisible")."""
    labels = build_regions(parse_real, parse_other, eye_dist, cfg).labels.copy()
    for r in SAMPLE_REGIONS:
        if geo_iou(parse_real, parse_other, r, eye_dist) < cfg.geo_iou_min:
            labels[labels == REGION_ID[r]] = IGNORE
    dm = dm_mask(delta_e(real_crop, other_crop, cfg.de_blur_sigma), params["tau"], s)
    thr_px = int(np.ceil(params["min_mask_frac"] * labels.size))
    # bốc lại (vùng → erode → soft_mask) trên CHÍNH rng khi small_mask, tối đa mask_tries lần; no_mask drop ngay
    for n_try in range(1, max(1, cfg.mask_tries) + 1):
        regs = sample_regions(region_areas(labels, dm), thr_px, rng, cfg)
        if regs is None:
            return "no_mask"
        union = np.zeros(labels.shape, bool)
        for r in regs:
            union |= labels == REGION_ID[r]
        m0 = union & dm
        m0e, ek = erode_mask(m0, rng, cfg, s, thr_px)
        M, p = soft_mask(m0e, union, rng, cfg, s)
        mf = mask_frac_final(M, p["r"])
        if mf < params["min_mask_frac"]:
            last = "small_mask"
            continue
        dv = float("nan")
        if src_vis:
            dv = visible_de(real_crop, other_crop, M, p["r"], cfg.de_blur_sigma)
            if dv < params["tau"]:
                last = "invisible"
                continue
        return {"M": M, "m0e": m0e, "regs": regs, "erode_k": ek, "p": p, "mask_frac_final": mf,
                "mask_tries": n_try, "de_vis": dv}
    return last


def choose_seam(scored: list, tau: float):
    """Chọn láng giềng seam. scored: [(tries_idx 1-based trong cands[f], delta, de_vis)] của các ứng viên đã qua
    kiểm nền và geo_iou. Rỗng → "no_neighbor"; mọi de_vis ≥ tau → "seam_visible"; còn lại → (de_vis, tries_idx) nhỏ nhất."""
    if not scored:
        return "no_neighbor"
    best = min(scored, key=lambda t: (t[2], t[0]))
    return best if best[2] < tau else "seam_visible"


def _aug_row(path, mask_path, kind, tid, real, f, method, res, delta, tries, de_bg, geo_min, seed,
             jpeg_q) -> dict:
    p = res["p"]
    h, w = res["M"].shape[:2]
    return {"path": path, "mask_path": mask_path, "kind": kind, "label": 1 if kind == "rep" else 0, "tid": tid,
            "video_id": real.video_id, "frame_idx": f, "method": method, "regions": "+".join(res["regs"]),
            "k_reg": len(res["regs"]), "r": p["r"], "erode_k": res["erode_k"], "blur1_k": p["blur1_k"],
            "blur2_k": p["blur2_k"], "blur2_sigma": p["blur2_sigma"], "m0_frac": float(res["m0e"].mean()),
            "mask_frac_final": res["mask_frac_final"], "delta": delta, "tries": tries, "de_bg": de_bg,
            "geo_min": geo_min, "seed": seed, "mask_tries": res["mask_tries"],
            "de_vis": float(res.get("de_vis", float("nan"))), "w": w, "h": h, "jpeg_q": jpeg_q}


def build_aug_target(tid: str, real: Video, fakes: dict, keep: list, dets: dict, cfg: Config,
                     parser: FaceParser, params: dict, out_dir: Path) -> tuple[list, list]:
    """Nhánh tăng cường cho một target train (file chốt, bước 3-5). Trả (rows manifest_aug, drops).

    `keep`/`dets` của video real; `out_dir` là gốc dataset (out_root/ffpp). Mỗi video chỉ đọc một lượt tuần tự.
    Mọi xử lý và mọi ảnh lưu đều ở độ phân giải gốc của crop (không resize). Chỉ crop ngữ cảnh được giữ trong bộ nhớ.

    Ghi chú cột: `m0_frac` tính SAU erode; `tries` chỉ đếm ứng viên δ nằm trong khung; với seam, `method` = m'
    (nguồn hình dạng mask, label vẫn là REAL). Frame có nền rỗng bị bỏ qua khi kiểm lag/misaligned và làm
    ứng viên seam bị loại (de_bg = inf). Lý do "no_usable_method" (U_f rỗng) là phần mở rộng được chấp nhận (R13).
    """
    if real.split != "train":
        raise GateError(f"build_aug_target chỉ chạy cho target thuộc train, nhận split={real.split!r} (tid={tid})")
    out_dir = Path(out_dir)
    keep = [int(f) for f in keep]
    methods = sorted(fakes)
    drops: list = []
    rows: list = []
    n_real = count_frames(real.path)
    L = cfg.lag_shifts
    # fake là real cắt giữa theo W (F2F/NT) → căn bằng dx; khác H → không căn được: bỏ method (video-level)
    sz_real = frame_size(real.path)
    dxs, wfs = {}, {}
    for m in list(methods):
        try:
            sz_f = frame_size(fakes[m].path)
            if min(sz_f) <= 0:  # mở được nhưng không có frame (kích thước 0x0)
                raise IOError(f"Video không có kích thước frame: {fakes[m].path}")
        except IOError:  # video fake không mở được: chỉ bỏ method này
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "unreadable", m))
            continue
        dx = align_dx(sz_real, sz_f)
        if dx is None:
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "size_mismatch", m))
        else:
            dxs[m], wfs[m] = dx, sz_f[0]
    fakes = {m: fakes[m] for m in methods}
    # cột của cbox/box mà fake m phủ được (None: không phủ)
    def ccols(m, b):
        return align_cols(b, dxs[m], wfs[m])

    # δ ứng viên và rng_s từng frame (thứ tự rút: ứng viên, rồi m', vùng, erode, soft_mask)
    rng_s, cands = {}, {}
    for f in keep:
        rng = np.random.default_rng(item_seed(tid, f, "seam"))
        lst = []
        for _ in range(cfg.seam_tries):
            d = int(rng.integers(cfg.seam_delta[0], cfg.seam_delta[1] + 1))
            d *= 1 if rng.random() < 0.5 else -1
            if not 0 <= f + d < n_real:
                d = -d
            if 0 <= f + d < n_real:
                lst.append(d)
        rng_s[f], cands[f] = rng, lst

    # hộp crop biết trước từ dets: chỉ giữ crop ngữ cảnh của từng (video, chỉ số) cần dùng, không giữ cả frame
    W, H = frame_size(real.path)
    geo = {}
    for f in keep:
        box = crop_box(dets[f].box, W, H, cfg)
        cbox = ctx_box(box, W, H, cfg.ctx_scale)
        eye = float(np.linalg.norm(np.asarray(dets[f].kps[1], float) - np.asarray(dets[f].kps[0], float)))
        geo[f] = (box, cbox, eye, scale_px(eye, cfg))

    # một lượt đọc mỗi video; một chỉ số có thể cần nhiều cbox (của các f khác nhau) nên lưu hộp hợp
    real_need: dict = {}
    for f in keep:
        for i in [f] + [f + d for d in cands[f]]:
            real_need.setdefault(i, []).append(geo[f][1])
    real_st = _read_cropped(real.path, real_need)

    def _read_fake(m):
        n_m = count_frames(fakes[m].path)
        need: dict = {}
        for f in keep:
            cols = ccols(m, geo[f][1])
            if cols is None:
                continue
            for sh in range(-L, L + 1):
                if 0 <= f + sh < n_m:
                    need.setdefault(f + sh, []).append(_fake_box(geo[f][1], cols, dxs[m]))
        return _read_cropped(fakes[m].path, need) if need else {}

    fake_st = {}
    for m in list(methods):
        try:
            fake_st[m] = _read_fake(m)
        except (IOError, IndexError):  # video fake hỏng/không có frame: chỉ bỏ method này
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "unreadable", m))

    # nền từng frame keep (parse crop ngữ cảnh của real)
    bgs = {f: background_mask(face_hull(parser.parse([_view(real_st, f, geo[f][1])])[0]), cfg) for f in keep}

    # lệch pha (lag) / misaligned theo method; frame có nền rỗng bị bỏ qua (như val_target_stats)
    dropped = set()
    for m in methods:
        e0, flags = [], []
        for f in keep:
            box, cbox, eye, s = geo[f]
            cols = ccols(m, cbox)
            if f not in fake_st[m] or cols is None or not bgs[f][:, cols[0]:cols[1]].any():
                continue
            bg = bgs[f][:, cols[0]:cols[1]]
            rc = _view(real_st, f, cbox)[:, cols[0]:cols[1]]
            fcb = _fake_box(cbox, cols, dxs[m])
            e = np.full(2 * L + 1, np.inf)
            for sh in range(-L, L + 1):
                if f + sh in fake_st[m]:
                    e[sh + L] = _median_bg(delta_e(rc, _view(fake_st[m], f + sh, fcb), cfg.de_blur_sigma), bg)
            flags.append(frame_lagged(e, cfg.lag_margin))
            e0.append(e[L])
        if pair_lagged(flags, cfg.lag_frac):
            dropped.add(m)
            drops.append(_adrop(real, -1, "video", "rep", "lag", m))
        elif e0 and float(np.median(e0)) > params["misaligned_thr"]:
            dropped.add(m)
            drops.append(_adrop(real, -1, "video", "rep", "misaligned", m))

    # từng frame: seam trước, rồi rep
    base = Path("aug") / "train"
    for f in keep:
        box, cbox, eye, s = geo[f]
        bg = bgs[f]
        rc = _view(real_st, f, box)
        U = []
        for m in methods:
            if m in dropped:
                continue
            if not _full(box, ccols(m, box)):  # hộp crop không nằm trọn trong khung fake (đã dịch dx)
                drops.append(_adrop(real, f, "frame", "rep", "out_of_frame", m))
            elif f in fake_st[m]:
                U.append(m)
            else:  # fake ngắn hơn real: không có frame f
                drops.append(_adrop(real, f, "frame", "rep", "fake_short", m))
        if not U:
            drops.append(_adrop(real, f, "frame", "seam", "no_usable_method"))
            continue
        fcrops = [_view(fake_st[m], f, _fake_box(box, (0, box[2] - box[0]), dxs[m])) for m in U]
        parsed = parser.parse([rc] + fcrops)  # một lần gọi cho real và mọi fake của frame
        parse_real, pf, fc = parsed[0], dict(zip(U, parsed[1:])), dict(zip(U, fcrops))

        rng = rng_s[f]
        mp = U[int(rng.integers(0, len(U)))]
        sres = _build_mask(parse_real, pf[mp], rc, fc[mp], eye, s, rng, cfg, params)
        seam_fail = sres if isinstance(sres, str) else None
        if seam_fail is None:
            # duyệt MỌI ứng viên δ (không dừng ở ứng viên đạt đầu tiên): kiểm nền → geo_iou → mức thấy được trong mask
            real_ctx = _view(real_st, f, cbox)
            ok = []
            for i, d in enumerate(cands[f], 1):
                # nền rỗng → de_bg = inf → ứng viên bị loại
                de_bg = (_median_bg(delta_e(real_ctx, _view(real_st, f + d, cbox), cfg.de_blur_sigma), bg)
                         if bg.any() else float("inf"))
                if de_bg <= params["seam_bg_thr"]:
                    ok.append((i, d, de_bg, _view(real_st, f + d, box)))
            info, scored = {}, []
            if ok:
                parsed_nb = parser.parse([t[3] for t in ok])  # một lần gọi cho mọi láng giềng đạt nền
                for (i, d, de_bg, nb), parse_nb in zip(ok, parsed_nb):
                    geo_min = min(geo_iou(parse_real, parse_nb, r, eye) for r in sres["regs"])
                    if geo_min < cfg.geo_iou_min:
                        continue
                    dv = visible_de(rc, nb, sres["M"], sres["p"]["r"], cfg.de_blur_sigma)
                    scored.append((i, d, dv))
                    info[i] = (de_bg, geo_min, nb)
            pick = choose_seam(scored, params["tau"])
            if isinstance(pick, str):
                seam_fail = pick
        if seam_fail is not None:
            # seam hỏng không kéo rep theo: chỉ ghi drop seam, vẫn sinh rep của frame này
            drops.append(_adrop(real, f, "frame", "seam", seam_fail, mp))
        else:
            tries, d, dv = pick
            de_bg, geo_min, nb_crop = info[tries]
            rel = base / "seam" / tid / f"{f:05d}.jpg"
            mrel = base / "masks" / "seam" / tid / f"{f:05d}.png"
            save_img(out_dir / rel, paste(rc, nb_crop, sres["M"]), cfg.jpeg_quality)
            save_mask(out_dir / mrel, sres["m0e"].astype(np.uint8) * 255)
            rows.append(_aug_row(rel.as_posix(), mrel.as_posix(), "seam", tid, real, f, mp, {**sres, "de_vis": dv},
                                 d, tries, de_bg, geo_min, item_seed(tid, f, "seam"), cfg.jpeg_quality))

        for m in U:
            rr = np.random.default_rng(item_seed(tid, f, m, "rep"))
            res = _build_mask(parse_real, pf[m], rc, fc[m], eye, s, rr, cfg, params, src_vis=True)
            if isinstance(res, str):
                drops.append(_adrop(real, f, "frame", "rep", res, m))
                continue
            rel = base / "rep" / m / tid / f"{f:05d}.jpg"
            mrel = base / "masks" / f"rep_{m}" / tid / f"{f:05d}.png"
            save_img(out_dir / rel, paste(rc, fc[m], res["M"]), cfg.jpeg_quality)
            save_mask(out_dir / mrel, res["m0e"].astype(np.uint8) * 255)
            rows.append(_aug_row(rel.as_posix(), mrel.as_posix(), "rep", tid, real, f, m, res, 0, 0,
                                 float("nan"), float("nan"), item_seed(tid, f, m, "rep"), cfg.jpeg_quality))
    return rows, drops


def seam_fraction(raw_counts: dict, aug_counts: dict) -> dict:
    """Tỉ lệ ảnh seam trong lớp real và ảnh rep trong lớp fake (mẫu 0 → 0.0)."""
    def frac(a, b):
        return a / (a + b) if (a + b) else 0.0
    return {"real": frac(aug_counts.get("seam", 0), raw_counts.get("real", 0)),
            "fake": frac(aug_counts.get("rep", 0), raw_counts.get("fake", 0))}


# ---------- Task 9: main, chạy tiếp, chốt kiểm, Celeb-DF ----------
# Đơn vị chạy tiếp (R15): FF++ = một target (tid): raw của video real + các fake của nó, cộng valstats (val)
# hoặc aug (train). State ghi theo thứ tự parquet → .done (cuối cùng). Celeb-DF: đơn vị = một video.
RAW_COLS = ["path", "split", "label", "method", "tid", "video_id", "frame_idx", "crop_x0", "crop_y0", "crop_x1",
            "crop_y1", "src_w", "src_h", "det_score", "face_px", "yaw", "eye_dist", "w", "h", "jpeg_q"]
AUG_COLS = ["path", "mask_path", "kind", "label", "tid", "video_id", "frame_idx", "method", "regions", "k_reg", "r",
            "erode_k", "blur1_k", "blur2_k", "blur2_sigma", "m0_frac", "mask_frac_final", "delta", "tries", "de_bg",
            "geo_min", "seed", "mask_tries", "de_vis", "w", "h", "jpeg_q"]
DROP_COLS = ["level", "split", "method", "tid", "video_id", "frame_idx", "kind", "reason"]
CELEB_COLS = ["path", "label", "source_dir", "video_id", "frame_idx", "crop_x0", "crop_y0", "crop_x1", "crop_y1",
              "src_w", "src_h", "det_score", "face_px", "yaw", "w", "h", "jpeg_q"]
CELEB_LIST = "List_of_testing_videos.txt"
GRID_N = 20


@dataclass
class Target:
    split: str
    tid: str
    real: Video | None
    fakes: dict  # method -> Video


def ffpp_targets(videos: list[Video]) -> dict[str, list[Target]]:
    """Gom video theo (split, tid); mỗi split một list target theo tid tăng dần."""
    by: dict = {}
    for v in videos:
        d = by.setdefault((v.split, v.tid), {"real": None, "fakes": {}})
        if v.method == "real":
            d["real"] = v
        elif v.method in d["fakes"]:
            raise ValueError(f"tid {v.tid} có hai video fake cùng method {v.method}: "
                             f"{d['fakes'][v.method].path}, {v.path}")
        else:
            d["fakes"][v.method] = v
    out: dict[str, list[Target]] = {s: [] for s in SPLITS}
    for (sp, tid), d in sorted(by.items()):
        out[sp].append(Target(sp, tid, d["real"], d["fakes"]))
    return out


def _ffpp_dir(cfg: Config) -> Path:
    return Path(cfg.out_root) / "ffpp"


def _celeb_dir(cfg: Config) -> Path:
    return Path(cfg.out_root) / "celebdf"


def _target_files(cfg: Config, t: Target) -> dict:
    d = _ffpp_dir(cfg) / "_state" / t.split
    return {"raw": d / f"{t.tid}.parquet", "aug": d / f"{t.tid}_aug.parquet",
            "drops": d / f"{t.tid}_drops.parquet", "done": d / f"{t.tid}.done"}


def _celeb_files(cfg: Config, v: Video) -> dict:
    d = _celeb_dir(cfg) / "_state"
    return {"raw": d / f"{v.video_id}.parquet", "drops": d / f"{v.video_id}_drops.parquet",
            "done": d / f"{v.video_id}.done"}


THRESH_KEYS = ("tau", "misaligned_thr", "seam_bg_thr", "min_mask_frac")


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def config_sha256(cfg: Config) -> str:
    return _sha_json(config_json(cfg))


# R18: trường KHÔNG vào stamp của `.done` (không đổi nội dung đầu ra của một đơn vị):
STAMP_EXCLUDE = frozenset({
    "device",               # chỉ chọn thiết bị chạy model, không đổi luật xử lý
    "celebdf_root",         # chỉ bật/tắt Bước 7; không ảnh hưởng đơn vị FF++
    "data_root",            # vị trí dữ liệu nguồn (chuyển ổ đĩa không đổi nội dung; trùng nội dung kiểm bằng SHA-256)
    "out_root",             # vị trí đầu ra (đường dẫn trong manifest là tương đối)
    "splits_dir",           # vị trí file split; nội dung split được kiểm lại mỗi lần chạy (ffpp_videos, final_checks)
    "seam_balance_max",     # chỉ là ngưỡng chốt kiểm sau gộp
    "mask_keep_ratio_min",  # chỉ là ngưỡng chốt kiểm sau gộp
    "phash_max_hamming",    # chỉ dùng cho báo cáo pHash trong summary
})
# fallback_max, min_mask_frac_grid vẫn ở trong: chúng quyết định params, đơn vị train còn stamp thêm params_sha256.


def stamp_sha256(cfg: Config) -> str:
    """SHA-256 của các trường Config ảnh hưởng nội dung đầu ra (mọi trường trừ STAMP_EXCLUDE)."""
    return _sha_json({k: v for k, v in config_json(cfg).items() if k not in STAMP_EXCLUDE})


def params_sha256(params: dict) -> str:
    """SHA-256 của JSON chuẩn (sort_keys) chỉ gồm các khóa ngưỡng dùng cho aug."""
    return _sha_json({k: params[k] for k in THRESH_KEYS})


def _stamp(cfg: Config, params: dict | None = None) -> dict:
    """Nội dung `.done` (R17/R18): stamp_sha256; đơn vị train thêm params_sha256."""
    d = {"stamp_sha256": stamp_sha256(cfg)}
    if params is not None:
        d["params_sha256"] = params_sha256(params)
    return d


def _is_done(done: Path, stamp: dict) -> bool:
    """Đơn vị xong khi `.done` là JSON khớp mọi khóa của stamp hiện tại; thiếu/cũ/rỗng/lệch → chưa xong."""
    try:
        rec = json.loads(Path(done).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(rec, dict) and all(rec.get(k) == v for k, v in stamp.items())


def _write_parquet(path: Path, rows, cols: list) -> None:
    """Ghi parquet nguyên tử (file tạm rồi os.replace). rows: list dict hoặc DataFrame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=cols)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _concat_parquets(paths, cols: list) -> pd.DataFrame:
    dfs = [pd.read_parquet(p) for p in paths if Path(p).exists()]
    dfs = [d for d in dfs if len(d)]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=cols)


def _clean_target(cfg: Config, t: Target) -> None:
    """Xóa mọi đầu ra dở của một target: ảnh raw từng video_id, ảnh aug, state, valstats, mp4 reenc tạm."""
    ff = _ffpp_dir(cfg)
    for v in ([t.real] if t.real is not None else []) + list(t.fakes.values()):
        shutil.rmtree(ff / "raw" / t.split / v.method / v.video_id, ignore_errors=True)
    if t.split == "train":
        aug = ff / "aug" / "train"
        for d in [*(aug / "rep").glob(f"*/{t.tid}"), aug / "seam" / t.tid, *(aug / "masks").glob(f"*/{t.tid}")]:
            shutil.rmtree(d, ignore_errors=True)
    for p in _target_files(cfg, t).values():
        p.unlink(missing_ok=True)
    _valstats_path(cfg, t.tid).unlink(missing_ok=True)
    (ff / "_state" / "tmp" / f"{t.tid}.mp4").unlink(missing_ok=True)


def _clean_celeb(cfg: Config, v: Video) -> None:
    shutil.rmtree(_celeb_dir(cfg) / "test" / v.method / v.video_id, ignore_errors=True)
    for p in _celeb_files(cfg, v).values():
        p.unlink(missing_ok=True)


# Callback báo tiến độ (chỉ giao diện): mặc định None → _tick không làm gì. Đặt bởi _run_units (workers=1)
# hoặc _worker_init (workers>1, đẩy key vào queue của process cha).
_PROGRESS_CB = None


def _tick(key: str) -> None:
    """Báo xong một bước của đơn vị `key` (không ảnh hưởng kết quả xử lý)."""
    cb = _PROGRESS_CB
    if cb is not None:
        try:
            cb(key)
        except Exception:  # lỗi hiển thị (vd stderr đóng) không được thành lỗi của đơn vị
            pass


def _ffpp_unit(t: Target, cfg: Config, params: dict | None, reencoder, det: FaceDetector,
               parser: FaceParser | None) -> None:
    """Chạy trọn một target FF++ rồi ghi state; `.done` ghi sau cùng."""
    if t.real is None:
        raise FileNotFoundError(f"tid {t.tid}: thiếu video real {REAL_DIR}/{t.tid}.mp4")
    ff = _ffpp_dir(cfg)
    rr = process_raw_video(t.real, cfg, det, ff)
    _tick(t.tid)
    rows, drops, aug_rows = list(rr.rows), list(rr.drops), []
    for m in sorted(t.fakes):
        r = process_raw_video(t.fakes[m], cfg, det, ff)
        _tick(t.tid)
        rows += r.rows
        drops += r.drops
    if t.split == "val" and rr.keep:
        tmp = ff / "_state" / "tmp" / f"{t.tid}.mp4"  # reenc chỉ ở val (ngưỡng nền seam)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            reencoder(t.real.path, tmp, cfg.crf)
            n_re, n_real = count_frames(tmp), count_frames(t.real.path)
            if n_re != n_real:  # reenc lệch số frame → median reenc sai; target này thành lỗi cô lập
                raise IOError(f"reenc lệch số frame: {n_re} != {n_real} (tid={t.tid})")
            val_target_stats(t.tid, t.real, t.fakes, rr.keep, rr.dets, cfg, parser, tmp)
            _tick(t.tid)
        finally:
            tmp.unlink(missing_ok=True)
    elif t.split == "train" and rr.keep:
        aug_rows, ad = build_aug_target(t.tid, t.real, t.fakes, rr.keep, rr.dets, cfg, parser, params, ff)
        drops += ad
        _tick(t.tid)
    f = _target_files(cfg, t)
    _write_parquet(f["raw"], rows, RAW_COLS)
    if t.split == "train":
        _write_parquet(f["aug"], aug_rows, AUG_COLS)
    _write_parquet(f["drops"], drops, DROP_COLS)
    _write_text(f["done"], json.dumps(_stamp(cfg, params if t.split == "train" else None)))


def _celeb_unit(v: Video, cfg: Config, det: FaceDetector) -> None:
    r = process_raw_video(v, cfg, det, _celeb_dir(cfg), dataset="celebdf")
    _tick(v.video_id)
    f = _celeb_files(cfg, v)
    _write_parquet(f["raw"], r.rows, CELEB_COLS)
    _write_parquet(f["drops"], r.drops, DROP_COLS)
    _write_text(f["done"], json.dumps(_stamp(cfg)))


def _clean_unit(kind: str, payload: tuple) -> None:
    (_clean_target if kind == "ffpp" else _clean_celeb)(payload[1], payload[0])


def _exec_unit(kind: str, payload: tuple, det, parser) -> dict | None:
    """Chạy một đơn vị. Lỗi thường → dọn phần dở, trả dict lỗi (chạy tiếp đơn vị khác). GateError ném tiếp."""
    try:
        if kind == "ffpp":
            _ffpp_unit(*payload, det=det, parser=parser)
        else:
            _celeb_unit(*payload, det=det)
        return None
    except GateError:
        raise
    except Exception as e:  # noqa: BLE001 — lỗi một đơn vị không dừng cả lượt chạy
        tb = traceback.format_exc()
        try:
            _clean_unit(kind, payload)
        except Exception:  # noqa: BLE001
            pass
        return {"type": type(e).__name__, "message": str(e), "traceback": tb}


# Worker của ProcessPoolExecutor: mỗi process tự nạp model một lần (R3: chỉ dùng factory mặc định).
_WORKER: dict = {}


def _worker_init(device: str, need_parser: bool, progress_q=None) -> None:
    global _PROGRESS_CB
    if progress_q is not None:
        def _put(key: str) -> None:
            try:
                progress_q.put(key)
            except Exception:  # noqa: BLE001 — Manager đã đóng: bỏ tick, không làm hỏng xử lý
                pass
        _PROGRESS_CB = _put
    _WORKER["det"] = RetinaFaceSBI(device)
    _WORKER["parser"] = BiSeNetParser(device) if need_parser else None


def _worker_exec(kind: str, payload: tuple) -> dict | None:
    return _exec_unit(kind, payload, _WORKER["det"], _WORKER["parser"])


class _Models:
    """Detector/parser: dùng bản được tiêm, nếu không thì tạo muộn (chỉ khi có đơn vị cần chạy)."""

    def __init__(self, cfg: Config, det=None, parser=None):
        self.cfg, self._det, self._parser = cfg, det, parser
        self.injected = det is not None or parser is not None

    def det(self):
        if self._det is None:
            self._det = RetinaFaceSBI(self.cfg.device)
        return self._det

    def parser(self):
        if self._parser is None:
            self._parser = BiSeNetParser(self.cfg.device)
        return self._parser


class _Unit(NamedTuple):
    key: str
    kind: str  # "ffpp" | "celebdf"
    payload: tuple  # (Target|Video, cfg, ...) — phải pickle được khi workers > 1
    done: Path
    err: Path
    need_parser: bool
    stamp: dict  # nội dung `.done` mong đợi (R17)
    n_steps: int = 1  # số bước tiến trình: số video (+1 bước hậu xử lý val/train); Celeb-DF = 1


class WorkerCrash(RuntimeError):
    """Worker chết (BrokenProcessPool): các đơn vị chưa xong KHÔNG bị ghi lỗi, để chạy lại ở lần sau."""


def _collect(futs: dict, finish) -> None:
    """Thu kết quả các future. Lỗi riêng của một đơn vị (đã trả dict) → finish. BrokenProcessPool → hủy các
    future còn lại, không ghi lỗi cho đơn vị đang chờ (không biết đơn vị nào gây chết) rồi ném WorkerCrash."""
    for fut in as_completed(futs):
        try:
            res = fut.result()
        except BrokenProcessPool as e:
            for f in futs:
                f.cancel()
            raise WorkerCrash("worker crash (BrokenProcessPool) — rerun; consider --workers 1") from e
        finish(futs[fut], res)


def _prefetch_weights(need_parser: bool) -> None:
    """Dựng detector/parser trên CPU một lần ở process cha để kích hoạt tải trọng số vào cache."""
    det = RetinaFaceSBI(device="cpu")
    parser = BiSeNetParser(device="cpu") if need_parser else None
    del det, parser


class _ProgressCounts:
    """Đếm ok/lỗi của các đơn vị vừa chạy xong (chỉ phục vụ hiển thị thanh tiến trình)."""

    def __init__(self) -> None:
        self.ok = 0
        self.err = 0

    def add(self, res: dict | None) -> dict:
        """Nhận kết quả một đơn vị (None = ok, dict = lỗi), trả postfix cho tqdm."""
        if res is None:
            self.ok += 1
        else:
            self.err += 1
        return self.postfix()

    def postfix(self) -> dict:
        return {"ok": self.ok, "lỗi": self.err}


class _StepProgress:
    """Cộng dồn tiến độ theo bước cho thanh tqdm; an toàn đa luồng (tick đến từ thread đọc queue)."""

    def __init__(self, bar, units: list) -> None:
        self.bar = bar
        self.n_steps = {u.key: u.n_steps for u in units}
        self.ticks = {u.key: 0 for u in units}
        self.finished: set = set()
        self.lock = threading.Lock()

    def tick(self, key: str) -> None:
        with self.lock:
            # tick muộn sau khi đơn vị đã finish (đã bù đủ) hoặc vượt n_steps → bỏ qua, không vượt total
            if key in self.finished or key not in self.n_steps or self.ticks[key] >= self.n_steps[key]:
                return
            self.ticks[key] += 1
            self.bar.update(1)

    def finish(self, key: str) -> None:
        """Đơn vị xong (ok/lỗi): bù các bước chưa nhận tick cho đủ n_steps."""
        with self.lock:
            if key in self.finished or key not in self.n_steps:
                return
            self.finished.add(key)
            rem = self.n_steps[key] - self.ticks[key]
            if rem > 0:
                self.ticks[key] += rem
                self.bar.update(rem)


def _run_units(units: list, workers: int, models: _Models, cfg: Config, retry_failed: bool, label: str,
               progress: bool = True) -> list:
    """Chạy các đơn vị chưa `.done`. Trả list key bị lỗi (lỗi mới + lỗi cũ bị bỏ qua khi không --retry-failed).
    Thanh tqdm (stderr) chỉ là giao diện: không ảnh hưởng kết quả; tự tắt khi stderr không phải TTY.
    Đơn vị đếm của thanh = bước (video, + bước hậu xử lý), tiến độ báo từ chỗ làm việc qua `_tick`."""
    global _PROGRESS_CB
    errored, todo = [], []
    n_done = 0
    for u in units:
        if _is_done(u.done, u.stamp):
            n_done += 1
            continue
        if u.err.exists() and not retry_failed:
            errored.append(u.key)
            continue
        _clean_unit(u.kind, u.payload)  # thiếu .done → xóa phần dở rồi chạy lại
        u.err.unlink(missing_ok=True)
        todo.append(u)
    skipped = f", bỏ qua {n_done} đã xong" if n_done else ""
    if errored:
        skipped += f", {len(errored)} lỗi cũ"
    counts = _ProgressCounts()

    with tqdm(total=sum(u.n_steps for u in todo), desc=f"{label}{skipped}", unit="video",
              file=sys.stderr, disable=True if not progress else None, dynamic_ncols=True) as bar:
        # with: đóng thanh đúng cách cả khi GateError/WorkerCrash
        prog = _StepProgress(bar, todo)

        def finish(u: _Unit, res: dict | None) -> None:
            bar.set_postfix(counts.add(res), refresh=False)
            prog.finish(u.key)
            if res is None:
                return
            _write_text(u.err, json.dumps(res, ensure_ascii=False, indent=1))
            errored.append(u.key)
            tqdm.write(f"[lỗi] {label} {u.key}: {res['type']}: {res['message']}", file=sys.stderr)

        # Thread refresh mỗi 1 s để elapsed/ETA chạy cả khi chưa có tick (bar tắt thì không cần)
        stop = threading.Event()
        refresher = None
        if todo and not getattr(bar, "disable", False):
            def _refresh_loop() -> None:
                while not stop.wait(1.0):
                    try:
                        bar.refresh()
                    except Exception:  # noqa: BLE001
                        pass
            refresher = threading.Thread(target=_refresh_loop, daemon=True)
            refresher.start()
        try:
            if workers <= 1:
                _PROGRESS_CB = prog.tick
                try:
                    for u in todo:
                        finish(u, _exec_unit(u.kind, u.payload, models.det(),
                                             models.parser() if u.need_parser else None))
                finally:
                    _PROGRESS_CB = None
            elif todo:
                if models.injected:
                    raise ValueError("--workers > 1 chỉ dùng với detector/parser mặc định (mỗi worker tự nạp model)")
                # Tải trọng số một lần ở process cha (CPU) để các worker không tải đồng thời, ghi đè lên cùng file
                # cache. Process cha không bao giờ chạm CUDA; model dựng xong bị xóa ngay.
                _prefetch_weights(any(u.need_parser for u in todo))
                mgr = multiprocessing.Manager()
                q = reader = None
                try:
                    q = mgr.Queue()

                    def _read_loop() -> None:
                        while True:
                            try:
                                key = q.get(timeout=0.2)
                            except queue.Empty:
                                continue
                            except Exception:  # noqa: BLE001 — Manager đóng giữa chừng
                                return
                            if key is None:  # sentinel: dừng
                                return
                            prog.tick(key)
                    reader = threading.Thread(target=_read_loop, daemon=True)
                    reader.start()
                    init = (cfg.device, any(u.need_parser for u in todo), q)
                    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=init) as ex:
                        futs = {ex.submit(_worker_exec, u.kind, u.payload): u for u in todo}
                        try:
                            _collect(futs, finish)
                        except (GateError, WorkerCrash):
                            ex.shutdown(wait=True, cancel_futures=True)
                            raise
                finally:
                    try:
                        if reader is not None:
                            q.put(None)  # sentinel đứng sau mọi tick còn lại (FIFO) rồi mới join
                            reader.join(timeout=10)
                    except Exception:  # noqa: BLE001
                        pass
                    mgr.shutdown()
        finally:
            stop.set()
            if refresher is not None:
                refresher.join(timeout=2)
    return errored


def _target_units(cfg: Config, targets: list, params: dict | None, reencoder) -> list:
    errs = _ffpp_dir(cfg) / "_state" / "errors"
    return [_Unit(t.tid, "ffpp", (t, cfg, params, reencoder), _target_files(cfg, t)["done"],
                  errs / f"{t.tid}.json", t.split != "test", _stamp(cfg, params),
                  1 + len(t.fakes) + (t.split != "test")) for t in targets]


# ---- params.json ----


def config_json(cfg: Config) -> dict:
    """Mọi trường Config dạng JSON (Path → str, tuple → list)."""
    out = {}
    for f in dataclasses.fields(Config):
        v = getattr(cfg, f.name)
        out[f.name] = str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v
    return out


def _versions() -> dict:
    try:
        torch_v = importlib.metadata.version("torch")  # không import torch
    except importlib.metadata.PackageNotFoundError:
        torch_v = None
    ffv = None
    ff = shutil.which("ffmpeg")
    if ff:
        try:
            r = subprocess.run([ff, "-version"], capture_output=True, text=True, timeout=60)
            ffv = r.stdout.splitlines()[0] if r.stdout else None
        except (OSError, subprocess.SubprocessError):
            ffv = None
    return {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            "torch": torch_v, "ffmpeg": ffv}


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


def _git_dirty() -> bool | None:
    """True nếu thư mục script có thay đổi chưa commit; None nếu không có git."""
    try:
        r = subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).resolve().parent,
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(r.stdout.strip()) if r.returncode == 0 else None


def build_params(valstat_paths: list, cfg: Config) -> dict:
    """Ngưỡng (streaming qua các npz val) + config, hash, phiên bản, commit."""
    th = thresholds_from_files(valstat_paths, cfg)
    return {**th, "config": config_json(cfg), "config_sha256": config_sha256(cfg),
            "stamp_sha256": stamp_sha256(cfg),
            "versions": _versions(), "git_commit": _git_commit(), "git_dirty": _git_dirty()}


# ---- SHA-256 video, pHash ----


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def video_sha256s(paths, cache_path: Path) -> dict[str, str]:
    """path → SHA-256 (đọc theo khối). Cache trong `cache_path`, khóa "path|size|mtime_ns"."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    out = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        st = p.stat()
        key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        if key not in cache:
            cache[key] = _sha256_file(p)
        out[str(p)] = cache[key]
    _write_text(cache_path, json.dumps(cache, indent=0, sort_keys=True))
    return out


def phash64(img: np.ndarray) -> np.uint64:
    """pHash 64 bit: xám, resize 32×32 INTER_AREA, DCT, khối 8×8 góc trên trái, bit = hệ số > median."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].ravel()
    bits = (d > np.median(d)).astype(np.uint8)
    return np.uint64(int(np.packbits(bits).view(">u8")[0]))


def near_duplicates(a: dict, b: dict, max_h: int, chunk: int = 1024) -> list[tuple]:
    """Các cặp (khóa a, khóa b, Hamming) có Hamming ≤ max_h. XOR + bitwise_count theo khối hàng của a."""
    ka, kb = list(a), list(b)
    if not ka or not kb:
        return []
    va = np.array([a[k] for k in ka], np.uint64)
    vb = np.array([b[k] for k in kb], np.uint64)
    out = []
    for i0 in range(0, len(ka), chunk):
        h = np.bitwise_count(va[i0:i0 + chunk, None] ^ vb[None, :])
        for i, j in zip(*np.nonzero(h <= max_h)):
            out.append((ka[i0 + int(i)], kb[int(j)], int(h[i, j])))
    return out


def _real_phashes(ff: Path, man_raw: pd.DataFrame, split: str) -> dict:
    sub = man_raw[(man_raw.split == split) & (man_raw.label == 0)]
    out = {}
    for path, vid, f in zip(sub.path, sub.video_id, sub.frame_idx):
        img = cv2.imread(str(ff / path))
        if img is not None:
            out[f"{vid}/{int(f)}"] = phash64(img)
    return out


def _balance_one(R: int, F: int, aug: pd.DataFrame) -> tuple[str | None, list]:
    """Một nhóm (một target): p_real = S/(R+S), p_fake = P/(F+P); trả (kind bị bớt, chỉ số bị bỏ)."""
    S = int((aug.kind == "seam").sum())
    P = int((aug.kind == "rep").sum())
    p_real = S / (R + S) if (R + S) else 0.0
    p_fake = P / (F + P) if (F + P) else 0.0
    # Giữ S' = floor(P·R/F) (seam) hoặc P' = floor(S·F/R) (rep) bằng số nguyên (tương đương công thức p_fake·R/(1−p_fake)
    # nhưng không dính sai số float). Dung sai một mẫu: bên cao hơn chỉ bị bỏ khi vẫn cao hơn bên kia dù bên kia thêm
    # một mẫu. Lý do: sau floor nguyên, khi tỉ lệ không nguyên bên bị cắt có thể thấp hơn hẳn bên kia, nên gọi lại sẽ
    # cắt chiều ngược lại (mất idempotent).
    if p_real > p_fake and p_real > (P + 1) / (F + P + 1):
        kind, keep_n, total = "seam", (P * R // F if F else 0), S
    elif p_fake > p_real and p_fake > (S + 1) / (R + S + 1):
        kind, keep_n, total = "rep", (S * F // R if R else 0), P
    else:
        return None, []

    def key(i):
        r = aug.loc[i]
        parts = (r.tid, int(r.frame_idx)) if kind == "seam" else (r.tid, int(r.frame_idx), r.method)
        return (item_seed(*parts, "balance"), *parts)
    idx = [i for i, k in zip(aug.index, aug.kind) if k == kind]
    return kind, sorted(idx, key=key)[:max(0, total - keep_n)]


def balance_aug(man_raw_train: pd.DataFrame, man_aug: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Cân bằng seam_fraction THEO TỪNG TARGET (file chốt, Bước 6; v2). Hàm thuần, xác định.

    Trong mỗi tid: p_real = S/(R+S), p_fake = P/(F+P); bên cao hơn bị bỏ bớt về mức bên kia: seam có
    item_seed(tid, f, "balance") nhỏ nhất, hoặc rep có item_seed(tid, f, method, "balance") nhỏ nhất.
    Cân theo target (không toàn cục) để seam và rep có cùng phân bố target, do đó cùng phân bố cỡ mặt
    (smoke v2: target mặt nhỏ ít seam → cân toàn cục để seam thiên về mặt lớn). Ảnh/mask giữ trên đĩa.
    Trả (man_aug đã giữ, list drops reason "balance").
    """
    if not len(man_aug):
        return man_aug, []
    tr = man_raw_train[man_raw_train.split == "train"] if len(man_raw_train) else man_raw_train
    if len(tr):
        R_t = tr[tr.label == 0].groupby("tid").size().to_dict()
        F_t = tr[tr.label == 1].groupby("tid").size().to_dict()
    else:
        R_t, F_t = {}, {}
    drops, drop_idx = [], []
    for tid in sorted(set(man_aug.tid)):
        sub = man_aug[man_aug.tid == tid]
        kind, idx = _balance_one(int(R_t.get(tid, 0)), int(F_t.get(tid, 0)), sub)
        for i in idx:
            r = man_aug.loc[i]
            drops.append({"level": "sample", "split": "train", "method": r.method, "tid": r.tid,
                          "video_id": r.video_id, "frame_idx": int(r.frame_idx), "kind": kind, "reason": "balance"})
        drop_idx += idx
    return man_aug.drop(index=drop_idx).reset_index(drop=True), drops


# ---- chốt kiểm ----


def final_checks(man_raw: pd.DataFrame, man_aug: pd.DataFrame, cfg: Config, video_hashes: dict) -> None:
    """Chốt kiểm FF++ (file chốt, Bước 6 + Chống trùng lớp 1–3). Sai → GateError."""
    if len(man_raw):
        for col in ("video_id", "tid"):
            n = man_raw.groupby(col)["split"].nunique()
            bad = sorted(n[n > 1].index)
            if bad:
                raise GateError(f"{col} xuất hiện ở nhiều split: {bad[:10]}")
    train_tids = set(man_raw.loc[man_raw.split == "train", "tid"]) if len(man_raw) else set()
    extra = sorted(set(man_aug.tid) - train_tids) if len(man_aug) else []
    if extra:
        raise GateError(f"manifest_aug có tid không thuộc train: {extra[:10]}")
    if len(man_raw) and not len(man_aug) and ((man_raw.split == "train") & (man_raw.label == 0)).any():
        raise GateError("manifest_aug rỗng dù có target train giữ được frame real (nhánh aug không sinh ảnh nào)")
    if video_hashes:
        splits = load_splits(cfg.splits_dir)
        by: dict = {}
        for p, h in video_hashes.items():
            sp = splits.get(Path(p).stem.partition("_")[0])  # split theo id target (a của a_b)
            if sp is not None:
                by.setdefault(h, []).append((sp, str(p)))
        bad = [v for v in by.values() if len({sp for sp, _ in v}) > 1]
        if bad:
            raise GateError(f"sha256 trùng giữa các split ({len(bad)} nhóm), ví dụ: {bad[0][:4]}")
    if len(man_aug):
        ratio = man_aug.mask_frac_final.astype(float).to_numpy() / man_aug.m0_frac.astype(float).to_numpy()
        ratio = ratio[np.isfinite(ratio)]
        med = float(np.median(ratio)) if len(ratio) else float("nan")
        if not med >= cfg.mask_keep_ratio_min:
            raise GateError(f"mask: median mask_frac_final/m0_frac = {med:.3f} < {cfg.mask_keep_ratio_min}")
    tr = man_raw[man_raw.split == "train"] if len(man_raw) else man_raw
    raw_counts = {"real": int((tr.label == 0).sum()), "fake": int((tr.label == 1).sum())} if len(tr) else {}
    aug_counts = {str(k): int(v) for k, v in man_aug.kind.value_counts().items()} if len(man_aug) else {}
    sf = seam_fraction(raw_counts, aug_counts)
    if abs(sf["real"] - sf["fake"]) > cfg.seam_balance_max:
        raise GateError(f"seam_fraction lệch: real {sf['real']:.4f}, fake {sf['fake']:.4f} "
                        f"(> {cfg.seam_balance_max})")


# ---- summary ----


def _md_table(df: pd.DataFrame) -> str:
    if df is None or not len(df):
        return "_(không có)_\n"
    df = df.reset_index() if not isinstance(df.index, pd.RangeIndex) else df
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def _counts(df: pd.DataFrame, by: list) -> pd.DataFrame:
    if not len(df):
        return pd.DataFrame()
    return df.groupby(by, dropna=False).size().rename("n").reset_index()


def summary_grid(ff: Path, man_aug: pd.DataFrame, out_path: Path, n: int = GRID_N, tile: int = 224) -> int:
    """Lưới tối đa n cặp [rep (method bất kỳ), seam] cùng (tid, frame), mỗi ô 224 px, 4 cặp/hàng.

    Ảnh báo cáo (không phải dữ liệu) nên ghi trực tiếp bằng cv2, không qua save_img. Trả số cặp."""
    if not len(man_aug):
        return 0
    rep = man_aug[man_aug.kind == "rep"]
    seam = {(t, int(f)): p for t, f, p in zip(*(man_aug[man_aug.kind == "seam"][c] for c in ("tid", "frame_idx", "path")))}
    reps: dict = {}
    for t, f, p, m in zip(rep.tid, rep.frame_idx, rep.path, rep.method):
        if (t, int(f)) in seam:
            reps.setdefault((t, int(f)), []).append((p, m))
    keys = sorted(reps)
    if not keys:
        return 0
    rng = np.random.default_rng(item_seed("grid"))  # Config không có trường seed
    pick = sorted(int(i) for i in rng.choice(len(keys), size=min(n, len(keys)), replace=False))
    pairs = []
    for i in pick:
        k = keys[i]
        p, m = sorted(reps[k])[int(rng.integers(len(reps[k])))]
        cells = []
        for path, txt in ((p, f"rep {m} {k[0]}/{k[1]}"), (seam[k], "seam")):
            img = cv2.imread(str(ff / path))
            img = np.zeros((tile, tile, 3), np.uint8) if img is None else cv2.resize(img, (tile, tile))
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
            cells.append(img)
        pairs.append(np.hstack(cells))
    cols = 4
    blank = np.zeros_like(pairs[0])
    rows = [np.hstack(pairs[r:r + cols] + [blank] * (cols - len(pairs[r:r + cols]))) for r in range(0, len(pairs), cols)]
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), np.vstack(rows)):
        raise IOError(f"Không ghi được {out_path}")
    os.replace(tmp, out_path)
    return len(pairs)


def write_ffpp_summary(ff: Path, man_raw, man_aug, drops, params: dict, near: list, errors: list,
                       n_grid: int, cfg: Config, gate_failed: str | None = None, counts: dict | None = None,
                       val_med: dict | None = None, man_aug_pre=None) -> None:
    L = [f"GATE FAILED: {gate_failed}", ""] if gate_failed else []
    L += ["# Tóm tắt preprocessing FF++", ""]
    if counts:
        L += ["## Số video nguồn theo method (real + fake)", "",
              _md_table(pd.DataFrame([counts]))]
    L += ["## Frame giữ theo split × method", ""]
    if len(man_raw):
        g = man_raw.groupby(["split", "method"]).agg(videos=("video_id", "nunique"), frames=("path", "size"))
        L.append(_md_table(g))
    else:
        L.append(_md_table(None))
    L += ["## Ảnh tăng cường (train)", "", _md_table(_counts(man_aug, ["kind", "method"]))]
    L += ["## Loại bỏ theo level / reason / split", "", _md_table(_counts(drops, ["level", "reason", "split"]))]
    lm = (drops[(drops.level == "video") & drops.reason.isin(["lag", "misaligned", "size_mismatch", "unreadable"])]
          if len(drops) else drops)
    L += ["## Cặp (tid, method) bị loại khỏi rep vì lag / misaligned / size_mismatch / unreadable", "",
          _md_table(_counts(lm, ["method", "reason"]))]
    if len(lm):
        L.append("tid: " + ", ".join(f"{t}/{m}/{r}" for t, m, r in zip(lm.tid, lm.method, lm.reason)) + "\n")
    L += ["## Ngưỡng (ffpp/params.json, chỉ từ val)", ""]
    L.append(_md_table(pd.DataFrame([{k: params[k] for k in ("tau", "misaligned_thr", "seam_bg_thr", "min_mask_frac",
                                                               "min_mask_frac_rule_met", "n_val_targets")}])))
    if val_med:
        L += ["Median ΔE nền trên val (median qua các target val): cặp real↔fake theo method và real↔reenc "
              "(reenc là mốc nhiễu nén của seam):", "",
              _md_table(pd.DataFrame([{**{f"pair_{m}": v for m, v in val_med["pair"].items()},
                                       "pair_all": val_med["pair_all"], "reenc": val_med["reenc"]}]))]
    fb = pd.DataFrame(params.get("fallback", {})).T
    fb.index.name = "min_mask_frac"
    L += ["Tỉ lệ fallback (frame không bốc được mask) theo method:", "", _md_table(fb if len(fb) else None)]
    tr = man_raw[man_raw.split == "train"] if len(man_raw) else man_raw
    raw_c = {"real": int((tr.label == 0).sum()), "fake": int((tr.label == 1).sum())} if len(tr) else {}

    def _sf(m):
        return seam_fraction(raw_c, {str(k): int(v) for k, v in m.kind.value_counts().items()} if len(m) else {})
    pre = man_aug if man_aug_pre is None else man_aug_pre
    sf0, sf = _sf(pre), _sf(man_aug)
    nb = {k: int((pre.kind == k).sum() - (man_aug.kind == k).sum()) if len(pre) else 0 for k in ("seam", "rep")}
    L += ["## seam_fraction (tỉ lệ ảnh có đường ghép)", "",
          f"trước cân bằng: real {sf0['real']:.4f}; fake {sf0['fake']:.4f}; chênh {abs(sf0['real'] - sf0['fake']):.4f}",
          "",
          f"sau cân bằng: real: {sf['real']:.4f}; fake: {sf['fake']:.4f}; chênh {abs(sf['real'] - sf['fake']):.4f} "
          f"(ngưỡng {cfg.seam_balance_max})", "",
          f"bỏ vì balance: {nb['seam']} seam, {nb['rep']} rep", ""]
    vp: dict = {}
    for ka, kb, h in near:
        k = (ka.split("/")[0], kb.split("/")[0])
        vp[k] = min(h, vp.get(k, 99))
    L += [f"## Cặp pHash gần nhau train–test (crop real, Hamming ≤ {cfg.phash_max_hamming}; chỉ báo cáo)", "",
          f"{len(near)} cặp frame, {len(vp)} cặp video.", ""]
    L.append(_md_table(pd.DataFrame([{"train_video": a, "test_video": b, "min_hamming": h}
                                     for (a, b), h in sorted(vp.items())])))
    L += ["## Target lỗi", "", (", ".join(sorted(errors)) if errors else "_(không có)_"), ""]
    L += [f"## Lưới xem tay ({n_grid} cặp rep | seam)", "", "![summary_grid](summary_grid.png)", ""]
    _write_text(ff / "summary.md", "\n".join(L))


# ---- FF++ ----


def val_medians(paths: list) -> dict:
    """Median (qua target val) của median nền cặp theo method, của mọi cặp, và của reenc. Dùng cho summary."""
    stats = [load_valstats(p, regions=False) for p in paths]
    by: dict = {}
    for st in stats:
        for m, v in st["pair_medians"].items():
            by.setdefault(m, []).append(v)
    return {"pair": {m: _median_finite(v) for m, v in sorted(by.items())},
            "pair_all": _median_finite([v for vs in by.values() for v in vs]),
            "reenc": _median_finite([st["reenc_median"] for st in stats])}


def run_ffpp(cfg: Config, models: _Models, reencoder, limit: int | None, workers: int, retry_failed: bool,
             progress: bool = True) -> list:
    """Toàn bộ FF++: val → params → test → train → gộp → chốt kiểm → summary. Trả list tid lỗi."""
    ff = _ffpp_dir(cfg)
    vids = ffpp_videos(cfg)
    counts = video_counts(vids)
    print("[ffpp] số video theo method: " + ", ".join(f"{m}={n}" for m, n in counts.items()), file=sys.stderr)
    targets = ffpp_targets(vids)
    if limit is not None:
        targets = {s: ts[:limit] for s, ts in targets.items()}
    errors: list = []

    errors += _run_units(_target_units(cfg, targets["val"], None, reencoder), workers, models, cfg, retry_failed,
                         "ffpp val", progress)
    vs_paths = [_valstats_path(cfg, t.tid) for t in targets["val"]
                if _is_done(_target_files(cfg, t)["done"], _stamp(cfg)) and _valstats_path(cfg, t.tid).exists()]
    if not vs_paths:
        raise GateError("không có thống kê val nào (target val lỗi hoặc không giữ được frame) → không tính được params")
    params = build_params(vs_paths, cfg)  # streaming, không nạp mọi regions vào RAM
    pp = ff / "params.json"
    _write_text(pp, json.dumps(params, ensure_ascii=False, indent=2))

    errors += _run_units(_target_units(cfg, targets["test"], None, reencoder), workers, models, cfg, retry_failed,
                         "ffpp test", progress)
    errors += _run_units(_target_units(cfg, targets["train"], params, reencoder), workers, models, cfg,
                         retry_failed, "ffpp train", progress)

    # gộp _state → manifest (chỉ target có .done khớp config/params hiện tại)
    done = [t for s in SPLITS for t in targets[s]
            if _is_done(_target_files(cfg, t)["done"], _stamp(cfg, params if s == "train" else None))]
    man_raw = _concat_parquets([_target_files(cfg, t)["raw"] for t in done], RAW_COLS)
    man_aug = _concat_parquets([_target_files(cfg, t)["aug"] for t in done if t.split == "train"], AUG_COLS)
    drops = _concat_parquets([_target_files(cfg, t)["drops"] for t in done], DROP_COLS)
    man_aug_pre = man_aug
    man_aug, bdrops = balance_aug(man_raw, man_aug)  # drops balance chỉ sinh ở đây, không lưu vào _state
    if bdrops:
        drops = pd.concat([drops, pd.DataFrame(bdrops, columns=DROP_COLS)], ignore_index=True)
    _write_parquet(ff / "manifest_raw.parquet", man_raw, RAW_COLS)
    _write_parquet(ff / "manifest_aug.parquet", man_aug, AUG_COLS)
    _write_parquet(ff / "drops.parquet", drops, DROP_COLS)

    srcs = [v.path for s in SPLITS for t in targets[s] for v in ([t.real] if t.real else []) + list(t.fakes.values())]
    hashes = video_sha256s(srcs, ff / "_state" / "sha256.json")
    gate = None
    try:
        final_checks(man_raw, man_aug, cfg, hashes)
    except GateError as e:
        gate = e  # vẫn ghi summary (dòng đầu "GATE FAILED") rồi ném tiếp

    near = near_duplicates(_real_phashes(ff, man_raw, "train"), _real_phashes(ff, man_raw, "test"),
                           cfg.phash_max_hamming) if len(man_raw) else []
    n_grid = summary_grid(ff, man_aug, ff / "summary_grid.png")
    write_ffpp_summary(ff, man_raw, man_aug, drops, params, near, errors, n_grid, cfg,
                       gate_failed=None if gate is None else str(gate), counts=counts,
                       val_med=val_medians(vs_paths), man_aug_pre=man_aug_pre)
    if gate is not None:
        raise gate
    return errors


# ---- Celeb-DF ----


def parse_celebdf_list(path: Path, root: Path) -> list[Video]:
    """Đọc List_of_testing_videos.txt: mỗi dòng "<nhãn> <đường_dẫn_tương_đối>".

    Nhãn theo thư mục (`*-real` → real/0, `Celeb-synthesis` → fake/1). Nhãn file khớp hết hoặc đảo hết → nhận
    (quy ước nhãn file chưa kiểm chứng); lẫn lộn hoặc sai format → ValueError."""
    vids, agree = [], []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or parts[0] not in ("0", "1"):
            raise ValueError(f"{path}:{ln}: dòng không đúng dạng '<0|1> <đường_dẫn>': {line!r}")
        rel = parts[1].replace("\\", "/")
        top = rel.split("/", 1)[0]
        if top.endswith("-real"):
            folder = 0
        elif top == "Celeb-synthesis":
            folder = 1
        else:
            raise ValueError(f"{path}:{ln}: thư mục lạ {top!r} (cần *-real hoặc Celeb-synthesis)")
        agree.append(int(parts[0]) == folder)
        vid = rel.rsplit(".", 1)[0].replace("/", "__")
        vids.append(Video(vid, vid, "test", "real" if folder == 0 else "fake", Path(root) / rel))
    if not vids:
        raise ValueError(f"{path}: danh sách rỗng")
    if any(agree) and not all(agree):
        raise ValueError(f"{path}: nhãn trong file lẫn lộn so với nhãn theo thư mục "
                         f"({sum(agree)} khớp, {len(agree) - sum(agree)} ngược)")
    ids = [v.video_id for v in vids]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: video_id lặp")
    return vids


def run_celebdf(cfg: Config, det=None, *, limit: int | None, workers: int, retry_failed: bool,
                models: _Models | None = None, progress: bool = True) -> list:
    """Celeb-DF (chỉ đánh giá): raw cho từng video, không đọc/ghi params. Trả list video_id lỗi."""
    pp = _ffpp_dir(cfg) / "params.json"
    if not pp.exists():
        raise GateError(f"Celeb-DF chỉ chạy sau FF++: chưa có {pp} (params.json)")
    params_sha = _sha256_file(pp)
    root = Path(cfg.celebdf_root)
    vids = parse_celebdf_list(root / CELEB_LIST, root)
    if limit is not None:
        vids = vids[:limit]
    models = models or _Models(cfg, det, None)
    cd = _celeb_dir(cfg)
    errs = cd / "_state" / "errors"
    stamp = _stamp(cfg)
    units = [_Unit(v.video_id, "celebdf", (v, cfg), _celeb_files(cfg, v)["done"], errs / f"{v.video_id}.json", False,
                   stamp, 1) for v in vids]
    errors = _run_units(units, workers, models, cfg, retry_failed, "celebdf", progress)
    done = [v for v in vids if _is_done(_celeb_files(cfg, v)["done"], stamp)]
    man = _concat_parquets([_celeb_files(cfg, v)["raw"] for v in done], CELEB_COLS)
    drops = _concat_parquets([_celeb_files(cfg, v)["drops"] for v in done], DROP_COLS)
    _write_parquet(cd / "manifest.parquet", man, CELEB_COLS)
    _write_parquet(cd / "drops.parquet", drops, DROP_COLS)
    L = ["# Tóm tắt preprocessing Celeb-DF (chỉ đánh giá)", "",
         f"SHA-256 của ffpp/params.json lúc chạy: `{params_sha}`", "",
         f"Video trong danh sách (sau --limit): {len(vids)}; xong: {len(done)}; lỗi: {len(errors)}", ""]
    L += ["## Frame giữ theo source_dir × label", ""]
    L.append(_md_table(man.groupby(["source_dir", "label"]).agg(videos=("video_id", "nunique"),
                                                                frames=("path", "size")) if len(man) else None))
    L += ["## Loại bỏ theo level / reason / method", "", _md_table(_counts(drops, ["level", "reason", "method"]))]
    L += ["## Video lỗi", "", (", ".join(sorted(errors)) if errors else "_(không có)_"), ""]
    _write_text(cd / "summary.md", "\n".join(L))
    return errors


# ---- CLI ----


def main(argv=None, *, det=None, parser=None, reencoder=reencode_x264) -> int:
    """0 = ổn; 1 = có target lỗi hoặc worker crash (chốt kiểm vẫn chạy khi chỉ có target lỗi); 2 = GateError."""
    ap = argparse.ArgumentParser(description="Tiền xử lý FF++ (và Celeb-DF) thành crop mặt JPEG kích thước gốc.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="K target đầu mỗi split (Celeb-DF: K video đầu)")
    ap.add_argument("--workers", type=int, default=1, help="số process (mỗi process tự nạp detector/parser)")
    ap.add_argument("--retry-failed", action="store_true", help="chạy lại target đã lỗi ở lần trước")
    ap.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình")
    ap.add_argument("--show-warnings", action="store_true", help="hiện cảnh báo của thư viện (mặc định tắt)")
    a = ap.parse_args(argv)
    if not a.show_warnings:
        _silence_warnings()
        # worker (spawn) không kế thừa filter của tiến trình cha, nhưng kế thừa biến môi trường: PYTHONWARNINGS
        # áp từ lúc interpreter của worker khởi động, nên cả cảnh báo lúc import thư viện cũng bị tắt.
        os.environ["PYTHONWARNINGS"] = "ignore"
    if a.workers < 1:
        raise ValueError("--workers phải ≥ 1")
    if a.workers > 1 and (det is not None or parser is not None):
        raise ValueError("--workers > 1 chỉ dùng với detector/parser mặc định; det/parser tiêm vào thì workers = 1")
    cfg = load_config(a.config)
    models = _Models(cfg, det, parser)
    try:
        errors = run_ffpp(cfg, models, reencoder, a.limit, a.workers, a.retry_failed,
                          not a.no_progress)
        if cfg.celebdf_root is not None:
            errors += run_celebdf(cfg, limit=a.limit, workers=a.workers, retry_failed=a.retry_failed, models=models,
                                  progress=not a.no_progress)
    except GateError as e:
        print(f"[GATE] {e}", file=sys.stderr)
        return 2
    except WorkerCrash as e:
        print(f"[crash] {e}", file=sys.stderr)  # đơn vị chưa xong không có .done → lần sau tự dọn và chạy lại
        return 1
    if errors:
        print(f"[xong, có lỗi] {len(errors)} đơn vị lỗi: {sorted(errors)[:20]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
