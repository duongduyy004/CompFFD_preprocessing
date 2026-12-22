"""Thư viện chung cho 3 script tiền xử lý: `ffpp_raw.py`, `ffpp_rep.py`, `celebdf.py`.

Gồm: cấu hình, danh sách video và split, đọc video, detect và chọn frame, crop SBI, lưu ảnh, adapter GPU
(RetinaFace, BiSeNet), nhánh raw cho một video, bộ chạy đơn vị song song (chạy tiếp khi bị ngắt), chốt
"không tái sử dụng" cho từng stage, tiện ích manifest/summary.

Mọi hàm quyết định nội dung đầu ra chép nguyên văn từ `preprocess_ffpp.py` (tag `preprocessing_v2_monolith`);
khung stage/worker lấy từ tag `preprocessing_v3`. Trạng thái: chưa chạy thử trên GPU.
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
import shutil
import subprocess
import sys
import threading
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Protocol, Sequence

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

METHOD_DIRS = {"DF": "Deepfakes", "F2F": "Face2Face", "FS": "FaceSwap", "NT": "NeuralTextures", "FSh": "FaceShifter"}
REAL_DIR = "original"
SPLITS = ("train", "val", "test")
HERE = Path(__file__).resolve().parent
PIPELINE = "v2-split"  # đánh dấu đầu ra do 3 script này sinh (xem stage_begin)


class GateError(RuntimeError):
    """Một chốt kiểm (gate) của pipeline không đạt."""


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


_PATH_FIELDS = ("data_root", "out_root", "splits_dir")
_OPT_PATH_FIELDS = ("celebdf_root",)

# Trường Config quyết định nội dung đầu ra của từng stage (vào stamp). Trường khác đổi không làm stage chạy lại.
RAW_FIELDS = ("methods", "n_candidates", "n_keep", "min_keep", "min_face_px", "max_yaw_deg", "second_face_ratio",
              "crop_margin_w", "crop_margin_h", "jpeg_quality")
CELEB_FIELDS = ("n_candidates", "n_keep", "crop_margin_w", "crop_margin_h", "jpeg_quality")
REP_FIELDS = ("methods", "jpeg_quality", "de_blur_sigma", "bg_dilate_frac", "region_lost_max", "nose_min_frac",
              "boundary_c", "geo_iou_min", "tau_percentile", "bg_factor", "min_mask_frac_grid", "fallback_max",
              "k_choices", "p_full_face", "max_tries", "erode_p", "erode_k", "blur1_k", "blur2_k", "blur2_sigma", "blend_r",
              "mask_tries", "lag_shifts", "lag_margin", "lag_frac", "ctx_scale", "eye_dist_ref")


REMOVED_KEYS = {
    "celebdf_dirname": "celebdf.py luôn ghi đủ 518 video vào <out_root>/celebdf/",
    "region_frac_grid": "chỉ có ở tag preprocessing_v3",
    "min_region_px_frac": "chỉ có ở tag preprocessing_v3",
    "eval_frames_per_tid": "không còn sinh rep val/test",
    "eval_min_r": "không còn sinh rep val/test",
}


def load_config(path: Path) -> Config:
    """Đọc YAML thành Config. Khóa lạ -> ValueError; Path từ chuỗi; list -> tuple."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config phải là mapping YAML: {path}")
    names = {f.name for f in dataclasses.fields(Config)}
    unknown = sorted(set(raw) - names)
    if unknown:
        gone = [k for k in unknown if k in REMOVED_KEYS]
        hint = "; ".join(f"{k}: {REMOVED_KEYS[k]}" for k in gone)
        raise ValueError(f"Khóa lạ trong config: {unknown}" + (f". Đã bỏ, hãy xóa khỏi config: {hint}" if gone else ""))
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


def config_json(cfg: Config) -> dict:
    """Mọi trường Config dạng JSON (Path → str, tuple → list)."""
    out = {}
    for f in dataclasses.fields(Config):
        v = getattr(cfg, f.name)
        out[f.name] = str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v
    return out


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def fields_sha256(cfg: Config, fields: Sequence[str]) -> str:
    cj = config_json(cfg)
    return _sha_json({k: cj[k] for k in fields})


def item_seed(*parts) -> int:
    """Seed ổn định từ SHA-1 của '|'.join(parts), lấy 8 hex đầu."""
    return int(hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:8], 16)


# ---------------- Video và split ----------------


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
    """Liệt kê video FF++ (real + fake). Fake a_b lấy split của a; b phải cùng split.
    Thư mục real hoặc bất kỳ method nào trong cfg.methods thiếu/rỗng → GateError."""
    splits = load_splits(cfg.splits_dir)
    root = Path(cfg.data_root)
    vids: list[Video] = []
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


# ---------------- Đọc video ----------------
# Đọc tuần tự, không seek: seek H.264 bằng OpenCV có thể trả sai frame.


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


# ---------------- Lưu ảnh ----------------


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
# Mọi import nặng nằm trong __init__/method để `import common` chạy được khi không có torch.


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
    """Tắt mọi cảnh báo Python trong tiến trình hiện tại (cảnh báo còn lại đều đến từ thư viện)."""
    warnings.simplefilter("ignore")


@contextlib.contextmanager
def _quiet_model_load():
    """Tắt mọi cảnh báo trong lúc nạp model (deprecation của torchvision / torch.hub...)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


RETINAFACE_VERSION = "0.0.7"


def check_retinaface_version(ver: str | None) -> None:
    """v2 sinh bằng retinaface-pytorch 0.0.7 (hộp và landmark số nguyên). 0.0.8 trả số thực, làm lệch 98.7% crop."""
    if ver != RETINAFACE_VERSION:
        raise GateError(f"cần retinaface-pytorch=={RETINAFACE_VERSION} (bản đã sinh dữ liệu v2), đang cài: {ver}. "
                        f"Chạy: python -m pip install --no-deps retinaface-pytorch=={RETINAFACE_VERSION}")


def _installed(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


class RetinaFaceSBI:
    """RetinaFace đúng như SelfBlendedImages (package `retinaface-pytorch`), KHÔNG dùng facexlib.

    `get_model("resnet50_2020-07-20", max_size=2048, device=device)`.
    Thứ tự 5 landmark (mắt trái, mắt phải, mũi, mép trái, mép phải) CHƯA KIỂM CHỨNG: kiểm ở smoke.
    Thư viện dự đoán từng ảnh một nên `detect_batch` lặp từng ảnh (hành vi batch chưa kiểm chứng).
    """

    def __init__(self, device: str = "cuda"):
        check_retinaface_version(_installed("retinaface-pytorch"))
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


# Nhãn CelebAMask-HQ 19 lớp (BiSeNet facexlib):
# 0 nền, 1 skin, 2 l_brow, 3 r_brow, 4 l_eye, 5 r_eye, 6 eye_g, 7 l_ear, 8 r_ear, 9 ear_r, 10 nose,
# 11 mouth, 12 u_lip, 13 l_lip, 14 neck, 15 neck_l, 16 cloth, 17 hair, 18 hat.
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


RAW_COLS = ["path", "split", "label", "method", "tid", "video_id", "frame_idx", "crop_x0", "crop_y0", "crop_x1",
            "crop_y1", "src_w", "src_h", "det_score", "face_px", "yaw", "eye_dist", "w", "h", "jpeg_q"]
DROP_COLS = ["level", "split", "method", "tid", "video_id", "frame_idx", "kind", "reason"]
CELEB_COLS = ["path", "label", "source_dir", "video_id", "frame_idx", "crop_x0", "crop_y0", "crop_x1", "crop_y1",
              "src_w", "src_h", "det_score", "face_px", "yaw", "w", "h", "jpeg_q"]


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
            # float64 như lúc v2 sinh rep: ffpp_rep.py đọc lại số này, float32 sẽ làm lệch mask ở chữ số cuối
            row["eye_dist"] = float(np.linalg.norm(np.asarray(main.kps[1], float) - np.asarray(main.kps[0], float)))
        rows.append(row)
        kept[f] = main
    return RawResult(rows, drops, list(keep), kept)


# ---------------- File, parquet, hash ----------------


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


def _write_json(path: Path, obj) -> None:
    _write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True))


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _concat_parquets(paths, cols: list) -> pd.DataFrame:
    dfs = [pd.read_parquet(p) for p in paths if Path(p).exists()]
    dfs = [d for d in dfs if len(d)]
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=cols)


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def video_sha256s(paths, cache_path: Path, workers: int = 4) -> dict[str, str]:
    """path → SHA-256 (đọc theo khối, `workers` luồng). Cache trong `cache_path`, khóa "path|size|mtime_ns"."""
    cache_path = Path(cache_path)
    cache = _read_json(cache_path) or {}
    keys = {}
    for p in paths:
        p = Path(p)
        if p.exists():
            st = p.stat()
            keys[str(p)] = (p, f"{p}|{st.st_size}|{st.st_mtime_ns}")
    todo = [(p, k) for p, k in keys.values() if k not in cache]
    with ThreadPoolExecutor(max(1, workers)) as ex:
        for k, h in zip([k for _, k in todo], ex.map(lambda pk: _sha256_file(pk[0]), todo)):
            cache[k] = h
    _write_text(cache_path, json.dumps(cache, indent=0, sort_keys=True))
    return {s: cache[k] for s, (_, k) in keys.items()}


def phash64(img: np.ndarray) -> np.uint64:
    """pHash 64 bit: xám, resize 32×32 INTER_AREA, DCT, khối 8×8 góc trên trái, bit = hệ số > median."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8].ravel()
    bits = (d > np.median(d)).astype(np.uint8)
    return np.uint64(int(np.packbits(bits).view(">u8")[0]))


def phash_files(root: Path, keyed_paths: dict, workers: int = 8) -> dict:
    """key → pHash của ảnh root/path (đọc song song bằng luồng; ảnh không đọc được bị bỏ)."""
    def one(p):
        img = cv2.imread(str(Path(root) / p))
        return None if img is None else phash64(img)
    keys = list(keyed_paths)
    with ThreadPoolExecutor(max(1, workers)) as ex:
        hs = list(ex.map(one, [keyed_paths[k] for k in keys]))
    return {k: h for k, h in zip(keys, hs) if h is not None}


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


def _versions() -> dict:
    return {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            **{p: _installed(p) for p in ("torch", "torchvision", "facexlib", "retinaface-pytorch")}}

def _git(*args) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None


def _git_commit() -> str | None:
    r = _git("rev-parse", "HEAD")
    return (r.stdout.strip() or None) if r is not None and r.returncode == 0 else None


def _git_dirty() -> bool | None:
    """True nếu thư mục script có thay đổi chưa commit; None nếu không có git."""
    r = _git("status", "--porcelain")
    return bool(r.stdout.strip()) if r is not None and r.returncode == 0 else None


def code_sha256(*files: str | Path) -> str:
    """SHA-256 nội dung mã nguồn (chuẩn hóa xuống dòng): đổi code là đổi stamp, kết quả cũ không được dùng tiếp."""
    h = hashlib.sha256()
    for f in sorted(str(x) for x in files):
        p = Path(f) if Path(f).is_absolute() else HERE / f
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def provenance() -> dict:
    return {"versions": _versions(), "git_commit": _git_commit(), "git_dirty": _git_dirty()}


# ---------------- Markdown ----------------


def _md_table(df: pd.DataFrame | None) -> str:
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


# ---------------- Stage: không tái sử dụng kết quả cũ ----------------


def refuse_foreign_root(cfg: Config) -> None:
    """Không bao giờ chạm vào out_root do script cũ `preprocess_ffpp.py` sinh ra (dữ liệu v2 chính)."""
    root = Path(cfg.out_root)
    for d in (root / "ffpp/_state_raw", root / "ffpp/_state_rep", root / "celebdf/_state"):
        rec = _read_json(d / "run.json")
        if d.exists() and any(d.iterdir()) and (not isinstance(rec, dict) or rec.get("pipeline") != PIPELINE):
            raise GateError(f"{d} không phải của pipeline này: không ghi, không xóa (kể cả --fresh). Đổi out_root.")
    old = root / "ffpp" / "_state"
    if old.exists():
        raise GateError(f"{cfg.out_root} là dữ liệu do preprocess_ffpp.py (v2) sinh ra ({old}): không ghi, không xóa "
                        "(kể cả --fresh). Đổi out_root sang thư mục mới.")


def stage_begin(state_dir: Path, stamp: dict, outputs: Sequence[Path], fresh: bool) -> None:
    """Mở một stage. Quy tắc "không tái sử dụng":

    - Có đầu ra hoặc state mà không có run.json của chính pipeline này → GateError, KỂ CẢ `fresh`: dữ liệu không rõ
      nguồn gốc (v2 cũ, v3) không bao giờ bị script xóa.
    - `fresh`: xóa mọi đầu ra của stage (`outputs` và `state_dir`) rồi chạy từ đầu.
    - run.json có stamp KHÁC (config, code hoặc đầu vào đã đổi) → GateError: không trộn kết quả cũ.
    - Cùng stamp → chạy tiếp lần chạy bị ngắt (đơn vị đã `.done` được giữ, đơn vị dở bị dọn và chạy lại).
    """
    state_dir = Path(state_dir)
    run = state_dir / "run.json"
    stamp = {**stamp, "pipeline": PIPELINE}
    rec = _read_json(run)
    stale = [str(p) for p in outputs if Path(p).exists()]
    if state_dir.exists() and any(state_dir.iterdir()):
        stale.append(str(state_dir))
    if stale and (not isinstance(rec, dict) or rec.get("pipeline") != PIPELINE):
        raise GateError(f"đã có đầu ra không phải của pipeline này ({stale[:3]}). Script không xóa dữ liệu đó: "
                        "đổi out_root, hoặc tự xóa bằng tay nếu chắc chắn.")
    if fresh:
        # Đánh dấu TRƯỚC khi xóa: bị ngắt giữa chừng thì lần sau (không --fresh) bị từ chối thay vì coi các .done cũ
        # là đã xong trong khi ảnh đã mất. run.json là thứ cuối cùng bị thay.
        _write_json(run, {"pipeline": PIPELINE, "fresh_dang_do": True})
        for p in [*outputs, *(q for q in state_dir.iterdir() if q != run)]:
            p = Path(p)
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        rec = None
    if rec is not None and rec != stamp:
        diff = sorted(k for k in set(rec) | set(stamp) if rec.get(k) != stamp.get(k))
        raise GateError(f"{state_dir} chứa kết quả của lần chạy khác (lệch: {diff}). Không tái sử dụng: "
                        "chạy lại với --fresh (xóa kết quả cũ của stage này) hoặc đổi out_root.")
    if rec is None:
        _write_json(run, stamp)


def stage_finish(state_dir: Path, info: dict) -> None:
    """Ghi `complete.json` (stage sau đọc để biết stage này đã xong và có lỗi không)."""
    _write_json(Path(state_dir) / "complete.json", info)


# ---------------- Bộ chạy đơn vị ----------------
# Đơn vị = một việc độc lập (một video / một target). Thứ tự ghi: đầu ra → state parquet → `.done` (cuối cùng).
# Lỗi một đơn vị: dọn phần dở, ghi errors/<key>.json, chạy tiếp đơn vị khác. GateError dừng cả stage.


class Unit(NamedTuple):
    key: str
    func: Callable  # hàm cấp module: func(*args, models) -> None; phải tự ghi `done` sau cùng
    args: tuple  # phải pickle được khi workers > 1
    clean: Callable  # hàm cấp module: clean(*args) xóa mọi đầu ra dở của đơn vị
    done: Path
    err: Path
    stamp: dict


def unit_done(done: Path, stamp: dict) -> bool:
    rec = _read_json(done)
    return isinstance(rec, dict) and all(rec.get(k) == v for k, v in stamp.items())


def write_done(done: Path, stamp: dict) -> None:
    _write_text(done, json.dumps(stamp, sort_keys=True))


class WorkerCrash(RuntimeError):
    """Worker chết (BrokenProcessPool): các đơn vị chưa xong KHÔNG bị ghi lỗi, để chạy lại ở lần sau."""


class Models:
    """Detector/parser: dùng bản được tiêm (test), nếu không thì tạo muộn khi cần."""

    def __init__(self, device: str = "cuda", *, need_det: bool = False, need_parser: bool = False,
                 det=None, parser=None):
        self.device, self.need_det, self.need_parser = device, need_det, need_parser
        self._det, self._parser = det, parser
        self.injected = det is not None or parser is not None

    @property
    def det(self):
        if self._det is None:
            self._det = RetinaFaceSBI(self.device)
        return self._det

    @property
    def parser(self):
        if self._parser is None:
            self._parser = BiSeNetParser(self.device)
        return self._parser

    def spec(self) -> tuple:
        return (self.device, self.need_det, self.need_parser)

    def preflight(self, workers: int = 1) -> None:
        """Kiểm phiên bản, GPU và nạp thử model TRƯỚC khi stage xóa hoặc ghi bất cứ thứ gì. Lỗi → GateError.

        workers = 1: nạp luôn model sẽ dùng. workers > 1: dựng trên CPU để tải trọng số vào cache một lần (tránh
        các worker cùng tải một file), rồi bỏ; process cha không giữ model trên GPU."""
        det, parser = self.need_det and self._det is None, self.need_parser and self._parser is None
        if det:
            check_retinaface_version(_installed("retinaface-pytorch"))
        try:
            if (det or parser) and str(self.device).startswith("cuda"):
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("torch không thấy GPU (torch.cuda.is_available() = False)")
            if workers <= 1:
                _ = det and self.det, parser and self.parser
            else:
                _ = det and RetinaFaceSBI("cpu"), parser and BiSeNetParser("cpu")
        except GateError:
            raise
        except Exception as e:  # noqa: BLE001
            raise GateError(f"không nạp được model ({type(e).__name__}: {e}); chưa xóa hay ghi gì") from e


def _exec_unit(func, args, clean, models) -> dict | None:
    try:
        func(*args, models)
        return None
    except GateError:
        raise
    except Exception as e:  # noqa: BLE001 — lỗi một đơn vị không dừng cả lượt chạy
        tb = traceback.format_exc()
        try:
            clean(*args)
        except Exception:  # noqa: BLE001
            pass
        return {"type": type(e).__name__, "message": str(e), "traceback": tb}


_WORKER: dict = {}


def _set_threads(n: int) -> None:
    """Giới hạn luồng OpenCV/torch của một process (tránh N worker × mọi lõi tranh nhau)."""
    cv2.setNumThreads(max(1, n))
    try:
        import torch
        torch.set_num_threads(max(1, n))
    except ImportError:
        pass


def _worker_init(spec: tuple, threads: int, show_warnings: bool) -> None:
    if not show_warnings:
        _silence_warnings()
    _set_threads(threads)
    device, need_det, need_parser = spec
    m = Models(device, need_det=need_det, need_parser=need_parser)
    if need_det:
        m.det  # noqa: B018 — nạp model một lần lúc khởi động worker
    if need_parser:
        m.parser  # noqa: B018
    _WORKER["models"] = m


def _worker_exec(func, args, clean) -> dict | None:
    return _exec_unit(func, args, clean, _WORKER["models"])


def _collect(futs: dict, finish) -> None:
    """Thu kết quả các future. BrokenProcessPool → hủy các future còn lại rồi ném WorkerCrash."""
    for fut in as_completed(futs):
        try:
            res = fut.result()
        except BrokenProcessPool as e:
            for f in futs:
                f.cancel()
            raise WorkerCrash("worker crash (BrokenProcessPool) — chạy lại; cân nhắc giảm --workers") from e
        finish(futs[fut], res)


def run_units(units: list, workers: int, models: Models, retry_failed: bool, label: str,
              progress: bool = True, show_warnings: bool = False) -> list:
    """Chạy các đơn vị chưa `.done`. Trả list key bị lỗi (lỗi mới + lỗi cũ bị bỏ qua khi không --retry-failed)."""
    errored, todo = [], []
    n_done = 0
    for u in units:
        if unit_done(u.done, u.stamp):
            n_done += 1
            continue
        if u.err.exists() and not retry_failed:
            errored.append(u.key)
            continue
        u.clean(*u.args)  # thiếu .done → xóa phần dở rồi chạy lại
        u.err.unlink(missing_ok=True)
        todo.append(u)
    extra = (f", bỏ qua {n_done} đã xong" if n_done else "") + (f", {len(errored)} lỗi cũ" if errored else "")
    counts = {"ok": 0, "lỗi": 0}
    with tqdm(total=len(todo), desc=f"{label}{extra}", unit="đv", file=sys.stderr,
              disable=True if not progress else None, dynamic_ncols=True) as bar:
        def finish(u: Unit, res: dict | None) -> None:
            counts["ok" if res is None else "lỗi"] += 1
            bar.set_postfix(counts, refresh=False)
            bar.update(1)
            if res is None:
                return
            _write_text(u.err, json.dumps(res, ensure_ascii=False, indent=1))
            errored.append(u.key)
            tqdm.write(f"[lỗi] {label} {u.key}: {res['type']}: {res['message']}", file=sys.stderr)

        if workers <= 1 or len(todo) <= 1:
            if todo:
                models.preflight()  # ngoài _exec_unit: lỗi nạp model không bị ghi thành lỗi của từng đơn vị
            for u in todo:
                finish(u, _exec_unit(u.func, u.args, u.clean, models))
        else:
            if models.injected:
                raise ValueError("--workers > 1 chỉ dùng với detector/parser mặc định (mỗi worker tự nạp model)")
            threads = max(1, (os.cpu_count() or 1) // workers)
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_worker_init,
                                     initargs=(models.spec(), threads, show_warnings)) as ex:
                futs = {ex.submit(_worker_exec, u.func, u.args, u.clean): u for u in todo}
                try:
                    _collect(futs, finish)
                except (GateError, WorkerCrash):
                    ex.shutdown(wait=True, cancel_futures=True)
                    raise
    return errored


def safe_key(key: str) -> str:
    return key.replace("/", "__").replace("\\", "__")


# ---------------- CLI chung ----------------


def common_args(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="chỉ K target đầu mỗi split (Celeb-DF: K video)")
    ap.add_argument("--workers", type=int, default=1, help="số process (mỗi process tự nạp model lên GPU)")
    ap.add_argument("--fresh", action="store_true",
                    help="xóa mọi đầu ra cũ của stage này rồi chạy từ đầu (bắt buộc khi config/code/đầu vào đã đổi)")
    ap.add_argument("--retry-failed", action="store_true", help="chạy lại đơn vị đã lỗi ở lần trước")
    ap.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình")
    ap.add_argument("--show-warnings", action="store_true", help="hiện cảnh báo của thư viện (mặc định tắt)")
    return ap


def cli_setup(a) -> Config:
    if not a.show_warnings:
        _silence_warnings()
        os.environ["PYTHONWARNINGS"] = "ignore"  # worker (spawn) kế thừa biến môi trường
    if a.workers < 1:
        raise ValueError("--workers phải ≥ 1")
    return load_config(a.config)


def cli_run(fn) -> int:
    """Gọi fn() → list lỗi. Mã thoát: 0 ổn; 1 có đơn vị lỗi hoặc worker crash; 2 GateError."""
    try:
        errors = fn()
    except GateError as e:
        print(f"[GATE] {e}", file=sys.stderr)
        return 2
    except WorkerCrash as e:
        print(f"[crash] {e}", file=sys.stderr)
        return 1
    if errors:
        print(f"[xong, có lỗi] {len(errors)} đơn vị lỗi: {sorted(errors)[:20]}", file=sys.stderr)
        return 1
    return 0


def check_workers_injected(workers: int, *injected) -> None:
    if workers > 1 and any(x is not None for x in injected):
        raise ValueError("--workers > 1 chỉ dùng với detector/parser mặc định; det/parser tiêm vào thì workers = 1")


def start_bg(fn, *args) -> tuple[threading.Thread, dict]:
    """Chạy fn(*args) ở luồng nền (vd băm SHA-256 video trong lúc GPU làm việc). Kết quả/lỗi trong dict."""
    box: dict = {}

    def run():
        try:
            box["result"] = fn(*args)
        except BaseException as e:  # noqa: BLE001
            box["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def join_bg(t: threading.Thread, box: dict):
    t.join()
    if "error" in box:
        raise box["error"]
    return box["result"]
