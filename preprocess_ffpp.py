"""Tiền xử lý FF++ (và Celeb-DF) thành một script duy nhất.

Trạng thái: chưa chạy thử trên FF++/GPU.

Task 1: khung script, cấu hình (Config/load_config), split chính thức, item_seed.
Nguồn tham khảo: compsynth_ff/config.py, pairs.py, composite.py (commit 7b8df72).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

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
    save_size: int = 224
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
    seam_tries: int = 4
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
    d = root / REAL_DIR
    if d.is_dir():
        for p in sorted(d.glob("*.mp4")):
            if p.stem not in splits:
                raise ValueError(f"video_id {p.stem} không có trong split ({p})")
            vids.append(Video(p.stem, p.stem, splits[p.stem], "real", p))
    for m in cfg.methods:
        d = root / METHOD_DIRS[m]
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.mp4")):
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
