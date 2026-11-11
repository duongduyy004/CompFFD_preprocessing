"""Cấu hình pipeline (đọc từ YAML) và hash theo từng stage.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

METHOD_DIRS = {"DF": "Deepfakes", "F2F": "Face2Face", "FS": "FaceSwap", "NT": "NeuralTextures", "FSh": "FaceShifter"}


@dataclass(frozen=True)
class Config:
    data_root: Path
    out_root: Path
    splits_dir: Path
    methods: tuple = ("DF", "F2F", "FS", "NT", "FSh")
    method_dirs: dict = field(default_factory=lambda: dict(METHOD_DIRS))
    real_dir: str = "original"
    # extract
    crop_size: int = 336
    n_candidates: int = 48
    n_keep: int = 32
    min_keep: int = 16
    min_face_px: int = 80
    max_yaw_deg: float = 60.0
    second_face_ratio: float = 0.25
    crf: int = 23
    de_scale: int = 4
    de_blur_sigma: float = 1.0
    bg_dilate_frac: float = 0.10
    # select (đo; spec augmentation 11/11)
    tau_percentile: float = 99.0
    region_lost_max: float = 0.5
    nose_min_frac: float = 0.01
    bg_misalign_factor: float = 3.0
    boundary_c: float = 0.20  # c cố định (lần chạy 10/11 chọn 0.20); chỉ quyết định skin co vào bao nhiêu
    # bốc mẫu (render/train; chỉnh trên val)
    geo_iou_min: float = 0.5
    min_mask_frac: float = 0.01
    k_choices: tuple = (1, 2, 3)
    max_tries: int = 30
    # tăng cường lưu sẵn ffpp_aug (T1–T7, chot_preprocessing 11/11)
    aug_k: int = 4
    p_full_face: float = 0.2
    erode_p: float = 0.3
    erode_k: tuple = (3, 19)
    blend_r: tuple = (0.25, 0.5, 0.75, 1.0, 1.0, 1.0)
    blur1_k: tuple = (5, 25)
    blur2_k: tuple = (5, 25)
    blur2_sigma: tuple = (5.0, 45.0)
    seam_delta: tuple = (5, 10)
    seam_tries: int = 4  # số δ thử cho mỗi ảnh real có đường nối (Final I2)
    # render
    u_range: tuple = (0.01, 0.12)
    jpeg_q: tuple = (75, 95)
    ignore_spill_frac: float = 0.05
    seed: int = 20261109


_PATH_FIELDS = {"data_root", "out_root", "splits_dir"}
_TUPLE_FIELDS = {"methods", "u_range", "jpeg_q", "k_choices", "erode_k", "blend_r", "blur1_k", "blur2_k",
                 "blur2_sigma", "seam_delta"}
# Khóa của thiết kế lưới (vùng × method) đã bỏ theo spec 11/11: config cũ vẫn nạp được, chỉ cảnh báo.
DEPRECATED_KEYS = frozenset({"o_r_min", "boundary_c_grid", "r4_contour_out", "r4_frame_frac", "min_valid_per_axis",
                             "min_holdable", "n_squares", "xid_max_tries", "n_val_render"})

_STAGE_FIELDS = {
    "extract": ["methods", "method_dirs", "real_dir", "crop_size", "n_candidates", "n_keep", "min_keep",
                "min_face_px", "max_yaw_deg", "second_face_ratio", "crf", "de_scale", "de_blur_sigma",
                "bg_dilate_frac"],
}
# select: chỉ tham số làm đổi số đo trong cells.parquet
_STAGE_FIELDS["select"] = _STAGE_FIELDS["extract"] + [
    "tau_percentile", "region_lost_max", "nose_min_frac", "bg_misalign_factor", "boundary_c"]
_STAGE_FIELDS["render"] = _STAGE_FIELDS["select"] + [
    "u_range", "jpeg_q", "ignore_spill_frac", "geo_iou_min", "min_mask_frac", "k_choices",
    "max_tries", "seed"]

_STAGE_FIELDS["raw"] = list(_STAGE_FIELDS["extract"])  # ffpp_raw: căn độc lập, cùng tham số extract
_STAGE_FIELDS["aug"] = _STAGE_FIELDS["select"] + [
    "geo_iou_min", "min_mask_frac", "k_choices", "max_tries", "p_full_face", "erode_p", "erode_k", "blend_r",
    "blur1_k", "blur2_k", "blur2_sigma", "seam_delta", "seam_tries", "jpeg_q", "aug_k", "seed"]

# Hash select kiểu cũ (commit 2f46860), để nhận cells.parquet tính ngày 10/11 (select --adopt-legacy).
LEGACY_SELECT_FIELDS = tuple(_STAGE_FIELDS["extract"]) + (
    "tau_percentile", "o_r_min", "region_lost_max", "nose_min_frac", "boundary_c_grid", "r4_contour_out",
    "r4_frame_frac", "min_valid_per_axis", "min_holdable", "bg_misalign_factor", "geo_iou_min", "seed", "n_squares")
# Trường của hash cũ KHÔNG làm đổi số đo trong cells.parquet (chỉ là ngưỡng quyết định/split; c kiểm riêng qua
# boundary_c.json). Đổi chúng sau lần select 10/11 không làm cells sai → adopt vẫn nhận (Final I2).
LEGACY_DECISION_FIELDS = ("o_r_min", "boundary_c_grid", "r4_contour_out", "r4_frame_frac", "min_valid_per_axis",
                          "min_holdable", "geo_iou_min", "seed", "n_squares")
_LEGACY_DEFAULTS = {"o_r_min": 0.3, "boundary_c_grid": [0.10, 0.15, 0.20], "r4_contour_out": 0.20,
                    "r4_frame_frac": 0.30, "min_valid_per_axis": 3, "min_holdable": 15, "geo_iou_min": 0.5,
                    "n_squares": 1}


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    kw = {}
    for f in dataclasses.fields(Config):
        if f.name not in raw:
            continue
        v = raw[f.name]
        if f.name in _PATH_FIELDS:
            v = Path(v)
        elif f.name in _TUPLE_FIELDS:
            v = tuple(v)
        kw[f.name] = v
    dep = sorted(set(raw) & DEPRECATED_KEYS)
    if dep:
        warnings.warn(f"Khóa config đã bỏ (spec 11/11), bỏ qua: {dep}", stacklevel=2)
    unknown = set(raw) - {f.name for f in dataclasses.fields(Config)} - DEPRECATED_KEYS
    if unknown:
        raise ValueError(f"Khóa config không hợp lệ: {sorted(unknown)}")
    return Config(**kw)


def stage_hash(cfg: Config, stage: Literal["extract", "select", "render", "raw", "aug"]) -> str:
    payload = {k: getattr(cfg, k) for k in _STAGE_FIELDS[stage]}
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def _legacy_default(k: str):
    if k in _LEGACY_DEFAULTS:
        return _LEGACY_DEFAULTS[k]
    return getattr(Config(data_root=Path("."), out_root=Path("."), splits_dir=Path(".")), k)


def legacy_decision_diffs(config_path: Path) -> list:
    """Các trường quyết định trong YAML khác giá trị mặc định cũ."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    out = []
    for k in LEGACY_DECISION_FIELDS:
        if k in raw:
            v, d = raw[k], _legacy_default(k)
            if (list(v) if isinstance(v, (list, tuple)) else v) != (list(d) if isinstance(d, (list, tuple)) else d):
                out.append(k)
    return out


def legacy_select_hash(config_path: Path, reset_decision: bool = False) -> str:
    """Hash stage select theo định nghĩa ở commit 2f46860, tính từ giá trị thô trong YAML.
    reset_decision=True: các trường LEGACY_DECISION_FIELDS lấy giá trị mặc định cũ thay vì giá trị trong YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if reset_decision:
        raw = {k: v for k, v in raw.items() if k not in LEGACY_DECISION_FIELDS}
    base = Config(data_root=Path("."), out_root=Path("."), splits_dir=Path("."))
    payload = {}
    for k in LEGACY_SELECT_FIELDS:
        if k in raw:
            v = raw[k]
        elif k in _LEGACY_DEFAULTS:
            v = _LEGACY_DEFAULTS[k]
        else:
            v = getattr(base, k)
        payload[k] = list(v) if isinstance(v, tuple) else v
    if "methods" in raw:
        payload["methods"] = list(raw["methods"])
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
