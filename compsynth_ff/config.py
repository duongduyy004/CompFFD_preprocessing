"""Cấu hình pipeline (đọc từ YAML) và hash theo từng stage.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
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
    # select
    tau_percentile: float = 99.0
    o_r_min: float = 0.3
    region_lost_max: float = 0.5
    nose_min_frac: float = 0.01
    boundary_c_grid: tuple = (0.10, 0.15, 0.20)
    r4_contour_out: float = 0.20
    r4_frame_frac: float = 0.30
    min_valid_per_axis: int = 3
    min_holdable: int = 15
    bg_misalign_factor: float = 3.0
    geo_iou_min: float = 0.5  # lọc khớp hình học real–nguồn ghép (nhật ký 10/11)
    # render
    n_val_render: int = 8
    u_range: tuple = (0.01, 0.12)
    jpeg_q: tuple = (75, 95)
    ignore_spill_frac: float = 0.05
    seed: int = 20261109
    n_squares: int = 1
    xid_max_tries: int = 10  # số donor thử cho đối chứng XID


_PATH_FIELDS = {"data_root", "out_root", "splits_dir"}
_TUPLE_FIELDS = {"methods", "boundary_c_grid", "u_range", "jpeg_q"}

_STAGE_FIELDS = {
    "extract": ["methods", "method_dirs", "real_dir", "crop_size", "n_candidates", "n_keep", "min_keep",
                "min_face_px", "max_yaw_deg", "second_face_ratio", "crf", "de_scale", "de_blur_sigma",
                "bg_dilate_frac"],
}
_STAGE_FIELDS["select"] = _STAGE_FIELDS["extract"] + [
    "tau_percentile", "o_r_min", "region_lost_max", "nose_min_frac", "boundary_c_grid", "r4_contour_out",
    "r4_frame_frac", "min_valid_per_axis", "min_holdable", "bg_misalign_factor", "geo_iou_min", "seed", "n_squares"]
_STAGE_FIELDS["render"] = _STAGE_FIELDS["select"] + ["n_val_render", "u_range", "jpeg_q", "ignore_spill_frac",
                                                        "xid_max_tries"]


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
    unknown = set(raw) - {f.name for f in dataclasses.fields(Config)}
    if unknown:
        raise ValueError(f"Khóa config không hợp lệ: {sorted(unknown)}")
    return Config(**kw)


def stage_hash(cfg: Config, stage: Literal["extract", "select", "render"]) -> str:
    payload = {k: getattr(cfg, k) for k in _STAGE_FIELDS[stage]}
    s = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
