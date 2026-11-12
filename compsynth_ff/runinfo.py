"""Ghi run_info.json: phiên bản thư viện, ffmpeg, GPU, seed, hash config theo stage.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import datetime as _dt
import importlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

from .config import Config, stage_hash
from .io_utils import write_json_atomic


def _ver(mod: str) -> str:
    try:
        return getattr(importlib.import_module(mod), "__version__", "?")
    except Exception:
        return "không có"


def _ffmpeg() -> str:
    p = shutil.which("ffmpeg")
    if not p:
        return "không có"
    try:
        return subprocess.run([p, "-version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
    except Exception:
        return "lỗi khi gọi"


def _gpu() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có CUDA"
    except Exception:
        return "không có torch"


def write(cfg: Config, stage: str) -> Path:
    p = Path(cfg.out_root) / "run_info.json"
    info = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"stages": {}}
    hs = {"smoke": "extract", "realign": "extract", "export-raw": "raw", "build-aug": "aug", "qc": "aug"}.get(stage, stage)
    info["stages"][stage] = {
        "time": _dt.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
        "versions": {m: _ver(m) for m in ("numpy", "cv2", "pandas", "torch", "facexlib", "sklearn")},
        "ffmpeg": _ffmpeg(), "gpu": _gpu(), "seed": cfg.seed, "config_hash": stage_hash(cfg, hs)}
    write_json_atomic(info, p)
    return p
