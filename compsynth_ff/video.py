"""Đọc video tuần tự (không seek), đếm frame, encode lại x264, chọn chỉ số frame.

Trạng thái: chưa chạy thử trên FF++.
Lý do không seek: seek H.264 bằng OpenCV có thể trả sai frame và CAP_PROP_FRAME_COUNT có thể lệch.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


def check_ffmpeg() -> str:
    p = shutil.which("ffmpeg")
    if p is None:
        raise RuntimeError("Không tìm thấy ffmpeg trong PATH; cài ffmpeg có libx264 rồi chạy lại.")
    return p


def _open(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Không mở được video: {path}")
    return cap


def count_frames(path: Path) -> int:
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


def read_frames(path: Path, indices: Sequence[int]) -> dict:
    want = sorted(set(int(i) for i in indices))
    out: dict = {}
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
    ff = check_ffmpeg()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(src), "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-an", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi khi encode lại {src}: {r.stderr.strip()[:500]}")


def select_candidates(n_usable: int, n: int) -> list:
    if n_usable <= n:
        return list(range(n_usable))
    return [int(x) for x in np.unique(np.round(np.linspace(0, n_usable - 1, n)).astype(int))]


def keep_evenly(passing: list, n_keep: int) -> list:
    if len(passing) <= n_keep:
        return list(passing)
    idx = np.unique(np.round(np.linspace(0, len(passing) - 1, n_keep)).astype(int))
    return [passing[i] for i in idx]
