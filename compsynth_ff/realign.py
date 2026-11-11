"""Khôi phục ma trận căn của frame real đã extract (spec augmentation can_bang_duong_noi §3).

Trạng thái: chưa chạy thử trên FF++.
`extract` không lưu ma trận căn; bước sinh ảnh real có đường nối (frame lân cận) cần đúng ma trận của frame f.
Detect lại trên frame real f, căn lại, và chỉ nhận ma trận khi warp lại trùng khít crop đã lưu.
"""
from __future__ import annotations

import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import progress
from .align import choose_primary, similarity_to_template, warp
from .config import Config, stage_hash
from .extract import target_dir
from .io_utils import read_png, write_json_atomic, write_parquet_atomic
from .pairs import Target
from .video import read_frames

_COLS = ["m00", "m01", "m02", "m10", "m11", "m12"]


def _path(cfg: Config, tid: str) -> Path:
    return target_dir(cfg, tid) / "align.parquet"


def realign_target(cfg: Config, target: Target, detector) -> pd.DataFrame:
    d = target_dir(cfg, target.tid)
    fr = pd.read_parquet(d / "frames.parquet")
    keep = sorted(int(f) for f in fr[(fr.src == "real") & fr.keep].frame_idx)
    frames = read_frames(target.real_path, keep)
    rows = []
    for f in keep:
        row = {"frame_idx": f, "ok": False, "reason": "", "kps": [], "max_abs_diff": -1, "n_diff_px": -1,
               **{c: np.nan for c in _COLS}}
        img = frames.get(f)
        if img is None:
            row["reason"] = "read_error"
            rows.append(row)
            continue
        main, why = choose_primary(detector.detect(img), cfg)
        if main is None:
            row["reason"] = why
            rows.append(row)
            continue
        M = similarity_to_template(main.kps)
        row.update(dict(zip(_COLS, M.reshape(-1).tolist())), kps=np.asarray(main.kps, float).reshape(-1).tolist())
        stored = read_png(d / "crops" / f"{f:05d}_real.png", cv2.IMREAD_COLOR)
        diff = np.abs(warp(img, M, cfg.crop_size).astype(np.int16) - stored.astype(np.int16))
        row.update(max_abs_diff=int(diff.max()), n_diff_px=int((diff.max(axis=2) > 0).sum()))
        if row["max_abs_diff"] == 0:
            row["ok"] = True
        else:
            row["reason"] = "realign_mismatch"
        rows.append(row)
    df = pd.DataFrame(rows, columns=["frame_idx", "ok", "reason", "kps", "max_abs_diff", "n_diff_px", *_COLS])
    df["config_hash"] = stage_hash(cfg, "extract")
    write_parquet_atomic(df, _path(cfg, target.tid))
    return df


def load_align(cfg: Config, tid: str) -> dict:
    """{frame_idx: ma trận 2×3} chỉ cho frame `ok`; không có file thì {}."""
    p = _path(cfg, tid)
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    df = df[df.ok]
    return {int(r.frame_idx): np.array([getattr(r, c) for c in _COLS], np.float64).reshape(2, 3)
            for r in df.itertuples(index=False)}


class RealignError(RuntimeError):
    """Tỉ lệ frame khôi phục được ma trận quá thấp (môi trường khác lúc extract?)."""


MIN_OK_RATE = 0.9


def realign_summary(cfg: Config, tids) -> tuple:
    """(tỉ lệ frame ok, {reason: số frame}) trên các align.parquet của `tids`."""
    dfs = [pd.read_parquet(_path(cfg, t)) for t in tids if _path(cfg, t).exists()]
    if not dfs:
        return float("nan"), {}
    df = pd.concat(dfs, ignore_index=True)
    reasons = df[~df.ok].reason.value_counts().to_dict()
    return float(df.ok.mean()), {str(k): int(v) for k, v in reasons.items()}


def check_realign(rate: float, min_ok: float = MIN_OK_RATE) -> None:
    if not rate >= min_ok:
        raise RealignError(f"Chỉ {rate:.1%} frame khôi phục được ma trận căn (< {min_ok:.0%}). Có thể khác "
                           "OpenCV/FFmpeg/torch so với lúc extract; xem max_abs_diff, n_diff_px trong align.parquet")


def run_realign(cfg: Config, targets: list, detector_factory, subsets=("train",)) -> pd.DataFrame:
    h = stage_hash(cfg, "extract")
    todo = [t for t in targets if t.subset in subsets and (target_dir(cfg, t.tid) / "frames.parquet").exists()]
    out, det = [], None
    for t in progress.bar(todo, desc="realign", unit="target"):
        p = _path(cfg, t.tid)
        if p.exists() and (pd.read_parquet(p, columns=["config_hash"]).config_hash == h).all():
            out.append({"tid": t.tid, "status": "skipped", "n_ok": -1})
            continue
        det = det or detector_factory()
        try:
            df = realign_target(cfg, t, det)
        except Exception as e:  # cô lập lỗi theo target
            write_json_atomic({"stage": "realign", "type": type(e).__name__, "message": str(e),
                               "traceback": traceback.format_exc()}, target_dir(cfg, t.tid) / "error_realign.json")
            out.append({"tid": t.tid, "status": "failed", "n_ok": 0})
            continue
        out.append({"tid": t.tid, "status": "done", "n_ok": int(df.ok.sum())})
    return pd.DataFrame(out, columns=["tid", "status", "n_ok"])
