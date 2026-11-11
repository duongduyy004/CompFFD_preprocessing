"""Sinh ffpp_raw/<split>/<method>/<video>/<frame>.png (spec augmentation can_bang_duong_noi §2).

Trạng thái: chưa chạy thử trên FF++.
- real: chép crop real của work/ (crop đó vốn căn theo mặt của chính video real), chỉ frame keep.
- fake: đọc ĐÚNG các chỉ số frame keep của real; detect và căn trên CHÍNH frame fake (cùng detector, template,
  bộ lọc như extract). Frame bị loại ở bản fake chỉ bỏ cho method đó.
- video real bị loại cả video khi extract: một dòng keep=False, drop_reason="real_dropped" cho real và mỗi method,
  để detector vẫn coi là video kỳ vọng.
"""
from __future__ import annotations

import shutil
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import progress
from .align import choose_primary, estimate_yaw_deg, similarity_to_template, warp
from .config import Config, stage_hash
from .extract import target_dir
from .io_utils import write_json_atomic, write_parquet_atomic, write_png
from .pairs import Target
from .video import read_frames

MANIFEST_COLS = ["split", "method", "tid", "src", "video_id", "frame_idx", "keep", "drop_reason", "path",
                 "det_score", "face_px", "yaw", "config_hash"]


def raw_root(cfg: Config) -> Path:
    return Path(cfg.out_root) / "ffpp_raw"


def _row(t: Target, method: str, src: str, f: int, h: str, **kw) -> dict:
    d = dict(split=t.subset, method=method, tid=t.tid, src=src, video_id=f"{t.tid}_{method}", frame_idx=int(f),
             keep=False, drop_reason="", path="", det_score=np.nan, face_px=np.nan, yaw=np.nan, config_hash=h)
    d.update(kw)
    return d


def _export_target(cfg: Config, t: Target, detector, h: str) -> list:
    out_root = Path(cfg.out_root)
    fr = pd.read_parquet(target_dir(cfg, t.tid) / "frames.parquet")
    keep = sorted(int(f) for f in fr[(fr.src == "real") & fr.keep].frame_idx)
    methods = [m for m in cfg.methods if m in t.fakes]
    srcs = {m: Path(t.fakes[m]).stem.split("_")[-1] for m in methods}
    if not keep:
        return [_row(t, "real", t.tid, -1, h, drop_reason="real_dropped")] + \
               [_row(t, m, srcs[m], -1, h, drop_reason="real_dropped") for m in methods]
    rows = []
    for f in keep:
        rel = Path("ffpp_raw") / t.subset / "real" / t.tid / f"{f:05d}.png"
        (out_root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(target_dir(cfg, t.tid) / "crops" / f"{f:05d}_real.png", out_root / rel)
        rows.append(_row(t, "real", t.tid, f, h, keep=True, path=rel.as_posix()))
    for m in methods:
        try:
            frames = read_frames(t.fakes[m], keep)
        except Exception:  # video fake hỏng: ghi read_error cho mọi frame của method này, video vẫn là kỳ vọng
            rows += [_row(t, m, srcs[m], f, h, drop_reason="read_error") for f in keep]
            continue
        for f in keep:
            img = frames.get(f)
            if img is None:
                rows.append(_row(t, m, srcs[m], f, h, drop_reason="read_error"))
                continue
            main, why = choose_primary(detector.detect(img), cfg)
            kw = {}
            if main is not None:
                x1, y1, x2, y2 = main.box
                yaw = estimate_yaw_deg(main.kps)
                kw = dict(det_score=float(main.score), face_px=float(min(x2 - x1, y2 - y1)), yaw=yaw)
                if abs(yaw) > cfg.max_yaw_deg:
                    why = "yaw"
            if why != "ok":
                rows.append(_row(t, m, srcs[m], f, h, drop_reason=why, **kw))
                continue
            rel = Path("ffpp_raw") / t.subset / m / f"{t.tid}_{srcs[m]}" / f"{f:05d}.png"
            write_png(out_root / rel, warp(img, similarity_to_template(main.kps), cfg.crop_size))
            rows.append(_row(t, m, srcs[m], f, h, keep=True, path=rel.as_posix(), **kw))
    return rows


def export_raw(cfg: Config, targets: list, detector_factory, subsets=("train", "val", "test")) -> Path:
    """Ghi ffpp_raw + manifest (ghi lại sau mỗi target để resume được). Trả đường dẫn manifest."""
    h = stage_hash(cfg, "raw")
    man_p = raw_root(cfg) / "manifest.parquet"
    old = pd.read_parquet(man_p) if man_p.exists() else pd.DataFrame(columns=MANIFEST_COLS)
    done = set(old[old.config_hash == h].tid)
    parts = [old[old.tid.isin(done)]] if len(old) else []
    det = None
    todo = [t for t in targets if t.subset in subsets and (target_dir(cfg, t.tid) / "frames.parquet").exists()]
    for t in progress.bar(todo, desc="export-raw", unit="target"):
        if t.tid in done:
            continue
        det = det or detector_factory()
        try:
            rows = _export_target(cfg, t, det, h)
        except Exception as e:  # cô lập lỗi theo target
            write_json_atomic({"stage": "export-raw", "type": type(e).__name__, "message": str(e),
                               "traceback": traceback.format_exc()}, target_dir(cfg, t.tid) / "error_export-raw.json")
            continue
        parts.append(pd.DataFrame(rows, columns=MANIFEST_COLS))
        write_parquet_atomic(pd.concat(parts, ignore_index=True), man_p)
    man = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=MANIFEST_COLS)
    write_parquet_atomic(man, man_p)
    return man_p
