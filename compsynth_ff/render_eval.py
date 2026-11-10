"""P5–P6 cho val/test (spec augmentation 11/11 §4.2): mỗi frame keep 1 ảnh real + mỗi method usable 1 ảnh ghép.

Trạng thái: chưa chạy thử trên FF++.
Ảnh ghép bốc bằng sampler (cùng logic với train), seed tất định theo (tid, frame, method).
Ảnh lưu đúng byte JPEG của lần nén duy nhất (không giải mã rồi nén lại).
Đây là một trong hai chỗ duy nhất được đọc test (cùng EvalDataset).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import progress
from .align import EYE_DIST_336
from .composite import composite, item_seed, jpeg_bytes, sample_sigma_q
from .config import Config, stage_hash
from .extract import target_dir
from .guards import assert_subset
from .io_utils import atomic_write_bytes, read_png, write_parquet_atomic
from .labels import TEXT_FAKE, TEXT_REAL, region_labels
from .regions import build_regions
from .sampler import CellIndex, build_m0, sample_plan
from .select_cells import StaleArtifactError, load_frames
from .video import keep_evenly


def _load_select(cfg: Config) -> dict:
    sel = Path(cfg.out_root) / "select"
    rd = lambda n: json.loads((sel / n).read_text(encoding="utf-8"))  # noqa: E731
    cells = pd.read_parquet(sel / "cells.parquet")
    want = stage_hash(cfg, "select")
    if len(cells) and not (cells.config_hash == want).all():
        raise StaleArtifactError(f"select/ được tạo với config khác (hash {cells.config_hash.iloc[0]} ≠ {want}); "
                                 "chạy lại select (hoặc select --adopt-legacy) trước khi render/train")
    return {"tau": rd("tau.json")["tau"], "c": rd("boundary_c.json")["c"],
            "misaligned": {tuple(x) for x in rd("misaligned.json")}, "cells": cells}


def render_subset(cfg: Config, subset: str) -> Path:
    assert_subset(subset, {"val", "test"}, "render")
    S = _load_select(cfg)
    h = stage_hash(cfg, "render")
    out = Path(cfg.out_root) / "eval" / subset
    shutil.rmtree(out, ignore_errors=True)
    frames = load_frames(cfg)
    fr = frames[(frames.subset == subset) & frames.keep]
    index = CellIndex.from_cells(S["cells"][S["cells"].subset == subset], cfg)
    rows, skipped = [], []

    def skip(tid, f, m, why):
        skipped.append(dict(tid=tid, frame_idx=f, kind="fake", region=None, method=m, reason=why))

    def emit(tid, f, kind, region, m, img, sigma, q, m0_frac, l1, text):
        rel = Path("eval") / subset / "images" / f"{tid}_{f:05d}_{kind}_{m or 'none'}.jpg"
        atomic_write_bytes(Path(cfg.out_root) / rel, jpeg_bytes(img, q))
        rows.append(dict(path=rel.as_posix(), tid=tid, subset=subset, frame_idx=f, kind=kind, region=region,
                         method=m, borrowed_method=None, sigma=sigma, q=q, m0_frac=m0_frac, flags=json.dumps([]),
                         l1=json.dumps(l1), text=json.dumps(text), config_hash=h))

    pb = progress.bar(sorted(fr.tid.unique()), desc=f"render {subset}", unit="target")
    for tid in pb:
        ft = fr[fr.tid == tid]
        keep = sorted(ft[ft.src == "real"].frame_idx.unique())
        if subset == "val":
            keep = keep_evenly(keep, cfg.n_val_render)
        d = target_dir(cfg, tid)
        for f in keep:
            f = int(f)
            present = [m for m in cfg.methods if m in set(ft[ft.frame_idx == f].src)]
            usable = [m for m in present if (tid, m) not in S["misaligned"]]
            real = read_png(d / "crops" / f"{f:05d}_real.png", cv2.IMREAD_COLOR)
            pr = read_png(d / "parse" / f"{f:05d}_real.png", cv2.IMREAD_UNCHANGED)
            rng = np.random.default_rng(item_seed(tid, f, "real", "render"))
            _, q = sample_sigma_q(rng, EYE_DIST_336, cfg)
            lab_real = build_regions(pr, pr, EYE_DIST_336, S["c"], cfg).labels
            l1 = region_labels(lab_real, np.zeros(real.shape[:2], np.float32), (), "pristine", cfg)
            emit(tid, f, "real", "", None, real, np.nan, q, np.nan, l1, TEXT_REAL)
            for m in cfg.methods:
                if m not in present:
                    skip(tid, f, m, "method_missing")
                    continue
                if m not in usable:
                    skip(tid, f, m, "misaligned")
                    continue
                rng = np.random.default_rng(item_seed(tid, f, m, "render"))
                plan = sample_plan(index, tid, f, usable, rng, cfg, method=m)
                if plan is None:
                    skip(tid, f, m, "no_mask")
                    continue
                src = read_png(d / "crops" / f"{f:05d}_{m}.png", cv2.IMREAD_COLOR)
                pf = read_png(d / "parse" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
                de = read_png(d / "de" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
                m0 = build_m0(pr, pf, de, plan.regions, S["tau"], S["c"], cfg)
                sigma, q = sample_sigma_q(rng, EYE_DIST_336, cfg)
                img, M = composite(real, src, m0, m0, sigma, None)
                labels = build_regions(pr, pf, EYE_DIST_336, S["c"], cfg).labels
                l1 = region_labels(labels, M, plan.regions, m, cfg)
                emit(tid, f, "fake", "+".join(plan.regions), m, img, sigma, q,
                     float(m0.sum()) / m0.size, l1, TEXT_FAKE)
        pb.set_postfix_str(f"ảnh={len(rows)} skip={len(skipped)}", refresh=False)
    pb.close()
    man = out / "manifest.parquet"
    write_parquet_atomic(pd.DataFrame(rows), man)
    write_parquet_atomic(pd.DataFrame(skipped, columns=["tid", "frame_idx", "kind", "region", "method", "reason"]),
                         out / "skipped.parquet")
    return man
