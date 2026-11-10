"""Chẩn đoán select từ select/cells.parquet có sẵn (không tính lại). Chỉ đọc dòng val.

Dùng: python scripts/diagnose_select.py --config config.yaml [--geo-iou-min 0.5] [--min-mask-frac 0.01]
Các cờ để thử ngưỡng bốc mẫu khác (chỉ trên val) mà không chạy lại select.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import pandas as pd

from compsynth_ff.config import load_config
from compsynth_ff.mdtable import to_md
from compsynth_ff.sampler import CellIndex
from compsynth_ff.select_cells import b1_table, b2_table, b4_table, load_frames, simulate_plans


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--geo-iou-min", type=float)
    ap.add_argument("--min-mask-frac", type=float)
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    kw = {k: v for k, v in (("geo_iou_min", a.geo_iou_min), ("min_mask_frac", a.min_mask_frac)) if v is not None}
    cfg = dataclasses.replace(cfg, **kw)
    sel = Path(cfg.out_root) / "select"
    cells = pd.read_parquet(sel / "cells.parquet")
    val = cells[cells.subset == "val"]
    mis = {tuple(x) for x in json.loads((sel / "misaligned.json").read_text(encoding="utf-8"))}
    print(f"geo_iou_min={cfg.geo_iou_min}, min_mask_frac={cfg.min_mask_frac}; số dòng val: {len(val)}\n")
    print("B1. Diện tích artifact a_r (px):\n" + to_md(b1_table(val)) + "\n")
    print("B2. Tỉ lệ mất vùng / lệch hình học:\n" + to_md(b2_table(val, cfg)) + "\n")
    fr = load_frames(cfg)
    sim = simulate_plans(cfg, CellIndex.from_cells(val, cfg), fr[fr.subset == "val"], mis, "b4")
    print("B4. Mô phỏng sample_plan trên val:\n" + to_md(b4_table(sim)))


if __name__ == "__main__":
    main()
