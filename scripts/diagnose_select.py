"""Chẩn đoán kết quả select từ select/cells.parquet có sẵn (không tính lại). Chỉ đọc dòng val.

Dùng: python scripts/diagnose_select.py --config config.yaml [--o-r-min 0.3] [--geo-iou-min 0.5]
Hai cờ tùy chọn để thử ngưỡng khác (chỉ trên val) mà không chạy lại select.
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from compsynth_ff.config import load_config
from compsynth_ff.regions import REGIONS
from compsynth_ff.select_cells import decide_cells
from compsynth_ff.splits import build


def _grid(s: pd.Series, methods) -> pd.DataFrame:
    return s.unstack("method").reindex(index=list(REGIONS), columns=list(methods)).round(2)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--o-r-min", type=float)
    ap.add_argument("--geo-iou-min", type=float)
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    kw = {k: v for k, v in (("o_r_min", a.o_r_min), ("geo_iou_min", a.geo_iou_min)) if v is not None}
    cfg = dataclasses.replace(cfg, **kw)
    cells = pd.read_parquet(Path(cfg.out_root) / "select" / "cells.parquet")
    val = cells[cells.subset == "val"].drop(columns=["config_hash"], errors="ignore")
    print(f"Ngưỡng: o_r_min={cfg.o_r_min}, geo_iou_min={cfg.geo_iou_min}; số dòng val: {len(val)}\n")
    g = val.groupby(["region", "method"])
    nl = val[~val.lost]
    ok = nl[nl.geo_iou >= cfg.geo_iou_min]
    print("1) Median o_r (đã bỏ frame mất vùng + lệch hình học) — ô hợp lệ khi ≥ o_r_min:")
    print(_grid(ok.groupby(["region", "method"]).o_r.median(), cfg.methods), "\n")
    print("2) Median o_r nếu KHÔNG lọc geo_iou:")
    print(_grid(nl.groupby(["region", "method"]).o_r.median(), cfg.methods), "\n")
    print("3) Tỉ lệ frame mất vùng (lost):")
    print(_grid(g.lost.mean(), cfg.methods), "\n")
    print("4) Tỉ lệ frame lệch hình học (geo_iou < ngưỡng, trong frame không mất vùng):")
    print(_grid(nl.groupby(["region", "method"]).geo_iou.apply(lambda x: (x < cfg.geo_iou_min).mean()), cfg.methods), "\n")
    print("5) Số frame còn dùng được để tính median:")
    print(_grid(ok.groupby(["region", "method"]).size(), cfg.methods).fillna(0).astype(int), "\n")
    v = decide_cells(val, cfg)
    _, meta = build(cfg.seed, cfg.n_squares, v.empty)
    print("6) Quyết định:")
    print(f"   ô hợp lệ ({len(v.valid)}): {sorted(v.valid)}")
    print(f"   ô rỗng ({len(v.empty)}): {sorted(v.empty)}")
    print(f"   loại theo R4: {v.r4_excluded}")
    print(f"   method luôn seen: {meta['always_seen_methods']}; vùng luôn seen: {meta['always_seen_regions']}")
    print(f"   ô giữ lại được (holdable): {meta['n_holdable']} (cần ≥ {cfg.min_holdable})")


if __name__ == "__main__":
    main()
