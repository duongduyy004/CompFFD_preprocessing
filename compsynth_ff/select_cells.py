"""P4 (spec augmentation 11/11 §3): cặp lệch hàng, τ trên val, số đo cho mọi mẫu (cells.parquet), báo cáo.

Trạng thái: chưa chạy thử trên FF++.
Chỉ dòng subset == "val" được dùng để chỉnh (guards.assert_val_only). c cố định = cfg.boundary_c.
Dùng lại cells.parquet khi hash select khớp; `adopt_legacy` nhận file tính bằng định nghĩa hash cũ (commit 2f46860).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .align import EYE_DIST_336
from .composite import item_seed
from .config import _STAGE_FIELDS, Config, legacy_decision_diffs, legacy_select_hash, stage_hash
from .diff import decode_de, dm_mask, o_r, tau_from_hist
from .extract import target_dir
from .guards import assert_val_only
from .io_utils import read_png, write_json_atomic, write_parquet_atomic, write_png
from .mdtable import to_md
from .overlay import draw_regions
from . import progress
from .regions import REGIONS, build_regions, contour_out_frac, face_hull, geo_iou, region_mask
from .sampler import SAMPLE_REGIONS, CellIndex, build_m0, sample_plan


class SelectionError(Exception):
    """Không đủ dữ liệu đầu vào cho select (ví dụ chưa có frames.parquet)."""


class AdoptError(RuntimeError):
    """Không nhận được cells.parquet cũ (thiếu file/cột, hash hoặc c không khớp)."""


class StaleArtifactError(Exception):
    """Artifact của select được tạo với config khác config hiện tại; chạy lại select (hoặc --force)."""


def load_frames(cfg: Config) -> pd.DataFrame:
    h = stage_hash(cfg, "extract")
    dfs = [pd.read_parquet(p) for p in sorted((Path(cfg.out_root) / "targets").glob("*/frames.parquet"))]
    if not dfs:
        raise SelectionError("Không có frames.parquet nào; chạy extract trước")
    fr = pd.concat(dfs, ignore_index=True)
    return fr[fr.config_hash == h].reset_index(drop=True)


def _pair_bg_de(frames: pd.DataFrame, srcs: tuple) -> pd.DataFrame:
    """Median bg_de_median theo cặp (tid, subset, src), chỉ frame keep."""
    fk = frames[frames.src.isin(srcs) & frames.keep]
    return fk.groupby(["tid", "subset", "src"]).bg_de_median.median().reset_index()


def ref_bg_de(frames: pd.DataFrame, srcs: tuple) -> float:
    """ΔE nền tham chiếu = median (trên val) của median theo cặp (tid, src). Dùng chung cho select và build-aug.

    CHỈ lấy từ val (CLAUDE.md nguyên tắc 3): không có giá trị hữu hạn trên val thì báo lỗi, không fallback sang
    subset khác. Chặn dưới 1e-6 để ngưỡng factor × ref không bằng 0.
    """
    g = _pair_bg_de(frames, srcs)
    ref = g[g.subset == "val"].bg_de_median.median()
    if not np.isfinite(ref):
        raise SelectionError(f"Không có bg_de_median hữu hạn trên val cho {srcs}; không chỉnh ngưỡng lệch hàng được")
    return max(float(ref), 1e-6)


def misaligned_pairs(frames: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Cặp (tid, src) có diff nền > factor × median val, tính riêng cho nhóm fake và nhóm reenc."""
    out = []
    for srcs in (tuple(cfg.methods), ("reenc",)):
        g = _pair_bg_de(frames, srcs)
        out.append(g[g.bg_de_median > cfg.bg_misalign_factor * ref_bg_de(frames, srcs)])
    bad = pd.concat(out)
    return bad.rename(columns={"src": "method"})[["tid", "method"]].reset_index(drop=True)


def _drop_pairs(frames: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return frames
    key = set(zip(pairs.tid, pairs.method))
    return frames[[(t, s) not in key for t, s in zip(frames.tid, frames.src)]]


def compute_tau(frames: pd.DataFrame, cfg: Config) -> float:
    assert_val_only(frames, "compute_tau")
    fk = frames[frames.src.isin(cfg.methods) & frames.keep]
    hist = np.sum(np.stack([np.asarray(h, np.int64) for h in fk.bg_de_hist]), axis=0)
    return tau_from_hist(hist, cfg.tau_percentile, cfg.de_scale)


def _samples(cfg: Config, frames: pd.DataFrame, desc: str = ""):
    """Sinh (tid, subset, frame, method, parse_real, parse_fake, de_u8) cho mọi mẫu fake được giữ."""
    fk = frames[frames.src.isin(cfg.methods) & frames.keep]
    pb = progress.bar(total=len(fk), desc=desc or "select", unit="mẫu")
    try:
        yield from _samples_iter(cfg, fk, pb)
    finally:
        pb.close()


def _samples_iter(cfg: Config, fk: pd.DataFrame, pb):
    for (tid, sub, f), g in fk.groupby(["tid", "subset", "frame_idx"]):
        d = target_dir(cfg, tid)
        pr = read_png(d / "parse" / f"{f:05d}_real.png", cv2.IMREAD_UNCHANGED)
        for m in g.src:
            pf = read_png(d / "parse" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
            de = read_png(d / "de" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
            pb.update(1)
            yield tid, sub, int(f), m, pr, pf, de


def compute_cells(cfg: Config, tau: float, c: float, frames: pd.DataFrame, b2: dict | None = None) -> pd.DataFrame:
    rows = []
    for tid, sub, f, m, pr, pf, de in _samples(cfg, frames, "select: tính ô"):
        rm = build_regions(pr, pf, EYE_DIST_336, c, cfg)
        dm = dm_mask(de, tau, cfg.de_scale)
        hull = face_hull(pr)
        dm_n = int(dm.sum())
        out_hull = float((dm & ~hull).sum()) / dm_n if dm_n else 0.0
        cof = contour_out_frac(pf, rm.labels)
        if b2 is not None and sub == "val":
            acc = b2.setdefault(m, [np.zeros(de.shape, np.float64), 0])
            acc[0] += decode_de(de, cfg.de_scale)
            acc[1] += 1
        for r in REGIONS:
            mask = region_mask(rm.labels, r)
            rows.append(dict(tid=tid, subset=sub, frame_idx=f, method=m, region=r, o_r=o_r(mask, dm),
                             area_px=int(mask.sum()), lost=bool(rm.lost[r]), contour_out_frac=cof,
                             dm_area_px=dm_n, dm_out_hull_frac=out_hull, geo_iou=geo_iou(pr, pf, r)))
    return pd.DataFrame(rows)


REQUIRED_COLS = ("o_r", "area_px", "lost", "geo_iou", "config_hash")


def _usable(fr_frame: pd.DataFrame, tid, mis: set, cfg) -> list:
    return [m for m in cfg.methods if m in set(fr_frame.src) and (tid, m) not in mis]


def b1_table(cells_val: pd.DataFrame) -> pd.DataFrame:
    c = cells_val[cells_val.region.isin(SAMPLE_REGIONS) & ~cells_val.lost]
    c = c.assign(a_r=c.o_r * c.area_px)
    g = c.groupby(["region", "method"]).a_r
    return pd.DataFrame({"q25": g.quantile(0.25), "median": g.median(),
                         "q75": g.quantile(0.75)}).round(0).reset_index()


def b2_table(cells_val: pd.DataFrame, cfg) -> pd.DataFrame:
    c = cells_val[cells_val.region.isin(SAMPLE_REGIONS)]
    rows = []
    for (r, m), x in c.groupby(["region", "method"]):
        nl = x[~x.lost]
        rows.append(dict(region=r, method=m, lost_frac=round(float(x.lost.mean()), 3),
                         geo_drop_frac=round(float((nl.geo_iou < cfg.geo_iou_min).mean()) if len(nl) else 0.0, 3)))
    return pd.DataFrame(rows)


def simulate_plans(cfg, index: CellIndex, frames: pd.DataFrame, mis: set, tag: str) -> pd.DataFrame:
    """Chạy sample_plan một lần cho mỗi (frame, method usable); dùng cho B4 (val) và Q9 (train)."""
    fk = frames[frames.keep & frames.src.isin(cfg.methods)]
    rows = []
    for (tid, f), g in fk.groupby(["tid", "frame_idx"]):
        us = _usable(g, tid, mis, cfg)
        for m in us:
            p = sample_plan(index, tid, f, us, np.random.default_rng(item_seed(tid, int(f), m, tag)), cfg,
                            method=m)
            rows.append(dict(tid=tid, frame_idx=int(f), method=m, none=p is None,
                             k=len(p.regions) if p else 0,
                             m0_frac=p.area / cfg.crop_size ** 2 if p else np.nan))
    return pd.DataFrame(rows, columns=["tid", "frame_idx", "method", "none", "k", "m0_frac"])


def b4_table(sim: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, x in sim.groupby("method"):
        ok = x[~x.none]
        d = dict(method=m, n=len(x), none_frac=round(float(x.none.mean()), 3))
        for k in (1, 2, 3):
            d[f"k{k}"] = round(float((ok.k == k).mean()) if len(ok) else 0.0, 3)
        d["m0_frac_median"] = round(float(ok.m0_frac.median()) if len(ok) else float("nan"), 4)
        rows.append(d)
    return pd.DataFrame(rows)


def _report(cfg, tau, c, mis, cells_val, sim, reused) -> str:
    src = "dùng lại (hash khớp)" if reused else "tính mới"
    lines = ["# Báo cáo select (P4, spec augmentation 11/11)", "",
             f"- τ = {tau:.3f} ΔE (phân vị {cfg.tau_percentile} nền, val); c = {c} (cố định)",
             f"- cells.parquet: {src}; hash select {stage_hash(cfg, 'select')}",
             f"- Bốc mẫu: geo_iou_min={cfg.geo_iou_min}, min_mask_frac={cfg.min_mask_frac}, "
             f"k={list(cfg.k_choices)}, max_tries={cfg.max_tries}", ""]
    lines += ["## B1. Diện tích artifact a_r = o_r × diện tích vùng (px, val, frame không mất vùng)", "",
              to_md(b1_table(cells_val)), ""]
    lines += [f"## B2. Tỉ lệ frame mất vùng và lệch hình học (geo_iou < {cfg.geo_iou_min}), val", "",
              to_md(b2_table(cells_val, cfg)), ""]
    lines += ["## B3. Cặp (video, method) lệch hàng", "", to_md(mis) if len(mis) else "(không có)", ""]
    lines += ["## B4. Mô phỏng sample_plan trên val (none_frac = tỉ lệ phải dùng fake gốc thay thế)", "",
              to_md(b4_table(sim)) if len(sim) else "(không có mẫu)", ""]
    lines += ["## B5. Overlay kiểm tay", "", "- `select/overlays/*.png` (viền trắng = M₀ của một mẫu bốc)", ""]
    return "\n".join(lines)


def _overlays(cfg, fr_val, index, mis, tau, c, odir: Path, n_videos: int = 20) -> None:
    real = fr_val[(fr_val.src == "real") & fr_val.keep]
    for tid in sorted(real.tid.unique())[:n_videos]:
        f = int(real[real.tid == tid].frame_idx.min())
        d = target_dir(cfg, tid)
        img = read_png(d / "crops" / f"{f:05d}_real.png", cv2.IMREAD_COLOR)
        pr = read_png(d / "parse" / f"{f:05d}_real.png", cv2.IMREAD_UNCHANGED)
        g = fr_val[(fr_val.tid == tid) & (fr_val.frame_idx == f) & fr_val.keep]
        us = _usable(g, tid, mis, cfg)
        for m in us:
            p = sample_plan(index, tid, f, us, np.random.default_rng(item_seed(tid, f, m, "b5")), cfg, method=m)
            pf = read_png(d / "parse" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
            de = read_png(d / "de" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
            labels = build_regions(pr, pf, EYE_DIST_336, c, cfg).labels
            m0 = build_m0(pr, pf, de, p.regions, tau, c, cfg) if p else None
            write_png(odir / f"{tid}_{f:05d}_{m}.png", draw_regions(img, labels, m0))


def _reusable(cfg, sel: Path) -> bool:
    if not all((sel / n).exists() for n in ("cells.parquet", "tau.json", "misaligned.json")):
        return False
    h = pd.read_parquet(sel / "cells.parquet", columns=["config_hash"]).config_hash
    return bool(len(h)) and bool((h == stage_hash(cfg, "select")).all())


def run_select(cfg: Config, force: bool = False) -> dict:
    sel = Path(cfg.out_root) / "select"
    frames = load_frames(cfg)
    c = float(cfg.boundary_c)
    reused = (not force) and _reusable(cfg, sel)
    cp = sel / "cells.parquet"
    if not force and not reused and cp.exists():  # Final I1: không tự tính lại (3,5 giờ) và không ghi đè tau/misaligned
        stored = sorted(set(pd.read_parquet(cp, columns=["config_hash"]).config_hash))
        raise SelectionError(
            f"select/cells.parquet có hash {stored} ≠ hash select hiện tại {stage_hash(cfg, 'select')}. "
            "Nếu là file tính bằng bản trước 11/11 và config.yaml chưa đổi tham số đo: chạy select --adopt-legacy. "
            "Nếu đã cố ý đổi tham số đo: chạy select --force (tính lại toàn bộ).")
    if reused:
        progress.phase("select", "dùng lại cells.parquet, tau.json, misaligned.json (hash select khớp)")
        tau = json.loads((sel / "tau.json").read_text(encoding="utf-8"))["tau"]
        mis = pd.DataFrame(json.loads((sel / "misaligned.json").read_text(encoding="utf-8")),
                           columns=["tid", "method"])
        cells = pd.read_parquet(sel / "cells.parquet")
    else:
        progress.phase("select", "kiểm cặp (video, method) lệch hàng")
        mis = misaligned_pairs(frames, cfg)
        write_json_atomic([[t, m] for t, m in zip(mis.tid, mis.method)], sel / "misaligned.json")
        fr_ok = _drop_pairs(frames, mis)
        progress.phase("select", "tính τ trên val")
        tau = compute_tau(fr_ok[fr_ok.subset == "val"], cfg)
        write_json_atomic({"tau": tau, "percentile": cfg.tau_percentile}, sel / "tau.json")
        progress.phase("select", f"τ = {tau:.3f}; c = {c}; tính ô cho mọi mẫu (train/val/test)")
        cells = compute_cells(cfg, tau, c, fr_ok)
        cells["config_hash"] = stage_hash(cfg, "select")
        write_parquet_atomic(cells, sel / "cells.parquet")
    write_json_atomic({"c": c}, sel / "boundary_c.json")
    misset = set(zip(mis.tid, mis.method))
    cells_val = cells[cells.subset == "val"]
    index = CellIndex.from_cells(cells_val, cfg)
    fr_val = frames[frames.subset == "val"]
    progress.phase("select", "mô phỏng bốc mẫu trên val (B4)")
    sim = simulate_plans(cfg, index, fr_val, misset, "b4")
    progress.phase("select", "vẽ overlay kiểm tay")
    _overlays(cfg, fr_val, index, misset, tau, c, sel / "overlays")
    (sel / "report.md").write_text(_report(cfg, tau, c, mis, cells_val, sim, reused), encoding="utf-8")
    return {"tau": float(tau), "c": c, "reused": reused}


def adopt_legacy(cfg: Config, config_path: Path) -> None:
    """Nhận cells.parquet tính bằng định nghĩa hash select cũ (commit 2f46860), nếu số đo chắc chắn trùng config."""
    sel = Path(cfg.out_root) / "select"
    p = sel / "cells.parquet"
    for need in (p, sel / "tau.json", sel / "misaligned.json"):
        if not need.exists():
            raise AdoptError(f"Không thấy {need.name} ở {sel}; không có gì để nhận")
    cells = pd.read_parquet(p)
    miss = [k for k in REQUIRED_COLS if k not in cells.columns]
    if miss:
        raise AdoptError(f"cells.parquet thiếu cột {miss}; cần chạy lại select --force")
    stored = sorted(set(cells.config_hash))
    if stored == [stage_hash(cfg, "select")]:  # Final I1: đã nhận ở lần trước → không làm gì
        return
    if stored != [legacy_select_hash(config_path)]:
        if stored == [legacy_select_hash(config_path, reset_decision=True)]:  # Final I2
            import warnings

            warnings.warn("Nhận cells.parquet dù config.yaml đã đổi trường không ảnh hưởng số đo: "
                          f"{legacy_decision_diffs(config_path)}", UserWarning, stacklevel=2)
        else:
            measure = [f for f in _STAGE_FIELDS["select"] if f != "boundary_c"]
            raise AdoptError(f"hash trong cells.parquet {stored} không khớp hash kiểu cũ tính từ {config_path}: một "
                             f"trong các trường đo đã đổi kể từ lần select đó ({measure}); trả lại giá trị cũ, hoặc "
                             "chạy select --force để tính lại")
    bc = sel / "boundary_c.json"
    c_old = json.loads(bc.read_text(encoding="utf-8")).get("c") if bc.exists() else None
    if c_old is None or abs(float(c_old) - float(cfg.boundary_c)) > 1e-9:
        raise AdoptError(f"boundary_c trong config ({cfg.boundary_c}) ≠ c của lần select cũ ({c_old})")
    cells["config_hash"] = stage_hash(cfg, "select")
    write_parquet_atomic(cells, p)
    write_json_atomic({"c": float(cfg.boundary_c)}, bc)


def load_select(cfg: Config) -> dict:
    """tau, c, misaligned, cells; dừng (StaleArtifactError) nếu cells.parquet khác hash select hiện tại."""
    sel = Path(cfg.out_root) / "select"
    rd = lambda n: json.loads((sel / n).read_text(encoding="utf-8"))  # noqa: E731
    cells = pd.read_parquet(sel / "cells.parquet")
    want = stage_hash(cfg, "select")
    if len(cells) and not (cells.config_hash == want).all():
        raise StaleArtifactError(f"select/ được tạo với config khác (hash {cells.config_hash.iloc[0]} ≠ {want}); "
                                 "chạy lại select (hoặc select --adopt-legacy) trước khi render/train")
    return {"tau": rd("tau.json")["tau"], "c": rd("boundary_c.json")["c"],
            "misaligned": {tuple(x) for x in rd("misaligned.json")}, "cells": cells}
