"""P4: chỉnh τ và c trên val, tính o_r cho mọi mẫu, chọn ô hợp lệ (R1, R3, R4), sinh split.

Trạng thái: chưa chạy thử trên FF++.
Chỉ dòng subset == "val" được dùng để chỉnh (guards.assert_val_only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .align import EYE_DIST_336
from .config import Config, stage_hash
from .diff import decode_de, dm_mask, o_r, tau_from_hist
from .extract import target_dir
from .guards import assert_val_only
from .io_utils import read_png, write_json_atomic, write_parquet_atomic, write_png
from .mdtable import to_md
from .overlay import draw_regions
from . import progress
from .regions import REGIONS, build_regions, contour_out_frac, face_hull, geo_iou, region_mask
from .splits import build, write_splits


class SelectionError(Exception):
    """Luật đặt trước yêu cầu dừng (ví dụ < 15 ô giữ lại được)."""


class StaleArtifactError(Exception):
    """Artifact của select được tạo với config khác config hiện tại; chạy lại select (hoặc --force)."""


@dataclass
class ValidCells:
    valid: list
    empty: list
    flags: dict = field(default_factory=dict)
    r4_excluded: list = field(default_factory=list)
    median_o_r: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("valid", "empty", "r4_excluded"):
            d[k] = [list(c) for c in d[k]]
        return d


def load_frames(cfg: Config) -> pd.DataFrame:
    h = stage_hash(cfg, "extract")
    dfs = [pd.read_parquet(p) for p in sorted((Path(cfg.out_root) / "targets").glob("*/frames.parquet"))]
    if not dfs:
        raise SelectionError("Không có frames.parquet nào; chạy extract trước")
    fr = pd.concat(dfs, ignore_index=True)
    return fr[fr.config_hash == h].reset_index(drop=True)


def misaligned_pairs(frames: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Cặp (tid, src) có diff nền > factor × median val, tính riêng cho nhóm fake và nhóm reenc."""
    fk = frames[frames.src.isin(tuple(cfg.methods) + ("reenc",)) & frames.keep]
    g = fk.groupby(["tid", "subset", "src"]).bg_de_median.median().reset_index()
    out = []
    for is_re in (False, True):
        gg = g[(g.src == "reenc") == is_re]
        ref = gg[gg.subset == "val"].bg_de_median.median()
        if not np.isfinite(ref):
            ref = gg.bg_de_median.median()
        out.append(gg[gg.bg_de_median > cfg.bg_misalign_factor * max(ref, 1e-6)])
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


def choose_c(cfg: Config, tau: float, frames_val: pd.DataFrame) -> tuple:
    assert_val_only(frames_val, "choose_c")
    k = np.ones((3, 3), np.uint8)
    num = {c: 0 for c in cfg.boundary_c_grid}
    den = 0
    for _, _, _, _, pr, pf, de in _samples(cfg, frames_val, "select: chọn c (val)"):
        dm = dm_mask(de, tau, cfg.de_scale)
        edge = dm & ~cv2.erode(dm.astype(np.uint8), k).astype(bool)
        n = int(edge.sum())
        if n == 0:
            continue
        den += n
        for c in cfg.boundary_c_grid:
            band = region_mask(build_regions(pr, pf, EYE_DIST_336, c, cfg).labels, "boundary")
            num[c] += int((edge & band).sum())
    recall = {c: (num[c] / den if den else 0.0) for c in cfg.boundary_c_grid}
    return pick_c(recall), {str(c): v for c, v in recall.items()}


C_RECALL_FRAC = 0.90


def pick_c(recall: dict) -> float:
    """c nhỏ nhất có recall cạnh D_m trong dải ≥ 90% recall của c lớn nhất.

    Dải lồng nhau theo c nên "tối đa recall" luôn chọn c lớn nhất (suy biến; sửa sau review cuối 09/11).
    """
    cs = sorted(recall)
    top = recall[cs[-1]]
    for c in cs:
        if recall[c] >= C_RECALL_FRAC * top:
            return float(c)
    return float(cs[-1])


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


def decide_cells(cells_val: pd.DataFrame, cfg: Config) -> ValidCells:
    assert_val_only(cells_val, "decide_cells")
    ok = cells_val[~cells_val.lost & (cells_val.geo_iou >= cfg.geo_iou_min)]  # frame lệch hình học không tính
    med = ok.groupby(["region", "method"]).o_r.median()
    valid, empty, flags, r4, medd = [], [], {}, [], {}
    for r in REGIONS:
        for m in cfg.methods:
            v = float(med.get((r, m), 0.0))
            medd[f"{r}|{m}"] = v
            good = v >= cfg.o_r_min
            if good and r == "boundary":
                cm = cells_val[(cells_val.region == "boundary") & (cells_val.method == m)]
                frac = float((cm.contour_out_frac > cfg.r4_contour_out).mean()) if len(cm) else 0.0
                if frac > cfg.r4_frame_frac:
                    r4.append((r, m))
                    good = False
            if good:
                valid.append((r, m))
                if m == "NT" and r != "mouth":
                    flags[f"{r}|{m}"] = ["rerender_only"]
            else:
                empty.append((r, m))
    return ValidCells(valid=valid, empty=empty, flags=flags, r4_excluded=r4, median_o_r=medd)


def decide_and_check(cells_val: pd.DataFrame, cfg: Config) -> ValidCells:
    v = decide_cells(cells_val, cfg)
    _, meta = build(cfg.seed, cfg.n_squares, v.empty)
    if meta["n_holdable"] < cfg.min_holdable:
        raise SelectionError(f"Chỉ {meta['n_holdable']} ô giữ lại được (< {cfg.min_holdable}); "
                             "dừng nhánh FF++ theo luật đặt trước.")
    return v


def _report(cfg, out, tau, c, c_scores, mis, cells_val, v, b2, meta=None, stopped=False) -> str:
    lines = ["# Báo cáo select (P4)", ""]
    if stopped:
        lines += [f"> **DỪNG:** chỉ {meta['n_holdable']} ô holdable (< min_holdable = {cfg.min_holdable}). "
                  "Không ghi split; render/train sẽ từ chối chạy.", ""]
    lines += [f"- τ = {tau:.3f} ΔE (phân vị {cfg.tau_percentile} nền, val)",
              f"- c = {c} (điểm B4: {c_scores})", f"- Ô hợp lệ: {len(v.valid)}; ô rỗng: {len(v.empty)}; "
              f"loại theo R4: {v.r4_excluded}"]
    if meta is not None:
        lines += [f"- Ô holdable: {meta['n_holdable']}; method luôn seen: {meta['always_seen_methods']}; "
                  f"vùng luôn seen: {meta['always_seen_regions']}"]
    grid = pd.Series(v.median_o_r).rename_axis("cell").reset_index(name="o_r")
    grid[["region", "method"]] = grid.cell.str.split("|", expand=True)
    g = grid.pivot(index="region", columns="method", values="o_r").reindex(index=list(REGIONS),
                                                                             columns=list(cfg.methods)).round(2)
    lines += ["", f"## B0. Median o_r theo ô (ô hợp lệ khi ≥ {cfg.o_r_min})", "", to_md(g.reset_index()), ""]
    if not cells_val.empty:
        ok = cells_val[~cells_val.lost]
        b1 = ok.groupby(["method", "region"]).agg(o_r_mean=("o_r", "mean"), area_px=("area_px", "mean")).reset_index()
        lines += ["## B1. Độ phủ D_m theo (method, vùng)", "", to_md(b1), ""]
        q = ok.groupby(["region", "method"]).o_r.quantile([0.25, 0.5, 0.75]).unstack().reset_index()
        q.columns = ["region", "method", "q25", "median", "q75"]
        lines += ["## B3. o_r (median, IQR)", "", to_md(q), ""]
        b5 = cells_val.drop_duplicates(["tid", "frame_idx", "method"]).groupby("method").dm_out_hull_frac.mean()
        lines += ["## B5. Tỉ lệ D_m ngoài hull", "", to_md(b5.reset_index()), ""]
        nl = cells_val[~cells_val.lost]
        g = nl.groupby(["region", "method"]).geo_iou.agg(
            q25=lambda x: x.quantile(0.25), median="median",
            drop_frac=lambda x: float((x < cfg.geo_iou_min).mean())).reset_index()
        lines += [f"## B8. Khớp hình học geo_iou (ngưỡng {cfg.geo_iou_min}; drop_frac = tỉ lệ frame bị loại)", "",
                  to_md(g), ""]
    lines += ["## B2. Ảnh ΔE trung bình theo method", ""] + [f"- `select/b2_mean_de_{m}.png`" for m in sorted(b2)] + [""]
    lines += ["## B4. Chọn c", "", to_md(pd.DataFrame({"c": list(c_scores), "edge_in_band": list(c_scores.values())})), ""]
    lines += ["## B6. Cặp (video, method) lệch hàng", "", to_md(mis) if len(mis) else "(không có)", ""]
    lines += ["## B7. Overlay kiểm tay", "", "- `select/overlays/*.png`", ""]
    return "\n".join(lines)


def run_select(cfg: Config) -> ValidCells:
    out = Path(cfg.out_root)
    sel = out / "select"
    frames = load_frames(cfg)
    progress.phase("select", "kiểm cặp (video, method) lệch hàng")
    mis = misaligned_pairs(frames, cfg)
    write_json_atomic([[t, m] for t, m in zip(mis.tid, mis.method)], sel / "misaligned.json")
    fr = _drop_pairs(frames, mis)
    fr_val = fr[fr.subset == "val"]
    progress.phase("select", "tính τ trên val")
    tau = compute_tau(fr_val, cfg)
    write_json_atomic({"tau": tau, "percentile": cfg.tau_percentile}, sel / "tau.json")
    progress.phase("select", f"τ = {tau:.3f}; chọn c trên val")
    c, c_scores = choose_c(cfg, tau, fr_val)
    write_json_atomic({"c": c, "scores": c_scores}, sel / "boundary_c.json")
    b2: dict = {}
    progress.phase("select", f"c = {c}; tính ô cho mọi mẫu (train/val/test)")
    cells = compute_cells(cfg, tau, c, fr, b2=b2)
    cells["config_hash"] = stage_hash(cfg, "select")
    write_parquet_atomic(cells, sel / "cells.parquet")
    cells_val = cells[cells.subset == "val"]
    v = decide_cells(cells_val.drop(columns=["config_hash"]), cfg)
    splits, meta = build(cfg.seed, cfg.n_squares, v.empty)
    stopped = meta["n_holdable"] < cfg.min_holdable
    # ghi quyết định + báo cáo CẢ KHI dừng (để chẩn đoán); render/train từ chối đọc khi stopped
    write_json_atomic({**v.to_json(), "n_holdable": meta["n_holdable"], "holdable": meta["holdable"],
                       "always_seen_methods": meta["always_seen_methods"],
                       "always_seen_regions": meta["always_seen_regions"], "stopped": stopped},
                      sel / "valid_cells.json")
    if not stopped:
        write_splits(splits, meta, out / "splits")
    for m, (acc, n) in b2.items():
        img = acc / max(n, 1)
        write_png(sel / f"b2_mean_de_{m}.png", np.clip(img / max(img.max(), 1e-6) * 255, 0, 255).astype(np.uint8))
    progress.phase("select", "vẽ overlay kiểm tay")
    _overlays(cfg, fr_val, tau, c, sel / "overlays")
    (sel / "report.md").write_text(_report(cfg, out, tau, c, c_scores, mis, cells_val, v, b2, meta, stopped),
                                   encoding="utf-8")
    if stopped:
        raise SelectionError(f"Chỉ {meta['n_holdable']} ô giữ lại được (< {cfg.min_holdable}); dừng nhánh FF++ "
                             f"theo luật đặt trước. Xem {sel / 'report.md'}")
    return v


def _overlays(cfg, fr_val, tau, c, odir: Path, n_videos: int = 20) -> None:
    real = fr_val[(fr_val.src == "real") & fr_val.keep]
    for tid in sorted(real.tid.unique())[:n_videos]:
        f = int(real[real.tid == tid].frame_idx.min())
        d = target_dir(cfg, tid)
        img = read_png(d / "crops" / f"{f:05d}_real.png", cv2.IMREAD_COLOR)
        pr = read_png(d / "parse" / f"{f:05d}_real.png", cv2.IMREAD_UNCHANGED)
        for m in fr_val[(fr_val.tid == tid) & (fr_val.frame_idx == f) & fr_val.src.isin(cfg.methods)].src:
            pf = read_png(d / "parse" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
            de = read_png(d / "de" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
            labels = build_regions(pr, pf, EYE_DIST_336, c, cfg).labels
            write_png(odir / f"{tid}_{f:05d}_{m}.png", draw_regions(img, labels, dm_mask(de, tau, cfg.de_scale)))
