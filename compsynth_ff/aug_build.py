"""Sinh ffpp_aug/train (spec augmentation can_bang_duong_noi §3; T1–T7 trong chot_preprocessing 11/11).

Trạng thái: chưa chạy thử trên FF++.
Mỗi frame keep f của video TRAIN, mỗi biến thể k ∈ [0, aug_k), rng = item_seed(tid, f, k, "aug"):
- rep  (nhãn fake): M ⊙ F_m + (1−M) ⊙ R_f;   M = soft_mask(erode(M₀)), M₀ = (vùng bốc) ∩ D_m.
- seam (nhãn real): M′ ⊙ R_{f+δ} + (1−M′) ⊙ R_f; R_{f+δ} = frame real lân cận, căn bằng ma trận của frame f;
  M′ cùng bộ bốc (method m′, vùng độc lập), cùng phân phối r, blur, q.
Mỗi ảnh nén JPEG đúng một lần. Thứ tự tiêu thụ rng cố định (xem _variant).
"""
from __future__ import annotations

import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import progress
from .align import warp, warp_valid
from .aug_blend import paste, soft_mask
from .composite import item_seed, jpeg_bytes
from .config import Config, stage_hash
from .diff import delta_e
from .extract import target_dir
from .io_utils import atomic_write_bytes, read_png, write_json_atomic, write_parquet_atomic, write_png
from .realign import load_align
from .regions import background_mask, face_hull, geo_iou
from .sampler import CellIndex, build_m0, erode_mask, sample_plan
from .select_cells import load_frames, load_select
from .video import count_frames, read_frames

COLS = ["kind", "tid", "frame_idx", "k", "method", "regions", "k_reg", "m0_frac", "r", "blur1", "blur2_k",
        "blur2_sigma", "eroded", "delta", "delta_flipped", "tries", "de_bg", "geo_min", "ref_de", "q", "skipped",
        "path", "mask_path", "seed", "config_hash"]


def aug_root(cfg: Config) -> Path:
    return Path(cfg.out_root) / "ffpp_aug"


def _row(kind, tid, f, k, seed, h, **kw) -> dict:
    d = dict(kind=kind, tid=tid, frame_idx=int(f), k=int(k), method="", regions="", k_reg=0, m0_frac=np.nan,
             r=np.nan, blur1=0, blur2_k=0, blur2_sigma=np.nan, eroded=False, delta=0, delta_flipped=False, tries=0,
             de_bg=np.nan, geo_min=np.nan, ref_de=np.nan, q=0,
             skipped="", path="", mask_path="", seed=int(seed), config_hash=h)
    d.update(kw)
    return d


def _finish(cfg, kind, tid, f, k, base, src, m0, rng, seed, h, extra) -> dict:
    """erode → soft_mask → q → paste → JPEG; ghi ảnh + mask. Thứ tự rng: erode, soft_mask, q."""
    m0e, eroded = erode_mask(m0, rng, cfg)
    M, pr = soft_mask(m0e, rng, cfg)
    q = int(rng.integers(cfg.jpeg_q[0], cfg.jpeg_q[1] + 1))
    name = f"{tid}_{f:05d}_k{k}"
    rel = Path("ffpp_aug") / "train" / kind / f"{name}.jpg"
    mrel = Path("ffpp_aug") / "train" / "masks" / f"{kind}_{name}.png"
    atomic_write_bytes(Path(cfg.out_root) / rel, jpeg_bytes(paste(base, src, M), q))
    write_png(Path(cfg.out_root) / mrel, (m0e.astype(np.uint8) * 255))
    return _row(kind, tid, f, k, seed, h, m0_frac=float(m0e.mean()), r=pr["r"], blur1=pr["blur1"],
                blur2_k=pr["blur2_k"], blur2_sigma=pr["blur2_sigma"], eroded=bool(eroded), q=q,
                path=rel.as_posix(), mask_path=mrel.as_posix(), **extra)


def _plan_meta(plan) -> dict:
    return dict(method=plan.method, regions="+".join(plan.regions), k_reg=len(plan.regions))


def _build_target(cfg, t, parser, video_reader, S, index, fr_t, ref_de, h) -> list:
    d = target_dir(cfg, t.tid)
    keep = sorted(int(f) for f in fr_t[(fr_t.src == "real") & fr_t.keep].frame_idx)
    align = load_align(cfg, t.tid)
    n_frames = count_frames(t.real_path)
    lo, hi = cfg.seam_delta
    rows, pending = [], []
    for f in keep:
        present = set(fr_t[(fr_t.frame_idx == f) & fr_t.keep].src) & set(cfg.methods)
        usable = [m for m in cfg.methods if m in present and (t.tid, m) not in S["misaligned"]]
        real = read_png(d / "crops" / f"{f:05d}_real.png", cv2.IMREAD_COLOR)
        pr = read_png(d / "parse" / f"{f:05d}_real.png", cv2.IMREAD_UNCHANGED)
        for k in range(cfg.aug_k):
            seed = item_seed(t.tid, f, k, "aug")
            rng = np.random.default_rng(seed)
            # --- rep: m → plan → (erode, soft_mask, q)
            m = str(usable[int(rng.integers(0, len(usable)))]) if usable else None
            plan = sample_plan(index, t.tid, f, usable, rng, cfg, method=m) if m else None
            if plan is None:
                rows.append(_row("rep", t.tid, f, k, seed, h, method=m or "", skipped="no_mask", ref_de=ref_de))
            else:
                pf = read_png(d / "parse" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
                de = read_png(d / "de" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED)
                m0 = build_m0(pr, pf, de, plan.regions, S["tau"], S["c"], cfg)
                fake = read_png(d / "crops" / f"{f:05d}_{m}.png", cv2.IMREAD_COLOR)
                rows.append(_finish(cfg, "rep", t.tid, f, k, real, fake, m0, rng, seed, h,
                                    {**_plan_meta(plan), "ref_de": ref_de}))
            # --- seam: m′ → plan′ → seam_tries ứng viên δ (đổi dấu nếu ra ngoài video) → (erode, soft_mask, q)
            m2 = str(usable[int(rng.integers(0, len(usable)))]) if usable else None
            plan2 = sample_plan(index, t.tid, f, usable, rng, cfg, method=m2) if m2 else None
            cands = []
            for _ in range(cfg.seam_tries):
                mag = int(rng.integers(lo, hi + 1))
                delta = mag if rng.random() < 0.5 else -mag
                flipped = False
                if not 0 <= f + delta < n_frames:
                    delta, flipped = -delta, True
                cands.append((delta, flipped))
            ok_c = [c for c in cands if 0 <= f + c[0] < n_frames]
            base = dict(delta=cands[0][0], delta_flipped=cands[0][1], ref_de=ref_de)
            if plan2 is None:
                rows.append(_row("seam", t.tid, f, k, seed, h, skipped="no_mask", **base))
            elif not ok_c:
                rows.append(_row("seam", t.tid, f, k, seed, h, skipped="no_neighbor", **_plan_meta(plan2), **base))
            elif f not in align:
                rows.append(_row("seam", t.tid, f, k, seed, h, skipped="realign_mismatch", **_plan_meta(plan2), **base))
            else:
                pending.append((f, k, seed, rng, plan2, cands, real, pr))
    if not pending:
        return rows
    frames = video_reader(t.real_path, sorted({p[0] + c[0] for p in pending for c in p[5]
                                               if 0 <= p[0] + c[0] < n_frames}))
    for f, k, seed, rng, plan2, cands, real, pr in pending:
        M = align[f]
        last = None
        for n_try, (delta, flipped) in enumerate(cands, 1):
            meta = {**_plan_meta(plan2), "delta": delta, "delta_flipped": flipped, "tries": n_try, "ref_de": ref_de}
            img = frames.get(f + delta) if 0 <= f + delta < n_frames else None
            if img is None:
                last = dict(skipped="no_neighbor", **meta)
                continue
            nb = warp(img, M, cfg.crop_size)
            bg = background_mask(face_hull(pr), warp_valid(img.shape, M, cfg.crop_size), cfg)
            de_bg = float(np.median(delta_e(nb, real, cfg.de_blur_sigma)[bg])) if bg.any() else np.inf
            if de_bg > cfg.bg_misalign_factor * ref_de:  # kiểm ΔE trước khi gọi parser (rẻ hơn)
                last = dict(skipped="neighbor_misaligned", de_bg=de_bg, **meta)
                continue
            pn = parser.parse([nb])[0]
            geo_min = float(min(geo_iou(pr, pn, r) for r in plan2.regions))
            if geo_min < cfg.geo_iou_min:
                last = dict(skipped="neighbor_geo", de_bg=de_bg, geo_min=geo_min, **meta)
                continue
            pf = read_png(d / "parse" / f"{f:05d}_{plan2.method}.png", cv2.IMREAD_UNCHANGED)
            de = read_png(d / "de" / f"{f:05d}_{plan2.method}.png", cv2.IMREAD_UNCHANGED)
            m0 = build_m0(pr, pf, de, plan2.regions, S["tau"], S["c"], cfg)
            rows.append(_finish(cfg, "seam", t.tid, f, k, real, nb, m0, rng, seed, h,
                                dict(de_bg=de_bg, geo_min=geo_min, **meta)))
            last = None
            break
        if last is not None:
            rows.append(_row("seam", t.tid, f, k, seed, h, **last))
    return rows


def build_aug(cfg: Config, targets: list, parser_factory, *, video_reader=read_frames) -> Path:
    """Sinh ffpp_aug/train + manifest (ghi lại sau mỗi target để resume). Chỉ video train. Trả đường dẫn manifest."""
    h = stage_hash(cfg, "aug")
    S = load_select(cfg)
    frames = load_frames(cfg)
    ref = frames[(frames.subset == "val") & (frames.src == "reenc") & frames.keep].bg_de_median.median()
    ref_de = float(ref) if np.isfinite(ref) else float(frames[frames.src == "reenc"].bg_de_median.median())
    index = CellIndex.from_cells(S["cells"][S["cells"].subset == "train"], cfg)
    man_p = aug_root(cfg) / "manifest.parquet"
    old = pd.read_parquet(man_p) if man_p.exists() else pd.DataFrame(columns=COLS)
    done = set(old[old.config_hash == h].tid)
    parts = [old[old.tid.isin(done)]] if len(old) else []
    parser = None
    todo = [t for t in targets if t.subset == "train" and (target_dir(cfg, t.tid) / "frames.parquet").exists()]
    for t in progress.bar(todo, desc="build-aug", unit="target"):
        if t.tid in done:
            continue
        parser = parser or parser_factory()
        fr_t = frames[frames.tid == t.tid]
        try:
            rows = _build_target(cfg, t, parser, video_reader, S, index, fr_t, ref_de, h)
        except Exception as e:  # cô lập lỗi theo target
            write_json_atomic({"stage": "build-aug", "type": type(e).__name__, "message": str(e),
                               "traceback": traceback.format_exc()}, target_dir(cfg, t.tid) / "error_build-aug.json")
            continue
        parts.append(pd.DataFrame(rows, columns=COLS))
        write_parquet_atomic(pd.concat(parts, ignore_index=True), man_p)
    man = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    write_parquet_atomic(man, man_p)
    return man_p
