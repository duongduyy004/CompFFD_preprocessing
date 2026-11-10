"""Bước trích theo target (P0–P3): giải mã real + 5 fake một lần, chỉ lưu số đo thô.

Trạng thái: chưa chạy thử trên FF++.
Ra: targets/<tid>/{crops,parse,de}/*.png và frames.parquet (ghi CUỐI = dấu hoàn thành).
"""
from __future__ import annotations

import shutil
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from .align import choose_primary, estimate_yaw_deg, similarity_to_template, warp, warp_valid
from .config import Config, stage_hash
from .diff import bg_hist, decode_de, delta_e, encode_de
from . import progress
from .io_utils import write_json_atomic, write_parquet_atomic, write_png
from .pairs import Target
from .regions import background_mask, face_hull
from .video import count_frames, keep_evenly, read_frames, reencode_x264, select_candidates

SRCS = ("real", "reenc", "DF", "F2F", "FS", "NT", "FSh")


class ExtractResult(NamedTuple):
    tid: str
    status: str  # done | skipped | dropped | failed
    n_frames: int
    reason: str


def target_dir(cfg: Config, tid: str) -> Path:
    return Path(cfg.out_root) / "targets" / tid


def _row(t: Target, f: int, src: str, h: str, **kw) -> dict:
    base = dict(tid=t.tid, subset=t.subset, frame_idx=int(f), src=src, det_score=np.nan, face_px=np.nan,
                yaw=np.nan, n_faces=-1, bg_de_median=np.nan, bg_de_hist=[], valid_px_frac=np.nan,
                keep=False, drop_reason="", config_hash=h)
    base.update(kw)
    return base


def extract_target(t: Target, cfg: Config, detector, parser, *, reencoder=reencode_x264,
                   force: bool = False) -> ExtractResult:
    d = target_dir(cfg, t.tid)
    h = stage_hash(cfg, "extract")
    fp = d / "frames.parquet"
    if fp.exists() and not force:
        old = pd.read_parquet(fp, columns=["config_hash"])
        if len(old) and (old.config_hash == h).all():
            return ExtractResult(t.tid, "skipped", 0, "")
        return ExtractResult(t.tid, "failed", 0, "config_hash_mismatch")
    if force and d.exists():
        for sub in ("crops", "parse", "de"):
            shutil.rmtree(d / sub, ignore_errors=True)

    methods = [m for m in cfg.methods if m in t.fakes]
    n_real = count_frames(t.real_path)
    n_usable = min([n_real] + [count_frames(t.fakes[m]) for m in methods])
    cands = select_candidates(n_usable, cfg.n_candidates)

    real_c = read_frames(t.real_path, cands)
    rows, ok_info = [], {}
    for f in cands:
        dets = detector.detect(real_c[f])
        main, why = choose_primary(dets, cfg)
        kw = dict(n_faces=len(dets))
        if main is not None:
            yaw = estimate_yaw_deg(main.kps)
            x1, y1, x2, y2 = main.box
            kw.update(det_score=float(main.score), face_px=float(min(x2 - x1, y2 - y1)), yaw=yaw)
            if abs(yaw) > cfg.max_yaw_deg:
                why = "yaw"
        if why == "ok":
            ok_info[f] = main
        rows.append((f, kw, why))

    keep = keep_evenly([f for f, _, w in rows if w == "ok"], cfg.n_keep)
    keep_set = set(keep)
    if len(keep) < cfg.min_keep:
        out = [_row(t, f, "real", h, drop_reason=(w if w != "ok" else "too_few_frames"), **kw) for f, kw, w in rows]
        write_parquet_atomic(pd.DataFrame(out), fp)
        return ExtractResult(t.tid, "dropped", 0, "too_few_frames")

    tmp = d / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    reenc_path = tmp / "reenc.mp4"
    reencoder(t.real_path, reenc_path, cfg.crf)
    n_re = count_frames(reenc_path)
    if n_re != n_real:
        raise RuntimeError(f"Video reenc có {n_re} frame, real có {n_real}: lệch chỉ số frame, không dùng được làm nguồn A0-FF")
    frames = {"real": {f: real_c[f] for f in keep}, "reenc": read_frames(reenc_path, keep)}
    for m in methods:
        frames[m] = read_frames(t.fakes[m], keep)
    srcs = ["real", "reenc"] + methods

    out = []
    for f, kw, w in rows:
        if f not in keep_set:
            out.append(_row(t, f, "real", h, drop_reason=(w if w != "ok" else "not_selected"), **kw))
            continue
        M = similarity_to_template(ok_info[f].kps)
        crops = {s: warp(frames[s][f], M, cfg.crop_size) for s in srcs}
        valid = warp_valid(frames["real"][f].shape, M, cfg.crop_size)
        vfrac = float(valid.mean())
        parse_srcs = ["real"] + methods
        parses = dict(zip(parse_srcs, parser.parse([crops[s] for s in parse_srcs])))
        bg = background_mask(face_hull(parses["real"]), valid, cfg)
        for s in srcs:
            write_png(d / "crops" / f"{f:05d}_{s}.png", crops[s])
        for s in parse_srcs:
            write_png(d / "parse" / f"{f:05d}_{s}.png", parses[s])
        out.append(_row(t, f, "real", h, keep=True, valid_px_frac=vfrac, **kw))
        for s in srcs[1:]:
            u8 = encode_de(delta_e(crops[s], crops["real"], cfg.de_blur_sigma), cfg.de_scale)
            write_png(d / "de" / f"{f:05d}_{s}.png", u8)
            vals = decode_de(u8[bg], cfg.de_scale)
            out.append(_row(t, f, s, h, keep=True, valid_px_frac=vfrac,
                            bg_de_median=float(np.median(vals)) if vals.size else np.nan,
                            bg_de_hist=bg_hist(u8, bg).tolist()))
    shutil.rmtree(tmp, ignore_errors=True)
    write_parquet_atomic(pd.DataFrame(out), fp)
    err = d / "error.json"
    if err.exists():
        err.unlink()
    return ExtractResult(t.tid, "done", len(keep), "")


def _run_one(args) -> ExtractResult:
    t, cfg, detector_factory, parser_factory, reencoder, force, skip_failed = args
    d = target_dir(cfg, t.tid)
    if skip_failed and (d / "error.json").exists():
        return ExtractResult(t.tid, "skipped", 0, "previous_error")
    try:
        return extract_target(t, cfg, detector_factory(), parser_factory(), reencoder=reencoder, force=force)
    except Exception as e:  # cô lập lỗi theo target
        write_json_atomic({"stage": "extract", "type": type(e).__name__, "message": str(e),
                           "traceback": traceback.format_exc()}, d / "error.json")
        shutil.rmtree(d / "_tmp", ignore_errors=True)
        return ExtractResult(t.tid, "failed", 0, f"{type(e).__name__}: {e}")


def run_extract(cfg: Config, targets: list, detector_factory, parser_factory, *, workers: int = 1,
                reencoder=reencode_x264, force: bool = False, skip_failed: bool = False) -> pd.DataFrame:
    jobs = [(t, cfg, detector_factory, parser_factory, reencoder, force, skip_failed) for t in targets]
    res: list = [None] * len(jobs)
    counts: Counter = Counter()
    with progress.bar(total=len(jobs), desc="extract", unit="target") as pb:
        def note(i: int, r: ExtractResult) -> None:
            res[i] = r  # giữ thứ tự đầu vào dù worker xong không theo thứ tự
            counts[r.status] += 1
            pb.set_postfix_str(" ".join(f"{k}={counts[k]}" for k in ("done", "skipped", "dropped", "failed")),
                               refresh=False)
            pb.update(1)

        if workers <= 1:
            for i, j in enumerate(jobs):
                note(i, _run_one(j))
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run_one, j): i for i, j in enumerate(jobs)}
                for fu in as_completed(futs):
                    note(futs[fu], fu.result())
    return pd.DataFrame([r._asdict() for r in res])
