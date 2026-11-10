"""P5–P6 cho val/test: render ảnh cố định (seed tất định) + manifest nhãn L0–L3 và text.

Trạng thái: chưa chạy thử trên FF++.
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
from .composite import composite, item_seed, jpeg_bytes, pick_borrowed_method, sample_sigma_q
from .config import Config, stage_hash
from .diff import dm_mask
from .extract import target_dir
from .guards import assert_subset
from .io_utils import atomic_write_bytes, read_png, write_parquet_atomic
from .labels import PLURAL, REGION_NAME, XID_SENTENCE, region_labels, template_text
from .regions import REGIONS, build_regions, geo_iou, region_mask
from .select_cells import SelectionError, StaleArtifactError, load_frames
from .video import keep_evenly


def _load_select(cfg: Config) -> dict:
    sel = Path(cfg.out_root) / "select"
    rd = lambda n: json.loads((sel / n).read_text(encoding="utf-8"))  # noqa: E731
    vc = rd("valid_cells.json")
    if vc.get("stopped"):
        raise SelectionError("select đã dừng (quá ít ô holdable); xem select/report.md trước khi render/train")
    cells = pd.read_parquet(sel / "cells.parquet")
    want = stage_hash(cfg, "select")
    if len(cells) and not (cells.config_hash == want).all():
        raise StaleArtifactError(f"select/ được tạo với config khác (hash {cells.config_hash.iloc[0]} ≠ {want}); "
                                 "chạy lại select trước khi render/train")
    return {"tau": rd("tau.json")["tau"], "c": rd("boundary_c.json")["c"],
            "valid": [tuple(x) for x in vc["valid"]], "flags": vc.get("flags", {}),
            "misaligned": {tuple(x) for x in rd("misaligned.json")},
            "cells": cells}


def render_subset(cfg: Config, subset: str) -> Path:
    assert_subset(subset, {"val", "test"}, "render")
    S = _load_select(cfg)
    h = stage_hash(cfg, "render")
    out = Path(cfg.out_root) / "eval" / subset
    shutil.rmtree(out, ignore_errors=True)
    frames = load_frames(cfg)
    fr = frames[(frames.subset == subset) & frames.keep]
    cells = S["cells"][S["cells"].subset == subset].set_index(["tid", "frame_idx", "method", "region"])
    rows, skipped, xrows = [], [], []
    # donor cho XID: chỉ video real cùng tập con (val với val, test với test) — không rò giữa các split
    donors = {t: sorted(int(x) for x in fr[(fr.tid == t) & (fr.src == "real")].frame_idx) for t in sorted(fr.tid.unique())}

    def skip(tid, f, kind, r, m, why):
        skipped.append(dict(tid=tid, frame_idx=f, kind=kind, region=r, method=m, reason=why))

    def emit(tid, f, kind, r, m, bm, img, sigma, q, orv, flags, l1, text, dest=None, **extra):
        rel = Path("eval") / subset / "images" / f"{tid}_{f:05d}_{kind}_{r or 'none'}_{m or 'none'}.jpg"
        atomic_write_bytes(Path(cfg.out_root) / rel, jpeg_bytes(img, q))
        (rows if dest is None else dest).append(dict(
            path=rel.as_posix(), tid=tid, subset=subset, frame_idx=f, kind=kind, region=r, method=m,
            borrowed_method=bm, sigma=sigma, q=q, o_r=orv, flags=json.dumps(flags), l1=json.dumps(l1),
            text=json.dumps(text), config_hash=h, **extra))

    pb = progress.bar(sorted(fr.tid.unique()), desc=f"render {subset}", unit="target")
    for tid in pb:
        ft = fr[fr.tid == tid]
        keep = sorted(ft[ft.src == "real"].frame_idx.unique())
        if subset == "val":
            keep = keep_evenly(keep, cfg.n_val_render)
        d = target_dir(cfg, tid)
        for f in keep:
            f = int(f)
            present = sorted(set(ft[(ft.frame_idx == f) & ft.src.isin(cfg.methods)].src))
            usable = [m for m in present if (tid, m) not in S["misaligned"]]
            real = read_png(d / "crops" / f"{f:05d}_real.png", cv2.IMREAD_COLOR)
            pr = read_png(d / "parse" / f"{f:05d}_real.png", cv2.IMREAD_UNCHANGED)
            lab_real = build_regions(pr, pr, EYE_DIST_336, S["c"], cfg).labels
            rng = np.random.default_rng(item_seed(tid, f, "real", "render"))
            _, q = sample_sigma_q(rng, EYE_DIST_336, cfg)
            l1 = region_labels(lab_real, np.zeros(real.shape[:2], np.float32), None, "pristine", cfg)
            text = template_text(None, None, [r for r in REGIONS if l1[r] == "pristine"])
            emit(tid, f, "real", None, None, None, real, np.nan, q, np.nan, [], l1, text)
            cache = {}

            def load(m):
                if m not in cache:
                    cache[m] = (read_png(d / "crops" / f"{f:05d}_{m}.png", cv2.IMREAD_COLOR),
                                read_png(d / "parse" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED),
                                read_png(d / "de" / f"{f:05d}_{m}.png", cv2.IMREAD_UNCHANGED))
                return cache[m]

            def cell_ok(m, r, kind):
                if m not in present:
                    skip(tid, f, kind, r, m, "method_missing"); return None  # noqa: E702
                if m not in usable:
                    skip(tid, f, kind, r, m, "misaligned"); return None  # noqa: E702
                c = cells.loc[(tid, f, m, r)]
                if bool(c.lost):
                    skip(tid, f, kind, r, m, "region_lost"); return None  # noqa: E702
                if float(c.o_r) < cfg.o_r_min:
                    skip(tid, f, kind, r, m, "low_o_r"); return None  # noqa: E702
                if float(c.geo_iou) < cfg.geo_iou_min:
                    skip(tid, f, kind, r, m, "geo_mismatch"); return None  # noqa: E702
                return float(c.o_r)

            for r, m in S["valid"]:
                orv = cell_ok(m, r, "fake")
                if orv is None:
                    continue
                src, pf, de = load(m)
                rng = np.random.default_rng(item_seed(tid, f, f"{r}|{m}", "render"))
                sigma, q = sample_sigma_q(rng, EYE_DIST_336, cfg)
                labels = build_regions(pr, pf, EYE_DIST_336, S["c"], cfg).labels
                img, M = composite(real, src, region_mask(labels, r), dm_mask(de, S["tau"], cfg.de_scale), sigma, None)
                l1 = region_labels(labels, M, r, m, cfg)
                text = template_text(r, m, [x for x in REGIONS if l1[x] == "pristine"])
                emit(tid, f, "fake", r, m, None, img, sigma, q, orv, S["flags"].get(f"{r}|{m}", []), l1, text)

            reenc = read_png(d / "crops" / f"{f:05d}_reenc.png", cv2.IMREAD_COLOR)
            for r in REGIONS:
                rng = np.random.default_rng(item_seed(tid, f, f"{r}|a0ff", "render"))
                if (tid, "reenc") in S["misaligned"]:
                    skip(tid, f, "a0ff", r, None, "misaligned")
                    continue
                if not usable:
                    skip(tid, f, "a0ff", r, None, "method_missing")
                    continue
                bm = pick_borrowed_method(rng, usable)
                orv = cell_ok(bm, r, "a0ff")
                if orv is None:
                    continue
                _, pf, de = load(bm)
                sigma, q = sample_sigma_q(rng, EYE_DIST_336, cfg)
                labels = build_regions(pr, pf, EYE_DIST_336, S["c"], cfg).labels
                img, M = composite(real, reenc, region_mask(labels, r), dm_mask(de, S["tau"], cfg.de_scale), sigma, None)
                l1 = region_labels(labels, M, r, "a0ff", cfg)
                text = template_text(None, None, [x for x in REGIONS if l1[x] == "pristine"])
                emit(tid, f, "a0ff", r, None, bm, img, sigma, q, orv, [], l1, text)

            # Đối chứng XID: bộ phận r lấy từ người real khác (đường nối + lệch hình học/màu, không có generator)
            others = [t for t in donors if t != tid and donors[t]]
            for r in REGIONS:
                rng = np.random.default_rng(item_seed(tid, f, f"{r}|xid", "render"))
                if not usable:
                    skip(tid, f, "xid", r, None, "method_missing")
                    continue
                bm = pick_borrowed_method(rng, usable)
                orv = cell_ok(bm, r, "xid")
                if orv is None:
                    continue
                _, pf, de = load(bm)
                hit = None
                for _ in range(cfg.xid_max_tries if others else 0):
                    dt = others[int(rng.integers(0, len(others)))]
                    df_ = donors[dt][int(rng.integers(0, len(donors[dt])))]
                    dd = target_dir(cfg, dt)
                    pdn = read_png(dd / "parse" / f"{df_:05d}_real.png", cv2.IMREAD_UNCHANGED)
                    g = geo_iou(pr, pdn, r)
                    if g >= cfg.geo_iou_min and not build_regions(pr, pdn, EYE_DIST_336, S["c"], cfg).lost[r]:
                        hit = (dt, df_, pdn, g)
                        break
                if hit is None:
                    skip(tid, f, "xid", r, None, "no_donor")
                    continue
                dt, df_, pdn, g = hit
                donor = read_png(target_dir(cfg, dt) / "crops" / f"{df_:05d}_real.png", cv2.IMREAD_COLOR)
                sigma, q = sample_sigma_q(rng, EYE_DIST_336, cfg)
                labels = build_regions(pr, pdn, EYE_DIST_336, S["c"], cfg).labels
                img, M = composite(real, donor, region_mask(labels, r), dm_mask(de, S["tau"], cfg.de_scale), sigma, None)
                l1 = region_labels(labels, M, r, "xid", cfg)
                name = REGION_NAME[r][0].upper() + REGION_NAME[r][1:]
                text = {"sentence": XID_SENTENCE.format(name=name, verb="come" if r in PLURAL else "comes"),
                        "negatives": [], "method": None, "mechanism": "xid"}
                emit(tid, f, "xid", r, None, bm, img, sigma, q, orv, [], l1, text, dest=xrows,
                     donor_tid=dt, donor_frame=df_, geo_iou=g)

        pb.set_postfix_str(f"ảnh={len(rows) + len(xrows)} skip={len(skipped)}", refresh=False)
    pb.close()
    man = out / "manifest.parquet"
    write_parquet_atomic(pd.DataFrame(rows), man)
    write_parquet_atomic(pd.DataFrame(xrows), out / "manifest_xid.parquet")
    write_parquet_atomic(pd.DataFrame(skipped, columns=["tid", "frame_idx", "kind", "region", "method", "reason"]),
                         out / "skipped.parquet")
    return man
