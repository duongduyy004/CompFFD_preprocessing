"""Unit test cho `preprocessing/build_rep_eval.py` (video tổng hợp nhỏ, detector và FaceParser giả).

Kiểm rằng rep_val/rep_test đi qua đúng pipeline `build_aug_target` của train: cắt fake theo hộp crop của real,
bỏ cặp lệch pha (lag), seed tag riêng theo split, không ghi đè raw.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
import pytest

import build_rep_eval as bre
import preprocess_ffpp as pp
from test_preprocess_ffpp import FakeDet, FakeParser, make_cfg

PARAMS_SYNTH = {"tau": 2.0, "misaligned_thr": 5.0, "min_mask_frac": 0.005}


def _write_video(path, n, *, rect: bool, shift: int = 0, size: int = 128):
    """Video gray-ramp 4*i; fake = real (lệch `shift` frame) + hình chữ nhật sáng/tối vùng miệng."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (size, size))
    for i in range(n):
        g = min(4 * (i + shift), 255)
        fr = np.full((size, size, 3), g, np.uint8)
        if rect:
            fr[80:96, 48:80] = 255 if g < 128 else 0
        w.write(fr)
    w.release()
    return path


def _make_root(tmp_path, split: str, *, lag_nt: bool = False):
    cfg = make_cfg(tmp_path)
    vdir = tmp_path / "videos"
    vdir.mkdir()
    ff = cfg.out_root / "ffpp"
    tid = "901"
    real = pp.Video(tid, tid, split, "real", _write_video(vdir / "real.avi", 60, rect=False))
    fakes = [pp.Video(f"{tid}_999", tid, split, "DF", _write_video(vdir / "DF.avi", 60, rect=True))]
    if lag_nt:
        fakes.append(pp.Video(f"{tid}_998", tid, split, "NT", _write_video(vdir / "NT.avi", 58, rect=True, shift=2)))
    rr = pp.process_raw_video(real, cfg, FakeDet(), ff)
    rows = list(rr.rows)
    for fv in fakes:
        rows += pp.process_raw_video(fv, cfg, FakeDet(), ff).rows
    pd.DataFrame(rows, columns=pp.RAW_COLS).to_parquet(ff / "manifest_raw.parquet", index=False)
    (ff / "params.json").write_text(json.dumps({**PARAMS_SYNTH, "config": pp.config_json(cfg)}), encoding="utf-8")
    return cfg, [real, *fakes], rr


@pytest.mark.parametrize("split", ["val", "test"])
def test_build_rep_eval_uses_train_pipeline(tmp_path, split):
    cfg, vids, rr = _make_root(tmp_path, split)
    ff = cfg.out_root / "ffpp"
    raw_before = {p: p.read_bytes() for p in (ff / "raw").rglob("*.jpg")}
    out_p = bre.build_rep_eval(cfg.out_root, split, parser=FakeParser(), filter_like_rep_filt=False,
                               show_progress=False, frames_per_tid=4, videos=vids)
    df = pd.read_parquet(out_p)
    assert 1 <= len(df) <= 4
    assert set(df.kind) == {"rep"} and set(df.label) == {1} and set(df.method) == {"DF"}
    assert all(p.startswith(f"aug/{split}/rep/DF/901/") for p in df.path)
    assert all((ff / p).exists() for p in df.path) and all((ff / p).exists() for p in df.mask_path)
    assert all(bool(r) for r in df.regions)
    r0 = df.iloc[0]
    assert int(r0.seed) == pp.item_seed("901", int(r0.frame_idx), "DF", f"rep_{split}")
    # Ảnh ghép có cùng kích thước crop real trong manifest_raw (fake cắt theo hộp của real, không resize)
    raw = pd.read_parquet(ff / "manifest_raw.parquet")
    rrow = raw[(raw.method == "real") & (raw.frame_idx == int(r0.frame_idx))].iloc[0]
    assert (int(r0.w), int(r0.h)) == (int(rrow.w), int(rrow.h))
    # Không ghi đè raw
    assert raw_before == {p: p.read_bytes() for p in (ff / "raw").rglob("*.jpg")}


def test_build_rep_eval_drops_lagged_method(tmp_path):
    cfg, vids, _ = _make_root(tmp_path, "test", lag_nt=True)
    out_p = bre.build_rep_eval(cfg.out_root, "test", parser=FakeParser(), filter_like_rep_filt=False,
                               show_progress=False, frames_per_tid=4, videos=vids)
    df = pd.read_parquet(out_p)
    assert set(df.method) == {"DF"}  # NT lệch pha 2 frame bị loại như ở train


def test_build_rep_eval_rejects_train(tmp_path):
    cfg, vids, _ = _make_root(tmp_path, "val")
    with pytest.raises(ValueError, match="split"):
        bre.build_rep_eval(cfg.out_root, "train", parser=FakeParser(), show_progress=False, videos=vids)


def test_build_aug_target_eval_split_requires_flag(tmp_path):
    cfg, vids, rr = _make_root(tmp_path, "val")
    real, fakes = vids[0], {v.method: v for v in vids[1:]}
    with pytest.raises(pp.GateError, match="train"):
        pp.build_aug_target("901", real, fakes, rr.keep, rr.dets, cfg, FakeParser(), PARAMS_SYNTH, tmp_path / "o")
