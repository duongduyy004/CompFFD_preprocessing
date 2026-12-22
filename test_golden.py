"""Đầu ra phải trùng từng byte với code v2 (`preprocess_ffpp.py`) trên cây tổng hợp có các ca khó."""
import sys

import numpy as np
import pandas as pd
import pytest

import celebdf
import common as C
import ffpp_raw
from _golden_tree import GoldenDet, GoldenParser, build_tree, params_core


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    ppf = pytest.importorskip("preprocess_ffpp")
    t = build_tree(tmp_path_factory.mktemp("golden"))
    args = ["--config", str(t.cfg), "--no-progress"]
    assert ppf.main([*args, "--celebdf-keep-all"], det=GoldenDet(ppf.FaceDet), parser=GoldenParser()) == 0
    old = t.out.rename(t.root / "old")
    assert ffpp_raw.main(args, det=GoldenDet(C.FaceDet)) == 0
    assert celebdf.main(args, det=GoldenDet(C.FaceDet)) == 0
    return old, t.out


def files(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def same_files(a, b, min_n):
    fa, fb = files(a), files(b)
    assert len(fa) >= min_n and fa.keys() == fb.keys()
    assert [k for k in fa if fa[k] != fb[k]] == []


def test_golden_raw(runs):
    old, new = (r / "ffpp" for r in runs)
    same_files(old / "raw", new / "raw", 400)
    a, b = (pd.read_parquet(d / "manifest_raw.parquet") for d in (old, new))
    pd.testing.assert_frame_equal(a.drop(columns="eye_dist"), b.drop(columns="eye_dist"), check_exact=True)
    np.testing.assert_allclose(b.eye_dist, a.eye_dist, rtol=1e-6)  # v2 ghi float32, bản mới float64
    d = pd.read_parquet(old / "drops.parquet")
    d = d[d.kind == ""].reset_index(drop=True)
    pd.testing.assert_frame_equal(d, pd.read_parquet(new / "drops.parquet"), check_exact=True)
    assert {"no_face", "second_face", "small_face", "yaw", "too_few_frames"} <= set(d.reason)  # cây phủ đủ ca


def test_golden_celebdf(runs):
    old, new = runs[0] / "celebdf_full", runs[1] / "celebdf"
    same_files(old / "test", new / "test", 30)
    for n in ("manifest.parquet", "drops.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(old / n), pd.read_parquet(new / n), check_exact=True)
    assert pd.read_parquet(new / "manifest.parquet").video_id.nunique() == 6
