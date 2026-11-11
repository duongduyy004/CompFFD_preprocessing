"""Khôi phục ma trận căn frame real (spec can_bang_duong_noi §3). Dữ liệu giả lập MINH HỌA."""
import numpy as np
import pandas as pd
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector
from compsynth_ff.extract import run_extract, target_dir
from compsynth_ff.pairs import discover_targets
from compsynth_ff.realign import load_align, realign_target, run_realign


@pytest.fixture(scope="module")
def extracted(synth_root, tmp_path_factory):
    from synth import FakeParser

    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("ra"))
    run_extract(cfg, discover_targets(cfg), FakeDetector, FakeParser, reencoder=fake_reenc)
    return cfg


def _t(cfg, tid):
    return {t.tid: t for t in discover_targets(cfg)}[tid]


def test_realign_reproduces_crops(extracted):
    cfg = extracted
    df = realign_target(cfg, _t(cfg, "000"), FakeDetector())
    fr = pd.read_parquet(target_dir(cfg, "000") / "frames.parquet")
    keep = sorted(int(f) for f in fr[(fr.src == "real") & fr.keep].frame_idx)
    assert sorted(df.frame_idx) == keep and df.ok.all()
    al = load_align(cfg, "000")
    assert set(al) == set(keep) and all(m.shape == (2, 3) for m in al.values())
    assert (target_dir(cfg, "000") / "align.parquet").exists()


class _Shifted(FakeDetector):
    def __init__(self, bad_frame_img_id):
        self.n = 0
        self.bad = bad_frame_img_id

    def detect(self, img):
        dets = super().detect(img)
        self.n += 1
        if self.n == self.bad:
            dets = [d._replace(kps=d.kps + 3.0) for d in dets]
        return dets


def test_realign_mismatch_flagged(extracted):
    cfg = extracted
    df = realign_target(cfg, _t(cfg, "001"), _Shifted(2))
    bad = df[~df.ok]
    assert len(bad) == 1 and (bad.reason == "realign_mismatch").all()
    assert df.ok.sum() == len(df) - 1
    assert int(bad.frame_idx.iloc[0]) not in load_align(cfg, "001")


def test_realign_skips_done(extracted, monkeypatch):
    cfg = extracted
    ts = [t for t in discover_targets(cfg) if t.subset == "train"]
    run_realign(cfg, ts, FakeDetector)

    class Boom:
        def detect(self, img):
            raise AssertionError("không được detect lại")

    res = run_realign(cfg, ts, Boom)
    assert set(res.status) == {"skipped"}


def test_realign_records_diff_and_summary(extracted):
    """Final I4: align.parquet ghi max_abs_diff, n_diff_px; tóm tắt tỉ lệ ok và chốt chặn."""
    from compsynth_ff.realign import RealignError, check_realign, realign_summary

    cfg = extracted
    df = realign_target(cfg, _t(cfg, "002"), _Shifted(1))
    assert {"max_abs_diff", "n_diff_px"} <= set(df.columns)
    assert (df[df.ok].max_abs_diff == 0).all() and (df[~df.ok & (df.reason == "realign_mismatch")].n_diff_px > 0).all()
    rate, reasons = realign_summary(cfg, ["002"])
    assert 0 < rate < 1 and reasons.get("realign_mismatch", 0) == 1
    check_realign(0.95)
    with pytest.raises(RealignError):
        check_realign(0.5)


def test_run_realign_isolates_errors(extracted, tmp_path):
    """Final I5: lỗi ở một target → status failed + error.json, target khác vẫn chạy."""
    import dataclasses
    import shutil

    out = tmp_path / "o"
    shutil.copytree(extracted.out_root, out)
    cfg = dataclasses.replace(extracted, out_root=out)
    for p in out.glob("targets/*/align.parquet"):
        p.unlink()
    ts = [t for t in discover_targets(cfg) if t.subset == "train"]
    bad = ts[0].tid

    class Picky(FakeDetector):
        def detect(self, img):
            if Picky.cur == bad:
                raise RuntimeError("MINH HỌA: lỗi detector")
            return super().detect(img)

    import compsynth_ff.realign as R

    orig = R.realign_target

    def wrapped(cfg_, t, det):
        Picky.cur = t.tid
        return orig(cfg_, t, det)

    R.realign_target = wrapped
    try:
        res = run_realign(cfg, ts, Picky)
    finally:
        R.realign_target = orig
    st = dict(zip(res.tid, res.status))
    assert st[bad] == "failed" and all(v == "done" for k, v in st.items() if k != bad)
    assert "realign" in (target_dir(cfg, bad) / "error_realign.json").read_text(encoding="utf-8")
