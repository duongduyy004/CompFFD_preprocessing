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
