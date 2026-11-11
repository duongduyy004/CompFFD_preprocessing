"""Sinh ffpp_raw: mỗi video căn độc lập, fake theo chỉ số frame giữ của real (spec can_bang_duong_noi §2). MINH HỌA."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.align import TEMPLATE_336
from compsynth_ff.extract import run_extract, target_dir
from compsynth_ff.io_utils import read_png
from compsynth_ff.pairs import discover_targets
from compsynth_ff.raw_export import export_raw


@pytest.fixture(scope="module")
def exported(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("rx"))
    ts = discover_targets(cfg)
    run_extract(cfg, ts, FakeDetector, FakeParser, reencoder=fake_reenc)
    man = export_raw(cfg, ts, FakeDetector)
    return cfg, pd.read_parquet(man)


def test_export_layout_and_split(exported):
    cfg, man = exported
    k = man[man.keep]
    assert set(k.split) <= {"train", "val", "test"}
    assert k.groupby("tid").split.nunique().max() == 1
    for r in k.head(50).itertuples():
        p = cfg.out_root / r.path
        assert p.exists() and p.parts[-4] == r.split and p.parts[-3] == r.method
    fr = pd.read_parquet(target_dir(cfg, "000") / "frames.parquet")
    n_keep_real = int((fr.src == "real").sum() and fr[(fr.src == "real") & fr.keep].shape[0])
    assert int(((k.tid == "000") & (k.method == "real")).sum()) == n_keep_real
    assert set(man.video_id) == {f"{t}_{m}" for t, m in zip(man.tid, man.method)}


def test_fake_frames_follow_real_indices(exported):
    _, man = exported
    k = man[man.keep]
    for tid, g in k.groupby("tid"):
        real = set(g[g.method == "real"].frame_idx)
        assert set(g[g.method != "real"].frame_idx) <= real


def test_fake_aligned_on_own_face(exported):
    cfg, man = exported
    row = man[(man.tid == "003") & (man.method == "FS") & man.keep].iloc[0]  # 003/FS là cặp lệch khung trong synth
    img = read_png(cfg.out_root / row.path)
    dets = FakeDetector().detect(img)
    assert dets
    eyes = dets[0].kps[:2]
    assert np.abs(eyes - TEMPLATE_336[:2]).max() < 10


def test_fake_frame_drop_per_method(synth_root, tmp_path):
    cfg = make_cfg(synth_root, tmp_path / "o")
    t = {x.tid: x for x in discover_targets(cfg)}["000"]
    run_extract(cfg, [t], FakeDetector, FakeParser, reencoder=fake_reenc)

    class FirstCallBlind(FakeDetector):
        n = 0

        def detect(self, img):
            FirstCallBlind.n += 1
            return [] if FirstCallBlind.n == 1 else super().detect(img)

    man = pd.read_parquet(export_raw(cfg, [t], FirstCallBlind))
    first_method = [m for m in cfg.methods if m in t.fakes][0]
    f0 = int(man[(man.method == "real") & man.keep].frame_idx.min())
    hit = man[(man.method == first_method) & (man.frame_idx == f0)]
    assert len(hit) == 1 and not hit.keep.iloc[0] and hit.drop_reason.iloc[0] == "no_face"
    assert man[(man.method == "real") & (man.frame_idx == f0)].keep.all()


def test_expected_includes_dropped_videos(exported):
    from compsynth_ff.dataset import expected_videos

    cfg, man = exported
    for sub in ("train", "val", "test"):
        exp = expected_videos(cfg, sub)
        tids = set(man[man.split == sub].tid)
        assert {v.rsplit("_", 1)[0] for v in exp} == tids
        assert all(lab == (0 if v.endswith("_real") else 1) for v, lab in exp.items())


def test_ffpprawcore_reads_manifest_and_stale(exported):
    from compsynth_ff.dataset import FFppRawCore
    from compsynth_ff.select_cells import StaleArtifactError

    cfg, man = exported
    ds = FFppRawCore(cfg, "train")
    assert len(ds) == int((man.keep & (man.split == "train")).sum())
    it = ds[0]
    t = it["targets"]
    assert it["image"].shape == (336, 336, 3) and t["video_id"] == f"{t['tid']}_{t['method']}"
    assert (t["L0"] == 0) == (t["method"] == "real") and isinstance(t["frame_idx"], int)
    with pytest.raises(StaleArtifactError):
        FFppRawCore(dataclasses.replace(cfg, crf=28), "train")


def test_export_resume(exported, monkeypatch):
    cfg, man = exported

    class Boom:
        def detect(self, img):
            raise AssertionError("không được detect lại")

    man2 = pd.read_parquet(export_raw(cfg, discover_targets(cfg), Boom))
    assert len(man2) == len(man)


def test_export_fake_read_error_rows(synth_root, tmp_path, monkeypatch):
    """Final I5: video fake không đọc được → các frame của method đó có drop_reason=read_error; real và method
    khác vẫn có; video vẫn nằm trong expected_videos."""
    import compsynth_ff.raw_export as RX
    from compsynth_ff.dataset import expected_videos

    cfg = make_cfg(synth_root, tmp_path / "o")
    t = {x.tid: x for x in discover_targets(cfg)}["000"]
    run_extract(cfg, [t], FakeDetector, FakeParser, reencoder=fake_reenc)
    orig = RX.read_frames
    bad = [m for m in cfg.methods if m in t.fakes][0]

    def reader(path, idx):
        if str(path) == str(t.fakes[bad]):
            raise IOError("MINH HỌA: video fake hỏng")
        return orig(path, idx)

    monkeypatch.setattr(RX, "read_frames", reader)
    man = pd.read_parquet(export_raw(cfg, [t], FakeDetector))
    g = man[man.method == bad]
    assert len(g) and (~g.keep).all() and (g.drop_reason == "read_error").all()
    assert man[man.method == "real"].keep.any()
    assert f"000_{bad}" in expected_videos(cfg, t.subset)
