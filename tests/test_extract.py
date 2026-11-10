import dataclasses
import json
import shutil

import pandas as pd
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.extract import extract_target, run_extract, target_dir
from compsynth_ff.pairs import discover_targets


def _targets(cfg):
    return {t.tid: t for t in discover_targets(cfg)}


@pytest.fixture(scope="module")
def extracted(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("out"))
    res = run_extract(cfg, list(_targets(cfg).values()), FakeDetector, FakeParser, reencoder=fake_reenc)
    return cfg, res


def _frames(cfg, tid):
    return pd.read_parquet(target_dir(cfg, tid) / "frames.parquet")


def test_extract_outputs(extracted):
    cfg, res = extracted
    r = res.set_index("tid").loc["000"]
    assert r.status == "done" and r.n_frames == 32
    d = target_dir(cfg, "000")
    assert len(list((d / "crops").glob("*_FSh.png"))) == 32
    assert len(list((d / "crops").glob("*.png"))) == 32 * 7
    assert len(list((d / "parse").glob("*.png"))) == 32 * 6
    assert len(list((d / "de").glob("*.png"))) == 32 * 6
    df = _frames(cfg, "000")
    assert df[df.src == "real"].keep.sum() == 32
    fk = df[(df.src == "DF") & df.keep]
    assert len(fk) == 32 and all(len(h) == 64 for h in fk.bg_de_hist)


def test_usable_range_is_intersection(extracted):
    cfg, _ = extracted
    df = _frames(cfg, "001")
    assert df[df.keep].frame_idx.max() < 40


def test_second_face_frames_dropped(extracted):
    cfg, _ = extracted
    df = _frames(cfg, "002")
    real = df[df.src == "real"]
    assert (real[real.frame_idx < 30].drop_reason == "second_face").all()
    assert real[real.frame_idx >= 30].keep.all()


def test_misaligned_fake_has_higher_bg_diff(extracted):
    cfg, _ = extracted
    df = _frames(cfg, "003")
    fs = df[(df.src == "FS") & df.keep].bg_de_median.median()
    dfm = df[(df.src == "DF") & df.keep].bg_de_median.median()
    assert fs > 3 * max(dfm, 0.05)


def test_missing_method_ok(extracted):
    cfg, res = extracted
    assert res.set_index("tid").loc["005"].status == "done"
    assert not list((target_dir(cfg, "005") / "crops").glob("*_FSh.png"))


class _NoFace:
    def detect(self, img):
        return []


def test_no_face_target_dropped(synth_root, tmp_path):
    cfg = make_cfg(synth_root, tmp_path)
    r = extract_target(_targets(cfg)["000"], cfg, _NoFace(), FakeParser(), reencoder=fake_reenc)
    assert r.status == "dropped" and r.reason == "too_few_frames"
    assert not (target_dir(cfg, "000") / "crops").exists()
    assert (target_dir(cfg, "000") / "frames.parquet").exists()


def test_corrupt_video_isolated(synth_root, tmp_path):
    data = tmp_path / "root"
    shutil.copytree(synth_root / "data", data / "data")
    shutil.copytree(synth_root / "splits", data / "splits")
    next((data / "data/Face2Face").glob("004_*.mp4")).write_bytes(b"\x00" * 100)
    cfg = make_cfg(data, tmp_path / "out")
    ts = [t for t in discover_targets(cfg) if t.tid in ("004", "005")]
    res = run_extract(cfg, ts, FakeDetector, FakeParser, reencoder=fake_reenc).set_index("tid")
    assert res.loc["004"].status == "failed" and res.loc["005"].status == "done"
    err = json.loads((target_dir(cfg, "004") / "error.json").read_text(encoding="utf-8"))
    assert {"stage", "type", "message", "traceback"} <= set(err)


def _reenc_drop_first(src, dst, crf):
    from conftest import write_mp4
    from compsynth_ff.video import count_frames, read_frames

    n = count_frames(src)
    fr = read_frames(src, range(n))
    write_mp4(dst, [fr[i] for i in range(1, n)])


def test_reenc_frame_count_mismatch_raises(synth_root, tmp_path):
    cfg = make_cfg(synth_root, tmp_path)
    with pytest.raises(RuntimeError, match="reenc"):
        extract_target(_targets(cfg)["004"], cfg, FakeDetector(), FakeParser(), reencoder=_reenc_drop_first)


def test_resume_and_hash(synth_root, tmp_path):
    cfg = make_cfg(synth_root, tmp_path)
    t = _targets(cfg)["004"]
    kw = dict(reencoder=fake_reenc)
    assert extract_target(t, cfg, FakeDetector(), FakeParser(), **kw).status == "done"
    assert extract_target(t, cfg, FakeDetector(), FakeParser(), **kw).status == "skipped"
    cfg2 = dataclasses.replace(cfg, crf=28)
    r = extract_target(t, cfg2, FakeDetector(), FakeParser(), **kw)
    assert r.status == "failed" and r.reason == "config_hash_mismatch"
    assert extract_target(t, cfg2, FakeDetector(), FakeParser(), force=True, **kw).status == "done"


@pytest.mark.parametrize("workers", [1, 2])
def test_run_extract_reports_progress_and_keeps_order(synth_root, tmp_path, capsys, workers):
    cfg = make_cfg(synth_root, tmp_path)
    ts = [t for tid, t in sorted(_targets(cfg).items()) if tid in ("000", "001")]
    res = run_extract(cfg, ts, FakeDetector, FakeParser, reencoder=fake_reenc, workers=workers)
    assert list(res.tid) == ["000", "001"]
    err = capsys.readouterr().err
    assert "extract" in err and "2/2" in err and "done=2" in err
