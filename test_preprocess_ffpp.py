"""Test cho preprocess_ffpp.py (một file test duy nhất). Không import torch/retinaface/facexlib."""
import json
from pathlib import Path

import pytest

import preprocess_ffpp as ppf

HERE = Path(__file__).parent


def make_cfg(tmp_path, **kw):
    """Config tạm trỏ vào tmp_path (data_root/out_root/splits_dir)."""
    kw.setdefault("data_root", tmp_path / "data")
    kw.setdefault("out_root", tmp_path / "out")
    kw.setdefault("splits_dir", tmp_path / "splits")
    return ppf.Config(**kw)


def write_splits(d: Path, train, val=(), test=()):
    d.mkdir(parents=True, exist_ok=True)
    for name, pairs in (("train", train), ("val", val), ("test", test)):
        (d / f"{name}.json").write_text(json.dumps([list(p) for p in pairs]), encoding="utf-8")


def touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_load_splits_official():
    s = ppf.load_splits(HERE / "ffpp_splits")
    assert len(s) == 1000 and sum(v == "test" for v in s.values()) == 140


def test_load_splits_duplicate_id(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("02", "03")])
    with pytest.raises(ValueError):
        ppf.load_splits(tmp_path / "splits")


def test_split_fake_b_other_split(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "Deepfakes" / "01_03.mp4")
    with pytest.raises(ValueError, match="khác split"):
        ppf.ffpp_videos(cfg)


def test_ffpp_videos_ok(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "01.mp4")
    touch(cfg.data_root / "Deepfakes" / "01_02.mp4")
    touch(cfg.data_root / "FaceShifter" / "03_04.mp4")
    got = {v.video_id: v for v in ppf.ffpp_videos(cfg)}
    assert got["01"].method == "real" and got["01"].split == "train"
    assert got["01_02"].method == "DF" and got["01_02"].tid == "01" and got["01_02"].split == "train"
    assert got["03_04"].method == "FSh" and got["03_04"].split == "val"


def test_ffpp_videos_unknown_id(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "99.mp4")
    with pytest.raises(ValueError):
        ppf.ffpp_videos(cfg)


def test_item_seed_stable():
    assert ppf.item_seed("071", 5, "DF", "rep") == ppf.item_seed("071", 5, "DF", "rep")
    assert ppf.item_seed("071", 5, "DF", "rep") != ppf.item_seed("071", 5, "seam")


def test_load_config_example():
    cfg = ppf.load_config(HERE / "config.example.yaml")
    assert isinstance(cfg.data_root, Path) and cfg.celebdf_root is None
    assert cfg.blend_r == (0.25, 0.5, 0.75, 1, 1, 1) and cfg.methods == ("DF", "F2F", "FS", "NT", "FSh")
    assert cfg.n_keep == 32 and cfg.eye_dist_ref == 66.07


def test_load_config_unknown_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("data_root: a\nout_root: b\nsplits_dir: c\nbogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ppf.load_config(p)
