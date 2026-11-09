import json
from pathlib import Path

import pytest

from compsynth_ff.config import Config
from compsynth_ff.pairs import discover_targets, load_official_splits


def cfg_for(root: Path, splits: dict) -> Config:
    sd = root / "splits"
    sd.mkdir(parents=True, exist_ok=True)
    for k in ("train", "val", "test"):
        (sd / f"{k}.json").write_text(json.dumps(splits.get(k, [])), encoding="utf-8")
    return Config(data_root=root / "data", out_root=root / "out", splits_dir=sd)


def touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")


def test_load_official_splits_both_directions(tmp_path):
    cfg = cfg_for(tmp_path, {"val": [["000", "003"]]})
    m = load_official_splits(cfg.splits_dir)
    assert m[("000", "003")] == "val" and m[("003", "000")] == "val"


def test_discover(tmp_path):
    cfg = cfg_for(tmp_path, {"train": [["000", "003"]]})
    d = cfg.data_root
    touch(d / "original/000.mp4"); touch(d / "original/003.mp4")
    touch(d / "Deepfakes/000_003.mp4"); touch(d / "FaceShifter/000_003.mp4")
    touch(d / "DeepFakeDetection/01_02__x__ABCDEFGH.mp4"); touch(d / "Deepfakes/999_998.mp4")
    ts = discover_targets(cfg)
    assert [t.tid for t in ts] == ["000"] and ts[0].subset == "train"
    assert set(ts[0].fakes) == {"DF", "FSh"}
    assert ts[0].real_path == d / "original/000.mp4"


def test_duplicate_fake_raises(tmp_path):
    cfg = cfg_for(tmp_path, {"train": [["000", "003"], ["000", "004"]]})
    d = cfg.data_root
    touch(d / "original/000.mp4"); touch(d / "Deepfakes/000_003.mp4"); touch(d / "Deepfakes/000_004.mp4")
    with pytest.raises(ValueError):
        discover_targets(cfg)


def test_missing_real_skipped_with_warning(tmp_path):
    cfg = cfg_for(tmp_path, {"test": [["010", "011"]]})
    touch(cfg.data_root / "Deepfakes/010_011.mp4")
    with pytest.warns(UserWarning):
        assert discover_targets(cfg) == []
