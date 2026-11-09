import dataclasses
from pathlib import Path

from compsynth_ff.config import load_config, stage_hash

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


def test_load_example_and_defaults():
    cfg = load_config(EXAMPLE)
    assert cfg.crop_size == 336 and cfg.n_candidates == 48 and cfg.n_keep == 32
    assert cfg.o_r_min == 0.3 and cfg.boundary_c_grid == (0.10, 0.15, 0.20)
    assert cfg.u_range == (0.01, 0.12) and cfg.jpeg_q == (75, 95)
    assert cfg.methods == ("DF", "F2F", "FS", "NT", "FSh")
    assert cfg.method_dirs["FSh"] == "FaceShifter" and cfg.real_dir == "original"
    assert isinstance(cfg.data_root, Path)


def test_stage_hash_scoping():
    a = load_config(EXAMPLE)
    b = dataclasses.replace(a, o_r_min=0.4)
    assert stage_hash(a, "extract") == stage_hash(b, "extract")
    assert stage_hash(a, "select") != stage_hash(b, "select")
    c = dataclasses.replace(a, crf=28)
    assert stage_hash(a, "extract") != stage_hash(c, "extract")
    assert len(stage_hash(a, "render")) == 12
