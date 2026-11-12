import dataclasses
from pathlib import Path

from compsynth_ff.config import load_config, stage_hash

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


def test_load_example_and_defaults():
    cfg = load_config(EXAMPLE)
    assert cfg.crop_size == 336 and cfg.n_candidates == 48 and cfg.n_keep == 32
    assert cfg.boundary_c == 0.20 and cfg.geo_iou_min == 0.5
    assert cfg.jpeg_q == (75, 95) and not hasattr(cfg, "u_range")
    assert cfg.methods == ("DF", "F2F", "FS", "NT", "FSh")
    assert cfg.method_dirs["FSh"] == "FaceShifter" and cfg.real_dir == "original"
    assert isinstance(cfg.data_root, Path)


def test_stage_hash_scoping():
    a = load_config(EXAMPLE)
    b = dataclasses.replace(a, tau_percentile=98.0)
    assert stage_hash(a, "extract") == stage_hash(b, "extract")
    assert stage_hash(a, "select") != stage_hash(b, "select")
    c = dataclasses.replace(a, crf=28)
    assert stage_hash(a, "extract") != stage_hash(c, "extract")
    assert len(stage_hash(a, "aug")) == 12


# config.example.yaml ở commit 2f46860 (nguyên giá trị); hash "747c9fd9b1e2" tính bằng code commit đó
LEGACY_EXAMPLE_YAML = """data_root: "F:/DeepFakeData/FaceForensics++_C23"
out_root: "F:/DeepFakeData/compsynth_ff"
splits_dir: "D:/deepfake-llm/CompFFD/preprocessing/ffpp_splits"
methods: [DF, F2F, FS, NT, FSh]
real_dir: original
crop_size: 336
n_candidates: 48
n_keep: 32
min_keep: 16
min_face_px: 80
max_yaw_deg: 60
second_face_ratio: 0.25
crf: 23
de_scale: 4
de_blur_sigma: 1.0
bg_dilate_frac: 0.10
tau_percentile: 99
o_r_min: 0.3
region_lost_max: 0.5
nose_min_frac: 0.01
boundary_c_grid: [0.10, 0.15, 0.20]
r4_contour_out: 0.20
r4_frame_frac: 0.30
min_valid_per_axis: 3
min_holdable: 15
bg_misalign_factor: 3.0
geo_iou_min: 0.5
n_val_render: 8
u_range: [0.01, 0.12]
jpeg_q: [75, 95]
ignore_spill_frac: 0.05
seed: 20261109
n_squares: 1
xid_max_tries: 10
"""


def test_new_fields_and_hash_scopes():
    a = load_config(EXAMPLE)
    assert a.boundary_c == 0.20 and a.min_mask_frac == 0.01 and a.k_choices == (1, 2, 3) and a.max_tries == 30
    for f, v in (("geo_iou_min", 0.6), ("min_mask_frac", 0.02), ("k_choices", (1,)), ("max_tries", 5)):
        b = dataclasses.replace(a, **{f: v})
        assert stage_hash(a, "select") == stage_hash(b, "select") and stage_hash(a, "aug") != stage_hash(b, "aug")
    c = dataclasses.replace(a, boundary_c=0.15)
    assert stage_hash(a, "select") != stage_hash(c, "select")


def test_deprecated_keys_warn_not_fail(tmp_path, recwarn):
    import pytest

    p = tmp_path / "c.yaml"
    p.write_text(EXAMPLE.read_text(encoding="utf-8") + "\no_r_min: 0.3\nboundary_c_grid: [0.1, 0.2]\nxid_max_tries: 10\n"
                 "u_range: [0.01, 0.12]\nignore_spill_frac: 0.05\n",
                 encoding="utf-8")
    load_config(p)
    assert sum("đã bỏ" in str(w.message) for w in recwarn) == 1
    p.write_text("bogus_key: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


def test_legacy_select_hash_matches_commit_2f46860(tmp_path):
    from compsynth_ff.config import legacy_select_hash

    p = tmp_path / "old.yaml"
    p.write_text(LEGACY_EXAMPLE_YAML, encoding="utf-8")
    assert legacy_select_hash(p) == "747c9fd9b1e2"
    p.write_text(LEGACY_EXAMPLE_YAML.replace("o_r_min: 0.3", "o_r_min: 0.25"), encoding="utf-8")
    assert legacy_select_hash(p) != "747c9fd9b1e2"


def test_aug_fields_defaults():
    a = load_config(EXAMPLE)
    assert a.aug_k == 4 and a.p_full_face == 0.2 and a.k_choices == (1, 2, 3) and a.min_mask_frac == 0.01
    assert a.erode_p == 0.3 and a.erode_k == (3, 19)
    assert a.blend_r == (0.25, 0.5, 0.75, 1.0, 1.0, 1.0)
    assert a.blur1_k == (5, 25) and a.blur2_k == (5, 25) and a.blur2_sigma == (5.0, 45.0)
    assert a.seam_delta == (5, 10) and a.geo_iou_min == 0.5 and a.jpeg_q == (75, 95)


def test_aug_hash_scope():
    a = load_config(EXAMPLE)
    for f, v in (("blend_r", (1.0,)), ("seam_delta", (3, 4)), ("aug_k", 2), ("p_full_face", 0.0)):
        b = dataclasses.replace(a, **{f: v})
        assert stage_hash(a, "aug") != stage_hash(b, "aug") and stage_hash(a, "select") == stage_hash(b, "select")


def test_raw_hash_is_extract():
    a = load_config(EXAMPLE)
    assert stage_hash(a, "raw") == stage_hash(a, "extract")
    assert stage_hash(a, "raw") != stage_hash(dataclasses.replace(a, crf=28), "raw")
