"""Test `ffpp_rep_eval.py` trên cây FF++ tổng hợp: chỉ thêm file, đúng split, đúng seed, từ chối khi config lệch."""
import json

import numpy as np
import pandas as pd
import pytest

import common as C
import ffpp_raw
import ffpp_rep
import ffpp_rep_eval as E
import rep_core as R
from _synth import FakeDet, FakeParser, synth_tree


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    s = synth_tree(tmp_path_factory.mktemp("ev"))
    assert ffpp_raw.main(["--config", str(s.cfg), "--no-progress"], det=FakeDet()) == 0
    assert ffpp_rep.main(["--config", str(s.cfg), "--no-progress"], parser=FakeParser()) == 0
    C._write_text(s.out / "ffpp/_state/x.done", "")  # giả lập dữ liệu chính: ba script kia từ chối ghi vào đây
    return s


@pytest.fixture
def synth(base, tmp_path):
    import shutil
    from types import SimpleNamespace
    out = tmp_path / "out"
    shutil.copytree(base.out, out)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(base.cfg.read_text(encoding="utf-8").replace(base.out.as_posix(), out.as_posix()), encoding="utf-8")
    return SimpleNamespace(cfg=cfg, out=out)


def ev(s, *extra):
    return E.main(["--config", str(s.cfg), "--no-progress", *extra], parser=FakeParser())


def snap(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_adds_only_new_files_on_main_data(synth):
    before = snap(synth.out)
    assert ffpp_rep.main(["--config", str(synth.cfg), "--no-progress"], parser=FakeParser()) == 2
    assert ev(synth, "--frames-per-tid", "3") == 0
    after = snap(synth.out)
    assert {k: after.get(k) for k in before} == before
    ff = synth.out / "ffpp"
    raw = pd.read_parquet(ff / "manifest_raw.parquet")
    med = pd.read_parquet(ff / "manifest_aug.parquet").mask_frac_final.median()
    for sp in ("val", "test"):
        m = pd.read_parquet(ff / f"manifest_aug_{sp}.parquet")
        assert list(m.columns) == [*R.AUG_COLS, "in_cprf"] and len(m)
        assert set(m.tid) <= set(raw[raw.split == sp].tid) and m.groupby(["tid", "method"]).size().max() <= 3
        assert m.path.str.startswith(f"aug/{sp}/rep/").all() and m.mask_path.str.startswith(f"aug/{sp}/masks/").all()
        assert all((ff / p).exists() for p in [*m.path, *m.mask_path])
        assert [C.item_seed(r.tid, r.frame_idx, r.method, f"rep_{sp}") for r in m.itertuples()] == list(m.seed)
        assert (m.in_cprf == ((m.r >= 0.75) & (m.mask_frac_final >= med))).all()
        assert json.loads((ff / f"_state_rep_eval/{sp}/complete.json").read_text(encoding="utf-8"))["errors"] == []


def test_resume_limit_then_full_and_splits_independent(synth):
    ff = synth.out / "ffpp"
    assert ev(synth, "--splits", "val", "--limit", "1") == 0
    one = pd.read_parquet(ff / "manifest_aug_val.parquet")
    assert one.tid.nunique() == 1 and not (ff / "manifest_aug_test.parquet").exists() and not (ff / "aug/test").exists()
    done = next((ff / "_state_rep_eval/val").glob("*.done"))
    t0 = done.stat().st_mtime_ns
    assert ev(synth, "--splits", "val") == 0
    assert pd.read_parquet(ff / "manifest_aug_val.parquet").tid.nunique() > 1 and done.stat().st_mtime_ns == t0


def test_refuses_config_mismatch_and_writes_nothing(synth):
    with open(synth.cfg, "a", encoding="utf-8") as fh:
        fh.write("blend_r: [1]\n")
    before = snap(synth.out)
    assert ev(synth) == 2 and snap(synth.out) == before


@pytest.mark.parametrize("extra", [(), ("--fresh",)])
def test_refuses_unknown_existing_manifest(synth, extra):
    p = synth.out / "ffpp/manifest_aug_val.parquet"
    p.write_bytes(b"cu")
    assert ev(synth, "--splits", "val", *extra) == 2 and p.read_bytes() == b"cu"


def test_changed_option_needs_fresh_and_fresh_only_touches_split(synth):
    assert ev(synth, "--frames-per-tid", "2") == 0
    ff = synth.out / "ffpp"
    keep = {k: v for k, v in snap(ff).items() if not k.startswith(("aug/val/", "_state_rep_eval/val/"))
            and k not in ("manifest_aug_val.parquet", "drops_rep_val.parquet")}
    assert ev(synth, "--splits", "val", "--frames-per-tid", "4") == 2
    assert ev(synth, "--splits", "val", "--frames-per-tid", "4", "--fresh") == 0
    now = snap(ff)
    assert {k: now.get(k) for k in keep} == keep


def test_missing_image_and_wrong_background_are_gates(synth):
    assert ev(synth, "--splits", "val") == 0
    ff = synth.out / "ffpp"
    m, raw = pd.read_parquet(ff / "manifest_aug_val.parquet"), pd.read_parquet(ff / "manifest_raw.parquet")
    h, w = int(m.h[0]), int(m.w[0])
    C.save_img(ff / m.path[0], np.zeros((h, w, 3), np.uint8), 95)
    with pytest.raises(C.GateError, match="không khớp real raw"):
        E.check_manifest(ff, raw, m, "val")
    (ff / m.path[0]).unlink()
    assert ev(synth, "--splits", "val") == 2  # không báo xong khi ảnh đã mất


def test_core_rejects_train_in_eval_mode(tmp_path):
    v = C.Video("000", "000", "train", "real", tmp_path / "x.mp4")
    with pytest.raises(C.GateError):
        R.build_aug_target("000", v, {}, [], {}, None, None, {}, tmp_path, eval_split=True)


def test_pick_frames():
    assert E.pick_frames([1, 2, 3], 8) == [1, 2, 3] and E.pick_frames(list(range(32)), 0) == list(range(32))
    assert E.pick_frames(list(range(32)), 8) == [0, 4, 8, 13, 17, 22, 26, 31]
