import dataclasses
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.config import Config, legacy_select_hash, load_config, stage_hash
from compsynth_ff.extract import run_extract
from compsynth_ff.guards import LeakageError
from compsynth_ff.mdtable import to_md
from compsynth_ff.overlay import draw_regions
from compsynth_ff.pairs import discover_targets
from compsynth_ff import select_cells
from compsynth_ff.select_cells import AdoptError, adopt_legacy, compute_tau, run_select

CFG = Config(data_root=".", out_root=".", splits_dir=".")


def test_misaligned_includes_reenc():
    from compsynth_ff.select_cells import misaligned_pairs

    rows = []
    for t in ("000", "001", "002"):
        for s in ("reenc", "DF", "FS"):
            med = 20.0 if (t == "001" and s == "reenc") else 1.0
            rows += [dict(tid=t, subset="val", src=s, keep=True, bg_de_median=med)] * 3
    bad = misaligned_pairs(pd.DataFrame(rows), CFG)
    assert set(zip(bad.tid, bad.method)) == {("001", "reenc")}


def test_tau_rejects_non_val():
    fr = pd.DataFrame({"subset": ["val", "train"], "src": ["DF", "DF"], "keep": [True, True],
                       "bg_de_hist": [[1] * 64, [1] * 64]})
    with pytest.raises(LeakageError):
        compute_tau(fr, CFG)


def test_mdtable_and_overlay():
    md = to_md(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
    assert md.splitlines()[0] == "| a | b |" and md.splitlines()[1] == "|---|---|"
    img = np.zeros((50, 50, 3), np.uint8)
    lab = np.zeros((50, 50), np.uint8)
    lab[10:20, 10:20] = 3
    out = draw_regions(img, lab)
    assert out.shape == img.shape and out[15, 15].any() and not out[45, 45].any()


@pytest.fixture(scope="module")
def selected(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("sel"))
    run_extract(cfg, discover_targets(cfg), FakeDetector, FakeParser, reencoder=fake_reenc)
    return cfg, run_select(cfg)


def test_select_outputs_no_splits(selected):
    cfg, res = selected
    out = cfg.out_root
    assert res["reused"] is False and res["c"] == 0.20 and res["tau"] > 0
    assert not (out / "splits").exists() and not (out / "select/valid_cells.json").exists()
    assert json.loads((out / "select/boundary_c.json").read_text(encoding="utf-8"))["c"] == 0.20
    assert ["003", "FS"] in json.loads((out / "select/misaligned.json").read_text(encoding="utf-8"))
    rep = (out / "select/report.md").read_text(encoding="utf-8")
    for b in ("B1", "B2", "B3", "B4", "B5"):
        assert f"## {b}." in rep, b
    b4 = rep[rep.index("## B4."):rep.index("## B5.")]
    for m in cfg.methods:
        assert f"| {m} |" in b4, m
    cells = pd.read_parquet(out / "select/cells.parquet")
    assert set(cells.subset) == {"train", "val", "test"} and (cells.config_hash == stage_hash(cfg, "select")).all()
    assert list((out / "select/overlays").glob("*.png"))


def _copy(cfg, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(cfg.out_root, out)
    return dataclasses.replace(cfg, out_root=out)


def test_second_run_reuses_cells(selected, tmp_path, monkeypatch):
    cfg = _copy(selected[0], tmp_path)

    def boom(*a, **k):
        raise AssertionError("không được tính lại cells")

    monkeypatch.setattr(select_cells, "compute_cells", boom)
    assert run_select(cfg)["reused"] is True
    with pytest.raises(AssertionError, match="tính lại"):
        run_select(cfg, force=True)


def test_geo_change_keeps_select_hash(selected, tmp_path, monkeypatch):
    cfg = dataclasses.replace(_copy(selected[0], tmp_path), geo_iou_min=0.6)
    monkeypatch.setattr(select_cells, "compute_cells", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    assert run_select(cfg)["reused"] is True


def _yaml(cfg, tmp_path, extra=""):
    p = tmp_path / "config.yaml"
    p.write_text(f'data_root: "{cfg.data_root.as_posix()}"\nout_root: "{cfg.out_root.as_posix()}"\n'
                 f'splits_dir: "{cfg.splits_dir.as_posix()}"\n{extra}', encoding="utf-8")
    return p


def _make_legacy(cfg, cfg_file, c=0.2):
    sel = cfg.out_root / "select"
    cells = pd.read_parquet(sel / "cells.parquet")
    cells["config_hash"] = legacy_select_hash(cfg_file)
    cells.to_parquet(sel / "cells.parquet", index=False)
    (sel / "boundary_c.json").write_text(json.dumps({"c": c, "scores": {}}), encoding="utf-8")


def test_adopt_legacy_ok_and_mismatch(selected, tmp_path):
    cfg = _copy(selected[0], tmp_path)
    good = _yaml(cfg, tmp_path)
    assert load_config(good).boundary_c == 0.20
    _make_legacy(cfg, good)
    adopt_legacy(cfg, good)
    cells = pd.read_parquet(cfg.out_root / "select/cells.parquet")
    assert (cells.config_hash == stage_hash(cfg, "select")).all()

    _make_legacy(cfg, good)
    (tmp_path / "b").mkdir()
    bad = _yaml(cfg, tmp_path / "b", "tau_percentile: 98\n")  # trường ĐO khác → không nhận
    with pytest.raises(AdoptError, match="trường đo"):
        adopt_legacy(dataclasses.replace(cfg, tau_percentile=98.0), bad)
    _make_legacy(cfg, good, c=0.15)
    with pytest.raises(AdoptError, match="boundary_c"):
        adopt_legacy(cfg, good)


def test_adopt_legacy_missing_column_or_file(selected, tmp_path):
    cfg = _copy(selected[0], tmp_path)
    good = _yaml(cfg, tmp_path)
    _make_legacy(cfg, good)
    p = cfg.out_root / "select/cells.parquet"
    cells = pd.read_parquet(p).drop(columns=["geo_iou"])
    cells.to_parquet(p, index=False)
    before = p.read_bytes()
    with pytest.raises(AdoptError, match="geo_iou"):
        adopt_legacy(cfg, good)
    assert p.read_bytes() == before
    p.unlink()
    with pytest.raises(AdoptError, match="cells.parquet"):
        adopt_legacy(cfg, good)


def test_select_reports_phases(selected, tmp_path, capsys):
    cfg = _copy(selected[0], tmp_path)
    run_select(cfg, force=True)
    err = capsys.readouterr().err
    for s in ("lệch hàng", "τ", "tính ô", "overlay"):
        assert s in err, s


def test_adopt_legacy_idempotent(selected, tmp_path):
    """Final I1: adopt thành công rồi chạy lại cùng lệnh không được báo lỗi/khuyên --force."""
    cfg = _copy(selected[0], tmp_path)
    good = _yaml(cfg, tmp_path)
    _make_legacy(cfg, good)
    adopt_legacy(cfg, good)
    adopt_legacy(cfg, good)
    cells = pd.read_parquet(cfg.out_root / "select/cells.parquet")
    assert (cells.config_hash == stage_hash(cfg, "select")).all()


def test_run_select_refuses_mismatched_cells(selected, tmp_path, monkeypatch):
    """Final I1: cells.parquet có hash khác (vd file 10/11 chưa adopt) → dừng, gợi ý --adopt-legacy/--force,
    không tự tính lại 3,5 giờ và không ghi đè tau/misaligned."""
    cfg = _copy(selected[0], tmp_path)
    good = _yaml(cfg, tmp_path)
    _make_legacy(cfg, good)
    tau_before = (cfg.out_root / "select/tau.json").read_bytes()
    monkeypatch.setattr(select_cells, "compute_cells", lambda *a, **k: (_ for _ in ()).throw(AssertionError("tính lại")))
    with pytest.raises(select_cells.SelectionError, match="--adopt-legacy"):
        run_select(cfg)
    assert (cfg.out_root / "select/tau.json").read_bytes() == tau_before


def test_adopt_tolerates_decision_field_change(selected, tmp_path):
    """Final I2: config đã đổi trường KHÔNG ảnh hưởng số đo (o_r_min, geo_iou_min) sau lần select cũ → vẫn nhận,
    cảnh báo nêu tên trường."""
    cfg = _copy(selected[0], tmp_path)
    good = _yaml(cfg, tmp_path)
    _make_legacy(cfg, good)
    (tmp_path / "c").mkdir()
    changed = _yaml(cfg, tmp_path / "c", "o_r_min: 0.25\ngeo_iou_min: 0.6\n")
    with pytest.warns(UserWarning, match="o_r_min"):
        adopt_legacy(dataclasses.replace(cfg, geo_iou_min=0.6), changed)
    cells = pd.read_parquet(cfg.out_root / "select/cells.parquet")
    assert (cells.config_hash == stage_hash(cfg, "select")).all()


def _bg_rows(subset_vals):
    """subset_vals: {(tid, subset, src): bg_de_median}; 3 frame keep mỗi cặp. MINH HỌA."""
    rows = []
    for (t, sub, s), med in subset_vals.items():
        rows += [dict(tid=t, subset=sub, src=s, keep=True, bg_de_median=med)] * 3
    return pd.DataFrame(rows)


def test_ref_bg_de_val_only_no_fallback():
    """Review 1: ref chỉ từ val; không có val thì báo lỗi, không fallback sang train/test."""
    from compsynth_ff.select_cells import SelectionError, misaligned_pairs, ref_bg_de

    fr = _bg_rows({("000", "train", "reenc"): 1.0, ("001", "test", "reenc"): 1.0,
                   ("000", "train", "DF"): 1.0, ("002", "val", "DF"): 1.0})
    with pytest.raises(SelectionError, match="val"):
        ref_bg_de(fr, ("reenc",))
    with pytest.raises(SelectionError):
        misaligned_pairs(fr, CFG)


def test_ref_bg_de_ignores_test_values():
    """Giá trị ở test (dù rất lớn) không làm đổi ngưỡng; ref = median val của median theo cặp."""
    from compsynth_ff.select_cells import ref_bg_de

    base = {("000", "val", "reenc"): 1.0, ("001", "val", "reenc"): 2.0, ("002", "val", "reenc"): 3.0}
    fr = _bg_rows(base)
    fr_test = _bg_rows({**base, ("900", "test", "reenc"): 500.0, ("901", "test", "reenc"): 500.0})
    assert ref_bg_de(fr, ("reenc",)) == ref_bg_de(fr_test, ("reenc",)) == 2.0


def test_ref_bg_de_floor():
    from compsynth_ff.select_cells import ref_bg_de

    assert ref_bg_de(_bg_rows({("000", "val", "reenc"): 0.0}), ("reenc",)) == 1e-6
