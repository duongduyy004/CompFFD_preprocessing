import json

import numpy as np
import pandas as pd
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.config import Config
from compsynth_ff.extract import run_extract
from compsynth_ff.guards import LeakageError
from compsynth_ff.mdtable import to_md
from compsynth_ff.overlay import draw_regions
from compsynth_ff.pairs import discover_targets
from compsynth_ff.select_cells import SelectionError, compute_tau, decide_and_check, decide_cells, run_select

CFG = Config(data_root=".", out_root=".", splits_dir=".")
REG = ("eyes", "nose", "mouth", "skin", "boundary")
MET = ("DF", "F2F", "FS", "NT", "FSh")


def cells_df(o_r: dict, contour_out=None, default=0.8, n=10):
    contour_out = contour_out or {}
    rows = []
    for r in REG:
        for m in MET:
            for f in range(n):
                rows.append(dict(tid=f"{f:03d}", subset="val", frame_idx=f, method=m, region=r,
                                 o_r=o_r.get((r, m), default), area_px=500, lost=False,
                                 contour_out_frac=contour_out.get(m, 0.0), geo_iou=1.0))
    return pd.DataFrame(rows)


def test_decide_cells_rules():
    df = cells_df({("mouth", "NT"): 0.9, ("eyes", "NT"): 0.35, ("nose", "NT"): 0.1, ("boundary", "FSh"): 0.8},
                  contour_out={"FSh": 0.5})
    v = decide_cells(df, CFG)
    assert ("nose", "NT") in v.empty and ("eyes", "NT") in v.valid
    assert v.flags["eyes|NT"] == ["rerender_only"] and "mouth|NT" not in v.flags
    assert ("boundary", "FSh") in v.r4_excluded and ("boundary", "FSh") in v.empty
    assert v.median_o_r["nose|NT"] == pytest.approx(0.1)


def test_lost_rows_ignored_in_median():
    df = cells_df({})
    df.loc[(df.region == "eyes") & (df.method == "DF") & (df.frame_idx < 6), ["o_r", "lost"]] = [0.0, True]
    assert ("eyes", "DF") in decide_cells(df, CFG).valid


def test_geo_mismatch_rows_ignored_in_median():
    df = cells_df({})
    sel = (df.region == "eyes") & (df.method == "DF") & (df.frame_idx < 6)
    df.loc[sel, ["o_r", "geo_iou"]] = [0.0, 0.2]
    assert ("eyes", "DF") in decide_cells(df, CFG).valid
    df.loc[(df.region == "nose") & (df.method == "FS"), "geo_iou"] = 0.1  # mọi frame lệch → ô rỗng
    assert ("nose", "FS") in decide_cells(df, CFG).empty


def test_pick_c_not_always_largest():
    from compsynth_ff.select_cells import pick_c

    assert pick_c({0.10: 0.80, 0.15: 0.95, 0.20: 1.00}) == 0.15
    assert pick_c({0.10: 0.95, 0.15: 0.97, 0.20: 1.00}) == 0.10
    assert pick_c({0.10: 0.50, 0.15: 0.70, 0.20: 1.00}) == 0.20
    assert pick_c({0.10: 0.0, 0.15: 0.0, 0.20: 0.0}) == 0.10


def test_misaligned_includes_reenc():
    from compsynth_ff.select_cells import misaligned_pairs

    rows = []
    for t in ("000", "001", "002"):
        for s in ("reenc", "DF", "FS"):
            med = 20.0 if (t == "001" and s == "reenc") else 1.0
            rows += [dict(tid=t, subset="val", src=s, keep=True, bg_de_median=med)] * 3
    bad = misaligned_pairs(pd.DataFrame(rows), CFG)
    assert set(zip(bad.tid, bad.method)) == {("001", "reenc")}


def test_decide_rejects_non_val():
    df = cells_df({})
    df.loc[0, "subset"] = "train"
    with pytest.raises(LeakageError):
        decide_cells(df, CFG)


def test_tau_rejects_non_val():
    fr = pd.DataFrame({"subset": ["val", "train"], "src": ["DF", "DF"], "keep": [True, True],
                       "bg_de_hist": [[1] * 64, [1] * 64]})
    with pytest.raises(LeakageError):
        compute_tau(fr, CFG)


def test_too_few_holdable_raises():
    o = {(r, m): 0.0 for r in REG for m in MET}
    for c in [("eyes", "DF"), ("nose", "DF"), ("mouth", "DF"), ("skin", "DF"), ("eyes", "FS"), ("nose", "FS"),
              ("mouth", "FS"), ("skin", "FS"), ("eyes", "F2F"), ("nose", "F2F"), ("mouth", "F2F"), ("skin", "F2F")]:
        o[c] = 0.9
    with pytest.raises(SelectionError, match="dừng"):
        decide_and_check(cells_df(o), CFG)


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


def test_select_e2e_synth(selected):
    cfg, v = selected
    out = cfg.out_root
    assert (out / "splits/FF-01.json").exists() and (out / "select/report.md").exists()
    assert ("mouth", "NT") in v.valid and ("eyes", "NT") in v.empty
    mis = json.loads((out / "select/misaligned.json").read_text(encoding="utf-8"))
    assert ["003", "FS"] in mis
    tau = json.loads((out / "select/tau.json").read_text(encoding="utf-8"))["tau"]
    assert tau > 0
    assert list((out / "select/overlays").glob("*.png"))
    cells = pd.read_parquet(out / "select/cells.parquet")
    assert set(cells.subset) == {"train", "val", "test"}
    assert cells.geo_iou.between(0, 1).all() and (cells.geo_iou > 0.5).any()
    assert "geo_iou" in (out / "select/report.md").read_text(encoding="utf-8")


def test_select_reports_phases(selected, capsys):
    cfg, _ = selected
    run_select(cfg)
    err = capsys.readouterr().err
    for s in ("lệch hàng", "τ", "chọn c", "tính ô", "overlay"):
        assert s in err, s


def test_selection_stop_still_writes_report(selected, tmp_path):
    import dataclasses
    import shutil

    cfg, _ = selected
    out = tmp_path / "out"
    shutil.copytree(cfg.out_root, out)
    for p in ("select/report.md", "select/valid_cells.json"):
        (out / p).unlink()
    cfg2 = dataclasses.replace(cfg, out_root=out, min_holdable=99)
    with pytest.raises(SelectionError, match="dừng"):
        run_select(cfg2)
    rep = (out / "select/report.md").read_text(encoding="utf-8")
    assert "DỪNG" in rep and "holdable" in rep
    vc = json.loads((out / "select/valid_cells.json").read_text(encoding="utf-8"))
    assert vc["stopped"] is True and vc["n_holdable"] < 99
    from compsynth_ff.render_eval import render_subset

    with pytest.raises(SelectionError):  # không render từ một select đã dừng
        render_subset(cfg2, "val")
