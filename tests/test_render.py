import hashlib
import json
import shutil

import pandas as pd
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.extract import run_extract
from compsynth_ff.guards import LeakageError
from compsynth_ff.pairs import discover_targets
from compsynth_ff.render_eval import render_subset
from compsynth_ff.select_cells import run_select


@pytest.fixture(scope="module")
def selected_cfg(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("rend"))
    run_extract(cfg, discover_targets(cfg), FakeDetector, FakeParser, reencoder=fake_reenc)
    run_select(cfg)
    return cfg


def _hashes(manifest_path):
    man = pd.read_parquet(manifest_path)
    root = manifest_path.parents[2]
    return sorted(hashlib.sha1((root / p).read_bytes()).hexdigest() for p in man.path)


def test_render_counts_and_skips(selected_cfg):
    man = pd.read_parquet(render_subset(selected_cfg, "test"))
    sk = pd.read_parquet(selected_cfg.out_root / "eval/test/skipped.parquet")
    n_real = (man.kind == "real").sum()
    assert n_real > 0 and set(man.tid) == {"004", "005"}
    assert (man.kind == "a0ff").sum() + (sk.kind == "a0ff").sum() == 5 * n_real
    assert not ((man.tid == "005") & (man.method == "FSh")).any()
    assert set(sk.reason) <= {"region_lost", "low_o_r", "method_missing", "misaligned", "geo_mismatch"}
    assert {"path", "kind", "region", "method", "borrowed_method", "sigma", "q", "o_r", "flags", "l1", "text",
            "config_hash"} <= set(man.columns)
    fake = man[man.kind == "fake"].iloc[0]
    assert json.loads(fake.l1)[fake.region] == fake.method
    assert json.loads(fake.text)["method"] == fake.method


def test_val_uses_8_frames(selected_cfg):
    man = pd.read_parquet(render_subset(selected_cfg, "val"))
    assert man[man.kind == "real"].groupby("tid").size().max() <= 8


def test_render_deterministic(selected_cfg):
    a = _hashes(render_subset(selected_cfg, "val"))
    b = _hashes(render_subset(selected_cfg, "val"))
    assert a == b


def test_render_rejects_train(selected_cfg):
    with pytest.raises(LeakageError):
        render_subset(selected_cfg, "train")


def test_misaligned_reenc_skips_a0ff(selected_cfg, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(selected_cfg.out_root, out)
    cfg = make_cfg(selected_cfg.data_root.parent, out)
    mp = out / "select/misaligned.json"
    mp.write_text(json.dumps(json.loads(mp.read_text(encoding="utf-8")) + [["004", "reenc"]]), encoding="utf-8")
    man = pd.read_parquet(render_subset(cfg, "test"))
    sk = pd.read_parquet(out / "eval/test/skipped.parquet")
    assert not ((man.tid == "004") & (man.kind == "a0ff")).any()
    assert (sk[(sk.tid == "004") & (sk.kind == "a0ff")].reason == "misaligned").all()
    assert ((man.tid == "005") & (man.kind == "a0ff")).any()


def test_region_lost_item_skipped(selected_cfg, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(selected_cfg.out_root, out)
    cfg = make_cfg(selected_cfg.data_root.parent, out)
    cp = out / "select/cells.parquet"
    cells = pd.read_parquet(cp)
    f0 = int(cells[(cells.tid == "004")].frame_idx.min())
    sel = (cells.tid == "004") & (cells.frame_idx == f0) & (cells.region == "mouth") & (cells.method == "DF")
    cells.loc[sel, "lost"] = True
    cells.to_parquet(cp, index=False)
    render_subset(cfg, "test")
    sk = pd.read_parquet(out / "eval/test/skipped.parquet")
    hit = sk[(sk.tid == "004") & (sk.frame_idx == f0) & (sk.region == "mouth") & (sk.method == "DF")]
    assert (hit.reason == "region_lost").any()


def test_geo_mismatch_item_skipped(selected_cfg, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(selected_cfg.out_root, out)
    cfg = make_cfg(selected_cfg.data_root.parent, out)
    cp = out / "select/cells.parquet"
    cells = pd.read_parquet(cp)
    f0 = int(cells[(cells.tid == "004")].frame_idx.min())
    sel = (cells.tid == "004") & (cells.frame_idx == f0) & (cells.region == "mouth") & (cells.method == "DF")
    cells.loc[sel, "geo_iou"] = 0.1
    cells.to_parquet(cp, index=False)
    man = pd.read_parquet(render_subset(cfg, "test"))
    sk = pd.read_parquet(out / "eval/test/skipped.parquet")
    hit = sk[(sk.tid == "004") & (sk.frame_idx == f0) & (sk.region == "mouth") & (sk.method == "DF")]
    assert (hit.reason == "geo_mismatch").any()
    assert not ((man.tid == "004") & (man.frame_idx == f0) & (man.region == "mouth") & (man.method == "DF")).any()


def test_xid_control_manifest(selected_cfg):
    cfg = selected_cfg
    man = pd.read_parquet(render_subset(cfg, "test"))
    xp = cfg.out_root / "eval/test/manifest_xid.parquet"
    xid = pd.read_parquet(xp)
    sk = pd.read_parquet(cfg.out_root / "eval/test/skipped.parquet")
    n_real = (man.kind == "real").sum()
    assert "xid" not in set(man.kind)  # manifest chính không đổi hợp đồng
    assert len(xid) > 0 and set(xid.kind) == {"xid"}
    assert len(xid) + (sk.kind == "xid").sum() == 5 * n_real
    assert (xid.donor_tid != xid.tid).all() and set(xid.donor_tid) <= set(man.tid)  # donor cùng tập test
    assert (xid.geo_iou >= cfg.geo_iou_min).all() and xid.borrowed_method.notna().all()
    assert set(sk[sk.kind == "xid"].reason) <= {"region_lost", "low_o_r", "method_missing", "misaligned",
                                                  "geo_mismatch", "no_donor"}
    r = xid.iloc[0]
    assert json.loads(r.l1)[r.region] == "xid"
    first = sorted(hashlib.sha1((cfg.out_root / p).read_bytes()).hexdigest() for p in xid.path)
    render_subset(cfg, "test")
    again = pd.read_parquet(xp)
    assert sorted(hashlib.sha1((cfg.out_root / p).read_bytes()).hexdigest() for p in again.path) == first


def test_render_reports_progress(selected_cfg, capsys):
    render_subset(selected_cfg, "val")
    err = capsys.readouterr().err
    assert "render val" in err and "ảnh=" in err
