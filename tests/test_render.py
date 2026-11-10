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
from compsynth_ff.sampler import SAMPLE_REGIONS
from compsynth_ff.select_cells import load_frames, run_select

COLS = ["path", "tid", "subset", "frame_idx", "kind", "region", "method", "borrowed_method", "sigma", "q",
        "m0_frac", "flags", "l1", "text", "config_hash"]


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


def test_render_manifest_contract(selected_cfg):
    cfg = selected_cfg
    man = pd.read_parquet(render_subset(cfg, "test"))
    sk = pd.read_parquet(cfg.out_root / "eval/test/skipped.parquet")
    assert list(man.columns) == COLS
    assert set(man.kind) <= {"real", "fake"} and set(man.tid) == {"004", "005"}
    fk = man[man.kind == "fake"]
    assert len(fk) > 0 and not fk.duplicated(["tid", "frame_idx", "method"]).any()
    for _, r in fk.iterrows():
        parts = r.region.split("+")
        assert parts and set(parts) <= set(SAMPLE_REGIONS)
        assert all(json.loads(r.l1)[p] == r.method for p in parts)
        assert r.m0_frac >= cfg.min_mask_frac and json.loads(r.text) == {"sentence": "Fake."}
    assert (man[man.kind == "real"].region == "").all()
    assert set(sk.reason) <= {"method_missing", "misaligned", "no_mask"}
    assert not (cfg.out_root / "eval/test/manifest_xid.parquet").exists()
    assert not ((man.tid == "005") & (man.method == "FSh")).any()


def test_render_counts(selected_cfg):
    cfg = selected_cfg
    man = pd.read_parquet(render_subset(cfg, "test"))
    sk = pd.read_parquet(cfg.out_root / "eval/test/skipped.parquet")
    fr = load_frames(cfg)
    fr = fr[(fr.subset == "test") & fr.keep]
    present = sum(len(set(g.src) & set(cfg.methods)) for _, g in fr.groupby(["tid", "frame_idx"]))
    assert int((man.kind == "real").sum()) == int((fr.src == "real").sum())
    assert int((man.kind == "fake").sum()) + int((sk.reason != "method_missing").sum()) == present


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


def test_misaligned_pair_skipped(selected_cfg, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(selected_cfg.out_root, out)
    cfg = make_cfg(selected_cfg.data_root.parent, out)
    mp = out / "select/misaligned.json"
    mp.write_text(json.dumps(json.loads(mp.read_text(encoding="utf-8")) + [["004", "DF"]]), encoding="utf-8")
    man = pd.read_parquet(render_subset(cfg, "test"))
    sk = pd.read_parquet(out / "eval/test/skipped.parquet")
    assert not ((man.tid == "004") & (man.method == "DF")).any()
    assert (sk[(sk.tid == "004") & (sk.method == "DF")].reason == "misaligned").all()
    assert ((man.tid == "005") & (man.method == "DF")).any()


def test_render_reports_progress(selected_cfg, capsys):
    render_subset(selected_cfg, "val")
    err = capsys.readouterr().err
    assert "render val" in err and "ảnh=" in err
