import dataclasses
import json

import numpy as np
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
import compsynth_ff.dataset as D
from compsynth_ff.dataset import EvalCore, FFppRawCore, TrainCore
from compsynth_ff.extract import run_extract
from compsynth_ff.guards import LeakageError
from compsynth_ff.pairs import discover_targets
from compsynth_ff.render_eval import render_subset
from compsynth_ff.sampler import CellIndex, build_m0, sample_plan
from compsynth_ff.select_cells import StaleArtifactError, run_select


@pytest.fixture(scope="module")
def ready_cfg(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("ds"))
    run_extract(cfg, discover_targets(cfg), FakeDetector, FakeParser, reencoder=fake_reenc)
    run_select(cfg)
    render_subset(cfg, "val")
    from compsynth_ff.raw_export import export_raw

    export_raw(cfg, discover_targets(cfg), FakeDetector)
    return cfg


def test_traincore_balance_keys_train_only(ready_cfg):
    from compsynth_ff.select_cells import load_frames

    ds = TrainCore(ready_cfg)
    fr = load_frames(ready_cfg)
    train = set(fr[fr.subset == "train"].tid)
    assert {t for t, _ in ds.real_frames} <= train
    items = [ds[i] for i in range(min(len(ds), 40))]
    assert sum(it["targets"]["L0"] for it in items) == len(items) // 2
    assert len({tuple(sorted(it["targets"])) for it in items}) == 1
    assert set(items[0]["targets"]) == {"L0", "L1", "mask", "method", "regions", "fallback"}
    it = items[1]
    assert it["image"].shape == (336, 336, 3) and it["image"].dtype == np.uint8 and it["targets"]["L1"].shape == (5,)


def test_sample_mask_matches_table(ready_cfg):
    ds = TrainCore(ready_cfg)
    hits = 0
    for t, f in ds.real_frames[:20]:
        us = ds.usable(t, f)
        if not us:
            continue
        ms = ds.sample_mask(t, f, np.random.default_rng(3))
        plan = sample_plan(ds.index, t, f, us, np.random.default_rng(3), ready_cfg)
        assert (ms is None) == (plan is None)
        if ms is None:
            continue
        hits += 1
        assert (ms.method, ms.regions) == (plan.method, plan.regions)
        assert int(ms.M0.sum()) == plan.area and ms.m0_frac == pytest.approx(plan.area / 336 ** 2)
        assert (ms.M0 == build_m0(ds.read_parse(t, f, "real"), ds.read_parse(t, f, ms.method),
                                  ds.read_de(t, f, ms.method), ms.regions, ds.tau, ds.c, ready_cfg)).all()
    assert hits > 0


def test_fallback_when_no_mask(ready_cfg, monkeypatch):
    ds = TrainCore(ready_cfg)
    monkeypatch.setattr(D, "sample_plan", lambda *a, **k: None)
    seen = []
    real_jpeg = D.jpeg
    monkeypatch.setattr(D, "jpeg", lambda img, q: (seen.append(img.copy()), real_jpeg(img, q))[1])
    it = ds[1]
    t, f = ds.real_frames[0]
    assert it["targets"]["fallback"] is True and it["targets"]["L0"] == 1
    assert it["targets"]["method"] in ds.usable(t, f) and it["targets"]["regions"] == ""
    assert np.array_equal(seen[-1], ds.read_crop(t, f, it["targets"]["method"]))


def test_frame_with_no_usable_method_resamples(ready_cfg, monkeypatch):
    ds = TrainCore(ready_cfg)
    t0, f0 = ds.real_frames[0]
    orig = ds.usable
    monkeypatch.setattr(ds, "usable", lambda t, f: [] if (t, f) == (t0, f0) else orig(t, f))
    assert ds[1]["targets"]["L0"] == 1
    monkeypatch.setattr(ds, "usable", lambda t, f: [])
    with pytest.raises(RuntimeError):
        ds[1]


def test_stale_select_artifacts_raise(ready_cfg):
    cfg2 = dataclasses.replace(ready_cfg, boundary_c=0.15)
    with pytest.raises(StaleArtifactError):
        TrainCore(cfg2)
    with pytest.raises(StaleArtifactError):
        render_subset(cfg2, "val")


def test_eval_core_stale_manifest(ready_cfg, tmp_path):
    import shutil

    import pandas as pd

    out = tmp_path / "out"
    shutil.copytree(ready_cfg.out_root, out)
    cfg = dataclasses.replace(ready_cfg, out_root=out)
    mp = out / "eval/val/manifest.parquet"
    man = pd.read_parquet(mp)
    man["config_hash"] = "deadbeef0000"
    man.to_parquet(mp, index=False)
    with pytest.raises(StaleArtifactError):
        EvalCore(cfg, "val")


def test_torch_wrappers(ready_cfg):
    torch = pytest.importorskip("torch")
    from compsynth_ff.dataset import EvalDataset, TrainDataset

    x = TrainDataset(ready_cfg)[1]
    assert x["image"].shape == (3, 336, 336) and x["image"].dtype == torch.float32 and 0 <= x["image"].min()
    assert x["targets"]["L1"].dtype == torch.long
    assert EvalDataset(ready_cfg, "val")[0]["image"].shape == (3, 336, 336)


def test_eval_core(ready_cfg):
    with pytest.raises(LeakageError):
        EvalCore(ready_cfg, "train")
    ev = EvalCore(ready_cfg, "val")
    it = ev[0]
    assert it["image"].shape == (336, 336, 3) and "L0" in it["targets"] and "image" not in it["targets"]


def test_eval_targets_collatable_and_meta(ready_cfg):
    ev = EvalCore(ready_cfg, "val")
    for i in (0, len(ev) - 1):
        tg = ev[i]["targets"]
        assert all(isinstance(v, (int, np.ndarray)) for v in tg.values()), tg
        assert tg["index"] == i
        m = ev.meta(i)
        assert {"kind", "region", "method", "tid", "text", "flags"} <= set(m)


def test_wrapper_class_stable_and_picklable(ready_cfg, monkeypatch):
    import pickle

    import compsynth_ff.dataset as D

    monkeypatch.setattr(D, "_torch_dataset_base", lambda: object)
    monkeypatch.setattr(D, "_to_torch", lambda item: item)
    D.__dict__.pop("EvalDataset", None)
    try:
        a, b = D.EvalDataset, D.EvalDataset
        assert a is b and a.__qualname__ == "EvalDataset"
        inst = a(ready_cfg, "val")
        back = pickle.loads(pickle.dumps(inst))
        assert len(back) == len(inst)
    finally:
        D.__dict__.pop("EvalDataset", None)


def test_ffpp_raw_core(ready_cfg):
    with pytest.raises(LeakageError):
        FFppRawCore(ready_cfg, "dev")
    ds = FFppRawCore(ready_cfg, "train")
    labs = [ds[i]["targets"] for i in range(len(ds))]
    assert {t["method"] for t in labs} == {"real", "DF", "F2F", "FS", "NT", "FSh"}
    assert all((t["L0"] == 0) == (t["method"] == "real") for t in labs)


def test_ffpp_raw_core_test_subset_and_ids(ready_cfg):
    ds = FFppRawCore(ready_cfg, "test")
    assert len(ds) > 0
    tg = [ds[i]["targets"] for i in range(len(ds))]
    assert all(t["video_id"] == f"{t['tid']}_{t['method']}" for t in tg)
    assert all(isinstance(t["frame_idx"], int) for t in tg)
    assert all(t["L0"] == 0 for t in tg if t["method"] == "real")
    assert all(t["video_id"].endswith("_real") for t in tg if t["L0"] == 0)
    # synth: target 005 (test) không có FSh
    assert not any(t["tid"] == "005" and t["method"] == "FSh" for t in tg)
    assert any(t["tid"] == "005" and t["method"] == "DF" for t in tg)


