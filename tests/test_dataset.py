import json

import numpy as np
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.dataset import EvalCore, FFppRawCore, TrainCore
from compsynth_ff.extract import run_extract
from compsynth_ff.guards import LeakageError
from compsynth_ff.pairs import discover_targets
from compsynth_ff.render_eval import render_subset
from compsynth_ff.select_cells import run_select


@pytest.fixture(scope="module")
def ready_cfg(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("ds"))
    run_extract(cfg, discover_targets(cfg), FakeDetector, FakeParser, reencoder=fake_reenc)
    run_select(cfg)
    render_subset(cfg, "val")
    return cfg


def _split(cfg, name="FF-01"):
    return cfg.out_root / "splits" / f"{name}.json"


def _seen(cfg, name="FF-01"):
    j = json.loads(_split(cfg, name).read_text(encoding="utf-8"))
    return {f"{r}|{m}" for r, m in j["seen"]}


def test_only_seen_cells_and_balance(ready_cfg):
    ds = TrainCore(ready_cfg, _split(ready_cfg))
    items = [ds[i] for i in range(len(ds))]
    cells = {it["targets"]["cell"] for it in items[1::2]}
    assert cells and cells <= _seen(ready_cfg)
    assert sum(it["targets"]["L0"] for it in items) == len(ds) // 2
    it = items[1]
    assert it["image"].shape == (336, 336, 3) and it["image"].dtype == np.uint8
    assert it["targets"]["L1"].shape == (5,) and it["targets"]["mask"].shape == (336, 336)


def test_augmentation_mode_uses_all_valid(ready_cfg):
    valid = {f"{r}|{m}" for r, m in json.loads((ready_cfg.out_root / "select/valid_cells.json").read_text())["valid"]}
    ds = TrainCore(ready_cfg, None)
    cells = {ds[i]["targets"]["cell"] for i in range(1, len(ds), 2)}
    assert cells <= valid and not cells <= _seen(ready_cfg)


def test_epoch_changes_assignment_deterministically(ready_cfg):
    a = TrainCore(ready_cfg, _split(ready_cfg), epoch=0)
    b = TrainCore(ready_cfg, _split(ready_cfg), epoch=0)
    assert [a[i]["targets"]["cell"] for i in range(1, 21, 2)] == [b[i]["targets"]["cell"] for i in range(1, 21, 2)]
    b.set_epoch(1)
    assert [a[i]["targets"]["cell"] for i in range(1, 61, 2)] != [b[i]["targets"]["cell"] for i in range(1, 61, 2)]


def test_rho_replaces_reals(ready_cfg):
    ds = TrainCore(ready_cfg, _split(ready_cfg), rho=0.5)
    k = [ds[i]["targets"]["cell"] == "a0ff" for i in range(0, len(ds), 2)]
    assert 0.3 < np.mean(k) < 0.7
    assert all(ds[i]["targets"]["L0"] == 0 for i in range(0, len(ds), 2))


def test_a0ff_borrows_only_allowed_cells(ready_cfg):
    ds = TrainCore(ready_cfg, _split(ready_cfg), rho=1.0)
    bor = [ds[i]["targets"].get("borrowed") for i in range(0, len(ds), 2)]
    bor = [b for b in bor if b]
    assert bor and set(bor) <= _seen(ready_cfg)


def test_stale_select_artifacts_raise(ready_cfg):
    import dataclasses

    from compsynth_ff.render_eval import render_subset
    from compsynth_ff.select_cells import StaleArtifactError

    cfg2 = dataclasses.replace(ready_cfg, o_r_min=0.4)
    with pytest.raises(StaleArtifactError):
        TrainCore(cfg2, _split(ready_cfg))
    with pytest.raises(StaleArtifactError):
        render_subset(cfg2, "val")


def test_split_with_overlap_raises(ready_cfg, tmp_path):
    j = json.loads(_split(ready_cfg).read_text(encoding="utf-8"))
    j["seen"] = j["seen"] + j["unseen"][:1]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(LeakageError):
        TrainCore(ready_cfg, p)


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


def test_torch_wrappers(ready_cfg):
    torch = pytest.importorskip("torch")
    from compsynth_ff.dataset import EvalDataset, TrainDataset

    x = TrainDataset(ready_cfg, _split(ready_cfg))[1]
    assert x["image"].shape == (3, 336, 336) and x["image"].dtype == torch.float32 and 0 <= x["image"].min()
    assert x["targets"]["L1"].dtype == torch.long
    assert EvalDataset(ready_cfg, "val")[0]["image"].shape == (3, 336, 336)


def test_train_targets_same_keys(ready_cfg):
    ds = TrainCore(ready_cfg, _split(ready_cfg), rho=0.5)
    keys = {tuple(sorted(ds[i]["targets"])) for i in range(0, 40)}
    assert len(keys) == 1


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


def test_traincore_public_cell_api(ready_cfg):
    from compsynth_ff.composite import composite, item_seed, sample_sigma_q
    from compsynth_ff.align import EYE_DIST_336
    from compsynth_ff.labels import region_labels  # noqa: F401

    ds = TrainCore(ready_cfg, _split(ready_cfg))
    t, f, r, m = ds.fake_slots[0]
    assert ds.cell_ok(t, f, m, r) and m in ds.usable(t, f)
    assert (r, m) in ds.allowed and (t, f) in ds.real_frames
    rm, dm = ds.cell_masks(t, f, r, m)
    crop = ds.read_crop(t, f, "real")
    assert crop.shape == (336, 336, 3) and crop.dtype == np.uint8
    assert rm.dtype == bool and dm.dtype == bool and rm.shape == dm.shape == crop.shape[:2]
    assert not ds.cell_ok(t, f, m, "no_such_region")
    # đường _compose == composite dựng từ cell_masks
    rng = np.random.default_rng(item_seed("x"))
    img, M, _ = ds._compose(t, f, r, m, m, m, np.random.default_rng(item_seed("x")))
    sigma, q = sample_sigma_q(rng, EYE_DIST_336, ds.cfg)
    img2, M2 = composite(crop, ds.read_crop(t, f, m), rm, dm, sigma, q)
    assert (img == img2).all() and (M == M2).all()


def test_traincore_cell_ok_rejects_geo_mismatch(ready_cfg):
    ds = TrainCore(ready_cfg, _split(ready_cfg))
    t, f, r, m = ds.fake_slots[0]
    assert ds.cell_ok(t, f, m, r)
    ds.cells.loc[(t, f, m, r), "geo_iou"] = ready_cfg.geo_iou_min - 0.01
    assert not ds.cell_ok(t, f, m, r)


def test_eval_core_xid(ready_cfg):
    from compsynth_ff.labels import L1_CODE

    ev = EvalCore(ready_cfg, "val", xid=True)
    assert len(ev) > 0
    it, m = ev[0], ev.meta(0)
    assert m["kind"] == "xid" and it["targets"]["L0"] == 1
    assert it["targets"]["L1"][["eyes", "nose", "mouth", "skin", "boundary"].index(m["region"])] == L1_CODE["xid"]
    assert all(EvalCore(ready_cfg, "val").meta(i)["kind"] != "xid" for i in range(3))
