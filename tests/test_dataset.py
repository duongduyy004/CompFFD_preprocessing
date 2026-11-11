"""FFppRawCore (đọc ffpp_raw) và wrapper torch. Dữ liệu giả lập MINH HỌA. AugCore test ở test_aug_build.py."""
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.dataset import FFppRawCore
from compsynth_ff.extract import run_extract
from compsynth_ff.guards import LeakageError
from compsynth_ff.pairs import discover_targets
from compsynth_ff.raw_export import export_raw


@pytest.fixture(scope="module")
def ready_cfg(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("ds"))
    ts = discover_targets(cfg)
    run_extract(cfg, ts, FakeDetector, FakeParser, reencoder=fake_reenc)
    export_raw(cfg, ts, FakeDetector)
    return cfg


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
    # synth: target 005 (test) không có FSh
    assert not any(t["tid"] == "005" and t["method"] == "FSh" for t in tg)
    assert any(t["tid"] == "005" and t["method"] == "DF" for t in tg)


def test_wrapper_class_stable_and_picklable(ready_cfg, monkeypatch):
    import pickle

    import compsynth_ff.dataset as D

    monkeypatch.setattr(D, "_torch_dataset_base", lambda: object)
    monkeypatch.setattr(D, "_to_torch", lambda item: item)
    D.__dict__.pop("FFppRawDataset", None)
    try:
        a, b = D.FFppRawDataset, D.FFppRawDataset
        assert a is b and a.__qualname__ == "FFppRawDataset"
        inst = a(ready_cfg, "val")
        back = pickle.loads(pickle.dumps(inst))
        assert len(back) == len(inst)
    finally:
        D.__dict__.pop("FFppRawDataset", None)


def test_torch_wrappers(ready_cfg):
    torch = pytest.importorskip("torch")
    from compsynth_ff.dataset import FFppRawDataset

    x = FFppRawDataset(ready_cfg, "val")[0]
    assert x["image"].shape == (3, 336, 336) and x["image"].dtype == torch.float32
