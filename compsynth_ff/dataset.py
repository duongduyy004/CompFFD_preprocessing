"""P8: dữ liệu cho train/eval (spec augmentation can_bang_duong_noi §2–§4). Lõi numpy + wrapper torch mỏng.

Trạng thái: chưa chạy thử trên FF++.
- FFppRawCore / FFppRawDataset: ffpp_raw/<split> (real + 5 fake, mỗi video căn độc lập); train/val/test.
- AugCore: ffpp_aug/train (rep: nhãn fake; seam: nhãn real), chỉ video train.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import Config, stage_hash
from .guards import assert_subset
from .io_utils import read_png
from .select_cells import StaleArtifactError, load_frames


class FFppRawCore:
    """Đọc ffpp_raw (spec can_bang_duong_noi §2): mỗi video căn độc lập. Giữ giao diện cũ:
    items = [(tid, frame_idx, method)] (chỉ keep); targets {L0, method, tid, frame_idx, video_id}."""

    def __init__(self, cfg: Config, subset: str):
        assert_subset(subset, {"train", "val", "test"}, "FFppRawDataset")
        self.cfg = cfg
        man = _raw_manifest(cfg)
        man = man[(man.split == subset) & man.keep]
        self._path = {(t, int(f), m): p for t, f, m, p in man[["tid", "frame_idx", "method", "path"]].itertuples(index=False)}
        self.items = sorted(self._path)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        t, f, s = self.items[i]
        img = read_png(Path(self.cfg.out_root) / self._path[(t, f, s)], cv2.IMREAD_COLOR)
        return {"image": img, "targets": {"L0": 0 if s == "real" else 1, "method": s, "tid": t, "frame_idx": f,
                                          "video_id": f"{t}_{s}"}}


def _raw_manifest(cfg: Config):
    import pandas as pd

    from .raw_export import raw_root

    man = pd.read_parquet(raw_root(cfg) / "manifest.parquet")
    want = stage_hash(cfg, "raw")
    if len(man) and not (man.config_hash == want).all():
        raise StaleArtifactError(f"ffpp_raw được tạo với config khác (hash {man.config_hash.iloc[0]} ≠ {want}); "
                                 "chạy lại export-raw --force")
    return man


def expected_videos(cfg: Config, subset: str) -> dict:
    """{video_id: nhãn} của mọi video trong split, kể cả video không còn frame keep (detector chấm điểm 0)."""
    assert_subset(subset, {"train", "val", "test"}, "expected_videos")
    man = _raw_manifest(cfg)
    man = man[man.split == subset]
    return {v: (0 if m == "real" else 1) for v, m in man[["video_id", "method"]].drop_duplicates().itertuples(index=False)}


class AugCore:
    """Đọc ffpp_aug/train (spec can_bang_duong_noi §3): rep (nhãn fake) và seam (nhãn real) theo (tid, frame).
    Dừng khi manifest khác hash stage `aug`; chỉ chấp nhận video train."""

    def __init__(self, cfg: Config):
        import pandas as pd

        from .aug_build import aug_root

        self.cfg = cfg
        man = pd.read_parquet(aug_root(cfg) / "manifest.parquet")
        want = stage_hash(cfg, "aug")
        if len(man) and not (man.config_hash == want).all():
            raise StaleArtifactError(f"ffpp_aug được tạo với config khác (hash {man.config_hash.iloc[0]} ≠ {want}); "
                                     "chạy lại build-aug --force")
        sub = load_frames(cfg).drop_duplicates("tid").set_index("tid").subset
        for t in set(man.tid):
            assert_subset(str(sub.get(t, "unknown")), {"train"}, "AugCore")
        ok = man[man.skipped == ""]
        self._lists: dict = {}
        for kind, t, f, path in ok[["kind", "tid", "frame_idx", "path"]].itertuples(index=False):
            self._lists.setdefault((kind, str(t), int(f)), []).append(path)
        self._meta = {r["path"]: r for r in ok.to_dict("records")}

    def rep(self, tid, f) -> list:
        return list(self._lists.get(("rep", str(tid), int(f)), []))

    def seam(self, tid, f) -> list:
        return list(self._lists.get(("seam", str(tid), int(f)), []))

    def read(self, path) -> np.ndarray:
        return read_png(Path(self.cfg.out_root) / path, cv2.IMREAD_COLOR)

    def meta(self, path) -> dict:
        return dict(self._meta[path])


def _to_torch(item: dict) -> dict:
    import torch

    x = torch.from_numpy(np.ascontiguousarray(item["image"][:, :, ::-1])).permute(2, 0, 1).float() / 255.0
    tg = dict(item["targets"])
    if "L1" in tg:
        tg["L1"] = torch.as_tensor(tg["L1"], dtype=torch.long)
    if "mask" in tg:
        tg["mask"] = torch.as_tensor(tg["mask"], dtype=torch.float32)
    return {"image": x, "targets": tg}


def _torch_dataset_base():
    import torch

    return torch.utils.data.Dataset


_CORES = {"FFppRawDataset": "FFppRawCore"}


def _make_wrapper(name: str):
    Base = _torch_dataset_base()
    core_cls = globals()[_CORES[name]]

    def __init__(self, *a, **kw):
        self.core = core_cls(*a, **kw)

    def __len__(self):
        return len(self.core)

    def __getitem__(self, i):
        return _to_torch(self.core[i])

    def set_epoch(self, e):
        if hasattr(self.core, "set_epoch"):
            self.core.set_epoch(e)

    def meta(self, i):
        return self.core.meta(i)

    cls = type(name, (Base,), {"__init__": __init__, "__len__": __len__, "__getitem__": __getitem__,
                               "set_epoch": set_epoch, "meta": meta, "__module__": __name__})
    cls.__qualname__ = name
    globals()[name] = cls  # tạo một lần; pickle tìm lại được qua compsynth_ff.dataset.<name>
    return cls


def __getattr__(name):  # tạo wrapper torch lười, để import module không cần torch
    if name in _CORES:
        return _make_wrapper(name)
    raise AttributeError(name)
