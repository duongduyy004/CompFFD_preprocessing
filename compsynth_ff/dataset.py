"""P8: dữ liệu cho train/eval. Lõi numpy (test được không cần torch) + wrapper torch mỏng.

Trạng thái: chưa chạy thử trên FF++.
- TrainCore / TrainDataset (spec augmentation 11/11 §4.1): real:fake = 1:1; mục fake = ảnh ghép do sampler bốc
  (cùng logic với render và detector), hoặc fake gốc khi không bốc được mask (fallback). Chỉ video train chính thức.
- EvalCore / EvalDataset: đọc ảnh đã render (val/test); dừng khi manifest được render với config khác.
- FFppRawCore / FFppRawDataset: crop real + 5 fake gốc FF++ theo frame keep (train/val/test).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .align import EYE_DIST_336
from .composite import composite, item_seed, jpeg, sample_sigma_q
from .config import Config, stage_hash
from .extract import target_dir
from .guards import assert_subset
from .io_utils import read_png
from .labels import L1_CODE, region_labels
from .regions import REGIONS, build_regions
from .render_eval import _load_select
from .sampler import CellIndex, MaskSample, build_m0, sample_plan
from .select_cells import StaleArtifactError, load_frames

L0_CODE = {"real": 0, "fake": 1}
MAX_FRAME_TRIES = 30


def _l1_array(l1: dict) -> np.ndarray:
    return np.array([L1_CODE[l1[r]] for r in REGIONS], np.int64)


class TrainCore:
    """Public contract (detector dùng): real_frames, usable, read_crop, sample_mask, compose."""

    def __init__(self, cfg: Config, epoch: int = 0):
        self.cfg = cfg
        S = _load_select(cfg)
        self.tau, self.c, self.mis = S["tau"], S["c"], S["misaligned"]
        fr = load_frames(cfg)
        fr = fr[(fr.subset == "train") & fr.keep]
        for s in fr.subset.unique():
            assert_subset(s, {"train"}, "TrainCore")
        cells = S["cells"]
        self.index = CellIndex.from_cells(cells[cells.subset == "train"], cfg)
        self.present = {(t, int(f)): sorted(set(g.src) & set(cfg.methods))
                        for (t, f), g in fr.groupby(["tid", "frame_idx"])}
        self.real_frames = sorted((t, int(f)) for t, f in fr[fr.src == "real"][["tid", "frame_idx"]].itertuples(index=False))
        self.epoch = int(epoch)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return 2 * len(self.real_frames)

    def usable(self, tid, f) -> list:
        return [m for m in self.present.get((tid, f), []) if (tid, m) not in self.mis]

    def _png(self, tid, f, sub, src, flag):
        return read_png(target_dir(self.cfg, tid) / sub / f"{f:05d}_{src}.png", flag)

    def read_crop(self, tid, f, src) -> np.ndarray:
        """Crop BGR uint8 của (tid, frame f, nguồn src: 'real' | method | 'reenc')."""
        return self._png(tid, f, "crops", src, cv2.IMREAD_COLOR)

    def read_parse(self, tid, f, src) -> np.ndarray:
        return self._png(tid, f, "parse", src, cv2.IMREAD_UNCHANGED)

    def read_de(self, tid, f, m) -> np.ndarray:
        return self._png(tid, f, "de", m, cv2.IMREAD_UNCHANGED)

    def sample_mask(self, tid, f, rng: np.random.Generator, method: str | None = None) -> MaskSample | None:
        plan = sample_plan(self.index, tid, f, self.usable(tid, f), rng, self.cfg, method=method)
        if plan is None:
            return None
        m0 = build_m0(self.read_parse(tid, f, "real"), self.read_parse(tid, f, plan.method),
                      self.read_de(tid, f, plan.method), plan.regions, self.tau, self.c, self.cfg)
        return MaskSample(plan.method, plan.regions, m0, float(m0.sum()) / m0.size)

    def compose(self, tid, f, ms: MaskSample, rng: np.random.Generator) -> tuple:
        """(ảnh ghép BGR uint8 đã JPEG, M float). σ, q bốc từ rng trước khi ghép."""
        sigma, q = sample_sigma_q(rng, EYE_DIST_336, self.cfg)
        return composite(self.read_crop(tid, f, "real"), self.read_crop(tid, f, ms.method), ms.M0, ms.M0, sigma, q)

    def _fake_frame(self, k: int, rng) -> tuple:
        t, f = self.real_frames[k]
        for _ in range(MAX_FRAME_TRIES):
            if self.usable(t, f):
                return t, f
            t, f = self.real_frames[int(rng.integers(0, len(self.real_frames)))]
        raise RuntimeError(f"Không tìm được frame train có method dùng được sau {MAX_FRAME_TRIES} lần")

    def __getitem__(self, i: int) -> dict:
        k = i // 2
        if i % 2 == 0:
            t, f = self.real_frames[k]
            rng = np.random.default_rng(item_seed(t, f, "real", "train", str(self.epoch), str(i)))
            real, pr = self.read_crop(t, f, "real"), self.read_parse(t, f, "real")
            _, q = sample_sigma_q(rng, EYE_DIST_336, self.cfg)
            z = np.zeros(real.shape[:2], np.float32)
            lab = build_regions(pr, pr, EYE_DIST_336, self.c, self.cfg).labels
            l1 = region_labels(lab, z, (), "pristine", self.cfg)
            return {"image": jpeg(real, q), "targets": {"L0": 0, "L1": _l1_array(l1), "mask": z, "method": "",
                                                        "regions": "", "fallback": False}}
        t0, f0 = self.real_frames[k]
        rng = np.random.default_rng(item_seed(t0, f0, "fake", "train", str(self.epoch), str(i)))
        t, f = self._fake_frame(k, rng)
        us = self.usable(t, f)
        m = str(us[int(rng.integers(0, len(us)))])
        ms = self.sample_mask(t, f, rng, method=m)
        if ms is None:
            _, q = sample_sigma_q(rng, EYE_DIST_336, self.cfg)
            src = self.read_crop(t, f, m)
            l1 = {r: "ignore" for r in REGIONS}
            return {"image": jpeg(src, q), "targets": {"L0": 1, "L1": _l1_array(l1),
                                                       "mask": np.zeros(src.shape[:2], np.float32), "method": m,
                                                       "regions": "", "fallback": True}}
        img, M = self.compose(t, f, ms, rng)
        lab = build_regions(self.read_parse(t, f, "real"), self.read_parse(t, f, m), EYE_DIST_336, self.c,
                            self.cfg).labels
        l1 = region_labels(lab, M, ms.regions, m, self.cfg)
        return {"image": img, "targets": {"L0": 1, "L1": _l1_array(l1), "mask": M, "method": m,
                                          "regions": "+".join(ms.regions), "fallback": False}}


class EvalCore:
    def __init__(self, cfg: Config, subset: str):
        assert_subset(subset, {"val", "test"}, "EvalDataset")
        import pandas as pd

        self.cfg = cfg
        self.man = pd.read_parquet(Path(cfg.out_root) / "eval" / subset / "manifest.parquet")
        want = stage_hash(cfg, "render")
        if len(self.man) and not (self.man.config_hash == want).all():
            raise StaleArtifactError(f"eval/{subset} được render với config khác (hash "
                                     f"{self.man.config_hash.iloc[0]} ≠ {want}); chạy lại render --subset {subset}")

    def __len__(self) -> int:
        return len(self.man)

    def _row(self, i: int) -> dict:
        return self.man.iloc[i].to_dict()  # truy cập theo key: Series có thuộc tính trùng tên cột (vd. .flags)

    def __getitem__(self, i: int) -> dict:
        """targets chỉ gồm số (collate mặc định của PyTorch); metadata lấy qua meta(i)."""
        r = self._row(i)
        img = cv2.imdecode(np.fromfile(str(Path(self.cfg.out_root) / r["path"]), np.uint8), cv2.IMREAD_COLOR)
        return {"image": img, "targets": {"L0": L0_CODE[r["kind"]], "L1": _l1_array(json.loads(r["l1"])),
                                          "index": int(i)}}

    def meta(self, i: int) -> dict:
        r = self._row(i)
        return {"kind": r["kind"], "region": r["region"], "method": r["method"], "tid": r["tid"],
                "frame_idx": int(r["frame_idx"]), "text": json.loads(r["text"]), "flags": json.loads(r["flags"])}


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


_CORES = {"TrainDataset": "TrainCore", "EvalDataset": "EvalCore", "FFppRawDataset": "FFppRawCore"}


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
