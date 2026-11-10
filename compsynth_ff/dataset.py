"""P8: dữ liệu cho train/eval. Lõi numpy (test được không cần torch) + wrapper torch mỏng.

Trạng thái: chưa chạy thử trên FF++.
- TrainCore / TrainDataset: real:fake = 1:1; fake ghép online từ ô được phép (ô seen của split, hoặc mọi ô hợp lệ
  khi split_path=None — arm augmentation của detector); ô gán bằng permuted block trong từng video; rho > 0 thay
  real bằng A0-FF (điều kiện I1). Chỉ video train chính thức.
- EvalCore / EvalDataset: đọc ảnh đã render (val/test). Ảnh tách khỏi targets. xid=True đọc đối chứng XID.
- FFppRawCore / FFppRawDataset: crop real + 5 fake gốc FF++ theo frame keep (train/val/test); targets có frame_idx, video_id.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .align import EYE_DIST_336
from .composite import composite, item_seed, jpeg, pick_borrowed_method, sample_sigma_q
from .config import Config
from .diff import dm_mask
from .extract import target_dir
from .guards import LeakageError, assert_seen, assert_subset
from .io_utils import read_png
from .labels import L1_CODE, region_labels
from .regions import REGIONS, build_regions, region_mask
from .render_eval import _load_select
from .select_cells import load_frames

L0_CODE = {"real": 0, "fake": 1, "a0ff": 0, "xid": 1}  # xid: dương tính của AUC(real vs XID)


def _l1_array(l1: dict) -> np.ndarray:
    return np.array([L1_CODE[l1[r]] for r in REGIONS], np.int64)


class TrainCore:
    """Public contract (dùng lại bởi detector): thuộc tính `real_frames` (list (tid, frame_idx) real, đã sort) và
    `allowed` (set (region, method) được phép); phương thức usable, cell_ok, cell_masks, read_crop."""

    def __init__(self, cfg: Config, split_path: Path | None = None, rho: float = 0.0, epoch: int = 0):
        self.cfg, self.rho = cfg, float(rho)
        S = _load_select(cfg)
        self.tau, self.c, self.mis = S["tau"], S["c"], S["misaligned"]
        valid = set(S["valid"])
        if split_path is not None:
            sp = json.loads(Path(split_path).read_text(encoding="utf-8"))
            seen = {tuple(x) for x in sp["seen"]}
            unseen = {tuple(x) for x in sp["unseen"]}
            if seen & unseen:
                raise LeakageError(f"Split {split_path}: ô vừa seen vừa unseen {sorted(seen & unseen)}")
            self.allowed = seen & valid
        else:
            self.allowed = valid
        fr = load_frames(cfg)
        fr = fr[(fr.subset == "train") & fr.keep]
        for s in fr.subset.unique():
            assert_subset(s, {"train"}, "TrainCore")
        cells = S["cells"]
        self.cells = cells[cells.subset == "train"].set_index(["tid", "frame_idx", "method", "region"])
        self.present = {(t, int(f)): sorted(set(g.src) & set(cfg.methods))
                        for (t, f), g in fr.groupby(["tid", "frame_idx"])}
        self.real_frames = sorted((t, int(f)) for t, f in fr[fr.src == "real"][["tid", "frame_idx"]].itertuples(index=False))
        self.set_epoch(epoch)

    def usable(self, tid, f):
        return [m for m in self.present.get((tid, f), []) if (tid, m) not in self.mis]

    def cell_ok(self, tid, f, m, r):
        try:
            c = self.cells.loc[(tid, f, m, r)]
        except KeyError:
            return False
        return (not bool(c.lost)) and float(c.o_r) >= self.cfg.o_r_min and float(c.geo_iou) >= self.cfg.geo_iou_min

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        by_vid: dict = {}
        for t, f in self.real_frames:
            by_vid.setdefault(t, []).append(f)
        assign = []
        for t in sorted(by_vid):
            rng = np.random.default_rng(item_seed(t, "assign", str(self.epoch)))
            block = sorted(self.allowed)
            block = [block[i] for i in rng.permutation(len(block))]
            p = 0
            for f in by_vid[t]:
                us = set(self.usable(t, f))
                for k in range(len(block)):
                    r, m = block[(p + k) % len(block)]
                    if m in us and self.cell_ok(t, f, m, r):
                        assert_seen((r, m), self.allowed)
                        assign.append((t, f, r, m))
                        p = (p + k + 1) % len(block)
                        break
        if not assign:
            raise LeakageError("Không có mẫu fake nào hợp lệ cho tập ô được phép")
        self.fake_slots = assign

    def __len__(self) -> int:
        return 2 * len(self.real_frames)

    def _imgs(self, tid, f, src):
        d = target_dir(self.cfg, tid)
        return (read_png(d / "crops" / f"{f:05d}_{src}.png", cv2.IMREAD_COLOR),
                read_png(d / "parse" / f"{f:05d}_{src}.png", cv2.IMREAD_UNCHANGED) if src != "reenc" else None,
                read_png(d / "de" / f"{f:05d}_{src}.png", cv2.IMREAD_UNCHANGED) if src not in ("real",) else None)

    def read_crop(self, tid, f, src) -> np.ndarray:
        """Crop BGR uint8 của (tid, frame f, nguồn src: 'real' | method | 'reenc')."""
        return self._imgs(tid, f, src)[0]

    def cell_masks(self, tid, f, r, m):
        """(region_mask(labels, r), dm_mask(de, tau, de_scale)) bool, cỡ crop, cho ô (r, m) của frame (tid, f)."""
        _, pr, _ = self._imgs(tid, f, "real")
        _, pf, de = self._imgs(tid, f, m)
        labels = build_regions(pr, pf, EYE_DIST_336, self.c, self.cfg).labels
        return region_mask(labels, r), dm_mask(de, self.tau, self.cfg.de_scale)

    def _compose(self, tid, f, r, m, src_name, label, rng):
        real, pr, _ = self._imgs(tid, f, "real")
        _, pf, de = self._imgs(tid, f, m)
        src = self._imgs(tid, f, src_name)[0]
        sigma, q = sample_sigma_q(rng, EYE_DIST_336, self.cfg)
        labels = build_regions(pr, pf, EYE_DIST_336, self.c, self.cfg).labels
        rm, dm = self.cell_masks(tid, f, r, m)
        img, M = composite(real, src, rm, dm, sigma, q)
        return img, M, region_labels(labels, M, r, label, self.cfg)

    def __getitem__(self, i: int) -> dict:
        k = i // 2
        if i % 2 == 1:
            t, f, r, m = self.fake_slots[k % len(self.fake_slots)]
            rng = np.random.default_rng(item_seed(t, f, f"{r}|{m}", "train", str(self.epoch), str(i)))
            img, M, l1 = self._compose(t, f, r, m, m, m, rng)
            return {"image": img, "targets": {"L0": 1, "L1": _l1_array(l1), "mask": M, "cell": f"{r}|{m}", "borrowed": ""}}
        t, f = self.real_frames[k]
        rng = np.random.default_rng(item_seed(t, f, "real", "train", str(self.epoch), str(i)))
        if self.rho > 0 and rng.random() < self.rho and (t, "reenc") not in self.mis:
            us = self.usable(t, f)
            for _ in range(30):
                r = REGIONS[int(rng.integers(0, len(REGIONS)))]
                if not us:
                    break
                bm = pick_borrowed_method(rng, us)
                if (r, bm) in self.allowed and self.cell_ok(t, f, bm, r):  # không mượn hình dạng mask của ô unseen
                    img, M, l1 = self._compose(t, f, r, bm, "reenc", "a0ff", rng)
                    return {"image": img, "targets": {"L0": 0, "L1": _l1_array(l1), "mask": M, "cell": "a0ff",
                                                      "borrowed": f"{r}|{bm}"}}
        real, pr, _ = self._imgs(t, f, "real")
        _, q = sample_sigma_q(rng, EYE_DIST_336, self.cfg)
        lab = build_regions(pr, pr, EYE_DIST_336, self.c, self.cfg).labels
        z = np.zeros(real.shape[:2], np.float32)
        l1 = region_labels(lab, z, None, "pristine", self.cfg)
        return {"image": jpeg(real, q), "targets": {"L0": 0, "L1": _l1_array(l1), "mask": z, "cell": "real", "borrowed": ""}}


class EvalCore:
    def __init__(self, cfg: Config, subset: str, xid: bool = False):
        """xid=True: đọc đối chứng ghép chéo danh tính (manifest_xid.parquet) thay cho manifest chính."""
        assert_subset(subset, {"val", "test"}, "EvalDataset")
        import pandas as pd

        self.cfg = cfg
        name = "manifest_xid.parquet" if xid else "manifest.parquet"
        self.man = pd.read_parquet(Path(cfg.out_root) / "eval" / subset / name)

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
    def __init__(self, cfg: Config, subset: str):
        assert_subset(subset, {"train", "val", "test"}, "FFppRawDataset")
        self.cfg = cfg
        fr = load_frames(cfg)
        fr = fr[(fr.subset == subset) & fr.keep & fr.src.isin(("real",) + tuple(cfg.methods))]
        self.items = sorted((t, int(f), s) for t, f, s in fr[["tid", "frame_idx", "src"]].itertuples(index=False))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        t, f, s = self.items[i]
        img = read_png(target_dir(self.cfg, t) / "crops" / f"{f:05d}_{s}.png", cv2.IMREAD_COLOR)
        return {"image": img, "targets": {"L0": 0 if s == "real" else 1, "method": s, "tid": t, "frame_idx": f,
                                          "video_id": f"{t}_{s}"}}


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
