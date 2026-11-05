"""P6 — Nạp dữ liệu. Thứ tự bắt buộc mỗi mẫu:
    1. augmentation hình học ĐỒNG THỜI lên ảnh, mask M và region_map (flip, crop ≤ 10%, resize);
       crop làm mất > 50% diện tích M → bốc lại
    2. hậu xử lý chung CHỈ lên ảnh, cho cả real và fake: JPEG q ~ U(70,100) p=0.8; down–up U(0.75,1) p=0.3
    3. adapter: tensor nhãn (RegionFactor) hoặc hội thoại chat (MLLM)

Lõi viết bằng numpy (đã chạy thử trên mặt tổng hợp). Wrapper torch ở cuối file CHƯA CHẠY THỬ với
DataLoader nhiều worker.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import cv2
import numpy as np

import config as C
from artifacts import ArtifactFailed
from companno import train_text_for_split
from compsynth import Sample, random_recipe, real_sample, render, stable_seed, target_ok
from p1_face import FaceRecord, region_masks
from storage import load_png

ART_INDEX = {"pristine": 0, **{a: i + 1 for i, a in enumerate(C.ARTIFACTS)}}


# ---------------------------------------------------------------- 1. hình học
def geometric_aug(img, mask_bin, rmap, rng):
    S = img.shape[0]
    if rng.random() < C.FLIP_P:          # vùng đã gộp trái/phải nên flip không đổi nhãn L1
        img, mask_bin, rmap = img[:, ::-1], mask_bin[:, ::-1], rmap[:, ::-1]
    frac = rng.uniform(0, C.CROP_MAX)
    cs = int(round(S * (1 - frac)))
    x0, y0 = int(rng.integers(0, S - cs + 1)), int(rng.integers(0, S - cs + 1))
    area0 = mask_bin.sum()
    mb = mask_bin[y0:y0 + cs, x0:x0 + cs]
    if area0 > 0 and mb.sum() < C.CROP_MIN_KEEP_M * area0:
        return None
    img = cv2.resize(np.ascontiguousarray(img[y0:y0 + cs, x0:x0 + cs]), (S, S), interpolation=cv2.INTER_LINEAR)
    mb = cv2.resize(mb.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
    rm = cv2.resize(np.ascontiguousarray(rmap[y0:y0 + cs, x0:x0 + cs]), (S, S), interpolation=cv2.INTER_NEAREST)
    return img, mb, rm


# ---------------------------------------------------------------- 2. hậu xử lý chung
def postprocess(img, rng):
    S = img.shape[0]
    p = {}
    if rng.random() < C.RESCALE_P:
        f = rng.uniform(*C.RESCALE_F)
        small = cv2.resize(img, (max(1, int(S * f)), max(1, int(S * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (S, S), interpolation=cv2.INTER_LINEAR)
        p["rescale"] = round(float(f), 3)
    if rng.random() < C.JPEG_P:
        q = int(rng.integers(C.JPEG_Q[0], C.JPEG_Q[1] + 1))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        p["jpeg_q"] = q
    return img, p


# ---------------------------------------------------------------- 3. adapter
def to_regionfactor(img, mask_bin, rmap, L0, L1, pair, a0_as_real=False) -> dict:
    """y_art[r] ∈ {0 pristine, 1..6 = A1..A6, −100 ignore}; A0 → −100 (hoặc 0 khi train I1)."""
    x = img.astype(np.float32) / 255.0
    x = ((x - np.array(C.CLIP_MEAN, np.float32)) / np.array(C.CLIP_STD, np.float32)).transpose(2, 0, 1)
    y_art = []
    for r in C.REGIONS:
        v = L1[r]
        if v == C.CONTROL:
            y_art.append(0 if a0_as_real else C.IGNORE_INDEX)
        elif v == "ignore":
            y_art.append(C.IGNORE_INDEX)
        else:
            y_art.append(ART_INDEX[v])
    y_art = np.array(y_art, np.int64)
    y_rbin = np.where(y_art == C.IGNORE_INDEX, C.IGNORE_INDEX, (y_art > 0).astype(np.int64))
    G = C.PATCH_GRID
    rm = region_masks(rmap)
    region_w = np.stack([cv2.resize(rm[r].astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)
                         for r in C.REGIONS])
    forg = cv2.resize(mask_bin.astype(np.float32), (G, G), interpolation=cv2.INTER_AREA)
    y_bin = 0 if (L0 == "real" or (a0_as_real and pair and pair.endswith(C.CONTROL))) else 1
    return {"image": np.ascontiguousarray(x), "y_bin": y_bin, "y_art": y_art, "y_rbin": y_rbin,
            "region_w": region_w, "forg_mask": forg, "pair": pair or "real"}


def to_mllm_chat(ann: dict, pair: str | None, split, rng, *, L1: dict, prompt="<image>\nIs this face real or manipulated? "
                 "Describe any manipulated region and artifact.") -> dict | None:
    """1 câu L5 (thiếu thì L4) + 2–3 câu L6 (≥1 pos và ≥1 neg; ảnh real toàn neg). Chỉ ảnh real hoặc ô seen;
    câu/QA nhắc ô unseen đã bị lọc. Loss chỉ tính trên token của assistant."""
    kept = train_text_for_split(ann, pair, split, L1)
    if kept is None:
        return None
    desc = list(kept["L5"]) or ([kept["L4"]] if kept["L4"] else [])
    if not desc:
        return None
    msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": str(rng.choice(desc))}]
    by = {}
    for q in kept["L6"]:
        by.setdefault(q["type"], []).append(q)
    picks = []
    if pair is not None and by.get("pos"):
        picks.append(by["pos"][int(rng.integers(len(by["pos"])))])
    if by.get("neg"):
        picks.append(by["neg"][int(rng.integers(len(by["neg"])))])
    rest = [q for q in kept["L6"] if q not in picks and q["type"] not in ("verdict",)]
    if pair is None:
        rest = [q for q in rest if q["type"] != "pos"]
    k = int(rng.integers(0, 2)) if rest else 0
    picks += [rest[i] for i in rng.choice(len(rest), size=min(k, len(rest)), replace=False)] if k else []
    for q in picks:
        msgs += [{"role": "user", "content": q["q"]}, {"role": "assistant", "content": q["a"]}]
    return {"messages": msgs}


# ---------------------------------------------------------------- train online
class CompFFDTrain:
    """Train online cho detector: real:fake = 1:1; fake chia đều 20 ô seen; mỗi lần bốc recipe mới.

    rho_a0 > 0 → điều kiện I1: tỉ lệ rho_a0 của lớp real được thay bằng ảnh A0 (nhãn real).
    A6 không render online: lấy từ a6_pool (danh sách dòng manifest train_pool có lưu pixel).
    """

    def __init__(self, face_db: Path, frame_ids: list[str], split, seed: int = 0, epoch_len: int | None = None,
                 rho_a0: float = 0.0, a6_pool: list[dict] | None = None, a6_root: Path | None = None,
                 cache_faces: bool = False):
        self.face_db, self.frames, self.split, self.seed = Path(face_db), list(frame_ids), split, seed
        self.rho_a0, self.a6_root = rho_a0, a6_root
        self.cells = split.seen_cells()
        self.a6_pool = {}
        for row in a6_pool or []:
            if row["split_tag"]["pair"] in split.seen and split.train_ok(row["L1"], row["split_tag"]["pair"]):
                self.a6_pool.setdefault(row["split_tag"]["pair"], []).append(row)
        missing = [c for c in self.cells if c[1] == "A6" and C.cell_name(*c) not in self.a6_pool]
        if missing:
            warnings.warn(f"thiếu pool A6 cho {missing}: bỏ các ô này khỏi train (ghi vào log run)")
            self.cells = [c for c in self.cells if c not in missing]
        self.len = epoch_len or 2 * len(self.frames)
        self.epoch = 0
        self.max_draws = 50
        self._cache = {} if cache_faces else None

    def __len__(self):
        return self.len

    def set_epoch(self, e: int):
        self.epoch = e

    def face(self, fid) -> FaceRecord:
        if self._cache is not None and fid in self._cache:
            return self._cache[fid]
        f = FaceRecord.load(self.face_db / f"{fid}.npz")
        if self._cache is not None:
            self._cache[fid] = f
        return f

    def _draw(self, rng, cell):
        """cell = None → real (hoặc A0 với xác suất rho_a0); cell = (vùng, loại) → fake của đúng ô đó."""
        fid = self.frames[int(rng.integers(len(self.frames)))]
        if cell is None:
            face = self.face(fid)
            if self.rho_a0 > 0 and rng.random() < self.rho_a0:
                r = C.REGIONS[int(rng.integers(len(C.REGIONS)))]
                return render(face, random_recipe(face.frame_id, r, C.CONTROL, rng)), True
            return real_sample(face), False
        r, a = cell
        if a == "A6":
            rows = self.a6_pool[C.cell_name(r, a)]
            return load_row_sample(rows[int(rng.integers(len(rows)))], self.a6_root, self.face_db), False
        face = self.face(fid)
        return render(face, random_recipe(face.frame_id, r, a, rng)), False

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        want_fake = bool(rng.random() < 0.5)
        # Ô chọn MỘT lần; mẫu hỏng chỉ bốc lại frame + recipe của cùng ô, để fake vẫn chia đều các ô seen
        # (nếu bốc lại cả ô thì ô hay bị loại — mask tràn, A5 lỗi — sẽ bị lấy mẫu ít đi).
        cell = self.cells[int(rng.integers(len(self.cells)))] if want_fake else None
        for _ in range(self.max_draws):
            try:
                s, is_a0 = self._draw(rng, cell)
            except ArtifactFailed:
                continue
            if s.L0 == "fake" and not target_ok(s):
                continue
            if not self.split.train_ok(s.L1, s.pair):     # artifact chạm ô unseen (mask tràn): bỏ, bốc lại
                continue
            g = geometric_aug(s.image, s.L2["mask_bin"], s.region_map, rng)
            if g is None:
                continue
            img, mb, rm = g
            img, _ = postprocess(img, rng)
            out = to_regionfactor(img, mb, rm, s.L0, s.L1, s.pair, a0_as_real=is_a0)
            out["is_a0"] = int(is_a0)
            return out
        raise RuntimeError(f"không bốc được mẫu hợp lệ cho ô {cell} sau {self.max_draws} lần")


# ---------------------------------------------------------------- val / test offline
def load_row_sample(row: dict, root: Path, face_db: Path) -> Sample:
    """Dựng lại Sample từ dòng manifest có lưu pixel (val/test/A6 pool)."""
    face = FaceRecord.load(Path(face_db) / f"{row['source']['frame_id']}.npz")
    img = load_png(Path(root) / row["image"]) if row.get("image") else face.image
    mb = (load_png(Path(root) / row["L2"]["mask"]) > 0) if row["L2"].get("mask") else \
        np.zeros(face.region_map.shape, bool)
    rmap = load_png(Path(root) / row["L2"]["region_map"]) if row["L2"].get("region_map") else face.region_map
    return Sample(row["id"], img, mb.astype(np.float32), rmap, row["recipe"], row["L0"], row["L1"],
                  {"mask_bin": mb, "bbox": row["L2"]["bbox"], "bbox_all": row["L2"]["bbox_all"]},
                  row["L3"], face.meta)


class CompFFDEval:
    """Val/test CompSynth. Hậu xử lý cố định theo id (giống nhau giữa mọi mô hình), áp như nhau cho real và fake.

    `cells` bắt buộc ghi rõ (không có mặc định, để không vô tình nhìn ô unseen):
      'seen'   — dùng cho val khi chọn hyperparameter/ngưỡng: ô đích seen VÀ nhãn L1 không chứa ô unseen nào.
      'unseen' — ô đích unseen (đánh giá tổ hợp).
      'all'    — toàn bộ (chỉ cho test, báo cáo cuối; gồm cả A0)."""

    def __init__(self, rows: list[dict], root: Path, face_db: Path, split, cells: str,
                 postprocess_seed: int | None = 0):
        assert cells in ("all", "seen", "unseen"), cells
        if cells != "all":
            assert split is not None, "cells='seen'/'unseen' cần split"
            st = lambda r: split.status(r["split_tag"]["pair"])
            if cells == "seen":
                rows = [r for r in rows if st(r) in ("real", "seen") and split.train_ok(r["L1"], r["split_tag"]["pair"])]
            else:
                rows = [r for r in rows if st(r) in ("real", "unseen")]
        self.rows, self.root, self.face_db, self.pp_seed = rows, Path(root), Path(face_db), postprocess_seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        s = load_row_sample(row, self.root, self.face_db)
        img = s.image
        if self.pp_seed is not None:
            img, _ = postprocess(img, np.random.default_rng(stable_seed(self.pp_seed, row["id"])))
        out = to_regionfactor(img, s.L2["mask_bin"], s.region_map, s.L0, s.L1, s.pair)
        out["id"], out["frame_id"] = row["id"], row["source"]["frame_id"]
        return out


class TorchWrap:
    """Bọc dataset numpy thành torch Dataset (CHƯA CHẠY THỬ với DataLoader).

    Là class cấp module (không lồng trong hàm) để pickle được: trên Windows, DataLoader với num_workers > 0
    khởi tạo worker bằng spawn và phải pickle dataset. Script train trên Windows phải đặt vòng train trong
    `if __name__ == "__main__":`. Với CompFFDTrain, gọi set_epoch(e) TRƯỚC khi tạo iterator mỗi epoch
    (worker spawn nhận bản sao dataset tại thời điểm đó), hoặc dùng persistent_workers=False.
    """

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def set_epoch(self, e: int):
        if hasattr(self.ds, "set_epoch"):
            self.ds.set_epoch(e)

    def __getitem__(self, i):
        import torch
        d = self.ds[i]
        return {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def as_torch(ds):
    return TorchWrap(ds)
