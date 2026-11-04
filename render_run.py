"""Render một subset (P2–P5) bằng nhiều tiến trình.

- Ô CPU (A0–A5) và mẫu real: chia theo FRAME cho `workers` tiến trình (multiprocessing, chạy được trên
  Windows/spawn). Mỗi tiến trình tự đọc face_db, render, chạy P4 và ghi ảnh/mask của mẫu đạt.
- Ô A6 (SD inpainting, GPU): chỉ chạy ở tiến trình CHÍNH (một bản model SD duy nhất trên GPU), song song với
  các worker CPU.
- L5: tiến trình chính đẩy mọi mẫu đạt P4 vào L5Pool (thread, gửi request song song tới vLLM).

Kết quả không phụ thuộc số worker: mỗi mẫu có recipe/seed cố định, tên file theo id, và manifest được sắp
lại theo thứ tự (frame, ô) trước khi ghi.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config as C
from artifacts import ArtifactFailed
from companno import annotate
from compsynth import fixed_recipe, real_sample, render, stable_seed, target_ok
from p1_face import FaceRecord
from storage import sample_row, write_sample_files
from validate import check_row


@dataclass(frozen=True)
class RenderCtx:
    face_db: str
    root: str
    subset: str
    base_seed: int
    include_a0: bool
    a6: bool
    per_frame: int
    pool_real: bool
    max_attempts: int

    @property
    def save_pixels(self) -> bool:
        return self.subset in ("val", "test")


def cells_for(ctx: RenderCtx, fid: str) -> list[tuple[str, str]]:
    types = C.ARTIFACTS if ctx.a6 else [a for a in C.ARTIFACTS if a != "A6"]
    grid = [(r, a) for r, a in C.CELLS if a in types]
    if ctx.subset == "train_pool":
        rng = np.random.default_rng(stable_seed(ctx.base_seed, "pool_cells", fid))
        idx = rng.choice(len(grid), size=min(ctx.per_frame, len(grid)), replace=False)
        return [grid[i] for i in idx]
    return grid + (C.CONTROL_CELLS if ctx.include_a0 or ctx.subset == "test" else [])


def frame_jobs(ctx: RenderCtx, fid: str) -> list[tuple[int, tuple | None]]:
    """[(thứ tự trong frame, None = mẫu real | (vùng, loại, tag))]."""
    jobs = [(0, None)] if ctx.subset != "train_pool" or ctx.pool_real else []
    for k, (r, a) in enumerate(cells_for(ctx, fid)):
        jobs.append((k + 1, (r, a, ctx.subset if ctx.subset != "train_pool" else f"train_pool{k}")))
    return jobs


def run_jobs(ctx: RenderCtx, fid: str, jobs) -> list[dict]:
    """Render + P4 + ghi file cho các job của một frame. Mẫu không đạt P4 thì loại, không sửa tay; val/test cần
    đủ lưới ghép cặp nên bốc lại recipe một cách xác định (tag#attempt), tối đa max_attempts lần."""
    face = FaceRecord.load(Path(ctx.face_db) / f"{fid}.npz")
    root = Path(ctx.root)
    out = []
    for order, cell in jobs:
        res = {"order": order, "row": None, "errors": {}, "att": None, "seed": None}
        for att in range(1 if cell is None else ctx.max_attempts):
            if cell is None:
                s = real_sample(face)
            else:
                r, a, tag = cell
                rec = fixed_recipe(fid, r, a, tag if att == 0 else f"{tag}#{att}", ctx.base_seed)
                try:
                    s = render(face, rec)
                except ArtifactFailed as e:                   # ví dụ A5 lật tam giác: bốc lại recipe
                    res["errors"][f"{rec.id}#{att}"] = [f"artifact:{e}"]
                    continue
                s.L3["attempt"] = att
            if s.L0 == "fake" and not target_ok(s):            # o_r vùng đích < 0.3
                res["errors"][f"{s.id}#{att}"] = [f"label:target_not_labeled o_r={s.L3['o_r'][s.recipe['region']]}"]
                continue
            seed = s.recipe["seed"] if s.recipe else stable_seed(ctx.base_seed, s.id)
            ann = annotate(s.L0, s.L1, s.L3, seed, llm=None)      # L4 + L6; L5 sinh song song ở tiến trình chính
            keep_px = ctx.save_pixels or (s.recipe is not None and s.recipe["artifact"] == "A6")
            row = sample_row(s, ctx.subset, ann, root, keep_px, write=False)
            err = check_row(row, s.image, face.image, s.L2["mask_bin"])
            res["errors"][f"{s.id}#{att}"] = err
            if not err:
                write_sample_files(s, row, root)
                res.update(row=row, att=att, seed=seed)
                break
        out.append(res)
    return out


# ---------------------------------------------------------------- worker (cấp module để pickle được trên Windows)
def _init_worker():
    import cv2
    cv2.setNumThreads(1)          # mỗi tiến trình 1 luồng OpenCV, tránh tranh CPU giữa các worker


def _worker(arg):
    ctx, fi, fid = arg
    jobs = [j for j in frame_jobs(ctx, fid) if j[1] is None or j[1][1] != "A6"]
    return fi, fid, run_jobs(ctx, fid, jobs)


def render_subset(ctx: RenderCtx, fids: list[str], workers: int = 1, l5pool=None, log_every: int = 200) -> dict:
    results: list[tuple[int, list[dict]]] = []          # (chỉ số frame, kết quả)
    lock = threading.Lock()
    t0 = time.time()
    n_done = [0]

    def collect(fi, res):
        with lock:
            results.append((fi, res))
            for r in res:
                if r["row"] is not None and l5pool is not None:
                    l5pool.submit(r["row"], r["seed"])
            n_done[0] += 1
            if n_done[0] % log_every == 0:
                print(f"  render CPU: {n_done[0]}/{len(fids)} frame, {n_done[0] / (time.time() - t0):.1f} frame/s",
                      flush=True)

    def cpu_part():
        args = [(ctx, fi, fid) for fi, fid in enumerate(fids)]
        if workers <= 1:
            for a in args:
                fi, _, res = _worker(a)
                collect(fi, res)
            return
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            for fi, _, res in pool.imap_unordered(_worker, args, chunksize=4):
                collect(fi, res)

    if ctx.a6:
        # CPU chạy ở thread nền (điều phối các worker); A6 chạy ở thread chính, dùng GPU
        th = threading.Thread(target=cpu_part, name="cpu-render")
        th.start()
        t6 = time.time()
        for fi, fid in enumerate(fids):
            jobs = [j for j in frame_jobs(ctx, fid) if j[1] is not None and j[1][1] == "A6"]
            if jobs:
                res = run_jobs(ctx, fid, jobs)
                with lock:
                    results.append((fi, res))
                    for r in res:
                        if r["row"] is not None and l5pool is not None:
                            l5pool.submit(r["row"], r["seed"])
            if (fi + 1) % log_every == 0:
                print(f"  render A6: {fi + 1}/{len(fids)} frame, {(time.time() - t6) / (fi + 1):.1f} s/frame", flush=True)
        th.join()
    else:
        cpu_part()

    flat = sorted(((fi, r["order"], r) for fi, res in results for r in res), key=lambda x: (x[0], x[1]))
    rows, errors, per_cell, retries = [], {}, Counter(), Counter()
    for _, _, r in flat:
        errors.update(r["errors"])
        if r["row"] is not None:
            rows.append(r["row"])
            per_cell[r["row"]["split_tag"]["pair"] or "real"] += 1
            retries[r["att"]] += 1
    return {"rows": rows, "errors": errors, "per_cell": per_cell, "retries": retries,
            "sec": round(time.time() - t0, 1)}
