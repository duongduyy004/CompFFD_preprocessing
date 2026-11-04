"""P5 — Lưu trữ: manifest (Parquet nếu có pyarrow, không thì JSONL), mask PNG, ảnh PNG (val/test), dataset card.

Mỗi dòng manifest một mẫu: id, source, recipe, L0, L1, L2, L3, L4, L5, L6, split_tag, image.
Trường lồng nhau lưu dạng chuỗi JSON để schema Parquet đơn giản và đọc được bằng mọi công cụ.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .compsynth import Sample

JSON_FIELDS = ("source", "recipe", "L1", "L2", "L3", "L6", "L5", "split_tag")


def image_hash(img: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()[:16]


def save_png(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), arr):
        raise IOError(path)


def load_png(path: Path) -> np.ndarray:
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise IOError(path)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB) if a.ndim == 3 else a


def sample_row(s: Sample, subset: str, ann: dict | None, root: Path, save_pixels: bool, write: bool = True) -> dict:
    """Trả về một dòng manifest; write=True thì ghi mask (và ảnh nếu save_pixels) ra đĩa.
    Gọi write=False để kiểm tra P4 trước, đạt rồi mới gọi write_sample_files."""
    m = s.meta
    mask_rel = None
    if s.L0 == "fake":
        mask_rel = f"masks/{subset}/{s.id}.png"
    rmap_rel = None
    if s.recipe is not None and s.recipe["artifact"] == "A5":   # warp làm dịch vùng: lưu region_map sau warp
        rmap_rel = f"masks/{subset}/{s.id}__rmap.png"
    img_rel = None
    if save_pixels:
        img_rel = f"images/{subset}/{s.id}.png"
    row = {
        "id": s.id,
        "source": {k: m.get(k) for k in ("dataset", "video", "frame", "identity", "frame_id")},
        "recipe": s.recipe,
        "L0": s.L0,
        "L1": s.L1,
        "L2": {"mask": mask_rel, "region_map": rmap_rel, "bbox": s.L2["bbox"], "bbox_all": s.L2["bbox_all"]},
        "L3": s.L3,
        "L4": ann["L4"] if ann else None,
        "L5": ann["L5"] if ann else [],
        "L6": ann["L6"] if ann else [],
        "split_tag": {"pair": s.pair, "subset": subset},
        "image": img_rel,
        "image_sha": image_hash(s.image),
    }
    if write:
        write_sample_files(s, row, root)
    return row


def write_sample_files(s: Sample, row: dict, root: Path):
    if row["L2"]["mask"]:
        save_png(root / row["L2"]["mask"], s.L2["mask_bin"].astype(np.uint8) * 255)
    if row["L2"]["region_map"]:
        save_png(root / row["L2"]["region_map"], s.region_map)
    if row["image"]:
        save_png(root / row["image"], s.image)


def _encode(row: dict) -> dict:
    return {k: (json.dumps(v, ensure_ascii=False) if k in JSON_FIELDS else v) for k, v in row.items()}


def _decode(row: dict) -> dict:
    return {k: (json.loads(v) if k in JSON_FIELDS and isinstance(v, str) else v) for k, v in row.items()}


def write_manifest(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = [_encode(r) for r in rows]
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = path.with_suffix(".parquet")
        pq.write_table(pa.Table.from_pylist(enc), path)
    except ImportError:
        path = path.with_suffix(".jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in enc:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def read_manifest(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        for suf in (".parquet", ".jsonl"):
            if path.with_suffix(suf).exists():
                path = path.with_suffix(suf)
                break
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return [_decode(r) for r in pq.read_table(path).to_pylist()]
    with open(path, encoding="utf-8") as f:
        return [_decode(json.loads(line)) for line in f if line.strip()]


def write_dataset_card(root: Path, info: dict) -> Path:
    """Dataset card: phiên bản, hash từ điển/template, LLM + prompt, tỉ lệ loại ở P4.
    Đổi bất kỳ thành phần nào thì sinh lại và tăng COMPSYNTH_VERSION."""
    from .companno import TEMPLATE_VERSION, vocab_hash
    lines = [f"# CompSynth dataset card — v{C.COMPSYNTH_VERSION}", "",
             f"- Ngày sinh: {date.today().isoformat()}",
             f"- Template: {TEMPLATE_VERSION}; hash từ điển + template: `{vocab_hash()}`",
             f"- Cường độ đã hiệu chỉnh: {C.STRENGTH_CALIBRATED} (STRENGTH_RANGE = {C.STRENGTH_RANGE})",
             f"- σ_m ~ U{C.SIGMA_M}, morph k ∈ {C.MASK_MORPH_K}; ngưỡng o_r: ≥{C.O_R_POS} → A_k, <{C.O_R_NEG} → pristine",
             ""]
    for k, v in info.items():
        lines.append(f"## {k}\n\n```json\n{json.dumps(v, ensure_ascii=False, indent=2)}\n```\n")
    p = Path(root) / "dataset_card.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p
