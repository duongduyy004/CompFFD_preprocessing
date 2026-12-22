"""So TOÀN BỘ dữ liệu sinh lại (3 script mới) với dữ liệu chính: manifest, ngưỡng và từng byte ảnh/mask. Chỉ đọc.

  python compare_data.py --ref C:/duy_output/preprocessing_v2 --new C:/duy_output/preprocessing_v2_regen --parts raw rep celebdf

  raw      manifest_raw: cùng tập ảnh, cùng hộp crop; ảnh trùng từng byte.
  rep      ngưỡng trong params.json, manifest_aug, ảnh rep và mask trùng từng byte.
  celebdf  bộ mới phải đúng tập frame của bộ 518 video chính thức; so ảnh với dữ liệu chính trên các frame chung
           (bộ tham chiếu có thể lọc frame chặt hơn, nên chỉ có một phần frame chung).

Cột số thực cho phép sai số làm tròn (dữ liệu chính ghi eye_dist float32); mọi cột khác phải bằng nhau tuyệt đối.
drops.parquet không so (mới tách làm hai file, không dùng để train hay chấm).
Ảnh lệch được ghi vào <out>/lech_<phần>.csv. Mã thoát: 0 trùng hết; 1 có lệch."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from rep_core import THRESH_KEYS

# (số frame, số video, sha256 các khóa "video_id|frame_idx"): bộ 518 của kết quả chính, chép từ detector/ffd/check_data.py
CELEB_518 = (16576, 518, "3789fa73782d2f4114fd5758ce26022b3618e036d78d7c191e0c14dc39b6546d")
# sha256 của celebdf/manifest.parquet chính thức. Khớp = trùng cả hộp crop. Tập frame khớp thì CHƯA đủ (dữ liệu crop khác vẫn có thể khớp).
CELEB_518_SHA = "de49173138662a4c7d9a8a35808d8d2b7e431c4373b5be487d53bf8bf692ab5e"
RTOL, ATOL = 1e-5, 1e-4
DIFF_COLS = ["path", "reason", "frac_pixel_diff", "max_pixel_diff"]


def frame_digest(df: pd.DataFrame) -> tuple[int, int, str]:
    keys = sorted(df.video_id.astype(str) + "|" + df.frame_idx.astype(int).astype(str))
    return len(df), int(df.video_id.nunique()), hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def compare_file(a: Path, b: Path, rel: str) -> dict | None:
    """None nếu trùng byte; ngược lại mức lệch pixel."""
    miss = [n for n, p in (("tham chiếu", a), ("mới", b)) if not p.is_file()]
    if miss:
        return {"path": rel, "reason": "thiếu file ở " + ", ".join(miss)}
    ba, bb = a.read_bytes(), b.read_bytes()
    if ba == bb:
        return None
    x, y = (cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_UNCHANGED) if d else None for d in (ba, bb))
    if x is None or y is None:
        return {"path": rel, "reason": "không đọc được ảnh"}
    if x.shape != y.shape:
        return {"path": rel, "reason": "khác kích thước"}
    d = cv2.absdiff(x, y)
    return {"path": rel, "reason": "khác byte", "frac_pixel_diff": float((d > 0).mean()), "max_pixel_diff": int(d.max())}


def compare_part(name: str, a_root: Path, b_root: Path, manifest: str, path_cols, workers: int, out: Path,
                 subset: bool = False) -> int:
    """Số loại lệch. `subset`: chỉ so các dòng chung, không đòi cùng tập ảnh."""
    a, b = pd.read_parquet(a_root / manifest), pd.read_parquet(b_root / manifest)
    bad = 0
    for n, d in (("tham chiếu", a), ("mới", b)):
        if d.path.duplicated().any():
            print(f"[{name}] LỆCH: manifest {n} có path lặp")
            bad += 1
    m = a.merge(b, on="path", suffixes=("", "__new"))
    print(f"[{name}] manifest: tham chiếu {len(a)} dòng, mới {len(b)} dòng, chung {len(m)}")
    if not len(m):
        print(f"[{name}] LỆCH: không có dòng chung")
        return bad + 1
    if not subset and not len(a) == len(b) == len(m):
        only_a, only_b = sorted(set(a.path) - set(b.path)), sorted(set(b.path) - set(a.path))
        print(f"[{name}] LỆCH tập ảnh: chỉ tham chiếu có {len(only_a)} {only_a[:3]}; chỉ bản mới có {len(only_b)} {only_b[:3]}")
        bad += 1
    if set(a.columns) != set(b.columns):
        print(f"[{name}] LỆCH cột: {sorted(set(a.columns) ^ set(b.columns))}")
        bad += 1
    for c in [c for c in a.columns if c != "path" and c in b.columns]:
        x, y = m[c], m[c + "__new"]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            x, y = x.to_numpy(float), y.to_numpy(float)
            ne, extra = ~np.isclose(x, y, rtol=RTOL, atol=ATOL, equal_nan=True), f", lệch tối đa {np.nanmax(np.abs(x - y)):.3g}"
        else:
            ne = (x != y).to_numpy()
            extra = f", lệch tối đa {np.abs(x - y).max()}" if pd.api.types.is_numeric_dtype(x) else ""
        if ne.any():
            print(f"[{name}] LỆCH cột {c}: {ne.sum()}/{len(m)} dòng{extra}")
            bad += 1
    rels = [p for c in path_cols for p in m[c]]
    with ThreadPoolExecutor(workers) as ex:
        res = ex.map(lambda r: compare_file(a_root / r, b_root / r, r), rels, chunksize=64)
        diffs = [d for d in tqdm(res, total=len(rels), desc=name, disable=None) if d]
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(diffs, columns=DIFF_COLS)
    df.to_csv(out / f"lech_{name}.csv", index=False, encoding="utf-8-sig")
    print(f"[{name}] file trùng từng byte: {len(rels) - len(df)}/{len(rels)}")
    if len(df):
        print(f"[{name}] LỆCH {len(df)} file: {df.reason.value_counts().to_dict()}; pixel lệch tối đa "
              f"{df.max_pixel_diff.max()}, tỉ lệ pixel lệch median {df.frac_pixel_diff.median():.4g} → {out / f'lech_{name}.csv'}")
        bad += 1
    return bad


def check_params(ref: Path, new: Path) -> int:
    a, b = (json.loads((r / "ffpp/params.json").read_text(encoding="utf-8")) for r in (ref, new))
    bad = 0
    for k in (*THRESH_KEYS, "n_val_targets", "fallback"):
        if a.get(k) != b.get(k):
            print(f"[rep] LỆCH params.{k}: tham chiếu {a.get(k)} / mới {b.get(k)}")
            bad += 1
    print(f"[rep] ngưỡng: tham chiếu {[a.get(k) for k in THRESH_KEYS]}, mới {[b.get(k) for k in THRESH_KEYS]}")
    va, vb = a.get("versions", {}), b.get("versions", {})
    dv = {k: (va.get(k), vb.get(k)) for k in ("python", "opencv", "numpy", "torch") if va.get(k) != vb.get(k)}
    if dv:
        print(f"[rep] chú ý, phiên bản khác lúc sinh dữ liệu chính (có thể là nguyên nhân nếu lệch): {dv}")
    return bad


def check_celeb(ref: Path, new: Path, workers: int, out: Path) -> int:
    got = frame_digest(pd.read_parquet(new / "celebdf/manifest.parquet"))
    ok = got == tuple(CELEB_518)
    print(f"[celebdf] bộ mới: {got[0]} frame / {got[1]} video; tập frame so với bộ 518 chính thức "
          f"({CELEB_518[0]} / {CELEB_518[1]}): {'TRÙNG' if ok else 'LỆCH'}")
    sha = hashlib.sha256((new / "celebdf/manifest.parquet").read_bytes()).hexdigest()
    print("[celebdf] sha256 manifest so với bộ 518 chính thức: " + (
        "TRÙNG (đúng bộ đã dùng cho kết quả chính)" if sha == CELEB_518_SHA else
        f"KHÁC ({sha[:12]}…). Chưa chắc là lệch dữ liệu (phiên bản pandas/pyarrow cũng đổi byte): xem phần so frame chung"))
    return int(not ok) + compare_part("celebdf", ref / "celebdf", new / "celebdf", "manifest.parquet", ["path"],
                                      workers, out, subset=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="So toàn bộ dữ liệu sinh lại với dữ liệu chính (chỉ đọc)")
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--new", required=True, type=Path)
    ap.add_argument("--parts", nargs="+", choices=("raw", "rep", "celebdf"), required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/compare_data"), help="nơi ghi danh sách file lệch")
    ap.add_argument("--workers", type=int, default=8, help="số luồng đọc file")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.ref.resolve() == a.new.resolve():
        ap.error("--ref và --new là cùng một thư mục")
    total = 0
    for part in a.parts:
        if part == "celebdf":
            bad = check_celeb(a.ref, a.new, a.workers, a.out)
        elif part == "raw":
            bad = compare_part("raw", a.ref / "ffpp", a.new / "ffpp", "manifest_raw.parquet", ["path"], a.workers, a.out)
        else:
            bad = check_params(a.ref, a.new) + compare_part("rep", a.ref / "ffpp", a.new / "ffpp", "manifest_aug.parquet",
                                                          ["path", "mask_path"], a.workers, a.out)
        print(f"==> {part}: {'TRÙNG' if not bad else 'CÓ LỆCH'}\n", flush=True)
        total += bad
    return int(total > 0)


if __name__ == "__main__":
    sys.exit(main())
