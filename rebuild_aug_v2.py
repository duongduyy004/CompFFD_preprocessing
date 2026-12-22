"""Bổ sung rep cho dữ liệu preprocessing v2 đã có, không chạy lại preprocessing.

Bối cảnh (CompFFD/de_xuat_da_dang_fake_2026-12-02.md): v2 có bước `balance_aug` cân tỉ lệ ảnh có đường ghép giữa
seam (REAL) và rep (FAKE) theo từng target. Bước đó bỏ bớt rep khỏi `manifest_aug.parquet` (lý do `balance` trong
drops.parquet), nhưng ảnh và mask vẫn nằm trên đĩa. Bản sinh rep trước khi cân bằng nằm ở
`ffpp/_state/train/<tid>_aug.parquet`. Seam đã bỏ ngày 02/12/2026, nên phần cân bằng không còn lý do tồn tại.

Script này:
1. Đọc `_state/train/<tid>_aug.parquet` của mọi target train trong manifest_raw, chỉ giữ `kind == "rep"`.
2. Kiểm trước khi ghi (sai -> dừng, không ghi gì):
   - target nào cũng có `.done` khớp `stamp_sha256` của params.json và `params_sha256` (bộ khóa v2, có seam_bg_thr);
   - mọi dòng rep của manifest_aug v2 có trong bản dựng lại, và giống hệt từng cột;
   - số rep thêm vào = số dòng drops `reason == "balance"`, `kind == "rep"` (đếm cả theo method);
   - mọi file ảnh và mask của bản dựng lại tồn tại.
3. Mặc định chỉ in báo cáo (dry-run). Có `--write` mới ghi:
   - sao lưu manifest_aug.parquet, drops.parquet sang `ffpp/_backup_truoc_bo_sung_rep/` (đã có bản sao lưu -> dừng);
   - manifest_aug.parquet mới: chỉ rep, bỏ 4 cột chỉ seam dùng (delta, tries, de_bg, geo_min);
   - drops.parquet mới: bỏ dòng `balance` và mọi dòng `kind == "seam"`;
   - `ffpp/rebuild_aug_v2.json`: số liệu trước/sau, sha256 trước/sau.
   Không đụng ảnh, manifest_raw, params.json, Celeb-DF.

Sau khi ghi: KHÔNG chạy `preprocess_ffpp.py` bản mới trên out_root này (stamp đã đổi nên nó sẽ chạy lại toàn bộ).
Detector: dùng `ckpt_root` mới; `main` từ chối run cũ train trên manifest_aug khác (kiểm sha256 manifest_aug).

Cách chạy (trong venv của preprocessing, thư mục preprocessing/):
    python rebuild_aug_v2.py --root C:\\duy_output\\preprocessing_v2            # dry-run, chỉ báo cáo
    python rebuild_aug_v2.py --root C:\\duy_output\\preprocessing_v2 --write    # ghi
Mã thoát: 0 ổn; 2 kiểm không đạt (không ghi gì).
Trạng thái: chạy thử trên dữ liệu tổng hợp (test_rebuild_aug_v2.py); chưa chạy trên dữ liệu v2 thật.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

V2_THRESH_KEYS = ("tau", "misaligned_thr", "seam_bg_thr", "min_mask_frac")  # THRESH_KEYS của bản v2 (có seam)
SEAM_ONLY_COLS = ("delta", "tries", "de_bg", "geo_min")
BACKUP_DIR = "_backup_truoc_bo_sung_rep"


class CheckError(RuntimeError):
    """Một bước kiểm không đạt: không ghi gì."""


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def v2_params_sha256(params: dict) -> str:
    """params_sha256 đúng như preprocess_ffpp bản v2 tính (khóa ngưỡng có seam_bg_thr)."""
    miss = [k for k in V2_THRESH_KEYS if k not in params]
    if miss:
        raise CheckError(f"params.json thiếu {miss}: không phải params của preprocessing v2")
    return _sha_json({k: params[k] for k in V2_THRESH_KEYS})


def _same(a, b) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    return a == b


def rebuild(root: Path) -> dict:
    """Dựng lại manifest_aug (chỉ rep, trước cân bằng) và kiểm. Trả dict gồm DataFrame mới và báo cáo."""
    ff = Path(root) / "ffpp"
    params = json.loads((ff / "params.json").read_text(encoding="utf-8"))
    want_done = {"stamp_sha256": params.get("stamp_sha256"), "params_sha256": v2_params_sha256(params)}
    if not want_done["stamp_sha256"]:
        raise CheckError("params.json không có stamp_sha256")
    man_raw = pd.read_parquet(ff / "manifest_raw.parquet")
    man_aug = pd.read_parquet(ff / "manifest_aug.parquet")
    drops = pd.read_parquet(ff / "drops.parquet")

    tids = sorted(set(man_raw.loc[man_raw.split == "train", "tid"].astype(str)))
    if not tids:
        raise CheckError("manifest_raw không có target train")
    parts, bad_done, no_aug = [], [], []
    for t in tids:
        done = ff / "_state" / "train" / f"{t}.done"
        try:
            rec = json.loads(done.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rec = None
        if not isinstance(rec, dict) or any(rec.get(k) != v for k, v in want_done.items()):
            bad_done.append(t)
            continue
        p = ff / "_state" / "train" / f"{t}_aug.parquet"
        if not p.exists():
            no_aug.append(t)
            continue
        parts.append(pd.read_parquet(p))
    if bad_done:
        raise CheckError(f"{len(bad_done)} target train có .done không khớp params.json v2 (ví dụ {bad_done[:5]})")
    if no_aug:
        raise CheckError(f"{len(no_aug)} target train thiếu _aug.parquet (ví dụ {no_aug[:5]})")
    full = pd.concat([d for d in parts if len(d)], ignore_index=True) if parts else man_aug.iloc[0:0]
    full["tid"] = full.tid.astype(str)
    new = full[full.kind == "rep"].copy()
    if (new.label.astype(int) != 1).any():
        raise CheckError("có dòng rep với label != 1 trong _state")
    if not new.path.is_unique:
        raise CheckError("path rep trùng trong _state")
    new = new.sort_values(["tid", "frame_idx", "method"], kind="stable").reset_index(drop=True)

    # v2 rep ⊂ bản mới, giống hệt từng cột chung
    old = man_aug[man_aug.kind == "rep"].copy()
    old["tid"] = old.tid.astype(str)
    missing = sorted(set(old.path) - set(new.path))
    if missing:
        raise CheckError(f"{len(missing)} rep của manifest_aug v2 không có trong _state (ví dụ {missing[:3]})")
    cols = [c for c in old.columns if c in new.columns]
    idx = new.set_index("path")
    diff = [p for p, r in old.set_index("path")[[c for c in cols if c != "path"]].iterrows()
            if not all(_same(r[c], idx.at[p, c]) for c in r.index)]
    if diff:
        raise CheckError(f"{len(diff)} rep v2 khác bản trong _state (ví dụ {diff[:3]})")

    # số rep thêm = số drops balance của rep, cả tổng lẫn theo method
    bal = drops[(drops.reason == "balance") & (drops.kind == "rep")]
    added = new[~new.path.isin(set(old.path))]
    by_add = added.method.value_counts().sort_index().to_dict()
    by_bal = bal.method.value_counts().sort_index().to_dict()
    if len(added) != len(bal) or by_add != by_bal:
        raise CheckError(f"số rep thêm ({len(added)}, {by_add}) khác số drops balance rep ({len(bal)}, {by_bal})")
    key_add = set(zip(added.tid, added.frame_idx.astype(int), added.method))
    key_bal = set(zip(bal.tid.astype(str), bal.frame_idx.astype(int), bal.method))
    if key_add != key_bal:
        raise CheckError("tập (tid, frame, method) thêm vào khác tập bị drop vì balance")

    # file trên đĩa
    lost = [p for p in list(new.path) + list(new.mask_path) if not (ff / p).is_file()]
    if lost:
        raise CheckError(f"{len(lost)} file ảnh/mask không có trên đĩa (ví dụ {lost[:3]})")

    new_aug = new.drop(columns=[c for c in SEAM_ONLY_COLS if c in new.columns])
    new_drops = drops[(drops.reason != "balance") & (drops.kind != "seam")].reset_index(drop=True)
    tr = man_raw[man_raw.split == "train"]
    n_real, n_fake = int((tr.label == 0).sum()), int((tr.label == 1).sum())
    report = {
        "root": str(root), "n_train_targets": len(tids),
        "rep_v2": int(len(old)), "rep_new": int(len(new_aug)), "rep_added": int(len(added)),
        "seam_v2_removed": int((man_aug.kind == "seam").sum()),
        "rep_by_method_v2": {str(k): int(v) for k, v in old.method.value_counts().sort_index().items()},
        "rep_by_method_new": {str(k): int(v) for k, v in new_aug.method.value_counts().sort_index().items()},
        "drops_removed": {"balance": int((drops.reason == "balance").sum()),
                          "seam_other": int(((drops.kind == "seam") & (drops.reason != "balance")).sum())},
        "train_raw_real": n_real, "train_raw_fake": n_fake,
        "frac_real_raw_rep_v2": n_real / (n_real + n_fake + len(old)),
        "frac_real_raw_rep_new": n_real / (n_real + n_fake + len(new_aug)),
    }
    return {"aug": new_aug, "drops": new_drops, "report": report}


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write(root: Path, res: dict) -> Path:
    ff = Path(root) / "ffpp"
    bk = ff / BACKUP_DIR
    if bk.exists():
        raise CheckError(f"{bk} đã có: script đã ghi trước đó; khôi phục từ bản sao lưu trước khi chạy lại")
    before = {n: _sha_file(ff / n) for n in ("manifest_aug.parquet", "drops.parquet")}
    bk.mkdir()
    for n in before:
        shutil.copy2(ff / n, bk / n)
    _atomic_parquet(res["aug"], ff / "manifest_aug.parquet")
    _atomic_parquet(res["drops"], ff / "drops.parquet")
    after = {n: _sha_file(ff / n) for n in before}
    info = {**res["report"], "sha256_before": before, "sha256_after": after, "backup_dir": str(bk),
            "written_at": _dt.datetime.now().isoformat(timespec="seconds"), "script": Path(__file__).name}
    out = ff / "rebuild_aug_v2.json"
    out.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Bổ sung rep bị bước balance của v2 cắt (không chạy lại preprocessing)")
    ap.add_argument("--root", required=True, type=Path, help="out_root của preprocessing v2 (chứa ffpp/)")
    ap.add_argument("--write", action="store_true", help="ghi thật (mặc định chỉ báo cáo)")
    a = ap.parse_args(argv)
    try:
        res = rebuild(a.root)
        print(json.dumps(res["report"], ensure_ascii=False, indent=1))
        if a.write:
            print(f"đã ghi: {write(a.root, res)}")
        else:
            print("dry-run: chưa ghi gì. Thêm --write để ghi.")
    except CheckError as e:
        print(f"[KIỂM KHÔNG ĐẠT] {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
