"""Sinh bộ đánh giá phản thực `rep_val` / `rep_test` (`manifest_aug_val.parquet`, `manifest_aug_test.parquet`)
phục vụ chấm `Region-F1`, `UR-HR`, `CFF` cho `detector/mllm`.

Dùng ĐÚNG pipeline của `rep_filt` train (`preprocess_ffpp.build_aug_target`): đọc lại video FF++ gốc, cắt vùng
fake theo hộp crop của real (căn `dx` cho F2F/NT), bỏ cặp (tid, method) bị `lag` / `misaligned` / `size_mismatch`,
rồi mới ghép. Hộp crop và `eye_dist` của real lấy từ `manifest_raw` (không chạy lại detector, không ghi đè raw).
Bản trước 10/12/2026 ghép crop fake có hộp detect riêng (resize về cỡ real, không kiểm lag) nên lệch phân bố với
`rep_filt`: manifest_aug_{val,test} sinh bằng bản cũ phải sinh lại.

Nguyên tắc chống rò rỉ dữ liệu:
- Chỉ chấp nhận `split ∈ {"val", "test"}` (từ chối `"train"` để không ghi đè `manifest_aug.parquet`).
- Giữ nguyên tham số `tau`, `min_mask_frac`, `misaligned_thr` từ `params.json` và ngưỡng lọc `r >= 0.75`,
  `mask_frac_final >= tau_m` (lấy `tau_m` từ `manifest_aug.parquet` nếu có) để phân bố khớp `rep_filt`.
- Chỉ dùng để đo chất lượng giải thích & chống ảo giác; KHÔNG trộn vào bảng detection FF++ chuẩn.
  `rep_test` dùng ảnh ghép cặp và annotation vùng nên là bộ CHẨN ĐOÁN riêng, không phải test detection
  (ngoại lệ có chủ đích với nguyên tắc 3 của CLAUDE.md; xem `detector/mllm/eval_mllm.py`).

Chạy từ `preprocessing/` (trong venv preprocessing; cần thư mục video FF++ gốc như lúc chạy preprocess_ffpp):
    python build_rep_eval.py <out_root> --split val  --max-tids 50
    python build_rep_eval.py <out_root> --split test --max-tids 140
Trạng thái: chưa chạy thử trên dữ liệu thật (chỉ có unit test trên video tổng hợp).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import preprocess_ffpp as pp

FILTER_MIN_R = 0.75


def _load_cfg_and_params(ffpp_dir: Path, data_root: Path | None = None,
                         splits_dir: Path | None = None) -> tuple[pp.Config, dict, float]:
    pj = ffpp_dir / "params.json"
    if not pj.exists():
        raise FileNotFoundError(f"Thiếu {pj} (chạy preprocess_ffpp.py trước)")
    data = json.loads(pj.read_text(encoding="utf-8"))
    raw_cfg = data.get("config") or {}
    # Dựng Config mặc định rồi ghi đè các tham số mask/blend đã dùng lúc tạo train
    base_kw = {
        "data_root": Path(data_root) if data_root is not None else Path(raw_cfg.get("data_root", ".")),
        "out_root": Path(raw_cfg.get("out_root", ffpp_dir.parent)),
        "splits_dir": Path(splits_dir) if splits_dir is not None else Path(raw_cfg.get("splits_dir", ".")),
    }
    valid_fields = {f.name for f in pp.dataclasses.fields(pp.Config)}
    for k, v in raw_cfg.items():
        if k in valid_fields and k not in base_kw and k != "celebdf_root":
            base_kw[k] = tuple(v) if isinstance(v, list) else v
    cfg = pp.Config(**base_kw)
    params = data.get("params") or data
    missing = [k for k in ("tau", "min_mask_frac", "misaligned_thr") if k not in params]
    if missing:
        raise KeyError(f"{pj} thiếu ngưỡng {missing}")

    tau_m = 0.0446427  # fallback nếu chưa có manifest_aug.parquet
    man_aug = ffpp_dir / "manifest_aug.parquet"
    if man_aug.exists():
        aug = pd.read_parquet(man_aug)
        aug = aug[aug.kind == "rep"]
        if len(aug):
            tau_m = float(aug.mask_frac_final.median())
    return cfg, params, tau_m


def _crop_geo(r_tid: pd.DataFrame) -> dict:
    """{frame_idx: ((x0, y0, x1, y1), eye_dist)} của video real, lấy từ manifest_raw."""
    need = ["crop_x0", "crop_y0", "crop_x1", "crop_y1", "eye_dist"]
    miss = [c for c in need if c not in r_tid.columns]
    if miss:
        raise KeyError(f"manifest_raw thiếu cột {miss}")
    return {
        int(r.frame_idx): ((int(r.crop_x0), int(r.crop_y0), int(r.crop_x1), int(r.crop_y1)), float(r.eye_dist))
        for r in r_tid.itertuples(index=False)
    }


def build_rep_eval(
    out_root: Path,
    split: str,
    *,
    parser=None,
    device: str = "cuda",
    max_tids: int | None = None,
    frames_per_tid: int = 8,
    filter_like_rep_filt: bool = True,
    show_progress: bool = True,
    data_root: Path | None = None,
    splits_dir: Path | None = None,
    videos: list | None = None,
) -> Path:
    """Sinh `<out_root>/ffpp/manifest_aug_{split}.parquet` và ảnh/mask trong `aug/{split}/`.

    `data_root`/`splits_dir` ghi đè đường dẫn video FF++ gốc trong params.json (khi đổi máy);
    `videos` (list `pp.Video`) chỉ dùng cho unit test."""
    if split not in ("val", "test"):
        raise ValueError(f"build_rep_eval chỉ cho phép split ∈ ('val', 'test'), nhận {split!r}")
    ff = Path(out_root) / "ffpp"
    raw_p = ff / "manifest_raw.parquet"
    if not raw_p.exists():
        raise FileNotFoundError(f"Thiếu {raw_p}")
    cfg, params, tau_m = _load_cfg_and_params(ff, data_root, splits_dir)

    raw = pd.read_parquet(raw_p)
    sub = raw[raw.split == split].copy()
    sub["tid"] = sub.tid.astype(str)
    sub["frame_idx"] = sub.frame_idx.astype(int)
    if sub.empty:
        raise ValueError(f"manifest_raw không có dòng nào cho split={split!r}")
    reals = sub[sub.method == "real"]

    vids = videos if videos is not None else pp.ffpp_videos(cfg)
    targets = {t.tid: t for t in pp.ffpp_targets(vids)[split]}

    tids = sorted(reals.tid.unique().tolist())
    if max_tids is not None:
        tids = tids[:int(max_tids)]

    if parser is None:
        parser = pp.BiSeNetParser(device=device)

    rows: list[dict] = []
    drop_reasons: Counter = Counter()
    n_filtered = 0
    it = tqdm(tids, desc=f"rep_{split}", unit="tid", disable=not show_progress)
    for tid in it:
        t = targets.get(tid)
        if t is None or t.real is None or not t.fakes:
            drop_reasons["no_video"] += 1
            continue
        r_tid = reals[reals.tid == tid].sort_values("frame_idx")
        keep = r_tid.frame_idx.astype(int).tolist()
        emit = keep
        if frames_per_tid and len(keep) > frames_per_tid:
            emit = [keep[i] for i in np.linspace(0, len(keep) - 1, frames_per_tid, dtype=int)]
        # Kiểm lag/misaligned trên mọi frame keep (như train); chỉ ghi rep cho `emit`
        t_rows, t_drops = pp.build_aug_target(
            tid, t.real, t.fakes, keep, None, cfg, parser, params, ff,
            eval_split=True, crop_geo=_crop_geo(r_tid), emit_frames=emit,
        )
        drop_reasons.update(d["reason"] for d in t_drops)
        for r in t_rows:
            if filter_like_rep_filt and (float(r["r"]) < FILTER_MIN_R or float(r["mask_frac_final"]) < tau_m):
                n_filtered += 1
                for k in ("path", "mask_path"):
                    (ff / r[k]).unlink(missing_ok=True)
                continue
            rows.append(r)

    if not rows:
        raise RuntimeError(f"Không sinh được mẫu rep_{split} nào từ {ff} (drops: {dict(drop_reasons)})")
    df = pd.DataFrame(rows, columns=pp.AUG_COLS)
    out_p = ff / f"manifest_aug_{split}.parquet"
    tmp = out_p.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_p)
    print(f"[rep_{split}] ghi {len(df)} mẫu ({df.tid.nunique()} tid) -> {out_p}; "
          f"lọc r/mask_frac: {n_filtered}; drops: {dict(drop_reasons)}", flush=True)
    return out_p


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Sinh bộ đánh giá phản thực rep_val / rep_test cho CompFFD-MLLM")
    p.add_argument("out_root", type=Path, help="Thư mục out_root của preprocessing_v2")
    p.add_argument("--split", choices=("val", "test"), required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-tids", type=int, default=None, help="Giới hạn số target (None = toàn bộ split)")
    p.add_argument("--frames-per-tid", type=int, default=8)
    p.add_argument("--no-filter", action="store_true", help="Không lọc theo r>=0.75 & mask_frac>=tau_m")
    p.add_argument("--data-root", type=Path, default=None, help="Thư mục video FF++ gốc (mặc định lấy từ params.json)")
    p.add_argument("--splits-dir", type=Path, default=None, help="Thư mục train/val/test.json (mặc định từ params.json)")
    a = p.parse_args(argv)
    build_rep_eval(
        a.out_root, a.split, device=a.device, max_tids=a.max_tids,
        frames_per_tid=a.frames_per_tid, filter_like_rep_filt=not a.no_filter,
        data_root=a.data_root, splits_dir=a.splits_dir,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
