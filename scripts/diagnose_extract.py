"""Chẩn đoán bước extract từ các targets/*/frames.parquet có sẵn (chỉ đọc). Dùng để chốt luật lọc frame.

Dùng: python scripts/diagnose_extract.py --config config.yaml
In: lý do loại frame theo subset; phân bố số frame giữ mỗi video; video bị loại cả video; video mất nhiều
frame vì mặt thứ hai (ứng viên cho "theo dõi mặt chính" thay vì bỏ frame); |yaw|, cỡ mặt của frame giữ.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from compsynth_ff.config import load_config
from compsynth_ff.mdtable import to_md


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--min-second-face", type=int, default=8,
                    help="liệt kê video có ít nhất N ứng viên bị loại vì second_face")
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config))
    files = sorted((Path(cfg.out_root) / "targets").glob("*/frames.parquet"))
    if not files:
        raise SystemExit(f"Không có frames.parquet dưới {Path(cfg.out_root) / 'targets'}")
    fr = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    real = fr[fr.src == "real"]
    n_vid = real.tid.nunique()
    print(f"Số video có frames.parquet: {n_vid}; ứng viên mỗi video: {cfg.n_candidates}; giữ tối đa {cfg.n_keep}\n")

    reason = real.assign(reason=real.drop_reason.where(~real.keep, "keep").replace("", "keep"))
    t = reason.groupby(["subset", "reason"]).size().unstack(fill_value=0)
    t["tổng"] = t.sum(axis=1)
    print("1) Ứng viên theo lý do (keep = giữ; not_selected = đạt nhưng dư so với n_keep):")
    print(to_md(t.reset_index()), "\n")

    per = real.groupby(["tid", "subset"]).agg(n_keep=("keep", "sum"),
                                              n_second=("drop_reason", lambda s: int((s == "second_face").sum())),
                                              n_noface=("drop_reason", lambda s: int((s == "no_face").sum())),
                                              n_small=("drop_reason", lambda s: int((s == "small_face").sum())),
                                              n_yaw=("drop_reason", lambda s: int((s == "yaw").sum())))
    per = per.reset_index()
    dropped = per[per.n_keep == 0]
    short = per[(per.n_keep > 0) & (per.n_keep < cfg.n_keep)]
    print("2) Số frame giữ mỗi video:")
    print(f"   - đủ {cfg.n_keep}: {int((per.n_keep == cfg.n_keep).sum())} video")
    print(f"   - thiếu (1..{cfg.n_keep - 1}): {len(short)} video; trung vị {short.n_keep.median() if len(short) else '—'}")
    print(f"   - bị loại cả video (< {cfg.min_keep} frame đạt): {len(dropped)} video "
          f"{sorted(dropped.tid)[:20]}{' …' if len(dropped) > 20 else ''}\n")
    if len(dropped):
        cols = {"n_second": "second_face", "n_noface": "no_face", "n_small": "small_face", "n_yaw": "yaw"}
        main = dropped[list(cols)].idxmax(axis=1).map(cols)
        tab = dropped.assign(ly_do_chinh=main).groupby(["subset", "ly_do_chinh"]).size().unstack(fill_value=0)
        print("   video bị loại cả video theo lý do chính (lý do loại nhiều ứng viên nhất):")
        print(to_md(tab.reset_index()), "\n")
    by_sub = per.groupby("subset").agg(video=("tid", "size"), bi_loai=("n_keep", lambda s: int((s == 0).sum())),
                                       thieu=("n_keep", lambda s: int(((s > 0) & (s < cfg.n_keep)).sum())))
    print("   theo subset:")
    print(to_md(by_sub.reset_index()), "\n")

    sf = per[per.n_second >= a.min_second_face].sort_values("n_second", ascending=False)
    print(f"3) Video có ≥ {a.min_second_face}/{cfg.n_candidates} ứng viên bị loại vì second_face: {len(sf)} "
          f"(trong đó bị loại cả video: {int((sf.n_keep == 0).sum())}, thiếu frame: "
          f"{int(((sf.n_keep > 0) & (sf.n_keep < cfg.n_keep)).sum())})")
    if len(sf):
        print(to_md(sf.head(30)[["tid", "subset", "n_second", "n_keep"]]))
    print()

    k = real[real.keep]
    print("4) Frame giữ: |yaw| (độ) và cỡ mặt (px, cạnh ngắn bbox trên frame gốc):")
    ps = [0.01, 0.1, 0.5, 0.9, 0.99]
    q = pd.DataFrame({"phân vị": [f"{int(p * 100)}%" for p in ps],
                      "|yaw|": [k.yaw.abs().quantile(p) for p in ps],
                      "face_px": [k.face_px.quantile(p) for p in ps]})
    print(to_md(q.round(1)))


if __name__ == "__main__":
    main()
