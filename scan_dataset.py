"""Quét dataset preprocessing v2 và chấm các chốt C1–C6 (thiet_ke_preprocessing_v2_2026-11-26.md, mục 5).

Chỉ đọc đầu ra. Độ đo `d_in` giữ đúng như quét v1 (results/scan_v1): trung bình |ảnh aug − real raw| (RGB, float)
trên mask > 127; `d_far` là trung bình đó trên vùng ngoài mask nới `far_dilate(w)` px (41 px ở crop rộng 224,
co giãn theo bề rộng crop vì M lan ra ngoài m0e tỉ lệ với cỡ mặt).

Cách chạy:
    python scan_dataset.py --root <processed/preprocessing_v2> --out <results/scan_v2> [--v1 <processed/preprocessing_v1>]
Mã thoát: 0 nếu mọi chốt đạt, 1 nếu có chốt trượt.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Mức đạt (spec mục 5; đặt trước khi chạy)
SEAM_BAD, SEAM_SUSPECT = 15.0, 10.0
C2_BAD_MAX, C2_SUSPECT_MAX = 0.01, 0.05
REP_INVISIBLE = 2.0
C3_MAX = 0.01  # sau smoke: rep r = 0.25 được giữ (thấy được đo trên nội dung) nên không đòi bằng 0
C4_RATIO = 0.8
C5_FLAG = 0.10
C6_N, C6_MAX = 2000, 2.0
D_FAR_MAX = 1.0
FAR_DILATE = 41  # ở bề rộng 224 (như quét v1)
PARAM_TV_FLAG = 0.10
BALANCE_COLS = ("r", "k_reg")


def _map(fn, items, workers: int, chunksize: int = 200) -> list:
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, items, chunksize=chunksize))


def _basic(p: str) -> tuple:
    """(status, h_file, w_file, bytes) của một file ảnh."""
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        return ("unreadable", -1, -1, -1)
    return ("ok", im.shape[0], im.shape[1], Path(p).stat().st_size)


def far_dilate(w: int) -> int:
    """Cỡ kernel nới mask (lẻ) cho crop rộng w: 41 px ở w = 224, tỉ lệ thuận với w."""
    k = int(round(FAR_DILATE * w / 224))
    return k if k % 2 else k + 1


def aug_diffs(aug: np.ndarray, real: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """(d_in, d_far): trung bình |aug − real| (RGB) trong mask > 127 và ngoài mask nới far_dilate(w)."""
    d = np.abs(aug.astype(np.float32) - real.astype(np.float32)).mean(2)
    mk = mask > 127
    k = far_dilate(mask.shape[1])
    far = ~cv2.dilate(mk.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    return (float(d[mk].mean()) if mk.any() else 0.0, float(d[far].mean()) if far.any() else 0.0)


def _aug_one(a: tuple) -> tuple:
    """(d_in, d_far, status) cho một ảnh aug so với ảnh real raw cùng frame."""
    path, mpath, realp = a
    im, rl, m = cv2.imread(path), cv2.imread(realp), cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
    if im is None or rl is None or m is None:
        return (np.nan, np.nan, "missing")
    if im.shape != rl.shape or im.shape[:2] != m.shape:
        return (np.nan, np.nan, "shape")
    return (*aug_diffs(im, rl, m), "ok")


def param_balance(aug: pd.DataFrame) -> dict:
    """Phân bố tham số mask theo kind (seam REAL vs rep FAKE): khoảng cách total variation, cờ khi > PARAM_TV_FLAG.

    Lệch phân bố (vd r: rep dồn về r cao vì phải thấy được) là tín hiệu nhãn mà detector có thể học."""
    out = {}
    for c in BALANCE_COLS:
        if c not in aug.columns:
            continue
        sp = aug[aug.kind == "seam"][c].value_counts(normalize=True)
        rp = aug[aug.kind == "rep"][c].value_counts(normalize=True)
        if not len(sp) or not len(rp):
            continue
        keys = sorted(set(sp.index) | set(rp.index))
        tv = 0.5 * float(sum(abs(sp.get(k, 0.0) - rp.get(k, 0.0)) for k in keys))
        out[c] = {"tv": round(tv, 4), "flag": bool(tv > PARAM_TV_FLAG),
                  "seam": {str(k): round(float(sp.get(k, 0.0)), 4) for k in keys},
                  "rep": {str(k): round(float(rp.get(k, 0.0)), 4) for k in keys}}
    return out


def scan_basic(ff: Path, man_raw: pd.DataFrame, man_aug: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Mọi ảnh raw + aug (+ mask): đọc được không, kích thước file có khớp cột w/h không."""
    parts = [man_raw[["path", "w", "h"]].assign(group=np.where(man_raw.label == 0, "raw_real", "raw_fake"))]
    if len(man_aug):
        parts.append(man_aug[["path", "w", "h"]].assign(group=man_aug.kind.values))
        parts.append(man_aug[["mask_path", "w", "h"]].rename(columns={"mask_path": "path"}).assign(group="mask"))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("path")
    res = _map(_basic, [str(ff / p) for p in df.path], workers, 500)
    df[["status", "h_file", "w_file", "bytes"]] = pd.DataFrame(res, index=df.index)
    df["wh_ok"] = (df.w_file == df.w) & (df.h_file == df.h)
    return df


def scan_aug(ff: Path, man_raw: pd.DataFrame, man_aug: pd.DataFrame, workers: int) -> pd.DataFrame:
    rr = man_raw[man_raw.method == "real"].set_index(["tid", "frame_idx"]).path
    a = man_aug.copy()
    a["real_path"] = [rr.get((t, f)) for t, f in zip(a.tid, a.frame_idx)]
    has = a.real_path.notna()
    res = _map(_aug_one, [(str(ff / p), str(ff / m), str(ff / r))
                          for p, m, r in zip(a.path[has], a.mask_path[has], a.real_path[has])], workers)
    a["d_in"], a["d_far"] = np.nan, np.nan
    a["st"] = "no_real"  # dòng aug không có ảnh real raw cùng frame: không chấm được, tính vào C1
    if has.any():
        a.loc[has, ["d_in", "d_far", "st"]] = pd.DataFrame(res, index=a.index[has], columns=["d_in", "d_far", "st"])
    return a


def _c6_one(a: tuple) -> float:
    """Mean |v2 resize về cỡ v1 − v1| cho một cặp đường dẫn (inf nếu đọc lỗi)."""
    p2, p1 = a
    x, y = cv2.imread(p2), cv2.imread(p1)
    if x is None or y is None:
        return float("inf")
    x = cv2.resize(x, (y.shape[1], y.shape[0]), interpolation=cv2.INTER_LINEAR)
    return float(np.abs(x.astype(np.float32) - y.astype(np.float32)).mean())


def _c6(ff: Path, v1: Path, man_raw: pd.DataFrame, workers: int = 1) -> dict:
    """Raw v2 khớp v1: cùng tập frame (khóa theo đường dẫn tương đối, vì video_id fake trùng giữa các method),
    và ảnh v2 resize về kích thước v1 (INTER_LINEAR) gần ảnh v1."""
    v1raw = pd.read_parquet(v1 / "ffpp" / "manifest_raw.parquet")
    k2 = {p[:-4] + ".png": p for p in man_raw.path}
    k1 = set(v1raw.path)
    common = sorted(set(k2) & k1)
    rng = np.random.default_rng(0)
    smp = [common[i] for i in rng.choice(len(common), size=min(C6_N, len(common)), replace=False)] if common else []
    diffs = _map(_c6_one, [(str(ff / k2[p1]), str(v1 / "ffpp" / p1)) for p1 in smp], workers, 50)
    md = float(np.mean(diffs)) if diffs else float("nan")
    same = k1 == set(k2)
    return {"value": {"same_frames": same, "only_v1": len(k1 - set(k2)), "only_v2": len(set(k2) - k1),
                      "n_sample": len(diffs), "mean_abs_diff_224": md},
            "pass": bool(same and np.isfinite(md) and md < C6_MAX)}


def _med_diff(a: float, b: float) -> float:
    return abs(a - b) / max(min(a, b), 1e-9)


def gates(basic: pd.DataFrame, aug: pd.DataFrame, man_aug: pd.DataFrame, drops: pd.DataFrame) -> dict:
    g: dict = {}
    n_unread = int((basic.status != "ok").sum())
    n_wh = int((~basic.wh_ok & (basic.status == "ok")).sum())
    far_bad = int((aug.d_far >= D_FAR_MAX).sum()) if len(aug) else 0
    n_no_real = int((aug.st == "no_real").sum()) if len(aug) else 0
    n_aug_bad = int(aug.st.isin(["missing", "shape"]).sum()) if len(aug) else 0
    g["C1"] = {"value": {"unreadable": n_unread, "wh_mismatch": n_wh, "d_far_ge_max": far_bad,
                         "aug_missing_or_shape": n_aug_bad, "aug_no_real": n_no_real, "n_files": len(basic)},
               "pass": n_unread == 0 and n_wh == 0 and far_bad == 0 and n_aug_bad == 0 and n_no_real == 0}
    seam, rep = aug[aug.kind == "seam"], aug[aug.kind == "rep"]
    fb = float((seam.d_in > SEAM_BAD).mean()) if len(seam) else 0.0
    fs = float(((seam.d_in > SEAM_SUSPECT) & (seam.d_in <= SEAM_BAD)).mean()) if len(seam) else 0.0
    g["C2"] = {"value": {"n_seam": len(seam), "frac_d_gt_15": fb, "frac_d_10_15": fs},
               "pass": fb < C2_BAD_MAX and fs < C2_SUSPECT_MAX}
    ninv = int((rep.d_in < REP_INVISIBLE).sum())
    finv = ninv / len(rep) if len(rep) else 0.0
    g["C3"] = {"value": {"n_rep": len(rep), "n_d_lt_2": ninv, "frac_d_lt_2": finv}, "pass": finv < C3_MAX}
    cnt = man_aug[man_aug.kind == "rep"].method.value_counts().to_dict() if len(man_aug) else {}
    df_ = cnt.get("DF", 0)
    n_mis = int(((drops.reason == "misaligned") & (drops.level == "video")).sum()) if len(drops) else 0
    g["C4"] = {"value": {"rep_by_method": {k: int(v) for k, v in cnt.items()}, "misaligned_video_drops": n_mis,
                         "size_mismatch_video_drops": int((drops.reason == "size_mismatch").sum()) if len(drops) else 0},
               "pass": df_ > 0 and all(cnt.get(m, 0) >= C4_RATIO * df_ for m in ("F2F", "NT"))}
    ok = basic[basic.status == "ok"].copy()
    ok["px"] = ok.w_file * ok.h_file
    ok["bpp"] = ok.bytes / ok.px
    med = ok.groupby("group")[["px", "bpp"]].median()
    flags = {}
    for a, b in (("raw_real", "raw_fake"), ("seam", "rep")):
        if a in med.index and b in med.index:
            for c in ("px", "bpp"):
                flags[f"{a}_vs_{b}_{c}"] = bool(_med_diff(med.loc[a, c], med.loc[b, c]) > C5_FLAG)
    pb = param_balance(man_aug) if len(man_aug) else {}
    flags.update({f"seam_vs_rep_{c}_dist": v["flag"] for c, v in pb.items()})
    g["C5"] = {"value": {"median": {k: {c: float(v) for c, v in r.items()} for k, r in med.to_dict("index").items()},
                         "param_balance": pb, "flag": flags}, "pass": True}  # chỉ báo cờ, không tính trượt
    return g


def _gates_md(g: dict) -> str:
    L = ["# Chốt kiểm preprocessing v2", "", "| chốt | đạt | giá trị |", "|---|---|---|"]
    for k, v in g.items():
        L.append(f"| {k} | {'✔' if v['pass'] else '✘'} | `{json.dumps(v['value'], ensure_ascii=False)}` |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Quét dataset preprocessing v2 và chấm chốt C1–C6")
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--v1", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    ff = a.root / "ffpp"
    man_raw = pd.read_parquet(ff / "manifest_raw.parquet")
    man_aug = pd.read_parquet(ff / "manifest_aug.parquet")
    drops = pd.read_parquet(ff / "drops.parquet") if (ff / "drops.parquet").exists() else pd.DataFrame(
        columns=["level", "reason"])
    a.out.mkdir(parents=True, exist_ok=True)
    basic = scan_basic(ff, man_raw, man_aug, a.workers)
    aug = scan_aug(ff, man_raw, man_aug, a.workers)
    basic.to_parquet(a.out / "scan_basic.parquet")
    aug.to_parquet(a.out / "scan_aug.parquet")
    seam = aug[(aug.kind == "seam") & (aug.d_in > SEAM_SUSPECT)].copy()
    seam["severity"] = np.where(seam.d_in > SEAM_BAD, "hong_ro", "nghi_hong")
    seam.sort_values("d_in", ascending=False).to_csv(a.out / "seam_bong_doi.csv", index=False)
    aug[(aug.kind == "rep") & (aug.d_in < REP_INVISIBLE)].sort_values("d_in").to_csv(
        a.out / "rep_khong_thay_dan.csv", index=False)
    g = gates(basic, aug, man_aug, drops)
    if a.v1 is not None:
        g["C6"] = _c6(ff, a.v1, man_raw, a.workers)
    (a.out / "gates.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "gates.md").write_text(_gates_md(g), encoding="utf-8")
    print(_gates_md(g))
    return 0 if all(v["pass"] for v in g.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
