"""P7 (spec augmentation can_bang_duong_noi §6): QC Q1, Q4, Q4b, Q7, Q8, Q9 với tiêu chí đặt trước.

Trạng thái: chưa chạy thử trên FF++. Chỉ đọc dữ liệu train (ffpp_raw/train, ffpp_aug/train); không đọc val/test.
Probe Q4/Q4b chia tid train 80/20 theo tid.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import progress
from .config import Config
from .composite import jpeg
from .dataset import AugCore, FFppRawCore
from .mdtable import to_md
from .regions import REGIONS
from .select_cells import load_frames
from .stats_utils import accuracy, auc, bootstrap_ci


class QCResult(NamedTuple):
    name: str
    value: object
    ci: tuple | None
    passed: bool | None
    note: str


def fft_dct_features(img_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    F = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    h, w = g.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(yy - h / 2, xx - w / 2)
    bins = np.minimum((rr / rr.max() * 64).astype(int), 63)
    prof = np.bincount(bins.ravel(), F.ravel(), 64) / np.maximum(np.bincount(bins.ravel(), minlength=64), 1)
    H, W = (h // 8) * 8, (w // 8) * 8
    blocks = g[:H, :W].reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    dct = np.stack([cv2.dct(b) for b in blocks]).reshape(-1, 64)
    return np.concatenate([prof, np.log1p(dct.std(0))]).astype(np.float32)


def write_report(results: list, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        st = "PASS" if r.passed is True else "FAIL" if r.passed is False else "—"
        v = f"{r.value:.3f}" if isinstance(r.value, float) else str(r.value)
        ci = f"[{r.ci[0]:.3f}, {r.ci[1]:.3f}]" if r.ci else ""
        rows.append({"mục": r.name, "kết quả": st, "giá trị": v, "CI 95%": ci, "ghi chú": r.note})
    p = out_dir / "report.md"
    p.write_text("# Báo cáo QC (P7)\n\n" + to_md(pd.DataFrame(rows)) + "\n", encoding="utf-8")
    return p


def q1_q8_tables(cfg: Config) -> list:
    fr = load_frames(cfg)
    real = fr[fr.src == "real"]
    drops = real[~real.keep].groupby(["subset", "drop_reason"]).size().reset_index(name="n")
    sel = Path(cfg.out_root) / "select"
    mis = json.loads((sel / "misaligned.json").read_text(encoding="utf-8"))
    by_m = pd.Series([m for _, m in mis], dtype=object).value_counts().to_dict()
    cells = pd.read_parquet(sel / "cells.parquet")
    lost = cells.groupby(["method", "region"]).lost.mean().reset_index()
    tbl = Path(cfg.out_root) / "qc" / "tables.md"
    tbl.parent.mkdir(parents=True, exist_ok=True)
    tbl.write_text("## Q1 lý do loại frame\n\n" + to_md(drops) + "\n\n## Q8 tỉ lệ vùng bị mất theo (method, vùng)\n\n"
                   + to_md(lost) + "\n", encoding="utf-8")
    n_drop = int((~real.keep).sum())
    return [QCResult("Q1", f"{len(mis)} cặp lệch hàng {by_m}", None, None, "xem qc/tables.md"),
            QCResult("Q8", f"{n_drop} frame bị loại", None, None, "xem qc/tables.md; lệch lớn giữa method → selection bias")]


Q9_MAX_SKIP = 0.20  # tỉ lệ skip tối đa của rep (mỗi method) và seam (tổng) (spec §6)


def _even(n_total: int, n: int) -> np.ndarray:
    return np.linspace(0, n_total - 1, min(n, n_total)).astype(int)


def split_tids(tids, seed: int) -> tuple:
    """Chia tid 80/20 tất định theo seed: (phần train probe, phần đo)."""
    t = sorted(set(tids))
    rng = np.random.default_rng(seed)
    perm = [t[i] for i in rng.permutation(len(t))]
    n_eval = max(1, int(round(0.2 * len(t))))
    return sorted(perm[n_eval:]), sorted(perm[:n_eval])


def _probe(Xtr, ytr, Xv, yv, gv, fast):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    s = clf.predict_proba(sc.transform(Xv))[:, 1]
    return bootstrap_ci(auc, yv, s, gv, n=200 if fast else 1000)


def q4(cfg: Config, fast: bool) -> list:
    """Q4: real (ffpp_raw/train, JPEG một lần) vs rep; Q4b: real vs seam. Đặc trưng DCT/FFT toàn ảnh.
    Probe train trên 80% tid, đo trên 20% tid còn lại (split_tids)."""
    raw, aug = FFppRawCore(cfg, "train"), AugCore(cfg)
    n = 150 if fast else 2000
    rng = np.random.default_rng(cfg.seed)
    real_idx = [i for i, it in enumerate(raw.items) if it[2] == "real"]
    fit_t, eval_t = split_tids([raw.items[i][0] for i in real_idx], cfg.seed)
    eval_set = set(eval_t)
    out = []
    for name, kind in (("Q4", "rep"), ("Q4b", "seam")):
        X, y, g = [], [], []
        for side in (set(fit_t), eval_set):
            idx = [i for i in real_idx if raw.items[i][0] in side]
            for j in _even(len(idx), n):
                q = int(rng.integers(cfg.jpeg_q[0], cfg.jpeg_q[1] + 1))
                X.append(fft_dct_features(jpeg(raw[idx[int(j)]]["image"], q)))
                y.append(0)
                g.append(raw.items[idx[int(j)]][0])
            frames = sorted({(raw.items[i][0], raw.items[i][1]) for i in idx})
            paths = sorted(p for t, f in frames for p in getattr(aug, kind)(t, f))
            for j in _even(len(paths), n):
                X.append(fft_dct_features(aug.read(paths[int(j)])))
                y.append(1)
                g.append(aug.meta(paths[int(j)])["tid"])
        y, g = np.array(y), np.array(g)
        part = np.isin(g, list(eval_set))
        if not X or len(set(y[~part])) < 2 or len(set(y[part])) < 2:
            out.append(QCResult(name, "—", None, None, f"thiếu dữ liệu cho probe ({kind})"))
            continue
        X = np.stack(X)
        p_, lo, hi = _probe(X[~part], y[~part], X[part], y[part], g[part], fast)
        out.append(QCResult(name, p_, (lo, hi), bool(np.isfinite(hi) and hi <= 0.60),
                            f"real (ffpp_raw) vs {kind}; DCT/FFT + logistic; tid 80/20; đạt khi cận trên CI ≤ 0.60"))
    return out


def q7_sheet(cfg: Config) -> QCResult:
    q = Path(cfg.out_root) / "qc"
    q.mkdir(parents=True, exist_ok=True)
    p = q / "manual_check.csv"
    if p.exists():
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        done = [r for r in rows if r.get("ok", "").strip() in ("0", "1")]
        if done:
            err = 1 - np.mean([int(r["ok"]) for r in done])
            return QCResult("Q7", float(err), None, bool(err <= 0.05), f"{len(done)} ảnh đã kiểm; tỉ lệ vô nghĩa ≤ 5%")
        return QCResult("Q7", "chưa điền", None, None, "điền cột ok (1 hợp lý / 0 vô nghĩa) trong qc/manual_check.csv")
    from .aug_build import aug_root

    man = pd.read_parquet(aug_root(cfg) / "manifest.parquet")
    man = man[man.skipped == ""].sort_values("path")
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "kind", "tid", "frame", "method", "regions", "ok", "note"])
        n = 0
        for kind in ("rep", "seam"):
            g = man[man.kind == kind].reset_index(drop=True)
            for r in (g.iloc[_even(len(g), 100)] if len(g) else g).itertuples():
                w.writerow([r.path, r.kind, r.tid, r.frame_idx, r.method, r.regions, "", ""])
                n += 1
    return QCResult("Q7", "chưa điền", None, None,
                    f"đã tạo {n} dòng (rep + seam); điền ok (1 hợp lý / 0 vô nghĩa: môi đôi, mắt lệch, mảng lạc)")


def q9_result(man: pd.DataFrame) -> QCResult:
    rep = man[man.kind == "rep"]
    by = rep.groupby("method").skipped.apply(lambda s: float((s != "").mean()))
    seam = float((man[man.kind == "seam"].skipped != "").mean()) if (man.kind == "seam").any() else float("nan")
    worst = max(list(by.values) + [seam])
    note = ", ".join(f"rep {m}={v:.2f}" for m, v in by.items()) + f", seam={seam:.2f}"
    return QCResult("Q9", worst, None, bool(np.isfinite(worst) and worst <= Q9_MAX_SKIP),
                    f"tỉ lệ skip ({note}); đạt khi mọi tỉ lệ ≤ {Q9_MAX_SKIP}")


def q9(cfg: Config) -> QCResult:
    from .aug_build import aug_root

    man = pd.read_parquet(aug_root(cfg) / "manifest.parquet")
    t = man[man.skipped != ""].groupby(["kind", "skipped"]).size().reset_index(name="n")
    (Path(cfg.out_root) / "qc").mkdir(parents=True, exist_ok=True)
    (Path(cfg.out_root) / "qc" / "q9_skips.md").write_text("## Q9 lý do skip (ffpp_aug)\n\n" + to_md(t) + "\n",
                                                           encoding="utf-8")
    return q9_result(man)


def run_qc(cfg: Config, fast: bool = False) -> Path:
    steps = [("Q1, Q8", lambda: q1_q8_tables(cfg)), ("Q4, Q4b", lambda: q4(cfg, fast)),
             ("Q7", lambda: [q7_sheet(cfg)]), ("Q9", lambda: [q9(cfg)])]
    res = []
    with progress.bar(total=len(steps), desc="qc", unit="bước") as pb:
        for name, fn in steps:
            pb.set_postfix_str(name, refresh=True)
            res += fn()
            pb.update(1)
    order = {"Q1": 1, "Q4": 4, "Q4b": 4.5, "Q7": 7, "Q8": 8, "Q9": 9}
    res.sort(key=lambda r: (order.get(r.name, 99), r.name))
    return write_report(res, Path(cfg.out_root) / "qc")
