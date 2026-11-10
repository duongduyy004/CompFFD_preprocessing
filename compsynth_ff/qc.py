"""P7 (spec augmentation 11/11 §6): QC Q1, Q4, Q7, Q8, Q9 với tiêu chí đặt trước.

Trạng thái: chưa chạy thử trên FF++. Không đọc eval/test.
Q4 so probe thống kê toàn ảnh trên ảnh ghép với cùng probe trên fake gốc; Q9 mô phỏng bộ bốc mẫu trên train.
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
from .dataset import EvalCore, FFppRawCore, TrainCore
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


Q9_MAX_NONE = 0.20  # tỉ lệ phải dùng fake gốc thay thế tối đa cho mỗi method (spec §6, đã duyệt)


def _even(n_total: int, n: int) -> np.ndarray:
    return np.linspace(0, n_total - 1, min(n, n_total)).astype(int)


def _probe(Xtr, ytr, Xv, yv, gv, fast):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    s = clf.predict_proba(sc.transform(Xv))[:, 1]
    return bootstrap_ci(auc, yv, s, gv, n=200 if fast else 1000)


def q4(cfg: Config, fast: bool) -> list:
    n = 200 if fast else 4000
    ds = TrainCore(cfg)
    tr = [ds[int(i)] for i in _even(len(ds), n)]
    tr = [it for it in tr if not it["targets"].get("fallback", False)]  # chỉ ảnh ghép thật sự
    X = np.stack([fft_dct_features(it["image"]) for it in tr])
    y = np.array([it["targets"]["L0"] for it in tr])
    ev = EvalCore(cfg, "val")
    sel = list(range(len(ev)))
    if fast:
        sel = sel[:: max(1, len(sel) // 200)]
    Xv = np.stack([fft_dct_features(ev[i]["image"]) for i in sel])
    yv = np.array([ev[i]["targets"]["L0"] for i in sel])
    gv = np.array([ev.man.iloc[i]["tid"] for i in sel])
    p, lo, hi = _probe(X, y, Xv, yv, gv, fast)
    out = [QCResult("Q4", p, (lo, hi), bool(np.isfinite(hi) and hi <= 0.60),
                    "real vs ảnh ghép; DCT/FFT + logistic; đạt khi cận trên CI ≤ 0.60")]
    rtr, rva = FFppRawCore(cfg, "train"), FFppRawCore(cfg, "val")
    a = [rtr[int(i)] for i in _even(len(rtr), n)]
    b = [rva[int(i)] for i in _even(len(rva), 200 if fast else 2000)]
    p2, lo2, hi2 = _probe(np.stack([fft_dct_features(it["image"]) for it in a]),
                          np.array([it["targets"]["L0"] for it in a]),
                          np.stack([fft_dct_features(it["image"]) for it in b]),
                          np.array([it["targets"]["L0"] for it in b]),
                          np.array([it["targets"]["tid"] for it in b]), fast)
    out.append(QCResult("Q4 (fake gốc)", p2, (lo2, hi2), None, "cùng probe trên real vs fake gốc FF++, chỉ để so"))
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
            return QCResult("Q7", float(err), None, bool(err <= 0.05),
                            f"{len(done)} ảnh ghép đã kiểm; tỉ lệ vô nghĩa ≤ 5%")
        return QCResult("Q7", "chưa điền", None, None, "điền cột ok (1 hợp lý / 0 vô nghĩa) trong qc/manual_check.csv")
    man = pd.read_parquet(Path(cfg.out_root) / "eval" / "val" / "manifest.parquet")
    fk = man[man.kind == "fake"].reset_index(drop=True)
    fk = fk.iloc[_even(len(fk), 100)] if len(fk) else fk
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "tid", "frame", "method", "region", "ok", "note"])
        for r in fk.itertuples():
            w.writerow([r.path, r.tid, r.frame_idx, r.method, r.region, "", ""])
    return QCResult("Q7", "chưa điền", None, None,
                    f"đã tạo {len(fk)} dòng ảnh ghép val; điền ok (1 hợp lý / 0 vô nghĩa: môi đôi, mắt lệch…)")


def q9_result(sim: pd.DataFrame) -> QCResult:
    by = sim.groupby("method").none.mean()
    worst = float(by.max()) if len(by) else float("nan")
    note = ", ".join(f"{m}={v:.2f}" for m, v in by.items())
    return QCResult("Q9", worst, None, bool(len(by) and worst <= Q9_MAX_NONE),
                    f"tỉ lệ fallback theo method ({note}); đạt khi mọi method ≤ {Q9_MAX_NONE}")


def q9(cfg: Config) -> QCResult:
    from .sampler import CellIndex
    from .select_cells import simulate_plans

    sel = Path(cfg.out_root) / "select"
    cells = pd.read_parquet(sel / "cells.parquet")
    mis = {tuple(x) for x in json.loads((sel / "misaligned.json").read_text(encoding="utf-8"))}
    fr = load_frames(cfg)
    sim = simulate_plans(cfg, CellIndex.from_cells(cells[cells.subset == "train"], cfg), fr[fr.subset == "train"],
                         mis, "q9")
    (Path(cfg.out_root) / "qc").mkdir(parents=True, exist_ok=True)
    k = sim[~sim.none].groupby(["method", "k"]).size().reset_index(name="n")
    (Path(cfg.out_root) / "qc" / "q9_sampler.md").write_text(
        "## Q9 phân bố số vùng k' theo method (train)\n\n" + to_md(k) + "\n", encoding="utf-8")
    return q9_result(sim)


def run_qc(cfg: Config, fast: bool = False) -> Path:
    steps = [("Q1, Q8", lambda: q1_q8_tables(cfg)), ("Q4", lambda: q4(cfg, fast)), ("Q7", lambda: [q7_sheet(cfg)]),
             ("Q9", lambda: [q9(cfg)])]
    res = []
    with progress.bar(total=len(steps), desc="qc", unit="bước") as pb:
        for name, fn in steps:
            pb.set_postfix_str(name, refresh=True)
            res += fn()
            pb.update(1)
    order = {f"Q{i}": i for i in range(1, 10)}
    res.sort(key=lambda r: (order.get(r.name.split()[0], 99), r.name))
    return write_report(res, Path(cfg.out_root) / "qc")
