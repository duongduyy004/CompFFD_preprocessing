"""P7: QC Q1–Q8 với tiêu chí đặt trước. Probe train trên target train (ghép online), đánh giá trên eval/val.

Trạng thái: chưa chạy thử trên FF++. Không đọc eval/test.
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
from .dataset import EvalCore, TrainCore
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


def q2(cfg: Config) -> QCResult:
    from .splits import build

    vc = json.loads((Path(cfg.out_root) / "select/valid_cells.json").read_text(encoding="utf-8"))
    _, meta = build(cfg.seed, cfg.n_squares, vc["empty"])
    n = meta["n_holdable"]
    return QCResult("Q2", n, None, n >= cfg.min_holdable, f"ô hợp lệ {len(vc['valid'])}, giữ lại được {n} (≥ {cfg.min_holdable})")


def _train_items(cfg, n, rho=0.0):
    ds = TrainCore(cfg, None, rho=rho)
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    return [ds[int(i)] for i in idx]


def q4(cfg: Config, fast: bool) -> QCResult:
    tr = _train_items(cfg, 200 if fast else 4000)
    X = np.stack([fft_dct_features(it["image"]) for it in tr])
    y = np.array([it["targets"]["L0"] for it in tr])
    ev = EvalCore(cfg, "val")
    sel = [i for i in range(len(ev)) if ev.man.iloc[i]["kind"] in ("real", "fake")]
    if fast:
        sel = sel[:: max(1, len(sel) // 200)]
    Xv = np.stack([fft_dct_features(ev[i]["image"]) for i in sel])
    yv = np.array([ev[i]["targets"]["L0"] for i in sel])
    gv = np.array([ev.man.iloc[i]["tid"] for i in sel])
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(X), y)
    s = clf.predict_proba(sc.transform(Xv))[:, 1]
    p, lo, hi = bootstrap_ci(auc, yv, s, gv, n=200 if fast else 1000)
    return QCResult("Q4", p, (lo, hi), bool(np.isfinite(hi) and hi <= 0.60), "DCT/FFT + logistic; đạt khi cận trên CI ≤ 0.60")


def q3_q5_q6(cfg: Config, fast: bool) -> list:
    try:
        import torch  # noqa: F401
    except ImportError:
        note = "cần torch (chạy trên máy chạy)"
        return [QCResult(n, "—", None, None, note) for n in ("Q3", "Q5", "Q6")]
    from .qc_probes import run_probes

    return run_probes(cfg, fast)


def q7_sheet(cfg: Config) -> QCResult:
    q = Path(cfg.out_root) / "qc"
    q.mkdir(parents=True, exist_ok=True)
    p = q / "manual_check.csv"
    if p.exists():
        rows = list(csv.DictReader(p.open(encoding="utf-8")))
        done = [r for r in rows if r.get("ok", "").strip() in ("0", "1")]
        if done:
            err = 1 - np.mean([int(r["ok"]) for r in done])
            return QCResult("Q7", float(err), None, bool(err <= 0.05), f"{len(done)} overlay đã kiểm; lỗi ≤ 5%")
        return QCResult("Q7", "chưa điền", None, None, "điền cột ok (1 đúng / 0 sai) trong qc/manual_check.csv")
    ov = sorted((Path(cfg.out_root) / "select/overlays").glob("*.png"))
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "tid", "frame", "method", "ok", "note"])
        for o in ov:
            tid, f, m = o.stem.split("_")
            w.writerow([o.as_posix(), tid, f, m, "", ""])
    return QCResult("Q7", "chưa điền", None, None, f"đã tạo {len(ov)} dòng; điền cột ok (1/0)")


def run_qc(cfg: Config, fast: bool = False) -> Path:
    steps = [("Q1, Q8", lambda: q1_q8_tables(cfg)), ("Q2", lambda: [q2(cfg)]), ("Q4", lambda: [q4(cfg, fast)]),
             ("Q3, Q5, Q6", lambda: q3_q5_q6(cfg, fast)), ("Q7", lambda: [q7_sheet(cfg)])]
    res = []
    with progress.bar(total=len(steps), desc="qc", unit="bước") as pb:
        for name, fn in steps:
            pb.set_postfix_str(name, refresh=True)
            res += fn()
            pb.update(1)
    order = {f"Q{i}": i for i in range(1, 9)}
    res.sort(key=lambda r: order.get(r.name, 99))
    return write_report(res, Path(cfg.out_root) / "qc")
