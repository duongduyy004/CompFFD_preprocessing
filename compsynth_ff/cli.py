"""CLI: python -m compsynth_ff.cli {extract,select,render,qc,smoke} --config config.yaml

Trạng thái: chưa chạy thử trên FF++.
Thứ tự: smoke → extract → select (lần đầu với cells cũ: --adopt-legacy) → (xem select/report.md, overlay)
→ realign → export-raw → build-aug → qc. Spec: spec_code_augmentation_ghep_artifact_2026-11-11.md.
"""
from __future__ import annotations

import argparse
import functools
import shutil
import sys
from pathlib import Path

from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="compsynth_ff")
    ap.add_argument("cmd", choices=["extract", "select", "realign", "export-raw", "build-aug", "qc", "smoke"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-failed", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="cho phép chạy model trên CPU (chậm)")
    ap.add_argument("--n-targets", type=int, default=3)
    ap.add_argument("--adopt-legacy", action="store_true",
                    help="select: nhận cells.parquet tính bằng hash select cũ (10/11) nếu config không đổi")
    ap.add_argument("--no-progress", action="store_true", help="tắt thanh tiến trình (stderr)")
    return ap


def _die(msg: str) -> None:
    print(f"LỖI: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _preflight(cfg, args) -> str:
    from .video import check_ffmpeg

    try:
        check_ffmpeg()
    except RuntimeError as e:
        _die(str(e))
    device = "cpu"
    if not args.cpu:
        try:
            import torch
        except ImportError:
            _die("Không có torch; cài torch CUDA hoặc dùng --cpu")
        if not torch.cuda.is_available():
            _die("Không thấy CUDA; kiểm tra driver/torch hoặc dùng --cpu")
        device = "cuda"
    out = Path(cfg.out_root)
    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    if free_gb < 70:
        print(f"CẢNH BÁO: ổ chứa out_root chỉ còn {free_gb:.0f} GB (< 70 GB)", file=sys.stderr)
    return device


def _models(device: str):
    from .align import RetinaFaceDetector
    from .parsing import BiSeNetParser

    return functools.partial(RetinaFaceDetector, device=device), functools.partial(BiSeNetParser, device=device)


def _smoke(cfg, targets, out: Path) -> None:
    import cv2
    import numpy as np

    from .align import EYE_DIST_336
    from .extract import target_dir
    from .io_utils import read_png, write_png
    from .overlay import draw_regions
    from .regions import build_regions

    for t in targets:
        d = target_dir(cfg, t.tid)
        for p in sorted((d / "parse").glob("*_real.png"))[:2]:
            f = p.name.split("_")[0]
            img = read_png(d / "crops" / f"{f}_real.png", cv2.IMREAD_COLOR)
            pr = read_png(p, cv2.IMREAD_UNCHANGED)
            panels = [draw_regions(img, build_regions(pr, pr, EYE_DIST_336, 0.15, cfg).labels)]
            for m in cfg.methods:
                q = d / "de" / f"{f}_{m}.png"
                if q.exists():
                    de = read_png(q, cv2.IMREAD_UNCHANGED)
                    panels.append(cv2.applyColorMap(np.clip(de.astype(np.int32) * 4, 0, 255).astype(np.uint8),
                                                    cv2.COLORMAP_JET))
            write_png(out / f"{t.tid}_{f}.png", np.hstack(panels))
    print(f"Overlay smoke: {out}")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(Path(args.config))
    from . import progress, runinfo

    progress.ENABLED = not args.no_progress

    if args.cmd in ("extract", "smoke"):
        device = _preflight(cfg, args)
        from .extract import run_extract
        from .pairs import discover_targets

        ts = discover_targets(cfg)
        if args.cmd == "smoke":
            ts = [t for t in ts if t.subset == "val"][: args.n_targets]
        det, par = _models(device)
        runinfo.write(cfg, args.cmd)
        res = run_extract(cfg, ts, det, par, workers=args.workers, force=args.force, skip_failed=args.skip_failed)
        print(res.status.value_counts().to_string())
        if args.cmd == "smoke":
            _smoke(cfg, ts, Path(cfg.out_root) / "smoke" / "overlays")
        return 0 if not (res.status == "failed").any() else 1
    if args.cmd == "select":
        from .select_cells import AdoptError, SelectionError, adopt_legacy, run_select

        runinfo.write(cfg, "select")
        try:
            if args.adopt_legacy:
                adopt_legacy(cfg, Path(args.config))
            r = run_select(cfg, force=args.force)
        except (SelectionError, AdoptError) as e:
            _die(str(e))
        print(f"τ = {r['tau']:.3f}; c = {r['c']}; cells {'dùng lại' if r['reused'] else 'tính mới'}. "
              f"Xem {Path(cfg.out_root) / 'select/report.md'}")
        return 0
    if args.cmd in ("realign", "export-raw", "build-aug"):
        device = _preflight(cfg, args)
        import shutil as _sh

        from .pairs import discover_targets

        ts = discover_targets(cfg)
        det, par = _models(device)
        runinfo.write(cfg, args.cmd)
        if args.cmd == "realign":
            from .realign import run_realign

            if args.force:
                for p_ in (Path(cfg.out_root) / "targets").glob("*/align.parquet"):
                    p_.unlink()
            from .realign import RealignError, check_realign, realign_summary

            res = run_realign(cfg, ts, det)
            print(res.status.value_counts().to_string())
            rate, reasons = realign_summary(cfg, [t.tid for t in ts if t.subset == "train"])
            print(f"Tỉ lệ frame ok: {rate:.1%}; lý do lỗi: {reasons}")
            try:
                check_realign(rate)
            except RealignError as e:
                _die(str(e))
        elif args.cmd == "export-raw":
            from .raw_export import export_raw, raw_root

            if args.force:
                _sh.rmtree(raw_root(cfg), ignore_errors=True)
            print(export_raw(cfg, ts, det))
        else:
            from .aug_build import aug_root, build_aug
            from .select_cells import SelectionError

            if args.force:
                _sh.rmtree(aug_root(cfg), ignore_errors=True)
            try:
                print(build_aug(cfg, ts, par))
            except SelectionError as e:
                _die(str(e))
        return 0
    if args.cmd == "qc":
        from .qc import run_qc

        runinfo.write(cfg, "qc")
        print(run_qc(cfg, fast=args.fast))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
