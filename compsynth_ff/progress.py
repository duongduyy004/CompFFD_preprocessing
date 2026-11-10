"""Thanh tiến trình (tqdm) và dòng báo giai đoạn cho các lệnh CLI. Ghi ra stderr; stdout giữ nguyên.

Trong terminal: thanh cập nhật tại chỗ. Khi stderr chuyển ra file: in thưa (mỗi 10 s) để log không phình.
Tắt bằng `--no-progress` (đặt ENABLED = False).
"""
from __future__ import annotations

import sys

ENABLED = True


def bar(iterable=None, *, total: int | None = None, desc: str = "", unit: str = "it"):
    from tqdm import tqdm

    tty = sys.stderr.isatty()
    return tqdm(iterable, total=total, desc=desc, unit=unit, file=sys.stderr, disable=not ENABLED,
                dynamic_ncols=True, mininterval=0.5 if tty else 10.0, ascii=not tty)


def phase(cmd: str, msg: str) -> None:
    if ENABLED:
        print(f"[{cmd}] {msg}", file=sys.stderr, flush=True)
