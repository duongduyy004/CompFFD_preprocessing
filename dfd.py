"""Bộ đánh giá DFD (DeepFakeDetection, c23): 363 real + 3.068 fake.

DFD không có split train/test chính thức và không dùng để train ở đây, nên toàn bộ là tập test.
Nguồn: thư mục đã giải nén, real nằm dưới thư mục có chữ "original", fake dưới thư mục có chữ "manipulated".
Chạy:  python dfd.py --config config.yaml --workers 4 --zip      (chạy thử: --limit 3)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import common as C
import cross_common as X

SRC = r"F:\DeepFakedata\DFD"
OUT = r"C:\duy_output\DFD"


def list_items(src: Path) -> list[X.Item]:
    """Real `<actor>__<scene>`, fake `<target>_<source>__<scene>__<id>`. Cluster = actor đích."""
    out = []
    for rel, path in X.list_videos(src):
        *dirs, name = rel.split("/")
        low = "/".join(dirs).lower()
        if ("original" in low) == ("manipulated" in low):
            raise C.GateError(f"DFD: không biết {rel} là real hay fake (cần thư mục original... hoặc manipulated...)")
        if {"raw", "c0", "c40"} & set(low.split("/")):
            raise C.GateError(f"DFD: {rel} không phải bản nén c23")
        fake, stem = "manipulated" in low, name[:-4]
        m = re.fullmatch(r"(\d+)_\d+__.+" if fake else r"(\d+)__.+", stem)
        if not m:
            raise C.GateError(f"DFD: tên file {'fake' if fake else 'real'} không đúng dạng: {rel}")
        out.append(X.item("DFD-fake" if fake else "DFD-real", stem, fake, path, m.group(1)))
    return out


SPEC = X.Spec("DFD", "dfd.py", SRC, OUT, list_items, 3431, (363, 3068))


def main(argv=None, *, det=None) -> int:
    return X.main(SPEC, argv, det=det)


if __name__ == "__main__":
    sys.exit(main())
