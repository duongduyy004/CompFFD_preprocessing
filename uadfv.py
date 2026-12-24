"""Bộ đánh giá UADFV: 49 real + 49 fake.

Nguồn: thư mục đã giải nén, video nằm dưới thư mục real/ và fake/; fake `<id>_fake.mp4` ghép với real `<id>.mp4`.
Cách đặt tên này chưa kiểm trên bản thật: không ghép được cặp thì script dừng và báo tên file.
Chạy:  python uadfv.py --config config.yaml --workers 4 --zip      (chạy thử: --limit 3)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import common as C
import cross_common as X

SRC = r"F:\DeepFakedata\UADFV_videos"
OUT = r"C:\duy_output\UADFV"


def list_items(src: Path) -> list[X.Item]:
    """Cluster = cặp (video real, fake làm từ nó)."""
    vids = []
    for rel, path in X.list_videos(src):
        *dirs, name = rel.split("/")
        kinds = {"real", "fake"} & {d.lower() for d in dirs}
        if len(kinds) != 1:
            raise C.GateError(f"UADFV: không biết {rel} là real hay fake (cần nằm dưới thư mục real/ hoặc fake/)")
        fake, stem = kinds == {"fake"}, name[:-4]
        vids.append((fake, stem, re.sub(r"_fake$", "", stem) if fake else stem, path))
    real = {key for fake, _, key, *_ in vids if not fake}
    lost = [stem for fake, stem, key, *_ in vids if fake and key not in real]
    if lost:
        raise C.GateError(f"UADFV: {len(lost)} video fake không có video real cùng id: {lost[:5]}; real có {sorted(real)[:5]}")
    return [X.item("UADFV-fake" if fake else "UADFV-real", stem, fake, path, key)
            for fake, stem, key, path in vids]


SPEC = X.Spec("UADFV", "uadfv.py", SRC, OUT, list_items, 98, (49, 49))


def main(argv=None, *, det=None) -> int:
    return X.main(SPEC, argv, det=det)


if __name__ == "__main__":
    sys.exit(main())
