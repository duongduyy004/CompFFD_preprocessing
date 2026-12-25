"""Bộ đánh giá WildDeepfake, split test: 806 chuỗi ảnh mặt.

Bộ này chỉ phát hành ảnh mặt đã cắt và căn chỉnh nên KHÔNG detect/crop lại, không cần GPU: lấy tối đa 32 ảnh cách đều mỗi
chuỗi, giữ kích thước gốc, lưu JPEG như các bộ khác. Cách cắt mặt khác dữ liệu train: phải ghi rõ khi báo cáo.
Nguồn: thư mục có real_test/ và fake_test/ (ở độ sâu tối đa 3; hoặc real/ và fake/), chứa *.tar.gz hoặc ảnh đã giải nén.
Chạy:  python wilddeepfake.py --config config.yaml --workers 4 --zip      (chạy thử: --limit 3)
"""
from __future__ import annotations

import re
import sys
import tarfile
from pathlib import Path

import common as C
import cross_common as X

SRC = r"F:\DeepFakedata\WildDeepfake_official"
OUT = r"C:\duy_output\WildDeepfake"


def _frame_no(stem: str) -> int | None:
    m = re.search(r"(\d+)$", stem)
    return int(m.group(1)) if m else None


def sequences(names, where) -> dict[str, tuple]:
    """Thư mục trực tiếp chứa ảnh → ((frame_idx, tên ảnh), ...). Tên ảnh = số frame (README WildDeepfake)."""
    by: dict[str, list] = {}
    for raw in names:
        name = raw.replace("\\", "/")
        base = name.rsplit("/", 1)[-1]
        if not base.startswith(".") and base.lower().endswith((".png", ".jpg", ".jpeg")):
            by.setdefault(name.rsplit("/", 1)[0] if "/" in name else "", []).append(raw)
    out = {}
    for d, group in by.items():
        nums = [_frame_no(n.rsplit(".", 1)[0]) for n in group]
        if None in nums or len(set(nums)) != len(nums):
            raise C.GateError(f"{where}: thư mục {d!r} có tên ảnh không phải số frame duy nhất: {sorted(group)[:3]}")
        out[d] = tuple(sorted(zip(nums, group)))
    return out


def find_kind_dir(src: Path, kind: str) -> Path:
    """Thư mục <kind>_test nông nhất; không có thì <kind>. Hai thư mục cùng độ sâu là nhập nhằng → GateError."""
    levels = [[p for p in src.glob(g) if p.is_dir()] for g in ("*", "*/*", "*/*/*")]
    for pat in (rf"{kind}[ _-]?test", kind):
        for dirs in levels:
            hits = [p for p in dirs if re.fullmatch(pat, p.name.lower())]
            if len(hits) > 1:
                raise C.GateError(f"nhiều thư mục {kind}: {[str(p) for p in hits]}")
            if hits:
                return hits[0]
    raise C.GateError(f"không thấy thư mục {kind}_test (hoặc {kind}) trong {src}: có {[p.name for p in levels[0]][:10]}")


def list_items(src: Path) -> list[X.Item]:
    """Mỗi chuỗi ảnh là một video. Cluster = file tar / thư mục con cấp một (coi là cùng nguồn; chưa kiểm chứng)."""
    out = []
    for kind in ("real", "fake"):
        d = find_kind_dir(src, kind)
        tars = sorted(p for p in d.iterdir() if p.is_file() and p.name.endswith((".tar.gz", ".tar", ".tgz")))
        subs = sorted(p for p in d.iterdir() if p.is_dir())
        if tars and subs:
            raise C.GateError(f"{d} có cả file tar lẫn thư mục đã giải nén ({subs[0].name}): để lại một loại, tránh đếm trùng")
        for p in tars or subs:
            num = p.name.split(".", 1)[0]
            if p.is_dir():
                names = [q.relative_to(p).as_posix() for q in p.rglob("*") if q.is_file()]
            else:
                with tarfile.open(p, "r:*") as fh:  # đuôi .tar.gz nhưng có thể là tar không nén
                    names = [m.name for m in fh if m.isfile()]
            for sub, images in sorted(sequences(names, p).items()):
                stem = "__".join([num, *(x for x in sub.split("/") if x not in ("", "."))])
                out.append(X.item(f"WDF-{kind}", stem, kind == "fake", p, f"{kind}/{num}", images=images))
    return out


SPEC = X.Spec("WildDeepfake", "wilddeepfake.py", SRC, OUT, list_items, 806, crop=False)


def main(argv=None, *, det=None) -> int:
    return X.main(SPEC, argv, det=det)


if __name__ == "__main__":
    sys.exit(main())
