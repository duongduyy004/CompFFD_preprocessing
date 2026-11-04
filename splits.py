"""Tra seen/unseen theo split S-bal và đọc split video chuẩn của FF++.

Seen/unseen KHÔNG ghi vào ảnh: mỗi mẫu chỉ mang `pair`; file split tra lúc train/đánh giá.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from config import ARTIFACTS, CELLS, CONTROL, cell_name, parse_cell

DEFAULT_SPLIT_DIR = Path(__file__).resolve().parent / "compffd_splits"     # nằm trong repo (xem SOURCE.md)


def labeled_cells(L1: dict) -> set[str]:
    """Mọi ô (vùng×loại A1–A6) mà nhãn L1 gán cho ảnh, gồm cả vùng bị mask tràn sang (không chỉ vùng đích).
    A0 (đối chứng), pristine, ignore không tính."""
    return {cell_name(r, a) for r, a in L1.items() if a in ARTIFACTS}


@dataclass(frozen=True)
class CompSplit:
    name: str
    seen: frozenset[str]
    unseen: frozenset[str]

    def status(self, pair: str | None) -> str:
        """'real' | 'seen' | 'unseen' | 'control' (A0)."""
        if pair is None:
            return "real"
        if parse_cell(pair)[1] == CONTROL:
            return "control"
        if pair in self.seen:
            return "seen"
        if pair in self.unseen:
            return "unseen"
        raise KeyError(f"ô {pair} không có trong split {self.name}")

    def train_ok(self, L1: dict) -> bool:
        """Được dùng để train (hoặc chọn hyperparameter trên val) ở split này: KHÔNG ô nào trong nhãn L1 là
        unseen. Kiểm tra trên L1 chứ không chỉ trên `pair`, vì mask của ô seen có thể tràn sang vùng khác và gán
        nhãn một ô unseen (ví dụ eyes×A2 tràn sang skin → skin×A2)."""
        return not (labeled_cells(L1) & self.unseen)

    def seen_cells(self) -> list[tuple[str, str]]:
        return [c for c in CELLS if cell_name(*c) in self.seen]

    def unseen_cells(self) -> list[tuple[str, str]]:
        return [c for c in CELLS if cell_name(*c) in self.unseen]


def load_split(name_or_path: str | Path, split_dir: Path = DEFAULT_SPLIT_DIR) -> CompSplit:
    p = Path(name_or_path)
    if not p.suffix:
        p = split_dir / f"{name_or_path}.json"
    spec = json.loads(p.read_text(encoding="utf-8"))
    seen, unseen = frozenset(spec["seen"]), frozenset(spec["unseen"])
    allc = {cell_name(*c) for c in CELLS}
    assert seen | unseen == allc and not (seen & unseen), f"{p}: seen/unseen không phủ đúng 30 ô"
    return CompSplit(spec["split"], seen, unseen)


def load_all_splits(split_dir: Path = DEFAULT_SPLIT_DIR) -> list[CompSplit]:
    files = sorted(Path(split_dir).glob("S-bal-*.json"))
    if not files:     # danh sách rỗng sẽ làm mọi kiểm tra leakage "đạt" mà không kiểm gì
        raise FileNotFoundError(f"không thấy S-bal-*.json trong {split_dir}")
    return [load_split(p) for p in files]


def ffpp_video_subsets(split_json_dir: Path) -> dict[str, str]:
    """Đọc train.json/val.json/test.json chuẩn của FF++ (danh sách cặp ["071", "054"]).

    Trả về {video_id: subset}. Video real của FF++ có id 000..999; mỗi cặp góp 2 id.
    Identity = video id (FF++ mỗi video một người), nên split theo video = split theo identity.
    """
    out: dict[str, str] = {}
    for subset in ("train", "val", "test"):
        pairs = json.loads((Path(split_json_dir) / f"{subset}.json").read_text(encoding="utf-8"))
        for pair in pairs:
            for vid in pair:
                if vid in out and out[vid] != subset:
                    raise ValueError(f"video {vid} nằm ở cả {out[vid]} và {subset}")
                out[vid] = subset
    return out
