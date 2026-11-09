"""Ghép video target (real) với video fake 5 method theo tên file và split chính thức FF++.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config


@dataclass
class Target:
    tid: str
    subset: str
    real_path: Path
    fakes: dict = field(default_factory=dict)


def load_official_splits(splits_dir: Path) -> dict:
    out = {}
    for sub in ("train", "val", "test"):
        p = Path(splits_dir) / f"{sub}.json"
        for a, b in json.loads(p.read_text(encoding="utf-8")):
            out[(str(a), str(b))] = sub
            out[(str(b), str(a))] = sub
    return out


def discover_targets(cfg: Config) -> list:
    pairs = load_official_splits(cfg.splits_dir)
    found: dict = {}
    for m in cfg.methods:
        d = Path(cfg.data_root) / cfg.method_dirs[m]
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.mp4")):
            parts = p.stem.split("_")
            if len(parts) != 2:
                continue
            t, s = parts
            sub = pairs.get((t, s))
            if sub is None:
                continue
            tg = found.setdefault(t, {"subset": sub, "fakes": {}})
            if m in tg["fakes"]:
                raise ValueError(f"Nhiều hơn một fake {m} cho target {t}: {tg['fakes'][m].name}, {p.name}")
            tg["fakes"][m] = p
    out = []
    for t in sorted(found):
        real = Path(cfg.data_root) / cfg.real_dir / f"{t}.mp4"
        if not real.exists():
            warnings.warn(f"Thiếu video real {real}; bỏ target {t}")
            continue
        out.append(Target(tid=t, subset=found[t]["subset"], real_path=real, fakes=found[t]["fakes"]))
    return out
