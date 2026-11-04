"""Đọc paths.toml (đường dẫn dataset, checkpoint, output). Ý nghĩa từng khóa: xem comment trong paths.toml.

Thứ tự ưu tiên: cờ dòng lệnh > file chỉ định bằng --paths > paths.local.toml > paths.toml.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent


def default_paths_file() -> Path:
    local = HERE / "paths.local.toml"
    return local if local.exists() else HERE / "paths.toml"


@dataclass
class Paths:
    file: Path
    raw: dict = field(repr=False)

    def _resolve(self, value: str, base: Path) -> Path | None:
        if not value:
            return None
        p = Path(value).expanduser()
        return p if p.is_absolute() else (base / p).resolve()

    def path(self, section: str, key: str) -> Path | None:
        """Đường dẫn đã resolve; None nếu để trống. Khóa [output] tương đối thì tính từ output.root."""
        value = self.raw.get(section, {}).get(key, "")
        if section == "output" and key != "root":
            return self._resolve(value, self.output_root)
        return self._resolve(value, self.file.parent)

    def value(self, section: str, key: str, default=None):
        v = self.raw.get(section, {}).get(key, default)
        return default if v == "" else v

    def require(self, section: str, key: str) -> Path:
        p = self.path(section, key)
        if p is None:
            raise SystemExit(f"Thiếu cấu hình [{section}].{key} trong {self.file} (hoặc truyền cờ dòng lệnh tương ứng)")
        return p

    @property
    def output_root(self) -> Path:
        return self._resolve(self.raw.get("output", {}).get("root", "") or ".", self.file.parent)


def load_paths(file: str | Path | None = None) -> Paths:
    f = Path(file).resolve() if file else default_paths_file()
    with open(f, "rb") as fh:
        raw = tomllib.load(fh)
    return Paths(f, raw)
