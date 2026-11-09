"""Mọi assert chống leakage gom về một chỗ.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import pandas as pd


class LeakageError(Exception):
    """Vi phạm quy tắc chống leakage (split video, ngưỡng chỉ trên val, ô unseen)."""


def assert_subset(subset: str, allowed: set, what: str) -> None:
    if subset not in allowed:
        raise LeakageError(f"{what}: subset '{subset}' không được phép (chỉ {sorted(allowed)})")


def assert_val_only(df: pd.DataFrame, what: str) -> None:
    bad = set(df["subset"].unique()) - {"val"}
    if bad:
        raise LeakageError(f"{what}: chỉ được chỉnh trên val, nhận cả {sorted(bad)}")


def assert_seen(cell: tuple, seen: set) -> None:
    if tuple(cell) not in seen:
        raise LeakageError(f"Ô {cell} không thuộc tập seen của split")
