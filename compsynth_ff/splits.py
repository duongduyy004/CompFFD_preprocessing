"""Split giữ lại tổ hợp cho lưới 5 vùng × 5 method bằng hình vuông Latin (chuyển từ scripts/ffpp_region_splits.py).

Trạng thái: chưa chạy thử trên FF++.
Ô (r, m) thuộc nhóm (k·r + m) mod 5 sau khi hoán vị nhãn theo seed. Mỗi nhóm là một transversal.
K hình vuông trực giao → mỗi ô unseen đúng K lần, hai ô bất kỳ cùng unseen ≤ 1 lần.
Ô rỗng bị bỏ; method/vùng còn < MIN_VALID ô hợp lệ thành "luôn seen".
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

REGIONS = ["eyes", "nose", "mouth", "skin", "boundary"]
METHODS = ["DF", "F2F", "FS", "NT", "FSh"]
N = 5
MIN_VALID = 3
MIN_SEEN = 2


def build(seed: int, n_squares: int, empty: list) -> tuple:
    empty = [tuple(c) for c in empty]
    rng = random.Random(seed)
    rp = list(range(N)); rng.shuffle(rp)
    mp = list(range(N)); rng.shuffle(mp)
    valid = {(r, m) for r in REGIONS for m in METHODS} - set(empty)
    n_valid_m = {m: sum((r, m) in valid for r in REGIONS) for m in METHODS}
    n_valid_r = {r: sum((r, m) in valid for m in METHODS) for r in REGIONS}
    fixed_m = sorted(m for m in METHODS if n_valid_m[m] < MIN_VALID)
    fixed_r = sorted(r for r in REGIONS if n_valid_r[r] < MIN_VALID)
    holdable = {(r, m) for (r, m) in valid if m not in fixed_m and r not in fixed_r}

    splits = []
    for k in range(1, n_squares + 1):
        for g in range(N):
            unseen = sorted((REGIONS[i], METHODS[j]) for i, j in itertools.product(range(N), range(N))
                            if (k * rp[i] + mp[j]) % N == g and (REGIONS[i], METHODS[j]) in holdable)
            splits.append({"square": k, "group": g, "unseen": [list(c) for c in unseen],
                           "seen": [list(c) for c in sorted(valid - set(unseen))]})
    meta = {"seed": seed, "n_squares": n_squares, "empty": [list(c) for c in sorted(empty)],
            "always_seen_methods": fixed_m, "always_seen_regions": fixed_r,
            "valid": [list(c) for c in sorted(valid)], "holdable": [list(c) for c in sorted(holdable)],
            "n_valid": len(valid), "n_holdable": len(holdable)}
    return splits, meta


def verify(splits: list, meta: dict) -> list:
    valid = {tuple(c) for c in meta["valid"]}
    holdable = {tuple(c) for c in meta["holdable"]}
    fixed_m, fixed_r = set(meta["always_seen_methods"]), set(meta["always_seen_regions"])
    problems, cnt, pair = [], {c: 0 for c in holdable}, {}
    for s in splits:
        tag = f"split {s['square']}-{s['group']}"
        U, S = {tuple(c) for c in s["unseen"]}, {tuple(c) for c in s["seen"]}
        if U | S != valid or U & S:
            problems.append(f"{tag}: seen/unseen không phân hoạch đúng tập ô hợp lệ")
        if not U:
            problems.append(f"{tag}: không có ô unseen")
        for c in U:
            cnt[c] = cnt.get(c, 0) + 1
        for a, b in itertools.combinations(sorted(U), 2):
            pair[(a, b)] = pair.get((a, b), 0) + 1
        for m in set(METHODS) - fixed_m:
            if sum(1 for (_, mm) in S if mm == m) < MIN_SEEN:
                problems.append(f"{tag}: method {m} còn < {MIN_SEEN} ô seen")
        for r in set(REGIONS) - fixed_r:
            if sum(1 for (rr, _) in S if rr == r) < MIN_SEEN:
                problems.append(f"{tag}: vùng {r} còn < {MIN_SEEN} ô seen")
    if holdable and len(set(cnt.values())) > 1:
        problems.append("số lần unseen không đều giữa các ô")
    if pair and max(pair.values()) > 1:
        problems.append("có cặp ô cùng unseen nhiều hơn 1 lần")
    return problems


def write_splits(splits: list, meta: dict, out_dir: Path) -> list:
    from .io_utils import atomic_write_bytes

    out = []
    for i, s in enumerate(splits, 1):
        p = Path(out_dir) / f"FF-{i:02d}.json"
        spec = {**meta, **s, "split_id": f"FF-{i:02d}"}
        atomic_write_bytes(p, json.dumps(spec, ensure_ascii=False, indent=2).encode("utf-8"))
        out.append(p)
    return out
