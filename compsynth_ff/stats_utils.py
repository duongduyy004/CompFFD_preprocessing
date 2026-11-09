"""AUC và CI bootstrap theo nhóm (video) — frame cùng video không độc lập.

Trạng thái: chưa chạy thử trên FF++.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y, score) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def accuracy(y, pred) -> float:
    return float(np.mean(np.asarray(y) == np.asarray(pred)))


def bootstrap_ci(metric_fn, y, score, groups, n: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple:
    y, score, groups = np.asarray(y), np.asarray(score), np.asarray(groups)
    point = metric_fn(y, score)
    ug = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        v = metric_fn(y[pick], score[pick])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(point), float(lo), float(hi)
