"""Probe torch cho QC: Q3 (real vs A0-FF), Q5 (method trên crop vùng), Q6 (method chỉ từ hình dạng mask).

Trạng thái: CHƯA CHẠY THỬ (máy dev không có torch). Chạy ở Task 16 trên máy chạy.
Q3: train trên target train, đánh giá trên eval/val (real vs a0ff).
Q5, Q6: train/đánh giá trên target train tách theo video 80/20 (manifest eval không lưu mask).
"""
from __future__ import annotations

import numpy as np

from .dataset import EvalCore, TrainCore
from .qc import QCResult
from .regions import REGIONS
from .stats_utils import accuracy, auc, bootstrap_ci


def _resnet18(n_out: int):
    import torch.nn as nn
    import torchvision

    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, n_out)
    return m


def _small_cnn(n_out: int):
    import torch.nn as nn

    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(64, n_out))


def _to_x(imgs, size=224):
    import cv2
    import torch

    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    arr = [((cv2.resize(im, (size, size))[:, :, ::-1].astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
           for im in imgs]
    return torch.from_numpy(np.stack(arr))


def _fit_predict(model, Xtr, ytr, Xte, epochs, device):
    import torch

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    lossf = torch.nn.CrossEntropyLoss()
    ytr = torch.as_tensor(ytr, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            lossf(model(Xtr[b].to(device)), ytr[b].to(device)).backward()
            opt.step()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 128):
            out.append(torch.softmax(model(Xte[i:i + 128].to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def _bbox_crop(img, mask, size=112):
    import cv2

    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return cv2.resize(img[y0:y1, x0:x1], (size, size))


def run_probes(cfg, fast: bool) -> list:
    import cv2
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 1 if fast else 3
    n = 200 if fast else 6000
    res = []

    # Q3
    real = TrainCore(cfg, None, rho=0.0)
    a0 = TrainCore(cfg, None, rho=1.0)
    idx = np.linspace(0, len(real) // 2 - 1, min(n // 2, len(real) // 2)).astype(int) * 2
    tr_r = [real[int(i)]["image"] for i in idx]
    tr_a = [it["image"] for it in (a0[int(i)] for i in idx) if it["targets"]["cell"] == "a0ff"]
    ev = EvalCore(cfg, "val")
    sel = [i for i in range(len(ev)) if ev.man.iloc[i]["kind"] in ("real", "a0ff")]
    yv = np.array([1 if ev.man.iloc[i]["kind"] == "a0ff" else 0 for i in sel])
    gv = np.array([ev.man.iloc[i]["tid"] for i in sel])
    p = _fit_predict(_resnet18(2), _to_x(tr_r + tr_a), [0] * len(tr_r) + [1] * len(tr_a),
                     _to_x([ev[i]["image"] for i in sel]), epochs, device)[:, 1]
    a, lo, hi = bootstrap_ci(auc, yv, p, gv, n=200 if fast else 1000)
    res.append(QCResult("Q3", a, (lo, hi), bool(a <= 0.65), "ResNet-18 real vs A0-FF; đạt khi AUC ≤ 0.65"))

    # Q5, Q6: mẫu fake từ target train, tách 80/20 theo video
    fk = TrainCore(cfg, None, rho=0.0)
    ids = np.linspace(0, len(fk) // 2 - 1, min(n, len(fk) // 2)).astype(int) * 2 + 1
    items = [fk[int(i)] for i in ids]
    tids = sorted({fk.fake_slots[(int(i) // 2) % len(fk.fake_slots)][0] for i in ids})
    hold = set(tids[: max(1, len(tids) // 5)])
    meta = [fk.fake_slots[(int(i) // 2) % len(fk.fake_slots)] for i in ids]
    methods = sorted({m for _, _, _, m in meta})
    mi = {m: j for j, m in enumerate(methods)}

    crops, ys, tr_mask, groups = [], [], [], []
    for it, (t, f, r, m) in zip(items, meta):
        c = _bbox_crop(it["image"], it["targets"]["mask"])
        if c is None:
            continue
        crops.append(c); ys.append(mi[m]); tr_mask.append(t not in hold); groups.append(t)  # noqa: E702
    ys, tr_mask, groups = np.array(ys), np.array(tr_mask), np.array(groups)
    pr = _fit_predict(_resnet18(len(methods)), _to_x([c for c, k in zip(crops, tr_mask) if k], 112), ys[tr_mask],
                      _to_x([c for c, k in zip(crops, tr_mask) if not k], 112), epochs, device)
    pred, yt = pr.argmax(1), ys[~tr_mask]
    macro = float(np.mean([np.mean(pred[yt == k] == k) for k in np.unique(yt)]))
    conf = [f"{methods[a]}→{methods[b]}" for a in np.unique(yt) for b in range(len(methods))
            if a != b and np.mean(pred[yt == a] == b) > 0.15]
    res.append(QCResult("Q5", macro, None, bool(macro >= 0.90), f"macro acc ≥ 0.90; cặp nhầm > 15%: {conf or 'không'}"))

    worst, notes, ok = 0.0, [], True
    for r in REGIONS:
        sel_r = [j for j, (_, _, rr, _) in enumerate(meta) if rr == r]
        ms = sorted({meta[j][3] for j in sel_r})
        if len(ms) < 2:
            continue
        mm = {m: k for k, m in enumerate(ms)}
        X = [cv2.resize(items[j]["targets"]["mask"], (64, 64))[None] for j in sel_r]
        y = np.array([mm[meta[j][3]] for j in sel_r])
        g = np.array([meta[j][0] for j in sel_r])
        trm = np.array([t not in hold for t in g])
        if trm.all() or (~trm).all():
            continue
        Xt = torch.from_numpy(np.stack(X).astype(np.float32))
        pr = _fit_predict(_small_cnn(len(ms)), Xt[torch.from_numpy(trm)], y[trm], Xt[torch.from_numpy(~trm)], epochs, device)
        a, lo, hi = bootstrap_ci(accuracy, y[~trm], pr.argmax(1), g[~trm], n=200 if fast else 1000)
        thr = 1 / len(ms) + 0.10
        ok &= bool(np.isfinite(hi) and hi <= thr)
        worst = max(worst, a)
        notes.append(f"{r}: acc {a:.2f} CI≤{hi:.2f} (ngưỡng {thr:.2f})")
    res.append(QCResult("Q6", worst, None, ok if notes else None, "; ".join(notes) or "không đủ method/vùng"))
    return res
