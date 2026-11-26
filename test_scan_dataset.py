"""Test cho scan_dataset.py trên dataset tổng hợp nhỏ (MINH HỌA, không phải dữ liệu thật)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import scan_dataset as sd

H, W = 60, 50


def _img(seed=0):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(60, 200, (H, W, 3), dtype=np.uint8), (0, 0), 2)


def _mask():
    m = np.zeros((H, W), np.uint8)
    m[20:40, 15:35] = 255
    return m


def _wr(root: Path, rel: str, img, q=95):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if rel.endswith(".png"):
        cv2.imwrite(str(p), img)
    else:
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, q])


def _build(root: Path, bad_seam=True, bad_rep=True, bad_w=False):
    ff = root / "ffpp"
    base = _img()
    raw = []
    for f in range(4):
        rel = f"raw/train/real/000/{f:05d}.jpg"
        _wr(ff, rel, base)
        raw.append({"path": rel, "split": "train", "label": 0, "method": "real", "tid": "000", "video_id": "000",
                    "frame_idx": f, "w": W, "h": H, "jpeg_q": 95})
        relf = f"raw/train/DF/000_001/{f:05d}.jpg"
        _wr(ff, relf, _img(1))
        raw.append({"path": relf, "split": "train", "label": 1, "method": "DF", "tid": "000", "video_id": "000_001",
                    "frame_idx": f, "w": W + (1 if bad_w and f == 0 else 0), "h": H, "jpeg_q": 95})
    m = _mask()
    _wr(ff, "aug/train/masks/x.png", m)
    aug = []

    def add(kind, method, f, delta_in, name):
        im = base.astype(np.int16)
        im[m > 0] += delta_in
        rel = f"aug/train/{kind}/{name}/000/{f:05d}.jpg"
        _wr(ff, rel, np.clip(im, 0, 255).astype(np.uint8))
        aug.append({"path": rel, "mask_path": "aug/train/masks/x.png", "kind": kind, "label": int(kind == "rep"),
                    "tid": "000", "video_id": "000", "frame_idx": f, "method": method, "w": W, "h": H, "jpeg_q": 95})

    add("seam", "DF", 0, 1, "s")
    if bad_seam:
        add("seam", "DF", 1, 50, "s")  # bóng đôi: d_in ≈ 50
    for f, meth in enumerate(["DF", "F2F", "NT"]):
        add("rep", meth, f, 30, meth)
    if bad_rep:
        add("rep", "F2F", 3, 0, "F2F")  # rep vô hình: d_in ≈ 0
    pd.DataFrame(raw).to_parquet(ff / "manifest_raw.parquet")
    pd.DataFrame(aug).to_parquet(ff / "manifest_aug.parquet")
    pd.DataFrame(columns=["level", "split", "method", "tid", "video_id", "frame_idx", "kind", "reason"]).to_parquet(
        ff / "drops.parquet")
    return root


def _gates(tmp_path, **kw):
    root = _build(tmp_path / "ds", **kw)
    out = tmp_path / "scan"
    assert sd.main(["--root", str(root), "--out", str(out), "--workers", "1"]) in (0, 1)
    return json.loads((out / "gates.json").read_text(encoding="utf-8")), out


def test_gates_catch_bad_seam_and_rep(tmp_path):
    g, out = _gates(tmp_path)
    assert g["C2"]["pass"] is False and g["C3"]["pass"] is False
    assert g["C1"]["pass"] is True and g["C4"]["pass"] is True
    assert len(pd.read_csv(out / "seam_bong_doi.csv")) == 1
    assert len(pd.read_csv(out / "rep_khong_thay_dan.csv")) == 1
    assert (out / "gates.md").exists() and (out / "scan_aug.parquet").exists()


def test_gates_pass_when_clean(tmp_path):
    g, _ = _gates(tmp_path, bad_seam=False, bad_rep=False)
    assert all(g[k]["pass"] for k in ("C1", "C2", "C3", "C4", "C5"))
    assert "C6" not in g


def test_c1_catches_wh_mismatch(tmp_path):
    g, _ = _gates(tmp_path, bad_seam=False, bad_rep=False, bad_w=True)
    assert g["C1"]["pass"] is False and g["C1"]["value"]["wh_mismatch"] == 1


def test_c6_compares_with_v1(tmp_path):
    root = _build(tmp_path / "ds", bad_seam=False, bad_rep=False)
    v1 = tmp_path / "v1"
    man = pd.read_parquet(root / "ffpp/manifest_raw.parquet")
    rows = []
    for r in man.itertuples():
        img = cv2.imread(str(root / "ffpp" / r.path))
        rel = r.path[:-4] + ".png"
        _wr(v1 / "ffpp", rel, cv2.resize(img, (224, 224)))
        rows.append({"path": rel, "video_id": r.video_id, "frame_idx": r.frame_idx})
    pd.DataFrame(rows).to_parquet(v1 / "ffpp/manifest_raw.parquet")
    out = tmp_path / "scan"
    sd.main(["--root", str(root), "--out", str(out), "--v1", str(v1), "--workers", "1"])
    g = json.loads((out / "gates.json").read_text(encoding="utf-8"))
    assert g["C6"]["pass"] is True and g["C6"]["value"]["same_frames"] is True
