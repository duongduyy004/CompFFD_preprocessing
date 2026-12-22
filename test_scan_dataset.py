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


def _build(root: Path, bad_rep=True, bad_w=False, old_seam=False):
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

    if old_seam:  # manifest cũ (trước 02/12/2026) còn dòng seam: scan phải bỏ qua
        add("seam", "DF", 0, 50, "s")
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


def test_gates_catch_bad_rep(tmp_path):
    g, out = _gates(tmp_path)
    assert g["C3"]["pass"] is False and "C2" not in g
    assert g["C1"]["pass"] is True and g["C4"]["pass"] is True
    assert not (out / "seam_bong_doi.csv").exists()
    assert len(pd.read_csv(out / "rep_khong_thay_dan.csv")) == 1
    assert (out / "gates.md").exists() and (out / "scan_aug.parquet").exists()


def test_gates_pass_when_clean(tmp_path):
    g, _ = _gates(tmp_path, bad_rep=False)
    assert all(g[k]["pass"] for k in ("C1", "C3", "C4", "C5"))
    assert "C6" not in g


def test_c1_catches_wh_mismatch(tmp_path):
    g, _ = _gates(tmp_path, bad_rep=False, bad_w=True)
    assert g["C1"]["pass"] is False and g["C1"]["value"]["wh_mismatch"] == 1


def test_c6_compares_with_v1(tmp_path):
    root = _build(tmp_path / "ds", bad_rep=False)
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


# ---------- sửa sau review cuối ----------
def test_c6_two_methods_same_video_id(tmp_path):
    """FF++ thật: DF/F2F/... của cùng cặp có chung video_id → khóa phải gồm method."""
    root = _build(tmp_path / "ds", bad_rep=False)
    ff = root / "ffpp"
    man = pd.read_parquet(ff / "manifest_raw.parquet")
    extra = man[man.method == "DF"].copy()
    extra["method"] = "F2F"
    extra["path"] = extra.path.str.replace("/DF/", "/F2F/")
    for p in extra.path:
        _wr(ff, p, _img(2))
    man = pd.concat([man, extra], ignore_index=True)
    man.to_parquet(ff / "manifest_raw.parquet")
    v1 = tmp_path / "v1"
    rows = []
    for r in man.itertuples():
        rel = r.path[:-4] + ".png"
        _wr(v1 / "ffpp", rel, cv2.resize(cv2.imread(str(ff / r.path)), (224, 224)))
        rows.append({"path": rel, "method": r.method, "video_id": r.video_id, "frame_idx": r.frame_idx})
    pd.DataFrame(rows).to_parquet(v1 / "ffpp/manifest_raw.parquet")
    out = tmp_path / "scan"
    sd.main(["--root", str(root), "--out", str(out), "--v1", str(v1), "--workers", "1"])
    g = json.loads((out / "gates.json").read_text(encoding="utf-8"))
    assert g["C6"]["pass"] is True and g["C6"]["value"]["n_sample"] == len(man)


def test_c1_counts_aug_without_real(tmp_path):
    root = _build(tmp_path / "ds", bad_rep=False)
    ff = root / "ffpp"
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    orphan = aug.iloc[[0]].assign(tid="999", video_id="999")
    pd.concat([aug, orphan], ignore_index=True).to_parquet(ff / "manifest_aug.parquet")
    out = tmp_path / "scan"
    sd.main(["--root", str(root), "--out", str(out), "--workers", "1"])
    g = json.loads((out / "gates.json").read_text(encoding="utf-8"))
    assert g["C1"]["pass"] is False and g["C1"]["value"]["aug_no_real"] == 1


def test_far_ring_scales_with_crop_width():
    """Mask m0e, paste lan ra ~19·s px; ở crop rộng 448 (s≈2) bán kính nới là 41 px (ở 224: 20 px)."""
    Wb = 448
    base = np.full((Wb, Wb, 3), 100, np.uint8)
    m = np.zeros((Wb, Wb), np.uint8)
    m[200:248, 200:248] = 255
    aug = base.copy()
    aug[165:283, 165:283] = 130  # lan 35 px quanh mask: trong bán kính nới
    assert sd.far_dilate(Wb) == 83 and sd.far_dilate(224) == 41
    d_in, d_far = sd.aug_diffs(aug, base, m)
    assert d_in == 30.0 and d_far == 0.0
    aug2 = base.copy()
    aug2[140:308, 140:308] = 130  # lan 60 px: ra ngoài vùng nới → phải lộ ở d_far
    assert sd.aug_diffs(aug2, base, m)[1] > 0


def test_old_manifest_seam_rows_ignored(tmp_path):
    g, out = _gates(tmp_path, bad_rep=False, old_seam=True)
    scanned = pd.read_parquet(out / "scan_aug.parquet")
    assert set(scanned.kind) == {"rep"} and g["C1"]["pass"] is True
    assert "raw_real_vs_rep_px" in g["C5"]["value"]["flag"]


def test_c6_parallel_matches_serial(tmp_path):
    root = _build(tmp_path / "ds", bad_rep=False)
    man = pd.read_parquet(root / "ffpp/manifest_raw.parquet")
    v1 = tmp_path / "v1"
    for r in man.itertuples():
        _wr(v1 / "ffpp", r.path[:-4] + ".png", cv2.resize(cv2.imread(str(root / "ffpp" / r.path)), (224, 224)))
    pd.DataFrame({"path": [p[:-4] + ".png" for p in man.path]}).to_parquet(v1 / "ffpp/manifest_raw.parquet")
    g1 = sd._c6(root / "ffpp", v1, man, 1)
    g2 = sd._c6(root / "ffpp", v1, man, 2)
    assert g1 == g2 and g1["pass"] is True


def test_c3_is_a_rate():
    """Sau smoke: rep r = 0.25 được giữ (đo thấy được trên nội dung) → C3 là tỉ lệ d_in < 2 dưới 1%."""
    aug = pd.DataFrame({"kind": ["rep"] * 200, "d_in": [1.0] + [20.0] * 199, "d_far": 0.0, "st": "ok"})
    basic = pd.DataFrame({"status": ["ok"], "wh_ok": [True], "group": ["raw_real"], "w_file": [10], "h_file": [10],
                          "bytes": [100]})
    man_aug = pd.DataFrame({"kind": ["rep"] * 200, "method": ["DF"] * 200})
    drops = pd.DataFrame(columns=["level", "reason"])
    g = sd.gates(basic, aug, man_aug, drops)
    assert g["C3"]["pass"] is True and g["C3"]["value"]["frac_d_lt_2"] == 0.005
    aug.loc[:5, "d_in"] = 1.0  # 3%: đạt (anh chấp nhận ~2,7% ở smoke 2, mức 5%)
    assert sd.gates(basic, aug, man_aug, drops)["C3"]["pass"] is True
    aug.loc[:10, "d_in"] = 1.0  # 5,5%: trượt
    assert sd.gates(basic, aug, man_aug, drops)["C3"]["pass"] is False


def test_video_drops_read_from_both_drop_files(tmp_path):
    """Bản 3 script ghi drops của rep ở drops_rep.parquet: C4 phải đếm được, không âm thầm báo 0."""
    _build(tmp_path / "ds", bad_rep=False)
    ff = tmp_path / "ds" / "ffpp"
    n0 = _gates_c4(ff.parent, tmp_path / "o0")
    pd.DataFrame([{"level": "video", "reason": "misaligned"}, {"level": "video", "reason": "size_mismatch"}]
                 ).to_parquet(ff / "drops_rep.parquet")
    n1 = _gates_c4(ff.parent, tmp_path / "o1")
    assert (n1["misaligned_video_drops"], n1["size_mismatch_video_drops"]) == (
        n0["misaligned_video_drops"] + 1, n0["size_mismatch_video_drops"] + 1)


def _gates_c4(root, out):
    sd.main(["--root", str(root), "--out", str(out), "--workers", "1"])
    return json.loads((out / "gates.json").read_text(encoding="utf-8"))["C4"]["value"]
