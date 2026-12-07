"""Test build_rep_blend.py trên data_root tổng hợp nhỏ (MINH HỌA, không phải dữ liệu thật). Chưa chạy trên FF++."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

import build_rep_blend as rb
import preprocess_ffpp as pp

METHODS = ("DF", "F2F", "NT")
HW = (96, 96)
R_CYCLE = (0.5, 0.75, 1.0, 1.0)


def _tex(seed, hw=HW, checker=False):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:hw[0], 0:hw[1]]
    base = np.stack([60 + xx * 0.8, 90 + yy * 0.5, 120 + 0 * xx], -1).astype(np.float32)
    if checker:
        base += (((xx // 4 + yy // 4) % 2) * 60 - 30)[..., None]
    return np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8)


def _box_mask(hw=HW, box=None):
    m = np.zeros(hw, np.uint8)
    y0, y1, x0, x1 = box or (hw[0] * 3 // 10, hw[0] * 7 // 10, hw[1] // 5, hw[1] * 11 // 20)  # lệch trái
    m[y0:y1, x0:x1] = 255
    return m


def make_root(tmp_path, n_rows=40, all_pass=False, tiny=(), border=(), pasted=True, shift=0):
    """n_rows dòng rep (4 frame/tid, method xoay vòng). `tiny`: chỉ số dòng mask quá nhỏ; `border`: mask chạm biên.
    pasted=True: ảnh rep = paste(real, fake, mask cứng) -> giả thiết nguồn fake đúng (cho --check)."""
    ff = tmp_path / "ffpp"
    raw, aug = [], []
    tids = sorted({f"{i // 4:03d}" for i in range(n_rows)})
    for t, tid in enumerate(tids):
        for m in ("real",) + METHODS:
            for f in range(4):
                rel = f"raw/train/{m}/{tid}/{f:05d}.jpg"
                img = _tex(t * 100 + f) if m == "real" else _tex(t * 100 + f + 50 + len(m), checker=True)
                pp.save_img(ff / rel, img, 95)
                raw.append({"path": rel, "split": "train", "label": int(m != "real"), "method": m, "tid": tid,
                            "video_id": tid if m == "real" else f"{tid}_9", "frame_idx": f, "w": HW[1], "h": HW[0],
                            "jpeg_q": 95})
    for i in range(n_rows):
        tid, f, m = f"{i // 4:03d}", i % 4, METHODS[i % 3]
        mask = _box_mask(box=(10, 20, 10, 20) if i in tiny else (30, 60, 0, 30) if i in border else None)
        rel = f"aug/train/rep/{m}/{tid}/{f:05d}.jpg"
        mrel = f"aug/train/masks/rep_{m}/{tid}/{f:05d}.png"
        real = pp.read_image(ff / f"raw/train/real/{tid}/{f:05d}.jpg") if hasattr(pp, "read_image") else None
        if real is None:
            real = cv2.imdecode(np.fromfile(str(ff / f"raw/train/real/{tid}/{f:05d}.jpg"), np.uint8), 1)
        fake = cv2.imdecode(np.fromfile(str(ff / f"raw/train/{m}/{tid}/{f:05d}.jpg"), np.uint8), 1)
        fake_used = np.roll(fake, shift, axis=1) if shift else fake  # nguồn thật của rep lệch `shift` px so với raw
        img = pp.paste(real, fake_used, (mask > 127).astype(np.float32)) if pasted else _tex(999 + i)
        pp.save_img(ff / rel, img, 95)
        pp.save_mask(ff / mrel, mask)
        aug.append({"path": rel, "mask_path": mrel, "kind": "rep", "label": 1, "tid": tid, "video_id": tid,
                    "frame_idx": f, "method": m, "r": 1.0 if all_pass else R_CYCLE[i % 4],
                    "mask_frac_final": 0.1 if all_pass else 0.02 * (1 + i % 5), "w": HW[1], "h": HW[0], "jpeg_q": 95})
    pd.DataFrame(raw).to_parquet(ff / "manifest_raw.parquet", index=False)
    pd.DataFrame(aug).to_parquet(ff / "manifest_aug.parquet", index=False)
    return tmp_path


def _kept(root):
    from ffd.data.augfilter import filter_aug

    return filter_aug(pd.read_parquet(Path(root) / "ffpp" / "manifest_aug.parquet"))[0]


def _spy_clone(monkeypatch):
    calls = []
    orig = cv2.seamlessClone

    def spy(src, dst, mask, p, flags):
        calls.append({"mask": mask.copy(), "p": p, "dst_shape": dst.shape})
        return orig(src, dst, mask, p, flags)

    monkeypatch.setattr(cv2, "seamlessClone", spy)
    return calls


def test_color_match_constant_channel_no_blowup():
    src = np.full((40, 40, 3), 120, np.uint8)
    dst = _tex(1, (40, 40))
    out = rb.color_match(src, dst, np.full((40, 40), 255, np.uint8))
    assert out.dtype == np.uint8 and out.shape == src.shape and np.isfinite(out).all()


def test_color_match_moves_stats_toward_dst():
    dst = _tex(2)
    src = np.clip(_tex(3).astype(np.int16) + 50, 0, 255).astype(np.uint8)  # sáng hơn
    mask = _box_mask()
    out = rb.color_match(src, dst, mask)
    reg = mask > 127
    d0 = abs(float(src[reg].mean()) - float(dst[reg].mean()))
    d1 = abs(float(out[reg].mean()) - float(dst[reg].mean()))
    assert d1 < d0 * 0.3


def test_blend_calls_color_match_once(monkeypatch):
    n = []
    orig = rb.color_match
    monkeypatch.setattr(rb, "color_match", lambda *a, **k: (n.append(1), orig(*a, **k))[1])
    for clone in (True, False):
        n.clear()
        rb.blend(_tex(1), _tex(2, checker=True), _box_mask() > 127, np.random.default_rng(0), use_clone=clone)
        assert len(n) == 1


def test_blend_clone_center_uses_boundingrect(monkeypatch):
    calls = _spy_clone(monkeypatch)
    real, fake, m = _tex(1), _tex(2, checker=True), _box_mask()
    out, soft = rb.blend(real, fake, m > 127, np.random.default_rng(0), use_clone=True)
    x, y, w, h = cv2.boundingRect(m)
    assert len(calls) == 1 and calls[0]["p"] == (x + w // 2, y + h // 2)
    hp = lambda a: np.abs(cv2.Laplacian(a.astype(np.float32), cv2.CV_32F))[y + 4:y + h - 4, x + 4:x + w - 4].mean()  # noqa: E731
    assert hp(out) > 1.5 * hp(real)  # texture (tần số cao) của fake nằm đúng chỗ mask
    assert np.array_equal(out[:5], real[:5]) and out.shape == real.shape and soft.shape == HW


def test_blend_clone_never_receives_soft_mask(monkeypatch):
    calls = _spy_clone(monkeypatch)
    rb.blend(_tex(1), _tex(2, checker=True), _box_mask() > 127, np.random.default_rng(1), use_clone=True)
    mk = calls[0]["mask"]
    assert mk.dtype == np.uint8 and set(np.unique(mk)) <= {0, 255}


def test_blend_margin_under_2px_falls_back(monkeypatch):
    calls = _spy_clone(monkeypatch)
    real, fake = _tex(1), _tex(2, checker=True)
    for box in ((30, 60, 1, 30), (1, 30, 30, 60), (30, 60, 60, 95), (60, 95, 30, 60)):
        out, _ = rb.blend(real, fake, _box_mask(box=box) > 127, np.random.default_rng(0), use_clone=True)
        alpha, _ = rb.blend(real, fake, _box_mask(box=box) > 127, np.random.default_rng(0), use_clone=False)
        assert np.array_equal(out, alpha)
    assert calls == []
    rb.blend(real, fake, _box_mask(box=(30, 60, 2, 30)) > 127, np.random.default_rng(0), use_clone=True)
    assert len(calls) == 1  # đúng 2 px thì vẫn clone


def test_blend_border_mask_falls_back(monkeypatch):
    full = np.ones(HW, bool)
    out, soft = rb.blend(_tex(1), _tex(2), full, np.random.default_rng(0), use_clone=True)  # không ném lỗi
    assert out.shape == (*HW, 3) and soft.max() <= 1.0

    def boom(*a, **k):
        raise cv2.error("giả lập")

    monkeypatch.setattr(cv2, "seamlessClone", boom)
    out2, _ = rb.blend(_tex(1), _tex(2), _box_mask() > 127, np.random.default_rng(0), use_clone=True)
    alpha, _ = rb.blend(_tex(1), _tex(2), _box_mask() > 127, np.random.default_rng(0), use_clone=False)
    assert np.array_equal(out2, alpha)


def test_blend_empty_mask_returns_real():
    real = _tex(1)
    out, soft = rb.blend(real, _tex(2), np.zeros(HW, bool), np.random.default_rng(0), use_clone=True)
    assert np.array_equal(out, real) and soft.shape == HW and soft.max() == 0.0


def test_blend_soft_mask_range_and_sigma():
    sig = {s: np.random.default_rng(s).uniform(3, 9) for s in range(40)}  # σ là lần bốc đầu tiên của rng
    lo, hi = min(sig, key=sig.get), max(sig, key=sig.get)
    widths = {}
    for s in (lo, hi):
        _, soft = rb.blend(_tex(1), _tex(2), _box_mask() > 127, np.random.default_rng(s), use_clone=False)
        assert soft.min() >= 0.0 and soft.max() <= 1.0
        widths[s] = int(((soft > 0.05) & (soft < 0.95)).sum())
    assert sig[hi] > sig[lo] + 2 and widths[hi] > widths[lo]


def test_build_uses_only_filtered_rep_rows(tmp_path):
    root = make_root(tmp_path, n_rows=40)
    kept = _kept(root)
    assert 0 < len(kept) < 40
    rep = rb.build(root, write=True)
    man = pd.read_parquet(root / "ffpp" / "manifest_aug_blend.parquet")
    key = lambda d: set(zip(d.tid, d.frame_idx, d.method))  # noqa: E731
    assert key(man) <= key(kept) and len(man) == rep["n_rep_after_blend_drop"] == len(kept)
    assert (man.r >= 0.75).all()


def test_build_write_emits_report_json(tmp_path):
    root = make_root(tmp_path, n_rows=40, tiny=(0, 1))
    rep = rb.build(root, write=True)
    js = json.loads((root / "ffpp" / "rep_blend_report.json").read_text(encoding="utf-8"))
    for k in ("n_rep_before_filter", "tau_m", "n_rep", "n_rep_before_blend_drop", "n_rep_after_blend_drop", "drops"):
        assert k in js
    assert js["n_rep_before_filter"] == 40 and js["n_rep"] == js["n_rep_before_blend_drop"] == len(_kept(root))
    assert js["n_rep_after_blend_drop"] == js["n_rep_before_blend_drop"] - sum(js["drops"].values())
    assert js == rep or {k: js[k] for k in js} == json.loads(json.dumps(rep))


def test_build_dryrun_writes_nothing(tmp_path):
    root = make_root(tmp_path, n_rows=40, tiny=(0,))
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    rep = rb.build(root, write=False)
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == before
    assert rep["n_rep"] == len(_kept(root)) and "drops" in rep


def test_build_write_ratios(tmp_path, monkeypatch):
    root = make_root(tmp_path, n_rows=240, all_pass=True, tiny=(3, 77, 150), border=(5, 6, 7))
    calls = _spy_clone(monkeypatch)
    rb.build(root, write=True)
    man = pd.read_parquet(root / "ffpp" / "manifest_aug_blend.parquet")
    dr = pd.read_parquet(root / "ffpp" / "drops_blend.parquet")
    assert len(man) == 237 and len(dr) == 3 and set(dr.reason) == {"small_area"}
    assert {"soft", "weight", "target"} <= set(man.columns)
    assert abs(man.soft.mean() - 0.2) < 0.08 and abs(len(calls) / 237 - 0.5) < 0.12  # border -> không gọi clone
    s = man[man.soft]
    assert (s.weight == 0.5).all() and (s.target == 0.85).all()
    n = man[~man.soft]
    assert (n.weight == 1.0).all() and (n.target == 0.9).all()
    for p in list(man.path[:3]) + list(man.mask_path[:3]):
        assert (root / "ffpp" / p).exists() and "aug_blend" in p
    mk = cv2.imdecode(np.fromfile(str(root / "ffpp" / man.mask_path.iloc[0]), np.uint8), cv2.IMREAD_UNCHANGED)
    assert mk.dtype == np.uint8 and mk.shape == HW and 0 < mk.max() <= 255 and len(np.unique(mk)) > 2  # mask mềm


def test_build_deterministic(tmp_path):
    root = make_root(tmp_path, n_rows=24, all_pass=True)
    rb.build(root, write=True, seed=3)
    a = pd.read_parquet(root / "ffpp" / "manifest_aug_blend.parquet")
    img_a = (root / "ffpp" / a.path.iloc[0]).read_bytes()
    rb.build(root, write=True, seed=3)
    b = pd.read_parquet(root / "ffpp" / "manifest_aug_blend.parquet")
    assert a.equals(b) and (root / "ffpp" / b.path.iloc[0]).read_bytes() == img_a
    rb.build(root, write=True, seed=4)
    assert not a.soft.equals(pd.read_parquet(root / "ffpp" / "manifest_aug_blend.parquet").soft)


def test_check_flag_detects_wrong_source(tmp_path):
    ok = make_root(tmp_path / "ok", n_rows=16, all_pass=True)
    assert rb.check_source(ok)["mean_abs_diff"] < 3
    bad = make_root(tmp_path / "bad", n_rows=16, all_pass=True, pasted=False)
    with pytest.raises(SystemExit):
        rb.check_source(bad)


# ---- sau review cuối ----
def test_check_catches_shifted_source_that_whole_image_mean_misses(tmp_path):
    root = make_root(tmp_path, n_rows=16, all_pass=True, shift=1)
    ff = root / "ffpp"
    kept = _kept(root)
    whole = []
    for r in kept.itertuples():  # chứng minh số đo cũ (TB cả ảnh) sẽ lọt
        real = cv2.imdecode(np.fromfile(str(ff / f"raw/train/real/{r.tid}/{r.frame_idx:05d}.jpg"), np.uint8), 1)
        fake = cv2.imdecode(np.fromfile(str(ff / f"raw/train/{r.method}/{r.tid}/{r.frame_idx:05d}.jpg"), np.uint8), 1)
        m = (cv2.imdecode(np.fromfile(str(ff / r.mask_path), np.uint8), 0) > 127).astype(np.float32)
        rep = cv2.imdecode(np.fromfile(str(ff / r.path), np.uint8), 1)
        whole.append(np.abs(pp.paste(real, fake, m).astype(float) - rep).mean())
    assert np.mean(whole) < 3.0
    with pytest.raises(SystemExit):
        rb.check_source(root)


def test_check_rejects_shape_mismatch_instead_of_resizing(tmp_path):
    root = make_root(tmp_path, n_rows=8, all_pass=True)
    ff = root / "ffpp"
    r = _kept(root).iloc[0]
    pp.save_img(ff / f"raw/train/{r.method}/{r.tid}/{r.frame_idx:05d}.jpg", _tex(5, (80, 80)), 95)  # fake khác kích thước
    with pytest.raises(SystemExit, match="kích thước"):
        rb.check_source(root, n=100)


def test_write_runs_check_first(tmp_path):
    root = make_root(tmp_path, n_rows=16, all_pass=True, pasted=False)
    with pytest.raises(SystemExit):
        rb.main([str(root), "--write"])
    assert not (root / "ffpp" / "manifest_aug_blend.parquet").exists()
    assert rb.main([str(root), "--write", "--no-check"]) == 0  # lối thoát tường minh khi biết nguồn lệch


def test_report_records_manifest_aug_sha256(tmp_path):
    import hashlib

    root = make_root(tmp_path, n_rows=16, all_pass=True)
    rep = rb.build(root, write=True)
    want = hashlib.sha256((root / "ffpp" / "manifest_aug.parquet").read_bytes()).hexdigest()
    assert rep["manifest_aug_sha256"] == want
    assert json.loads((root / "ffpp" / "rep_blend_report.json").read_text(encoding="utf-8"))["manifest_aug_sha256"] == want


# ---- sau review ----
def test_blend_mask_shape_mismatch_raises_clear_error():
    with pytest.raises(ValueError, match="mask"):
        rb.blend(_tex(1), _tex(2), np.ones((50, 50), bool), np.random.default_rng(0), use_clone=False)


def test_dryrun_counts_all_missing_sources_and_write_raises_after(tmp_path):
    root = make_root(tmp_path, n_rows=40, all_pass=True)
    ff = root / "ffpp"
    raw = pd.read_parquet(ff / "manifest_raw.parquet")
    gone = raw[(raw.method == "DF") & (raw.frame_idx == 0)]  # xóa mọi nguồn fake DF frame 0
    pd.read_parquet(ff / "manifest_raw.parquet").drop(gone.index).to_parquet(ff / "manifest_raw.parquet", index=False)
    rep = rb.build(root, write=False)
    want = int(((_kept(root).method == "DF") & (_kept(root).frame_idx == 0)).sum())
    assert want > 1 and rep["missing_sources"] == want and 1 <= len(rep["missing_examples"]) <= 5
    with pytest.raises(ValueError, match=str(want)):
        rb.build(root, write=True)
    assert not (ff / "manifest_aug_blend.parquet").exists()


def test_blend_images_saved_lossless_png_not_recompressed(tmp_path):
    root = make_root(tmp_path, n_rows=16, all_pass=True)
    rb.build(root, write=True)
    man = pd.read_parquet(root / "ffpp" / "manifest_aug_blend.parquet")
    assert man.path.str.endswith(".png").all()
    head = (root / "ffpp" / man.path.iloc[0]).read_bytes()[:8]
    assert head == b"\x89PNG\r\n\x1a\n"  # PNG, không phải JPEG: ảnh nguồn đã nén một lần, không nén lần hai


def _make_soft_root(tmp_path, shift=0):
    """Dữ liệu tổng hợp sinh rep bằng `pp.soft_mask` (như `preprocess_ffpp.py` thật) với `m0e` lốm đốm và `r=0.75/1.0`."""
    ff = tmp_path / "ffpp"
    cfg = pp.Config(data_root=tmp_path, out_root=tmp_path, splits_dir=tmp_path)
    raw, aug = [], []
    eye_dist = 66.07
    s = 1.0
    for f in range(4):
        for m in ("real", "DF"):
            rel = f"raw/train/{m}/000/{f:05d}.jpg"
            img = _tex(10 + f) if m == "real" else _tex(50 + f, checker=True)
            pp.save_img(ff / rel, img, 95)
            raw.append({"path": rel, "split": "train", "label": int(m != "real"), "method": m, "tid": "000",
                        "video_id": "000" if m == "real" else "000_9", "frame_idx": f, "w": HW[1], "h": HW[0],
                        "jpeg_q": 95, "eye_dist": eye_dist})
    for f in range(4):
        real = cv2.imdecode(np.fromfile(str(ff / f"raw/train/real/000/{f:05d}.jpg"), np.uint8), 1)
        fake = cv2.imdecode(np.fromfile(str(ff / f"raw/train/DF/000/{f:05d}.jpg"), np.uint8), 1)
        fake_used = np.roll(fake, shift, axis=1) if shift else fake
        union = _box_mask(box=(20, 76, 18, 78)) > 127
        rng_m = np.random.default_rng(100 + f)
        m0e = union & (rng_m.random(HW) > 0.25)  # m0e lốm đốm như union & dm
        M, p = pp.soft_mask(m0e, union, np.random.default_rng(200 + f), cfg, s)
        # Ép r về {0.75, 1.0} để chắc chắn qua filter_aug
        r = 0.75 if f % 2 == 0 else 1.0
        M = M * (r / max(p["r"], 1e-6))
        rel = f"aug/train/rep/DF/000/{f:05d}.jpg"
        mrel = f"aug/train/masks/rep_DF/000/{f:05d}.png"
        pp.save_img(ff / rel, pp.paste(real, fake_used, M), 95)
        pp.save_mask(ff / mrel, m0e.astype(np.uint8) * 255)
        aug.append({"path": rel, "mask_path": mrel, "kind": "rep", "label": 1, "tid": "000", "video_id": "000",
                    "frame_idx": f, "method": "DF", "r": r, "blur1_k": p["blur1_k"], "blur2_k": p["blur2_k"],
                    "blur2_sigma": p["blur2_sigma"], "mask_frac_final": float(np.mean(M > 0.5 * r)),
                    "w": HW[1], "h": HW[0], "jpeg_q": 95})
    pd.DataFrame(raw).to_parquet(ff / "manifest_raw.parquet", index=False)
    pd.DataFrame(aug).to_parquet(ff / "manifest_aug.parquet", index=False)
    return tmp_path


def test_check_reconstructs_soft_mask_passes_exact_and_catches_shift(tmp_path):
    ok = _make_soft_root(tmp_path / "ok", shift=0)
    res = rb.check_source(ok)
    assert res["mean_abs_diff"] < 1.5 and res["region_diff"] < 0.25 * res["region_control"]
    shifted = _make_soft_root(tmp_path / "shifted", shift=2)
    with pytest.raises(SystemExit):
        rb.check_source(shifted)
