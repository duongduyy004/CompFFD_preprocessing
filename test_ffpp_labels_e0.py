"""Test `ffpp_labels_e0.py`: dựng lại mask đúng như lúc dán, căn fake, chỉ thêm file."""
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import common as C
import ffpp_labels_e0 as L
import ffpp_raw
import ffpp_rep
import ffpp_rep_eval as E
import rep_core as R
from _synth import FakeDet, FakeParser, parse_map, synth_tree, tmp_cfg


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    s = synth_tree(tmp_path_factory.mktemp("e0"))
    args = ["--config", str(s.cfg), "--no-progress"]
    assert ffpp_raw.main(args, det=FakeDet()) == 0
    assert ffpp_rep.main(args, parser=FakeParser()) == 0
    assert E.main(args, parser=FakeParser()) == 0
    return s


@pytest.fixture
def synth(base, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(base.out, out)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(base.cfg.read_text(encoding="utf-8").replace(base.out.as_posix(), out.as_posix()), encoding="utf-8")
    return SimpleNamespace(cfg=cfg, out=out)


def go(s, *extra):
    return L.main(["--config", str(s.cfg), "--no-progress", *extra], parser=FakeParser())


def snap(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("seed", range(12))
def test_rebuild_mask_equals_soft_mask(seed):
    cfg, rng = tmp_cfg(), np.random.default_rng(seed)
    union = np.zeros((150, 130), bool)
    union[30:60, 20:110] = union[90:110, 45:85] = True
    m0 = union & (rng.random(union.shape) < 0.7)
    m0[5:8, 5:8] = True  # mảng nhiễu ngoài vùng
    s = float(rng.uniform(0.6, 2.0))
    M, p = R.soft_mask(m0, union, np.random.default_rng(seed), cfg, s)
    assert M.any()
    assert np.array_equal(L.rebuild_mask(m0, union, s, p["r"], p["blur1_k"], p["blur2_k"], p["blur2_sigma"]), M)


def test_labels_thresholds():
    assert [L.to_label(v) for v in (0.0, L.NEG_MAX, 0.1, L.POS_MIN, 1.0, float("nan"))] == [0, 0, -1, 1, 1, -1]
    lab = np.zeros((10, 10), np.uint8)
    lab[:5], lab[5:] = R.REGION_ID["nose"], R.REGION_ID["mouth"]
    hit = np.zeros((10, 10), bool)
    hit[:5, :3] = True
    fr = L.region_fracs(lab, hit)
    assert fr["nose"] == pytest.approx(0.3) and fr["mouth"] == 0 and np.isnan(fr["eyes"])
    valid = np.ones((10, 10), bool)
    valid[5:, :2] = False  # mất 20% vùng mouth
    fr = L.region_fracs(lab, hit, valid)
    assert np.isnan(fr["mouth"]) and fr["nose"] == pytest.approx(0.3)


def _meta(x0, y0, x1, y1, w=720, h=480):
    return SimpleNamespace(tid="100", frame_idx=0, method="NT", path="p", src_w=w, src_h=h, crop_x0=x0, crop_y0=y0,
                           crop_x1=x1, crop_y1=y1, eye_dist=32.0)


def test_fake_row_aligns_shifted_and_cropped_source():
    """Fake hẹp hơn 16 px và hộp crop lệch: mask phải nằm đúng chỗ trên khung crop của fake."""
    rng = np.random.default_rng(0)
    cfg = tmp_cfg()
    frame = np.clip(rng.normal(120, 4, (480, 720, 3)), 0, 255).astype(np.uint8)
    pmap = np.zeros((480, 720), np.uint8)
    pmap[100:228, 200:328] = parse_map()
    ff = frame.copy()
    ff[100 + 82:100 + 94, 200 + 50:200 + 78] = 250  # sửa miệng
    ff, pf = ff[:, 8:-8], pmap[:, 8:-8]
    rr, fk = _meta(200, 100, 328, 228), _meta(203 - 8, 98, 331 - 8, 226, w=704)
    thr = {"tau": 4.25, "misaligned_thr": 2.7}
    cut = lambda im, m: im[m.crop_y0:m.crop_y1, m.crop_x0:m.crop_x1]  # noqa: E731
    d, m = L.fake_row(fk, rr, cut(frame, rr), cut(ff, fk), cut(pmap, rr), cut(pf, fk), cfg, thr)
    assert d["status"] == "ok" and d["bg_de"] < 0.01 and d["vis_mouth"] == 1 and d["vis_eyes"] == d["vis_nose"] == 0
    ys, xs = np.nonzero(m == 255)
    assert abs(ys.min() - (100 + 82 - 98)) <= 2 and abs(xs.min() - (250 - 203)) <= 2
    assert (m[-1] == 0).any() and (m[:, -1] == L.UNKNOWN).all() and (m[0] == L.UNKNOWN).all()
    d, m = L.fake_row(fk, rr, cut(frame, rr), 255 - cut(ff, fk), cut(pmap, rr), cut(pf, fk), cfg, thr)
    assert d["status"] == "misaligned" and m is None and d["vis_mouth"] == -1
    assert L.fake_row(_meta(0, 0, 9, 9, h=360), rr, cut(frame, rr), cut(ff, fk), cut(pmap, rr), cut(pf, fk), cfg,
                      thr)[0]["status"] == "size_mismatch"


def test_end_to_end_only_adds_files(synth):
    before = snap(synth.out)
    assert go(synth) == 0
    after = snap(synth.out)
    assert {k: after.get(k) for k in before} == before
    assert all(k.startswith("ffpp/e0/") for k in set(after) - set(before))
    ff = synth.out / "ffpp"
    for sp in ("train", "val", "test"):
        man = pd.read_parquet(ff / L.aug_name(sp))
        d = pd.read_parquet(ff / f"e0/labels_rep_{sp}.parquet")
        assert list(d.columns) == L.REP_COLS and len(d) == len(man)
        assert not d.duplicated(L.KEY).any() and (d.resid_out <= L.RESID_MAX).all()
        # fake tổng hợp chỉ sửa miệng; vài mask bị erode còn rất nhỏ nên không đòi 100%
        assert (d.lab_mouth == 1).mean() > 0.9 and (d.lab_eyes == 0).all() and (d.vis_mouth == 1).mean() > 0.9
    t = pd.read_parquet(ff / "e0/labels_fake_train.parquet")
    raw = pd.read_parquet(ff / "manifest_raw.parquet")
    assert len(t) and set(t.path) <= set(raw[(raw.split == "train") & (raw.label == 1)].path)
    assert t.mask_path.str.startswith("e0/masks_fake/train/").all() and not (ff / "e0/labels_rep_train_fake.parquet").exists()
    f = pd.read_parquet(ff / "e0/labels_fake_val.parquet")
    assert list(f.columns) == L.FAKE_COLS and (f.status == "ok").all() and (f.vis_mouth == 1).all()
    assert all((ff / p).exists() for p in f.mask_path)
    assert go(synth) == 0 and snap(synth.out).keys() == after.keys()  # chạy lại: không đổi


def test_limit_then_full_and_missing_inputs(synth):
    ff = synth.out / "ffpp"
    assert go(synth, "--splits", "val", "--limit", "1") == 0
    assert pd.read_parquet(ff / "e0/labels_rep_val.parquet").tid.nunique() == 1
    assert "CHẠY THỬ" in (ff / "e0/summary_val.md").read_text(encoding="utf-8")
    assert go(synth, "--splits", "val") == 0
    assert pd.read_parquet(ff / "e0/labels_rep_val.parquet").tid.nunique() > 1
    (ff / "manifest_aug_test.parquet").unlink()
    keep = snap(synth.out)
    assert go(synth, "--splits", "val", "test") == 2 and snap(synth.out) == keep


def test_train_fake_is_independent_of_train_rep(synth):
    """Thêm nhãn fake train sau khi đã có nhãn rep (kể cả do bản code cũ sinh): không đụng gì cái đã có, và ngược lại."""
    ff = synth.out / "ffpp"
    assert go(synth, "--splits", "train") == 0
    run = ff / "e0/_state/train/run.json"
    run.write_text(run.read_text(encoding="utf-8").replace('"code_sha256": "', '"code_sha256": "cu'), encoding="utf-8")
    before = snap(synth.out)
    assert go(synth, "--splits", "train_fake", "--frames-per-tid", "2") == 0
    after = snap(synth.out)
    assert {k: after.get(k) for k in before} == before and len(after) > len(before)
    assert pd.read_parquet(ff / "e0/labels_fake_train.parquet").groupby(["tid", "method"]).size().max() == 2
    keep = {k: v for k, v in after.items() if "fake" in k}
    assert go(synth, "--splits", "train") == 2 and go(synth, "--splits", "train", "--fresh") == 0
    now = snap(synth.out)
    assert {k: now.get(k) for k in keep} == keep


def test_wrong_rep_image_is_gate(synth):
    ff = synth.out / "ffpp"
    for p in pd.read_parquet(ff / "manifest_aug_val.parquet").path:
        im = E._read(ff / p)
        C.save_img(ff / p, 255 - im, 95)
    assert go(synth, "--splits", "val") == 2
    assert not (ff / "e0/labels_rep_val.parquet").exists()


def test_all4_f1():
    f, n = L.all4_f1(np.array([[1, 0, 0, 0], [1, 1, 1, 1], [1, -1, -1, 0], [0, 0, 0, -1]]))
    assert n == 3 and f == pytest.approx((2 / 5 + 1 + 2 / 3) / 3)
