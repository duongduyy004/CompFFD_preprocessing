"""Sinh ffpp_aug/train (spec can_bang_duong_noi §3). Dữ liệu giả lập MINH HỌA."""
import dataclasses
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.aug_build import build_aug
from compsynth_ff.extract import run_extract, target_dir
from compsynth_ff.io_utils import read_png
from compsynth_ff.pairs import discover_targets
from compsynth_ff.realign import run_realign
from compsynth_ff.sampler import build_m0
from compsynth_ff.select_cells import load_select, run_select


def _psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


@pytest.fixture(scope="module")
def built(synth_root, tmp_path_factory):
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("ab"))
    ts = discover_targets(cfg)
    run_extract(cfg, ts, FakeDetector, FakeParser, reencoder=fake_reenc)
    run_select(cfg)
    run_realign(cfg, ts, FakeDetector)
    man = pd.read_parquet(build_aug(cfg, ts, FakeParser))
    return cfg, ts, man


def test_aug_counts_and_only_train(built):
    cfg, ts, man = built
    train = {t.tid for t in ts if t.subset == "train"}
    assert set(man.tid) <= train and len(man)
    for tid in set(man.tid):
        fr = pd.read_parquet(target_dir(cfg, tid) / "frames.parquet")
        keep = set(int(f) for f in fr[(fr.src == "real") & fr.keep].frame_idx)
        g = man[man.tid == tid]
        assert set(g.frame_idx) == keep
        assert (g.groupby(["frame_idx", "kind"]).size() == cfg.aug_k).all()
    assert set(man.kind) == {"rep", "seam"}
    ok = man[man.skipped == ""]
    assert len(ok[ok.kind == "rep"]) > 0 and len(ok[ok.kind == "seam"]) > 0
    for p in ok.path.head(20):
        assert (cfg.out_root / p).exists() and p.startswith("ffpp_aug/train/")


def test_rep_mask_and_pixels(built):
    cfg, _, man = built
    S = load_select(cfg)
    rows = man[(man.kind == "rep") & (man.skipped == "")]
    for r in rows.head(25).itertuples():
        d = target_dir(cfg, r.tid)
        pr = read_png(d / "parse" / f"{r.frame_idx:05d}_real.png", cv2.IMREAD_UNCHANGED)
        pf = read_png(d / "parse" / f"{r.frame_idx:05d}_{r.method}.png", cv2.IMREAD_UNCHANGED)
        de = read_png(d / "de" / f"{r.frame_idx:05d}_{r.method}.png", cv2.IMREAD_UNCHANGED)
        m0 = build_m0(pr, pf, de, tuple(r.regions.split("+")), S["tau"], S["c"], cfg)
        mask = read_png(cfg.out_root / r.mask_path, cv2.IMREAD_UNCHANGED) > 0
        assert not (mask & ~m0).any() and (r.eroded or (mask == m0).all())
        img = read_png(cfg.out_root / r.path, cv2.IMREAD_COLOR)
        real = read_png(d / "crops" / f"{r.frame_idx:05d}_real.png", cv2.IMREAD_COLOR)
        far = cv2.dilate(mask.astype(np.uint8), np.ones((161, 161), np.uint8)) == 0
        if far.sum() > 1000:
            assert _psnr(img[far], real[far]) > 30
        if r.r == 1.0:
            core = cv2.erode(mask.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
            if core.sum() > 200:
                fake = read_png(d / "crops" / f"{r.frame_idx:05d}_{r.method}.png", cv2.IMREAD_COLOR)
                assert _psnr(img[core], fake[core]) > 30


def test_seam_uses_neighbor_and_same_distribution(built):
    cfg, _, man = built
    ok = man[man.skipped == ""]
    seam = ok[ok.kind == "seam"]
    assert seam.delta.abs().between(5, 10).all()
    for r in seam.head(15).itertuples():
        d = target_dir(cfg, r.tid)
        img = read_png(cfg.out_root / r.path, cv2.IMREAD_COLOR)
        real = read_png(d / "crops" / f"{r.frame_idx:05d}_real.png", cv2.IMREAD_COLOR)
        mask = read_png(cfg.out_root / r.mask_path, cv2.IMREAD_UNCHANGED) > 0
        far = cv2.dilate(mask.astype(np.uint8), np.ones((161, 161), np.uint8)) == 0
        if far.sum() > 1000:
            assert _psnr(img[far], real[far]) > 30
    for col in ("r", "k_reg", "eroded"):
        tab = pd.crosstab(ok.kind, ok[col])
        if tab.shape[1] > 1:
            assert chi2_contingency(tab).pvalue > 0.01, col


def test_neighbor_out_of_range(built, tmp_path):
    cfg0, ts, _ = built
    out = tmp_path / "o"
    shutil.copytree(cfg0.out_root, out, ignore=shutil.ignore_patterns("ffpp_aug"))
    cfg = dataclasses.replace(cfg0, out_root=out, seam_delta=(50, 59))
    man = pd.read_parquet(build_aug(cfg, ts, FakeParser))
    seam = man[man.kind == "seam"]
    ok = seam[seam.skipped == ""]
    assert ((ok.frame_idx + ok.delta).between(0, 59)).all() and ok.delta.abs().between(50, 59).all()
    assert (seam.skipped == "no_neighbor").any() and seam.delta_flipped.any()


def test_realign_mismatch_skips_seam(built, tmp_path):
    cfg0, ts, _ = built
    out = tmp_path / "o"
    shutil.copytree(cfg0.out_root, out, ignore=shutil.ignore_patterns("ffpp_aug"))
    cfg = dataclasses.replace(cfg0, out_root=out)
    tid = sorted(t.tid for t in ts if t.subset == "train")[0]
    ap = target_dir(cfg, tid) / "align.parquet"
    al = pd.read_parquet(ap)
    f0 = int(al.frame_idx.min())
    al.loc[al.frame_idx == f0, ["ok", "reason"]] = [False, "realign_mismatch"]
    al.to_parquet(ap, index=False)
    man = pd.read_parquet(build_aug(cfg, ts, FakeParser))
    g = man[(man.tid == tid) & (man.frame_idx == f0)]
    assert (g[g.kind == "seam"].skipped == "realign_mismatch").all()
    assert (g[g.kind == "rep"].skipped == "").any()


def test_aug_deterministic_and_resume(built, tmp_path, monkeypatch):
    cfg0, ts, man0 = built
    out = tmp_path / "o"
    shutil.copytree(cfg0.out_root, out, ignore=shutil.ignore_patterns("ffpp_aug"))
    cfg = dataclasses.replace(cfg0, out_root=out)
    man1 = pd.read_parquet(build_aug(cfg, ts, FakeParser))
    a = man0[man0.skipped == ""].sort_values("path")
    b = man1[man1.skipped == ""].sort_values("path")
    assert list(a.path) == list(b.path)
    for p in a.path.head(10):
        assert (cfg0.out_root / p).read_bytes() == (cfg.out_root / p).read_bytes()

    class Boom:
        def parse(self, imgs):
            raise AssertionError("không được chạy lại")

    man2 = pd.read_parquet(build_aug(cfg, ts, Boom))
    assert len(man2) == len(man1)


def test_augcore_lists(built):
    from compsynth_ff.dataset import AugCore

    cfg, _, man = built
    ac = AugCore(cfg)
    ok = man[man.skipped == ""]
    r = ok[ok.kind == "rep"].iloc[0]
    assert sorted(ac.rep(r.tid, int(r.frame_idx))) == sorted(
        ok[(ok.kind == "rep") & (ok.tid == r.tid) & (ok.frame_idx == r.frame_idx)].path)
    assert sum(len(ac.seam(t, int(f))) for t, f in ok[["tid", "frame_idx"]].drop_duplicates().itertuples(index=False)) \
        == int((ok.kind == "seam").sum())
    img = ac.read(r.path)
    assert img.shape == (336, 336, 3) and img.dtype == np.uint8
    assert ac.meta(r.path)["method"] == r.method
    assert ac.rep("khong_co", 0) == []


def test_augcore_stale(built):
    from compsynth_ff.dataset import AugCore
    from compsynth_ff.select_cells import StaleArtifactError

    cfg, _, _ = built
    with pytest.raises(StaleArtifactError):
        AugCore(dataclasses.replace(cfg, blend_r=(1.0,)))


def test_augcore_train_only(built, tmp_path):
    from compsynth_ff.dataset import AugCore
    from compsynth_ff.guards import LeakageError

    cfg0, ts, man = built
    out = tmp_path / "o"
    shutil.copytree(cfg0.out_root, out)
    cfg = dataclasses.replace(cfg0, out_root=out)
    test_tid = sorted(t.tid for t in ts if t.subset == "test")[0]
    bad = man.iloc[:1].copy()
    bad["tid"] = test_tid
    pd.concat([man, bad]).to_parquet(out / "ffpp_aug/manifest.parquet", index=False)
    with pytest.raises(LeakageError):
        AugCore(cfg)


def _fresh(cfg0, tmp_path, **kw):
    out = tmp_path / "o"
    shutil.copytree(cfg0.out_root, out, ignore=shutil.ignore_patterns("ffpp_aug"))
    return dataclasses.replace(cfg0, out_root=out, **kw)


def test_seam_retries_other_delta(built, tmp_path, monkeypatch):
    """Final I2: neighbor_geo/neighbor_misaligned → thử δ khác (tối đa seam_tries) thay vì skip ngay."""
    import compsynth_ff.aug_build as A

    cfg0, ts, _ = built
    flip = np.random.default_rng(0)
    monkeypatch.setattr(A, "geo_iou", lambda a, b, r: 0.0 if flip.random() < 0.6 else 1.0)
    one = pd.read_parquet(build_aug(_fresh(cfg0, tmp_path / "a", seam_tries=1), ts, FakeParser))
    flip = np.random.default_rng(0)
    monkeypatch.setattr(A, "geo_iou", lambda a, b, r: 0.0 if flip.random() < 0.6 else 1.0)
    four = pd.read_parquet(build_aug(_fresh(cfg0, tmp_path / "b", seam_tries=4), ts, FakeParser))
    r1 = (one[one.kind == "seam"].skipped == "neighbor_geo").mean()
    r4 = (four[four.kind == "seam"].skipped == "neighbor_geo").mean()
    assert r4 < r1 and (four[(four.kind == "seam") & (four.skipped == "")].tries > 1).any()


def test_seam_records_measurements(built):
    """Final I3: manifest ghi de_bg, geo_min của bộ lọc seam và ref_de."""
    cfg, _, man = built
    s = man[(man.kind == "seam") & man.skipped.isin(["", "neighbor_geo", "neighbor_misaligned"])]
    assert len(s) and np.isfinite(s.de_bg).all() and np.isfinite(s[s.skipped != "neighbor_misaligned"].geo_min).all()
    assert (man.ref_de > 0).all() and man.ref_de.nunique() == 1


def test_build_aug_isolates_target_errors(built, tmp_path):
    """Final I5: lỗi ở một target → error.json, các target khác vẫn chạy."""
    from compsynth_ff.video import read_frames

    cfg0, ts, _ = built
    cfg = _fresh(cfg0, tmp_path)
    bad = sorted(t.tid for t in ts if t.subset == "train")[0]

    def reader(path, idx):
        if f"{bad}.mp4" in str(path).replace("\\", "/").split("/")[-1]:
            raise IOError("MINH HỌA: video hỏng")
        return read_frames(path, idx)

    man = pd.read_parquet(build_aug(cfg, ts, FakeParser, video_reader=reader))
    assert bad not in set(man.tid) and len(set(man.tid)) >= 1
    err = target_dir(cfg, bad) / "error_build-aug.json"
    assert err.exists() and "build-aug" in err.read_text(encoding="utf-8")


def test_ref_de_same_as_select(built):
    """Review 3: ref_de của build-aug = ref_bg_de dùng chung với select (chỉ val)."""
    from compsynth_ff.select_cells import load_frames, ref_bg_de

    cfg, _, man = built
    assert man.ref_de.iloc[0] == pytest.approx(ref_bg_de(load_frames(cfg), ("reenc",)))


def test_build_aug_refuses_without_val_reenc(built, tmp_path, monkeypatch):
    """Review 1–2: không có reenc val → báo lỗi, không lấy ngưỡng từ test, không để ref_de = NaN."""
    from compsynth_ff import aug_build
    from compsynth_ff.select_cells import SelectionError, load_frames

    cfg0, ts, _ = built
    cfg = _fresh(cfg0, tmp_path)

    def no_val_reenc(c):
        fr = load_frames(c)
        return fr[~((fr.subset == "val") & (fr.src == "reenc"))].reset_index(drop=True)

    monkeypatch.setattr(aug_build, "load_frames", no_val_reenc)
    with pytest.raises(SelectionError, match="val"):
        build_aug(cfg, ts, FakeParser)
