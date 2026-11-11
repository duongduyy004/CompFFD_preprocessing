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
