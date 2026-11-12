import numpy as np
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.extract import run_extract
from compsynth_ff.pairs import discover_targets
from compsynth_ff.qc import QCResult, fft_dct_features, run_qc, write_report
import pandas as pd
from compsynth_ff.select_cells import run_select
from compsynth_ff.stats_utils import auc, bootstrap_ci


def test_bootstrap_ci_brackets_point():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(200)]
    s = y + rng.normal(0, 1, 400)
    g = np.tile(np.arange(40), 10)
    p, lo, hi = bootstrap_ci(auc, y, s, g, n=300)
    assert lo < p < hi and 0.7 < p < 0.85


def test_bootstrap_groups_resampled_whole():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    g = np.array([0, 1, 0, 1])
    p, lo, hi = bootstrap_ci(auc, y, s, g, n=50)
    assert p == lo == hi == 1.0


def test_features_shape():
    img = np.random.default_rng(0).integers(0, 255, (336, 336, 3), dtype=np.uint8)
    f = fft_dct_features(img)
    assert f.shape == (128,) and np.isfinite(f).all()


def test_report_marks_fail_and_pass(tmp_path):
    p = write_report([QCResult("Q3", 0.8, None, False, "AUC > 0.65"), QCResult("Q2", 20, None, True, "")], tmp_path)
    t = p.read_text(encoding="utf-8")
    assert "Q3" in t and "FAIL" in t and "PASS" in t


@pytest.fixture(scope="module")
def rendered_cfg(synth_root, tmp_path_factory):
    from compsynth_ff.aug_build import build_aug
    from compsynth_ff.raw_export import export_raw
    from compsynth_ff.realign import run_realign

    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("qc"))
    ts = discover_targets(cfg)
    run_extract(cfg, ts, FakeDetector, FakeParser, reencoder=fake_reenc)
    run_select(cfg)
    run_realign(cfg, ts, FakeDetector)
    export_raw(cfg, ts, FakeDetector)
    build_aug(cfg, ts, FakeParser)
    return cfg


def test_qc_items_and_no_test_read(rendered_cfg, monkeypatch):
    import csv

    import compsynth_ff.qc as Q

    subsets = []
    real_cls = Q.FFppRawCore

    class Spy(real_cls):
        def __init__(self, cfg, subset):
            subsets.append(subset)
            super().__init__(cfg, subset)

    monkeypatch.setattr(Q, "FFppRawCore", Spy)
    t = run_qc(rendered_cfg, fast=True).read_text(encoding="utf-8")
    for q in ("Q1", "Q4", "Q4b", "Q7", "Q8", "Q9"):
        assert f"| {q} " in t, q
    assert set(subsets) == {"train"}
    rows = list(csv.DictReader((rendered_cfg.out_root / "qc/manual_check.csv").open(encoding="utf-8")))
    kinds = [r["kind"] for r in rows]
    assert 0 < kinds.count("rep") <= 100 and 0 < kinds.count("seam") <= 100
    assert {"path", "kind", "tid", "frame", "method", "regions", "ok", "note"} <= set(rows[0])


def test_q9_from_manifest():
    from compsynth_ff.qc import q9_result

    rows = []
    for m, frac in (("DF", 0.10), ("NT", 0.25)):
        rows += [dict(kind="rep", method=m, skipped="no_mask" if i < frac * 100 else "") for i in range(100)]
    rows += [dict(kind="seam", method="DF", skipped="neighbor_geo" if i < 10 else "") for i in range(100)]
    man = pd.DataFrame(rows)
    assert q9_result(man).passed is False
    man.loc[(man.method == "NT") & (man.skipped != ""), "skipped"] = ""
    assert q9_result(man).passed is True


def test_probe_split_by_tid():
    from compsynth_ff.qc import split_tids

    tids = [f"{i:03d}" for i in range(50)]
    a, b = split_tids(tids, seed=1)
    assert not set(a) & set(b) and set(a) | set(b) == set(tids) and len(b) == 10


def test_qc_reports_progress(rendered_cfg, capsys):
    run_qc(rendered_cfg, fast=True)
    err = capsys.readouterr().err
    assert "qc" in err and "4/4" in err


def test_q4_empty_data_returns_result(monkeypatch):
    """Review 4: không có mẫu → QCResult 'thiếu dữ liệu', không crash ở np.stack."""
    from compsynth_ff import qc
    from compsynth_ff.config import Config

    class _Empty:
        items = []

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(qc, "FFppRawCore", _Empty)
    monkeypatch.setattr(qc, "AugCore", _Empty)
    res = qc.q4(Config(data_root=".", out_root=".", splits_dir="."), fast=True)
    assert [r.name for r in res] == ["Q4", "Q4b"]
    assert all(r.passed is None and "thiếu dữ liệu" in r.note for r in res)
