import numpy as np
import pytest

from conftest import fake_reenc, make_cfg
from synth import FakeDetector, FakeParser
from compsynth_ff.extract import run_extract
from compsynth_ff.pairs import discover_targets
from compsynth_ff.qc import QCResult, fft_dct_features, run_qc, write_report
from compsynth_ff.render_eval import render_subset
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
    cfg = make_cfg(synth_root, tmp_path_factory.mktemp("qc"))
    run_extract(cfg, discover_targets(cfg), FakeDetector, FakeParser, reencoder=fake_reenc)
    run_select(cfg)
    render_subset(cfg, "val")
    return cfg


def test_qc_fast_e2e(rendered_cfg):
    import csv
    import re

    p = run_qc(rendered_cfg, fast=True)
    t = p.read_text(encoding="utf-8")
    for q in ("Q1", "Q4", "Q7", "Q8", "Q9"):
        assert f"| {q}" in t, q
    for q in ("Q2", "Q3", "Q5", "Q6"):
        assert f"| {q} " not in t, q
    assert len(re.findall(r"\| Q4", t)) == 2 and "fake gốc" in t
    rows = list(csv.DictReader((rendered_cfg.out_root / "qc/manual_check.csv").open(encoding="utf-8")))
    assert 0 < len(rows) <= 100 and all("/eval/val/" in r["path"].replace("\\", "/") or
                                        r["path"].startswith("eval/val/") for r in rows)
    assert {"path", "tid", "frame", "method", "region", "ok", "note"} <= set(rows[0])
    assert not (rendered_cfg.out_root / "eval/test").exists()  # QC không đọc/ghi test


def test_q9_threshold():
    import pandas as pd

    from compsynth_ff.qc import q9_result

    def sim(none_df):
        rows = []
        for m, frac in none_df.items():
            n_none = int(round(frac * 100))
            rows += [dict(method=m, none=i < n_none, k=0 if i < n_none else 2, m0_frac=0.05) for i in range(100)]
        return pd.DataFrame(rows)

    assert q9_result(sim({"DF": 0.10, "NT": 0.25})).passed is False
    assert q9_result(sim({"DF": 0.10, "NT": 0.20})).passed is True


def test_qc_reports_progress(rendered_cfg, capsys):
    run_qc(rendered_cfg, fast=True)
    err = capsys.readouterr().err
    assert "qc" in err and "4/4" in err
