"""Đầu ra của 3 script phải trùng từng byte với bản đã sinh dữ liệu chính (`golden.json`) trên cây tổng hợp có các ca khó.

Test này hỏng nghĩa là thuật toán đã đổi: dữ liệu sinh ra sẽ KHÔNG còn khớp dữ liệu chính. Không sinh lại golden để cho qua."""
import json

import pandas as pd
import pytest

import celebdf
import common as C
import ffpp_raw
import ffpp_rep
from _golden_tree import GOLDEN, GoldenDet, GoldenParser, build_tree, digests, env

want = json.loads(GOLDEN.read_text(encoding="utf-8"))
pytestmark = pytest.mark.skipif(want["env"] != env(), reason=f"golden sinh ở {want['env']}, máy này {env()}")


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    t = build_tree(tmp_path_factory.mktemp("golden"))
    args = ["--config", str(t.cfg), "--no-progress"]
    assert ffpp_raw.main(args, det=GoldenDet(C.FaceDet)) == 0
    assert ffpp_rep.main(args, parser=GoldenParser()) == 0
    assert celebdf.main(args, det=GoldenDet(C.FaceDet)) == 0
    return t.out


@pytest.fixture(scope="module")
def drops(out):
    a, b = (pd.read_parquet(out / "ffpp" / n) for n in ("drops.parquet", "drops_rep.parquet"))
    assert (a.kind == "").all() and (b.kind == "rep").all()
    return pd.concat([a, b], ignore_index=True)


def test_golden(out, drops):
    got = digests(out / "ffpp", out / "celebdf", drops)
    assert [k for k in want["digests"] if got[k] != want["digests"][k]] == []
    assert got.keys() == want["digests"].keys()


def test_tree_covers_hard_cases(out, drops):
    assert {"no_face", "second_face", "small_face", "yaw", "too_few_frames", "lag", "misaligned", "unreadable",
            "fake_short", "no_mask", "invisible"} <= set(drops.reason)
    aug = pd.read_parquet(out / "ffpp/manifest_aug.parquet")
    assert set("+".join(aug.regions).split("+")) == {"eyes", "nose", "mouth", "skin"}
    assert set(aug.r) == {0.25, 0.5, 0.75, 1.0} and aug.mask_tries.max() > 1
    assert pd.read_parquet(out / "celebdf/manifest.parquet").video_id.nunique() == 6
