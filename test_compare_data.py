"""Test cho compare_data.py: hai cây giống nhau phải đạt; mỗi kiểu lệch phải bị bắt (video tổng hợp, model giả)."""
import json
import shutil

import cv2
import pandas as pd
import pytest

import celebdf
import compare_data as V
import ffpp_raw
import ffpp_rep
from _synth import FakeDet, FakeParser, synth_tree


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    s = synth_tree(tmp_path_factory.mktemp("cmp"))
    arg = ["--config", str(s.cfg), "--no-progress"]
    assert ffpp_raw.main(arg, det=FakeDet()) == 0
    assert ffpp_rep.main(arg, parser=FakeParser()) == 0
    assert celebdf.main(arg, det=FakeDet()) == 0
    return s.out


@pytest.fixture
def pair(base, tmp_path):
    shutil.copytree(base, tmp_path / "ref")
    return tmp_path / "ref", base


def run(ref, new, *parts):
    return V.main(["--ref", str(ref), "--new", str(new), "--parts", *parts, "--out", str(ref.parent / "rep")])


def edit(p, fn):
    d = pd.read_parquet(p)
    d = fn(d)
    d.to_parquet(p, index=False)


@pytest.mark.parametrize("part", ["raw", "rep"])
def test_identical(pair, part):
    assert run(*pair, part) == 0


def test_float32_eye_dist_is_not_a_difference(pair):
    edit(pair[0] / "ffpp/manifest_raw.parquet", lambda d: d.assign(eye_dist=d.eye_dist.astype("float32")))
    assert run(*pair, "raw") == 0


def test_box_missing_row_and_missing_file(pair, capsys):
    m = pair[0] / "ffpp/manifest_raw.parquet"
    edit(m, lambda d: d.assign(crop_x0=d.crop_x0 + (d.index == 5)))
    assert run(*pair, "raw") == 1
    assert "crop_x0" in capsys.readouterr().out
    shutil.copy(pair[1] / "ffpp/manifest_raw.parquet", m)
    edit(m, lambda d: d.iloc[1:])
    assert run(*pair, "raw") == 1
    shutil.copy(pair[1] / "ffpp/manifest_raw.parquet", m)
    (pair[0] / "ffpp" / pd.read_parquet(m).path[3]).unlink()
    assert run(*pair, "raw") == 1


def test_image_bytes_and_mask(pair):
    ff = pair[0] / "ffpp"
    a = pd.read_parquet(ff / "manifest_aug.parquet").iloc[0]
    im = cv2.imread(str(ff / a.mask_path), 0)
    im[0, 0] ^= 255
    cv2.imwrite(str(ff / a.mask_path), im)
    assert run(*pair, "rep") == 1
    out = pd.read_csv(pair[0].parent / "rep" / "lech_rep.csv")
    assert list(out.path) == [a.mask_path] and out.max_pixel_diff[0] == 255
    assert run(*pair, "raw") == 0


def test_params(pair):
    p = pair[0] / "ffpp/params.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["tau"] += 0.25
    p.write_text(json.dumps(d), encoding="utf-8")
    assert run(*pair, "rep") == 1


def test_celebdf_official_digest(pair, monkeypatch):
    """ref thiếu một video (bộ 495 cũ) vẫn đạt; nhưng bộ mới phải đúng tập frame của bộ 518 chính thức."""
    m = pair[0] / "celebdf/manifest.parquet"
    full = pd.read_parquet(m)
    edit(m, lambda d: d[d.video_id != d.video_id.iloc[0]])
    assert run(*pair, "celebdf") == 1  # dữ liệu tổng hợp không phải bộ 518
    monkeypatch.setattr(V, "CELEB_518", V.frame_digest(full))
    assert run(*pair, "celebdf") == 0
    edit(m, lambda d: d.assign(crop_x0=d.crop_x0 + 1))
    assert run(*pair, "celebdf") == 1


def test_same_root_rejected(base):
    with pytest.raises(SystemExit):
        run(base, base, "raw")
