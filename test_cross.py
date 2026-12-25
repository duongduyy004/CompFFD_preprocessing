"""Test dfd.py, uadfv.py, wilddeepfake.py bằng video tổng hợp và detector giả (MINH HỌA, không phải dữ liệu thật)."""
import io
import json
import tarfile
import zipfile

import cv2
import numpy as np
import pandas as pd
import pytest

import common as C
import cross_common as X
import dfd
import uadfv
import wilddeepfake as wdf
from _synth import FakeDet, fd, touch, write_flat_mp4

MODS = {"DFD": dfd, "UADFV": uadfv, "WildDeepfake": wdf}


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(f"data_root: 'x'\nout_root: '{(tmp_path / 'main').as_posix()}'\nsplits_dir: 'x'\ndevice: cpu\n"
                 "n_candidates: 16\nn_keep: 8\n", encoding="utf-8")
    return p


def vid(p, fake=False):
    return write_flat_mp4(p, 20, 120, fake)


def write_tar(p, seqs, mode="w"):
    """Tar chuỗi ảnh PNG: thư mục -> số ảnh; ảnh frame i có giá trị xám i."""
    p.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(p, mode) as t:
        for d, n in seqs.items():
            for i in reversed(range(n)):
                b = cv2.imencode(".png", np.full((50, 40, 3), i, np.uint8))[1].tobytes()
                ti = tarfile.TarInfo(f"./{d}/{i}.png")
                ti.size = len(b)
                t.addfile(ti, io.BytesIO(b))


def make(name, root):
    if name == "DFD":  # đúng bố cục của DFD.zip, kể cả file tạm
        vid(root / "DFD_original sequences/01__exit_phone_room.mp4")
        vid(root / "DFD_original sequences/02__walking.mp4")
        (root / "DFD_original sequences/tmp51ews_lu").write_bytes(b"x")
        vid(root / "DFD_manipulated_sequences/DFD_manipulated_sequences/01_02__exit_phone_room__ABCDEFGH.mp4", True)
    elif name == "UADFV":
        vid(root / "UADFV/real/0000.mp4")
        vid(root / "UADFV/real/0001.mp4")
        vid(root / "UADFV/fake/0000_fake.mp4", True)
    else:
        write_tar(root / "real_test/0.tar.gz", {"0/real/7": 40, "0/real/8": 3})
        write_tar(root / "fake_test/0.tar.gz", {"0/fake/7": 10}, mode="w:gz")
    return root


def go(cfg, name, src, out, *extra, det=None):
    return MODS[name].main(["--config", str(cfg), "--no-progress", "--src", str(src), "--out", str(out), *extra],
                           det=det or FakeDet())


@pytest.mark.parametrize("name,clusters", [("DFD", {"01", "02"}), ("UADFV", {"0000", "0001"})])
def test_e2e(cfg, tmp_path, name, clusters):
    src, out = make(name, tmp_path / "s"), tmp_path / name
    assert go(cfg, name, src, out) == 2 and not out.exists()  # số video khác bộ chuẩn
    assert go(cfg, name, src, out, "--allow-count", "--zip") == 0
    man = pd.read_parquet(out / "manifest.parquet")
    assert list(man.columns) == X.COLS and set(man.cluster) == clusters and len(man) == 24
    v = man.drop_duplicates("video_id")
    assert ((v.label == 0).sum(), (v.label == 1).sum()) == (2, 1)
    assert all((out / p).is_file() for p in man.path)
    info = json.loads((out / "_state/complete.json").read_text(encoding="utf-8"))
    assert info["dataset"] == name and info["limit"] is None and info["errors"] == []
    with zipfile.ZipFile(out / f"{name}.zip") as fh:
        assert set(fh.namelist()) == {f"{name}/{p}" for p in [*man.path, "manifest.parquet", "drops.parquet", "summary.md",
                                                             "_state/complete.json"]}
    before = (out / "manifest.parquet").read_bytes()
    assert go(cfg, name, src, out, "--allow-count") == 0 and (out / "manifest.parquet").read_bytes() == before
    assert go(cfg, name, make(name, tmp_path / "s2"), out, "--allow-count") == 2  # đổi nguồn: không trộn kết quả


def test_crop_same_as_celebdf(cfg, tmp_path):
    """Cùng video, cùng detector: ảnh crop trùng từng byte với celebdf.py."""
    import celebdf
    src = make("UADFV", tmp_path / "s")
    assert go(cfg, "UADFV", src, tmp_path / "o", "--allow-count") == 0
    ce = tmp_path / "celeb"
    vid(ce / "Celeb-real/a.mp4")
    vid(ce / "Celeb-synthesis/b.mp4", True)
    (ce / "List_of_testing_videos.txt").write_text("1 Celeb-real/a.mp4\n0 Celeb-synthesis/b.mp4\n", encoding="utf-8")
    with open(cfg, "a", encoding="utf-8") as fh:
        fh.write(f"celebdf_root: '{ce.as_posix()}'\n")
    assert celebdf.main(["--config", str(cfg), "--no-progress"], det=FakeDet()) == 0
    for a, b in (("real/UADFV-real__0000", "real/Celeb-real__a"), ("fake/UADFV-fake__0000_fake", "fake/Celeb-synthesis__b")):
        a, b = sorted((tmp_path / "o/test" / a).glob("*.jpg")), sorted((tmp_path / "main/celebdf/test" / b).glob("*.jpg"))
        assert len(a) == len(b) == 8 and [p.read_bytes() for p in a] == [p.read_bytes() for p in b]


def test_largest_face_and_no_face(cfg, tmp_path):
    class TwoFaces:
        def detect_batch(self, imgs):
            return [[fd(30, 30, 0, 0), fd(90, 90, 20, 20)] for _ in imgs]
    src, out = make("DFD", tmp_path / "s"), tmp_path / "o"
    assert go(cfg, "DFD", src, out, "--allow-count", det=TwoFaces()) == 0
    assert set(pd.read_parquet(out / "manifest.parquet").face_px) == {90.0}
    assert go(cfg, "DFD", src, out, "--allow-count", "--fresh", det=FakeDet(no_face_pos=range(99))) == 0
    dr = pd.read_parquet(out / "drops.parquet")
    assert dr[dr.level == "video"].video_id.nunique() == 3


def test_limit_keeps_both_labels_and_refuses_zip(cfg, tmp_path):
    src, out = make("DFD", tmp_path / "s"), tmp_path / "o"
    assert go(cfg, "DFD", src, out, "--allow-count", "--limit", "1") == 0
    assert pd.read_parquet(out / "manifest.parquet").drop_duplicates("video_id").label.tolist() in ([0, 1], [1, 0])
    with pytest.raises(SystemExit):
        go(cfg, "DFD", src, out, "--allow-count", "--limit", "1", "--zip")


def test_refuses_foreign_out_and_missing_src(cfg, tmp_path):
    src = make("DFD", tmp_path / "s")
    touch(tmp_path / "main/ffpp/manifest_raw.parquet")
    assert go(cfg, "DFD", src, tmp_path / "main", "--allow-count", "--fresh") == 2
    touch(tmp_path / "la/test/x.jpg")  # đầu ra không phải của script: không xóa kể cả --fresh
    assert go(cfg, "DFD", src, tmp_path / "la", "--allow-count", "--fresh") == 2 and (tmp_path / "la/test/x.jpg").exists()
    assert go(cfg, "DFD", tmp_path / "khong_co", tmp_path / "o") == 2


@pytest.mark.parametrize("name,bad,msg", [
    ("DFD", "khac/03__x.mp4", "real hay fake"), ("DFD", "original_sequences/actors/c40/videos/03__x.mp4", "c23"),
    ("DFD", "original_sequences/youtube/c23/videos/003.mp4", "không đúng dạng"),
    ("UADFV", "UADFV/fake/0009_fake.mp4", "0009"), ("UADFV", "UADFV/x/1.mp4", "real hay fake")])
def test_refuses_bad_names(tmp_path, name, bad, msg):
    root = make(name, tmp_path / "s")
    touch(root / bad)
    with pytest.raises(C.GateError, match=msg):
        MODS[name].list_items(root)


def test_expected_counts():
    def items(r, f):
        return [X.item("G", f"{k}{i}", k == "f", "x", "c") for k, n in (("r", r), ("f", f)) for i in range(n)]
    for m, r, f in ((dfd, 363, 3068), (uadfv, 49, 49), (wdf, 396, 410)):
        X.check_items(m.SPEC, items(r, f), False)
        with pytest.raises(C.GateError):
            X.check_items(m.SPEC, items(r, f - 1), False)


def test_official_dfd_layout(tmp_path):
    vid(tmp_path / "original_sequences/actors/c23/videos/01__a.mp4")
    vid(tmp_path / "manipulated_sequences/DeepFakeDetection/c23/videos/01_02__a__X.mp4", True)
    assert [(i.video.method, i.cluster) for i in dfd.list_items(tmp_path)] == [("fake", "01"), ("real", "01")]


def test_wdf_uses_images_as_is(cfg, tmp_path):
    """Không detect, giữ kích thước gốc, tối đa n_keep ảnh cách đều; nguồn tar và nguồn đã giải nén cho cùng kết quả."""
    class NoDet:
        def detect_batch(self, imgs):
            raise AssertionError("wdf không được detect")
    src, d = make("WildDeepfake", tmp_path / "s/deepfake_in_the_wild"), tmp_path / "o"
    assert go(cfg, "WildDeepfake", src.parent, d, det=NoDet()) == 2  # 3 chuỗi, bộ chuẩn 806
    assert go(cfg, "WildDeepfake", src.parent, d, "--allow-count", "--zip", det=NoDet()) == 0
    man = pd.read_parquet(d / "manifest.parquet")
    assert man.groupby("video_id").size().to_dict() == {"WDF-real__0__0__real__7": 8, "WDF-real__0__0__real__8": 3,
                                                        "WDF-fake__0__0__fake__7": 8}
    assert set(man.cluster) == {"real/0", "fake/0"} and set(man.w) == {40} and set(man.h) == {50}
    m = man[man.video_id == "WDF-real__0__0__real__7"]
    assert list(m.frame_idx) == [0, 6, 11, 17, 22, 28, 33, 39]
    for r in m.itertuples():  # đúng ảnh của đúng frame
        assert abs(float(cv2.imread(str(d / r.path)).mean()) - r.frame_idx) <= 1
    info = json.loads((d / "_state/complete.json").read_text(encoding="utf-8"))
    assert info["crop_config"] == {"n_keep": 8, "jpeg_quality": 95}
    for k in ("real", "fake"):
        with tarfile.open(src / f"{k}_test/0.tar.gz") as t:
            t.extractall(tmp_path / f"x/{k}_test/0", filter="data")
    assert go(cfg, "WildDeepfake", tmp_path / "x", tmp_path / "o2", "--allow-count", det=NoDet()) == 0
    pd.testing.assert_frame_equal(man, pd.read_parquet(tmp_path / "o2/manifest.parquet"))


def test_wdf_refuses_ambiguous(tmp_path):
    with pytest.raises(C.GateError, match="số frame"):
        wdf.sequences(["x/0.png", "x/khong_so.png"], "t")
    src = make("WildDeepfake", tmp_path / "s")
    (src / "real_test/1").mkdir()
    with pytest.raises(C.GateError, match="cả file tar"):
        wdf.list_items(src)
    for sub in ("train/real", "test/real"):
        (tmp_path / "y" / sub).mkdir(parents=True)
    with pytest.raises(C.GateError, match="nhiều thư mục"):
        wdf.find_kind_dir(tmp_path / "y", "real")
