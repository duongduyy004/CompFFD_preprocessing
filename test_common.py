"""Test cho common.py. Không import torch/retinaface/facexlib."""
import json
import os
import shutil
import warnings
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2
import numpy as np
import pytest

import common as C
from _synth import (HERE, FakeDet, fd, make_cfg, touch, write_splits, write_synth)


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path)


@pytest.fixture
def synth_video(tmp_path):
    return write_synth(tmp_path / "synth", 60)


# ---------------- config, split, danh sách video ----------------


def test_load_splits_official():
    s = C.load_splits(HERE / "ffpp_splits")
    assert len(s) == 1000 and sum(v == "test" for v in s.values()) == 140


def test_load_splits_duplicate_id(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("02", "03")])
    with pytest.raises(ValueError):
        C.load_splits(tmp_path / "splits")


def test_split_fake_b_other_split(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path, methods=("DF",))
    touch(cfg.data_root / "original" / "01.mp4")
    touch(cfg.data_root / "Deepfakes" / "01_03.mp4")
    with pytest.raises(ValueError, match="khác split"):
        C.ffpp_videos(cfg)


def test_ffpp_videos_ok(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")], val=[("03", "04")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "01.mp4")
    touch(cfg.data_root / "Deepfakes" / "01_02.mp4")
    touch(cfg.data_root / "FaceShifter" / "03_04.mp4")
    for m, d in C.METHOD_DIRS.items():
        if m not in ("DF", "FSh"):
            touch(cfg.data_root / d / "01_02.mp4")
    got = {(v.video_id, v.method): v for v in C.ffpp_videos(cfg)}
    assert got["01", "real"].split == "train"
    assert got["01_02", "DF"].tid == "01" and got["01_02", "DF"].split == "train"
    assert got["03_04", "FSh"].split == "val"


def test_ffpp_videos_unknown_id(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "99.mp4")
    with pytest.raises(ValueError):
        C.ffpp_videos(cfg)


def _tree_all_methods(tmp_path):
    write_splits(tmp_path / "splits", train=[("01", "02")])
    cfg = make_cfg(tmp_path)
    touch(cfg.data_root / "original" / "01.mp4")
    for d in C.METHOD_DIRS.values():
        touch(cfg.data_root / d / "01_02.mp4")
    return cfg


@pytest.mark.parametrize("rm,name", [("FaceShifter", "FaceShifter"), ("original", "original")])
def test_ffpp_videos_missing_dir(tmp_path, rm, name):
    cfg = _tree_all_methods(tmp_path)
    assert C.video_counts(C.ffpp_videos(cfg)) == {"real": 1, **{m: 1 for m in C.METHOD_DIRS}}
    shutil.rmtree(cfg.data_root / rm)
    with pytest.raises(C.GateError, match=name):
        C.ffpp_videos(cfg)


def test_ffpp_videos_empty_method_dir(tmp_path):
    cfg = _tree_all_methods(tmp_path)
    (cfg.data_root / "NeuralTextures" / "01_02.mp4").unlink()
    with pytest.raises(C.GateError, match="NeuralTextures"):
        C.ffpp_videos(cfg)


def test_item_seed_stable():
    assert C.item_seed("071", 5, "DF", "rep") == C.item_seed("071", 5, "DF", "rep")
    assert C.item_seed("071", 5, "DF", "rep") != C.item_seed("071", 5, "F2F", "rep")


def test_stage_fields_exist():
    names = {f.name for f in C.dataclasses.fields(C.Config)}
    assert set(C.RAW_FIELDS) | set(C.REP_FIELDS) | set(C.CELEB_FIELDS) <= names


# ---------------- đọc video ----------------


def test_read_frames_sequential(synth_video):
    assert C.count_frames(synth_video) == 60
    fr = C.read_frames(synth_video, [0, 30, 59])
    assert set(fr) == {0, 30, 59}
    for i in fr:
        assert abs(int(fr[i].mean()) - 4 * i) <= 6
    with pytest.raises(IndexError):
        C.read_frames(synth_video, [60])


def test_read_frames_crop(synth_video):
    full = C.read_frames(synth_video, [3, 7])
    cr = C.read_frames(synth_video, [3, 7], crop={7: (10, 20, 50, 60)})
    assert np.array_equal(cr[3], full[3]) and cr[7].shape == (40, 40, 3)
    assert np.array_equal(cr[7], full[7][20:60, 10:50]) and cr[7].base is None
    with pytest.raises(IOError):
        C.read_frames(synth_video, [3], crop={3: (100, 100, 200, 200)})


def test_select_candidates_keep_evenly():
    assert C.select_candidates(10, 48) == list(range(10))
    c = C.select_candidates(300, 48)
    assert len(c) == 48 and c[0] == 0 and c[-1] == 299
    assert C.keep_evenly([5, 6], 32) == [5, 6]
    k = C.keep_evenly(list(range(48)), 32)
    assert len(k) == 32 and k[0] == 0 and k[-1] == 47


# ---------------- mặt, crop, lưu ----------------


def test_crop_box_sbi():
    assert C.crop_box(np.array([100, 50, 180, 150.]), 640, 480) == (90, 37, 191, 163)
    assert C.crop_box(np.array([2, 3, 60, 90.]), 64, 80) == (0, 0, 64, 80)


def test_select_frames_rules(cfg):
    dets = {i: [fd()] for i in range(48)}
    for i in range(10):
        dets[i] = [fd(w=50, h=50)]
    keep, why = C.select_frames(dets, cfg)
    assert len(keep) == 32 and why[0] == "small_face" and set(why) == set(range(48))
    assert all(why[i] == "ok" for i in keep) and keep == sorted(keep)
    assert sum(v == "not_selected" for v in why.values()) == 6
    keep, why = C.select_frames({i: [fd()] if i < 10 else [] for i in range(48)}, cfg)
    assert keep == [] and why[0] == "ok" and why[20] == "no_face"


def test_judge_face_reasons(cfg):
    assert C.judge_face([], cfg) == (None, "no_face")
    assert C.judge_face([fd(), fd(w=60, h=60, x=200)], cfg)[1] == "second_face"
    d, r = C.judge_face([fd(), fd(w=20, h=20, x=200)], cfg)
    assert r == "ok" and d is not None
    assert C.judge_face([fd(w=70, h=70)], cfg)[1] == "small_face"
    assert C.judge_face([fd(yaw_off=0.45)], cfg)[1] == "yaw"


def test_save_img_native_jpeg(tmp_path):
    img = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (301, 257, 3), dtype=np.uint8), (0, 0), 3)
    C.save_img(tmp_path / "sub" / "a.jpg", img, 95)
    got = cv2.imread(str(tmp_path / "sub" / "a.jpg"))
    assert got.shape == (301, 257, 3) and np.abs(got.astype(int) - img).mean() < 2.0
    assert [p.name for p in (tmp_path / "sub").iterdir()] == ["a.jpg"]
    C.save_img(tmp_path / "b.jpg", img, 95)
    assert (tmp_path / "sub" / "a.jpg").read_bytes() == (tmp_path / "b.jpg").read_bytes()


def test_save_mask_lossless(tmp_path):
    m = np.zeros((100, 70), np.uint8)
    m[:, 35:] = 255
    C.save_mask(tmp_path / "m.png", m)
    got = cv2.imread(str(tmp_path / "m.png"), cv2.IMREAD_UNCHANGED)
    assert got.shape == (100, 70) and np.array_equal(got, m)


def test_adapters_exist_without_torch():
    assert callable(getattr(C.RetinaFaceSBI, "detect_batch"))
    assert callable(getattr(C.BiSeNetParser, "parse"))
    assert C.FACE >= C.EYES | C.NOSE | C.MOUTH and C.OCCLUDERS == {6, 17, 18}


def test_faces_from_jsons_filters_invalid():
    lm = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]]
    items = [{"bbox": [10, 20, 110, 140], "score": 0.99, "landmarks": lm},
             {"bbox": [], "score": 0.9, "landmarks": lm},
             {"bbox": [1, 2, 3, 4], "score": -1, "landmarks": lm},
             {"score": 0.9, "landmarks": lm}]
    got = C._faces_from_jsons(items)
    assert len(got) == 1 and got[0].kps.shape == (5, 2) and got[0].box.tolist() == [10, 20, 110, 140]
    assert C._faces_from_jsons([]) == [] and C._faces_from_jsons(None) == []


# ---------------- nhánh raw ----------------


def test_raw_video_outputs(tmp_path, synth_video, cfg):
    r = C.process_raw_video(C.Video("071", "071", "val", "real", synth_video), cfg, FakeDet(), tmp_path)
    assert len(r.keep) == 32 and len(r.rows) == 32 and set(r.rows[0]) == set(C.RAW_COLS)
    assert set(r.dets) == set(r.keep)
    r0 = r.rows[0]
    assert r0["path"] == f"raw/val/real/071/{r.keep[0]:05d}.jpg"
    assert cv2.imread(str(tmp_path / r0["path"])).shape[:2] == (r0["h"], r0["w"])
    assert r0["label"] == 0 and r0["src_w"] == 128 and r0["face_px"] == pytest.approx(100.0)
    assert r0["eye_dist"] == pytest.approx(40.0, abs=1e-3) and r.drops == []


def test_raw_video_no_face_drops(tmp_path, synth_video, cfg):
    cands = C.select_candidates(60, cfg.n_candidates)
    marked = [0, 5, 20]
    r = C.process_raw_video(C.Video("071_054", "071", "val", "DF", synth_video), cfg, FakeDet(marked), tmp_path)
    want = sorted(cands[k] for k in marked)
    assert r.rows[0]["label"] == 1 and [d["frame_idx"] for d in r.drops] == want
    assert all(d["reason"] == "no_face" and d["level"] == "frame" and d["kind"] == "" for d in r.drops)


def test_raw_video_short_and_unreadable(tmp_path, cfg):
    short = write_synth(tmp_path / "s10", 10)
    r = C.process_raw_video(C.Video("071_054", "071", "val", "DF", short), cfg, FakeDet(), tmp_path)
    assert r.rows == [] and r.drops[-1]["reason"] == "too_few_frames" and r.drops[-1]["level"] == "video"
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    r = C.process_raw_video(C.Video("1", "1", "train", "real", bad), cfg, FakeDet(), tmp_path)
    assert r.rows == [] and [d["reason"] for d in r.drops] == ["too_few_frames"]


def test_raw_video_celebdf(tmp_path, synth_video, cfg):
    v = C.Video("Celeb-real__id0_0000", "id0", "test", "real", synth_video)
    r = C.process_raw_video(v, cfg, FakeDet(), tmp_path, dataset="celebdf")
    assert set(r.rows[0]) == set(C.CELEB_COLS) and r.rows[0]["source_dir"] == "Celeb-real"
    assert r.rows[0]["path"].startswith("test/real/Celeb-real__id0_0000/") and (tmp_path / r.rows[0]["path"]).exists()
    v = C.Video("Celeb-synthesis__id0_id1_0000", "id0", "test", "fake", synth_video)
    assert C.process_raw_video(v, cfg, FakeDet(), tmp_path, dataset="celebdf").rows[0]["label"] == 1


# ---------------- hash, pHash ----------------


def test_phash_near_duplicates(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    ha, hb = C.phash64(a), C.phash64(b)
    assert isinstance(ha, np.uint64) and ha == C.phash64(a.copy()) and ha != hb
    got = C.near_duplicates({"t/0": ha, "t/1": hb}, {"x/0": C.phash64(a.copy())}, 8)
    assert ("t/0", "x/0", 0) in got and all(h <= 8 for _, _, h in got)
    cv2.imwrite(str(tmp_path / "a.png"), a)
    assert C.phash_files(tmp_path, {"k": "a.png", "missing": "nope.png"}) == {"k": ha}


def test_video_sha256s_cache(tmp_path):
    p = tmp_path / "v.bin"
    p.write_bytes(b"abc")
    got = C.video_sha256s([p, tmp_path / "missing"], tmp_path / "c.json")
    assert got == {str(p): C._sha256_file(p)} and (tmp_path / "c.json").exists()


def test_code_sha256_changes_with_content(tmp_path):
    f = tmp_path / "m.py"
    f.write_bytes(b"a = 1\r\n")
    h1 = C.code_sha256(f)
    f.write_bytes(b"a = 1\n")
    assert C.code_sha256(f) == h1  # chỉ khác xuống dòng
    f.write_bytes(b"a = 2\n")
    assert C.code_sha256(f) != h1


# ---------------- stage: không tái sử dụng ----------------


def test_unit_done_stamp(tmp_path):
    d = tmp_path / "x.done"
    st = {"stamp": "a", "params_sha256": "b"}
    assert not C.unit_done(d, st)
    d.write_text("ok\n", encoding="utf-8")
    assert not C.unit_done(d, st)
    d.write_text(json.dumps({"stamp": "a", "params_sha256": "c"}), encoding="utf-8")
    assert not C.unit_done(d, st)
    C.write_done(d, st)
    assert C.unit_done(d, st)


# ---------------- bộ chạy đơn vị ----------------


def test_collect_broken_pool_no_error_files():
    broken, pending = Future(), Future()
    broken.set_exception(BrokenProcessPool("chết"))
    finished = []
    with pytest.raises(C.WorkerCrash, match="BrokenProcessPool"):
        C._collect({broken: "u1", pending: "u2"}, lambda u, res: finished.append(u))
    assert finished == [] and pending.cancelled()


def test_collect_normal_error_recorded():
    f1, f2 = Future(), Future()
    f1.set_result({"type": "X", "message": "m", "traceback": ""})
    f2.set_result(None)
    got = []
    C._collect({f1: "a", f2: "b"}, lambda u, res: got.append((u, res is None)))
    assert sorted(got) == [("a", False), ("b", True)]


def _ok_unit(path, st, models):
    path.write_text("out", encoding="utf-8")
    C.write_done(path.with_suffix(".done"), st)


def _bad_unit(path, st, models):
    path.write_text("dở", encoding="utf-8")
    raise IOError("lỗi giả")


def _clean(path, st):
    path.unlink(missing_ok=True)


def test_run_units_resume_and_errors(tmp_path):
    st = {"s": 1}
    mk = lambda k, fn: C.Unit(k, fn, (tmp_path / f"{k}.txt", st), _clean, tmp_path / f"{k}.done",  # noqa: E731
                              tmp_path / "err" / f"{k}.json", st)
    units = [mk("a", _ok_unit), mk("b", _bad_unit)]
    m = C.Models("cpu", det=FakeDet())
    assert C.run_units(units, 1, m, False, "t", progress=False) == ["b"]
    assert (tmp_path / "a.txt").exists() and not (tmp_path / "b.txt").exists()  # phần dở bị dọn
    assert {"type", "message", "traceback"} <= set(json.loads((tmp_path / "err/b.json").read_text("utf-8")))
    (tmp_path / "a.txt").write_text("giữ", encoding="utf-8")
    assert C.run_units(units, 1, m, False, "t", progress=False) == ["b"]  # a đã xong: không chạy lại
    assert (tmp_path / "a.txt").read_text("utf-8") == "giữ"
    assert C.run_units([mk("a", _ok_unit), mk("b", _ok_unit)], 1, m, True, "t", progress=False) == []


def test_run_units_injected_models_rejects_workers(tmp_path):
    st = {}
    units = [C.Unit(k, _ok_unit, (tmp_path / f"{k}.txt", st), _clean, tmp_path / f"{k}.done",
                    tmp_path / f"{k}.json", st) for k in "ab"]
    with pytest.raises(ValueError, match="workers"):
        C.run_units(units, 2, C.Models("cpu", det=FakeDet()), False, "t", progress=False)


# ---------------- cảnh báo ----------------


def test_quiet_model_load_silences_all_warnings():
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with C._quiet_model_load():
            warnings.warn("The parameter 'pretrained' is deprecated since 0.13", UserWarning)
            warnings.warn("bất kỳ", DeprecationWarning)
        warnings.warn("ngoài khối nạp model", UserWarning)
    assert [str(w.message) for w in rec] == ["ngoài khối nạp model"]


def test_cli_setup_silences_warnings_unless_flag(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(C, "_silence_warnings", lambda: calls.append(1))
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    ap = C.common_args("x")
    with pytest.raises(Exception):
        C.cli_setup(ap.parse_args(["--config", str(tmp_path / "missing.yaml")]))
    assert calls == [1] and os.environ.get("PYTHONWARNINGS") == "ignore"
    calls.clear()
    monkeypatch.delenv("PYTHONWARNINGS", raising=False)
    with pytest.raises(Exception):
        C.cli_setup(ap.parse_args(["--config", str(tmp_path / "missing.yaml"), "--show-warnings"]))
    assert calls == [] and "PYTHONWARNINGS" not in os.environ


# ---------------- khớp bản v2, chốt an toàn ----------------

V2_ONLY_DEFAULTS = dict(max_tries=30, mask_tries=5, blend_r=(0.25, 0.5, 0.75, 1, 1, 1),
                        min_mask_frac_grid=(0.005, 0.0075, 0.01), n_candidates=48, n_keep=32, min_keep=16)


def test_load_config_example(cfg):
    ex = C.load_config(HERE / "config.example.yaml")
    assert isinstance(ex.data_root, Path) and ex.celebdf_root is None
    for f in C.dataclasses.fields(C.Config):  # file mẫu = mặc định, trừ đường dẫn
        if f.name not in ("data_root", "out_root", "splits_dir"):
            assert getattr(ex, f.name) == getattr(cfg, f.name), f.name


def test_defaults_are_v2(cfg):
    for k, v in V2_ONLY_DEFAULTS.items():
        assert getattr(cfg, k) == v, k


def test_defaults_match_monolith(cfg):
    old = pytest.importorskip("preprocess_ffpp").Config(cfg.data_root, cfg.out_root, cfg.splits_dir)
    names = {f.name for f in C.dataclasses.fields(old)} - {"celebdf_dirname"}
    assert names == {f.name for f in C.dataclasses.fields(cfg)}
    assert all(getattr(old, n) == getattr(cfg, n) for n in names)


def _yaml(tmp_path, line):
    p = tmp_path / "c.yaml"
    p.write_text(f"data_root: a\nout_root: b\nsplits_dir: c\n{line}\n", encoding="utf-8")
    return p


def test_load_config_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="khoa_la"):
        C.load_config(_yaml(tmp_path, "khoa_la: 1"))


def test_removed_key_celebdf_dirname_named_in_error(tmp_path):
    with pytest.raises(ValueError, match="Đã bỏ.*celebdf_dirname"):
        C.load_config(_yaml(tmp_path, "celebdf_dirname: celebdf_full"))


def test_every_output_field_is_stamped():
    """Trường Config mới phải được xếp vào stamp hoặc khai báo rõ là không ảnh hưởng đầu ra."""
    free = {"data_root", "out_root", "splits_dir", "celebdf_root", "device", "phash_max_hamming", "mask_keep_ratio_min"}
    assert {f.name for f in C.dataclasses.fields(C.Config)} - free == set(C.RAW_FIELDS) | set(C.REP_FIELDS)


@pytest.mark.parametrize("ver", ["0.0.8", None])
def test_retinaface_008_rejected(ver, monkeypatch):
    C.check_retinaface_version("0.0.7")
    with pytest.raises(C.GateError, match="0.0.7"):
        C.check_retinaface_version(ver)
    monkeypatch.setattr(C, "_installed", lambda pkg: ver)
    with pytest.raises(C.GateError):  # chặn trước khi nạp model
        C.RetinaFaceSBI("cpu")
    with pytest.raises(C.GateError):
        C.Models("cpu", need_det=True).preflight()
    C.Models("cpu", need_det=True, det=FakeDet()).preflight()


def test_stage_begin_rules(tmp_path):
    sd, out = tmp_path / "_state", tmp_path / "raw"
    C.stage_begin(sd, {"a": 1}, [out], fresh=False)
    out.mkdir()
    (out / "x.jpg").write_bytes(b"x")
    C.stage_begin(sd, {"a": 1}, [out], fresh=False)  # cùng stamp: chạy tiếp, giữ đầu ra
    assert (out / "x.jpg").exists()
    with pytest.raises(C.GateError, match="--fresh"):
        C.stage_begin(sd, {"a": 2}, [out], fresh=False)
    C.stage_begin(sd, {"a": 2}, [out], fresh=True)
    assert not out.exists() and json.loads((sd / "run.json").read_text())["a"] == 2


@pytest.mark.parametrize("fresh", [False, True])
@pytest.mark.parametrize("run_json", [None, {"stage": "ffpp_raw"}])
def test_stage_begin_never_touches_foreign_outputs(tmp_path, fresh, run_json):
    """Dữ liệu không có dấu của pipeline (v2 cũ: không run.json; v3: run.json khác) → từ chối, không xóa."""
    out, sd = tmp_path / "manifest.parquet", tmp_path / "_state"
    out.write_bytes(b"x")
    if run_json is not None:
        C._write_json(sd / "run.json", run_json)
    with pytest.raises(C.GateError, match="không phải của pipeline này"):
        C.stage_begin(sd, {"a": 1}, [out], fresh=fresh)
    assert out.read_bytes() == b"x" and (sd / "run.json").exists() == (run_json is not None)
