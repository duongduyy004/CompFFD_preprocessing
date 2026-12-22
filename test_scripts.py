"""Test end-to-end cho 3 script: ffpp_raw.py → ffpp_rep.py, celebdf.py (video tổng hợp, detector/parser giả)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import celebdf
import common as C
import ffpp_raw
import ffpp_rep
import rep_core as R
from _synth import E2E_SPLITS, FakeDet, FakeParser, synth_tree, touch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detector"))
from ffd.data import ffpp as det_ffpp  # noqa: E402  (đọc manifest như detector, không cần torch)


@pytest.fixture
def synth(tmp_path):
    return synth_tree(tmp_path)


def raw(s, *extra):
    return ffpp_raw.main(["--config", str(s.cfg), "--no-progress", *extra], det=FakeDet())


def rep(s, *extra):
    return ffpp_rep.main(["--config", str(s.cfg), "--no-progress", *extra], parser=FakeParser())


def celeb(s, *extra):
    return celebdf.main(["--config", str(s.cfg), "--no-progress", *extra], det=FakeDet())


def _imgs(ff: Path, subs=("raw", "aug")) -> set:
    return {p.relative_to(ff).as_posix() for sub in subs for ext in ("*.jpg", "*.png") for p in (ff / sub).rglob(ext)}


def _append_cfg(s, line):
    with open(s.cfg, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _dones(d: Path) -> dict:
    return {p: p.stat().st_mtime_ns for p in d.rglob("*.done")}


def test_e2e(synth):
    assert raw(synth) == 0 and rep(synth) == 0 and celeb(synth) == 0
    ff = synth.out / "ffpp"
    man_raw = pd.read_parquet(ff / "manifest_raw.parquet")
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    assert set(man_raw.split) == set(C.SPLITS) and len(man_raw) == 72 * 8 and list(man_raw.columns) == C.RAW_COLS
    assert set(aug.kind) == {"rep"} and set(aug.label) == {1} and list(aug.columns) == R.AUG_COLS
    assert set(aug.tid) <= set(man_raw[man_raw.split == "train"].tid)
    params = json.loads((ff / "params.json").read_text(encoding="utf-8"))
    assert params["tau"] > 0 and params["n_val_targets"] == 4 and {"config", "stamp", "versions", "git_commit"} <= set(params)
    drops, drops_rep = pd.read_parquet(ff / "drops.parquet"), pd.read_parquet(ff / "drops_rep.parquet")
    assert (drops.kind == "").all() and (drops_rep.kind == "rep").all()
    assert _imgs(ff) == set(man_raw.path) | set(aug.path) | set(aug.mask_path)
    summ = (ff / "summary_rep.md").read_text(encoding="utf-8")
    assert "summary_grid.png" in summ and (ff / "summary_grid.png").exists()
    assert "pHash" in (ff / "summary_raw.md").read_text(encoding="utf-8")
    cel = pd.read_parquet(synth.out / "celebdf/manifest.parquet")
    assert set(cel.label) == {0, 1} and list(cel.columns) == C.CELEB_COLS
    # detector đọc được đầu ra
    assert len(det_ffpp.frames(synth.out, "ffpp", "train")) == len(man_raw[man_raw.split == "train"])
    assert len(det_ffpp.aug_frames(synth.out)) == len(aug)
    assert det_ffpp.dropped_videos(synth.out, "ffpp", "test") == 0
    assert len(det_ffpp.frames(synth.out, "celebdf", None)) == len(cel)
    h = det_ffpp.data_hashes(synth.out)
    assert h["params_json_sha256"] and all(h["manifest_sha256"].values())


def test_rep_refuses_incomplete_raw(synth):
    assert rep(synth) == 2
    assert raw(synth, "--limit", "1") == 0
    info = json.loads((synth.out / "ffpp/_state_raw/complete.json").read_text(encoding="utf-8"))
    info["errors"] = ["real/000"]
    (synth.out / "ffpp/_state_raw/complete.json").write_text(json.dumps(info), encoding="utf-8")
    assert rep(synth) == 2  # raw còn lỗi → không chạy rep


def test_resume_is_noop_and_same_outputs(synth):
    assert raw(synth) == 0 and rep(synth) == 0
    ff = synth.out / "ffpp"
    before = {n: (ff / n).read_bytes() for n in ("manifest_raw.parquet", "manifest_aug.parquet", "params.json",
                                                 "drops_rep.parquet")}
    dones = _dones(ff)
    assert raw(synth) == 0 and rep(synth) == 0
    assert _dones(ff) == dones  # không đơn vị nào chạy lại
    for n, b in before.items():
        assert (ff / n).read_bytes() == b, n


def test_interrupted_unit_is_redone(synth):
    assert raw(synth) == 0 and rep(synth) == 0
    ff = synth.out / "ffpp"
    aug1 = pd.read_parquet(ff / "manifest_aug.parquet")
    (ff / "_state_rep/train/000.done").unlink()
    (ff / "_state_raw/train/DF/000_001.done").unlink()
    C.save_img(ff / "aug/train/rep/DF/000/09999.jpg", np.zeros((10, 10, 3), np.uint8), 95)
    C.save_img(ff / "raw/train/DF/000_001/09999.jpg", np.zeros((10, 10, 3), np.uint8), 95)
    assert raw(synth) == 0
    assert rep(synth) == 0  # raw chạy lại cho ra manifest y hệt → rep cùng stamp, chỉ làm lại đơn vị dở
    man_raw = pd.read_parquet(ff / "manifest_raw.parquet")
    aug2 = pd.read_parquet(ff / "manifest_aug.parquet")
    pd.testing.assert_frame_equal(aug1, aug2)
    assert not (ff / "aug/train/rep/DF/000/09999.jpg").exists() and not (ff / "raw/train/DF/000_001/09999.jpg").exists()


def test_no_reuse_after_config_change(synth):
    assert raw(synth) == 0 and rep(synth) == 0
    _append_cfg(synth, "blend_r: [0.5, 1]")  # chỉ ảnh hưởng rep
    assert raw(synth) == 0  # raw không đổi stamp
    assert rep(synth) == 2  # rep cũ khác config → từ chối
    assert rep(synth, "--fresh") == 0
    assert set(pd.read_parquet(synth.out / "ffpp/manifest_aug.parquet").r) <= {0.5, 1.0}
    _append_cfg(synth, "crop_margin_w: 0.13")  # ảnh hưởng raw
    assert raw(synth) == 2
    assert raw(synth, "--fresh") == 0
    assert rep(synth) == 2  # manifest_raw đã đổi → rep cũ không được dùng tiếp
    assert rep(synth, "--fresh") == 0


def test_code_change_invalidates(synth, monkeypatch):
    assert raw(synth) == 0
    monkeypatch.setattr(C, "code_sha256", lambda *f: "khác")
    assert raw(synth) == 2


def _fail_tid(monkeypatch, tid="002"):
    orig = R.build_aug_target

    def bad(t, *a, **k):
        if t == tid:
            raise IOError(f"lỗi giả ở {t}")
        return orig(t, *a, **k)
    monkeypatch.setattr(R, "build_aug_target", bad)


def test_unit_error_continues(synth, monkeypatch):
    assert raw(synth) == 0
    _fail_tid(monkeypatch)
    assert rep(synth) == 1
    ff = synth.out / "ffpp"
    err = json.loads((ff / "_state_rep/errors/train__002.json").read_text(encoding="utf-8"))
    assert {"type", "message", "traceback"} <= set(err)
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    assert "002" not in set(aug.tid) and "000" in set(aug.tid)
    assert not list((ff / "aug/train/rep").glob("*/002"))
    assert rep(synth) == 1  # không --retry-failed: vẫn báo lỗi
    monkeypatch.undo()
    assert rep(synth, "--retry-failed") == 0
    assert "002" in set(pd.read_parquet(ff / "manifest_aug.parquet").tid)


def test_gate_failure_writes_summary(synth):
    assert raw(synth) == 0
    _append_cfg(synth, "mask_keep_ratio_min: 99.0")
    assert rep(synth) == 2
    first = (synth.out / "ffpp/summary_rep.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("GATE FAILED:") and "mask" in first


def test_raw_checks():
    rows = []
    for sp, tid in (("train", "000"), ("val", "100"), ("test", "200")):
        rows += [(f"raw/{sp}/real/{tid}/{f:05d}.jpg", sp, 0, "real", tid, tid, f) for f in range(4)]
    man = pd.DataFrame(rows, columns=["path", "split", "label", "method", "tid", "video_id", "frame_idx"])
    cfg = C.Config(data_root=Path("."), out_root=Path("."), splits_dir=Path(__file__).parent / "ffpp_splits")
    ffpp_raw.raw_checks(man, cfg, {})
    leak = pd.concat([man, man[man.video_id == "100"].assign(split="test")], ignore_index=True)
    with pytest.raises(C.GateError, match="split"):
        ffpp_raw.raw_checks(leak, cfg, {})
    s = C.load_splits(cfg.splits_dir)
    tr, te = next(i for i, v in s.items() if v == "train"), next(i for i, v in s.items() if v == "test")
    with pytest.raises(C.GateError, match="sha256"):
        ffpp_raw.raw_checks(man, cfg, {f"original/{tr}.mp4": "ab", f"Deepfakes/{te}_x.mp4": "ab"})


def test_rep_checks():
    man_raw = pd.DataFrame({"tid": ["000", "100", "200"], "split": ["train", "val", "test"], "label": [0, 0, 0]})
    ok = pd.DataFrame([{"kind": "rep", "label": 1, "tid": "000", "m0_frac": 0.1, "mask_frac_final": 0.09}] * 3)
    cfg = C.Config(data_root=Path("."), out_root=Path("."), splits_dir=Path("."))
    ffpp_rep.rep_checks(man_raw, ok, cfg)
    with pytest.raises(C.GateError, match="train"):
        ffpp_rep.rep_checks(man_raw, ok.assign(tid="200"), cfg)
    with pytest.raises(C.GateError, match="mask"):
        ffpp_rep.rep_checks(man_raw, ok.assign(mask_frac_final=0.02), cfg)
    bad = ok.copy()
    bad.loc[0, ["kind", "label"]] = ["seam", 0]
    with pytest.raises(C.GateError, match="rep"):
        ffpp_rep.rep_checks(man_raw, bad, cfg)
    with pytest.raises(C.GateError, match="rỗng"):
        ffpp_rep.rep_checks(man_raw, ok.iloc[:0], cfg)


def test_workers_with_injected_models(synth):
    with pytest.raises(ValueError, match="workers"):
        raw(synth, "--workers", "2")


def test_worker_crash_exit_code_1(synth, monkeypatch):
    def boom(*a, **k):
        raise C.WorkerCrash("worker crash")
    monkeypatch.setattr(ffpp_raw, "run", boom)
    assert raw(synth) == 1


def test_celebdf_independent_and_keep_all(synth):
    assert celeb(synth) == 0  # không cần FF++ chạy trước
    cd = synth.out / "celebdf"
    man = pd.read_parquet(cd / "manifest.parquet")
    assert man.video_id.nunique() == 2 and "keep-all" in (cd / "summary.md").read_text(encoding="utf-8")
    assert not (synth.out / "ffpp").exists()
    _append_cfg(synth, "n_keep: 4")
    assert celeb(synth) == 2 and celeb(synth, "--fresh") == 0
    assert pd.read_parquet(cd / "manifest.parquet").groupby("video_id").size().max() == 4
    _append_cfg(synth, "min_face_px: 500")  # bị keep-all ghi đè: không đổi stamp
    assert celeb(synth) == 0


def test_celebdf_list_parse(tmp_path):
    n = iter(range(100))

    def write(s):
        p = tmp_path / f"l{next(n)}.txt"
        p.write_text(s, encoding="utf-8")
        return p
    vs = celebdf.parse_celebdf_list(write("1 Celeb-real/id0_0000.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n"), tmp_path)
    assert [v.method for v in vs] == ["real", "fake"] and vs[0].video_id == "Celeb-real__id0_0000"
    assert vs[1].path == tmp_path / "Celeb-synthesis/id0_id1_0000.mp4"
    same = "0 YouTube-real/00001.mp4\n1 Celeb-synthesis/id0_id1_0000.mp4\n"
    assert [v.method for v in celebdf.parse_celebdf_list(write(same), tmp_path)] == ["real", "fake"]
    with pytest.raises(ValueError):
        celebdf.parse_celebdf_list(write("Celeb-real/x.mp4\n"), tmp_path)
    with pytest.raises(ValueError):
        celebdf.parse_celebdf_list(write("0 Celeb-real/a.mp4\n0 Celeb-synthesis/b.mp4\n"), tmp_path)


def test_limit(synth):
    assert raw(synth, "--limit", "1") == 0
    man = pd.read_parquet(synth.out / "ffpp/manifest_raw.parquet")
    assert man.groupby("split").tid.nunique().to_dict() == {s: 1 for s in C.SPLITS}
    assert rep(synth, "--limit", "1") == 0
    assert set(pd.read_parquet(synth.out / "ffpp/manifest_aug.parquet").tid) == {E2E_SPLITS["train"][0][0]}


def _snapshot(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None) for p in root.rglob("*")}


@pytest.mark.parametrize("extra", [(), ("--fresh",)])
@pytest.mark.parametrize("name", ["raw", "celeb", "rep"])
def test_refuses_main_data_root(synth, name, extra):
    """out_root của preprocess_ffpp.py cũ: cả 3 script dừng, không tạo/sửa/xóa gì, kể cả --fresh."""
    ff = synth.out / "ffpp"
    for p in ("_state/train/000.done", "manifest_raw.parquet", "raw/train/real/000/00000.jpg", "params.json"):
        touch(ff / p)
    touch(synth.out / "celebdf/manifest.parquet")
    before = _snapshot(synth.out)
    assert {"raw": raw, "celeb": celeb, "rep": rep}[name](synth, *extra) == 2
    assert _snapshot(synth.out) == before


@pytest.mark.parametrize("extra", [(), ("--fresh",)])
def test_refuses_outputs_of_unknown_origin(synth, extra):
    touch(synth.out / "ffpp/manifest_raw.parquet")
    touch(synth.out / "celebdf/manifest.parquet")
    before = _snapshot(synth.out)
    assert raw(synth, *extra) == 2 and celeb(synth, *extra) == 2
    assert _snapshot(synth.out) == before


def test_wrong_retinaface_stops_before_fresh_deletes(synth, monkeypatch):
    assert raw(synth, "--limit", "1") == 0
    before = _snapshot(synth.out)
    monkeypatch.setattr(C, "_installed", lambda pkg: "0.0.8")
    assert ffpp_raw.main(["--config", str(synth.cfg), "--no-progress", "--fresh"]) == 2
    assert _snapshot(synth.out) == before


def test_celebdf_without_root_is_gate(synth):
    _append_cfg(synth, "celebdf_root: null")
    assert celeb(synth) == 2


def test_rep_refuses_changed_manifest_raw(synth):
    assert raw(synth, "--limit", "1") == 0 and rep(synth, "--limit", "1") == 0
    p = synth.out / "ffpp/manifest_raw.parquet"
    m = pd.read_parquet(p)
    C._write_parquet(p, m.iloc[:-1], C.RAW_COLS)
    assert rep(synth, "--limit", "1") == 2 and rep(synth, "--limit", "1", "--fresh") == 2
    assert (synth.out / "ffpp/manifest_aug.parquet").exists()  # từ chối trước khi xóa


def test_no_eval_manifests_written(synth):
    assert raw(synth) == 0 and rep(synth) == 0
    ff = synth.out / "ffpp"
    assert sorted(p.name for p in ff.glob("manifest_*")) == ["manifest_aug.parquet", "manifest_raw.parquet"]
    assert [p.name for p in (ff / "aug").iterdir()] == ["train"]


def test_summary_rep_lists_video_drop_reasons(tmp_path):
    drops = pd.DataFrame([{"level": "video", "split": "train", "method": m, "tid": "071", "video_id": "071",
                           "frame_idx": -1, "kind": "rep", "reason": r}
                          for m, r in (("NT", "size_mismatch"), ("FSh", "unreadable"), ("DF", "lag"))])
    params = {"tau": 9.0, "misaligned_thr": 2.7, "min_mask_frac": 0.0075, "min_mask_frac_rule_met": True,
              "n_val_targets": 1, "fallback": {}}
    ffpp_rep.write_summary(tmp_path, pd.DataFrame(columns=C.RAW_COLS), pd.DataFrame(columns=R.AUG_COLS), drops,
                           params, None, [], 0)
    txt = (tmp_path / "summary_rep.md").read_text(encoding="utf-8")
    for t in ("071/NT/size_mismatch", "071/FSh/unreadable", "071/DF/lag"):
        assert t in txt


# ---------------- lỗi tìm ra khi review ----------------


def test_interrupted_fresh_cannot_be_resumed_silently(synth, monkeypatch):
    """--fresh bị ngắt sau khi xóa ảnh: chạy lại không --fresh phải từ chối, không báo 0 với ảnh bị mất."""
    assert raw(synth, "--limit", "1") == 0
    orig, n = C.shutil.rmtree, []

    def once(p, *a, **k):
        orig(p, *a, **k)
        n.append(p)
        raise KeyboardInterrupt
    monkeypatch.setattr(C.shutil, "rmtree", once)
    with pytest.raises(KeyboardInterrupt):
        raw(synth, "--limit", "1", "--fresh")
    monkeypatch.setattr(C.shutil, "rmtree", orig)
    assert n and not (synth.out / "ffpp/raw").exists()
    assert raw(synth, "--limit", "1") == 2
    assert rep(synth, "--limit", "1") == 2
    assert raw(synth, "--limit", "1", "--fresh") == 0
    man = pd.read_parquet(synth.out / "ffpp/manifest_raw.parquet")
    assert all((synth.out / "ffpp" / p).exists() for p in man.path)


@pytest.mark.parametrize("line", ["jpeg_quality: 60", "crop_margin_w: 0.3"])
def test_rep_refuses_raw_made_with_other_config(synth, line):
    """raw q95 + rep q60 = mức nén lộ nhãn: phải từ chối."""
    assert raw(synth, "--limit", "1") == 0
    _append_cfg(synth, line)
    assert rep(synth, "--limit", "1") == 2
    assert not (synth.out / "ffpp/params.json").exists()


def test_rep_refuses_limited_raw(synth):
    assert raw(synth, "--limit", "1") == 0
    assert rep(synth) == 2 and rep(synth, "--limit", "2") == 2
    assert not (synth.out / "ffpp/params.json").exists()
    assert rep(synth, "--limit", "1") == 0


@pytest.mark.parametrize("name,cls", [("raw", "RetinaFaceSBI"), ("rep", "BiSeNetParser")])
def test_model_load_failure_deletes_nothing(synth, monkeypatch, name, cls):
    assert raw(synth, "--limit", "1") == 0 and rep(synth, "--limit", "1") == 0
    before = _snapshot(synth.out)

    def boom(*a, **k):
        raise ModuleNotFoundError("facexlib")
    monkeypatch.setattr(C, cls, boom)
    monkeypatch.setattr(C, "_installed", lambda pkg: "0.0.7")
    mod = {"raw": ffpp_raw, "rep": ffpp_rep}[name]
    for w in ("1", "2"):
        assert mod.main(["--config", str(synth.cfg), "--no-progress", "--limit", "1", "--fresh", "--workers", w]) == 2
        assert _snapshot(synth.out) == before


def test_unknown_root_refused_by_all(synth):
    """run.json không có khóa pipeline: không script nào ghi thêm vào out_root đó."""
    assert raw(synth, "--limit", "1") == 0
    p = synth.out / "ffpp/_state_raw/run.json"
    rec = json.loads(p.read_text(encoding="utf-8"))
    del rec["pipeline"]
    p.write_text(json.dumps(rec), encoding="utf-8")
    before = _snapshot(synth.out)
    assert raw(synth) == 2 and rep(synth, "--limit", "1") == 2 and celeb(synth) == 2
    assert _snapshot(synth.out) == before
