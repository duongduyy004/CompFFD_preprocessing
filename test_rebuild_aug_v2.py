"""Test rebuild_aug_v2.py trên một out_root v2 tổng hợp nhỏ (MINH HỌA, không phải dữ liệu thật)."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

import rebuild_aug_v2 as rb

METHODS = ("DF", "F2F", "NT")
PARAMS = {"tau": 2.0, "misaligned_thr": 5.0, "seam_bg_thr": 1.5, "min_mask_frac": 0.0075, "stamp_sha256": "abc"}


def _aug_row(tid, f, kind, method):
    base = f"aug/train/{'rep/' + method if kind == 'rep' else 'seam'}/{tid}/{f:05d}"
    return {"path": base + ".jpg", "mask_path": f"aug/train/masks/{kind}_{method}/{tid}/{f:05d}.png", "kind": kind,
            "label": int(kind == "rep"), "tid": tid, "video_id": tid, "frame_idx": f, "method": method,
            "r": 1.0, "m0_frac": 0.1, "mask_frac_final": 0.09, "delta": 0 if kind == "rep" else 6,
            "tries": 0 if kind == "rep" else 1, "de_bg": float("nan"), "geo_min": float("nan"),
            "de_vis": 9.0, "w": 50, "h": 60, "jpeg_q": 95}


def _drop(tid, f, kind, method, reason):
    return {"level": "sample" if reason == "balance" else "frame", "split": "train", "method": method, "tid": tid,
            "video_id": tid, "frame_idx": f, "kind": kind, "reason": reason}


@pytest.fixture
def v2root(tmp_path):
    """2 target train. Target 000: 4 frame × 3 rep + 2 seam; target 001: 4 frame × 3 rep + 0 seam.
    Bản 'cân bằng' giả lập: 000 bỏ 4 rep, 001 bỏ 9 rep (lý do balance)."""
    ff = tmp_path / "ffpp"
    st = ff / "_state" / "train"
    st.mkdir(parents=True)
    (ff / "params.json").write_text(json.dumps(PARAMS), encoding="utf-8")
    done = {"stamp_sha256": "abc", "params_sha256": rb.v2_params_sha256(PARAMS)}
    raw, full, dropped = [], [], []
    for tid, n_seam, n_cut in (("000", 2, 4), ("001", 0, 9)):
        for f in range(4):
            raw.append({"path": f"raw/train/real/{tid}/{f:05d}.jpg", "split": "train", "label": 0, "tid": tid})
            raw.append({"path": f"raw/train/DF/{tid}_x/{f:05d}.jpg", "split": "train", "label": 1, "tid": tid})
        rows = [_aug_row(tid, f, "rep", m) for f in range(4) for m in METHODS]
        rows += [_aug_row(tid, f, "seam", "DF") for f in range(n_seam)]
        pd.DataFrame(rows).to_parquet(st / f"{tid}_aug.parquet", index=False)
        (st / f"{tid}.done").write_text(json.dumps(done), encoding="utf-8")
        reps = [r for r in rows if r["kind"] == "rep"]
        cut = sorted(reps, key=lambda r: hashlib.sha1(r["path"].encode()).hexdigest())[:n_cut]
        dropped += [_drop(tid, r["frame_idx"], "rep", r["method"], "balance") for r in cut]
        full += [r for r in rows if r not in cut]
        for r in rows:
            for p in (r["path"], r["mask_path"]):
                (ff / p).parent.mkdir(parents=True, exist_ok=True)
                (ff / p).write_bytes(b"x")
    pd.DataFrame(raw).assign(split="train").to_parquet(ff / "manifest_raw.parquet", index=False)
    pd.DataFrame(full).to_parquet(ff / "manifest_aug.parquet", index=False)
    other = [_drop("000", 3, "seam", "DF", "no_neighbor"), _drop("001", 1, "rep", "NT", "invisible")]
    pd.DataFrame(dropped + other).to_parquet(ff / "drops.parquet", index=False)
    return tmp_path


def test_dry_run_reports_and_writes_nothing(v2root):
    ff = v2root / "ffpp"
    before = (ff / "manifest_aug.parquet").read_bytes()
    assert rb.main(["--root", str(v2root)]) == 0
    assert (ff / "manifest_aug.parquet").read_bytes() == before and not (ff / rb.BACKUP_DIR).exists()
    rep = rb.rebuild(v2root)["report"]
    assert rep["rep_v2"] == 24 - 13 and rep["rep_new"] == 24 and rep["rep_added"] == 13
    assert rep["seam_v2_removed"] == 2 and rep["frac_real_raw_rep_new"] < rep["frac_real_raw_rep_v2"]


def test_write_restores_cut_reps(v2root):
    ff = v2root / "ffpp"
    old_aug = (ff / "manifest_aug.parquet").read_bytes()
    assert rb.main(["--root", str(v2root), "--write"]) == 0
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    assert len(aug) == 24 and set(aug.kind) == {"rep"} and (aug.label == 1).all()
    assert not set(rb.SEAM_ONLY_COLS) & set(aug.columns)
    drops = pd.read_parquet(ff / "drops.parquet")
    assert set(drops.reason) == {"invisible"} and "seam" not in set(drops.kind)
    assert (ff / rb.BACKUP_DIR / "manifest_aug.parquet").read_bytes() == old_aug
    info = json.loads((ff / "rebuild_aug_v2.json").read_text(encoding="utf-8"))
    assert info["rep_added"] == 13 and info["sha256_before"] != info["sha256_after"]
    assert rb.main(["--root", str(v2root), "--write"]) == 2  # lần hai: bản sao lưu đã có -> dừng


def test_done_mismatch_blocks(v2root):
    (v2root / "ffpp/_state/train/001.done").write_text(json.dumps({"stamp_sha256": "zzz"}), encoding="utf-8")
    with pytest.raises(rb.CheckError, match="done"):
        rb.rebuild(v2root)


def test_missing_file_blocks(v2root):
    ff = v2root / "ffpp"
    st = pd.read_parquet(ff / "_state/train/001_aug.parquet")
    (ff / st.mask_path.iloc[0]).unlink()
    with pytest.raises(rb.CheckError, match="không có trên đĩa"):
        rb.rebuild(v2root)


def test_balance_count_mismatch_blocks(v2root):
    ff = v2root / "ffpp"
    d = pd.read_parquet(ff / "drops.parquet")
    d.iloc[1:].to_parquet(ff / "drops.parquet", index=False)  # mất một dòng balance
    with pytest.raises(rb.CheckError, match="balance"):
        rb.rebuild(v2root)


def test_v2_row_changed_blocks(v2root):
    ff = v2root / "ffpp"
    m = pd.read_parquet(ff / "manifest_aug.parquet")
    i = m.index[m.kind == "rep"][0]
    m.loc[i, "r"] = 0.25
    m.to_parquet(ff / "manifest_aug.parquet", index=False)
    with pytest.raises(rb.CheckError, match="khác bản trong _state"):
        rb.rebuild(v2root)
