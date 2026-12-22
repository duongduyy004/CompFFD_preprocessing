"""Đối chiếu code hiện tại với code tham chiếu (tag `preprocessing_v2_monolith`) và với dữ liệu chính.

Chỉ đọc dữ liệu chính; mọi đầu ra ghi vào thư mục tạm (hoặc --work). Hai phép kiểm:

  rep     sinh lại rep cho vài target train từ manifest_raw + params.json của tham chiếu:
            code mới so với code cũ  → phải trùng từng byte (ảnh, mask, manifest, drops);
            code mới so với ảnh tham chiếu   → chỉ báo cáo (tham chiếu chạy BiSeNet trên GPU, có thể lệch vài pixel ở biên vùng).
  detect  detect lại vài video bằng RetinaFace 0.0.7, so frame giữ và hộp crop với manifest_raw tham chiếu → chỉ báo cáo.

  python check_reference.py rep    --ref <dữ_liệu_chính> --data <FaceForensics++_C23> --tids 000 003
  python check_reference.py detect --ref <dữ_liệu_chính> --data <FaceForensics++_C23> --tids 000 --method real
Mã thoát: 0 đạt; 1 code mới lệch code cũ."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import common as C
import ffpp_rep
import rep_core as R

TAG = "preprocessing_v2_monolith"
AUG_KEYS = ["regions", "r", "seed", "mask_tries", "erode_k"]


def load_old(work: Path):
    src = subprocess.run(["git", "show", f"{TAG}:preprocess_ffpp.py"], cwd=C.HERE, capture_output=True, check=True).stdout
    p = work / "preprocess_ffpp_ref.py"
    p.write_bytes(src)
    spec = importlib.util.spec_from_file_location("preprocess_ffpp_ref", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class MemoParser:
    """Cùng một batch ảnh → cùng kết quả: code cũ và mới dùng chung một lần forward (nhanh gấp đôi trên CPU)."""

    def __init__(self, inner):
        self.inner, self.memo, self.hits = inner, {}, 0

    def parse(self, imgs):
        k = tuple((im.shape, C.hashlib.sha256(np.ascontiguousarray(im)).hexdigest()) for im in imgs)
        if k in self.memo:
            self.hits += 1
        else:
            self.memo[k] = self.inner.parse(imgs)
        return [p.copy() for p in self.memo[k]]


def _tree(d: Path) -> dict:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()}


def check_rep(a, cfg, work: Path) -> int:
    old = load_old(work)
    ff = Path(a.ref) / "ffpp"
    params = json.loads((ff / "params.json").read_text(encoding="utf-8"))
    geo = ffpp_rep.real_geo(pd.read_parquet(ff / "manifest_raw.parquet"))["train"]
    ref = pd.read_parquet(ff / "manifest_aug.parquet")
    targets = {t.tid: t for t in C.ffpp_targets(C.ffpp_videos(cfg))["train"]}
    old_cfg = old.Config(**{f.name: getattr(cfg, f.name) for f in C.dataclasses.fields(cfg)})
    parser = MemoParser(C.BiSeNetParser(cfg.device))
    bad = 0
    for tid in a.tids:
        t, (keep, g) = targets[tid], geo[tid]
        dn, do = work / "new" / tid, work / "old" / tid
        rows, drops = R.build_aug_target(tid, t.real, t.fakes, keep, g, cfg, parser, params, dn)
        o_rows, o_drops = old.build_aug_target(tid, t.real, t.fakes, keep, None, old_cfg, parser, params, do, crop_geo=g)
        fn, fo = _tree(dn), _tree(do)
        diff = [k for k in fo.keys() | fn.keys() if fo.get(k) != fn.get(k)]
        ok = not diff and repr(rows) == repr(o_rows) and drops == o_drops and len(fn) == 2 * len(rows)
        bad += not ok
        print(f"[{tid}] mới so với code tham chiếu: {'TRÙNG' if ok else 'LỆCH'} ({len(rows)} rep, {len(fn)} file, {len(diff)} file lệch)")
        new, ref_ = pd.DataFrame(rows, columns=R.AUG_COLS), ref[ref.tid == tid]
        m = new.merge(ref_, on="path", suffixes=("", "_ref"))
        same_meta = np.logical_and.reduce([m[k] == m[k + "_ref"] for k in AUG_KEYS]) if len(m) else np.array([])
        same_jpg = np.array([(ff / p).read_bytes() == fn[p] for p in m.path])
        dmask = [np.mean(cv2.imread(str(ff / p), 0) != cv2.imread(str(dn / p), 0)) for p in m.mask_path]
        print(f"[{tid}] mới so với ảnh tham chiếu đã lưu: rep {len(new)} / tham chiếu {len(ref_)}, chung {len(m)}; cùng vùng+tham số "
              f"{same_meta.mean():.3f}; JPEG trùng byte {same_jpg.mean():.3f}; pixel mask lệch TB {np.mean(dmask):.5f}, "
              f"lớn nhất {np.max(dmask):.4f}", flush=True)
    print(f"parser dùng chung: {parser.hits}/{len(parser.memo)} batch của code cũ trùng ảnh vào với code mới")
    return int(bad > 0)


def check_detect(a, cfg, work: Path) -> int:
    ref = pd.read_parquet(Path(a.ref) / "ffpp/manifest_raw.parquet")
    det = C.RetinaFaceSBI(cfg.device)
    box = ["crop_x0", "crop_y0", "crop_x1", "crop_y1"]
    vids = {(v.tid, v.method): v for v in C.ffpp_videos(cfg)}
    for tid in a.tids:
        v = vids[tid, a.method]
        new = pd.DataFrame(C.process_raw_video(v, cfg, det, work / "raw").rows)
        ref_ = ref[(ref.video_id == v.video_id) & (ref.method == a.method)]
        m = new.merge(ref_, on="frame_idx", suffixes=("", "_ref"))
        d = np.abs(m[box].to_numpy() - m[[b + "_ref" for b in box]].to_numpy())
        eq = [(Path(a.ref) / "ffpp" / p).read_bytes() == (work / "raw" / p).read_bytes() for p in m.path]
        print(f"[{v.video_id}] frame giữ {len(new)} / tham chiếu {len(ref_)}, chung {len(m)}; hộp trùng "
              f"{(d.max(1) == 0).mean():.3f}, lệch tối đa {d.max()} px; JPEG trùng byte {np.mean(eq):.3f}; "
              f"eye_dist lệch tối đa {np.abs(m.eye_dist - m.eye_dist_ref).max():.2g}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("rep", "detect"))
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--tids", nargs="+", required=True)
    ap.add_argument("--method", default="real")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    C._silence_warnings()
    with tempfile.TemporaryDirectory(prefix="check_ref_") as w:
        cfg = C.Config(data_root=a.data, out_root=Path(w) / "out", splits_dir=C.HERE / "ffpp_splits", device=a.device)
        return (check_rep if a.what == "rep" else check_detect)(a, cfg, Path(w))


if __name__ == "__main__":
    sys.exit(main())
