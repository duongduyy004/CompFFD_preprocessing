"""Cây FF++/Celeb-DF tổng hợp có kết cấu và các ca khó, cùng detector/parser giả phụ thuộc nội dung ảnh.

Dùng cho `test_golden.py`: đầu ra của pipeline trên cây này phải trùng từng byte với code tham chiếu
(tag `preprocessing_v2_monolith`). `golden.json` = SHA-256 đầu ra của code trong tag đó. Đổi cây test, OpenCV hoặc
hệ điều hành thì sinh lại (lấy code cũ từ git, không dùng code hiện tại):

  python _golden_tree.py --write"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from _synth import E2E_SPLITS, parse_map, write_splits

SIZE, N = 160, 40
DIRS = {"DF": "Deepfakes", "F2F": "Face2Face", "FS": "FaceSwap", "NT": "NeuralTextures", "FSh": "FaceShifter"}
# vùng (y0, y1, x0, x1) bị fake sửa: mắt, mũi, miệng, cả mặt
PATCH = {"DF": [(30, 120, 40, 125)], "F2F": [(92, 112, 55, 105)], "FS": [(45, 70, 45, 115), (70, 92, 70, 92)],
         "NT": [(95, 110, 60, 100)], "FSh": [(35, 118, 45, 120)]}


def _write(path: Path, frames: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    if not vw.isOpened():
        raise RuntimeError("OpenCV không ghi được mp4")
    for f in frames:
        vw.write(f)
    vw.release()


def _real(seed: int, n: int = N, ramp: int = 2) -> list:
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(30, 140, (10, 10, 3), dtype=np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    return [np.clip(base.astype(int) + ramp * i, 0, 255).astype(np.uint8) for i in range(n)]


def _fake(real: list, m: str, seed: int) -> list:
    rng = np.random.default_rng(seed)
    tex = cv2.resize(rng.integers(-45, 46, (20, 20, 3)).astype(np.float32), (SIZE, SIZE))
    amp = np.zeros((SIZE, SIZE, 1), np.float32)
    for y0, y1, x0, x1 in PATCH[m]:
        amp[y0:y1, x0:x1] = 1
    if m == "NT":  # sửa nhẹ, đậm dần theo frame: sinh ca no_mask / small_mask / invisible
        gain = [0.10 + 0.8 * i / len(real) for i in range(len(real))]
    else:
        gain = [1.0] * len(real)
    tint = rng.integers(-1, 2, 3) * 1.5  # sai khác nén/màu ở nền: misaligned_thr > 0
    return [np.clip(f + tex * amp * g + tint, 0, 255).astype(np.uint8) for f, g in zip(real, gain)]


def build_tree(root: Path) -> SimpleNamespace:
    root = Path(root)
    data, splits, celeb, out = root / "data", root / "splits", root / "celeb", root / "out"
    write_splits(splits, **E2E_SPLITS)
    k = 0
    for pairs in E2E_SPLITS.values():
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                k += 1
                real = _real(k + 40, ramp=0) if x == "001" else _real(k)  # 001: cảnh tĩnh, để lệch nền không bị tính là lệch pha
                _write(data / "original" / f"{x}.mp4", real)
                for j, (m, d) in enumerate(DIRS.items()):
                    p = data / d / f"{x}_{y}.mp4"
                    fk = _fake(real, m, 1000 * k + j)
                    if m == "F2F":
                        fk = [f[:, 4:-4] for f in fk]  # khung fake hẹp hơn real 8 px
                    if m == "NT" and x in ("000", "100"):
                        fk = fk[:30]  # fake ngắn hơn real
                    if m == "DF" and x == "002":
                        fk = _fake(_real(k, N + 3)[3:], m, 1000 * k + j)  # lệch pha 3 frame
                    if m == "FS" and x == "001":
                        wave = 45 * np.sign(np.sin(np.arange(SIZE) / 6))[None, :, None]
                        fk = [np.clip(f + wave, 0, 255).astype(np.uint8) for f in fk]  # lệch nền
                    if m == "FSh" and x in ("003", "101", "200"):
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(f"hong {x}".encode())  # video hỏng (nội dung khác nhau: chốt SHA-256)
                    else:
                        _write(p, fk)
    names = []
    for i in range(3):
        real = _real(500 + i, N if i else 6)  # video đầu chỉ 6 frame: keep-all vẫn phải giữ
        for lab, rel, fr in ((1, f"Celeb-real/id{i}_0000.mp4", real),
                             (0, f"Celeb-synthesis/id{i}_id9_0000.mp4", _fake(real, "DF", 600 + i))):
            _write(celeb / rel, fr)
            names.append(f"{lab} {rel}")
    (celeb / "List_of_testing_videos.txt").write_text("\n".join(names[::-1]) + "\n", encoding="utf-8")
    cfg = {"data_root": data, "out_root": out, "splits_dir": splits, "celebdf_root": celeb}
    cfgp = root / "cfg.yaml"
    cfgp.write_text("".join(f"{a}: '{Path(b).as_posix()}'\n" for a, b in cfg.items())
                    + "device: cpu\nn_candidates: 16\nn_keep: 8\nmin_keep: 4\nmin_face_px: 60\n", encoding="utf-8")
    return SimpleNamespace(root=root, cfg=cfgp, out=out)


def _key(im: np.ndarray) -> int:
    return int(im[::7, ::7].astype(np.int64).sum())


class GoldenDet:
    """Hộp và landmark SỐ NGUYÊN như RetinaFace 0.0.7, đổi theo ảnh; có ca không mặt, hai mặt, mặt nhỏ, xoay."""

    def __init__(self, face_cls):
        self.F = face_cls

    def _face(self, x, y, w, h, tilt, nose=0):
        k = [[x + .3 * w, y + .4 * h], [x + .7 * w, y + .4 * h + tilt], [x + .5 * w + nose, y + .6 * h],
             [x + .35 * w, y + .8 * h], [x + .65 * w, y + .8 * h]]
        return self.F(np.array([x, y, x + w, y + h], np.float32), 0.99, np.array(k, int).astype(np.float32))

    def detect_batch(self, imgs):
        res = []
        for im in imgs:
            k = _key(im)
            a, b, c = k % 7, k // 7 % 5, k // 35 % 11
            f = [self._face(28 + a, 24 + b, 92 + b, 98 + a, a - 3, nose=60 if c == 3 else 0)]
            if c == 0:
                f = []
            elif c == 1:
                f.append(self._face(10, 10, 70, 70, 0))
            elif c == 2:
                f = [self._face(50, 50, 40, 40, 1)]
            res.append(f)
        return res


class GoldenParser:
    """Bản đồ nhãn cố định, dịch vài pixel theo ảnh, đôi khi có tóc che một phần mặt."""

    def __init__(self):
        self.p = parse_map()

    def parse(self, imgs):
        res = []
        for im in imgs:
            k = _key(im)
            p = np.roll(self.p, (k % 3 - 1, k // 3 % 3 - 1), (0, 1))
            if k // 9 % 4 == 0:
                p = p.copy()
                p[10:40, 40:90] = 17
            res.append(cv2.resize(p, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST))
        return res


def params_core(ff: Path) -> dict:
    d = json.loads((ff / "params.json").read_text(encoding="utf-8"))
    return {k: d[k] for k in ("tau", "misaligned_thr", "min_mask_frac", "min_mask_frac_rule_met", "n_val_targets",
                              "fallback")}


GOLDEN = Path(__file__).with_name("golden.json")


def env() -> dict:
    """Video tổng hợp và JPEG phụ thuộc codec: golden chỉ so được trong cùng môi trường này."""
    return {"opencv": cv2.__version__, "os": platform.system(), "machine": platform.machine()}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tree_digest(d: Path) -> dict:
    """Số file và SHA-256 của mọi (đường dẫn, nội dung) dưới d."""
    fs = sorted((p.relative_to(d).as_posix(), _sha(p.read_bytes())) for p in Path(d).rglob("*") if p.is_file())
    return {"n": len(fs), "sha256": _sha("\n".join(f"{a} {b}" for a, b in fs).encode())}


def table_digest(df: pd.DataFrame) -> dict:
    """SHA-256 nội dung bảng, tính cả thứ tự cột và dòng (float ghi đủ chữ số)."""
    return {"n": len(df), "sha256": _sha(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))}


def digests(ff: Path, celeb: Path, drops: pd.DataFrame) -> dict:
    """`drops` = drops raw và rep gộp lại (bản cũ một file, bản mới hai file)."""
    raw = pd.read_parquet(ff / "manifest_raw.parquet")
    return {"raw": tree_digest(ff / "raw"), "aug": tree_digest(ff / "aug"), "celebdf": tree_digest(celeb / "test"),
            "manifest_raw": table_digest(raw.assign(eye_dist=raw.eye_dist.round(3))),  # bản tham chiếu ghi float32
            "manifest_aug": table_digest(pd.read_parquet(ff / "manifest_aug.parquet")),
            "drops_raw": table_digest(drops[drops.kind == ""]), "drops_rep": table_digest(drops[drops.kind == "rep"]),
            "celebdf_manifest": table_digest(pd.read_parquet(celeb / "manifest.parquet")),
            "celebdf_drops": table_digest(pd.read_parquet(celeb / "drops.parquet")), "params": params_core(ff)}


def write_golden() -> None:
    from check_reference import TAG, load_old
    with tempfile.TemporaryDirectory(prefix="golden_") as w:
        t = build_tree(Path(w))
        old = load_old(Path(w))
        rc = old.main(["--config", str(t.cfg), "--no-progress", "--celebdf-keep-all"], det=GoldenDet(old.FaceDet),
                      parser=GoldenParser())
        if rc != 0:
            raise RuntimeError(f"code tham chiếu trả mã {rc}")
        ff = t.out / "ffpp"
        d = digests(ff, t.out / "celebdf_full", pd.read_parquet(ff / "drops.parquet"))
    GOLDEN.write_text(json.dumps({"source": TAG, "env": env(), "digests": d}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit(__doc__)
    write_golden()
