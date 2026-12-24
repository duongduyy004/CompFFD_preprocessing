"""Phần dùng chung của dfd.py, uadfv.py, wilddeepfake.py: bộ đánh giá cross-dataset (chỉ để đánh giá, không train).

Đầu ra (<--out>/): test/{real,fake}/<video_id>/<frame:05d>.jpg, manifest.parquet (như celebdf, thêm cột `cluster` dùng
cho bootstrap), drops.parquet, summary.md, _state/. Có --zip thì thêm <--out>/<tên bộ>.zip để đưa lên Drive.
Video: chọn frame và crop giống hệt celebdf.py (48 ứng viên, tối đa 32 frame, mặt lớn nhất mỗi frame, keep-all).
Mã thoát: 0 ổn; 1 có video lỗi / worker crash; 2 chốt kiểm hỏng.
Trạng thái: chưa chạy thử trên dữ liệu thật (mới test bằng dữ liệu tổng hợp).
"""
from __future__ import annotations

import dataclasses
import os
import shutil
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

import common as C
from celebdf import KEEP_ALL_OVERRIDES

CODE_FILES = ("common.py", "celebdf.py", "cross_common.py")
COLS = [*C.CELEB_COLS, "cluster"]


@dataclasses.dataclass(frozen=True)
class Item:
    video: C.Video
    cluster: str
    images: tuple = ()  # chuỗi ảnh có sẵn: ((frame_idx, tên ảnh), ...); video.path là file tar hoặc thư mục


@dataclasses.dataclass(frozen=True)
class Spec:
    name: str  # tên thư mục kết quả, cũng là tên dùng trong detector/configs/cross_test.yaml
    script: str
    src: str
    out: str
    lister: Callable[[Path], list]
    n_total: int
    n_real_fake: tuple | None = None
    crop: bool = True  # False: ảnh mặt có sẵn, không detect/crop


# ---------------- Danh sách video ----------------


def item(group: str, stem: str, fake: bool, path: Path, cluster: str, **kw) -> Item:
    vid = f"{group}__{stem}"
    return Item(C.Video(vid, vid, "test", "fake" if fake else "real", Path(path)), cluster, **kw)


def list_videos(src: Path) -> list[tuple[str, Path]]:
    """Mọi .mp4 dưới thư mục `src`, ở mọi độ sâu: (đường dẫn tương đối posix, path)."""
    out = [(p.relative_to(src).as_posix(), p) for p in Path(src).rglob("*")
           if p.suffix.lower() == ".mp4" and p.is_file() and not p.name.startswith(".")]
    if not out:
        raise C.GateError(f"không thấy video .mp4 trong {src}")
    return sorted(out)


def check_items(spec: Spec, items: list[Item], allow_count: bool) -> None:
    dup = [v for v, n in Counter(i.video.video_id for i in items).items() if n > 1]
    if dup:
        raise C.GateError(f"video_id lặp: {dup[:5]}")
    n = Counter(i.video.method for i in items)
    if not n["real"] or not n["fake"]:
        raise C.GateError(f"{spec.name}: cần cả real và fake, đang có {dict(n)}")
    if len(items) != spec.n_total or (spec.n_real_fake and (n["real"], n["fake"]) != spec.n_real_fake):
        msg = (f"{spec.name}: có {n['real']} real + {n['fake']} fake = {len(items)} video, bộ chuẩn có {spec.n_total}"
               + (" ({} real + {} fake)".format(*spec.n_real_fake) if spec.n_real_fake else ""))
        if not allow_count:
            raise C.GateError(msg + ". Kiểm lại dữ liệu tải về; chấp nhận số khác thì thêm --allow-count")
        print(f"[cảnh báo] {msg}", file=sys.stderr)


# ---------------- Chạy ----------------


def _files(d: Path, v: C.Video) -> dict:
    s = d / "_state"
    return {"raw": s / f"{v.video_id}.parquet", "drops": s / f"{v.video_id}_drops.parquet", "done": s / f"{v.video_id}.done"}


def clean_video(v: C.Video, cfg: C.Config, d: Path, st: dict, *_) -> None:
    shutil.rmtree(d / "test" / v.method / v.video_id, ignore_errors=True)
    for p in _files(d, v).values():
        p.unlink(missing_ok=True)


def _save(v: C.Video, d: Path, st: dict, rows: list, drops: list) -> None:
    f = _files(d, v)
    C._write_parquet(f["raw"], rows, C.CELEB_COLS)
    C._write_parquet(f["drops"], drops, C.DROP_COLS)
    C.write_done(f["done"], st)


def run_video(v: C.Video, cfg: C.Config, d: Path, st: dict, models: C.Models) -> None:
    r = C.process_raw_video(v, cfg, models.det, d, dataset="celebdf")
    _save(v, d, st, r.rows, r.drops)


def _read_images(path: Path, names: list[str]):
    if path.is_dir():
        for n in names:
            yield (path / n).read_bytes()
    else:
        with tarfile.open(path, "r:*") as fh:
            for n in names:
                yield fh.extractfile(n).read()


def run_sequence(v: C.Video, cfg: C.Config, d: Path, st: dict, images: tuple, models: C.Models) -> None:
    """Ảnh mặt có sẵn, không detect. Ảnh không giải mã được là lỗi của đơn vị (không âm thầm bỏ)."""
    rows, pick = [], C.keep_evenly(list(images), cfg.n_keep)
    for (f, name), data in zip(pick, _read_images(v.path, [n for _, n in pick])):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"không giải mã được {name} trong {v.path}")
        h, w = img.shape[:2]
        rel = Path("test") / v.method / v.video_id / f"{f:05d}.jpg"
        C.save_img(d / rel, img, cfg.jpeg_quality)
        rows.append({"path": rel.as_posix(), "label": int(v.method == "fake"), "source_dir": v.video_id.split("__", 1)[0],
                     "video_id": v.video_id, "frame_idx": f, "crop_x0": 0, "crop_y0": 0, "crop_x1": w, "crop_y1": h,
                     "src_w": w, "src_h": h, "det_score": float("nan"), "face_px": float(min(w, h)),
                     "yaw": float("nan"), "w": w, "h": h, "jpeg_q": cfg.jpeg_quality})
    _save(v, d, st, rows, [])


def _limit(items: list[Item], k: int | None) -> list[Item]:
    """K video đầu của MỖI nhãn, để bản chạy thử có cả real và fake."""
    if k is None:
        return items
    return [i for m in ("real", "fake") for i in [x for x in items if x.video.method == m][:k]]


def write_summary(d: Path, spec: Spec, items: list[Item], man: pd.DataFrame, drops: pd.DataFrame, errors: list) -> None:
    note = "keep-all, mặt lớn nhất mỗi frame" if spec.crop else "ảnh mặt có sẵn của bộ dữ liệu, không detect/crop lại"
    have = set(man.video_id)
    rows = []
    for m in ("real", "fake"):
        sub = [i for i in items if i.video.method == m]
        rows.append({"nhãn": m, "video": len(sub), "có frame": sum(i.video.video_id in have for i in sub),
                     "frame": int((man.label == (m == "fake")).sum()), "cluster": len({i.cluster for i in sub})})
    L = [f"# Tóm tắt {spec.name} (chỉ đánh giá; {note})", "", C._md_table(pd.DataFrame(rows)),
         "Video không có frame nào (không detect được mặt hoặc không đọc được) không được chấm; phải ghi số này khi báo cáo.",
         "", "## Loại bỏ theo level / reason / method", "", C._md_table(C._counts(drops, ["level", "reason", "method"])),
         "## Video lỗi", "", (", ".join(sorted(errors)) if errors else "_(không có)_"), ""]
    C._write_text(d / "summary.md", "\n".join(L))


def run(cfg: C.Config, models: C.Models, spec: Spec, src: Path, out: Path, *, limit=None, workers=1, fresh=False,
        retry_failed=False, allow_count=False, progress=True, show_warnings=False) -> list:
    d, name = Path(out), spec.name
    cfg = dataclasses.replace(cfg, out_root=Path(out), **KEEP_ALL_OVERRIDES)
    C.refuse_foreign_root(cfg)
    if any((d / x).exists() for x in ("ffpp", "celebdf")):
        raise C.GateError(f"{out} có dữ liệu FF++/Celeb-DF; dùng một thư mục --out riêng cho dữ liệu đánh giá")
    if not Path(src).is_dir():
        raise C.GateError(f"không thấy thư mục nguồn {src} (sửa SRC trong {spec.script} hoặc dùng --src)")
    items = spec.lister(Path(src))
    check_items(spec, items, allow_count)
    n_all, items = len(items), _limit(items, limit)
    models.preflight(workers)
    crop_cfg = {k: C.config_json(cfg)[k] for k in (("n_keep", "jpeg_quality") if not spec.crop else C.CELEB_FIELDS)}
    st = {"stage": f"cross/{name}", "config_sha256": C.fields_sha256(cfg, C.CELEB_FIELDS),
          "overrides": KEEP_ALL_OVERRIDES, "src": str(src), "code_sha256": C.code_sha256(*CODE_FILES, spec.script)}
    outputs = [d / "test", d / "manifest.parquet", d / "drops.parquet", d / "summary.md", d / f"{name}.zip"]
    state = d / "_state"
    C.stage_begin(state, st, outputs, fresh)
    (state / "complete.json").unlink(missing_ok=True)
    units = [C.Unit(i.video.video_id, run_sequence if i.images else run_video,
                    (i.video, cfg, d, st, i.images) if i.images else (i.video, cfg, d, st), clean_video,
                    _files(d, i.video)["done"], state / "errors" / f"{i.video.video_id}.json", st) for i in items]
    errors = C.run_units(units, workers, models, retry_failed, name, progress, show_warnings)
    done = [i for i in items if C.unit_done(_files(d, i.video)["done"], st)]
    man = C._concat_parquets([_files(d, i.video)["raw"] for i in done], C.CELEB_COLS)
    man["cluster"] = man.video_id.map({i.video.video_id: i.cluster for i in done})
    drops = C._concat_parquets([_files(d, i.video)["drops"] for i in done], C.DROP_COLS)
    C._write_parquet(d / "manifest.parquet", man[COLS], COLS)
    C._write_parquet(d / "drops.parquet", drops, C.DROP_COLS)
    write_summary(d, spec, items, man, drops, errors)
    n = Counter(i.video.method for i in items)
    C.stage_finish(state, {"dataset": name, "errors": sorted(errors), "limit": limit, "n_listed": n_all,
                           "n_real": n["real"], "n_fake": n["fake"], "n_videos_with_frames": int(man.video_id.nunique()),
                           "crop_config": crop_cfg, "manifest_sha256": C._sha256_file(d / "manifest.parquet"),
                           **C.provenance()})
    print((d / "summary.md").read_text(encoding="utf-8"))
    return errors


def pack(d: Path, name: str) -> Path:
    """Ảnh + manifest + complete.json thành <d>/<name>.zip (không nén: JPEG không nén thêm được)."""
    z = d / f"{name}.zip"
    man = pd.read_parquet(d / "manifest.parquet")
    tmp = z.with_name(z.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as fh:
        for rel in ("manifest.parquet", "drops.parquet", "summary.md", "_state/complete.json", *man.path):
            fh.write(d / rel, f"{name}/{rel}")
    os.replace(tmp, z)
    print(f"Đã đóng gói {z} ({z.stat().st_size / 2**30:.2f} GiB, {len(man)} ảnh)")
    return z


def main(spec: Spec, argv=None, *, det=None) -> int:
    ap = C.common_args(f"Tạo bộ đánh giá {spec.name}.")
    ap.add_argument("--src", type=Path, default=Path(spec.src), help=f"thư mục nguồn (mặc định {spec.src})")
    ap.add_argument("--out", type=Path, default=Path(spec.out), help=f"thư mục kết quả (mặc định {spec.out})")
    ap.add_argument("--allow-count", action="store_true", help="chấp nhận số video khác bộ chuẩn")
    ap.add_argument("--zip", action="store_true", help="xong và không lỗi thì đóng gói <out>/<tên bộ>.zip để đưa lên Drive")
    a = ap.parse_args(argv)
    if a.zip and a.limit is not None:
        ap.error("--zip không dùng với --limit (bản chạy thử không được đem đi chấm)")
    cfg = C.cli_setup(a)
    C.check_workers_injected(a.workers, det)
    models = C.Models(cfg.device, need_det=spec.crop, det=det)
    rc = C.cli_run(lambda: run(cfg, models, spec, a.src, a.out, limit=a.limit, workers=a.workers, fresh=a.fresh,
                               retry_failed=a.retry_failed, allow_count=a.allow_count, progress=not a.no_progress,
                               show_warnings=a.show_warnings))
    if rc == 0 and a.zip:
        pack(a.out, spec.name)
    return rc
