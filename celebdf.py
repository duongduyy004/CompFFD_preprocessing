"""Script 3/3 — Celeb-DF v2 (chỉ đánh giá): crop mặt cho đủ 518 video của List_of_testing_videos.txt.

Lọc frame "keep-all" (quyết định 18/12/2026): chỉ yêu cầu detect được mặt (bỏ second_face, small_face, yaw,
min_keep) để không mất video khó. n_candidates, n_keep, crop giữ như FF++. Chỉ cần RetinaFace.
Độc lập với FF++ (không đọc params.json, chạy trước hay sau FF++ đều được).

Đầu ra (<out_root>/celebdf/): test/{real,fake}/<video_id>/<frame:05d>.jpg, manifest.parquet, drops.parquet,
summary.md, _state/.

Không tái sử dụng: như ffpp_raw.py (config/code đổi → từ chối, dùng --fresh).
Chạy:  python celebdf.py --config config.yaml --workers 4 [--fresh]
Mã thoát: 0 ổn; 1 có video lỗi / worker crash; 2 chốt kiểm hỏng.
Trạng thái: chưa chạy thử trên Celeb-DF/GPU.
"""
from __future__ import annotations

import dataclasses
import shutil
import sys
from pathlib import Path

import pandas as pd

import common as C

STAGE = "celebdf"
CODE_FILES = ("common.py", "celebdf.py")
CELEB_LIST = "List_of_testing_videos.txt"
CELEB_EXPECTED_VIDEOS = 518
# Chỉ còn điều kiện "detect được ít nhất một mặt" (không có thì không crop được).
KEEP_ALL_OVERRIDES = {"second_face_ratio": 1e9, "min_face_px": 0, "max_yaw_deg": 1e9, "min_keep": 1}


def celeb_dir(cfg: C.Config) -> Path:
    return Path(cfg.out_root) / "celebdf"


def state_dir(cfg: C.Config) -> Path:
    return celeb_dir(cfg) / "_state"


def outputs(cfg: C.Config) -> list[Path]:
    d = celeb_dir(cfg)
    return [d / "test", d / "manifest.parquet", d / "drops.parquet", d / "summary.md"]


def stamp(cfg: C.Config, list_sha: str) -> dict:
    return {"stage": STAGE, "config_sha256": C.fields_sha256(cfg, C.CELEB_FIELDS),
            "overrides": KEEP_ALL_OVERRIDES, "list_sha256": list_sha, "code_sha256": C.code_sha256(*CODE_FILES)}


def parse_celebdf_list(path: Path, root: Path) -> list[C.Video]:
    """Đọc List_of_testing_videos.txt: mỗi dòng "<nhãn> <đường_dẫn_tương_đối>".

    Nhãn theo thư mục (`*-real` → real/0, `Celeb-synthesis` → fake/1). Nhãn file khớp hết hoặc đảo hết → nhận
    (quy ước nhãn file chưa kiểm chứng); lẫn lộn hoặc sai format → ValueError."""
    vids, agree = [], []
    for ln, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2 or parts[0] not in ("0", "1"):
            raise ValueError(f"{path}:{ln}: dòng không đúng dạng '<0|1> <đường_dẫn>': {line!r}")
        rel = parts[1].replace("\\", "/")
        top = rel.split("/", 1)[0]
        if top.endswith("-real"):
            folder = 0
        elif top == "Celeb-synthesis":
            folder = 1
        else:
            raise ValueError(f"{path}:{ln}: thư mục lạ {top!r} (cần *-real hoặc Celeb-synthesis)")
        agree.append(int(parts[0]) == folder)
        vid = rel.rsplit(".", 1)[0].replace("/", "__")
        vids.append(C.Video(vid, vid, "test", "real" if folder == 0 else "fake", Path(root) / rel))
    if not vids:
        raise ValueError(f"{path}: danh sách rỗng")
    if any(agree) and not all(agree):
        raise ValueError(f"{path}: nhãn trong file lẫn lộn so với nhãn theo thư mục "
                         f"({sum(agree)} khớp, {len(agree) - sum(agree)} ngược)")
    ids = [v.video_id for v in vids]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: video_id lặp")
    return vids


def _files(cfg: C.Config, v: C.Video) -> dict:
    d = state_dir(cfg)
    return {"raw": d / f"{v.video_id}.parquet", "drops": d / f"{v.video_id}_drops.parquet",
            "done": d / f"{v.video_id}.done"}


def clean_video(v: C.Video, cfg: C.Config, st: dict) -> None:
    shutil.rmtree(celeb_dir(cfg) / "test" / v.method / v.video_id, ignore_errors=True)
    for p in _files(cfg, v).values():
        p.unlink(missing_ok=True)


def run_video(v: C.Video, cfg: C.Config, st: dict, models: C.Models) -> None:
    r = C.process_raw_video(v, cfg, models.det, celeb_dir(cfg), dataset="celebdf")
    f = _files(cfg, v)
    C._write_parquet(f["raw"], r.rows, C.CELEB_COLS)
    C._write_parquet(f["drops"], r.drops, C.DROP_COLS)
    C.write_done(f["done"], st)


def run(cfg: C.Config, models: C.Models, *, limit=None, workers=1, fresh=False, retry_failed=False,
        progress=True, show_warnings=False) -> list:
    if cfg.celebdf_root is None:
        raise ValueError("celebdf.py cần celebdf_root trong config")
    cfg = dataclasses.replace(cfg, **KEEP_ALL_OVERRIDES)
    root = Path(cfg.celebdf_root)
    lst = root / CELEB_LIST
    vids = parse_celebdf_list(lst, root)
    if limit is not None:
        vids = vids[:limit]
    cd = celeb_dir(cfg)
    st = stamp(cfg, C._sha256_file(lst))
    C.stage_begin(state_dir(cfg), st, outputs(cfg), fresh)
    units = [C.Unit(v.video_id, run_video, (v, cfg, st), clean_video, _files(cfg, v)["done"],
                    state_dir(cfg) / "errors" / f"{v.video_id}.json", st) for v in vids]
    errors = C.run_units(units, workers, models, retry_failed, STAGE, progress, show_warnings)
    done = [v for v in vids if C.unit_done(_files(cfg, v)["done"], st)]
    man = C._concat_parquets([_files(cfg, v)["raw"] for v in done], C.CELEB_COLS)
    drops = C._concat_parquets([_files(cfg, v)["drops"] for v in done], C.DROP_COLS)
    if len(man):
        man = man.sort_values(["video_id", "frame_idx"]).reset_index(drop=True)
    C._write_parquet(cd / "manifest.parquet", man, C.CELEB_COLS)
    C._write_parquet(cd / "drops.parquet", drops, C.DROP_COLS)
    n_vid = int(man["video_id"].nunique()) if len(man) else 0
    L = ["# Tóm tắt Celeb-DF (chỉ đánh giá, keep-all)", "",
         f"Video trong danh sách (sau --limit): {len(vids)}; xong: {len(done)}; có frame: {n_vid}; lỗi: {len(errors)}",
         ""]
    if limit is None and n_vid != CELEB_EXPECTED_VIDEOS:
        L += [f"**CẢNH BÁO: chỉ có {n_vid}/{CELEB_EXPECTED_VIDEOS} video có frame giữ lại.**", ""]
        print(f"[cảnh báo] Celeb-DF: {n_vid}/{CELEB_EXPECTED_VIDEOS} video có frame", file=sys.stderr)
    L += ["## Frame giữ theo source_dir × label", ""]
    L.append(C._md_table(man.groupby(["source_dir", "label"]).agg(videos=("video_id", "nunique"),
                                                                  frames=("path", "size")) if len(man) else None))
    L += ["## Loại bỏ theo level / reason / method", "", C._md_table(C._counts(drops, ["level", "reason", "method"]))]
    L += ["## Video lỗi", "", (", ".join(sorted(errors)) if errors else "_(không có)_"), ""]
    C._write_text(cd / "summary.md", "\n".join(L))
    C.stage_finish(state_dir(cfg), {"errors": sorted(errors), "limit": limit, "n_videos_with_frames": n_vid,
                                    **C.provenance()})
    return errors


def main(argv=None, *, det=None) -> int:
    ap = C.common_args("Celeb-DF v2: crop mặt cho 518 video test (script 3/3).")
    ap.add_argument("--det-batch", type=int, default=4, help="số frame mỗi lần forward RetinaFace (OOM thì giảm)")
    a = ap.parse_args(argv)
    cfg = C.cli_setup(a)
    C.check_workers_injected(a.workers, det)
    models = C.Models(cfg.device, need_det=True, det=det, det_batch=a.det_batch)
    return C.cli_run(lambda: run(cfg, models, limit=a.limit, workers=a.workers, fresh=a.fresh,
                                 retry_failed=a.retry_failed, progress=not a.no_progress,
                                 show_warnings=a.show_warnings))


if __name__ == "__main__":
    sys.exit(main())
