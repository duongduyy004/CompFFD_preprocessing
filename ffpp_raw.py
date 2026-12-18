"""Script 1/3 — FF++ raw: crop mặt cho mọi video FF++ (real + 5 method; train/val/test).

Mỗi video: n_candidates frame cách đều (đọc một lượt decode) → RetinaFace (batch) → chọn ≤ n_keep frame →
crop SBI → JPEG kích thước gốc. Chỉ cần RetinaFace (không cần BiSeNet).

Đầu ra (<out_root>/ffpp/):
  raw/{split}/{method}/{video_id}/{frame:05d}.jpg
  manifest_raw.parquet, drops.parquet (kind ""), summary_raw.md, _state_raw/

Không tái sử dụng: lần chạy mới trên out_root đã có raw của config/code khác bị từ chối; dùng --fresh để xóa và
chạy lại từ đầu. Cùng config/code: chạy tiếp lần bị ngắt. Chạy xong mới chạy `ffpp_rep.py`.

Chạy:  python ffpp_raw.py --config config.yaml --workers 4 [--fresh] [--det-batch 4]
Mã thoát: 0 ổn; 1 có video lỗi / worker crash; 2 chốt kiểm hỏng.
Trạng thái: chưa chạy thử trên FF++/GPU.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

import common as C

STAGE = "ffpp_raw"
CODE_FILES = ("common.py", "ffpp_raw.py")


def ffpp_dir(cfg: C.Config) -> Path:
    return Path(cfg.out_root) / "ffpp"


def state_dir(cfg: C.Config) -> Path:
    return ffpp_dir(cfg) / "_state_raw"


def outputs(cfg: C.Config) -> list[Path]:
    ff = ffpp_dir(cfg)
    return [ff / "raw", ff / "manifest_raw.parquet", ff / "drops.parquet", ff / "summary_raw.md"]


def stamp(cfg: C.Config) -> dict:
    return {"stage": STAGE, "config_sha256": C.fields_sha256(cfg, C.RAW_FIELDS),
            "splits": C._sha_json(C.load_splits(cfg.splits_dir)), "code_sha256": C.code_sha256(*CODE_FILES)}


def _files(cfg: C.Config, v: C.Video) -> dict:
    d = state_dir(cfg) / v.split / v.method
    return {"raw": d / f"{v.video_id}.parquet", "drops": d / f"{v.video_id}_drops.parquet",
            "done": d / f"{v.video_id}.done"}


def clean_video(v: C.Video, cfg: C.Config, st: dict) -> None:
    shutil.rmtree(ffpp_dir(cfg) / "raw" / v.split / v.method / v.video_id, ignore_errors=True)
    for p in _files(cfg, v).values():
        p.unlink(missing_ok=True)


def run_video(v: C.Video, cfg: C.Config, st: dict, models: C.Models) -> None:
    r = C.process_raw_video(v, cfg, models.det, ffpp_dir(cfg))
    f = _files(cfg, v)
    C._write_parquet(f["raw"], r.rows, C.RAW_COLS)
    C._write_parquet(f["drops"], r.drops, C.DROP_COLS)
    C.write_done(f["done"], st)


def raw_checks(man_raw: pd.DataFrame, cfg: C.Config, video_hashes: dict) -> None:
    """Chốt kiểm raw: video_id/tid không nằm ở hai split; không có video trùng SHA-256 giữa các split."""
    if len(man_raw):
        for col in ("video_id", "tid"):
            n = man_raw.groupby(col)["split"].nunique()
            bad = sorted(n[n > 1].index)
            if bad:
                raise C.GateError(f"{col} xuất hiện ở nhiều split: {bad[:10]}")
    if video_hashes:
        splits = C.load_splits(cfg.splits_dir)
        by: dict = {}
        for p, h in video_hashes.items():
            sp = splits.get(Path(p).stem.partition("_")[0])  # split theo id target (a của a_b)
            if sp is not None:
                by.setdefault(h, []).append((sp, str(p)))
        bad = [v for v in by.values() if len({sp for sp, _ in v}) > 1]
        if bad:
            raise C.GateError(f"sha256 trùng giữa các split ({len(bad)} nhóm), ví dụ: {bad[0][:4]}")


def _real_keys(man_raw: pd.DataFrame, split: str) -> dict:
    sub = man_raw[(man_raw.split == split) & (man_raw.label == 0)]
    return {f"{v}/{int(f)}": p for v, f, p in zip(sub.video_id, sub.frame_idx, sub.path)}


def write_summary(ff: Path, man_raw, drops, near, errors, counts, cfg, gate_failed=None) -> None:
    L = [f"GATE FAILED: {gate_failed}", ""] if gate_failed else []
    L += ["# Tóm tắt FF++ raw", "", "## Số video nguồn theo method", "", C._md_table(pd.DataFrame([counts]))]
    L += ["## Frame giữ theo split × method", ""]
    L.append(C._md_table(man_raw.groupby(["split", "method"]).agg(videos=("video_id", "nunique"),
                                                                    frames=("path", "size"))
                         if len(man_raw) else None))
    L += ["## Loại bỏ theo level / reason / split", "", C._md_table(C._counts(drops, ["level", "reason", "split"]))]
    vp: dict = {}
    for ka, kb, h in near:
        k = (ka.split("/")[0], kb.split("/")[0])
        vp[k] = min(h, vp.get(k, 99))
    L += [f"## Cặp pHash gần nhau train–test (crop real, Hamming ≤ {cfg.phash_max_hamming}; chỉ báo cáo)", "",
          f"{len(near)} cặp frame, {len(vp)} cặp video.", ""]
    L.append(C._md_table(pd.DataFrame([{"train_video": a, "test_video": b, "min_hamming": h}
                                       for (a, b), h in sorted(vp.items())])))
    L += ["## Video lỗi", "", (", ".join(sorted(errors)) if errors else "_(không có)_"), ""]
    C._write_text(ff / "summary_raw.md", "\n".join(L))


def run(cfg: C.Config, models: C.Models, *, limit=None, workers=1, fresh=False, retry_failed=False,
        progress=True, show_warnings=False) -> list:
    ff = ffpp_dir(cfg)
    vids = C.ffpp_videos(cfg)
    counts = C.video_counts(vids)
    targets = C.ffpp_targets(vids)
    no_real = [t.tid for s in C.SPLITS for t in targets[s] if t.real is None]
    if no_real:
        raise C.GateError(f"tid thiếu video real {C.REAL_DIR}/<tid>.mp4: {no_real[:10]}")
    if limit is not None:
        targets = {s: ts[:limit] for s, ts in targets.items()}
    sel = [v for s in C.SPLITS for t in targets[s] for v in [t.real, *(t.fakes[m] for m in sorted(t.fakes))]]
    print(f"[{STAGE}] video: " + ", ".join(f"{m}={n}" for m, n in counts.items())
          + (f" (--limit {limit}: {len(sel)} video)" if limit is not None else ""), file=sys.stderr)

    st = stamp(cfg)
    sd = state_dir(cfg)
    C.stage_begin(sd, st, outputs(cfg), fresh)
    (sd / "complete.json").unlink(missing_ok=True)
    # SHA-256 video (đọc đĩa) chạy nền trong lúc GPU detect
    bg = C.start_bg(C.video_sha256s, [v.path for v in sel], sd / "sha256.json")
    units = [C.Unit(f"{v.method}/{v.video_id}", run_video, (v, cfg, st), clean_video, _files(cfg, v)["done"],
                    sd / "errors" / f"{v.method}__{v.video_id}.json", st) for v in sel]
    errors = C.run_units(units, workers, models, retry_failed, STAGE, progress, show_warnings)
    hashes = C.join_bg(*bg)

    done = [v for v in sel if C.unit_done(_files(cfg, v)["done"], st)]
    man_raw = C._concat_parquets([_files(cfg, v)["raw"] for v in done], C.RAW_COLS)
    drops = C._concat_parquets([_files(cfg, v)["drops"] for v in done], C.DROP_COLS)
    if len(man_raw):
        man_raw = man_raw.sort_values(["split", "tid", "method", "video_id", "frame_idx"]).reset_index(drop=True)
    C._write_parquet(ff / "manifest_raw.parquet", man_raw, C.RAW_COLS)
    C._write_parquet(ff / "drops.parquet", drops, C.DROP_COLS)

    gate = None
    try:
        raw_checks(man_raw, cfg, hashes)
    except C.GateError as e:
        gate = e
    near = (C.near_duplicates(C.phash_files(ff, _real_keys(man_raw, "train")),
                              C.phash_files(ff, _real_keys(man_raw, "test")), cfg.phash_max_hamming)
            if len(man_raw) else [])
    write_summary(ff, man_raw, drops, near, errors, counts, cfg, None if gate is None else str(gate))
    if gate is not None:
        raise gate
    C.stage_finish(sd, {"errors": sorted(errors), "limit": limit, "n_videos": len(sel),
                        "manifest_raw_sha256": C._sha256_file(ff / "manifest_raw.parquet"), **C.provenance()})
    return errors


def main(argv=None, *, det=None) -> int:
    ap = C.common_args("FF++ raw: crop mặt JPEG kích thước gốc cho mọi video FF++ (script 1/3).")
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
