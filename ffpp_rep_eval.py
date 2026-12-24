"""Sinh rep cho val/test: `manifest_aug_val.parquet`, `manifest_aug_test.parquet` (bộ chẩn đoán theo vùng của detector/mllm).

Chạy được trên thư mục dữ liệu chính vì CHỈ THÊM file mới, không ghi đè hay xóa dữ liệu đang có:
    <out_root>/ffpp/aug/<split>/{rep,masks}/..., manifest_aug_<split>.parquet, drops_rep_<split>.parquet,
    _state_rep_eval/<split>/
SHA-256 của manifest_raw, manifest_aug, params.json được kiểm lại sau khi chạy.

Cùng thuật toán với rep train (`rep_core.build_aug_target`): hộp crop lấy từ manifest_raw, ngưỡng lấy từ params.json (không
tính lại). Config phải khớp config đã ghi trong params.json, nếu không thì từ chối. Seed `rep_<split>` và 8 frame mỗi
target giống bộ rep_val/rep_test trước đây.

Khác bộ trước đây: KHÔNG lọc r và diện tích. Cột `in_cprf` đánh dấu rep qua bộ lọc cũ (r >= 0.75 và mask_frac_final >=
median của rep train); lọc theo cột này thì được đúng phân bố cũ.

Chống leakage: đây là ảnh ghép cặp có mask, chỉ dùng để chẩn đoán định vị/giải thích, không trộn vào bảng detection.
rep_val để chọn ngưỡng và checkpoint; rep_test chỉ để báo cáo.

Chạy:  python ffpp_rep_eval.py --config config.yaml --workers 4 [--splits val test] [--limit K] [--fresh]
Mã thoát: 0 ổn; 1 có target lỗi / worker crash; 2 chốt kiểm hỏng.
Trạng thái: đã test trên video tổng hợp; chưa chạy trên dữ liệu thật.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import common as C
import rep_core as R
from ffpp_rep import ffpp_dir, real_geo

STAGE = "ffpp_rep_eval"
CODE_FILES = ("common.py", "rep_core.py", "ffpp_rep_eval.py")
SPLITS = ("val", "test")
FRAMES_PER_TID = 8
CPRF_MIN_R = 0.75  # bộ lọc của detector/ffd/data/augfilter.py
INPUTS = ("manifest_raw.parquet", "manifest_aug.parquet", "params.json")
BG_CHECK_N, BG_CHECK_Q, BG_CHECK_MAX = 200, 40, 8  # rep và real raw phải gần trùng nhau ở vùng không dán


def state_dir(cfg: C.Config, split: str) -> Path:
    return ffpp_dir(cfg) / "_state_rep_eval" / split


def outputs(cfg: C.Config, split: str) -> list[Path]:
    ff = ffpp_dir(cfg)
    return [ff / "aug" / split, ff / f"manifest_aug_{split}.parquet", ff / f"drops_rep_{split}.parquet"]


# ---------------- đầu vào ----------------


def load_inputs(cfg: C.Config) -> tuple[pd.DataFrame, dict, float, dict]:
    """(manifest_raw, ngưỡng, median mask_frac_final của rep train, SHA các file đầu vào). Lệch config → GateError."""
    ff = ffpp_dir(cfg)
    miss = [n for n in INPUTS if not (ff / n).exists()]
    if miss:
        raise C.GateError(f"{ff} thiếu {miss}: cần dữ liệu đã chạy xong ffpp_raw và ffpp_rep")
    pj = C._read_json(ff / "params.json")
    if not isinstance(pj, dict) or not isinstance(pj.get("config"), dict) or any(k not in pj for k in R.THRESH_KEYS):
        raise C.GateError(f"{ff / 'params.json'} thiếu ngưỡng hoặc config")
    cur, old = json.loads(json.dumps(C.config_json(cfg))), pj["config"]
    bad = [f"{k}: config {cur[k]!r}, params.json {old.get(k)!r}" for k in C.REP_FIELDS if cur[k] != old.get(k)]
    if bad:
        raise C.GateError("config khác lúc sinh rep train: " + "; ".join(bad))
    aug = pd.read_parquet(ff / "manifest_aug.parquet", columns=["kind", "mask_frac_final"])
    aug = aug[aug.kind == "rep"]
    if not len(aug):
        raise C.GateError("manifest_aug.parquet không có rep nào")
    return (pd.read_parquet(ff / "manifest_raw.parquet"), {k: pj[k] for k in R.THRESH_KEYS},
            float(aug.mask_frac_final.median()), {n: C._sha256_file(ff / n) for n in INPUTS})


def pick_frames(keep: list, n: int) -> list:
    """Tối đa n frame cách đều trong `keep` (0 = lấy hết)."""
    if not n or len(keep) <= n:
        return list(keep)
    return [keep[i] for i in np.linspace(0, len(keep) - 1, n, dtype=int)]


# ---------------- đơn vị ----------------


def _files(cfg, split, tid) -> dict:
    d = state_dir(cfg, split)
    return {"aug": d / f"{tid}_aug.parquet", "drops": d / f"{tid}_drops.parquet", "done": d / f"{tid}.done"}


def clean_target(t, keep, geo, cfg, st, thr, n_frames) -> None:
    if t.split not in SPLITS:
        raise C.GateError(f"không dọn split {t.split!r}")
    base = ffpp_dir(cfg) / "aug" / t.split
    for d in [*(base / "rep").glob(f"*/{t.tid}"), *(base / "masks").glob(f"*/{t.tid}")]:
        shutil.rmtree(d, ignore_errors=True)
    for p in _files(cfg, t.split, t.tid).values():
        p.unlink(missing_ok=True)


def run_target(t, keep, geo, cfg, st, thr, n_frames, models) -> None:
    rows, drops = R.build_aug_target(t.tid, t.real, t.fakes, keep, geo, cfg, models.parser, thr, ffpp_dir(cfg),
                                     eval_split=True, emit_frames=pick_frames(keep, n_frames))
    f = _files(cfg, t.split, t.tid)
    C._write_parquet(f["aug"], rows, R.AUG_COLS)
    C._write_parquet(f["drops"], drops, C.DROP_COLS)
    C.write_done(f["done"], st)


# ---------------- chốt kiểm ----------------


def _read(p: Path):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def check_manifest(ff: Path, man_raw: pd.DataFrame, man: pd.DataFrame, split: str) -> None:
    """rep chỉ thuộc `split`, ghép được với real raw cùng (tid, frame), đủ file; mẫu ngẫu nhiên khớp nền với real."""
    if not len(man):
        raise C.GateError(f"rep {split} rỗng")
    if set(man.kind) != {"rep"} or set(man.label.astype(int)) != {1}:
        raise C.GateError(f"rep {split} có kind hoặc label lạ")
    rr = man_raw[(man_raw.split == split) & (man_raw.method == "real")]
    real = {(str(t), int(f)): p for t, f, p in zip(rr.tid, rr.frame_idx, rr.path)}
    lone = [k for k in zip(man.tid.astype(str), man.frame_idx.astype(int)) if k not in real]
    if lone:
        raise C.GateError(f"rep {split} không có ảnh real cùng (tid, frame): {lone[:5]}")
    gone = [p for c in ("path", "mask_path") for p in man[c] if not (ff / p).exists()]
    if gone:
        raise C.GateError(f"rep {split} thiếu {len(gone)} file trên đĩa (ví dụ {gone[0]}): chạy lại với --fresh")
    bad = []
    for r in man.sample(min(BG_CHECK_N, len(man)), random_state=0).itertuples(index=False):
        a, b = _read(ff / r.path), _read(ff / real[(str(r.tid), int(r.frame_idx))])
        if a is None or b is None or a.shape != b.shape or \
                np.percentile(np.abs(a.astype(np.int16) - b).max(2), BG_CHECK_Q) > BG_CHECK_MAX:
            bad.append(r.path)
    if bad:
        raise C.GateError(f"rep {split}: {len(bad)} ảnh không khớp real raw cùng frame (ví dụ {bad[0]}). "
                          "Kiểm data_root có đúng bộ video đã dùng để sinh raw không")


# ---------------- chạy ----------------


def run_split(cfg: C.Config, split: str, models: C.Models, inputs: tuple, targets: list, *, limit=None, workers=1,
              fresh=False, retry_failed=False, n_frames=FRAMES_PER_TID, progress=True, show_warnings=False) -> list:
    ff = ffpp_dir(cfg)
    man_raw, thr, tau_m, sha = inputs
    geo = real_geo(man_raw)[split]
    by_tid = {t.tid: t for t in targets}
    lost = sorted(tid for tid in geo if tid not in by_tid or by_tid[tid].real is None)
    if lost:
        raise C.GateError(f"{split}: {len(lost)} target của manifest_raw không có video real trong data_root/splits: {lost[:10]}")
    if not geo:
        raise C.GateError(f"manifest_raw không có real nào ở split {split}")
    sel = [by_tid[tid] for tid in sorted(geo)][:limit]
    st = {"stage": STAGE, "split": split, "frames_per_tid": n_frames, "config_sha256": C.fields_sha256(cfg, C.REP_FIELDS),
          "splits": C._sha_json(C.load_splits(cfg.splits_dir)), "code_sha256": C.code_sha256(*CODE_FILES),
          "inputs_sha256": sha}
    sd = state_dir(cfg, split)
    C.stage_begin(sd, st, outputs(cfg, split), fresh)
    (sd / "complete.json").unlink(missing_ok=True)
    units = [C.Unit(f"{split}/{t.tid}", run_target, (t, *geo[t.tid], cfg, st, thr, n_frames), clean_target,
                    _files(cfg, split, t.tid)["done"], sd / "errors" / f"{t.tid}.json", st) for t in sel]
    errors = C.run_units(units, workers, models, retry_failed, f"{STAGE} {split}", progress, show_warnings)
    done = [t.tid for t in sel if C.unit_done(_files(cfg, split, t.tid)["done"], st)]
    man = C._concat_parquets([_files(cfg, split, t)["aug"] for t in done], R.AUG_COLS)
    drops = C._concat_parquets([_files(cfg, split, t)["drops"] for t in done], C.DROP_COLS)
    check_manifest(ff, man_raw, man, split)
    man["in_cprf"] = (man.r.astype(float) >= CPRF_MIN_R) & (man.mask_frac_final.astype(float) >= tau_m)
    C._write_parquet(ff / f"drops_rep_{split}.parquet", drops, C.DROP_COLS)
    C._write_parquet(ff / f"manifest_aug_{split}.parquet", man, list(man.columns))
    C.stage_finish(sd, {"errors": sorted(errors), "limit": limit, "n_rep": len(man), "tau_m": tau_m,
                        "manifest_sha256": C._sha256_file(ff / f"manifest_aug_{split}.parquet"), **C.provenance()})
    print(f"[rep_{split}] {len(man)} rep, {man.tid.nunique()} target, {int(man.in_cprf.sum())} qua bộ lọc cũ (in_cprf)"
          + (f"; CHẠY THỬ --limit {limit}, chưa đủ split" if limit is not None else ""))
    for name, df, by in (("method", man, ["method"]), ("vùng", man, ["regions"]), ("lý do bỏ", drops, ["level", "reason"])):
        print(f"\nTheo {name}:\n{C._md_table(C._counts(df, by))}")
    return errors


def run(cfg: C.Config, models: C.Models, *, splits=SPLITS, workers=1, **kw) -> list:
    ff = ffpp_dir(cfg)
    inputs = load_inputs(cfg)
    targets = C.ffpp_targets(C.ffpp_videos(cfg))
    models.preflight(workers)  # trước mọi thao tác ghi/xóa
    errors: list = []
    try:
        for split in splits:
            errors += run_split(cfg, split, models, inputs, targets[split], workers=workers, **kw)
    finally:
        changed = [n for n in INPUTS if not (ff / n).exists() or C._sha256_file(ff / n) != inputs[3][n]]
        if changed:
            print(f"[CẢNH BÁO] file dữ liệu chính đã đổi trong lúc chạy: {changed}", file=sys.stderr)
    if changed:
        raise C.GateError(f"file dữ liệu chính đã đổi trong lúc chạy: {changed}")
    return errors


def main(argv=None, *, parser=None) -> int:
    ap = C.common_args("FF++ rep cho val/test (chỉ thêm file mới vào out_root).")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--frames-per-tid", type=int, default=FRAMES_PER_TID, help="số frame cách đều mỗi target (0 = mọi frame)")
    a = ap.parse_args(argv)
    if a.frames_per_tid < 0 or (a.limit is not None and a.limit < 1):
        ap.error("--frames-per-tid phải ≥ 0 và --limit phải ≥ 1")
    cfg = C.cli_setup(a)
    C.check_workers_injected(a.workers, parser)
    models = C.Models(cfg.device, need_parser=True, parser=parser)
    return C.cli_run(lambda: run(cfg, models, splits=list(dict.fromkeys(a.splits)), limit=a.limit, workers=a.workers,
                                 fresh=a.fresh, retry_failed=a.retry_failed, n_frames=a.frames_per_tid,
                                 progress=not a.no_progress, show_warnings=a.show_warnings))


if __name__ == "__main__":
    sys.exit(main())
