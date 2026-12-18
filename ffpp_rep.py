"""Script 2/3 — FF++ rep: ngưỡng từ val → rep train (cân bằng vùng) → bộ đánh giá rep_val / rep_test.

Đọc `manifest_raw.parquet` của `ffpp_raw.py` (khung giữ, hộp crop, eye_dist; không detect lại) và video FF++
gốc. Chỉ cần BiSeNet (không cần RetinaFace).

1. val: thống kê ΔE nền và vùng cho từng target val → `params.json` (tau, misaligned_thr, region_frac).
   Ngưỡng chỉ tính trên val.
2. train: rep cho mọi target train → `manifest_aug.parquet`. Bốc vùng cân bằng (rep_core.sample_regions).
3. rep_val / rep_test: rep cho `eval_frames_per_tid` frame mỗi target val/test, lọc r ≥ eval_min_r và
   mask_frac_final ≥ median của train CÙNG tổ hợp vùng (median toàn cục làm rớt hàng loạt rep một bộ phận)
   → `manifest_aug_{val,test}.parquet`. Đây là bộ CHẨN ĐOÁN
   cho MLLM (dùng ảnh ghép cặp và mask), không phải test detection.

Đầu ra (<out_root>/ffpp/): params.json, aug/{train,val,test}/{rep,masks}/..., manifest_aug.parquet,
manifest_aug_val.parquet, manifest_aug_test.parquet, drops_rep.parquet, summary_rep.md, summary_grid.png, _state_rep/.

Không tái sử dụng: stamp gồm config rep, code và SHA-256 của manifest_raw; lệch thì từ chối (dùng --fresh để
xóa rep cũ và chạy lại). Raw chạy lại thì rep cũng phải chạy lại.

Chạy:  python ffpp_rep.py --config config.yaml --workers 6 [--fresh]
Mã thoát: 0 ổn; 1 có target lỗi / worker crash; 2 chốt kiểm hỏng.
Trạng thái: chưa chạy thử trên FF++/GPU.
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

STAGE = "ffpp_rep"
CODE_FILES = ("common.py", "rep_core.py", "ffpp_rep.py")
GRID_N = 20
EVAL_SPLITS = ("val", "test")


def ffpp_dir(cfg: C.Config) -> Path:
    return Path(cfg.out_root) / "ffpp"


def state_dir(cfg: C.Config) -> Path:
    return ffpp_dir(cfg) / "_state_rep"


def outputs(cfg: C.Config) -> list[Path]:
    ff = ffpp_dir(cfg)
    return [ff / "aug", ff / "params.json", ff / "manifest_aug.parquet", ff / "manifest_aug_val.parquet",
            ff / "manifest_aug_test.parquet", ff / "drops_rep.parquet", ff / "summary_rep.md",
            ff / "summary_grid.png"]


# ---------------- đầu vào từ stage raw ----------------


def load_raw(cfg: C.Config) -> tuple[pd.DataFrame, str]:
    """manifest_raw của một lần chạy ffpp_raw.py đã xong, không lỗi. Trả (manifest, sha256)."""
    ff = ffpp_dir(cfg)
    info = C._read_json(ff / "_state_raw" / "complete.json")
    mp = ff / "manifest_raw.parquet"
    if info is None or not mp.exists():
        raise C.GateError(f"chưa có kết quả ffpp_raw.py hoàn chỉnh trong {ff} (chạy ffpp_raw.py trước)")
    if info.get("errors"):
        raise C.GateError(f"ffpp_raw.py còn {len(info['errors'])} video lỗi: chạy lại ffpp_raw.py --retry-failed")
    sha = C._sha256_file(mp)
    if sha != info.get("manifest_raw_sha256"):
        raise C.GateError("manifest_raw.parquet đã bị sửa sau khi ffpp_raw.py chạy xong")
    return pd.read_parquet(mp), sha


def real_geo(man_raw: pd.DataFrame) -> dict:
    """{split: {tid: (keep, crop_geo)}} từ các dòng real của manifest_raw."""
    out: dict = {s: {} for s in C.SPLITS}
    rr = man_raw[man_raw.method == "real"].sort_values(["tid", "frame_idx"])
    for (sp, tid), g in rr.groupby(["split", "tid"], sort=True):
        keep = [int(f) for f in g.frame_idx]
        geo = {int(r.frame_idx): ((int(r.crop_x0), int(r.crop_y0), int(r.crop_x1), int(r.crop_y1)), float(r.eye_dist))
               for r in g.itertuples(index=False)}
        out[sp][str(tid)] = (keep, geo)
    return out


def stamp(cfg: C.Config, raw_sha: str) -> dict:
    return {"stage": STAGE, "config_sha256": C.fields_sha256(cfg, C.REP_FIELDS),
            "splits": C._sha_json(C.load_splits(cfg.splits_dir)), "code_sha256": C.code_sha256(*CODE_FILES),
            "manifest_raw_sha256": raw_sha}


def eval_frames(keep: list, n: int) -> list:
    if not n or len(keep) <= n:
        return list(keep)
    return [keep[i] for i in np.linspace(0, len(keep) - 1, n, dtype=int)]


# ---------------- đơn vị ----------------


def _vfiles(cfg, tid) -> dict:
    d = state_dir(cfg) / "val"
    return {"npz": d / f"{tid}.npz", "done": d / f"{tid}.done"}


def _afiles(cfg, split, tid) -> dict:
    d = state_dir(cfg) / split
    return {"aug": d / f"{tid}_aug.parquet", "drops": d / f"{tid}_drops.parquet", "done": d / f"{tid}.done"}


def clean_val(t, keep, geo, cfg, st) -> None:
    for p in _vfiles(cfg, t.tid).values():
        p.unlink(missing_ok=True)


def run_val(t, keep, geo, cfg, st, models) -> None:
    f = _vfiles(cfg, t.tid)
    R.val_target_stats(t.tid, t.real, t.fakes, keep, geo, cfg, models.parser, f["npz"])
    C.write_done(f["done"], st)


def _clean_aug(cfg, split, tid) -> None:
    aug = ffpp_dir(cfg) / "aug" / split
    for d in [*(aug / "rep").glob(f"*/{tid}"), *(aug / "masks").glob(f"*/{tid}")]:
        shutil.rmtree(d, ignore_errors=True)
    for p in _afiles(cfg, split, tid).values():
        p.unlink(missing_ok=True)


def clean_train(t, keep, geo, cfg, st, params) -> None:
    _clean_aug(cfg, "train", t.tid)


def run_train(t, keep, geo, cfg, st, params, models) -> None:
    rows, drops = R.build_aug_target(t.tid, t.real, t.fakes, keep, geo, cfg, models.parser, params, ffpp_dir(cfg))
    f = _afiles(cfg, "train", t.tid)
    C._write_parquet(f["aug"], rows, R.AUG_COLS)
    C._write_parquet(f["drops"], drops, C.DROP_COLS)
    C.write_done(f["done"], st)


def clean_eval(t, keep, geo, cfg, st, params, tau_m) -> None:
    _clean_aug(cfg, t.split, t.tid)


def run_eval(t, keep, geo, cfg, st, params, tau_m, models) -> None:
    """rep_val / rep_test cho một target: kiểm lag/misaligned trên mọi frame keep, chỉ ghi `eval_frames_per_tid`
    frame; bỏ mẫu không qua lọc (r ≥ eval_min_r, mask_frac_final ≥ median train cùng tổ hợp vùng; xóa file) và ghi
    drop `eval_filtered`. `tau_m` = {regions: median} (khóa "*" = median toàn cục cho tổ hợp train không có)."""
    ff = ffpp_dir(cfg)
    rows, drops = R.build_aug_target(t.tid, t.real, t.fakes, keep, geo, cfg, models.parser, params, ff,
                                     eval_split=True, emit_frames=eval_frames(keep, cfg.eval_frames_per_tid))
    kept = []
    for r in rows:
        if float(r["r"]) < cfg.eval_min_r or float(r["mask_frac_final"]) < tau_m.get(r["regions"], tau_m["*"]):
            for k in ("path", "mask_path"):
                (ff / r[k]).unlink(missing_ok=True)
            drops.append(R._adrop(t.real, r["frame_idx"], "frame", "rep", "eval_filtered", r["method"]))
        else:
            kept.append(r)
    f = _afiles(cfg, t.split, t.tid)
    C._write_parquet(f["aug"], kept, R.AUG_COLS)
    C._write_parquet(f["drops"], drops, C.DROP_COLS)
    C.write_done(f["done"], st)


# ---------------- chốt kiểm, summary ----------------


def rep_checks(man_raw: pd.DataFrame, man_aug: pd.DataFrame, evals: dict, cfg: C.Config) -> None:
    """manifest_aug chỉ chứa tid train, chỉ rep nhãn 1, không rỗng; mask không co quá mức; rep_{val,test} đúng split."""
    split_of = dict(zip(man_raw.tid.astype(str), man_raw.split)) if len(man_raw) else {}
    extra = sorted({t for t in man_aug.tid.astype(str) if split_of.get(t) != "train"}) if len(man_aug) else []
    if extra:
        raise C.GateError(f"manifest_aug có tid không thuộc train: {extra[:10]}")
    if not len(man_aug) and len(man_raw) and ((man_raw.split == "train") & (man_raw.label == 0)).any():
        raise C.GateError("manifest_aug rỗng dù có target train giữ được frame real (nhánh rep không sinh ảnh nào)")
    for sp, df in evals.items():
        bad = sorted({t for t in df.tid.astype(str) if split_of.get(t) != sp}) if len(df) else []
        if bad:
            raise C.GateError(f"manifest_aug_{sp} có tid không thuộc {sp}: {bad[:10]}")
    for name, df in [("manifest_aug", man_aug)] + [(f"manifest_aug_{s}", d) for s, d in evals.items()]:
        if not len(df):
            continue
        bad_kind = sorted(set(df.kind.astype(str)) - {"rep"})
        if bad_kind or (df.label.astype(int) != 1).any():
            raise C.GateError(f"{name} chỉ được chứa rep nhãn 1 (FAKE); thấy kind {bad_kind}")
    if len(man_aug):
        ratio = man_aug.mask_frac_final.astype(float).to_numpy() / man_aug.m0_frac.astype(float).to_numpy()
        ratio = ratio[np.isfinite(ratio)]
        med = float(np.median(ratio)) if len(ratio) else float("nan")
        if not med >= cfg.mask_keep_ratio_min:
            raise C.GateError(f"mask: median mask_frac_final/m0_frac = {med:.3f} < {cfg.mask_keep_ratio_min}")


def summary_grid(ff: Path, man_raw: pd.DataFrame, man_aug: pd.DataFrame, out_path: Path, n: int = GRID_N,
                 tile: int = 224) -> int:
    """Lưới tối đa n cặp [rep, real gốc] cùng (tid, frame), mỗi ô 224 px, 4 cặp/hàng. Trả số cặp."""
    if not len(man_aug) or not len(man_raw):
        return 0
    rr = man_raw[(man_raw.split == "train") & (man_raw.label == 0)]
    real = {(str(t), int(f)): p for t, f, p in zip(rr.tid, rr.frame_idx, rr.path)}
    reps: dict = {}
    for t, f, p, m, g in zip(man_aug.tid, man_aug.frame_idx, man_aug.path, man_aug.method, man_aug.regions):
        if (str(t), int(f)) in real:
            reps.setdefault((str(t), int(f)), []).append((p, m, g))
    keys = sorted(reps)
    if not keys:
        return 0
    rng = np.random.default_rng(C.item_seed("grid"))
    pick = sorted(int(i) for i in rng.choice(len(keys), size=min(n, len(keys)), replace=False))
    pairs = []
    for i in pick:
        k = keys[i]
        p, m, g = sorted(reps[k])[int(rng.integers(len(reps[k])))]
        cells = []
        for path, txt in ((p, f"{m} {g}"), (real[k], f"real {k[0]}/{k[1]}")):
            img = cv2.imread(str(ff / path))
            img = np.zeros((tile, tile, 3), np.uint8) if img is None else cv2.resize(img, (tile, tile))
            cv2.putText(img, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
            cells.append(img)
        pairs.append(np.hstack(cells))
    cols = 4
    blank = np.zeros_like(pairs[0])
    rows = [np.hstack(pairs[r:r + cols] + [blank] * (cols - len(pairs[r:r + cols])))
            for r in range(0, len(pairs), cols)]
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), np.vstack(rows)):
        raise IOError(f"Không ghi được {out_path}")
    tmp.replace(out_path)
    return len(pairs)


def write_summary(ff: Path, man_raw, man_aug, evals: dict, drops, params: dict, val_med: dict | None,
                  errors: list, n_grid: int, gate_failed: str | None = None) -> None:
    L = [f"GATE FAILED: {gate_failed}", ""] if gate_failed else []
    L += ["# Tóm tắt FF++ rep", ""]
    L += ["## Ngưỡng (params.json, chỉ từ val)", ""]
    L.append(C._md_table(pd.DataFrame([{k: params[k] for k in ("tau", "misaligned_thr", "region_frac",
                                                                 "region_frac_rule_met", "n_val_targets")}])))
    if val_med:
        L += ["Median ΔE nền trên val (median qua các target val), cặp real↔fake theo method:", "",
              C._md_table(pd.DataFrame([{**{f"pair_{m}": v for m, v in val_med["pair"].items()},
                                         "pair_all": val_med["pair_all"]}]))]
    fb = pd.DataFrame(params.get("fallback", {})).T
    fb.index.name = "region_frac"
    L += ["Tỉ lệ fallback (frame × method không có vùng nào đủ điều kiện) theo region_frac:", "",
          C._md_table(fb if len(fb) else None)]
    el = pd.DataFrame(params.get("eligibility", {})).T
    el.index.name = "region_frac"
    L += ["Tỉ lệ (frame × method) mà từng vùng đủ điều kiện trên val, theo region_frac (chẩn đoán):", "",
          C._md_table(el if len(el) else None)]

    ok, rates = R.balance_ok(man_aug)
    lo, hi = R.BALANCE_RANGE
    L += ["## Cân bằng vùng (rep train)", "",
          f"Tiêu chí: tỉ lệ rep chứa mỗi vùng ∈ [{lo:.2f}, {hi:.2f}] → **{'ĐẠT' if ok else 'TRƯỢT'}**", "",
          C._md_table(R.region_rates(man_aug)), "Theo method:", "", C._md_table(R.region_rates(man_aug, "method")),
          "Theo số vùng k_reg:", "", C._md_table(C._counts(man_aug, ["k_reg"])),
          "CI 95% bootstrap theo cụm tid (2000 lần; rep cùng target tương quan nên cỡ mẫu hiệu dụng ≈ n_tid). "
          "Tiêu chí ĐẠT/TRƯỢT ở trên vẫn tính trên tỉ lệ điểm; CI chỉ cho biết độ chắc chắn:", "",
          C._md_table(R.region_rates_ci(man_aug)), "CI theo method:", "",
          C._md_table(R.region_rates_ci(man_aug, "method"))]
    for sp, df in evals.items():
        L += [f"Cân bằng vùng rep_{sp}:", "", C._md_table(R.region_rates(df)), "CI bootstrap theo tid:", "",
              C._md_table(R.region_rates_ci(df))]
    L += ["## Tương thích với bộ lọc phía sau (mô phỏng trên rep train)", "",
          "filter_aug = arm raw_rep_filt và MLLM; MIN_AREA = build_rep_blend.py. k1 = tỉ lệ rep chỉ một vùng.", "",
          C._md_table(R.downstream_report(man_aug))]

    L += ["## Số ảnh rep", "", C._md_table(C._counts(man_aug, ["method"]))]
    L += ["Bộ đánh giá: " + ", ".join(f"rep_{sp} {len(df)} ảnh / {df.tid.nunique() if len(df) else 0} target"
                                      for sp, df in evals.items()), ""]
    tr = man_raw[man_raw.split == "train"] if len(man_raw) else man_raw
    n_real, n_fake = (int((tr.label == 0).sum()), int((tr.label == 1).sum())) if len(tr) else (0, 0)
    L += [f"Ảnh train: raw real {n_real}; raw fake {n_fake}; rep {len(man_aug)}. Tỉ lệ real nếu train raw + rep: "
          f"{n_real / max(1, n_real + n_fake + len(man_aug)):.4f}", ""]
    L += ["## Loại bỏ theo split / level / reason", "", C._md_table(C._counts(drops, ["split", "level", "reason"]))]
    lm = (drops[(drops.level == "video") & drops.reason.isin(["lag", "misaligned", "size_mismatch", "unreadable"])]
          if len(drops) else drops)
    L += ["## Cặp (tid, method) bị loại khỏi rep vì lag / misaligned / size_mismatch / unreadable", "",
          C._md_table(C._counts(lm, ["split", "method", "reason"]))]
    if len(lm):
        L.append("tid: " + ", ".join(f"{t}/{m}/{r}" for t, m, r in zip(lm.tid, lm.method, lm.reason)) + "\n")
    L += ["## Target lỗi", "", (", ".join(sorted(errors)) if errors else "_(không có)_"), ""]
    L += [f"## Lưới xem tay ({n_grid} cặp rep | real gốc)", "", "![summary_grid](summary_grid.png)", ""]
    C._write_text(ff / "summary_rep.md", "\n".join(L))


# ---------------- chạy ----------------


def _params_json(cfg, st, vs_paths) -> dict:
    """Ngưỡng từ val + provenance. Giữ nguyên file cũ nếu cùng stamp và cùng ngưỡng (SHA file không đổi khi
    chạy tiếp, vì detector so SHA params.json giữa lúc train và lúc chấm)."""
    pp = ffpp_dir(cfg) / "params.json"
    th = R.thresholds_from_files(vs_paths, cfg)
    new = {**th, "config": C.config_json(cfg), "stamp": st, **C.provenance()}
    old = C._read_json(pp)
    if isinstance(old, dict) and old.get("stamp") == st and all(k in old for k in R.THRESH_KEYS) \
            and R.params_sha256(old) == R.params_sha256(new) and old.get("fallback") == new["fallback"]:
        return old
    C._write_text(pp, json.dumps(new, ensure_ascii=False, indent=2))
    return new


def _merge(cfg, split, tids, st) -> tuple[pd.DataFrame, pd.DataFrame]:
    done = [t for t in tids if C.unit_done(_afiles(cfg, split, t)["done"], st)]
    aug = C._concat_parquets([_afiles(cfg, split, t)["aug"] for t in done], R.AUG_COLS)
    drops = C._concat_parquets([_afiles(cfg, split, t)["drops"] for t in done], C.DROP_COLS)
    if len(aug):
        aug = aug.sort_values(["tid", "frame_idx", "method"]).reset_index(drop=True)
    return aug, drops


def run(cfg: C.Config, models: C.Models, *, limit=None, workers=1, fresh=False, retry_failed=False,
        progress=True, show_warnings=False) -> list:
    ff = ffpp_dir(cfg)
    man_raw, raw_sha = load_raw(cfg)
    geo = real_geo(man_raw)
    targets = C.ffpp_targets(C.ffpp_videos(cfg))
    sel = {s: [t for t in targets[s] if t.tid in geo[s] and t.fakes] for s in C.SPLITS}
    if limit is not None:
        sel = {s: ts[:limit] for s, ts in sel.items()}
    st = stamp(cfg, raw_sha)
    sd = state_dir(cfg)
    C.stage_begin(sd, st, outputs(cfg), fresh)
    (sd / "complete.json").unlink(missing_ok=True)
    errs = sd / "errors"
    errors: list = []

    def units(split, func, clean, files, extra, stp):
        return [C.Unit(f"{split}/{t.tid}", func, (t, *geo[split][t.tid], cfg, stp, *extra), clean,
                       files(t)["done"], errs / f"{split}__{t.tid}.json", stp) for t in sel[split]]

    # 1. val → params.json
    errors += C.run_units(units("val", run_val, clean_val, lambda t: _vfiles(cfg, t.tid), (), st), workers, models,
                          retry_failed, f"{STAGE} val", progress, show_warnings)
    vs_paths = [_vfiles(cfg, t.tid)["npz"] for t in sel["val"]
                if C.unit_done(_vfiles(cfg, t.tid)["done"], st) and _vfiles(cfg, t.tid)["npz"].exists()]
    if not vs_paths:
        raise C.GateError("không có thống kê val nào (target val lỗi hoặc không giữ được frame) → không tính được params")
    params = _params_json(cfg, st, vs_paths)
    thr = {k: params[k] for k in R.THRESH_KEYS}
    st_tr = {**st, "params_sha256": R.params_sha256(params)}

    # 2. rep train
    errors += C.run_units(units("train", run_train, clean_train, lambda t: _afiles(cfg, "train", t.tid), (thr,), st_tr),
                          workers, models, retry_failed, f"{STAGE} train", progress, show_warnings)
    man_aug, drops_tr = _merge(cfg, "train", [t.tid for t in sel["train"]], st_tr)
    C._write_parquet(ff / "manifest_aug.parquet", man_aug, R.AUG_COLS)

    # 3. rep_val / rep_test (lọc như rep_filt: mask_frac_final ≥ median của train)
    tau_m = R.median_by_regions(man_aug)
    st_ev = {**st_tr, "tau_m": tau_m}
    evals, drops_ev = {}, []
    for sp in EVAL_SPLITS:
        errors += C.run_units(units(sp, run_eval, clean_eval, lambda t, sp=sp: _afiles(cfg, sp, t.tid),
                                    (thr, tau_m), st_ev),
                              workers, models, retry_failed, f"{STAGE} rep_{sp}", progress, show_warnings)
        evals[sp], d = _merge(cfg, sp, [t.tid for t in sel[sp]], st_ev)
        drops_ev.append(d)
        C._write_parquet(ff / f"manifest_aug_{sp}.parquet", evals[sp], R.AUG_COLS)
    drops = pd.concat([d for d in [drops_tr, *drops_ev] if len(d)] or [pd.DataFrame(columns=C.DROP_COLS)],
                      ignore_index=True)
    C._write_parquet(ff / "drops_rep.parquet", drops, C.DROP_COLS)

    gate = None
    try:
        rep_checks(man_raw, man_aug, evals, cfg)
    except C.GateError as e:
        gate = e
    n_grid = summary_grid(ff, man_raw, man_aug, ff / "summary_grid.png")
    write_summary(ff, man_raw, man_aug, evals, drops, params, R.val_medians(vs_paths), errors, n_grid,
                  None if gate is None else str(gate))
    if gate is not None:
        raise gate
    ok, rates = R.balance_ok(man_aug)
    print(f"[{STAGE}] tỉ lệ vùng: " + ", ".join(f"{r}={v:.3f}" for r, v in rates.items())
          + f" → cân bằng {'ĐẠT' if ok else 'TRƯỢT'} {list(R.BALANCE_RANGE)}", file=sys.stderr)
    C.stage_finish(sd, {"errors": sorted(errors), "limit": limit, "region_rates": rates, "balance_ok": ok,
                        "manifest_aug_sha256": C._sha256_file(ff / "manifest_aug.parquet"), **C.provenance()})
    return errors


def main(argv=None, *, parser=None) -> int:
    ap = C.common_args("FF++ rep: ngưỡng từ val, rep train cân bằng vùng, rep_val/rep_test (script 2/3).")
    ap.add_argument("--parse-batch", type=int, default=16, help="số ảnh mỗi lần forward BiSeNet (OOM thì giảm)")
    a = ap.parse_args(argv)
    cfg = C.cli_setup(a)
    C.check_workers_injected(a.workers, parser)
    models = C.Models(cfg.device, need_parser=True, parser=parser, parse_batch=a.parse_batch)
    return C.cli_run(lambda: run(cfg, models, limit=a.limit, workers=a.workers, fresh=a.fresh,
                                 retry_failed=a.retry_failed, progress=not a.no_progress,
                                 show_warnings=a.show_warnings))


if __name__ == "__main__":
    sys.exit(main())
