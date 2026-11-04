"""CLI cho preprocessing CompFFD. Chạy từ thư mục CompFFD/.

Đường dẫn dataset, checkpoint và output lấy từ preprocessing/paths.toml (hoặc paths.local.toml nếu có,
hoặc file chỉ định bằng --paths). Cờ dòng lệnh ghi đè giá trị trong file.

    py -m preprocessing.cli paths                      # in đường dẫn đã resolve, đánh dấu cái nào chưa có
    py -m preprocessing.cli p1
    py -m preprocessing.cli render --subset test [--a6]
    py -m preprocessing.cli render --subset val --include-a0 [--a6]
    py -m preprocessing.cli render --subset train_pool --per-frame 12 [--a6]
    py -m preprocessing.cli validate
    py -m preprocessing.cli demo                       # MINH HỌA: mặt tổng hợp, không cần FF++/GPU
    py -m preprocessing.cli --paths D:/cfg/my.toml render --subset test
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from . import artifacts
from . import config as C
from .companno import L5Pool, OpenAICompatLLM, annotate
from .compsynth import fixed_recipe, real_sample, render, stable_seed, target_ok
from .p1_face import FaceRecord, load_face_db
from .paths import Paths, load_paths
from .splits import load_all_splits
from .storage import read_manifest, sample_row, write_dataset_card, write_manifest, write_sample_files
from .validate import (check_duplicates, check_row, check_split_hygiene, dump, human_check_overlays,
                       summarize)

FACE_SUBSET = {"train_pool": "train", "val": "val", "test": "test"}


def _cells(subset, include_a0, a6, rng=None, per_frame=0):
    types = C.ARTIFACTS if a6 else [a for a in C.ARTIFACTS if a != "A6"]
    grid = [(r, a) for r, a in C.CELLS if a in types]
    if subset == "train_pool":
        idx = rng.choice(len(grid), size=min(per_frame, len(grid)), replace=False)
        return [grid[i] for i in idx]
    return grid + (C.CONTROL_CELLS if include_a0 or subset == "test" else [])


def cmd_render(args):
    root = Path(args.out)
    llm = None
    if args.llm_url and not args.no_llm:
        llm = OpenAICompatLLM(args.llm_url, args.llm_model)
        llm.revision = args.llm_revision
        print(f"LLM: {llm.base_url} phục vụ {llm.health()}; {args.llm_concurrency} request song song", flush=True)
    # L5 chạy song song với render: mẫu đạt P4 được đẩy vào pool, CPU tiếp tục render mẫu kế tiếp.
    l5pool = L5Pool(llm, args.llm_concurrency) if llm is not None else None
    if args.a6:
        artifacts.INPAINTER = artifacts.SDInpainter(model_id=args.sd_model, device=args.device)
    fids = load_face_db(Path(args.face_db), FACE_SUBSET[args.subset])
    if args.limit:
        fids = fids[: args.limit]
    save_pixels = args.subset in ("val", "test")
    rows, errors, per_cell, retries = [], {}, Counter(), Counter()

    def one(face, s):
        """P4 cho một mẫu: trả về (row | None, lỗi)."""
        if s.L0 == "fake" and not target_ok(s):          # o_r vùng đích < 0.3
            return None, [f"label:target_not_labeled o_r={s.L3['o_r'][s.recipe['region']]}"]
        seed = s.recipe["seed"] if s.recipe else stable_seed(args.base_seed, s.id)
        ann = annotate(s.L0, s.L1, s.L3, seed, llm=None)   # L4 + L6; L5 sinh song song sau khi đạt P4
        keep_px = save_pixels or (s.recipe is not None and s.recipe["artifact"] == "A6")
        row = sample_row(s, args.subset, ann, root, keep_px, write=False)
        err = check_row(row, s.image, face.image, s.L2["mask_bin"])
        if not err and l5pool is not None:
            l5pool.submit(row, seed)
        return (None if err else row), err

    for fid in fids:
        face = FaceRecord.load(Path(args.face_db) / f"{fid}.npz")
        jobs = [(real_sample(face), None)] if args.subset != "train_pool" or args.pool_real else []
        rng = np.random.default_rng(stable_seed(args.base_seed, "pool_cells", fid))
        for k, (r, a) in enumerate(_cells(args.subset, args.include_a0, args.a6, rng, args.per_frame)):
            jobs.append((None, (r, a, args.subset if args.subset != "train_pool" else f"train_pool{k}")))
        for real, cell in jobs:
            # Mẫu không đạt P4 thì loại, không sửa tay. Val/test cần đủ lưới ghép cặp theo frame, nên bốc lại
            # recipe một cách xác định (tag#attempt) tối đa max_attempts lần; số lần thử ghi vào L3.
            for att in range(1 if real is not None else args.max_attempts):
                if real is not None:
                    s = real
                else:
                    r, a, tag = cell
                    s = render(face, fixed_recipe(fid, r, a, tag if att == 0 else f"{tag}#{att}", args.base_seed))
                    s.L3["attempt"] = att
                row, err = one(face, s)
                errors[f"{s.id}#{att}"] = err
                if row is not None:
                    write_sample_files(s, row, root)
                    rows.append(row)
                    per_cell[row["split_tag"]["pair"] or "real"] += 1
                    retries[att] += 1
                    break
    if l5pool is not None:
        print(f"render xong; chờ L5 ({l5pool.stats['samples'] - l5pool.stats['done']} mẫu còn lại)...", flush=True)
        l5 = l5pool.close()
    path = write_manifest(rows, root / "manifest" / args.subset)
    rep = {"subset": args.subset, "frames": len(fids), "kept": len(rows), "per_cell": dict(per_cell),
           "kept_at_attempt": dict(retries),
           "p4": summarize(errors), "rejected_ids": [k for k, v in errors.items() if v][:200]}
    keys = ["subset", "frames", "kept", "kept_at_attempt", "p4"]
    if l5pool is not None:
        rep["L5"] = l5
        keys.append("L5")
    dump(rep, root / f"p4_{args.subset}.json")
    print(json.dumps({k: rep[k] for k in keys}, ensure_ascii=False, indent=1))
    print("manifest:", path)
    return rep


def cmd_validate(args):
    root = Path(args.root)
    by = {}
    for s in ("train_pool", "val", "test"):
        p = root / "manifest" / s
        if p.with_suffix(".parquet").exists() or p.with_suffix(".jsonl").exists():
            by[s] = read_manifest(p)
    rep = {"hygiene": check_split_hygiene(by, load_all_splits(Path(args.split_dir))),
           "duplicates": {s: check_duplicates(r) for s, r in by.items()}}
    n = sum(human_check_overlays(r, root, root / "human_check" / s, args.n_human) for s, r in by.items())
    rep["human_check_overlays"] = n
    card = {"P4": {s: json.loads((root / f"p4_{s}.json").read_text(encoding="utf-8"))["p4"]
                   for s in by if (root / f"p4_{s}.json").exists()}, "P4_global": rep}
    write_dataset_card(root, card)
    dump(rep, root / "p4_global.json")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    ok = not rep["hygiene"]["identity_overlap"] and not rep["hygiene"]["text_leaks_after_filter"]
    print("SPLIT HYGIENE:", "OK" if ok else "LỖI")
    return rep


def cmd_p1(args):
    from .p1_face import run_p1
    print(run_p1(Path(args.ffpp_root), Path(args.ffpp_splits), Path(args.out), Path(args.dlib81),
                 Path(args.bisenet_repo), Path(args.bisenet_ckpt), args.compression, args.device,
                 insightface_root=args.insightface_root))


def cmd_demo(args):
    """MINH HỌA: 6 mặt tổng hợp (2 train, 2 val, 2 test) → render → validate → thử loader."""
    from .synthetic_face import synthetic_face
    out = Path(args.out)
    db = out / "face_db"
    subsets = ["train", "train", "val", "val", "test", "test"]
    for i, sub in enumerate(subsets):
        synthetic_face(100 + i, subset=sub).save(db)
    ns = argparse.Namespace(face_db=db, out=out / "compsynth", llm_url=None, llm_model=None, a6=False,
                            sd_model=None, llm_concurrency=1, llm_revision=None, no_llm=True, device="cpu", limit=0, max_attempts=5, base_seed=20261104,
                            include_a0=True, per_frame=8, pool_real=True)
    for sub in ("train_pool", "val", "test"):
        ns.subset = sub
        cmd_render(ns)
    cmd_validate(argparse.Namespace(root=out / "compsynth", n_human=20, split_dir=args.split_dir))
    from .loader import CompFFDEval, CompFFDTrain
    from .splits import load_split
    sp = load_split("S-bal-01", Path(args.split_dir))
    tr = CompFFDTrain(db, load_face_db(db, "train"), sp, seed=0, epoch_len=16, rho_a0=0.25)
    b = [tr[i] for i in range(len(tr))]
    print("train online:", Counter(x["pair"] for x in b).most_common(5), "y_bin:", Counter(x["y_bin"] for x in b))
    print("  image", b[0]["image"].shape, b[0]["image"].dtype, "region_w", b[0]["region_w"].shape,
          "y_art", b[0]["y_art"].tolist())
    te = CompFFDEval(read_manifest(out / "compsynth" / "manifest" / "val"), out / "compsynth", db, sp, cells="seen")
    print("val (chỉ ô seen của S-bal-01):", len(te), "mẫu; ví dụ", te[1]["pair"], te[1]["y_art"].tolist())


def cmd_paths(args):
    """In mọi khóa trong file paths đã resolve; đánh dấu đường dẫn có/chưa có trên đĩa."""
    P = args.paths_obj
    print("file:", P.file)
    for sec, kv in P.raw.items():
        for k, raw in kv.items():
            if (sec, k) in PATH_KEYS:
                v = P.path(sec, k)
                shown = "(trống)" if v is None else f"{v}  [{'có' if v.exists() else 'CHƯA CÓ'}]"
            else:
                shown = "(trống)" if raw == "" else raw
            print(f"  [{sec}].{k} = {shown}")


# Cờ dòng lệnh → (section, key, kiểu) trong paths.toml. Cờ để None thì lấy từ file.
#   path     : bắt buộc, resolve thành Path; trống → báo lỗi
#   optional : resolve thành Path; trống → None
#   value    : giữ nguyên giá trị (chuỗi/số); trống → None
FROM_PATHS = {
    "p1": {"ffpp_root": ("datasets", "ffpp_root", "path"),
           "ffpp_splits": ("datasets", "ffpp_split_dir", "path"),
           "compression": ("datasets", "ffpp_compression", "value"),
           "out": ("output", "face_db", "path"),
           "dlib81": ("models", "dlib81_predictor", "path"),
           "bisenet_repo": ("models", "bisenet_repo", "path"),
           "bisenet_ckpt": ("models", "bisenet_ckpt", "path"),
           "insightface_root": ("models", "insightface_root", "optional"),
           "device": ("run", "device", "value")},
    "render": {"face_db": ("output", "face_db", "path"),
               "out": ("output", "compsynth", "path"),
               "llm_url": ("llm", "url", "value"),
               "llm_model": ("llm", "model", "value"),
               "llm_concurrency": ("llm", "concurrency", "value"),
               "llm_revision": ("llm", "revision", "value"),
               "sd_model": ("models", "sd_inpaint_model", "value"),
               "base_seed": ("run", "base_seed", "value"),
               "device": ("run", "device", "value")},
    "validate": {"root": ("output", "compsynth", "path"),
                 "split_dir": ("splits", "compffd_split_dir", "path")},
    "demo": {"out": ("output", "demo", "path"),
             "split_dir": ("splits", "compffd_split_dir", "path")},
}
PATH_KEYS = {
    ("datasets", k) for k in ("ffpp_root", "ffpp_split_dir", "rldf_root", "celebdf_v2_root", "dfdc_root",
                              "df40_root", "diff_root")
} | {("splits", "compffd_split_dir")} | {
    ("models", k) for k in ("dlib81_predictor", "bisenet_repo", "bisenet_ckpt", "insightface_root", "hf_cache")
} | {("output", k) for k in ("root", "face_db", "compsynth", "demo")}


def fill_from_paths(args, P: Paths):
    for dest, (sec, key, kind) in FROM_PATHS.get(args.cmd, {}).items():
        if getattr(args, dest, None) is not None:
            continue                                  # cờ dòng lệnh ghi đè file
        if kind == "path":
            v = P.require(sec, key)
        elif kind == "optional":
            v = P.path(sec, key)
        else:
            v = P.value(sec, key)
        setattr(args, dest, v)
    if args.cmd == "render":
        if args.llm_url and not args.no_llm and not args.llm_model:
            raise SystemExit(f"[llm].url đã đặt nhưng [llm].model trống ({P.file})")
        if args.a6 and not args.sd_model:
            raise SystemExit(f"--a6 cần [models].sd_inpaint_model ({P.file})")
    hf = P.path("models", "hf_cache")
    if hf is not None:
        os.environ.setdefault("HF_HOME", str(hf))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="preprocessing.cli")
    ap.add_argument("--paths", default=None, help="file TOML đường dẫn (mặc định preprocessing/paths.local.toml "
                                                  "nếu có, không thì preprocessing/paths.toml)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("paths", help="in đường dẫn đã resolve và kiểm tra tồn tại")
    p.set_defaults(fn=cmd_paths)
    p = sub.add_parser("p1", help="P1: chuẩn hóa mặt từ video real FF++ → face_db")
    p.add_argument("--ffpp-root")
    p.add_argument("--ffpp-splits", help="thư mục chứa train.json/val.json/test.json của FF++")
    p.add_argument("--out", help="thư mục face_db")
    p.add_argument("--dlib81")
    p.add_argument("--bisenet-repo")
    p.add_argument("--bisenet-ckpt")
    p.add_argument("--insightface-root")
    p.add_argument("--compression")
    p.add_argument("--device")
    p.set_defaults(fn=cmd_p1)
    p = sub.add_parser("render", help="P2–P5: render val/test/train_pool từ face_db")
    p.add_argument("--face-db")
    p.add_argument("--subset", choices=["train_pool", "val", "test"], required=True)
    p.add_argument("--out", help="thư mục dataset CompSynth")
    p.add_argument("--a6", action="store_true", help="render cả ô A6 (cần GPU + diffusers)")
    p.add_argument("--sd-model", help="model SD inpainting cho A6")
    p.add_argument("--include-a0", action="store_true", help="thêm cột A0 cho val (test luôn có)")
    p.add_argument("--per-frame", type=int, default=12, help="train_pool: số recipe mỗi frame")
    p.add_argument("--pool-real", action="store_true", help="train_pool: thêm mẫu real cho mỗi frame")
    p.add_argument("--llm-url", help="endpoint OpenAI-compatible, ví dụ http://localhost:8000/v1")
    p.add_argument("--llm-model")
    p.add_argument("--no-llm", action="store_true", help="bỏ L5 lượt này dù [llm].url đã đặt")
    p.add_argument("--llm-revision", help="revision model (chỉ để ghi vào thông tin LLM)")
    p.add_argument("--llm-concurrency", type=int, help="số request L5 gửi song song (mặc định [llm].concurrency)")
    p.add_argument("--base-seed", type=int)
    p.add_argument("--limit", type=int, default=0, help="chỉ xử lý N frame đầu (chạy thử)")
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--device")
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("validate", help="P4 toàn cục + dataset card")
    p.add_argument("--root", help="thư mục dataset CompSynth")
    p.add_argument("--split-dir", help="thư mục S-bal-*.json")
    p.add_argument("--n-human", type=int, default=C.HUMAN_CHECK_N)
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("demo", help="MINH HỌA trên mặt tổng hợp")
    p.add_argument("--out")
    p.add_argument("--split-dir")
    p.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    args.paths_obj = load_paths(args.paths)
    fill_from_paths(args, args.paths_obj)
    args.fn(args)


if __name__ == "__main__":
    main()
