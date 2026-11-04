"""CLI cho preprocessing CompFFD. Chạy từ thư mục CompFFD/:

    py -m preprocessing.cli p1      --ffpp-root D:/data/FF++ --ffpp-splits D:/data/FF++/splits --out data/face_db \
                                    --dlib81 shape_predictor_81_face_landmarks.dat \
                                    --bisenet-repo third_party/face-parsing.PyTorch --bisenet-ckpt 79999_iter.pth
    py -m preprocessing.cli render  --face-db data/face_db --subset test --out data/compsynth_v1 [--a6] [--llm-url ...]
    py -m preprocessing.cli render  --face-db data/face_db --subset val  --out data/compsynth_v1 --include-a0
    py -m preprocessing.cli render  --face-db data/face_db --subset train_pool --per-frame 12 --out data/compsynth_v1
    py -m preprocessing.cli validate --root data/compsynth_v1
    py -m preprocessing.cli demo    --out _demo_out      # MINH HỌA: mặt tổng hợp, không cần FF++/GPU
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import artifacts
from . import config as C
from .companno import OpenAICompatLLM, annotate
from .compsynth import fixed_recipe, real_sample, render, stable_seed, target_ok
from .p1_face import FaceRecord, load_face_db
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
    llm = OpenAICompatLLM(args.llm_url, args.llm_model) if args.llm_url else None
    if args.a6:
        artifacts.INPAINTER = artifacts.SDInpainter(device=args.device)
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
        ann = annotate(s.L0, s.L1, s.L3, seed, llm)
        keep_px = save_pixels or (s.recipe is not None and s.recipe["artifact"] == "A6")
        row = sample_row(s, args.subset, ann, root, keep_px, write=False)
        err = check_row(row, s.image, face.image, s.L2["mask_bin"])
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
    path = write_manifest(rows, root / "manifest" / args.subset)
    rep = {"subset": args.subset, "frames": len(fids), "kept": len(rows), "per_cell": dict(per_cell),
           "kept_at_attempt": dict(retries),
           "p4": summarize(errors), "rejected_ids": [k for k, v in errors.items() if v][:200]}
    dump(rep, root / f"p4_{args.subset}.json")
    print(json.dumps({k: rep[k] for k in ("subset", "frames", "kept", "kept_at_attempt", "p4")}, ensure_ascii=False, indent=1))
    print("manifest:", path)
    return rep


def cmd_validate(args):
    root = Path(args.root)
    by = {}
    for s in ("train_pool", "val", "test"):
        p = root / "manifest" / s
        if p.with_suffix(".parquet").exists() or p.with_suffix(".jsonl").exists():
            by[s] = read_manifest(p)
    rep = {"hygiene": check_split_hygiene(by, load_all_splits()),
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
                 Path(args.bisenet_repo), Path(args.bisenet_ckpt), args.compression, args.device))


def cmd_demo(args):
    """MINH HỌA: 6 mặt tổng hợp (2 train, 2 val, 2 test) → render → validate → thử loader."""
    from .synthetic_face import synthetic_face
    out = Path(args.out)
    db = out / "face_db"
    subsets = ["train", "train", "val", "val", "test", "test"]
    for i, sub in enumerate(subsets):
        synthetic_face(100 + i, subset=sub).save(db)
    ns = argparse.Namespace(face_db=db, out=out / "compsynth", llm_url=None, llm_model=None, a6=False,
                            device="cpu", limit=0, max_attempts=5, base_seed=20261104, include_a0=True, per_frame=8,
                            pool_real=True)
    for sub in ("train_pool", "val", "test"):
        ns.subset = sub
        cmd_render(ns)
    cmd_validate(argparse.Namespace(root=out / "compsynth", n_human=20))
    from .loader import CompFFDEval, CompFFDTrain
    from .splits import load_split
    sp = load_split("S-bal-01")
    tr = CompFFDTrain(db, load_face_db(db, "train"), sp, seed=0, epoch_len=16, rho_a0=0.25)
    b = [tr[i] for i in range(len(tr))]
    print("train online:", Counter(x["pair"] for x in b).most_common(5), "y_bin:", Counter(x["y_bin"] for x in b))
    print("  image", b[0]["image"].shape, b[0]["image"].dtype, "region_w", b[0]["region_w"].shape,
          "y_art", b[0]["y_art"].tolist())
    te = CompFFDEval(read_manifest(out / "compsynth" / "manifest" / "val"), out / "compsynth", db, sp, cells="seen")
    print("val (chỉ ô seen của S-bal-01):", len(te), "mẫu; ví dụ", te[1]["pair"], te[1]["y_art"].tolist())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="preprocessing.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("p1")
    p.add_argument("--ffpp-root", required=True)
    p.add_argument("--ffpp-splits", required=True, help="thư mục chứa train.json/val.json/test.json của FF++")
    p.add_argument("--out", required=True)
    p.add_argument("--dlib81", required=True)
    p.add_argument("--bisenet-repo", required=True)
    p.add_argument("--bisenet-ckpt", required=True)
    p.add_argument("--compression", default="c23")
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_p1)
    p = sub.add_parser("render")
    p.add_argument("--face-db", required=True)
    p.add_argument("--subset", choices=["train_pool", "val", "test"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--a6", action="store_true", help="render cả ô A6 (cần GPU + diffusers)")
    p.add_argument("--include-a0", action="store_true", help="thêm cột A0 cho val (test luôn có)")
    p.add_argument("--per-frame", type=int, default=12, help="train_pool: số recipe mỗi frame")
    p.add_argument("--pool-real", action="store_true", help="train_pool: thêm mẫu real cho mỗi frame")
    p.add_argument("--llm-url", default=None, help="endpoint OpenAI-compatible, ví dụ http://localhost:8000/v1")
    p.add_argument("--llm-model", default=None)
    p.add_argument("--base-seed", type=int, default=20261104)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-attempts", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("validate")
    p.add_argument("--root", required=True)
    p.add_argument("--n-human", type=int, default=C.HUMAN_CHECK_N)
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("demo")
    p.add_argument("--out", default="_demo_out")
    p.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
