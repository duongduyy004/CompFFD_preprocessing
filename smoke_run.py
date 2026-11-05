"""Chạy thử nhỏ end-to-end trên FF++ THẬT, từ P1 tới hết phần không cần LLM (P1 → P2 → P3 L4/L6 → P4 → P5).

Mục đích: kiểm tra model P1 (RetinaFace, dlib81, BiSeNet), đường dẫn và render trên vài frame trước khi chạy đủ.
Bỏ L5 (paraphrase bằng LLM): render luôn chạy với --no-llm. CHƯA CHẠY THỬ trên FF++ thật.

Chạy từ thư mục gốc repo, dùng cùng paths.toml / paths.local.toml như cli.py:
    python smoke_run.py                      # 10 ảnh: 4 train, 3 val, 3 test (1 frame mỗi video)
    python smoke_run.py --n 10 --a6          # thêm ô A6 (SD inpainting fp16, GPU, tải ~2,1 GB lần đầu)
    python smoke_run.py --device cpu         # máy không có GPU NVIDIA (bỏ --a6)
    python smoke_run.py --out D:/tmp/smoke --overwrite

Output (mặc định <output.root>/smoke/, KHÔNG đụng face_db/compsynth chính):
    face_db/            P1: <frame_id>.npz + index.json
    compsynth/          P2–P5: manifest/, masks/, images/ (val/test), p4_*.json, human_check/, dataset_card.md
    smoke_summary.json  môi trường (torch/CUDA/GPU, provider onnxruntime), thời gian từng bước, số mẫu đạt,
                        kết quả hygiene, ước tính thô thời gian chạy đủ
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cli
import config as C
from p1_face import load_face_db, real_video_dir, run_p1
from paths import load_paths
from splits import ffpp_video_subsets
from storage import read_manifest


def split_counts(n: int) -> dict[str, int]:
    """n ảnh → train/val/test theo tỉ lệ ~4:3:3, mỗi subset ít nhất 1."""
    if n < 3:
        raise SystemExit("--n phải ≥ 3 (cần ít nhất 1 frame cho mỗi train/val/test)")
    k = max(1, round(0.3 * n))
    return {"train": n - 2 * k, "val": k, "test": k}


def environment(device: str) -> dict:
    """Phiên bản thư viện + GPU + provider onnxruntime (import torch TRƯỚC onnxruntime như P1)."""
    env = {"python": sys.version.split()[0]}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        if env["cuda_available"]:
            env["gpu"] = torch.cuda.get_device_name(0)
            env["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError as e:
        env["torch"] = f"THIẾU ({e})"
    for mod in ("torchvision", "onnxruntime", "insightface", "dlib", "cv2", "diffusers"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "có")
        except ImportError as e:
            env[mod] = f"THIẾU ({e})"
    try:
        import onnxruntime as ort
        if device.startswith("cuda") and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        env["onnxruntime_providers"] = ort.get_available_providers()
    except ImportError:
        pass
    return env


def check_inputs(P, a6: bool) -> dict:
    """Mọi đường dẫn P1 cần phải có trên đĩa; báo MỘT lần tất cả cái còn thiếu."""
    need = {"[datasets].ffpp_root": P.path("datasets", "ffpp_root"),
            "[datasets].ffpp_split_dir": P.path("datasets", "ffpp_split_dir"),
            "[models].dlib81_predictor": P.path("models", "dlib81_predictor"),
            "[models].bisenet_repo": P.path("models", "bisenet_repo"),
            "[models].bisenet_ckpt": P.path("models", "bisenet_ckpt")}
    missing = [f"{k} = {'(trống)' if v is None else v}" for k, v in need.items() if v is None or not v.exists()]
    repo = need["[models].bisenet_repo"]
    if repo is not None and repo.exists() and not (repo / "model.py").exists():
        missing.append(f"[models].bisenet_repo không có model.py: {repo}")
    if not missing:
        try:
            real_video_dir(need["[datasets].ffpp_root"], P.value("datasets", "ffpp_compression", "c23"))
        except Exception as e:      # không thấy thư mục video real ở cả hai bố cục
            missing.append(f"[datasets].ffpp_root: {e}")
    if missing:
        raise SystemExit(f"Thiếu đầu vào (sửa {P.file}):\n  - " + "\n  - ".join(missing))
    if a6 and not P.value("models", "sd_inpaint_model"):
        raise SystemExit("--a6 cần [models].sd_inpaint_model")
    return {k: str(v) for k, v in need.items()}


def full_run_estimate(split_dir: Path, summary: dict) -> dict:
    """Ước tính THÔ thời gian chạy đủ từ số đo smoke. Smoke có ít frame nên chi phí khởi động tiến trình
    render chiếm phần lớn → con số render là cận trên; P1 đã tách thời gian nạp model."""
    subsets = ffpp_video_subsets(split_dir)
    n_vid = {s: sum(v == s for v in subsets.values()) for s in ("train", "val", "test")}
    frames = {s: n_vid[s] * C.FRAMES_PER_VIDEO[s] for s in n_vid}
    p1 = summary["steps"]["P1"]
    est = {"full_frames": frames}
    if p1.get("frames"):
        per = p1["process_sec"] / p1["frames"]
        est["P1_sec_per_frame"] = round(per, 3)
        est["P1_full_hours"] = round(per * sum(frames.values()) / 3600, 2)
    for sub, fs in (("train_pool", "train"), ("val", "val"), ("test", "test")):
        st = summary["steps"].get(sub)
        if st and st["frames"]:
            per = st["render_sec"] / st["frames"]
            est[f"{sub}_sec_per_frame"] = round(per, 3)
            est[f"{sub}_full_hours_upper"] = round(per * frames[fs] / 3600, 2)
    return est


def main(argv=None):
    ap = argparse.ArgumentParser(prog="smoke_run.py", description=__doc__.split("\n")[0])
    ap.add_argument("--paths", default=None, help="file TOML đường dẫn (mặc định như cli.py)")
    ap.add_argument("--n", type=int, default=10, help="tổng số ảnh mặt (frame đạt QC) lấy ở P1")
    ap.add_argument("--out", default=None, help="thư mục output (mặc định <output.root>/smoke)")
    ap.add_argument("--overwrite", action="store_true", help="xóa thư mục --out cũ trước khi chạy")
    ap.add_argument("--a6", action="store_true", help="render cả ô A6 (cần GPU + diffusers)")
    ap.add_argument("--workers", type=int, default=2, help="số tiến trình render CPU")
    ap.add_argument("--per-frame", type=int, default=12, help="train_pool: số recipe mỗi frame")
    ap.add_argument("--device", default=None, help="cuda | cuda:1 | cpu (mặc định [run].device)")
    args = ap.parse_args(argv)

    P = load_paths(args.paths)
    device = args.device or P.value("run", "device", "cuda")
    inputs = check_inputs(P, args.a6)
    env = environment(device)
    print("== Môi trường:", json.dumps(env, ensure_ascii=False), flush=True)
    if device.startswith("cuda") and not env.get("cuda_available"):
        raise SystemExit("device = cuda nhưng torch không thấy GPU. Kiểm tra driver NVIDIA / bản torch cu132, "
                         "hoặc chạy với --device cpu (khi đó bỏ --a6).")
    if args.a6 and not device.startswith("cuda"):
        raise SystemExit("--a6 cần GPU (SD inpainting trên CPU quá chậm)")
    if device.startswith("cuda") and "CUDAExecutionProvider" not in env.get("onnxruntime_providers", []):
        print("CẢNH BÁO: onnxruntime không có CUDAExecutionProvider → RetinaFace sẽ chạy trên CPU (chậm hơn).")
    out = Path(args.out).resolve() if args.out else P.output_root / "smoke"
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{out} đã có dữ liệu. Thêm --overwrite để xóa và chạy lại, hoặc đổi --out.")
        shutil.rmtree(out)
    face_db, comp = out / "face_db", out / "compsynth"
    want = split_counts(args.n)
    common = ["--paths", str(P.file)]
    summary = {"n": args.n, "per_subset": want, "out": str(out), "paths_file": str(P.file), "device": device,
               "environment": env, "inputs": inputs, "steps": {}}

    # ---- P1: chuẩn hóa mặt (1 frame mỗi video, dừng khi mỗi subset đủ số frame đạt QC)
    t = time.time()
    stats = run_p1(P.require("datasets", "ffpp_root"), P.require("datasets", "ffpp_split_dir"), face_db,
                   P.require("models", "dlib81_predictor"), P.require("models", "bisenet_repo"),
                   P.require("models", "bisenet_ckpt"), P.value("datasets", "ffpp_compression", "c23"),
                   device, insightface_root=P.path("models", "insightface_root"),
                   frames_per_video=1, max_per_subset=want)
    summary["steps"]["P1"] = {"sec": round(time.time() - t, 1), **stats}
    print("P1:", json.dumps(stats, ensure_ascii=False), flush=True)
    short = {s: n for s, n in want.items() if stats["qc_pass_per_subset"][s] < n}
    if short:
        print(f"CẢNH BÁO: thiếu frame đạt QC ở {short} (đã có {stats['qc_pass_per_subset']})")
    if any(len(load_face_db(face_db, s)) == 0 for s in want):
        raise SystemExit("P1 không ra frame đạt QC cho ít nhất một subset: dừng (xem face_db/index.json)")

    # ---- P2–P5: render 3 subset, không LLM (P3 chỉ sinh L4 template + L6 hỏi–đáp)
    for subset in ("train_pool", "val", "test"):
        t = time.time()
        argv_r = common + ["render", "--face-db", str(face_db), "--subset", subset, "--out", str(comp),
                           "--no-llm", "--workers", str(args.workers), "--per-frame", str(args.per_frame)]
        if subset == "val":
            argv_r.append("--include-a0")
        if args.a6:
            argv_r.append("--a6")
        print("\n$ python cli.py " + " ".join(argv_r[2:]), flush=True)
        if args.device:
            argv_r += ["--device", args.device]
        cli.main(argv_r)
        rep = json.loads((comp / f"p4_{subset}.json").read_text(encoding="utf-8"))
        summary["steps"][subset] = {"sec": round(time.time() - t, 1), "render_sec": rep["render_sec"],
                                    "frames": rep["frames"], "kept": rep["kept"], "p4": rep["p4"]}

    # ---- P4 toàn cục: vệ sinh split (identity, leakage nhãn/text) + dataset card + ảnh kiểm tay
    t = time.time()
    print("\n$ python cli.py validate --root " + str(comp), flush=True)
    code = 0
    try:
        cli.main(common + ["validate", "--root", str(comp), "--n-human", "20"])
    except SystemExit as e:                     # 1 = lỗi leakage/identity, 2 = thiếu train_pool
        code = e.code if isinstance(e.code, int) else 1
    hyg = json.loads((comp / "p4_global.json").read_text(encoding="utf-8"))["hygiene"]
    summary["steps"]["validate"] = {"sec": round(time.time() - t, 1), "exit_code": code,
                                    "hygiene": {k: v for k, v in hyg.items() if k != "examples"}}
    summary["rows"] = {s: len(read_manifest(comp / "manifest" / s)) for s in ("train_pool", "val", "test")}
    summary["estimate"] = full_run_estimate(P.require("datasets", "ffpp_split_dir"), summary)
    (out / "smoke_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n== TÓM TẮT")
    for k, v in summary["steps"].items():
        extra = f", kept={v['kept']}/{v['frames']} frame" if "kept" in v else ""
        print(f"  {k:<10} {v['sec']:>7.1f} s{extra}")
    print(f"  số mẫu: {summary['rows']}")
    print(f"  P1: nạp model {summary['steps']['P1']['model_init_sec']} s, "
          f"detector chạy trên {summary['steps']['P1'].get('detector_provider')}")
    print(f"  ước tính THÔ chạy đủ (không gồm A6 nếu không bật --a6, không gồm L5): "
          f"{json.dumps(summary['estimate'], ensure_ascii=False)}")
    print(f"  validate exit code: {code} ({'OK' if code == 0 else 'LỖI, xem compsynth/p4_global.json'})")
    print(f"  ảnh kiểm tay: {comp / 'human_check'}")
    print(f"  tóm tắt: {out / 'smoke_summary.json'}")
    return code


if __name__ == "__main__":       # bắt buộc trên Windows: render dùng multiprocessing spawn
    sys.exit(main())
