"""P1 — Chuẩn hóa khuôn mặt (offline, chạy một lần, cache vào face_db/).

video real → lấy frame đều → RetinaFace (5 điểm) → căn 336×336 → landmark 81 (dlib)
→ BiSeNet 19 lớp → gộp 5 vùng không chồng lấp → QC → face_db/<frame_id>.npz

Phần gộp vùng, căn chỉnh, QC chỉ cần numpy/cv2 và đã chạy thử trên ảnh tổng hợp (tests/).
Ba wrapper mô hình (RetinaFaceDetector, Landmarker81, BiSeNetParser) CHƯA CHẠY THỬ: máy local
chưa có FF++, checkpoint và GPU.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import config as C


# ---------------------------------------------------------------- frame
def sample_frame_indices(n_total: int, k: int) -> list[int]:
    """k frame cách đều, bỏ hai đầu (giống cách lấy frame thường dùng với FF++)."""
    if n_total <= 0:
        return []
    k = min(k, n_total)
    return sorted({int(round(x)) for x in np.linspace(0, n_total - 1, k + 2)[1:-1]})


def read_frames(video_path: Path, k: int) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for idx in sample_frame_indices(n, k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if ok:
            out.append((idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return out


# ---------------------------------------------------------------- căn chỉnh
def align_template(size: int = C.IMG_SIZE, scale: float = C.ALIGN_SCALE) -> np.ndarray:
    t = np.asarray(C.ARCFACE_112, np.float32)
    return (t - 56.0) * scale + size / 2.0


def align_face(img: np.ndarray, kps5: np.ndarray, size: int = C.IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Similarity transform 5 điểm → template. Trả về (ảnh căn, ma trận 2×3)."""
    M, _ = cv2.estimateAffinePartial2D(np.asarray(kps5, np.float32), align_template(size), method=cv2.LMEDS)
    if M is None:
        raise ValueError("không ước lượng được phép căn chỉnh")
    warped = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return warped, M


def transform_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32)
    return pts @ M[:, :2].T + M[:, 2]


# ---------------------------------------------------------------- gộp vùng
def boundary_band(landmarks: np.ndarray, width: int, size: int = C.IMG_SIZE) -> np.ndarray:
    """Dải rộng `width` px quanh bao lồi 81 landmark (dilate − erode)."""
    hull = cv2.convexHull(np.round(landmarks).astype(np.int32))
    m = np.zeros((size, size), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    a, b = width // 2, width - width // 2
    ker = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    return (cv2.dilate(m, ker(a)) - cv2.erode(m, ker(b))).astype(bool)


def merge_regions(parse_map: np.ndarray, landmarks: np.ndarray, boundary_w: int) -> np.ndarray:
    """parse_map 19 lớp → region_map uint8 (0 = nền, i+1 = REGIONS[i]); không chồng lấp."""
    masks = {}
    for r, names in C.REGION_FROM_PARSING.items():
        masks[r] = np.isin(parse_map, [C.PARSING_CLASSES[n] for n in names])
    masks["boundary"] = boundary_band(landmarks, boundary_w, parse_map.shape[0])
    out = np.zeros(parse_map.shape, np.uint8)
    taken = np.zeros(parse_map.shape, bool)
    for r in C.REGION_PRIORITY:                    # eyes > mouth > nose > boundary > skin
        m = masks[r] & ~taken
        out[m] = C.REGIONS.index(r) + 1
        taken |= m
    return out


def region_masks(region_map: np.ndarray) -> dict[str, np.ndarray]:
    return {r: region_map == i + 1 for i, r in enumerate(C.REGIONS)}


# ---------------------------------------------------------------- QC
_MODEL3D = np.array([[0.0, 0.0, 0.0],          # đỉnh mũi (30)
                     [0.0, -330.0, -65.0],     # cằm (8)
                     [-225.0, 170.0, -135.0],  # khóe mắt ngoài phải (36)
                     [225.0, 170.0, -135.0],   # khóe mắt ngoài trái (45)
                     [-150.0, -150.0, -125.0], # khóe miệng phải (48)
                     [150.0, -150.0, -125.0]]) # khóe miệng trái (54)
_IDX6 = [30, 8, 36, 45, 48, 54]


def estimate_yaw_deg(landmarks: np.ndarray, size: int = C.IMG_SIZE) -> float:
    """Ước lượng yaw thô bằng solvePnP với mô hình 3D chung (đủ cho QC ngưỡng 60°)."""
    pts = np.asarray(landmarks, np.float64)[_IDX6]
    f = float(size)
    cam = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], np.float64)
    ok, rvec, _ = cv2.solvePnP(_MODEL3D, pts, cam, np.zeros(4), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return float("nan")
    R, _ = cv2.Rodrigues(rvec)
    return float(np.degrees(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))))


def qc_frame(region_map: np.ndarray, landmarks: np.ndarray) -> dict:
    n = region_map.size
    area = {r: float((region_map == i + 1).sum()) / n for i, r in enumerate(C.REGIONS)}
    yaw = estimate_yaw_deg(landmarks, region_map.shape[0])
    reasons = [f"area_{r}<{C.QC_MIN_AREA[r]}" for r in C.REGIONS if area[r] < C.QC_MIN_AREA[r]]
    if not np.isfinite(yaw) or abs(yaw) > C.QC_MAX_YAW_DEG:
        reasons.append(f"yaw={yaw:.1f}")
    return {"area": area, "yaw": yaw, "pass": not reasons, "reasons": reasons}


# ---------------------------------------------------------------- bản ghi face_db
@dataclass
class FaceRecord:
    frame_id: str                  # ví dụ ff_953_f012
    image: np.ndarray              # uint8 336×336×3, RGB
    landmarks: np.ndarray          # float32 81×2, toạ độ trên ảnh đã căn
    region_map: np.ndarray         # uint8 336×336, 0..5
    meta: dict = field(default_factory=dict)   # dataset, video, frame, identity, subset, boundary_w, qc

    def save(self, face_db: Path) -> Path:
        face_db.mkdir(parents=True, exist_ok=True)
        p = face_db / f"{self.frame_id}.npz"
        np.savez_compressed(p, image=self.image, landmarks=self.landmarks.astype(np.float32),
                            region_map=self.region_map, meta=json.dumps(self.meta, ensure_ascii=False))
        return p

    @classmethod
    def load(cls, path: Path) -> "FaceRecord":
        z = np.load(path, allow_pickle=False)
        return cls(Path(path).stem, z["image"], z["landmarks"], z["region_map"], json.loads(str(z["meta"])))


def frame_seed(frame_id: str, tag: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.sha256(f"{tag}|{frame_id}".encode()).digest()[:4], "little")


def build_record(frame_id: str, aligned: np.ndarray, landmarks: np.ndarray, parse_map: np.ndarray,
                 meta: dict) -> FaceRecord:
    """Phần thuần numpy của P1 (sau khi đã có ảnh căn, landmark, parse map)."""
    rng = np.random.default_rng(frame_seed(frame_id, "boundary_w"))
    bw = int(rng.integers(C.BOUNDARY_WIDTH[0], C.BOUNDARY_WIDTH[1] + 1))
    rmap = merge_regions(parse_map, landmarks, bw)
    meta = dict(meta, boundary_w=bw, qc=qc_frame(rmap, landmarks))
    return FaceRecord(frame_id, aligned, np.asarray(landmarks, np.float32), rmap, meta)


# ---------------------------------------------------------------- wrapper mô hình (CHƯA CHẠY THỬ)
class RetinaFaceDetector:
    """RetinaFace qua insightface (det_10g trong gói buffalo_l). Trả về mặt có điểm cao nhất."""

    def __init__(self, ctx_id: int = 0, det_size: int = 640, root: Path | None = None):
        # Lock Windows không có các gói nvidia-*: onnxruntime-gpu dùng lại DLL CUDA/cuDNN đi kèm torch.
        # Phải import torch TRƯỚC onnxruntime (xem docstring onnxruntime.preload_dlls).
        try:
            import torch  # noqa: F401
        except ImportError:
            pass
        import onnxruntime
        if ctx_id >= 0 and hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()      # đã import torch → bỏ qua; không thì tìm ở nvidia-* / PATH
        want_gpu = ctx_id >= 0 and "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        providers = (["CUDAExecutionProvider"] if want_gpu else []) + ["CPUExecutionProvider"]
        from insightface.app import FaceAnalysis
        kw = {"root": str(root)} if root else {}           # None → mặc định ~/.insightface
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=providers, **kw)
        self.app.prepare(ctx_id=ctx_id if want_gpu else -1, det_size=(det_size, det_size))
        # Provider thực dùng (CUDA nạp DLL lỗi thì onnxruntime tự lùi về CPU): ghi vào stats của P1
        self.provider = self.app.models["detection"].session.get_providers()[0]
        if ctx_id >= 0 and self.provider != "CUDAExecutionProvider":
            print("CẢNH BÁO: RetinaFace chạy trên CPU (onnxruntime không dùng được CUDA). Kết quả như nhau, chỉ "
                  "chậm hơn. Kiểm tra: python -c \"import torch, onnxruntime as o; o.preload_dlls(); "
                  "print(o.get_available_providers())\"", flush=True)

    def __call__(self, rgb: np.ndarray):
        faces = self.app.get(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not faces:
            return None
        f = max(faces, key=lambda x: x.det_score * (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        return {"bbox": np.asarray(f.bbox, np.float32), "kps": np.asarray(f.kps, np.float32),
                "score": float(f.det_score)}


class Landmarker81:
    """dlib shape_predictor_81_face_landmarks.dat (cùng file SBI dùng)."""

    def __init__(self, predictor_path: Path):
        import dlib
        self.dlib = dlib
        self.pred = dlib.shape_predictor(str(predictor_path))

    def __call__(self, rgb: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = [int(v) for v in bbox]
        shape = self.pred(rgb, self.dlib.rectangle(x0, y0, x1, y1))
        return np.array([[p.x, p.y] for p in shape.parts()], np.float32)


class BiSeNetParser:
    """BiSeNet của zllrunning/face-parsing.PyTorch (checkpoint 79999_iter.pth).

    `repo_dir` phải chứa model.py của repo đó (BiSeNet không có trên pip).
    """

    def __init__(self, repo_dir: Path, ckpt: Path, device: str = "cuda"):
        import sys
        import torch
        sys.path.insert(0, str(repo_dir))
        from model import BiSeNet  # type: ignore
        self.torch, self.device = torch, device
        self.net = BiSeNet(n_classes=19).to(device).eval()
        self.net.load_state_dict(torch.load(ckpt, map_location=device))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        t = self.torch
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        x = t.from_numpy(x).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        with t.no_grad():
            out = self.net((x - self.mean) / self.std)[0]
        lab = out.argmax(1)[0].byte().cpu().numpy()
        return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)


def process_frame(rgb: np.ndarray, frame_id: str, meta: dict, det, lmk, parser) -> FaceRecord | None:
    d = det(rgb)
    if d is None:
        return None
    aligned, M = align_face(rgb, d["kps"])
    box = transform_points(d["bbox"].reshape(2, 2), M).reshape(-1)
    landmarks = lmk(aligned, box)
    parse_map = parser(aligned)
    return build_record(frame_id, aligned, landmarks, parse_map, dict(meta, det_score=d["score"]))


VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


def real_video_dir(ffpp_root: Path, compression: str) -> Path:
    """Thư mục video real, tự nhận theo bố cục bên trong ffpp_root:
    - bản phẳng kiểu Kaggle (xdxd003/ff-c23): <root>/original/*.mp4
    - bản chính thức (script tải của FF++):  <root>/original_sequences/youtube/<compression>/videos/*.mp4"""
    root = Path(ffpp_root)
    candidates = [root / "original", root / "original_sequences" / "youtube" / compression / "videos"]
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError(f"không tìm thấy thư mục video real trong {root}; đã thử: "
                            + ", ".join(str(c.relative_to(root)) for c in candidates))


def index_videos(vdir: Path) -> dict[str, Path]:
    """{video_id 3 chữ số: đường dẫn}. Nhận '000.mp4', 'id000.mp4'... (lấy 3 chữ số đầu).
    Báo lỗi, không đoán, khi: tên theo cặp '000_003' (đó là video FAKE của FF++), hoặc một id khớp nhiều file."""
    import re
    if not Path(vdir).is_dir():
        raise FileNotFoundError(f"không có thư mục video real: {vdir}")
    out: dict[str, Path] = {}
    pair_named = []
    for p in sorted(Path(vdir).iterdir()):
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        if re.fullmatch(r"\d{3}_\d{3}", p.stem):
            pair_named.append(p.name)
            continue
        m = re.search(r"(\d{3})", p.stem)
        if not m:
            continue
        vid = m.group(1)
        if vid in out:
            raise ValueError(f"id {vid} khớp nhiều file: {out[vid].name}, {p.name} trong {vdir}")
        out[vid] = p
    if pair_named and not out:
        raise ValueError(f"{vdir} chứa video đặt tên theo cặp ({pair_named[0]}, ...): đây là video FAKE. "
                         f"Kiểm tra [datasets].ffpp_root (phải chứa original/ hoặc original_sequences/)")
    return out


def run_p1(ffpp_root: Path, ffpp_split_dir: Path, out_dir: Path, predictor_path: Path,
           bisenet_repo: Path, bisenet_ckpt: Path, compression: str = "c23", device: str = "cuda",
           insightface_root: Path | None = None, frames_per_video: int | None = None,
           max_per_subset: dict[str, int] | None = None) -> dict:
    """Chạy P1 trên video real FF++. Chỉ dùng video REAL; video fake của các phương pháp không dùng.

    Mặc định chạy toàn bộ (C.FRAMES_PER_VIDEO frame mỗi video). Chạy thử nhỏ:
      frames_per_video — số frame lấy mỗi video (ghi đè C.FRAMES_PER_VIDEO);
      max_per_subset   — {subset: n}: dừng subset khi đã có n frame ĐẠT QC; subset không có trong dict thì bỏ qua.
    """
    import time
    from splits import ffpp_video_subsets
    subsets = ffpp_video_subsets(ffpp_split_dir)
    t_init = time.time()
    gpu = int(device.split(":")[1]) if device.startswith("cuda:") else (0 if device.startswith("cuda") else -1)
    det = RetinaFaceDetector(ctx_id=gpu, root=insightface_root)
    lmk = Landmarker81(predictor_path)
    parser = BiSeNetParser(bisenet_repo, bisenet_ckpt, device)
    t_init = time.time() - t_init
    t_proc = time.time()
    vdir = real_video_dir(ffpp_root, compression)
    print(f"P1: đọc video real từ {vdir}")
    videos = index_videos(vdir)
    missing = sorted(v for v in subsets if v not in videos)
    if missing:
        print(f"CẢNH BÁO: {len(missing)}/{len(subsets)} video trong split không có ở {vdir}, ví dụ {missing[:5]}")
    stats = {"frames": 0, "no_face": 0, "qc_fail": 0, "missing_video": len(missing),
             "detector_provider": getattr(det, "provider", None)}
    index = []
    passed = {s: 0 for s in ("train", "val", "test")}

    def full(subset):
        return max_per_subset is not None and passed[subset] >= max_per_subset.get(subset, 0)
    for vid, subset in sorted(subsets.items()):
        if vid not in videos or full(subset):
            continue
        if max_per_subset is not None and all(full(s) for s in passed):
            break
        for fidx, rgb in read_frames(videos[vid], frames_per_video or C.FRAMES_PER_VIDEO[subset]):
            if full(subset):
                break
            fid = f"ff_{vid}_f{fidx:03d}"
            meta = {"dataset": "FF++", "compression": compression, "video": vid, "frame": fidx,
                    "identity": vid, "subset": subset}
            rec = process_frame(rgb, fid, meta, det, lmk, parser)
            stats["frames"] += 1
            if rec is None:
                stats["no_face"] += 1
                continue
            rec.save(out_dir)          # lưu cả frame trượt QC để EDA; loader bỏ qua qc.pass = False
            stats["qc_fail"] += int(not rec.meta["qc"]["pass"])
            passed[subset] += int(rec.meta["qc"]["pass"])
            index.append({"frame_id": fid, **{k: meta[k] for k in ("video", "frame", "subset")},
                          "qc_pass": rec.meta["qc"]["pass"]})
    stats["qc_pass_per_subset"] = passed
    stats["model_init_sec"] = round(t_init, 1)          # nạp RetinaFace + dlib + BiSeNet
    stats["process_sec"] = round(time.time() - t_proc, 1)   # đọc video + xử lý frame (không gồm nạp model)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (out_dir / "index.json").write_text(json.dumps({"stats": stats, "frames": index}, indent=1), encoding="utf-8")
    return stats


def load_face_db(face_db: Path, subset: str | None = None, qc_only: bool = True) -> list[str]:
    """Danh sách frame_id trong face_db, lọc theo subset và QC (đọc index.json nếu có)."""
    idx = Path(face_db) / "index.json"
    if idx.exists():
        rows = json.loads(idx.read_text(encoding="utf-8"))["frames"]
    else:
        rows = []
        for p in sorted(Path(face_db).glob("*.npz")):
            m = FaceRecord.load(p).meta
            rows.append({"frame_id": p.stem, "subset": m.get("subset"), "qc_pass": m["qc"]["pass"]})
    return [r["frame_id"] for r in rows
            if (subset is None or r["subset"] == subset) and (r["qc_pass"] or not qc_only)]
