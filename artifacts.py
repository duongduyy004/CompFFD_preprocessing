"""Primitive artifact A0–A6 của CompSynth.

Mỗi hàm nhận ảnh real I (uint8 RGB), ngữ cảnh vùng, cường độ chuẩn hóa s ∈ [0, 1] và rng
(đã seed theo recipe), trả về ArtifactOut. Ảnh fake cuối cùng do compsynth.render ghép:
    I_fake = M ⊙ I' + (1 − M) ⊙ I
nên ở đây chỉ cần tạo I' (được phép thay đổi cả ảnh; phần ngoài M sẽ bị bỏ).

Ánh xạ s → tham số gốc theo bảng Mục 3.3 bản đầy đủ. Khoảng s thực dùng (STRENGTH_RANGE) chưa
hiệu chỉnh. A6 cần GPU + diffusers: CHƯA CHẠY THỬ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

import config as C


class ArtifactFailed(RuntimeError):
    """Không tạo được artifact hợp lệ với recipe này (ví dụ A5 vẫn lật tam giác). Bên gọi bốc lại recipe."""


@dataclass
class RegionCtx:
    region: str
    region_mask: np.ndarray        # bool H×W, vùng đích (trước artifact)
    region_map: np.ndarray         # uint8 H×W, 0..5
    landmarks: np.ndarray          # float32 81×2
    support: np.ndarray | None = None   # bool H×W, nơi mask mềm M > 0 (compsynth tính trước; A6 dùng làm mask SD)


@dataclass
class ArtifactOut:
    image: np.ndarray                          # I', float32 H×W×3 trong [0, 255]
    params: dict
    target_mask: np.ndarray | None = None      # thay cho region_mask khi dựng M (A5)
    region_map: np.ndarray | None = None       # region_map sau artifact (A5)
    extra: dict = field(default_factory=dict)


def _f(img):
    return img.astype(np.float32)


def _u(img):
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- A0: chỉ có seam
def a0_seam_only(img, ctx, s, rng):
    """Blend ảnh với chính nó sau khi dịch dưới 1 px: có seam, gần như không có nội dung artifact.
    Lưu ý: nội suy bilinear khi dịch dưới pixel cũng làm mịn nhẹ; cần đo trong pilot."""
    d = 0.2 + 0.7 * s
    th = rng.uniform(0, 2 * np.pi)
    dx, dy = d * np.cos(th), d * np.sin(th)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(_f(img), M, img.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return ArtifactOut(out, {"shift_px": round(d, 4), "dx": round(dx, 4), "dy": round(dy, 4)})


# ---------------------------------------------------------------- A1: blend boundary (kiểu SBI)
def _color_jitter(x, rng):
    """x float32 RGB [0,255]."""
    p = {"brightness": float(rng.uniform(-20, 20)), "contrast": float(rng.uniform(0.85, 1.15)),
         "saturation": float(rng.uniform(0.85, 1.15)), "hue_deg": float(rng.uniform(-6, 6))}
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + p["hue_deg"] / 2.0) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * p["saturation"], 0, 255)
    x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    x = (x - 128.0) * p["contrast"] + 128.0 + p["brightness"]
    return np.clip(x, 0, 255), p


def a1_blend(img, ctx, s, rng):
    src, p = _color_jitter(_f(img), rng)
    op = rng.choice(["none", "blur", "sharpen"])
    if op == "blur":
        sig = float(rng.uniform(0.5, 1.5))
        src = cv2.GaussianBlur(src, (0, 0), sig)
        p["blur_sigma"] = sig
    elif op == "sharpen":
        amt = float(rng.uniform(0.3, 1.0))
        src = np.clip(src + amt * (src - cv2.GaussianBlur(src, (0, 0), 1.0)), 0, 255)
        p["sharpen"] = amt
    h, w = img.shape[:2]
    ys, xs = np.nonzero(ctx.region_mask)
    cx, cy = (xs.mean(), ys.mean()) if len(xs) else (w / 2, h / 2)
    sc = float(rng.uniform(0.95, 1.05))
    tx, ty = [float(rng.uniform(-0.03, 0.03)) * w for _ in range(2)]
    A = cv2.getRotationMatrix2D((float(cx), float(cy)), 0.0, sc)
    A[:, 2] += (tx, ty)
    src = cv2.warpAffine(src, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # alpha là cường độ của A1 (như Δab của A2): trộn ngay trong I', để M (và nhãn L1/L2 tính từ M) giống mọi loại.
    alpha = 0.25 + 0.75 * s
    src = alpha * src + (1.0 - alpha) * _f(img)
    p.update(op=str(op), scale=round(sc, 4), shift=(round(tx / w, 4), round(ty / h, 4)), alpha=round(alpha, 4))
    return ArtifactOut(src, p)


# ---------------------------------------------------------------- A2: lệch màu / ánh sáng (Lab)
def a2_color(img, ctx, s, rng):
    lab = cv2.cvtColor(_f(img) / 255.0, cv2.COLOR_RGB2Lab)       # L ∈ [0,100]
    dab = 2.0 + 10.0 * s
    th = rng.uniform(0, 2 * np.pi)
    gamma = (1.4 if rng.random() < 0.5 else 0.7) ** s            # γ ∈ [0.7, 1.4]
    lab[..., 1] += dab * np.cos(th)
    lab[..., 2] += dab * np.sin(th)
    lab[..., 0] = 100.0 * np.power(np.clip(lab[..., 0] / 100.0, 0, 1), gamma)
    out = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0
    return ArtifactOut(np.clip(out, 0, 255), {"delta_ab": round(dab, 3), "ab_angle": round(float(th), 4),
                                              "gamma_L": round(float(gamma), 4)})


# ---------------------------------------------------------------- A3: resampling
_INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR,
           "bicubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA}
SR_FN: Callable[[np.ndarray, float], np.ndarray] | None = None     # gắn Real-ESRGAN nếu dùng biến thể SR
SR_P = 0.0                                                        # xác suất dùng biến thể SR


def a3_resample(img, ctx, s, rng):
    h, w = img.shape[:2]
    f = 1.5 + 2.5 * s                                             # hệ số downscale ∈ [1.5, 4]
    down = str(rng.choice(["nearest", "bilinear", "bicubic", "area"]))
    small = cv2.resize(img, (max(1, round(w / f)), max(1, round(h / f))), interpolation=_INTERP[down])
    if SR_FN is not None and rng.random() < SR_P:
        out = SR_FN(small, f)
        return ArtifactOut(_f(cv2.resize(out, (w, h))), {"factor": round(f, 3), "down": down, "up": "sr"})
    up = str(rng.choice(["nearest", "bilinear", "bicubic"]))
    out = cv2.resize(small, (w, h), interpolation=_INTERP[up])
    return ArtifactOut(_f(out), {"factor": round(f, 3), "down": down, "up": up})


# ---------------------------------------------------------------- A4: làm mịn texture
def _support_box(mask, h, w):
    """bbox vùng + lề đủ phủ phần đỡ của M (morph k ≤ 5, blur 3σ ≤ 45) và nhân lọc."""
    ys, xs = np.nonzero(mask)
    pad = C.MASK_MORPH_K[1] + int(3 * C.SIGMA_M[1]) + 12
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad + 1), min(h, ys.max() + pad + 1))


def a4_smooth(img, ctx, s, rng):
    m = str(rng.choice(["bilateral", "gaussian", "nlm"]))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _support_box(ctx.region_mask, h, w)
    crop = np.ascontiguousarray(img[y0:y1, x0:x1])
    if m == "bilateral":
        p = {"sigma_color": 10 + 70 * s, "sigma_space": 3 + 7 * s}
        sm = cv2.bilateralFilter(crop, 9, p["sigma_color"], p["sigma_space"])
    elif m == "gaussian":
        p = {"sigma": 0.5 + 2.5 * s}
        sm = cv2.GaussianBlur(crop, (0, 0), p["sigma"])
    else:
        p = {"h": 3 + 12 * s}
        sm = cv2.fastNlMeansDenoisingColored(crop, None, p["h"], p["h"], 7, 21)
    out = img.copy()
    out[y0:y1, x0:x1] = sm
    return ArtifactOut(_f(out), {"method": m, **{k: round(float(v), 3) for k, v in p.items()}})


# ---------------------------------------------------------------- A5: warp hình học piecewise-affine
def virtual_skin_points(lm: np.ndarray) -> np.ndarray:
    """7 điểm ảo trên má và trán (vùng skin không có landmark riêng)."""
    nose = lm[30]
    cheeks = [(lm[i] + nose) / 2 for i in (2, 4, 12, 14)]
    fc = (lm[68:81].mean(0) + lm[17:27].mean(0)) / 2
    return np.array(cheeks + [fc, (fc + lm[17]) / 2, (fc + lm[26]) / 2], np.float32)


def _control_points(lm, h, w):
    vs = virtual_skin_points(lm)
    border = np.array([[0, 0], [w / 2, 0], [w - 1, 0], [w - 1, h / 2], [w - 1, h - 1],
                       [w / 2, h - 1], [0, h - 1], [0, h / 2]], np.float32)
    pts = np.concatenate([lm.astype(np.float32), vs, border])
    idx = {r: list(v) for r, v in C.LMK_REGION.items()}
    idx["skin"] = list(range(len(lm), len(lm) + len(vs)))
    return pts, idx


def _tri_area(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def piecewise_affine_maps(src_pts, dst_pts, tris, h, w):
    """Ánh xạ ngược cho cv2.remap: pixel ở dst lấy giá trị từ src (từng tam giác một)."""
    mapx, mapy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    moved = np.abs(src_pts - dst_pts).sum(1) > 1e-6
    for t in tris:
        if not moved[t].any():
            continue
        d, s_ = dst_pts[t].astype(np.float32), src_pts[t].astype(np.float32)
        A = cv2.getAffineTransform(d, s_)
        x0, y0 = np.floor(d.min(0)).astype(int).clip(0)
        x1, y1 = np.ceil(d.max(0)).astype(int) + 1
        x1, y1 = min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(sub, np.round(d - (x0, y0)).astype(np.int32), 1)
        yy, xx = np.nonzero(sub)
        xx, yy = (xx + x0).astype(np.float32), (yy + y0).astype(np.float32)
        mapx[yy.astype(int), xx.astype(int)] = A[0, 0] * xx + A[0, 1] * yy + A[0, 2]
        mapy[yy.astype(int), xx.astype(int)] = A[1, 0] * xx + A[1, 1] * yy + A[1, 2]
    return mapx, mapy


def a5_warp(img, ctx, s, rng):
    from scipy.spatial import Delaunay
    h, w = img.shape[:2]
    src, idx = _control_points(ctx.landmarks, h, w)
    tris = Delaunay(src).simplices
    sel = idx[ctx.region]
    jaw = ctx.landmarks[0:17]
    face_w = float(jaw[:, 0].max() - jaw[:, 0].min())
    d = (0.01 + 0.03 * s) * face_w                                # 1–4% chiều rộng mặt
    mode = str(rng.choice(["translate", "scale"]))
    th = rng.uniform(0, 2 * np.pi)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    a0 = _tri_area(src, tris)
    ok = False
    for k in range(5):                                            # giảm d nếu tam giác bị lật
        if k:
            d *= 0.5
        dst = src.copy()
        P = src[sel]
        if mode == "translate":
            dst[sel] = P + d * np.array([np.cos(th), np.sin(th)], np.float32)
        else:
            c = P.mean(0)
            rmax = max(np.linalg.norm(P - c, axis=1).max(), 1e-3)
            dst[sel] = c + (P - c) * (1 + sign * d / rmax)
        a1 = _tri_area(dst, tris)
        if (np.sign(a1) == np.sign(a0)).all() and (np.abs(a1) > 0.1 * np.abs(a0)).all():
            ok = True
            break
    if not ok:      # không dùng warp có tam giác lật: báo lỗi để bốc lại recipe
        raise ArtifactFailed(f"A5 {ctx.region}: tam giác vẫn lật sau 5 lần giảm d (d cuối={d:.3f}px)")
    mapx, mapy = piecewise_affine_maps(src, dst, tris, h, w)
    out = cv2.remap(_f(img), mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rmap = cv2.remap(ctx.region_map, mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    k = C.REGIONS.index(ctx.region) + 1
    target = ctx.region_mask | (rmap == k)                        # M dựng trên hợp vùng trước/sau warp
    p = {"mode": mode, "disp_px": round(float(d), 3), "disp_frac": round(float(d / max(face_w, 1)), 4)}
    if mode == "translate":
        p["angle"] = round(float(th), 4)
    else:
        p["sign"] = sign
    return ArtifactOut(out, p, target_mask=target, region_map=rmap,
                       extra={"landmarks_out": dst[: len(ctx.landmarks)]})


# ---------------------------------------------------------------- A6: diffusion inpainting (offline, GPU)
class SDInpainter:
    """Stable Diffusion inpainting qua diffusers. CHƯA CHẠY THỬ (cần GPU)."""

    def __init__(self, model_id: str = "stable-diffusion-v1-5/stable-diffusion-inpainting",
                 device: str = "cuda", prompt: str = "a natural human face", revision: str | None = None,
                 fp16_variant: bool = True):
        import torch
        from diffusers import StableDiffusionInpaintPipeline
        self.torch, self.device, self.prompt, self.model_id, self.revision = torch, device, prompt, model_id, revision
        kw = {"variant": "fp16"} if fp16_variant else {}    # chỉ tải trọng số fp16 (~2,1 GB), không tải bản fp32
        # Tắt safety checker: bộ lọc NSFW có thể nhận nhầm ảnh mặt và trả ảnh đen, làm hỏng ô A6.
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.float16, safety_checker=None,
            requires_safety_checker=False, **kw).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, img: np.ndarray, mask: np.ndarray, strength: float, seed: int) -> np.ndarray:
        from PIL import Image
        h, w = img.shape[:2]
        g = self.torch.Generator(self.device).manual_seed(int(seed))
        out = self.pipe(prompt=self.prompt, image=Image.fromarray(img).resize((512, 512)),
                        mask_image=Image.fromarray((mask * 255).astype(np.uint8)).resize((512, 512)),
                        strength=float(strength), generator=g, num_inference_steps=30).images[0]
        return np.asarray(out.resize((w, h), Image.BICUBIC), np.float32)   # a6_inpaint giữ pixel gốc ngoài mask


INPAINTER: Callable[[np.ndarray, np.ndarray, float, int], np.ndarray] | None = None


def a6_inpaint(img, ctx, s, rng):
    if INPAINTER is None:
        raise RuntimeError("A6 cần gắn artifacts.INPAINTER = SDInpainter(...) trước khi render (offline, GPU)")
    strength = 0.3 + 0.5 * s                                      # denoise ∈ [0.3, 0.8]
    seed = int(rng.integers(0, 2**31 - 1))
    # Mask SD phải phủ HẾT phần M > 0 (M nới + blur rộng hơn vùng đích tới ~3σ_m). Nếu chỉ phủ vùng đích,
    # dải giữa hai mask mang dấu vết VAE/resize (giống A3) mà vẫn được ghép vào ảnh fake.
    sup = ctx.support if ctx.support is not None else ctx.region_mask
    m = cv2.dilate(sup.astype(np.uint8), np.ones((3, 3), np.uint8))
    out = INPAINTER(img, m, strength, seed)
    # Ngoài mask SD: giữ nguyên pixel gốc (SD decode + resize 336→512→336 đổi cả ảnh); áp cho mọi INPAINTER
    out = np.where(m[..., None] > 0, out, img.astype(np.float32))
    return ArtifactOut(out, {"denoise": round(strength, 4), "sd_seed": seed, "prompt": "a natural human face",
                             "model": getattr(INPAINTER, "model_id", "custom"),
                             "revision": getattr(INPAINTER, "revision", None)})


ARTIFACT_FNS = {"A0": a0_seam_only, "A1": a1_blend, "A2": a2_color, "A3": a3_resample,
                "A4": a4_smooth, "A5": a5_warp, "A6": a6_inpaint}
ONLINE_TYPES = {"A0", "A1", "A2", "A3", "A4", "A5"}              # A6 sinh offline
