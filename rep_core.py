"""Thuật toán rep (dán bộ phận mặt của fake lên real, nhãn FAKE) và thống kê val để tính ngưỡng.

Dùng bởi `ffpp_rep.py`. Trạng thái: chưa chạy thử trên FF++/GPU.

Thay đổi 18/12/2026 so với `preprocess_ffpp.py` (commit 104430c):
- Bốc vùng CÂN BẰNG (`sample_regions`): bản cũ bốc ngẫu nhiên rồi bốc lại khi tổng diện tích không đủ, nên
  lệch hẳn về skin (rep_test: skin 0.954, nose 0.713, mouth 0.618, eyes 0.473). Bản mới liệt kê mọi tổ hợp vùng
  khả thi, giữ phân bố số vùng k như cũ, và trong cùng (target, method) chọn tổ hợp gồm các vùng đang ít được
  dán nhất. Tổ hợp trượt invisible không được bốc lại.
- Ngưỡng diện tích TƯƠNG ĐỐI THEO VÙNG (eligible_regions): vùng được dán khi D_m phủ ≥ region_frac diện tích của
  chính nó (region_frac chọn trên val) và vượt một sàn px nhỏ. Ngưỡng cũ tính tổng trên crop (min_mask_frac) buộc
  bộ phận nhỏ phải đi kèm skin. Cột mới trong manifest: region_px, mask_frac_region.
- Tăng tốc: Lab của ảnh real tính một lần cho mọi method/độ lệch; ΔE real↔fake tính một lần cho cả D_m và
  kiểm "thấy được"; hull mặt dùng chung; parse crop ngữ cảnh theo batch; video fake đọc một lượt (không đếm frame trước).
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

from common import (EYES, FACE, MOUTH, NOSE, OCCLUDERS, Config, FaceParser, GateError, Video, _sha_json,
                    frame_size, item_seed, read_frames, save_img, save_mask)

# ---------------- Vùng, ΔE, nền, lệch pha ----------------
REGIONS = ("eyes", "nose", "mouth", "skin", "boundary")
REGION_ID = {r: i + 1 for i, r in enumerate(REGIONS)}
IGNORE = 255
EYES_DIL_FRAC = 0.03  # nới vùng eyes theo khoảng cách hai mắt (dùng chung build_regions và geo_iou)


class RegionMaps(NamedTuple):
    labels: np.ndarray
    lost: dict
    lost_frac: dict


def lab_of(x: np.ndarray, blur_sigma: float) -> np.ndarray:
    """Ảnh BGR uint8 → Lab float32 sau blur Gaussian (bước chung của mọi phép ΔE)."""
    x = x.astype(np.float32) / 255.0
    if blur_sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
    return cv2.cvtColor(x, cv2.COLOR_BGR2Lab)


def de_lab(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """ΔE (Euclid trong Lab) giữa hai ảnh Lab đã tính sẵn; float32 [H,W]."""
    d = la - lb
    return np.sqrt(np.einsum("ijk,ijk->ij", d, d)).astype(np.float32)


def delta_e(a_bgr: np.ndarray, b_bgr: np.ndarray, blur_sigma: float) -> np.ndarray:
    """ΔE (Euclid trong Lab) sau blur Gaussian; trả float32 [H,W]."""
    return de_lab(lab_of(a_bgr, blur_sigma), lab_of(b_bgr, blur_sigma))


def scale_px(eye_dist: float, cfg: Config) -> float:
    """Tỉ lệ so với template 336 cũ (kernel/blob px đều nhân hệ số này)."""
    return float(eye_dist) / cfg.eye_dist_ref


def odd_scaled(k336: float, s: float) -> int:
    """Số lẻ >= 3 gần nhất với k336 × s; hòa thì lấy số lẻ lớn hơn."""
    x = k336 * s
    lo = 2 * int(np.floor((x - 1) / 2)) + 1
    hi = lo + 2
    k = hi if (x - lo) >= (hi - x) else lo
    return max(3, int(k))


def dm_mask(de: np.ndarray, tau: float, scale_px: float) -> np.ndarray:
    """D_m: ΔE float > tau, đóng rồi mở 3×3, giữ thành phần liên thông >= round(20 × scale_px²) px."""
    m = (de > tau).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    min_blob = int(round(20 * scale_px ** 2))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_blob
    return keep[cc]


def _k(r: int) -> np.ndarray:
    r = max(0, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dil(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), _k(r)).astype(bool) if r > 0 else m.copy()


def _ero(m: np.ndarray, r: int) -> np.ndarray:
    return cv2.erode(m.astype(np.uint8), _k(r)).astype(bool) if r > 0 else m.copy()


def _isin(lab: np.ndarray, s: set) -> np.ndarray:
    return np.isin(lab, list(s))


def face_hull(parse: np.ndarray) -> np.ndarray:
    """Bao lồi của thành phần liên thông lớn nhất của nhãn FACE."""
    m = _isin(parse, FACE).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros(parse.shape, np.uint8)
    if n <= 1:
        return out.astype(bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.column_stack(np.nonzero(cc == big))[:, ::-1].astype(np.int32)
    cv2.fillConvexPoly(out, cv2.convexHull(pts), 1)
    return out.astype(bool)


def background_mask(hull: np.ndarray, cfg: Config) -> np.ndarray:
    """Nền = ngoài hull nới bg_dilate_frac × H."""
    r = int(round(cfg.bg_dilate_frac * hull.shape[0]))
    return ~_dil(hull, r)


def _eyes_dil(eye_dist: float) -> int:
    return max(1, int(round(EYES_DIL_FRAC * eye_dist)))


def build_regions(parse_real: np.ndarray, parse_fake: np.ndarray, eye_dist: float, cfg: Config,
                  hull: np.ndarray | None = None) -> RegionMaps:
    """5 vùng rời nhau; vật che khuất bị trừ, mất > region_lost_max thì bỏ vùng (IGNORE).
    `hull`: face_hull(parse_real) đã tính sẵn (tùy chọn)."""
    hull = face_hull(parse_real) if hull is None else hull
    w = max(1, int(round(cfg.boundary_c * eye_dist)))
    a, b = w // 2, w - w // 2
    boundary = _dil(hull, a) & ~_ero(hull, b)
    inner = _ero(hull, b)
    eyes = _dil(_isin(parse_real, EYES) | _isin(parse_fake, EYES), _eyes_dil(eye_dist)) & inner
    mouth = (_isin(parse_real, MOUTH) | _isin(parse_fake, MOUTH)) & inner & ~eyes
    nose = _isin(parse_real, NOSE) & inner & ~eyes & ~mouth
    skin = inner & ~eyes & ~mouth & ~nose
    occl = _isin(parse_real, OCCLUDERS) | _isin(parse_fake, OCCLUDERS)

    masks = {"eyes": eyes, "nose": nose, "mouth": mouth, "skin": skin, "boundary": boundary}
    labels = np.zeros(parse_real.shape, np.uint8)
    lost, lost_frac = {}, {}
    area_total = parse_real.size
    for r in REGIONS:
        m = masks[r]
        n = int(m.sum())
        lf = float((m & occl).sum()) / n if n else 1.0
        kept = m & ~occl
        is_lost = lf > cfg.region_lost_max or not kept.any() or (
            r == "nose" and kept.sum() < cfg.nose_min_frac * area_total)
        lost[r], lost_frac[r] = bool(is_lost), lf
        labels[kept] = IGNORE if is_lost else REGION_ID[r]
        labels[m & occl] = IGNORE
    return RegionMaps(labels=labels, lost=lost, lost_frac=lost_frac)


_PART_LABELS = {"eyes": EYES, "nose": NOSE, "mouth": MOUTH}


def geo_iou(parse_a: np.ndarray, parse_b: np.ndarray, region: str, eye_dist: float,
            hulls: tuple | None = None) -> float:
    """IoU mask bộ phận (eyes/nose/mouth; eyes đo trên mask đã nới) hoặc IoU hull mặt (skin/boundary).
    Cả hai rỗng → 0. `hulls`: (hull_a, hull_b) đã tính sẵn (tùy chọn)."""
    if region in _PART_LABELS:
        a, b = _isin(parse_a, _PART_LABELS[region]), _isin(parse_b, _PART_LABELS[region])
        if region == "eyes":
            a, b = _dil(a, _eyes_dil(eye_dist)), _dil(b, _eyes_dil(eye_dist))
    else:
        a, b = hulls if hulls is not None else (face_hull(parse_a), face_hull(parse_b))
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


def region_labels(parse_real: np.ndarray, parse_other: np.ndarray, eye_dist: float, cfg: Config,
                  hull_real: np.ndarray | None = None) -> np.ndarray:
    """Nhãn vùng dùng để bốc: build_regions, rồi bỏ (IGNORE) vùng có geo_iou real↔fake < geo_iou_min."""
    hull_real = face_hull(parse_real) if hull_real is None else hull_real
    hulls = (hull_real, face_hull(parse_other))
    labels = build_regions(parse_real, parse_other, eye_dist, cfg, hull=hull_real).labels.copy()
    for r in SAMPLE_REGIONS:
        if geo_iou(parse_real, parse_other, r, eye_dist, hulls) < cfg.geo_iou_min:
            labels[labels == REGION_ID[r]] = IGNORE
    return labels


def ctx_box(box_crop, W: int, H: int, ctx_scale: float) -> tuple[int, int, int, int]:
    """Hộp ngữ cảnh: cùng tâm với hộp crop, cạnh × ctx_scale, cắt vào [0,W]×[0,H]."""
    x0, y0, x1, y1 = box_crop
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) * ctx_scale / 2.0, (y1 - y0) * ctx_scale / 2.0
    return (max(0, int(round(cx - hw))), max(0, int(round(cy - hh))),
            min(W, int(round(cx + hw))), min(H, int(round(cy + hh))))


def frame_lagged(e: np.ndarray, margin: float) -> bool:
    """e có 7 phần tử cho s = −3..3 (e[3] là s=0): lệch pha khi e[3] > min(e[s≠0]) + margin."""
    others = np.delete(np.asarray(e, np.float64), 3)
    return bool(e[3] > others.min() + margin)


def pair_lagged(flags: list[bool], frac: float) -> bool:
    """Cặp bị lệch pha khi tỉ lệ frame lệch > frac (rỗng → False)."""
    return bool(len(flags) > 0 and float(np.mean(flags)) > frac)


# ---------------- Bốc vùng cân bằng ----------------
SAMPLE_REGIONS = ("eyes", "nose", "mouth", "skin")  # bỏ boundary: không method FF++ nào sửa viền mặt


def region_cover(labels: np.ndarray, dm: np.ndarray) -> dict[str, tuple[int, int]]:
    """Với từng vùng có mặt: (|vùng ∩ D_m|, |vùng|) theo px. Vùng mất đã là IGNORE nên tự bị loại."""
    out: dict[str, tuple[int, int]] = {}
    for r in SAMPLE_REGIONS:
        reg = labels == REGION_ID[r]
        n = int(reg.sum())
        if n:
            out[r] = (int((reg & dm).sum()), n)
    return out


def floor_px(cfg: Config, n_pixels: int) -> int:
    """Sàn diện tích tuyệt đối của một vùng (chống nhiễu parsing): min_region_px_frac × diện tích crop."""
    return int(np.ceil(cfg.min_region_px_frac * n_pixels))


def eligible_regions(cover: dict, rho: float, floor: int) -> dict[str, int]:
    """Vùng đủ điều kiện để dán: D_m phủ ≥ rho phần diện tích của chính vùng đó và ≥ floor px.

    Ngưỡng tương đối theo từng vùng (18/12/2026) thay cho ngưỡng tổng diện tích theo crop: với ngưỡng cũ, bộ phận
    nhỏ (mắt, mũi, miệng) cộng lại thường không đủ nên tổ hợp nào cũng phải kèm skin. Trả {vùng: |vùng ∩ D_m|}."""
    return {r: a for r, (a, n) in cover.items() if a >= floor and a >= rho * n}


def region_subsets(names) -> list[tuple[str, ...]]:
    """Mọi tổ hợp con không rỗng (thứ tự vùng theo SAMPLE_REGIONS)."""
    names = [r for r in SAMPLE_REGIONS if r in set(names)]
    return [c for k in range(1, len(names) + 1) for c in itertools.combinations(names, k)]


def sample_regions(eligible, rng: np.random.Generator, cfg: Config,
                   counts: dict | None = None, exclude=frozenset()) -> tuple[str, ...] | None:
    """Bốc tập vùng để dán, CÂN BẰNG theo vùng.

    1. Tổ hợp khả thi: mọi tập con không rỗng của các vùng đủ điều kiện (`eligible`, xem eligible_regions),
       trừ `exclude`.
    2. Số vùng k giữ phân bố như thiết kế cũ: k = 4 (cả mặt) với xác suất p_full_face, còn lại k đều trong
       k_choices. Không có tổ hợp khả thi cỡ k thì lấy cỡ gần k nhất (hòa thì cỡ nhỏ hơn).
    3. Trong các tổ hợp cỡ đó, chọn tổ hợp có tổng `counts` (số rep đã chứa từng vùng, đếm trong cùng
       target × method) nhỏ nhất; hòa thì bốc đều. counts=None → bốc đều.
    Không còn tổ hợp khả thi → None."""
    feas = [S for S in region_subsets(eligible) if S not in exclude]
    if not feas:
        return None
    if rng.random() < cfg.p_full_face:
        k = len(SAMPLE_REGIONS)
    else:
        ks = list(cfg.k_choices)
        k = int(ks[int(rng.integers(0, len(ks)))])
    k_eff = min({len(S) for S in feas}, key=lambda n: (abs(n - k), n))
    cand = [S for S in feas if len(S) == k_eff]
    if counts:
        score = [sum(counts.get(r, 0) for r in S) for S in cand]
        best = min(score)
        cand = [S for S, sc in zip(cand, score) if sc == best]
    return cand[int(rng.integers(0, len(cand)))]


# ---------------- Mask và ghép ----------------


def _odd(rng: np.random.Generator, lo_hi) -> int:
    """Số lẻ ngẫu nhiên trong [lo, hi]."""
    lo, hi = int(lo_hi[0]), int(lo_hi[1])
    return int(rng.choice(np.arange(lo | 1, hi + 1, 2)))


def erode_mask(m0: np.ndarray, rng: np.random.Generator, cfg: Config, s: float,
               thr_px: int = 0) -> tuple[np.ndarray, int]:
    """Erode ngẫu nhiên (xác suất erode_p; kernel ellipse odd_scaled(lẻ ~ U{erode_k}, s)).
    Diện tích sau erode < thr_px thì trả (m0, 0). Trả (mask, erode_k thực dùng; 0 nếu không erode)."""
    if rng.random() >= cfg.erode_p:
        return m0, 0
    k = odd_scaled(_odd(rng, cfg.erode_k), s)
    out = cv2.erode(m0.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if int(out.sum()) < thr_px:
        return m0, 0
    return out, k


def _fill_holes(m: np.ndarray) -> np.ndarray:
    """Lấp lỗ: đệm viền 1 px nền, floodFill nền từ góc; điểm không tới được là lỗ."""
    p = np.pad(m.astype(np.uint8), 1)
    inv = (1 - p).astype(np.uint8)
    ff_mask = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
    cv2.floodFill(inv, ff_mask, (0, 0), 2)
    return (inv != 2)[1:-1, 1:-1]


def soft_mask(m0: np.ndarray, region_union: np.ndarray, rng: np.random.Generator, cfg: Config,
              s: float) -> tuple[np.ndarray, dict]:
    """Mask mềm kiểu SBI: làm đặc M₀ (close + lấp lỗ, không tràn khỏi vùng bốc), bỏ thành phần nhiễu
    (< max(round(20 s²), 0.1 × thành phần lớn nhất)), rồi theo từng thành phần 8-liên thông: lõi = erode k1
    (rỗng thì giữ nguyên), blur tầng 2, chuẩn hóa max = 1; lấy max theo pixel, nhân r.
    Thứ tự rng: k1, k2, σ, r. Trả (M float32 ∈ [0, r], params thực dùng)."""
    k1_raw = _odd(rng, cfg.blur1_k)
    k2_raw = _odd(rng, cfg.blur2_k)
    sig_raw = float(rng.uniform(cfg.blur2_sigma[0], cfg.blur2_sigma[1]))
    r = float(cfg.blend_r[int(rng.integers(0, len(cfg.blend_r)))])
    k1, k2, sig = odd_scaled(k1_raw, s), odd_scaled(k2_raw, s), sig_raw * s

    kc = odd_scaled(13, s)
    solid = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    solid = _fill_holes(solid.astype(bool))
    solid &= _dil(region_union, kc // 2)
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    areas = np.bincount(cc.ravel(), minlength=n)[1:]
    if areas.size == 0:
        return np.zeros(solid.shape, np.float32), {"r": r, "blur1_k": k1, "blur2_k": k2, "blur2_sigma": sig}
    floor = max(round(20 * s ** 2), 0.1 * areas.max())
    keep = np.flatnonzero(areas >= floor) + 1
    solid = np.isin(cc, keep)
    ker1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    M = np.zeros(solid.shape, np.float32)
    for i in range(1, n):
        sc = (cc == i).astype(np.uint8)
        ec = cv2.erode(sc, ker1)
        core_c = ec if ec.any() else sc
        Mc = cv2.GaussianBlur(core_c.astype(np.float32), (k2, k2), sig)
        mx = float(Mc.max())
        if mx > 0:
            M = np.maximum(M, Mc / mx)
    M = M * r
    return M.astype(np.float32), {"r": r, "blur1_k": k1, "blur2_k": k2, "blur2_sigma": sig}


def paste(base: np.ndarray, src: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Ghép src vào base theo M."""
    m = M[..., None].astype(np.float32)
    out = np.round(m * src.astype(np.float32) + (1.0 - m) * base.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_frac_final(M: np.ndarray, r: float) -> float:
    """Tỉ lệ pixel có M > 0.5·r (r > 0)."""
    return float(np.mean(M > 0.5 * r))


def visible_de_map(de: np.ndarray, M: np.ndarray, r: float) -> float:
    """median ΔE trên {M > 0.5·r} với bản đồ ΔE đã tính sẵn (thường là ΔE sau paste giữa real và rep). Rỗng → 0.0."""
    region = M > 0.5 * r
    return float(np.median(de[region])) if region.any() else 0.0


def visible_de(base: np.ndarray, src: np.ndarray, M: np.ndarray, r: float, blur_sigma: float) -> float:
    """Khác biệt giữa `base` và `src` trên {M > 0.5·r}: median ΔE(base, src)."""
    return visible_de_map(delta_e(base, src, blur_sigma), M, r)


# ---------------- Thống kê val và ngưỡng ----------------
# Ngưỡng chỉ tính trên FF++ val. ΔE lưu uint8 = ΔE × 4, giải mã /4 trước dm_mask.
HIST_BINS = 256
HIST_W = 0.25  # 256 bin rộng 0.25 trên [0, 64)
THRESH_KEYS = ("tau", "misaligned_thr", "region_frac")


def params_sha256(params: dict) -> str:
    """SHA-256 của JSON chuẩn chỉ gồm các khóa ngưỡng dùng cho rep."""
    return _sha_json({k: params[k] for k in THRESH_KEYS})


def save_valstats(path: Path, stats: dict) -> None:
    """Lưu nén một dict thống kê val; `load_valstats` đọc lại đúng từng phần tử."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    regs = stats["regions"]
    pm = stats["pair_medians"]
    arrs = {
        "tid": np.array(str(stats["tid"])),
        "bg_hist": np.asarray(stats["bg_hist"], np.int64),
        "pm_keys": np.array(list(pm.keys()), dtype=str),
        "pm_vals": np.array(list(pm.values()), np.float64),
        "reg_method": np.array([r[0] for r in regs], dtype=str),
        "reg_eye": np.array([float(r[3]) for r in regs], np.float64),
    }
    for i, (_, de, lab, _) in enumerate(regs):
        arrs[f"de_{i}"] = np.asarray(de, np.uint8)
        arrs[f"lab_{i}"] = np.asarray(lab, np.uint8)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.replace(path)


def load_valstats(path: Path, regions: bool = True) -> dict:
    """Đọc npz thống kê val. regions=False: chỉ phần nhẹ (bg_hist, pair_medians), regions = []."""
    with np.load(Path(path), allow_pickle=False) as z:
        methods, eyes = z["reg_method"], z["reg_eye"]
        regions = ([(str(methods[i]), z[f"de_{i}"], z[f"lab_{i}"], float(eyes[i])) for i in range(len(methods))]
                   if regions else [])
        return {"tid": str(z["tid"]), "bg_hist": z["bg_hist"].astype(np.int64),
                "pair_medians": {str(k): float(v) for k, v in zip(z["pm_keys"], z["pm_vals"])},
                "regions": regions}


# ---- căn fake bị cắt giữa theo chiều rộng (F2F/NT: W làm tròn xuống bội 16, vd 720 -> 704) ----
def align_dx(real_size: tuple[int, int], fake_size: tuple[int, int]) -> int | None:
    """Độ lệch cột real -> fake (x_fake = x_real − dx) khi fake là real cắt giữa theo W. Khác H → None."""
    (wr, hr), (wf, hf) = real_size, fake_size
    return (wr - wf) // 2 if hr == hf else None


def align_cols(box, dx: int, W_f: int) -> tuple[int, int] | None:
    """Cột [a, b) (tương đối trong `box`, toạ độ real) mà fake phủ được. Rỗng → None.
    Mọi cắt fake theo hộp real phải qua hàm này: numpy không báo lỗi với chỉ số âm."""
    x0, _, x1, _ = box
    a, b = max(x0, dx), min(x1, dx + W_f)
    return (a - x0, b - x0) if b > a else None


def _fake_box(box, cols: tuple[int, int], dx: int) -> tuple[int, int, int, int]:
    """Hộp trong toạ độ fake ứng với cột [a, b) của `box` real."""
    a, b = cols
    return (box[0] + a - dx, box[1], box[0] + b - dx, box[3])


def _full(box, cols) -> bool:
    return cols is not None and cols == (0, box[2] - box[0])


def _hist_add(hist: np.ndarray, de_vals: np.ndarray) -> None:
    b = np.minimum((de_vals / HIST_W).astype(np.int64), HIST_BINS - 1)
    hist += np.bincount(b, minlength=HIST_BINS).astype(np.int64)


def _read_cropped(path: Path, need: dict, allow_short: bool = False) -> dict:
    """need: idx -> list hộp. Đọc một lượt, mỗi idx lưu crop hợp của các hộp: idx -> (hộp_hợp, mảng).
    allow_short: chỉ số vượt độ dài video bị bỏ qua (không có trong kết quả)."""
    ub = {i: (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
          for i, bs in need.items()}
    fr = read_frames(path, list(need), crop=ub, allow_short=allow_short)
    return {i: (ub[i], fr[i]) for i in need if i in fr}


def _view(store: dict, idx: int, box) -> np.ndarray:
    """Cắt hộp `box` (toạ độ frame gốc) từ crop hợp đã lưu của chỉ số idx."""
    (ux0, uy0, _, _), arr = store[idx]
    x0, y0, x1, y1 = box
    return arr[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0]


def _geometry(real: Video, keep: list, crop_geo: dict, cfg: Config) -> tuple[dict, tuple[int, int]]:
    """f -> (box, cbox, eye_dist, scale) từ crop_geo = {f: ((x0, y0, x1, y1), eye_dist)} (lấy từ manifest_raw)."""
    W, H = frame_size(real.path)
    geo = {}
    for f in keep:
        b, eye = crop_geo[f]
        box = tuple(int(v) for v in b)
        eye = float(eye)
        geo[f] = (box, ctx_box(box, W, H, cfg.ctx_scale), eye, scale_px(eye, cfg))
    return geo, (W, H)


def _open_fakes(real_size, fakes: dict) -> tuple[dict, dict, list]:
    """Kích thước + dx của từng fake. Trả (dxs, wfs, [(method, lý do bỏ)])."""
    dxs, wfs, bad = {}, {}, []
    for m in sorted(fakes):
        try:
            sz = frame_size(fakes[m].path)
            if min(sz) <= 0:  # mở được nhưng không có frame (kích thước 0x0)
                raise IOError(f"Video không có kích thước frame: {fakes[m].path}")
        except IOError:
            bad.append((m, "unreadable"))
            continue
        dx = align_dx(real_size, sz)
        if dx is None:
            bad.append((m, "size_mismatch"))
        else:
            dxs[m], wfs[m] = dx, sz[0]
    return dxs, wfs, bad


def val_target_stats(tid: str, real: Video, fakes: dict, keep: list, crop_geo: dict, cfg: Config,
                     parser: FaceParser, out_path: Path | None = None) -> dict:
    """Thống kê val cho một target. `keep`/`crop_geo` của video real lấy từ manifest_raw.

    Nền: trên crop ngữ cảnh (ΔE real↔fake, chỉ pixel nền). Mask: trên crop thường (ΔE uint8 và labels vùng
    đủ điều kiện). Mỗi video đọc tuần tự một lượt, chỉ giữ crop ngữ cảnh. Lưu `out_path` (npz) nếu có."""
    if real.split != "val":
        raise GateError(f"val_target_stats chỉ chạy cho target thuộc val, nhận split={real.split!r} (tid={tid})")
    keep = [int(f) for f in keep]
    geo, real_size = _geometry(real, keep, crop_geo, cfg)
    real_st = _read_cropped(real.path, {f: [geo[f][1]] for f in keep})
    dxs, wfs, _ = _open_fakes(real_size, fakes)
    fake_st = {}
    for m in list(dxs):
        need = {}
        for f in keep:
            cols = align_cols(geo[f][1], dxs[m], wfs[m])
            if cols is not None:
                need[f] = [_fake_box(geo[f][1], cols, dxs[m])]
        try:
            fake_st[m] = _read_cropped(fakes[m].path, need, allow_short=True) if need else {}
        except (IOError, IndexError):  # video fake hỏng: chỉ bỏ method này
            continue
    sig = cfg.de_blur_sigma
    bg_hist = np.zeros(HIST_BINS, np.int64)
    pair_vals: dict[str, list] = {m: [] for m in fake_st}
    regions: list = []
    parses_ctx = parser.parse([_view(real_st, f, geo[f][1]) for f in keep])
    for f, pctx in zip(keep, parses_ctx):
        box, cbox, eye, _ = geo[f]
        real_ctx, real_crop = _view(real_st, f, cbox), _view(real_st, f, box)
        avail = [m for m in fake_st if f in fake_st[m]]
        bg = background_mask(face_hull(pctx), cfg)
        if bg.any():
            lab_ctx: dict = {}
            for m in avail:
                cols = align_cols(cbox, dxs[m], wfs[m])
                if cols is None or not bg[:, cols[0]:cols[1]].any():
                    continue
                bgm = bg[:, cols[0]:cols[1]]
                if cols not in lab_ctx:
                    lab_ctx[cols] = lab_of(real_ctx[:, cols[0]:cols[1]], sig)
                de = de_lab(lab_ctx[cols], lab_of(_view(fake_st[m], f, _fake_box(cbox, cols, dxs[m])), sig))
                _hist_add(bg_hist, de[bgm])
                pair_vals[m].append(float(np.median(de[bgm])))
        avail = [m for m in avail if _full(box, align_cols(box, dxs[m], wfs[m]))]
        if not avail:
            continue
        crops = [_view(fake_st[m], f, _fake_box(box, (0, box[2] - box[0]), dxs[m])) for m in avail]
        parsed = parser.parse([real_crop] + crops)
        hull_real = face_hull(parsed[0])
        lab_real = lab_of(real_crop, sig)
        for m, crop, pf in zip(avail, crops, parsed[1:]):
            labels = region_labels(parsed[0], pf, eye, cfg, hull_real)
            de = de_lab(lab_real, lab_of(crop, sig))
            regions.append((m, np.clip(np.round(de * 4), 0, 255).astype(np.uint8), labels, eye))
    stats = {"tid": tid, "bg_hist": bg_hist,
             "pair_medians": {m: float(np.median(v)) for m, v in pair_vals.items() if v},
             "regions": regions}
    if out_path is not None:
        save_valstats(out_path, stats)
    return stats


def _new_acc(cfg: Config) -> dict:
    return {"fails": {rho: {} for rho in cfg.region_frac_grid}, "count": {},
            "elig": {rho: dict.fromkeys(SAMPLE_REGIONS, 0) for rho in cfg.region_frac_grid}}


def fallback_rates(valstats: list, tau: float, cfg: Config) -> dict:
    """Với mỗi rho trong lưới: tỉ lệ (frame, method) không có vùng nào đủ điều kiện (theo method)."""
    acc = _new_acc(cfg)
    for st in valstats:
        _fallback_accumulate(st["regions"], tau, cfg, acc)
    return _fallback_finish(acc, cfg)[0]


def _fallback_accumulate(regions: list, tau: float, cfg: Config, acc: dict) -> None:
    """Cộng dồn số ca không có vùng nào đủ (theo method) và số ca từng vùng đủ (chẩn đoán) cho từng rho."""
    for m, de_u8, labels, eye_dist in regions:
        dm = dm_mask(de_u8.astype(np.float32) / 4.0, tau, scale_px(eye_dist, cfg))
        cover = region_cover(labels, dm)
        fl = floor_px(cfg, labels.size)
        acc["count"][m] = acc["count"].get(m, 0) + 1
        for rho in cfg.region_frac_grid:
            el = eligible_regions(cover, rho, fl)
            acc["fails"][rho][m] = acc["fails"][rho].get(m, 0) + int(not el)
            for r in el:
                acc["elig"][rho][r] += 1


def _fallback_finish(acc: dict, cfg: Config) -> tuple[dict, dict]:
    """(tỉ lệ fallback {rho: {method: rate}}, tỉ lệ từng vùng đủ điều kiện {rho: {vùng: rate}} trên mọi (frame, method))."""
    count, n = acc["count"], max(1, sum(acc["count"].values()))
    rates = {rho: {m: acc["fails"][rho][m] / count[m] for m in count} for rho in cfg.region_frac_grid}
    elig = {rho: {r: acc["elig"][rho][r] / n for r in SAMPLE_REGIONS} for rho in cfg.region_frac_grid}
    return rates, elig


def _median_finite(vals: list) -> float:
    v = [x for x in vals if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def thresholds(stats: list, cfg: Config) -> dict:
    """Ngưỡng từ thống kê val: tau, misaligned_thr, region_frac (+ bảng fallback, tỉ lệ vùng đủ điều kiện)."""
    if not stats:
        raise ValueError("Không có thống kê val để tính ngưỡng")
    tau, pair = _light_thresholds(stats, cfg)
    acc = _new_acc(cfg)
    for st in stats:
        _fallback_accumulate(st["regions"], tau, cfg, acc)
    return _finish_thresholds(tau, pair, *_fallback_finish(acc, cfg), len(stats), cfg)


def thresholds_from_files(paths, cfg: Config) -> dict:
    """Như `thresholds` nhưng streaming qua các npz (không nạp mọi regions vào RAM)."""
    paths = list(paths)
    if not paths:
        raise ValueError("Không có thống kê val để tính ngưỡng")
    tau, pair = _light_thresholds([load_valstats(p, regions=False) for p in paths], cfg)
    acc = _new_acc(cfg)
    for p in paths:
        _fallback_accumulate(load_valstats(p)["regions"], tau, cfg, acc)
    return _finish_thresholds(tau, pair, *_fallback_finish(acc, cfg), len(paths), cfg)


def _light_thresholds(stats: list, cfg: Config) -> tuple:
    hist = np.sum([np.asarray(s["bg_hist"], np.int64) for s in stats], axis=0)
    cum = np.cumsum(hist) / max(1, hist.sum())
    b = int(np.argmax(cum >= cfg.tau_percentile / 100.0 - 1e-12))
    tau = (b + 1) * HIST_W
    pair = [v for s in stats for v in s.get("pair_medians", {}).values()]
    return tau, pair


def _finish_thresholds(tau: float, pair: list, rates: dict, elig: dict, n: int, cfg: Config) -> dict:
    """region_frac = rho lớn nhất trong lưới mà mọi method có tỉ lệ fallback ≤ fallback_max (không đạt: rho nhỏ nhất)."""
    ok = [rho for rho in cfg.region_frac_grid if all(r <= cfg.fallback_max for r in rates[rho].values())]
    mis = cfg.bg_factor * _median_finite(pair)
    bad = {k: v for k, v in (("tau", tau), ("misaligned_thr", mis)) if not np.isfinite(v)}
    if bad:
        raise GateError(f"Ngưỡng không hữu hạn (thiếu thống kê nền trên val?): {bad}")
    return {"tau": float(tau),
            "misaligned_thr": float(mis),
            "region_frac": float(max(ok)) if ok else float(min(cfg.region_frac_grid)),
            "region_frac_rule_met": bool(ok),
            "n_val_targets": n,
            "fallback": {str(rho): {m: float(r) for m, r in d.items()} for rho, d in rates.items()},
            "eligibility": {str(rho): {r: float(v) for r, v in d.items()} for rho, d in elig.items()}}


def val_medians(paths: list) -> dict:
    """Median (qua target val) của median nền cặp theo method và của mọi cặp. Dùng cho summary."""
    by: dict = {}
    for p in paths:
        for m, v in load_valstats(p, regions=False)["pair_medians"].items():
            by.setdefault(m, []).append(v)
    return {"pair": {m: _median_finite(v) for m, v in sorted(by.items())},
            "pair_all": _median_finite([v for vs in by.values() for v in vs])}


# ---------------- Nhánh rep cho một target ----------------
AUG_COLS = ["path", "mask_path", "kind", "label", "tid", "video_id", "frame_idx", "method", "regions", "k_reg", "r",
            "erode_k", "blur1_k", "blur2_k", "blur2_sigma", "m0_frac", "mask_frac_final", "seed", "mask_tries",
            "de_vis", "w", "h", "jpeg_q", "region_px", "mask_frac_region"]


def _adrop(real: Video, frame_idx: int, level: str, kind: str, reason: str, method: str = "") -> dict:
    return {"level": level, "split": real.split, "method": method, "tid": real.tid, "video_id": real.video_id,
            "frame_idx": frame_idx, "kind": kind, "reason": reason}


def _median_bg(de: np.ndarray, bg: np.ndarray) -> float:
    return float(np.median(de[bg])) if bg.any() else float("inf")


def _build_mask(labels: np.ndarray, de: np.ndarray, s: float, rng: np.random.Generator, cfg: Config, params: dict,
                counts: dict | None = None, src_vis: bool = False, *, base: np.ndarray | None = None,
                src: np.ndarray | None = None, lab_base: np.ndarray | None = None):
    """Mask cho một (frame, method) từ nhãn vùng và ΔE real↔nguồn đã tính. Trả str (lý do bỏ) hoặc dict.

    Vùng đủ điều kiện: eligible_regions với rho = params["region_frac"]. Sau erode và mask mềm, phần {M > 0.5·r}
    phải vẫn phủ ≥ rho diện tích các vùng đã chọn và ≥ sàn px; không thì small_mask.
    Bốc lại tối đa mask_tries lần. Tổ hợp trượt invisible bị loại khỏi các lượt sau; trượt small_mask (do tham số
    erode/blur ngẫu nhiên) thì được bốc lại, vì loại ngay sẽ thiên vị chống bộ phận nhỏ (chỉ có một tổ hợp).
    src_vis=True (rep): đo ΔE SAU khi trộn (`paste(base, src, M)` so với `base`; nếu không truyền `base/src` thì
    xấp xỉ bằng `de * M`) trên {M > 0.5·r} phải ≥ tau, đảm bảo không sinh rep tàng hình dưới nhiễu nền."""
    rho = params["region_frac"]
    dm = dm_mask(de, params["tau"], s)
    fl = floor_px(cfg, labels.size)
    eligible = eligible_regions(region_cover(labels, dm), rho, fl)
    exclude: set = set()
    last = "no_mask"
    for n_try in range(1, max(1, cfg.mask_tries) + 1):
        regs = sample_regions(eligible, rng, cfg, counts, exclude)
        if regs is None:
            return last
        union = np.isin(labels, [REGION_ID[r] for r in regs])
        n_union = int(union.sum())
        thr = max(fl, int(np.ceil(rho * n_union)))
        m0 = union & dm
        m0e, ek = erode_mask(m0, rng, cfg, s, thr)
        M, p = soft_mask(m0e, union, rng, cfg, s)
        mf = mask_frac_final(M, p["r"])
        kept = M > 0.5 * p["r"]
        cov = float((kept & union).sum()) / n_union
        if cov < rho or int(kept.sum()) < fl:  # phụ thuộc tham số mask ngẫu nhiên: được bốc lại cùng tổ hợp
            last = "small_mask"
            continue
        dv = float("nan")
        pasted = None
        if src_vis:
            if base is not None and src is not None:
                pasted = paste(base, src, M)
                lb = lab_base if lab_base is not None else lab_of(base, cfg.de_blur_sigma)
                de_eff = de_lab(lb, lab_of(pasted, cfg.de_blur_sigma))
            else:
                de_eff = de * M
            dv = visible_de_map(de_eff, M, p["r"])
            if dv < params["tau"]:
                last = "invisible"
                exclude.add(regs)
                continue
        out = {"M": M, "m0e": m0e, "regs": regs, "erode_k": ek, "p": p, "mask_frac_final": mf,
               "mask_tries": n_try, "de_vis": dv, "region_px": n_union, "mask_frac_region": cov}
        if pasted is not None:
            out["pasted"] = pasted
        return out
    return last


def _aug_row(path, mask_path, tid, real, f, method, res, seed, jpeg_q) -> dict:
    """Một dòng manifest_aug cho ảnh rep (kind "rep", label 1 = FAKE)."""
    p = res["p"]
    h, w = res["M"].shape[:2]
    return {"path": path, "mask_path": mask_path, "kind": "rep", "label": 1, "tid": tid,
            "video_id": real.video_id, "frame_idx": f, "method": method, "regions": "+".join(res["regs"]),
            "k_reg": len(res["regs"]), "r": p["r"], "erode_k": res["erode_k"], "blur1_k": p["blur1_k"],
            "blur2_k": p["blur2_k"], "blur2_sigma": p["blur2_sigma"], "m0_frac": float(res["m0e"].mean()),
            "mask_frac_final": res["mask_frac_final"], "seed": seed, "mask_tries": res["mask_tries"],
            "de_vis": float(res.get("de_vis", float("nan"))), "w": w, "h": h, "jpeg_q": jpeg_q,
            "region_px": int(res["region_px"]), "mask_frac_region": float(res["mask_frac_region"])}


def build_aug_target(tid: str, real: Video, fakes: dict, keep: list, crop_geo: dict, cfg: Config,
                     parser: FaceParser, params: dict, out_dir: Path, *, eval_split: bool = False,
                     emit_frames=None) -> tuple[list, list]:
    """Sinh rep cho một target. Trả (rows manifest_aug, drops).

    `keep` = frame giữ của video real; `crop_geo` = {frame: ((x0, y0, x1, y1), eye_dist)} lấy từ manifest_raw
    (không detect lại). `out_dir` = out_root/ffpp. Mỗi video đọc một lượt tuần tự, chỉ giữ crop ngữ cảnh.
    Mọi xử lý và mọi ảnh lưu đều ở độ phân giải gốc của crop.

    Bước: căn fake (dx) → bỏ cặp (tid, method) lệch pha (lag) / lệch nền (misaligned) → từng frame: parse,
    nhãn vùng, ΔE, bốc vùng cân bằng (đếm theo method trong target này) → mask mềm → dán → lưu.

    `eval_split=True`: cho phép split val/test (bộ đánh giá rep_val/rep_test, ghi vào `aug/{split}/`, seed tag
    `rep_{split}`); `emit_frames` giới hạn frame được ghi rep (kiểm lag/misaligned vẫn dùng toàn bộ `keep`)."""
    allowed = ("val", "test") if eval_split else ("train",)
    if real.split not in allowed:
        raise GateError(f"build_aug_target chỉ chạy cho target thuộc {'/'.join(allowed)}, "
                        f"nhận split={real.split!r} (tid={tid})")
    seed_tag = "rep" if real.split == "train" else f"rep_{real.split}"
    out_dir = Path(out_dir)
    keep = sorted(int(f) for f in keep)
    sig = cfg.de_blur_sigma
    L = cfg.lag_shifts
    drops: list = []
    rows: list = []

    geo, real_size = _geometry(real, keep, crop_geo, cfg)
    dxs, wfs, bad = _open_fakes(real_size, fakes)
    drops += [_adrop(real, -1, "video", "rep", why, m) for m, why in bad]
    methods = sorted(dxs)

    def ccols(m, b):
        return align_cols(b, dxs[m], wfs[m])

    real_st = _read_cropped(real.path, {f: [geo[f][1]] for f in keep})
    fake_st = {}
    for m in list(methods):
        need: dict = {}
        for f in keep:
            cols = ccols(m, geo[f][1])
            if cols is None:
                continue
            for sh in range(-L, L + 1):
                if f + sh >= 0:
                    need.setdefault(f + sh, []).append(_fake_box(geo[f][1], cols, dxs[m]))
        try:  # một lượt đọc; frame vượt độ dài fake bị bỏ (fake ngắn hơn real)
            fake_st[m] = _read_cropped(fakes[m].path, need, allow_short=True) if need else {}
        except (IOError, IndexError):
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "unreadable", m))

    # nền từng frame (parse crop ngữ cảnh của real theo batch)
    bgs = {f: background_mask(face_hull(p), cfg)
           for f, p in zip(keep, parser.parse([_view(real_st, f, geo[f][1]) for f in keep]))}

    # lệch pha / lệch nền theo method; frame có nền rỗng bị bỏ qua. Lab của real tính một lần mỗi (frame, cột).
    e0: dict = {m: [] for m in methods}
    flags: dict = {m: [] for m in methods}
    for f in keep:
        box, cbox, eye, s = geo[f]
        rc_ctx = _view(real_st, f, cbox)
        lab_rc: dict = {}
        for m in methods:
            cols = ccols(m, cbox)
            if f not in fake_st[m] or cols is None or not bgs[f][:, cols[0]:cols[1]].any():
                continue
            bg = bgs[f][:, cols[0]:cols[1]]
            if cols not in lab_rc:
                lab_rc[cols] = lab_of(rc_ctx[:, cols[0]:cols[1]], sig)
            fcb = _fake_box(cbox, cols, dxs[m])
            e = np.full(2 * L + 1, np.inf)
            for sh in range(-L, L + 1):
                if f + sh in fake_st[m]:
                    e[sh + L] = _median_bg(de_lab(lab_rc[cols], lab_of(_view(fake_st[m], f + sh, fcb), sig)), bg)
            flags[m].append(frame_lagged(e, cfg.lag_margin))
            e0[m].append(e[L])
    dropped = set()
    for m in methods:
        if pair_lagged(flags[m], cfg.lag_frac):
            dropped.add(m)
            drops.append(_adrop(real, -1, "video", "rep", "lag", m))
        elif e0[m] and float(np.median(e0[m])) > params["misaligned_thr"]:
            dropped.add(m)
            drops.append(_adrop(real, -1, "video", "rep", "misaligned", m))

    # từng frame: rep cho mọi method dùng được; đếm vùng theo method để cân bằng
    counts = {m: dict.fromkeys(SAMPLE_REGIONS, 0) for m in methods}
    base = Path("aug") / real.split
    emit = set(int(x) for x in emit_frames) if emit_frames is not None else None
    for f in keep:
        if emit is not None and f not in emit:
            continue
        box, cbox, eye, s = geo[f]
        rc = _view(real_st, f, box)
        U = []
        for m in methods:
            if m in dropped:
                continue
            if not _full(box, ccols(m, box)):
                drops.append(_adrop(real, f, "frame", "rep", "out_of_frame", m))
            elif f in fake_st[m]:
                U.append(m)
            else:
                drops.append(_adrop(real, f, "frame", "rep", "fake_short", m))
        if not U:
            drops.append(_adrop(real, f, "frame", "rep", "no_usable_method"))
            continue
        fcrops = [_view(fake_st[m], f, _fake_box(box, (0, box[2] - box[0]), dxs[m])) for m in U]
        parsed = parser.parse([rc] + fcrops)
        hull_real = face_hull(parsed[0])
        lab_real = lab_of(rc, sig)
        for m, fc, pf in zip(U, fcrops, parsed[1:]):
            labels = region_labels(parsed[0], pf, eye, cfg, hull_real)
            de = de_lab(lab_real, lab_of(fc, sig))
            seed = item_seed(tid, f, m, seed_tag)
            res = _build_mask(labels, de, s, np.random.default_rng(seed), cfg, params, counts[m], src_vis=True,
                              base=rc, src=fc, lab_base=lab_real)
            if isinstance(res, str):
                drops.append(_adrop(real, f, "frame", "rep", res, m))
                continue
            for r in res["regs"]:
                counts[m][r] += 1
            rel = base / "rep" / m / tid / f"{f:05d}.jpg"
            mrel = base / "masks" / f"rep_{m}" / tid / f"{f:05d}.png"
            save_img(out_dir / rel, res.get("pasted", paste(rc, fc, res["M"])), cfg.jpeg_quality)
            save_mask(out_dir / mrel, res["m0e"].astype(np.uint8) * 255)
            rows.append(_aug_row(rel.as_posix(), mrel.as_posix(), tid, real, f, m, res, seed, cfg.jpeg_quality))
    return rows, drops


# ---------------- Báo cáo cân bằng vùng ----------------
# Tiêu chí đặt trước khi sinh lại (ke_hoach_can_bang_vung_rep_2026-12-18.md): mỗi vùng ∈ [0.40, 0.65].
BALANCE_RANGE = (0.40, 0.65)


def region_rates(man_aug: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Tỉ lệ rep chứa từng vùng (toàn bộ, hoặc theo cột `by`)."""
    if not len(man_aug):
        return pd.DataFrame()
    regs = man_aug["regions"].astype(str).str.split("+")
    df = pd.DataFrame({r: regs.map(lambda s, r=r: r in s) for r in SAMPLE_REGIONS})
    if by is None:
        out = df.mean().to_frame().T
        out.insert(0, "n", len(df))
        return out
    df[by] = man_aug[by].to_numpy()
    out = df.groupby(by)[list(SAMPLE_REGIONS)].mean()
    out.insert(0, "n", df.groupby(by).size())
    return out


def region_rates_ci(man_aug: pd.DataFrame, by: str | None = None, n_boot: int = 2000, seed: int = 0,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Tỉ lệ rep chứa từng vùng kèm CI bootstrap percentile theo CỤM `tid` (các rep cùng target tương quan nên
    cỡ mẫu hiệu dụng ≈ số target, không phải số ảnh). Mỗi nhóm (theo `by`) resample các tid của chính nó.
    Cột: [by], n, n_tid, rồi mỗi vùng một chuỗi "rate [lo, hi]". Dưới 2 tid: CI là "n/a"."""
    if not len(man_aug):
        return pd.DataFrame()
    regs = man_aug["regions"].astype(str).str.split("+")
    ind = np.stack([regs.map(lambda s, r=r: r in s).to_numpy() for r in SAMPLE_REGIONS], axis=1).astype(float)
    tids = man_aug["tid"].astype(str).to_numpy()
    keys = np.zeros(len(man_aug), dtype=object) if by is None else man_aug[by].to_numpy()
    rng = np.random.default_rng(seed)
    out = []
    for g in (sorted(set(keys), key=str) if by is not None else [0]):
        m = keys == g
        uniq, inv = np.unique(tids[m], return_inverse=True)
        k = len(uniq)
        s = np.zeros((k, ind.shape[1]))
        np.add.at(s, inv, ind[m])
        c = np.bincount(inv, minlength=k).astype(float)
        point = s.sum(0) / c.sum()
        if k >= 2:
            idx = rng.integers(0, k, size=(n_boot, k))
            boot = s[idx].sum(1) / c[idx].sum(1)[:, None]
            lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
            cells = [f"{p:.3f} [{a:.3f}, {b:.3f}]" for p, a, b in zip(point, lo, hi)]
        else:
            cells = [f"{p:.3f} [n/a]" for p in point]
        row = {"n": int(m.sum()), "n_tid": k, **dict(zip(SAMPLE_REGIONS, cells))}
        out.append({by: g, **row} if by is not None else row)
    return pd.DataFrame(out)


def balance_ok(man_aug: pd.DataFrame) -> tuple[bool, dict]:
    """(đạt?, tỉ lệ từng vùng) theo BALANCE_RANGE trên toàn bộ rep."""
    rr = region_rates(man_aug)
    if not len(rr):
        return False, {}
    rates = {r: float(rr[r].iloc[0]) for r in SAMPLE_REGIONS}
    lo, hi = BALANCE_RANGE
    return all(lo <= v <= hi for v in rates.values()), rates


# ---------------- Tương thích với bộ lọc phía sau ----------------
# Bộ lọc dùng ở bước sau, chép hằng số để mô phỏng (nguồn: detector/ffd/data/augfilter.py).
FILTER_MIN_R = 0.75  # augfilter.FILTER_MIN_R


def filter_rep_global(man: pd.DataFrame) -> pd.DataFrame:
    """Như augfilter.filter_aug hiện tại: r ≥ 0.75 và mask_frac_final ≥ median toàn cục (theo crop)."""
    return man[(man.r >= FILTER_MIN_R) & (man.mask_frac_final >= man.mask_frac_final.median())]


def filter_rep_by_regions(man: pd.DataFrame, med: dict | None = None) -> pd.DataFrame:
    """Lọc theo median mask_frac_final TRONG CÙNG tổ hợp vùng (`regions`): rep chỉ mắt so với rep chỉ mắt.
    `med`: {regions: median} tính trên train (thiếu tổ hợp → median toàn cục, khóa "*")."""
    if med is None:
        med = median_by_regions(man)
    tm = man["regions"].map(lambda g: med.get(g, med["*"]))
    return man[(man.r >= FILTER_MIN_R) & (man.mask_frac_final >= tm)]


def median_by_regions(man: pd.DataFrame) -> dict:
    out = {str(k): float(v) for k, v in man.groupby("regions").mask_frac_final.median().items()}
    out["*"] = float(man.mask_frac_final.median()) if len(man) else float("inf")
    return out


def downstream_report(man: pd.DataFrame) -> pd.DataFrame:
    """Tỉ lệ vùng của rep train sau từng bộ lọc phía sau (để biết cân bằng có bị bộ lọc phá không)."""
    if not len(man):
        return pd.DataFrame()
    g = filter_rep_global(man)
    b = filter_rep_by_regions(man)
    steps = [("không lọc", man),
             ("filter_aug hiện tại (median toàn cục)", g),
             ("lọc theo median từng tổ hợp vùng (đề xuất)", b)]
    rows = []
    for name, df in steps:
        rr = region_rates(df)
        row = {"bước": name, "n": len(df), "k1": float((df.k_reg == 1).mean()) if len(df) else float("nan")}
        row.update({r: (float(rr[r].iloc[0]) if len(rr) else float("nan")) for r in SAMPLE_REGIONS})
        rows.append(row)
    return pd.DataFrame(rows)
