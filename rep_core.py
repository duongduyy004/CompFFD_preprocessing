"""Thuật toán rep (dán bộ phận mặt của fake lên real, nhãn FAKE) và thống kê val để tính ngưỡng.

Dùng bởi `ffpp_rep.py`; không có CLI. Hộp crop và eye_dist lấy từ manifest_raw.
Không sửa thuật toán ở đây nếu không sinh lại
dữ liệu và train lại: `test_golden.py` giữ đầu ra trùng từng byte với bản đã sinh dữ liệu chính.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from common import (EYES, FACE, MOUTH, NOSE, OCCLUDERS, Config, FaceParser, GateError, Video, _sha_json,
                    count_frames, frame_size, item_seed, read_frames, save_img, save_mask)

THRESH_KEYS = ("tau", "misaligned_thr", "min_mask_frac")
AUG_COLS = ["path", "mask_path", "kind", "label", "tid", "video_id", "frame_idx", "method", "regions", "k_reg", "r",
            "erode_k", "blur1_k", "blur2_k", "blur2_sigma", "m0_frac", "mask_frac_final", "seed", "mask_tries",
            "de_vis", "w", "h", "jpeg_q"]

# ---------------- Vùng, ΔE, nền, lệch pha ----------------
# Chép từ commit 7b8df72: compsynth_ff/diff.py (delta_e, dm_mask) và compsynth_ff/regions.py
# (face_hull, background_mask, build_regions, geo_iou, helper _k/_dil/_ero/_isin).
# Khác code cũ: boundary_c lấy từ cfg; background_mask không có `valid` (crop đã cắt trong khung);
# geo_iou bắt buộc eye_dist; dm_mask nhận ΔE float (Ruling R1) và min_blob = round(20 × scale_px²).
REGIONS = ("eyes", "nose", "mouth", "skin", "boundary")
REGION_ID = {r: i + 1 for i, r in enumerate(REGIONS)}
IGNORE = 255
EYES_DIL_FRAC = 0.03  # nới vùng eyes theo khoảng cách hai mắt (dùng chung build_regions và geo_iou)


class RegionMaps(NamedTuple):
    labels: np.ndarray
    lost: dict
    lost_frac: dict


def delta_e(a_bgr: np.ndarray, b_bgr: np.ndarray, blur_sigma: float) -> np.ndarray:
    """ΔE (Euclid trong Lab) sau blur Gaussian; trả float32 [H,W]."""
    def lab(x):
        x = x.astype(np.float32) / 255.0
        if blur_sigma > 0:
            x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
        return cv2.cvtColor(x, cv2.COLOR_BGR2Lab)

    d = lab(a_bgr) - lab(b_bgr)
    return np.sqrt((d * d).sum(axis=2)).astype(np.float32)


def scale_px(eye_dist: float, cfg: Config) -> float:
    """Tỉ lệ so với template 336 cũ (kernel/blob px đều nhân hệ số này)."""
    return float(eye_dist) / cfg.eye_dist_ref


def odd_scaled(k336: float, s: float) -> int:
    """Số lẻ >= 3 gần nhất với k336 × s; hòa thì lấy số lẻ lớn hơn (Ruling R4)."""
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
    """Nền = ngoài hull nới bg_dilate_frac × H (mọi pixel trong crop đều hợp lệ)."""
    r = int(round(cfg.bg_dilate_frac * hull.shape[0]))
    return ~_dil(hull, r)


def _eyes_dil(eye_dist: float) -> int:
    return max(1, int(round(EYES_DIL_FRAC * eye_dist)))


def build_regions(parse_real: np.ndarray, parse_fake: np.ndarray, eye_dist: float, cfg: Config) -> RegionMaps:
    """5 vùng rời nhau; vật che khuất bị trừ, mất > region_lost_max thì bỏ vùng (IGNORE)."""
    hull = face_hull(parse_real)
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


def geo_iou(parse_a: np.ndarray, parse_b: np.ndarray, region: str, eye_dist: float) -> float:
    """IoU mask bộ phận (eyes/nose/mouth; eyes đo trên mask đã nới) hoặc IoU hull mặt (skin/boundary).
    Cả hai rỗng → 0."""
    if region in _PART_LABELS:
        a, b = _isin(parse_a, _PART_LABELS[region]), _isin(parse_b, _PART_LABELS[region])
        if region == "eyes":
            a, b = _dil(a, _eyes_dil(eye_dist)), _dil(b, _eyes_dil(eye_dist))
    else:
        a, b = face_hull(parse_a), face_hull(parse_b)
    u = int((a | b).sum())
    return float((a & b).sum()) / u if u else 0.0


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


# ---------------- mask và ghép ----------------
SAMPLE_REGIONS = ("eyes", "nose", "mouth", "skin")  # bỏ boundary: không method FF++ nào sửa viền mặt


def region_areas(labels: np.ndarray, dm: np.ndarray) -> dict[str, int]:
    """Diện tích |vùng ∩ D_m| (px) cho từng vùng trong SAMPLE_REGIONS; chỉ giữ vùng > 0.
    Vùng mất đã là IGNORE trong labels nên tự bị loại."""
    out: dict[str, int] = {}
    for r in SAMPLE_REGIONS:
        n = int(((labels == REGION_ID[r]) & dm).sum())
        if n > 0:
            out[r] = n
    return out


def sample_regions(areas: dict, thr_px: int, rng: np.random.Generator, cfg: Config) -> tuple[str, ...] | None:
    """Bốc tập vùng. Chép logic từ `sample_plan` cũ (git show 7b8df72:compsynth_ff/sampler.py),
    bỏ phần chọn method và CellIndex. None khi không có tập đủ diện tích."""
    names = [r for r in SAMPLE_REGIONS if r in areas]
    if sum(areas[r] for r in names) < thr_px:
        return None
    if rng.random() < cfg.p_full_face:  # k_reg = 4: mọi vùng đủ điều kiện (cả mặt)
        return tuple(names)
    ks = list(cfg.k_choices)
    for _ in range(cfg.max_tries):
        k = min(int(ks[int(rng.integers(0, len(ks)))]), len(names))
        pick = set(rng.choice(names, size=k, replace=False).tolist())
        regs = tuple(r for r in SAMPLE_REGIONS if r in pick)
        if sum(areas[r] for r in regs) >= thr_px:
            return regs
    return None


def _odd(rng: np.random.Generator, lo_hi) -> int:
    """Số lẻ ngẫu nhiên trong [lo, hi] (chép từ aug_blend._odd, commit 7b8df72)."""
    lo, hi = int(lo_hi[0]), int(lo_hi[1])
    return int(rng.choice(np.arange(lo | 1, hi + 1, 2)))


def erode_mask(m0: np.ndarray, rng: np.random.Generator, cfg: Config, s: float,
               thr_px: int = 0) -> tuple[np.ndarray, int]:
    """Erode ngẫu nhiên (xác suất erode_p; kernel ellipse odd_scaled(lẻ ~ U{erode_k}, s)).
    Chép từ sampler.erode_mask cũ (7b8df72). Nếu diện tích sau erode < thr_px thì trả (m0, 0)
    (Ruling R2). Trả (mask, erode_k thực dùng; 0 nếu không erode)."""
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
    """Mask mềm kiểu SBI, đã SỬA LỖI: M₀ lốm đốm mức pixel phải đặc TRƯỚC blur tầng 1.
    Bản cũ (aug_blend.soft_mask, 7b8df72) blur thẳng rồi `M[M<1]=0` nên không cửa sổ nào kín số 1
    và M co về ~1 px. Tầng 1 của SBI (blur rồi giữ pixel == max) thực chất là erode bằng kernel k1;
    ở đây làm đúng bằng erode ellipse k1 áp dụng riêng từng thành phần liên thông (8-liên thông),
    vì vùng mỏng (miệng 40x12, mắt 15x8) không chứa cửa sổ k1×k1 nào nên blur-ngưỡng-max chỉ còn
    1 pixel hoặc mất một mắt. Trước đó bỏ thành phần nhiễu có diện tích < max(round(20 s²), 0.1 × thành phần lớn nhất)
    (sàn tuyệt đối như min_blob của dm_mask; sàn tương đối vẫn giữ hai mắt vì cỡ gần nhau; không có
    thì pixel lẻ thành ô vuông k2×k2 ở cường độ r). Thành phần mà erode rỗng thì giữ nguyên.
    Blur tầng 2 và chuẩn hóa max cũng làm riêng từng thành phần rồi lấy max theo pixel: nếu chuẩn hóa
    chung thì blob mạnh kéo blob yếu (vd một mắt) xuống dưới 0.5·r. Thứ tự rng: k1, k2, σ, r. Trả (M float32 ∈ [0, r], params thực dùng)."""
    k1_raw = _odd(rng, cfg.blur1_k)
    k2_raw = _odd(rng, cfg.blur2_k)
    sig_raw = float(rng.uniform(cfg.blur2_sigma[0], cfg.blur2_sigma[1]))
    r = float(cfg.blend_r[int(rng.integers(0, len(cfg.blend_r)))])
    k1, k2, sig = odd_scaled(k1_raw, s), odd_scaled(k2_raw, s), sig_raw * s

    # (1) làm đặc M₀: close rồi lấp lỗ
    kc = odd_scaled(13, s)
    solid = cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    solid = _fill_holes(solid.astype(bool))
    # (2) không tràn ra ngoài vùng đã bốc (nới nhẹ)
    solid &= _dil(region_union, kc // 2)
    # (2b) bỏ thành phần nhiễu: diện tích < max(round(20 s²), 0.1 × thành phần lớn nhất)
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    areas = np.bincount(cc.ravel(), minlength=n)[1:]
    if areas.size == 0:
        return np.zeros(solid.shape, np.float32), {"r": r, "blur1_k": k1, "blur2_k": k2, "blur2_sigma": sig}
    floor = max(round(20 * s ** 2), 0.1 * areas.max())
    keep = np.flatnonzero(areas >= floor) + 1
    solid = np.isin(cc, keep)
    # (3)-(5) theo từng thành phần 8-liên thông: lõi = erode(solid_c, k1); blur tầng 2; chuẩn hóa max = 1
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
    """Ghép src vào base theo M (chép từ aug_blend.paste, 7b8df72)."""
    m = M[..., None].astype(np.float32)
    out = np.round(m * src.astype(np.float32) + (1.0 - m) * base.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_frac_final(M: np.ndarray, r: float) -> float:
    """Tỉ lệ pixel có M > 0.5·r (r > 0)."""
    return float(np.mean(M > 0.5 * r))


def visible_de(base: np.ndarray, src: np.ndarray, M: np.ndarray, r: float, blur_sigma: float) -> float:
    """Khác biệt NỘI DUNG giữa ảnh nền và ảnh nguồn sắp dán: median ΔE(base, src) trên {M > 0.5·r}. Rỗng → 0.0.

    Đo trước paste nên r (độ đậm khi dán) không tham gia chọn lọc: phân bố r của rep giữ như lúc bốc
    (đo sau paste làm rep mất gần hết r = 0.25). Rep phải có giá trị ≥ tau."""
    region = M > 0.5 * r
    if not region.any():
        return 0.0
    return float(np.median(delta_e(base, src, blur_sigma)[region]))


# ---------------- thống kê val và ngưỡng ----------------
# Ngưỡng chỉ tính trên FF++ val (không dùng test). ΔE lưu uint8 = ΔE × 4, giải mã /4 trước dm_mask (Ruling R1).
HIST_BINS = 256
HIST_W = 0.25  # 256 bin rộng 0.25 trên [0, 64)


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
    np.savez_compressed(path, **arrs)


def load_valstats(path: Path, regions: bool = True) -> dict:
    """Đọc npz thống kê val. regions=False: chỉ phần nhẹ (bg_hist, pair_medians), regions = []."""
    with np.load(Path(path), allow_pickle=False) as z:
        methods, eyes = z["reg_method"], z["reg_eye"]
        regions = ([(str(methods[i]), z[f"de_{i}"], z[f"lab_{i}"], float(eyes[i])) for i in range(len(methods))]
                   if regions else [])
        return {"tid": str(z["tid"]), "bg_hist": z["bg_hist"].astype(np.int64),
                "pair_medians": {str(k): float(v) for k, v in zip(z["pm_keys"], z["pm_vals"])},
                "regions": regions}


def _crop(img: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


# ---- Căn fake bị cắt giữa theo chiều rộng (F2F/NT: W làm tròn xuống bội 16, vd 720 -> 704) ----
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


def val_target_stats(tid: str, real: Video, fakes: dict, keep: list, crop_geo: dict, cfg: Config,
                     parser: FaceParser, out_path: Path | None = None) -> dict:
    """Thống kê val cho một target. `keep`/`crop_geo` của video real lấy từ manifest_raw:
    crop_geo = {frame: ((x0, y0, x1, y1), eye_dist)}.

    Nền: trên crop ngữ cảnh (ΔE real↔fake, chỉ pixel nền). Mask: trên crop thường
    (ΔE uint8 và labels vùng đủ điều kiện). Mỗi video đọc tuần tự một lần. Lưu npz vào `out_path` nếu có.
    """
    if real.split != "val":
        raise GateError(f"val_target_stats chỉ chạy cho target thuộc val, nhận split={real.split!r} (tid={tid})")
    keep = [int(f) for f in keep]
    real_fr = read_frames(real.path, keep)
    sz_real = frame_size(real.path)
    dxs, fake_fr = {}, {}
    for m, v in fakes.items():
        try:
            dx = align_dx(sz_real, frame_size(v.path))
            if dx is None:  # khác H: không căn được, bỏ method
                continue
            try:
                fr = read_frames(v.path, keep)
            except IndexError:  # fake thiếu frame: đọc phần có được, bỏ các (frame, method) thiếu
                n = count_frames(v.path)
                fr = read_frames(v.path, [f for f in keep if f < n])
        except (IOError, IndexError):  # video fake hỏng/không có frame: chỉ bỏ method này, không bỏ cả target
            continue
        dxs[m], fake_fr[m] = dx, fr
    fakes = {m: fakes[m] for m in fake_fr}
    bg_hist = np.zeros(HIST_BINS, np.int64)
    pair_vals: dict[str, list] = {m: [] for m in fakes}
    regions: list = []
    for f in keep:
        img = real_fr[f]
        H, W = img.shape[:2]
        box = tuple(int(v) for v in crop_geo[f][0])
        cbox = ctx_box(box, W, H, cfg.ctx_scale)
        eye_dist = float(crop_geo[f][1])
        real_ctx, real_crop = _crop(img, cbox), _crop(img, box)
        avail = [m for m in fakes if f in fake_fr[m]]
        # nền trên crop ngữ cảnh (fake lệch: chỉ phần cột fake phủ được)
        parse_ctx = parser.parse([real_ctx])[0]
        bg = background_mask(face_hull(parse_ctx), cfg)
        if bg.any():
            for m in avail:
                W_f = fake_fr[m][f].shape[1]
                cols = align_cols(cbox, dxs[m], W_f)
                if cols is None or not bg[:, cols[0]:cols[1]].any():
                    continue
                bgm = bg[:, cols[0]:cols[1]]
                de = delta_e(real_ctx[:, cols[0]:cols[1]], _crop(fake_fr[m][f], _fake_box(cbox, cols, dxs[m])),
                             cfg.de_blur_sigma)
                _hist_add(bg_hist, de[bgm])
                pair_vals[m].append(float(np.median(de[bgm])))
        # vùng trên crop thường: chỉ method mà hộp crop nằm trọn trong khung fake
        avail = [m for m in avail if _full(box, align_cols(box, dxs[m], fake_fr[m][f].shape[1]))]
        if not avail:
            continue
        crops = [_crop(fake_fr[m][f], _fake_box(box, (0, box[2] - box[0]), dxs[m])) for m in avail]
        parsed = parser.parse([real_crop] + crops)
        parse_real = parsed[0]
        for m, crop, parse_fake in zip(avail, crops, parsed[1:]):
            labels = build_regions(parse_real, parse_fake, eye_dist, cfg).labels.copy()
            for r in SAMPLE_REGIONS:
                if geo_iou(parse_real, parse_fake, r, eye_dist) < cfg.geo_iou_min:
                    labels[labels == REGION_ID[r]] = IGNORE
            de = delta_e(real_crop, crop, cfg.de_blur_sigma)
            de_u8 = np.clip(np.round(de * 4), 0, 255).astype(np.uint8)
            regions.append((m, de_u8, labels, eye_dist))
    stats = {"tid": tid, "bg_hist": bg_hist,
             "pair_medians": {m: float(np.median(v)) for m, v in pair_vals.items() if v},
             "regions": regions}
    if out_path is not None:
        save_valstats(out_path, stats)
    return stats


def fallback_rates(valstats: list, tau: float, cfg: Config) -> dict:
    """Với mỗi ngưỡng trong lưới: tỉ lệ (frame, method) mà tổng diện tích vùng ∩ D_m < ngưỡng × diện tích crop."""
    fails: dict = {thr: {} for thr in cfg.min_mask_frac_grid}
    count: dict[str, int] = {}
    for st in valstats:
        _fallback_accumulate(st["regions"], tau, cfg, fails, count)
    return _fallback_finish(fails, count, cfg)


def _fallback_accumulate(regions: list, tau: float, cfg: Config, fails: dict, count: dict) -> None:
    """Cộng dồn số ca fail/tổng theo method cho từng ngưỡng (dùng chung bản trong bộ nhớ và bản streaming)."""
    for m, de_u8, labels, eye_dist in regions:
        dm = dm_mask(de_u8.astype(np.float32) / 4.0, tau, scale_px(eye_dist, cfg))  # giải mã uint8/4 (R1)
        tot = sum(region_areas(labels, dm).values())
        count[m] = count.get(m, 0) + 1
        for thr in cfg.min_mask_frac_grid:
            fails[thr][m] = fails[thr].get(m, 0) + int(tot < thr * labels.size)


def _fallback_finish(fails: dict, count: dict, cfg: Config) -> dict:
    return {thr: {m: fails[thr][m] / count[m] for m in count} for thr in cfg.min_mask_frac_grid}


def _median_finite(vals: list) -> float:
    v = [x for x in vals if np.isfinite(x)]
    return float(np.median(v)) if v else float("nan")


def thresholds(stats: list, cfg: Config) -> dict:
    """Ngưỡng từ thống kê val: tau, misaligned_thr, min_mask_frac (+ bảng fallback)."""
    if not stats:
        raise ValueError("Không có thống kê val để tính ngưỡng")
    tau, pair = _light_thresholds(stats, cfg)
    return _finish_thresholds(tau, pair, fallback_rates(stats, tau, cfg), len(stats), cfg)


def thresholds_from_files(paths, cfg: Config) -> dict:
    """Như `thresholds` nhưng streaming: lượt 1 chỉ đọc phần nhẹ của mọi npz (tính tau), lượt 2 đọc regions
    từng file một, cộng dồn fail/tổng. Kết quả trùng `thresholds([load_valstats(p) ...], cfg)`."""
    paths = list(paths)
    if not paths:
        raise ValueError("Không có thống kê val để tính ngưỡng")
    tau, pair = _light_thresholds([load_valstats(p, regions=False) for p in paths], cfg)
    fails: dict = {thr: {} for thr in cfg.min_mask_frac_grid}
    count: dict[str, int] = {}
    for p in paths:
        _fallback_accumulate(load_valstats(p)["regions"], tau, cfg, fails, count)
    return _finish_thresholds(tau, pair, _fallback_finish(fails, count, cfg), len(paths), cfg)


def _light_thresholds(stats: list, cfg: Config) -> tuple:
    """tau (phân vị histogram nền), list median nền theo cặp."""
    hist = np.sum([np.asarray(s["bg_hist"], np.int64) for s in stats], axis=0)
    cum = np.cumsum(hist) / max(1, hist.sum())
    b = int(np.argmax(cum >= cfg.tau_percentile / 100.0 - 1e-12))
    tau = (b + 1) * HIST_W
    pair = [v for s in stats for v in s.get("pair_medians", {}).values()]
    return tau, pair


def _finish_thresholds(tau: float, pair: list, rates: dict, n: int, cfg: Config) -> dict:
    ok = [thr for thr in cfg.min_mask_frac_grid if all(r <= cfg.fallback_max for r in rates[thr].values())]
    mis = cfg.bg_factor * _median_finite(pair)
    bad = {k: v for k, v in (("tau", tau), ("misaligned_thr", mis)) if not np.isfinite(v)}
    if bad:
        raise GateError(f"Ngưỡng không hữu hạn (thiếu thống kê nền trên val?): {bad}")
    return {"tau": float(tau),
            "misaligned_thr": float(mis),
            "min_mask_frac": float(max(ok)) if ok else float(min(cfg.min_mask_frac_grid)),
            "min_mask_frac_rule_met": bool(ok),
            "n_val_targets": n,
            "fallback": {str(thr): {m: float(r) for m, r in d.items()} for thr, d in rates.items()}}


# ---------------- nhánh tăng cường rep cho một target train ----------------
# rep (label FAKE): dán một bộ phận mặt của fake_m[f] lên real[f].


def _adrop(real: Video, frame_idx: int, level: str, kind: str, reason: str, method: str = "") -> dict:
    return {"level": level, "split": real.split, "method": method, "tid": real.tid, "video_id": real.video_id,
            "frame_idx": frame_idx, "kind": kind, "reason": reason}


def _median_bg(de: np.ndarray, bg: np.ndarray) -> float:
    """Median ΔE trên nền (người gọi phải bảo đảm bg không rỗng; nền rỗng → inf)."""
    return float(np.median(de[bg])) if bg.any() else float("inf")


def _read_cropped(path: Path, need: dict) -> dict:
    """need: idx -> list hộp. Đọc một lượt, mỗi idx lưu crop hợp của các hộp: idx -> (hộp_hợp, mảng)."""
    ub = {i: (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
          for i, bs in need.items()}
    fr = read_frames(path, list(need), crop=ub)
    return {i: (ub[i], fr[i]) for i in need}


def _view(store: dict, idx: int, box) -> np.ndarray:
    """Cắt hộp `box` (toạ độ frame gốc) từ crop hợp đã lưu của chỉ số idx."""
    (ux0, uy0, _, _), arr = store[idx]
    x0, y0, x1, y1 = box
    return arr[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0]


def _build_mask(parse_real, parse_other, real_crop, other_crop, eye_dist, s, rng, cfg, params,
                src_vis: bool = False):
    """Bước 5: mask từ cặp (real, nguồn). Trả str (lý do bỏ) hoặc dict kết quả. Thứ tự rng: [vùng, erode, soft_mask] × (≤ mask_tries).

    src_vis=True (rep): nội dung dán phải khác real thấy được, visible_de(real, nguồn) ≥ tau; không thì bốc lại.
    Hết lượt → lý do của lượt cuối ("small_mask" hoặc "invisible")."""
    labels = build_regions(parse_real, parse_other, eye_dist, cfg).labels.copy()
    for r in SAMPLE_REGIONS:
        if geo_iou(parse_real, parse_other, r, eye_dist) < cfg.geo_iou_min:
            labels[labels == REGION_ID[r]] = IGNORE
    dm = dm_mask(delta_e(real_crop, other_crop, cfg.de_blur_sigma), params["tau"], s)
    thr_px = int(np.ceil(params["min_mask_frac"] * labels.size))
    # bốc lại (vùng → erode → soft_mask) trên CHÍNH rng khi small_mask, tối đa mask_tries lần; no_mask drop ngay
    for n_try in range(1, max(1, cfg.mask_tries) + 1):
        regs = sample_regions(region_areas(labels, dm), thr_px, rng, cfg)
        if regs is None:
            return "no_mask"
        union = np.zeros(labels.shape, bool)
        for r in regs:
            union |= labels == REGION_ID[r]
        m0 = union & dm
        m0e, ek = erode_mask(m0, rng, cfg, s, thr_px)
        M, p = soft_mask(m0e, union, rng, cfg, s)
        mf = mask_frac_final(M, p["r"])
        if mf < params["min_mask_frac"]:
            last = "small_mask"
            continue
        dv = float("nan")
        if src_vis:
            dv = visible_de(real_crop, other_crop, M, p["r"], cfg.de_blur_sigma)
            if dv < params["tau"]:
                last = "invisible"
                continue
        return {"M": M, "m0e": m0e, "regs": regs, "erode_k": ek, "p": p, "mask_frac_final": mf,
                "mask_tries": n_try, "de_vis": dv}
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
            "de_vis": float(res.get("de_vis", float("nan"))), "w": w, "h": h, "jpeg_q": jpeg_q}


def build_aug_target(tid: str, real: Video, fakes: dict, keep: list, crop_geo: dict, cfg: Config,
                     parser: FaceParser, params: dict, out_dir: Path, *, eval_split: bool = False,
                     emit_frames=None) -> tuple[list, list]:
    """Nhánh tăng cường cho một target train. Trả (rows manifest_aug, drops).

    `keep`/`crop_geo` của video real lấy từ manifest_raw (không detect lại): crop_geo = {frame: ((x0, y0, x1, y1),
    eye_dist)}. `out_dir` là gốc dataset (out_root/ffpp). Mỗi video chỉ đọc một lượt tuần tự.
    Mọi xử lý và mọi ảnh lưu đều ở độ phân giải gốc của crop (không resize). Chỉ crop ngữ cảnh được giữ trong bộ nhớ.

    Ghi chú cột: `m0_frac` tính SAU erode. Frame có nền rỗng bị bỏ qua khi kiểm lag/misaligned.

    Dùng cho rep val/test (`ffpp_rep_eval.py`): `eval_split=True` chỉ nhận split val/test, ghi vào `aug/{split}/`, seed
    tag `rep_{split}`. `emit_frames` giới hạn frame được ghi rep; kiểm lag/misaligned vẫn dùng toàn bộ `keep`.
    """
    allowed = ("val", "test") if eval_split else ("train",)
    if real.split not in allowed:
        raise GateError(f"build_aug_target chỉ chạy cho target thuộc {'/'.join(allowed)}, "
                        f"nhận split={real.split!r} (tid={tid})")
    seed_tag = f"rep_{real.split}" if eval_split else "rep"
    out_dir = Path(out_dir)
    keep = [int(f) for f in keep]
    methods = sorted(fakes)
    drops: list = []
    rows: list = []
    L = cfg.lag_shifts
    # fake là real cắt giữa theo W (F2F/NT) → căn bằng dx; khác H → không căn được: bỏ method (video-level)
    sz_real = frame_size(real.path)
    dxs, wfs = {}, {}
    for m in list(methods):
        try:
            sz_f = frame_size(fakes[m].path)
            if min(sz_f) <= 0:  # mở được nhưng không có frame (kích thước 0x0)
                raise IOError(f"Video không có kích thước frame: {fakes[m].path}")
        except IOError:  # video fake không mở được: chỉ bỏ method này
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "unreadable", m))
            continue
        dx = align_dx(sz_real, sz_f)
        if dx is None:
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "size_mismatch", m))
        else:
            dxs[m], wfs[m] = dx, sz_f[0]
    fakes = {m: fakes[m] for m in methods}
    # cột của cbox/box mà fake m phủ được (None: không phủ)
    def ccols(m, b):
        return align_cols(b, dxs[m], wfs[m])

    # hộp crop biết trước từ manifest_raw: chỉ giữ crop ngữ cảnh của từng (video, chỉ số) cần dùng, không giữ cả frame
    W, H = frame_size(real.path)
    geo = {}
    for f in keep:
        b, eye = crop_geo[f]
        box = tuple(int(v) for v in b)
        eye = float(eye)
        cbox = ctx_box(box, W, H, cfg.ctx_scale)
        geo[f] = (box, cbox, eye, scale_px(eye, cfg))

    # một lượt đọc mỗi video; real chỉ cần crop ngữ cảnh của chính các frame keep
    real_st = _read_cropped(real.path, {f: [geo[f][1]] for f in keep})

    def _read_fake(m):
        n_m = count_frames(fakes[m].path)
        need: dict = {}
        for f in keep:
            cols = ccols(m, geo[f][1])
            if cols is None:
                continue
            for sh in range(-L, L + 1):
                if 0 <= f + sh < n_m:
                    need.setdefault(f + sh, []).append(_fake_box(geo[f][1], cols, dxs[m]))
        return _read_cropped(fakes[m].path, need) if need else {}

    fake_st = {}
    for m in list(methods):
        try:
            fake_st[m] = _read_fake(m)
        except (IOError, IndexError):  # video fake hỏng/không có frame: chỉ bỏ method này
            methods.remove(m)
            drops.append(_adrop(real, -1, "video", "rep", "unreadable", m))

    # nền từng frame keep (parse crop ngữ cảnh của real)
    bgs = {f: background_mask(face_hull(parser.parse([_view(real_st, f, geo[f][1])])[0]), cfg) for f in keep}

    # lệch pha (lag) / misaligned theo method; frame có nền rỗng bị bỏ qua (như val_target_stats)
    dropped = set()
    for m in methods:
        e0, flags = [], []
        for f in keep:
            box, cbox, eye, s = geo[f]
            cols = ccols(m, cbox)
            if f not in fake_st[m] or cols is None or not bgs[f][:, cols[0]:cols[1]].any():
                continue
            bg = bgs[f][:, cols[0]:cols[1]]
            rc = _view(real_st, f, cbox)[:, cols[0]:cols[1]]
            fcb = _fake_box(cbox, cols, dxs[m])
            e = np.full(2 * L + 1, np.inf)
            for sh in range(-L, L + 1):
                if f + sh in fake_st[m]:
                    e[sh + L] = _median_bg(delta_e(rc, _view(fake_st[m], f + sh, fcb), cfg.de_blur_sigma), bg)
            flags.append(frame_lagged(e, cfg.lag_margin))
            e0.append(e[L])
        if pair_lagged(flags, cfg.lag_frac):
            dropped.add(m)
            drops.append(_adrop(real, -1, "video", "rep", "lag", m))
        elif e0 and float(np.median(e0)) > params["misaligned_thr"]:
            dropped.add(m)
            drops.append(_adrop(real, -1, "video", "rep", "misaligned", m))

    # từng frame: rep cho mọi method dùng được
    base = Path("aug") / real.split
    emit = None if emit_frames is None else {int(f) for f in emit_frames}
    for f in keep:
        if emit is not None and f not in emit:
            continue
        box, cbox, eye, s = geo[f]
        rc = _view(real_st, f, box)
        U = []
        for m in methods:
            if m in dropped:
                continue
            if not _full(box, ccols(m, box)):  # hộp crop không nằm trọn trong khung fake (đã dịch dx)
                drops.append(_adrop(real, f, "frame", "rep", "out_of_frame", m))
            elif f in fake_st[m]:
                U.append(m)
            else:  # fake ngắn hơn real: không có frame f
                drops.append(_adrop(real, f, "frame", "rep", "fake_short", m))
        if not U:
            drops.append(_adrop(real, f, "frame", "rep", "no_usable_method"))
            continue
        fcrops = [_view(fake_st[m], f, _fake_box(box, (0, box[2] - box[0]), dxs[m])) for m in U]
        parsed = parser.parse([rc] + fcrops)  # một lần gọi cho real và mọi fake của frame
        parse_real, pf, fc = parsed[0], dict(zip(U, parsed[1:])), dict(zip(U, fcrops))

        for m in U:
            rr = np.random.default_rng(item_seed(tid, f, m, seed_tag))
            res = _build_mask(parse_real, pf[m], rc, fc[m], eye, s, rr, cfg, params, src_vis=True)
            if isinstance(res, str):
                drops.append(_adrop(real, f, "frame", "rep", res, m))
                continue
            rel = base / "rep" / m / tid / f"{f:05d}.jpg"
            mrel = base / "masks" / f"rep_{m}" / tid / f"{f:05d}.png"
            save_img(out_dir / rel, paste(rc, fc[m], res["M"]), cfg.jpeg_quality)
            save_mask(out_dir / mrel, res["m0e"].astype(np.uint8) * 255)
            rows.append(_aug_row(rel.as_posix(), mrel.as_posix(), tid, real, f, m, res,
                                 item_seed(tid, f, m, seed_tag), cfg.jpeg_quality))
    return rows, drops


def params_sha256(params: dict) -> str:
    """SHA-256 của JSON chuẩn (sort_keys) chỉ gồm các khóa ngưỡng dùng cho aug."""
    return _sha_json({k: params[k] for k in THRESH_KEYS})


def val_medians(paths: list) -> dict:
    """Median (qua target val) của median nền cặp theo method và của mọi cặp. Dùng cho summary."""
    stats = [load_valstats(p, regions=False) for p in paths]
    by: dict = {}
    for st in stats:
        for m, v in st["pair_medians"].items():
            by.setdefault(m, []).append(v)
    return {"pair": {m: _median_finite(v) for m, v in sorted(by.items())},
            "pair_all": _median_finite([v for vs in by.values() for v in vs])}
