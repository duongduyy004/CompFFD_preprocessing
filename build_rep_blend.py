"""Sinh `rep_blend` cho Arm 2 (CompFFD/ablation_arms_design.md): dựng lại các rep của Arm 0 (`raw_rep_filt`) với
color matching + ghép mềm/Poisson thay vì paste cứng, kèm mask mềm (GT cho Arm 3) và nhãn/trọng số mềm.

Tiến trình (chạy từ preprocessing/, trong venv preprocessing):
    python build_rep_blend.py <out_root> --check [--video-root <ffpp_raw_dir>]
    python build_rep_blend.py <out_root>                  # dry-run: chỉ đếm, không ghi gì
    python build_rep_blend.py <out_root> --write [--seed 0] [--video-root <ffpp_raw_dir>]

Đầu vào: dòng rep của `ffpp/manifest_aug.parquet` SAU `ffd.data.augfilter.filter_aug` (cùng tập với Arm 0; import từ
detector, không viết lại). Với mỗi dòng: real = frame raw `method == "real"` cùng (tid, frame_idx); fake = crop từ
video `.mp4` gốc của method (căn theo hộp của real + dịch ngang `align_dx`, giống `preprocess_ffpp.build_aug_target`);
mask nhị phân từ `mask_path` (> 127).
Đầu ra (--write): ffpp/aug_blend/train/{rep (PNG, không nén lại),masks}/...,
ffpp/manifest_aug_blend.parquet (+ soft, weight, target), ffpp/drops_blend.parquet, ffpp/rep_blend_report.json.

`--check` tái dựng mask mềm từ `mask_path` + tham số trong `manifest_aug` (lùi về mask cứng nếu thiếu cột) rồi dán lại
so với ảnh rep hiện có; lệch TB >= 3 mức xám hoặc vùng mask không khớp thì dừng.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import preprocess_ffpp as pp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "detector"))  # ffd.data.augfilter (không có torch)
from ffd.data.augfilter import filter_aug  # noqa: E402

MIN_AREA = 0.05  # bỏ mẫu có mask.mean() < 0.05 (tỉ lệ diện tích mask / ảnh crop)
P_CLONE, P_SOFT = 0.5, 0.2
SIGMA = (3.0, 9.0)
BORDER = 2  # bbox mask cách biên < 2 px -> không dùng seamlessClone
CHECK_MAX_DIFF = 3.0  # mức xám


def _imread_gray(path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Không đọc được mask: {path}")
    return img


def _imread(path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Không đọc được ảnh: {path}")
    return img


def color_match(src: np.ndarray, dst: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Dịch/co giãn mean/std LAB của `src` trong vùng mask > 0.5 về mean/std của `dst` cùng vùng; uint8 BGR.
    std_src bị chặn dưới 1e-6, tỉ lệ std_dst/std_src bị chặn trong [0.2, 5.0] theo từng kênh LAB.
    Vùng rỗng -> trả bản sao src."""
    region = np.asarray(mask) > 0.5
    if not region.any():
        return src.copy()
    s = cv2.cvtColor(src.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    d = cv2.cvtColor(dst.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    out = np.empty_like(s)
    for c in range(3):
        ms, ss = float(s[..., c][region].mean()), max(float(s[..., c][region].std()), 1e-6)
        md, sd = float(d[..., c][region].mean()), float(d[..., c][region].std())
        out[..., c] = (s[..., c] - ms) * float(np.clip(sd / ss, 0.2, 5.0)) + md
    bgr = cv2.cvtColor(out, cv2.COLOR_LAB2BGR)
    return np.clip(np.round(bgr * 255.0), 0, 255).astype(np.uint8)


def blend(real: np.ndarray, fake: np.ndarray, mask_bin: np.ndarray, rng: np.random.Generator, *,
          use_clone: bool) -> tuple[np.ndarray, np.ndarray]:
    """Trả (ảnh, mask mềm). Mask mềm = Gauss(mask nhị phân, σ ~ U(3,9)) — σ là lần bốc ĐẦU TIÊN của rng — và là
    GT của Arm 3 ở cả hai nhánh. Color matching chạy trước (một lần) cho cả hai nhánh. `use_clone`:
    cv2.seamlessClone(NORMAL_CLONE) với mask NHỊ PHÂN 0/255 (không bao giờ mask mềm), tâm = tâm boundingRect;
    mask rỗng -> trả real; lùi về alpha blend khi bbox cách biên < 2 px hoặc cv2.error."""
    m = np.asarray(mask_bin) > 0
    if m.shape[:2] != real.shape[:2]:
        raise ValueError(f"mask {m.shape[:2]} khác kích thước ảnh real {real.shape[:2]}")
    sigma = float(rng.uniform(*SIGMA))
    soft = np.clip(cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma), 0.0, 1.0)
    if not m.any():
        return real.copy(), soft
    if fake.shape != real.shape:
        fake = cv2.resize(fake, (real.shape[1], real.shape[0]), interpolation=cv2.INTER_AREA)
    fake = color_match(fake, real, m.astype(np.float32))
    if use_clone:
        mask_u8 = m.astype(np.uint8) * 255
        x, y, w, h = cv2.boundingRect(mask_u8)
        H, W = m.shape
        if not (x < BORDER or y < BORDER or x + w > W - BORDER or y + h > H - BORDER):
            try:
                return cv2.seamlessClone(fake, real, mask_u8, (x + w // 2, y + h // 2), cv2.NORMAL_CLONE), soft
            except cv2.error:
                pass
    return pp.paste(real, fake, soft), soft


def _rep_rows(root: Path):
    ff = Path(root) / "ffpp"
    aug = pd.read_parquet(ff / "manifest_aug.parquet")
    aug = aug[aug.kind == "rep"].reset_index(drop=True)
    kept, fs = filter_aug(aug)
    return ff, kept, fs


def _resolve_video_root(ff: Path, video_root: Path | None) -> Path | None:
    if video_root is not None:
        vr = Path(video_root)
        if not vr.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục video gốc: {vr}")
        return vr
    pp_json = ff / "params.json"
    if pp_json.exists():
        dr = json.loads(pp_json.read_text(encoding="utf-8")).get("config", {}).get("data_root")
        if dr:
            vr = Path(dr)
            if not vr.is_dir():
                raise FileNotFoundError(f"Không thấy thư mục video gốc ghi trong params.json ({vr}); "
                                        "truyền --video-root <đường_dẫn_FF++_gốc>")
            return vr
    return None


class _RawLookup:
    """Tra cứu nguồn real (theo frame) và video fake (theo cặp (method, tid)) từ manifest_raw + video_root."""

    def __init__(self, ff: Path, video_root: Path | None):
        raw = pd.read_parquet(ff / "manifest_raw.parquet")
        raw = raw[raw.split == "train"]
        self.video_root = video_root
        self.by_frame = {(str(r.method), str(r.tid), int(r.frame_idx)): r for r in raw.itertuples()}
        self.fake_vid: dict[tuple[str, str], tuple[str, tuple[int, int] | None]] = {}
        for r in raw[raw.method != "real"].itertuples():
            k = (str(r.method), str(r.tid))
            if k not in self.fake_vid:
                sz = (int(r.src_w), int(r.src_h)) if hasattr(r, "src_w") and pd.notna(r.src_w) else None
                self.fake_vid[k] = (str(r.video_id), sz)
        self._resolved: dict[tuple[str, str], tuple[Path, tuple[int, int]] | None] = {}

    def _resolve_fake(self, method: str, tid: str) -> tuple[Path, tuple[int, int]] | None:
        assert self.video_root is not None
        k = (method, tid)
        if k in self._resolved:
            return self._resolved[k]
        if k in self.fake_vid:
            vid, sz = self.fake_vid[k]
            mp4 = self.video_root / pp.METHOD_DIRS[method] / f"{vid}.mp4"
            if not mp4.is_file():
                self._resolved[k] = None
                return None
            if sz is None:
                sz = pp.frame_size(mp4)
            self._resolved[k] = (mp4, sz)
            return self._resolved[k]
        # Trường hợp video fake bị loại khỏi manifest_raw (< min_keep frame) nhưng build_aug_target vẫn dùng
        mdir = self.video_root / pp.METHOD_DIRS[method]
        matches = [p for p in sorted(mdir.glob(f"{tid}_*.mp4")) if p.stem.partition("_")[0] == tid]
        if len(matches) != 1:
            self._resolved[k] = None
            return None
        mp4 = matches[0]
        self._resolved[k] = (mp4, pp.frame_size(mp4))
        return self._resolved[k]

    def has_sources(self, row) -> bool:
        if ("real", str(row.tid), int(row.frame_idx)) not in self.by_frame:
            return False
        if self.video_root is None:
            return (str(row.method), str(row.tid), int(row.frame_idx)) in self.by_frame
        return self._resolve_fake(str(row.method), str(row.tid)) is not None

    def require_real(self, row):
        kr = ("real", str(row.tid), int(row.frame_idx))
        if kr not in self.by_frame:
            raise ValueError(f"Thiếu frame raw nguồn {kr} cho rep {row.path}")
        return self.by_frame[kr]

    def load_fake_crops(self, ff: Path, rows) -> dict[tuple[str, str, int], np.ndarray]:
        """Lấy crop fake đúng hộp của real (dịch ngang `align_dx`) từ video gốc; fallback về ảnh raw khi test."""
        if self.video_root is None:
            out = {}
            for row in rows:
                kf = (str(row.method), str(row.tid), int(row.frame_idx))
                if kf not in self.by_frame:
                    raise ValueError(f"Thiếu frame raw nguồn {kf} cho rep {row.path}")
                out[kf] = _imread(ff / self.by_frame[kf].path)
            return out

        by_mp4: dict[Path, dict[int, tuple[int, int, int, int]]] = {}
        key_map: dict[tuple[Path, int], tuple[str, str, int]] = {}
        for row in rows:
            rr = self.require_real(row)
            method, tid, f_idx = str(row.method), str(row.tid), int(row.frame_idx)
            resolved = self._resolve_fake(method, tid)
            if resolved is None:
                raise ValueError(f"Thiếu video fake nguồn cho ({method!r}, {tid!r}) tại rep {row.path}")
            mp4, fake_sz = resolved
            dx = pp.align_dx((int(rr.src_w), int(rr.src_h)), fake_sz)
            if dx is None:
                raise ValueError(f"Khác chiều cao src_h giữa real và {method} tại {row.path}")
            rbox = (int(rr.crop_x0), int(rr.crop_y0), int(rr.crop_x1), int(rr.crop_y1))
            fbox = pp._fake_box(rbox, (0, rbox[2] - rbox[0]), dx)
            by_mp4.setdefault(mp4, {})[f_idx] = fbox
            key_map[(mp4, f_idx)] = (method, tid, f_idx)

        out = {}
        for mp4, crop_map in by_mp4.items():
            frames = pp.read_frames(mp4, sorted(crop_map), crop=crop_map)
            for f_idx, fr in frames.items():
                out[key_map[(mp4, f_idx)]] = fr
        return out


def _blend_path(p: str, png: bool = False) -> str:
    if not p.startswith("aug/"):
        raise ValueError(f"Đường dẫn rep không bắt đầu bằng 'aug/': {p}")
    q = "aug_blend/" + p[len("aug/"):]
    return str(Path(q).with_suffix(".png").as_posix()) if png else q


def build(root, write: bool = False, seed: int = 0, video_root: Path | None = None) -> dict:
    """Dựng rep_blend. write=False: chỉ đếm (đọc mask để đếm `small_area`, không ghi gì). Trả báo cáo
    {n_rep_before_filter, tau_m, n_rep, n_rep_before_blend_drop, n_rep_after_blend_drop, drops}."""
    ff, kept, fs = _rep_rows(root)
    vroot = _resolve_video_root(ff, video_root)
    lookup = _RawLookup(ff, vroot)
    missing = [r for r in kept.itertuples() if not lookup.has_sources(r)]  # đếm HẾT trước, kể cả dry-run
    if missing and write:  # thiếu nguồn -> lỗi rõ kèm tổng số, không bỏ lặng lẽ
        raise ValueError(f"Thiếu nguồn cho {len(missing)} rep (ví dụ {[m.path for m in missing[:5]]}); "
                         "chạy dry-run để xem báo cáo, kiểm tra manifest_raw / --video-root rồi chạy lại")
    miss_paths = {m.path for m in missing}
    out, drops = [], []
    for row in kept.itertuples():
        if row.path in miss_paths:
            continue  # chỉ xảy ra ở dry-run (write=True đã raise ở trên)
        lookup.require_real(row)
        mask = _imread_gray(ff / row.mask_path) > 127
        if mask.mean() < MIN_AREA:
            drops.append({"path": row.path, "tid": row.tid, "video_id": row.video_id, "frame_idx": row.frame_idx,
                          "method": row.method, "reason": "small_area"})
            continue
        rng = np.random.default_rng(pp.item_seed(seed, row.path))
        use_clone, soft = bool(rng.random() < P_CLONE), bool(rng.random() < P_SOFT)
        out.append({"row": row, "soft": soft, "use_clone": use_clone, "rng": rng})

    if write:
        fake_crops = lookup.load_fake_crops(ff, [r["row"] for r in out])
        for rec in out:
            row = rec["row"]
            rr = lookup.require_real(row)
            fake_img = fake_crops[(str(row.method), str(row.tid), int(row.frame_idx))]
            mask = _imread_gray(ff / row.mask_path) > 127
            img, sm = blend(_imread(ff / rr.path), fake_img, mask, rec["rng"], use_clone=rec["use_clone"])
            # PNG lossless: crop raw đã nén JPEG một lần; lưu JPEG nữa là nén lần hai (rep Arm 0 chỉ nén một lần)
            pp._atomic_imwrite(ff / _blend_path(row.path, png=True), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            pp.save_mask(ff / _blend_path(row.mask_path), np.round(sm * 255).astype(np.uint8))

    reasons: dict = {}
    for d in drops:
        reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
    report = {"manifest_aug_sha256": hashlib.sha256((ff / "manifest_aug.parquet").read_bytes()).hexdigest(),
              "n_rep_before_filter": int(fs["n_rep_before"]), "tau_m": float(fs["tau_m"]),
              "n_rep": int(fs["n_rep_kept"]), "n_rep_before_blend_drop": int(fs["n_rep_kept"]),
              "n_rep_after_blend_drop": len(out), "drops": reasons}
    if not write:  # chỉ dry-run mới có thể có nguồn thiếu (write=True đã raise)
        report["missing_sources"] = len(missing)
        report["missing_examples"] = [m.path for m in missing[:5]]
        return report

    keep_idx = {(r["row"].tid, r["row"].frame_idx, r["row"].method): r["soft"] for r in out}
    man = kept[[(t, f, m) in keep_idx for t, f, m in zip(kept.tid, kept.frame_idx, kept.method)]].copy()
    man["soft"] = [keep_idx[(t, f, m)] for t, f, m in zip(man.tid, man.frame_idx, man.method)]
    man["weight"] = np.where(man.soft, 0.5, 1.0)
    man["target"] = np.where(man.soft, 0.85, 0.9)
    man["path"] = man.path.map(lambda p: _blend_path(p, png=True))
    man["mask_path"] = man.mask_path.map(_blend_path)
    man["jpeg_q"] = 0
    _write_parquet(pd.DataFrame(drops, columns=["path", "tid", "video_id", "frame_idx", "method", "reason"]),
                   ff / "drops_blend.parquet")
    _write_parquet(man.reset_index(drop=True), ff / "manifest_aug_blend.parquet")  # ghi sau cùng
    tmp = ff / "rep_blend_report.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, ff / "rep_blend_report.json")
    return report


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _eye_dist_ref(ff: Path) -> float:
    pp_json = ff / "params.json"
    if pp_json.exists():
        val = json.loads(pp_json.read_text(encoding="utf-8")).get("config", {}).get("eye_dist_ref")
        if val is not None and float(val) > 0:
            return float(val)
    return 66.07


def _reconstruct_soft_mask(mask_bin: np.ndarray, row, rr, eye_dist_ref: float = 66.07) -> np.ndarray:
    """Tái dựng mask mềm M của `preprocess_ffpp.soft_mask` từ `m0e` (`mask_path`) và các tham số đã lưu trong
    `manifest_aug` (`blur1_k`, `blur2_k`, `blur2_sigma`, `r`) + `eye_dist` của frame real.
    Do `region_union` không lưu trên đĩa, bước kẹp dùng `_dil(m0e, kc // 2)` thay thế để tránh `_fill_holes`
    lấp các bộ phận không được chọn. Thiếu cột `blur*` (dữ liệu test tổng hợp dán cứng) -> lùi về mask cứng × r."""
    m = np.asarray(mask_bin, dtype=bool)
    r = float(getattr(row, "r", 1.0))
    vals = [getattr(row, c, None) for c in ("blur1_k", "blur2_k", "blur2_sigma")]
    if any(v is None or pd.isna(v) for v in vals):
        return m.astype(np.float32) * r
    k1, k2, sig = int(vals[0]), int(vals[1]), float(vals[2])
    if k1 < 1 or k2 < 1 or not np.isfinite(sig):
        return m.astype(np.float32) * r
    k1 = k1 if k1 % 2 == 1 else k1 + 1
    k2 = k2 if k2 % 2 == 1 else k2 + 1
    eye = getattr(rr, "eye_dist", None)
    s = float(eye) / eye_dist_ref if eye is not None and pd.notna(eye) and float(eye) > 0 else 1.0
    kc = pp.odd_scaled(13, s)
    solid = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    solid = pp._fill_holes(solid.astype(bool)) & pp._dil(m, kc // 2)
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    areas = np.bincount(cc.ravel(), minlength=n)[1:]
    if areas.size == 0:
        return np.zeros(solid.shape, np.float32)
    floor = max(round(20 * s ** 2), 0.1 * areas.max())
    solid = np.isin(cc, np.flatnonzero(areas >= floor) + 1)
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
    return (M * r).astype(np.float32)


def check_source(root, n: int = 32, thr: float = CHECK_MAX_DIFF, max_ratio: float = 0.5,
                 video_root: Path | None = None) -> dict:
    """Dán lại real+fake bằng mask mềm tái dựng (từ `m0e` + `blur1_k`/`blur2_k`/`blur2_sigma`/`r`; lùi về mask cứng
    nếu thiếu cột), so với ảnh rep hiện có. Hai điều kiện, thất bại -> SystemExit:
    (1) lệch tuyệt đối TB trên cả ảnh < thr mức xám; (2) trong vùng mask (giãn 5 px), lệch của bản dán lại
    phải nhỏ hơn max_ratio lần lệch đối chứng |real - rep| cùng vùng."""
    ff, kept, _ = _rep_rows(root)
    vroot = _resolve_video_root(ff, video_root)
    lookup = _RawLookup(ff, vroot)
    eye_ref = _eye_dist_ref(ff)
    pick = kept.iloc[np.unique(np.linspace(0, len(kept) - 1, min(n, len(kept))).astype(int))]
    pick_rows = list(pick.itertuples())
    fake_crops = lookup.load_fake_crops(ff, pick_rows)
    whole, region, control = [], [], []
    for row in pick_rows:
        rr = lookup.require_real(row)
        real = _imread(ff / rr.path)
        fake = fake_crops[(str(row.method), str(row.tid), int(row.frame_idx))]
        rep = _imread(ff / row.path)
        if not (fake.shape == real.shape == rep.shape):
            raise SystemExit(f"--check: kích thước khác nhau real {real.shape}, fake {fake.shape}, rep {rep.shape} "
                             f"({row.path}): crop fake không khớp nguồn của rep. Dừng.")
        mask = _imread_gray(ff / row.mask_path) > 127
        M = _reconstruct_soft_mask(mask, row, rr, eye_dist_ref=eye_ref)
        pasted = pp.paste(real, fake, M).astype(np.float32)
        reg = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        d_new, d_old = np.abs(pasted - rep.astype(np.float32)), np.abs(real.astype(np.float32) - rep.astype(np.float32))
        whole.append(float(d_new.mean()))
        region.append(float(d_new[reg].mean()))
        control.append(float(d_old[reg].mean()))
    res = {"n_checked": len(whole), "mean_abs_diff": float(np.mean(whole)), "max_abs_diff": float(np.max(whole)),
           "region_diff": float(np.mean(region)), "region_control": float(np.mean(control))}
    if res["mean_abs_diff"] >= thr or res["region_diff"] >= max_ratio * res["region_control"]:
        raise SystemExit(f"--check: bản dán lại không giải thích được rep (cả ảnh {res['mean_abs_diff']:.2f} mức xám, "
                         f"vùng mask {res['region_diff']:.2f} vs đối chứng {res['region_control']:.2f}): crop fake "
                         f"KHÔNG khớp nguồn của rep (giả thiết sai). Dừng, không blend. {res}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", type=Path, help="out_root của preprocessing (chứa ffpp/)")
    ap.add_argument("--write", action="store_true", help="ghi ảnh/manifest (mặc định: dry-run chỉ đếm)")
    ap.add_argument("--check", action="store_true", help="kiểm giả thiết nguồn fake; không kèm --write thì dừng sau đó")
    ap.add_argument("--no-check", action="store_true", help="--write bỏ qua check (chỉ khi đã biết nguồn lệch và chấp nhận)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video-root", type=Path, default=None,
                    help="thư mục video FF++ gốc (mặc định đọc từ ffpp/params.json -> config.data_root)")
    a = ap.parse_args(argv)
    if a.check or (a.write and not a.no_check):  # --write luôn kiểm trước, trừ khi --no-check
        print(json.dumps(check_source(a.root, video_root=a.video_root), indent=2))
        if not a.write:
            return 0
    print(json.dumps(build(a.root, write=a.write, seed=a.seed, video_root=a.video_root), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())