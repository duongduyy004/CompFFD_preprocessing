"""E0: tính lại nhãn vùng từ pixel thật sự bị thay, cho rep và cho fake gốc (dùng cho đầu vùng và bộ đo giải thích).

Vì sao cần: cột `regions` của manifest_aug ghi vùng ĐƯỢC BỐC. `mask_path` lưu mask TRƯỚC khi làm mềm (m0e), còn vùng dán
thật là mask mềm M: `soft_mask` lấp lỗ, bỏ mảng nhỏ rồi blur, nên vùng có tên có thể mất hẳn hoặc M lan sang vùng khác.

Đầu vào: chỉ ảnh và manifest đã có trong <out_root>/ffpp (không cần video gốc), cộng BiSeNet. CHỈ THÊM file, tất cả trong
    <out_root>/ffpp/e0/: labels_rep_<split>.parquet, labels_fake_<split>.parquet, summary_<split>.md,
                         masks_fake/<split>/<method>/<tid>/<frame>.png, _state/<split>/

Vùng: `rep_core.build_regions` trên (parse ảnh real, parse ảnh đang xét), như lúc sinh rep. Dải viền mặt không thuộc vùng nào.
Hai số đo cho mỗi vùng R (tỉ lệ diện tích của R):
- `cover_R` (chỉ rep): phần R nằm trong {M > 0.5 r}, M dựng lại từ m0e và tham số trong manifest. Đây là nhãn chính của rep.
- `de_R` (rep và fake gốc): phần R nằm trong D_m(ΔE(real, ảnh) > tau), tức thay đổi thấy được. Nhãn chính của fake gốc.
Đổi thành nhãn (`lab_R` từ cover, `vis_R` từ de): 1 nếu >= POS_MIN, 0 nếu <= NEG_MAX, -1 nếu ở giữa hoặc vùng bị che/mất.
NEG_MAX lớn hơn 1% nhiễu nền theo định nghĩa của tau (phân vị 99). Hai ngưỡng chốt 24/12/2026, trước khi xem kết quả.

Phần `train_fake`: nhãn cho fake gốc của FF++ train, để train đầu vùng. Tách riêng khỏi `train` (rep) với state riêng nên
chạy thêm không đụng nhãn rep đã có. Ghi labels_fake_train.parquet, masks_fake/train/, summary_train_fake.md.

Fake gốc được căn với real cùng (tid, frame) theo tọa độ crop; cột `status` ghi lý do không dùng được.
PNG masks_fake nằm trên khung crop của FAKE: 255 = đổi, 0 = không đổi, 128 = không biết.

Chống leakage: nhãn test chỉ để báo cáo; nhãn lấy từ ảnh ghép cặp nên không bao giờ là đầu vào của model.

Chạy:  python ffpp_labels_e0.py --config config.yaml --workers 4 [--splits train val test train_fake] [--limit K] [--fresh]
Mã thoát: 0 ổn; 1 có target lỗi / worker crash; 2 chốt kiểm hỏng.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import common as C
import ffpp_rep_eval as E
import rep_core as R
from ffpp_rep import ffpp_dir

STAGE = "ffpp_labels_e0"
CODE_FILES = ("common.py", "rep_core.py", "ffpp_rep_eval.py", "ffpp_labels_e0.py")
SPLITS = ("train", "val", "test", "train_fake")
PARTS = R.SAMPLE_REGIONS
POS_MIN, NEG_MAX = 0.20, 0.05
VALID_MIN = 0.90    # fake phủ ít hơn phần này của một vùng thì vùng đó là -1
OVERLAP_MIN = 0.80  # phần crop real mà crop fake phủ
BG_MIN = 0.01       # tối thiểu phần crop là nền để kiểm căn chỉnh
RESID_PX, RESID_MAX, RESID_BAD_MAX = 24, 0.01, 0.05  # ngoài M thì rep phải trùng real (sai khác JPEG)
BATCH = 16
UNKNOWN = 128

KEY = ["tid", "frame_idx", "method"]
REP_COLS = [*KEY, "path", "regions", "r", *(f"{k}_{p}" for k in ("cover", "de", "lab", "vis") for p in PARTS),
            "m0_in_named", "resid_out"]
FAKE_COLS = [*KEY, "path", "real_path", "status", "overlap", "bg_de", *(f"{k}_{p}" for k in ("de", "vis") for p in PARTS),
             "mask_path"]


def e0_dir(cfg: C.Config) -> Path:
    return ffpp_dir(cfg) / "e0"


def state_dir(cfg: C.Config, split: str) -> Path:
    return e0_dir(cfg) / "_state" / split


def base_split(split: str) -> str:
    return split.removesuffix("_fake")


def outputs(cfg: C.Config, split: str) -> list[Path]:
    d = e0_dir(cfg)
    if split == "train":  # chỉ có rep; fake gốc của train thuộc phần train_fake
        return [d / "labels_rep_train.parquet", d / "summary_train.md"]
    if split == "train_fake":
        return [d / "labels_fake_train.parquet", d / "summary_train_fake.md", d / "masks_fake/train"]
    return [d / f"labels_rep_{split}.parquet", d / f"labels_fake_{split}.parquet", d / f"summary_{split}.md",
            d / "masks_fake" / split]


# ---------------- thuật toán ----------------


def rebuild_mask(m0e: np.ndarray, region_union: np.ndarray, s: float, r: float, k1: int, k2: int,
                 sig: float) -> np.ndarray:
    """Mask mềm M đã dùng khi dán: các bước (1)-(5) của `rep_core.soft_mask` với tham số đã bốc sẵn (k1, k2, sig đã nhân s)."""
    kc = R.odd_scaled(13, s)
    solid = cv2.morphologyEx(m0e.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    solid = R._fill_holes(solid.astype(bool)) & R._dil(region_union, kc // 2)
    M = np.zeros(solid.shape, np.float32)
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    areas = np.bincount(cc.ravel(), minlength=n)[1:]
    if not areas.size:
        return M
    solid = np.isin(cc, np.flatnonzero(areas >= max(round(20 * s ** 2), 0.1 * areas.max())) + 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k1, k1))
    n, cc = cv2.connectedComponents(solid.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        sc = (cc == i).astype(np.uint8)
        ec = cv2.erode(sc, ker)
        Mc = cv2.GaussianBlur((ec if ec.any() else sc).astype(np.float32), (k2, k2), sig)
        if (mx := float(Mc.max())) > 0:
            M = np.maximum(M, Mc / mx)
    return (M * r).astype(np.float32)


def to_label(frac: float) -> int:
    if not np.isfinite(frac):
        return -1
    return 1 if frac >= POS_MIN else 0 if frac <= NEG_MAX else -1


def region_fracs(labels: np.ndarray, hit: np.ndarray, valid: np.ndarray | None = None) -> dict[str, float]:
    """Tỉ lệ pixel `hit` trong từng vùng; NaN nếu vùng rỗng/bị che, hoặc phần quan sát được < VALID_MIN."""
    out = {}
    for p in PARTS:
        m = labels == R.REGION_ID[p]
        n = int(m.sum())
        if valid is not None:
            m &= valid
        k = int(m.sum())
        out[p] = float((m & hit).sum()) / k if k and k >= VALID_MIN * n else float("nan")
    return out


def rep_row(row, real: np.ndarray, rep: np.ndarray, m0e: np.ndarray, p_real, p_rep, eye: float, cfg, tau: float) -> dict:
    s = R.scale_px(eye, cfg)
    labels = R.build_regions(p_real, p_rep, eye, cfg).labels
    union = np.isin(labels, [R.REGION_ID[p] for p in row.regions.split("+")])
    M = rebuild_mask(m0e, union, s, float(row.r), int(row.blur1_k), int(row.blur2_k), float(row.blur2_sigma))
    cover = region_fracs(labels, M > 0.5 * float(row.r))
    de = region_fracs(labels, R.dm_mask(R.delta_e(real, rep, cfg.de_blur_sigma), tau, s))
    out = M <= 0
    diff = np.abs(real.astype(np.int16) - rep).max(2) > RESID_PX
    d = {"tid": str(row.tid), "frame_idx": int(row.frame_idx), "method": row.method, "path": row.path,
         "regions": row.regions, "r": float(row.r),
         "m0_in_named": float((m0e & union).sum()) / max(1, int(m0e.sum())),
         "resid_out": float((diff & out).sum()) / max(1, int(out.sum()))}
    for p in PARTS:
        d |= {f"cover_{p}": cover[p], f"de_{p}": de[p], f"lab_{p}": to_label(cover[p]), f"vis_{p}": to_label(de[p])}
    return d


def place(box_real, box_fake, dx: int) -> tuple[tuple, tuple] | None:
    """Phần chung của hai hộp crop: ((slice trên crop real), (slice trên crop fake)). `dx`: x_real = x_fake + dx."""
    x0, y0, x1, y1 = box_real
    a0, b0, a1, b1 = box_fake[0] + dx, box_fake[1], box_fake[2] + dx, box_fake[3]
    u0, v0, u1, v1 = max(x0, a0), max(y0, b0), min(x1, a1), min(y1, b1)
    if u1 <= u0 or v1 <= v0:
        return None
    return (slice(v0 - y0, v1 - y0), slice(u0 - x0, u1 - x0)), (slice(v0 - b0, v1 - b0), slice(u0 - a0, u1 - a0))


def fake_row(f, rr, real: np.ndarray, fake: np.ndarray, p_real, p_fake, cfg, thr: dict) -> tuple[dict, np.ndarray | None]:
    """(dòng nhãn, mask uint8 trên khung crop fake hoặc None nếu không dùng được)."""
    d = {"tid": str(f.tid), "frame_idx": int(f.frame_idx), "method": f.method, "path": f.path, "real_path": rr.path,
         "status": "ok", "overlap": float("nan"), "bg_de": float("nan"), "mask_path": "",
         **{f"de_{p}": float("nan") for p in PARTS}, **{f"vis_{p}": -1 for p in PARTS}}
    dx = R.align_dx((int(rr.src_w), int(rr.src_h)), (int(f.src_w), int(f.src_h)))
    if dx is None:
        return d | {"status": "size_mismatch"}, None
    sl = place((rr.crop_x0, rr.crop_y0, rr.crop_x1, rr.crop_y1), (f.crop_x0, f.crop_y0, f.crop_x1, f.crop_y1), dx)
    valid = np.zeros(real.shape[:2], bool)
    if sl is not None:
        valid[sl[0]] = True
    d["overlap"] = float(valid.mean())
    if d["overlap"] < OVERLAP_MIN:
        return d | {"status": "low_overlap"}, None
    img, pf = real.copy(), np.zeros_like(p_real)  # ngoài phần chung: coi như trùng real, rồi loại bằng `valid`
    img[sl[0]], pf[sl[0]] = fake[sl[1]], p_fake[sl[1]]
    de = R.delta_e(real, img, cfg.de_blur_sigma)
    bg = R.background_mask(R.face_hull(p_real), cfg) & valid
    if bg.mean() < BG_MIN:
        return d | {"status": "no_background"}, None
    d["bg_de"] = float(np.median(de[bg]))
    if d["bg_de"] > thr["misaligned_thr"]:
        return d | {"status": "misaligned"}, None
    eye = float(rr.eye_dist)
    dm = R.dm_mask(de, thr["tau"], R.scale_px(eye, cfg)) & valid
    fr = region_fracs(R.build_regions(p_real, pf, eye, cfg).labels, dm, valid)
    for p in PARTS:
        d |= {f"de_{p}": fr[p], f"vis_{p}": to_label(fr[p])}
    out = np.full(fake.shape[:2], UNKNOWN, np.uint8)
    out[sl[1]] = dm[sl[0]].astype(np.uint8) * 255
    return d, out


# ---------------- đơn vị (một target) ----------------


def _files(cfg, split, tid) -> dict:
    d = state_dir(cfg, split)
    return {"rep": d / f"{tid}_rep.parquet", "fake": d / f"{tid}_fake.parquet", "done": d / f"{tid}.done"}


def clean_target(split, tid, rep, real, fake, cfg, st, thr) -> None:
    if split != "train":
        for d in (e0_dir(cfg) / "masks_fake" / base_split(split)).glob(f"*/{tid}"):
            shutil.rmtree(d, ignore_errors=True)
    for p in _files(cfg, split, tid).values():
        p.unlink(missing_ok=True)


def _img(ff: Path, rel: str) -> np.ndarray:
    x = E._read(ff / rel)
    if x is None:
        raise IOError(f"không đọc được ảnh {ff / rel}")
    return x


def run_target(split, tid, rep, real, fake, cfg, st, thr, models) -> None:
    ff = ffpp_dir(cfg)
    by = {int(r.frame_idx): r for r in real.itertuples(index=False)}
    jobs = [("rep", r) for r in rep.itertuples(index=False)] + [("fake", r) for r in fake.itertuples(index=False)]
    frames = sorted({int(r.frame_idx) for _, r in jobs})
    rimg = {f: _img(ff, by[f].path) for f in frames}
    rparse: dict = {}
    for i in range(0, len(frames), BATCH):
        fs = frames[i:i + BATCH]
        rparse |= dict(zip(fs, models.parser.parse([rimg[f] for f in fs])))
    rows: dict = {"rep": [], "fake": []}
    for i in range(0, len(jobs), BATCH):
        part = jobs[i:i + BATCH]
        imgs = [_img(ff, r.path) for _, r in part]
        for (kind, r), im, pa in zip(part, imgs, models.parser.parse(imgs)):
            f = int(r.frame_idx)
            if kind == "rep":
                m0e = _img(ff, r.mask_path)[:, :, 0] > 127
                if not im.shape[:2] == m0e.shape == rimg[f].shape[:2]:
                    raise ValueError(f"rep, mask và real khác kích thước: {r.path}")
                rows[kind].append(rep_row(r, rimg[f], im, m0e, rparse[f], pa, float(by[f].eye_dist), cfg, thr["tau"]))
                continue
            d, m = fake_row(r, by[f], rimg[f], im, rparse[f], pa, cfg, thr)
            if m is not None:
                rel = Path("e0/masks_fake") / base_split(split) / r.method / tid / f"{f:05d}.png"
                C.save_mask(ff / rel, m)
                d["mask_path"] = rel.as_posix()
            rows[kind].append(d)
    out = _files(cfg, split, tid)
    C._write_parquet(out["rep"], rows["rep"], REP_COLS)
    C._write_parquet(out["fake"], rows["fake"], FAKE_COLS)
    C.write_done(out["done"], st)


# ---------------- tổng hợp ----------------


def all4_f1(y: np.ndarray) -> tuple[float, int]:
    """F1 theo ảnh khi luôn đoán đủ 4 vùng, bỏ qua vùng -1; ảnh không có vùng dương nào bị bỏ. Trả (F1, số ảnh dùng)."""
    pos, known = (y == 1).sum(1), (y >= 0).sum(1)
    use = pos > 0
    return (float((2 * pos[use] / (pos[use] + known[use])).mean()) if use.any() else float("nan")), int(use.sum())


def _old(df: pd.DataFrame) -> np.ndarray:
    return np.array([[p in v.split("+") for p in PARTS] for v in df.regions], dtype=bool).reshape(-1, len(PARTS))


def _pct(a) -> str:
    a = np.asarray(a, float)
    return f"{100 * a.mean():.1f}%" if a.size else "-"


def _by_method(df: pd.DataFrame, cell) -> pd.DataFrame:
    """Bảng method × vùng; cell(khung con, j, tên vùng) -> chuỗi."""
    return pd.DataFrame([{"method": m, **{p: cell(g, j, p) for j, p in enumerate(PARTS)}}
                         for m, g in [("tất cả", df), *df.groupby("method", sort=True)]])


def summarize(split: str, rep: pd.DataFrame, fake: pd.DataFrame, limit) -> str:
    L = [f"# E0: nhãn vùng, split {split}", "",
         f"Ngưỡng: dương >= {POS_MIN}, âm <= {NEG_MAX}, ở giữa = không rõ (-1). "
         + (f"**CHẠY THỬ --limit {limit}, chưa đủ split.**" if limit is not None else ""), ""]

    def table(title, df):
        L.extend([f"## {title}", "", C._md_table(df), ""])

    if len(rep):
        old, new = _old(rep), rep[[f"lab_{p}" for p in PARTS]].to_numpy(int)
        known = (new >= 0).all(1)
        f_old, _ = all4_f1(old.astype(int))
        f_new, n_new = all4_f1(new)
        L += [f"Rep: {len(rep)} ảnh, {rep.tid.nunique()} target. Rõ nhãn cả 4 vùng: {_pct(known)}. "
              f"Trong số đó tập vùng trùng `regions` cũ: {_pct((new[known] == old[known]).all(1))}.", "",
              f"Mốc F1 luôn đoán 4 vùng: nhãn cũ {f_old:.4f}, nhãn mới {f_new:.4f} (trên {n_new} ảnh, bỏ qua vùng -1).", ""]
        table("Rep: vùng CÓ TÊN nhưng thực tế không được dán (cover <= âm)", _by_method(
            rep, lambda g, j, p: _pct(g[f"lab_{p}"][_old(g)[:, j] & (g[f"cover_{p}"].notna().to_numpy())] == 0)))
        table("Rep: vùng KHÔNG CÓ TÊN nhưng bị dán lan sang (cover >= dương)", _by_method(
            rep, lambda g, j, p: _pct(g[f"lab_{p}"][~_old(g)[:, j] & (g[f"cover_{p}"].notna().to_numpy())] == 1)))
        table("Rep: tỉ lệ nhãn không rõ (-1)", _by_method(rep, lambda g, j, p: _pct(g[f"lab_{p}"] == -1)))
        table("Rep: vùng được dán (lab = 1) nhưng thay đổi không thấy được (vis = 0)", _by_method(
            rep, lambda g, j, p: _pct(g[f"vis_{p}"][g[f"lab_{p}"] == 1] == 0)))
        table("Như trên, theo độ đậm r", pd.DataFrame(
            [{"r": f"{r:g}", "n": len(g), **{p: _pct(g[f"vis_{p}"][g[f"lab_{p}"] == 1] == 0) for p in PARTS}}
             for r, g in rep.groupby("r")]))
        table("Độ nhạy: tập vùng trùng nhãn cũ khi chỉ dùng một ngưỡng cover", pd.DataFrame(
            [{"ngưỡng": t, "trùng cả tập": _pct(((rep[[f"cover_{p}" for p in PARTS]].to_numpy() >= t) == old).all(1))}
             for t in (0.05, 0.10, 0.20, 0.30)]))
        L += [f"Kiểm dựng lại mask: m0e nằm trong vùng có tên, trung vị {rep.m0_in_named.median():.3f}, "
              f"p5 {rep.m0_in_named.quantile(.05):.3f}; ảnh có pixel lạ ngoài M (> {RESID_MAX:.0%}): "
              f"{_pct(rep.resid_out > RESID_MAX)}.", ""]
    if len(fake):
        ok = fake[fake.status == "ok"]
        L += [f"Fake gốc: {len(fake)} ảnh, dùng được {len(ok)} ({_pct(fake.status == 'ok')}).", ""]
        table("Fake gốc: số ảnh theo trạng thái", fake.groupby(["method", "status"]).size().unstack(fill_value=0).reset_index())
        if len(ok):
            table("Fake gốc: vùng thay đổi thấy được (vis = 1), trên ảnh rõ nhãn", _by_method(
                ok, lambda g, j, p: _pct(g[f"vis_{p}"][g[f"vis_{p}"] >= 0] == 1)))
            table("Fake gốc: tỉ lệ nhãn không rõ (-1)", _by_method(ok, lambda g, j, p: _pct(g[f"vis_{p}"] == -1)))
    return "\n".join(L).rstrip() + "\n"


def check_rep(rep: pd.DataFrame, split: str) -> None:
    """Mask dựng lại phải giải thích được mọi khác biệt rep-real."""
    bad = rep[rep.resid_out > RESID_MAX]
    if len(rep) and len(bad) / len(rep) > RESID_BAD_MAX:
        raise C.GateError(f"rep {split}: {len(bad)}/{len(rep)} ảnh khác real ở ngoài mask dựng lại (ví dụ {bad.path.iloc[0]})")


# ---------------- chạy ----------------


def aug_name(split: str) -> str:
    return "manifest_aug.parquet" if split == "train" else f"manifest_aug_{split}.parquet"


def load_split(cfg: C.Config, split: str, man_raw: pd.DataFrame, n_frames: int) -> tuple[dict, dict]:
    """({tid: (rep, real, fake)}, SHA các file riêng của split)."""
    ff = ffpp_dir(cfg)
    base = base_split(split)
    if split == "train_fake":  # bản dữ liệu cũ gộp mọi drops vào một file
        drops = "drops_rep.parquet" if (ff / "drops_rep.parquet").exists() else "drops.parquet"
    else:
        drops = f"drops_rep_{split}.parquet"
    names = [aug_name(base)] + ([] if split == "train" else [drops])
    miss = [n for n in names if not (ff / n).exists()]
    if miss:
        raise C.GateError(f"{ff} thiếu {miss}" + ("" if base == "train" else ": chạy ffpp_rep_eval.py trước"))
    sha = {n: C._sha256_file(ff / n) for n in names}
    rep = pd.read_parquet(ff / names[0])
    rep = rep[rep.kind == "rep"]
    if split == "train_fake":
        rep = rep.iloc[:0]
    raw = man_raw[man_raw.split == base]
    real, fake = raw[raw.method == "real"], raw[raw.method != "real"]
    keys = set(zip(real.tid.astype(str), real.frame_idx.astype(int)))
    lone = [k for k in zip(rep.tid.astype(str), rep.frame_idx.astype(int)) if k not in keys]
    if lone:
        raise C.GateError(f"rep {split} không có ảnh real cùng (tid, frame): {lone[:5]}")
    if split == "train":  # fake gốc của train: phần train_fake
        fake = fake.iloc[:0]
    else:
        fake = fake[[k in keys for k in zip(fake.tid.astype(str), fake.frame_idx.astype(int))]]
        dr = pd.read_parquet(ff / names[1])
        dr = dr[(dr.level == "video") & (dr.split == base) & dr.reason.isin(["lag", "misaligned"])]  # lệch pha chỉ đo được trên video
        lag = set(zip(dr.tid.astype(str), dr.method))
        fake = fake[[k not in lag for k in zip(fake.tid.astype(str), fake.method)]]
        pick = [g[g.frame_idx.isin(E.pick_frames(sorted(g.frame_idx), n_frames))] for _, g in fake.groupby(["tid", "method"])]
        fake = pd.concat(pick) if pick else fake
    g_rep, g_fake = (dict(list(d.groupby(d.tid.astype(str)))) for d in (rep, fake))
    g_real = dict(list(real.groupby(real.tid.astype(str))))
    return {t: (g_rep.get(t, rep.iloc[:0]), g_real[t], g_fake.get(t, fake.iloc[:0]))
            for t in sorted(set(g_rep) | set(g_fake))}, sha


def run_split(cfg: C.Config, split: str, models: C.Models, inputs: tuple, data: tuple, *, limit=None, workers=1,
              fresh=False, retry_failed=False, n_frames=E.FRAMES_PER_TID, progress=True, show_warnings=False) -> list:
    _, thr, _, sha = inputs
    groups, sha_split = data
    sel = list(groups)[:limit]
    st = {"stage": STAGE, "split": split, "frames_per_tid": n_frames, "config_sha256": C.fields_sha256(cfg, C.REP_FIELDS),
          "code_sha256": C.code_sha256(*CODE_FILES), "inputs_sha256": {**sha, **sha_split}}
    sd = state_dir(cfg, split)
    C.stage_begin(sd, st, outputs(cfg, split), fresh)
    (sd / "complete.json").unlink(missing_ok=True)
    units = [C.Unit(f"{split}/{t}", run_target, (split, t, *groups[t], cfg, st, thr), clean_target,
                    _files(cfg, split, t)["done"], sd / "errors" / f"{t}.json", st) for t in sel]
    errors = C.run_units(units, workers, models, retry_failed, f"{STAGE} {split}", progress, show_warnings)
    done = [t for t in sel if C.unit_done(_files(cfg, split, t)["done"], st)]
    rep = C._concat_parquets([_files(cfg, split, t)["rep"] for t in done], REP_COLS)
    fake = C._concat_parquets([_files(cfg, split, t)["fake"] for t in done], FAKE_COLS)
    check_rep(rep, split)
    d = e0_dir(cfg)
    if split != "train_fake":
        C._write_parquet(d / f"labels_rep_{split}.parquet", rep, REP_COLS)
    if split != "train":
        C._write_parquet(d / f"labels_fake_{base_split(split)}.parquet", fake, FAKE_COLS)
    text = summarize(split, rep, fake, limit)
    C._write_text(d / f"summary_{split}.md", text)
    C.stage_finish(sd, {"errors": sorted(errors), "limit": limit, "n_rep": len(rep), "n_fake": len(fake),
                        "pos_min": POS_MIN, "neg_max": NEG_MAX, **C.provenance()})
    print(text)
    return errors


def run(cfg: C.Config, models: C.Models, *, splits=SPLITS, workers=1, n_frames=E.FRAMES_PER_TID, **kw) -> list:
    inputs = E.load_inputs(cfg)
    data = {s: load_split(cfg, s, inputs[0], n_frames) for s in splits}  # thiếu file ở split nào cũng dừng trước khi ghi
    models.preflight(workers)
    errors: list = []
    for s in splits:
        errors += run_split(cfg, s, models, inputs, data[s], workers=workers, n_frames=n_frames, **kw)
    return errors


def main(argv=None, *, parser=None) -> int:
    ap = C.common_args("E0: nhãn vùng từ pixel bị thay (chỉ thêm file trong ffpp/e0).")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    ap.add_argument("--frames-per-tid", type=int, default=E.FRAMES_PER_TID,
                    help="số frame fake gốc cách đều mỗi (target, method), 0 = mọi frame; rep luôn lấy đủ")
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
