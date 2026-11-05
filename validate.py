"""P4 — Kiểm tra. Mẫu không đạt thì LOẠI, không sửa tay.

Gồm: schema, ảnh–nhãn, artifact có thật (PSNR trong mask), khớp giữa các tầng (L4/L5/L6 parse ngược),
vệ sinh split (identity rời nhau, quét leakage text), trùng lặp, và xuất ảnh overlay cho kiểm tra người.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

import config as C
from companno import ARTIFACT_SYN, REGION_SYN, manipulated, mentions_cell, qa_mentions_cell, verify
from storage import load_png

L1_VALUES = {"pristine", "ignore", *C.ALL_TYPES}


def psnr_in_mask(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("inf")
    d = (a.astype(np.float64) - b.astype(np.float64))[mask]
    mse = float((d ** 2).mean())
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def check_row(row: dict, fake_img=None, real_img=None, mask_bin=None, size: int = C.IMG_SIZE) -> list[str]:
    """Trả về danh sách lỗi (rỗng = đạt). Ảnh/mask truyền vào nếu có để kiểm tra PSNR."""
    err = []
    # schema
    for k in ("id", "source", "L0", "L1", "L2", "L3", "split_tag"):
        if k not in row or row[k] is None and k != "L3":
            err.append(f"schema:missing_{k}")
    if err:
        return err
    if set(row["L1"]) != set(C.REGIONS):
        err.append("schema:L1_regions")
    if not set(row["L1"].values()) <= L1_VALUES:
        err.append("schema:L1_values")
    fake = row["L0"] == "fake"
    # ảnh–nhãn
    if fake:
        rec = row["recipe"]
        if row["L1"].get(rec["region"]) != rec["artifact"]:
            err.append("label:target_not_labeled")               # o_r của vùng đích < 0.3
        if row["L3"]["o_r"][rec["region"]] < C.O_R_POS:
            err.append("label:o_r_target")
        if row["split_tag"]["pair"] != C.cell_name(rec["region"], rec["artifact"]):
            err.append("label:pair_mismatch")
        if not row["L2"]["mask"] or row["L2"]["bbox_all"] is None:
            err.append("label:empty_mask")
        for r, bb in row["L2"]["bbox"].items():
            if bb is None or not (0 <= bb[0] < bb[2] <= size and 0 <= bb[1] < bb[3] <= size):
                err.append(f"label:bbox_{r}")
    else:
        if row["recipe"] is not None or any(v != "pristine" for v in row["L1"].values()):
            err.append("label:real_not_pristine")
        if row["L2"]["mask"]:
            err.append("label:real_has_mask")
    # artifact có thật (không áp cho A0: theo thiết kế gần như không đổi nội dung)
    if fake and fake_img is not None and real_img is not None and mask_bin is not None \
            and row["recipe"]["artifact"] != C.CONTROL:
        p = psnr_in_mask(fake_img, real_img, mask_bin)
        if p >= C.PSNR_MAX_IN_MASK:
            err.append(f"artifact:psnr={p:.1f}")
    # giữa các tầng
    if row.get("L4"):
        ok, why = verify(row["L4"], row["L0"], row["L1"], row["L3"])
        if not ok:
            err.append(f"text:L4_{why}")
    for t in row.get("L5") or []:
        ok, why = verify(t, row["L0"], row["L1"], row["L3"])
        if not ok:
            err.append(f"text:L5_{why}")
    man = {r for r, _ in manipulated(row["L1"])}
    for q in row.get("L6") or []:
        if q["type"] == "neg":
            r = next((r for r in C.REGIONS if mentions_region(q["q"], r)), None)
            if r is None or r in man or q["a"] != "No.":
                err.append("text:L6_neg")
        if q["type"] == "pos" and q["a"] != "Yes.":
            err.append("text:L6_pos")
    return err


def mentions_region(text: str, region: str) -> bool:
    from companno import _norm, _terms
    return region in _terms(_norm(text))[0]


def _syn_re(phrases) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(re.escape(x) for x in sorted(phrases, key=len, reverse=True)) + r")\b")


# Quét QA bằng regex dựng thẳng từ từ điển đồng nghĩa (không qua _norm/_terms của companno), để kiểm
# qa_mentions_cell bằng một cài đặt khác. Tiêu chí giống bộ lọc: QA nhắc cả vùng lẫn loại của một ô unseen.
_REGION_RE = {r: _syn_re(v) for r, v in REGION_SYN.items()}
_ART_RE = {a: _syn_re(v) for a, v in ARTIFACT_SYN.items()}


def _qa_hits_cell(qa: dict, region: str, artifact: str) -> bool:
    t = f"{qa['q']} {qa['a']}".lower()
    return bool(_REGION_RE[region].search(t)) and bool(_ART_RE[artifact].search(t))


def _touched_from_or(row: dict, thr: float = C.O_R_NEG) -> set[tuple[str, str]]:
    """Ô mà artifact chạm tới, tính từ số đo o_r trong L3 (không đọc nhãn L1 như CompSplit.train_ok)."""
    art = (row.get("recipe") or {}).get("artifact")
    if art not in C.ARTIFACTS:
        return set()
    return {(r, art) for r, o in (row.get("L3") or {}).get("o_r", {}).items() if o >= thr}


def check_split_hygiene(rows_by_subset: dict[str, list[dict]], splits) -> dict:
    """Identity rời nhau giữa train/val/test; với từng split, dữ liệu được phép dùng để train/chọn
    hyperparameter (train_pool, val phần seen) không chạm ô unseen — ở NHÃN lẫn ở TEXT.

    Mỗi kiểm tra đi đường khác với bộ lọc nó kiểm:
      - nhãn: bộ lọc (CompSplit.train_ok) đọc L1 gồm cả vùng 'ignore'; ở đây tính lại từ số đo o_r trong L3
        (o_r ≥ O_R_NEG) với loại của recipe;
      - text L4/L5: parse ngược bằng verifier (parse_text); bộ lọc dùng mentions_cell;
      - QA L6: regex dựng thẳng từ từ điển đồng nghĩa; bộ lọc dùng qa_mentions_cell.
    Thêm *_after_filter chạy lại đúng hàm của bộ lọc (bắt lỗi ở phần ghép lọc, không bắt lỗi của chính hàm).
    """
    from companno import parse_text, train_text_for_split
    ids = {s: {r["source"]["identity"] for r in rows} for s, rows in rows_by_subset.items()}
    subs = list(ids)
    overlap = {f"{a}&{b}": sorted(ids[a] & ids[b])[:10] for i, a in enumerate(subs) for b in subs[i + 1:]
               if ids[a] & ids[b]}
    checked = {s: len(rows_by_subset.get(s, [])) for s in ("train_pool", "val")}
    label_leaks, label_spill, text_leaks, parse_leaks, qa_leaks = (defaultdict(int) for _ in range(5))
    examples = []

    def ex(**kw):
        if len(examples) < 10:
            examples.append(kw)

    for sp in splits:
        unseen = sp.unseen_cells()
        unseen_set = set(unseen)
        for sub in ("train_pool", "val"):
            for row in rows_by_subset.get(sub, []):
                pair = row["split_tag"]["pair"]
                if pair is not None and sp.status(pair) != "seen":
                    continue                      # ô đích unseen/A0: không dùng để train/chọn ở split này
                admitted = sp.train_ok(row["L1"], pair)
                hit = sorted(_touched_from_or(row) & unseen_set)
                if hit:
                    label_spill[f"{sp.name}/{sub}"] += 1        # artifact chạm ô unseen: bộ lọc phải bỏ
                    if admitted:
                        label_leaks[f"{sp.name}/{sub}"] += 1    # phải luôn = 0
                        ex(split=sp.name, id=row["id"], unseen_touched=hit)
                if sub != "train_pool" or not admitted:
                    continue
                ann = {"L4": row.get("L4") or "", "L5": row.get("L5") or [], "L6": row.get("L6") or []}
                kept = train_text_for_split(ann, pair, sp, row["L1"])
                if kept is None:
                    continue
                texts = ([kept["L4"]] if kept["L4"] else []) + kept["L5"]
                if (any(mentions_cell(t, r, a) for t in texts for r, a in unseen)
                        or any(qa_mentions_cell(q, r, a) for q in kept["L6"] for r, a in unseen)):
                    text_leaks[sp.name] += 1
                bad = sorted({p for t in texts for p in parse_text(t).pairs} & unseen_set)
                if bad:
                    parse_leaks[sp.name] += 1
                    ex(split=sp.name, id=row["id"], unseen_in_text=bad)
                bad_qa = sorted({(r, a) for q in kept["L6"] for r, a in unseen if _qa_hits_cell(q, r, a)})
                if bad_qa:
                    qa_leaks[sp.name] += 1
                    ex(split=sp.name, id=row["id"], unseen_in_qa=bad_qa)
    return {"n_splits": len(splits), "checked_rows": checked, "identity_overlap": overlap,
            "label_leaks_after_filter": dict(label_leaks), "label_spill_dropped": dict(label_spill),
            "text_leaks_after_filter": dict(text_leaks), "text_parse_leaks": dict(parse_leaks),
            "qa_regex_leaks": dict(qa_leaks), "examples": examples}


def hygiene_ok(h: dict) -> bool:
    return not (h["identity_overlap"] or h["label_leaks_after_filter"] or h["text_leaks_after_filter"]
                or h["text_parse_leaks"] or h["qa_regex_leaks"])


def check_duplicates(rows: list[dict], max_frames_per_video: int = 32) -> dict:
    img = Counter(r.get("image_sha") for r in rows if r.get("image_sha"))
    txt = Counter(r["L4"] for r in rows if r.get("L4") and r["L0"] == "fake")
    frames = defaultdict(set)
    for r in rows:
        frames[r["source"]["video"]].add(r["source"]["frame"])
    return {"dup_images": sum(c - 1 for c in img.values() if c > 1),
            "dup_L4_max": max(txt.values(), default=0),
            "videos_over_limit": sorted(v for v, f in frames.items() if len(f) > max_frames_per_video)}


def human_check_overlays(rows: list[dict], root: Path, out_dir: Path, n: int = C.HUMAN_CHECK_N, seed: int = 0):
    """Vẽ contour mask + nhãn lên BẢN SAO ảnh để người kiểm tra (chỉ mẫu có lưu pixel)."""
    rows = [r for r in rows if r.get("image")]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(rows), size=min(n, len(rows)), replace=False) if rows else []
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in pick:
        r = rows[int(i)]
        img = cv2.cvtColor(load_png(root / r["image"]), cv2.COLOR_RGB2BGR).copy()
        if r["L2"]["mask"]:
            m = load_png(root / r["L2"]["mask"])
            cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, (0, 255, 0), 1)
        lab = " ".join(f"{k[:2]}:{v}" for k, v in r["L1"].items() if v != "pristine") or "real"
        cv2.putText(img, lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        if r.get("L4"):
            cv2.putText(img, r["L4"][:60], (4, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{r['id']}.png"), img)
    return len(pick)


def summarize(errors: dict[str, list[str]]) -> dict:
    n = len(errors)
    bad = {k: v for k, v in errors.items() if v}
    reasons = Counter(e.split("=")[0] for v in bad.values() for e in v)
    return {"n": n, "rejected": len(bad), "reject_rate": round(len(bad) / max(n, 1), 4),
            "reasons": dict(reasons.most_common())}


def dump(report: dict, path: Path):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
