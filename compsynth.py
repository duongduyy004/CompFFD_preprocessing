"""P2 — CompSynth: recipe → ảnh fake + annotation cấu trúc L0–L3 trong CÙNG một lời gọi.

Quy trình cho một mẫu fake (Mục 3.3 bản đầy đủ):
    1. I' ← Artifact_a(I, M_r, s)
    2. M  ← vùng đích (A5: hợp vùng trước/sau warp) → dilate/erode k ∈ [0,5] → blur σ_m ~ U(1,15)
       (σ_m CÙNG phân phối cho mọi loại, kể cả A0, để độ sắc seam không lộ loại artifact)
    3. I_fake ← M ⊙ I' + (1 − M) ⊙ I
    4. L1 từ o_r = |1[M>0.1] ∩ M_r| / |M_r| (A5: M_r lấy SAU warp), L2 = 1[M>0.1] + bbox, L3 = s, params

Cùng recipe + cùng phiên bản code → cùng ảnh (mọi ngẫu nhiên lấy từ seed của recipe), nên tập train
chỉ cần lưu recipe.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

import config as C
from artifacts import ARTIFACT_FNS, RegionCtx
from p1_face import FaceRecord, region_masks


# ---------------------------------------------------------------- recipe
@dataclass
class Recipe:
    src: str                       # frame_id trong face_db
    region: str
    artifact: str                  # A0..A6
    strength: float                # s chuẩn hóa ∈ STRENGTH_RANGE[artifact]
    seed: int
    compsynth_version: str = C.COMPSYNTH_VERSION

    @property
    def pair(self) -> str:
        return C.cell_name(self.region, self.artifact)

    @property
    def id(self) -> str:
        return f"{self.src}__{self.region}_{self.artifact}"

    def to_dict(self) -> dict:
        return asdict(self)


def stable_seed(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def sample_strength(artifact: str, rng: np.random.Generator) -> float:
    lo, hi = C.STRENGTH_RANGE[artifact]
    return float(rng.uniform(lo, hi))


def strength_bin(artifact: str, s: float) -> str:
    lo, hi = C.STRENGTH_RANGE[artifact]
    t = (s - lo) / max(hi - lo, 1e-9)
    return C.STRENGTH_BINS[min(int(t * 3), 2)]


def fixed_recipe(src: str, region: str, artifact: str, subset: str, base_seed: int = 20261104) -> Recipe:
    """Recipe cố định cho val/test: seed và cường độ suy ra từ (base_seed, subset, src, ô)."""
    seed = stable_seed(base_seed, subset, src, region, artifact)
    s = sample_strength(artifact, np.random.default_rng([seed, 0]))
    return Recipe(src, region, artifact, round(s, 6), seed)


def random_recipe(src: str, region: str, artifact: str, rng: np.random.Generator) -> Recipe:
    """Recipe mới cho train online (seed lấy từ rng của worker; không trùng không gian seed val/test
    vì frame train khác frame val/test)."""
    seed = int(rng.integers(0, 2**31 - 1))
    s = sample_strength(artifact, np.random.default_rng([seed, 0]))
    return Recipe(src, region, artifact, round(s, 6), seed)


# ---------------------------------------------------------------- mask mềm
def soft_mask(target: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    k = int(rng.integers(C.MASK_MORPH_K[0], C.MASK_MORPH_K[1] + 1))
    op = str(rng.choice(["dilate", "erode"])) if k > 0 else "none"
    sigma = float(rng.uniform(*C.SIGMA_M))
    m = target.astype(np.uint8)
    if k > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        m2 = cv2.dilate(m, ker) if op == "dilate" else cv2.erode(m, ker)
        if m2.any():                               # erode xóa sạch vùng nhỏ → giữ nguyên
            m = m2
        else:
            op = "none"
    # σ_m bốc từ CÙNG một phân phối cho mọi loại; sau đó chặn trên theo độ dày vùng (chỉ phụ thuộc vùng,
    # không phụ thuộc loại). Không chặn thì vùng mỏng (boundary 6–12 px) + σ = 15 + chuẩn hóa theo max
    # làm mask loang ra gần cả mặt.
    thick = 2.0 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max())
    sigma_eff = max(1.0, min(sigma, C.SIGMA_MAX_PER_THICKNESS * thick))
    M = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma_eff)
    if M.max() > 0:
        M /= M.max()                               # vùng nhỏ vẫn đạt đỉnh 1 (như SBI)
    return M, {"morph": op, "morph_k": k, "sigma_m": round(sigma, 4), "sigma_eff": round(sigma_eff, 4),
               "thickness": round(thick, 2)}


def protect(M: np.ndarray, region_map: np.ndarray, region: str) -> np.ndarray:
    """Chặn M tràn vào các vùng bảo vệ khác vùng đích (config.PROTECT_REGIONS)."""
    ids = [C.REGIONS.index(q) + 1 for q in C.PROTECT_REGIONS if q != region]
    if not ids:
        return M
    P = np.isin(region_map, ids).astype(np.float32)
    P = np.clip(cv2.GaussianBlur(P, (0, 0), C.PROTECT_SIGMA) * 2.0, 0, 1)   # = 1 trong vùng, mềm ở biên
    return M * (1.0 - P)


# ---------------------------------------------------------------- nhãn
def bbox_of(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def structural_labels(M: np.ndarray, region_map: np.ndarray, artifact: str | None) -> dict:
    """L1 (nhãn từng vùng + o_r), L2 (mask nhị phân, bbox). artifact=None → ảnh real."""
    Mb = M > C.L2_BIN_THR
    L1, o_r, bbox = {}, {}, {}
    for r, Mr in region_masks(region_map).items():
        n = int(Mr.sum())
        o = float((Mb & Mr).sum()) / n if n else 0.0
        o_r[r] = round(o, 4)
        if artifact is None or o < C.O_R_NEG:
            L1[r] = "pristine"
        elif o >= C.O_R_POS:
            L1[r] = artifact
            bbox[r] = bbox_of(Mb & Mr)
        else:
            L1[r] = "ignore"
    return {"L1": L1, "o_r": o_r, "mask_bin": Mb, "bbox": bbox, "bbox_all": bbox_of(Mb)}


@dataclass
class Sample:
    id: str
    image: np.ndarray              # uint8 H×W×3 RGB
    M: np.ndarray                  # float32 H×W, mask mềm dùng để ghép (cũng là mask tính nhãn); real: 0
    region_map: np.ndarray         # uint8 H×W (A5: sau warp)
    recipe: dict | None
    L0: str
    L1: dict
    L2: dict                       # {"mask_bin": bool H×W, "bbox": {...}, "bbox_all": [...]}
    L3: dict
    meta: dict = field(default_factory=dict)

    @property
    def pair(self) -> str | None:
        return None if self.recipe is None else C.cell_name(self.recipe["region"], self.recipe["artifact"])


def render(face: FaceRecord, recipe: Recipe) -> Sample:
    assert recipe.src == face.frame_id, (recipe.src, face.frame_id)
    assert recipe.region in C.REGIONS and recipe.artifact in C.ALL_TYPES
    img = face.image
    target = face.region_map == C.REGIONS.index(recipe.region) + 1
    if not target.any():
        raise ValueError(f"{face.frame_id}: vùng {recipe.region} rỗng")
    # M dựng trước artifact (rng riêng [seed, 2]) để A6 biết vùng cần inpaint. A5 đổi hình vùng nên dựng M sau.
    pre = None
    if recipe.artifact != "A5":
        pre = soft_mask(target, np.random.default_rng([recipe.seed, 2]))
        pre = (protect(pre[0], face.region_map, recipe.region), pre[1])
    ctx = RegionCtx(recipe.region, target, face.region_map, face.landmarks,
                    support=None if pre is None else pre[0] > C.SUPPORT_EPS)
    out = ARTIFACT_FNS[recipe.artifact](img, ctx, recipe.strength, np.random.default_rng([recipe.seed, 1]))
    rmap = out.region_map if out.region_map is not None else face.region_map
    if pre is None:
        tgt = out.target_mask if out.target_mask is not None else target
        M, mparams = soft_mask(tgt, np.random.default_rng([recipe.seed, 2]))
        M = protect(M, rmap, recipe.region)
    else:
        M, mparams = pre
    Me = M[..., None]
    fake = np.clip(np.rint(Me * out.image + (1.0 - Me) * img.astype(np.float32)), 0, 255).astype(np.uint8)
    lab = structural_labels(M, rmap, recipe.artifact)
    L3 = {"artifact": recipe.artifact, "strength": recipe.strength,
          "strength_bin": strength_bin(recipe.artifact, recipe.strength),
          "params": out.params, "mask": mparams, "o_r": lab["o_r"],
          "calibrated": C.STRENGTH_CALIBRATED}
    return Sample(recipe.id, fake, M, rmap, recipe.to_dict(), "fake", lab["L1"],
                  {"mask_bin": lab["mask_bin"], "bbox": lab["bbox"], "bbox_all": lab["bbox_all"]},
                  L3, {**face.meta, "frame_id": face.frame_id})


def real_sample(face: FaceRecord) -> Sample:
    M = np.zeros(face.region_map.shape, np.float32)
    lab = structural_labels(M, face.region_map, None)
    return Sample(f"{face.frame_id}__real", face.image.copy(), M, face.region_map, None, "real", lab["L1"],
                  {"mask_bin": lab["mask_bin"], "bbox": {}, "bbox_all": None}, {},
                  {**face.meta, "frame_id": face.frame_id})


def target_ok(sample: Sample) -> bool:
    """Vùng đích phải mang đúng nhãn artifact (o_r ≥ 0.3). Train online: sai thì bốc lại recipe."""
    return sample.recipe is not None and sample.L1[sample.recipe["region"]] == sample.recipe["artifact"]
