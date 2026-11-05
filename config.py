"""Hằng số và tham số của pipeline preprocessing CompFFD (P1–P6).

Nguồn: compositional_generalization_proposal.md (bản 28/10, sửa 02/11) Mục 2, và bản đầy đủ
compositional_generalization_proposal.before_rewrite_2026-10-28.md Mục 3.2–3.4.

Các khoảng cường độ trong STRENGTH_RANGE là GIÁ TRỊ KHỞI ĐIỂM, CHƯA HIỆU CHỈNH. Cần hiệu chỉnh ở pilot
để detector tham chiếu ResNet-50 đạt AUC 0.80–0.90 trên từng loại (ràng buộc 3, Mục 2.3).
"""
from __future__ import annotations

COMPSYNTH_VERSION = "1.1-dev"     # 1.1: bảo vệ cả skin, mask SD của A6 = vùng M > 0, A5 không warp lật, A1 alpha trong I'

# ---------------------------------------------------------------- lưới tổ hợp
REGIONS = ["eyes", "nose", "mouth", "skin", "boundary"]          # thứ tự cố định: chỉ số 1..5 trong region_map
ARTIFACTS = ["A1", "A2", "A3", "A4", "A5", "A6"]                  # 6 loại tham gia chia split
CONTROL = "A0"                                                    # cột đối chứng, không tham gia split
ALL_TYPES = [CONTROL] + ARTIFACTS
CELLS = [(r, a) for r in REGIONS for a in ARTIFACTS]              # 30 ô
CONTROL_CELLS = [(r, CONTROL) for r in REGIONS]                   # 5 ô A0
CELL_SEP = "×"                                                    # trùng với compffd_splits/*.json


def cell_name(region: str, artifact: str) -> str:
    return f"{region}{CELL_SEP}{artifact}"


def parse_cell(name: str) -> tuple[str, str]:
    r, a = name.split(CELL_SEP)
    return r, a


# ---------------------------------------------------------------- P1
IMG_SIZE = 336                    # đầu vào CLIP ViT-L/14-336
PATCH_GRID = 24                   # 336 / 14
BBOX_EXPAND = 1.3
# Template 5 điểm ArcFace (112×112): mắt phải, mắt trái, mũi, khóe miệng phải, khóe miệng trái.
ARCFACE_112 = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
               [41.5493, 92.3655], [70.7299, 92.2041]]
# Thu nhỏ template 1/1.3 quanh tâm để giữ cả trán, cằm và dải boundary trong khung 336.
ALIGN_SCALE = IMG_SIZE / 112.0 / BBOX_EXPAND
FRAMES_PER_VIDEO = {"train": 32, "val": 8, "test": 32}

# BiSeNet (zllrunning/face-parsing.PyTorch, 19 lớp CelebAMask-HQ). Chỉ số lớp theo repo đó;
# CHƯA KIỂM CHỨNG với checkpoint cụ thể sẽ dùng — kiểm lại bằng ảnh mẫu trước khi chạy P1.
PARSING_CLASSES = {
    "background": 0, "skin": 1, "l_brow": 2, "r_brow": 3, "l_eye": 4, "r_eye": 5, "eye_g": 6,
    "l_ear": 7, "r_ear": 8, "ear_r": 9, "nose": 10, "mouth": 11, "u_lip": 12, "l_lip": 13,
    "neck": 14, "neck_l": 15, "cloth": 16, "hair": 17, "hat": 18,
}
REGION_FROM_PARSING = {
    "eyes": ["l_eye", "r_eye", "l_brow", "r_brow"],
    "nose": ["nose"],
    "mouth": ["u_lip", "l_lip", "mouth"],
    "skin": ["skin"],
}
# Pixel thuộc nhiều vùng: gán theo thứ tự ưu tiên này (vùng không chồng lấp).
REGION_PRIORITY = ["eyes", "mouth", "nose", "boundary", "skin"]
BOUNDARY_WIDTH = (6, 12)          # px, bề rộng dải quanh bao lồi landmark viền mặt

# Landmark 81 điểm (dlib shape_predictor_81_face_landmarks, như SBI): 0–16 hàm, 17–26 lông mày,
# 27–35 mũi, 36–47 mắt, 48–67 miệng, 68–80 trán.
LMK_REGION = {
    "eyes": list(range(17, 27)) + list(range(36, 48)),
    "nose": list(range(27, 36)),
    "mouth": list(range(48, 68)),
    "boundary": list(range(0, 17)) + list(range(68, 81)),
    "skin": [],                   # dùng điểm ảo ở má/trán (artifacts.virtual_skin_points)
}

# QC. Ngưỡng diện tích (tỉ lệ ảnh 336²) là giá trị khởi điểm, chỉnh ở pilot P0 bằng EDA.
QC_MIN_AREA = {"eyes": 0.008, "nose": 0.010, "mouth": 0.008, "skin": 0.10, "boundary": 0.02}
QC_MAX_YAW_DEG = 60.0

# ---------------------------------------------------------------- P2
MASK_MORPH_K = (0, 5)             # dilate/erode ngẫu nhiên k ∈ [0, 5]
SIGMA_M = (1.0, 15.0)             # σ_m ~ U(1, 15), CÙNG phân phối cho mọi loại (ràng buộc 1)
SIGMA_MAX_PER_THICKNESS = 0.5     # σ thực dùng = min(σ_m, 0.5 × độ dày vùng); chỉ phụ thuộc vùng
# Vùng được bảo vệ khi render ô (r, a): M ← M ⊙ (1 − blur(∪ vùng bảo vệ ≠ r)). Không có bước này thì mask
# skin sau dilate + blur phủ kín mắt/mũi/miệng/boundary và ô skin×A_k thành sửa toàn mặt (thấy ở demo).
# skin CŨNG được bảo vệ (từ v1.1): trước đó mask của eyes/nose/mouth/boundary tràn sang skin ở 53–70% mẫu
# (đo trên mặt tổng hợp, MINH HỌA) → artifact cùng loại hiện trên skin, có thể là ô unseen của split.
# Mọi vùng ≠ r đều được bảo vệ, nên M chỉ ra ngoài vùng đích ở phần nền (ngoài 5 vùng). Chỉ phụ thuộc vùng.
PROTECT_REGIONS = ["eyes", "nose", "mouth", "skin", "boundary"]
PROTECT_SIGMA = 1.0
# Ngưỡng "M > 0" khi lấy vùng hỗ trợ của mask (A6 inpaint đúng vùng này). M ≤ 0.5/255 → mọi pixel đổi < 0.5
# mức xám, làm tròn về giá trị gốc, nên phần ngoài vùng này giữ nguyên ảnh real.
SUPPORT_EPS = 0.5 / 255
O_R_POS = 0.30                    # o_r ≥ 0.30 → nhãn A_k
O_R_NEG = 0.05                    # o_r < 0.05 → pristine; giữa hai ngưỡng → ignore
L2_BIN_THR = 0.10                 # mask nhị phân L2 = 1[M > 0.1]

# Cường độ chuẩn hóa s ∈ [0, 1] cho từng loại; ánh xạ sang tham số gốc trong artifacts.py.
# CHƯA HIỆU CHỈNH: mặc định toàn khoảng.
STRENGTH_RANGE = {a: (0.0, 1.0) for a in ALL_TYPES}
STRENGTH_CALIBRATED = False
STRENGTH_BINS = ["subtle", "moderate", "obvious"]   # tertile của STRENGTH_RANGE theo loại

# ---------------------------------------------------------------- P4
PSNR_MAX_IN_MASK = 45.0           # dB; fake phải khác ảnh gốc trong mask (không áp cho A0)
HUMAN_CHECK_N = 200

# ---------------------------------------------------------------- P6
FLIP_P = 0.5
CROP_MAX = 0.10
CROP_MIN_KEEP_M = 0.50            # crop làm mất > 50% diện tích M → bốc lại
JPEG_P, JPEG_Q = 0.8, (70, 100)
RESCALE_P, RESCALE_F = 0.3, (0.75, 1.0)
IGNORE_INDEX = -100
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
