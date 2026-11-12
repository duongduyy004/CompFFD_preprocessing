# CompSynth-FF preprocessing (`compsynth_ff`)

Ghép **artifact thật** của frame fake FF++ (DF, F2F, FS, NT, FSh) vào frame real cùng chỉ số, để **tăng cường dữ liệu** khi train detector. Ảnh tăng cường được **lưu sẵn ra đĩa, chỉ sinh từ video train**, gồm hai loại:

- `rep` (nhãn fake): `M ⊙ F_m + (1−M) ⊙ R_f`.
- `seam` (nhãn real): `M′ ⊙ R_{f±d} + (1−M′) ⊙ R_f`, với `R_{f±d}` là frame real lân cận cùng video (d ∈ ±5…±10), căn bằng ma trận của frame f.

Mask: bốc k vùng trong {eyes, nose, mouth, skin} (k = 1–3, hoặc cả mặt), giao với D_m (pixel fake thật sự khác real, ΔE > τ), erode, blur hai tầng kiểu SBI, dán alpha độ đậm r. Mỗi frame train có K = 4 biến thể; mỗi ảnh nén JPEG đúng một lần.

Đầu ra:
- `targets/`, `select/` (trung gian; bản chốt gọi chung là `work/`): crop đã căn, parse, ΔE, ma trận căn, `cells.parquet` (τ chỉnh trên val).
- `ffpp_raw/{train,val,test}`: frame real và fake, mỗi video căn độc lập.
- `ffpp_aug/train/{rep,seam,masks}`: ảnh tăng cường.
- `qc/`: báo cáo QC (chỉ đọc dữ liệu train).

Chọn checkpoint chỉ trên `ffpp_raw/val`; đánh giá trên `ffpp_raw/test` và Celeb-DF v2. Không còn ảnh val/test render và không còn ghép online.

**Bản chốt:** `../chot_preprocessing_2026-11-11.md` (T1–T7, bố cục đầu ra). Spec code: `../spec_code_augmentation_can_bang_duong_noi_2026-11-11.md` (rep + seam), `../spec_code_augmentation_ghep_artifact_2026-11-11.md` (bộ bốc mask). Khi các spec khác bản chốt thì theo bản chốt. Các file 09/11 (`../_archive/docs/spec_code_preprocessing_compsynth_ff_2026-11-09.md`, `../_archive/docs/pipeline_preprocessing_compsynth_ff_2026-11-09.md`) chỉ còn giá trị lịch sử.

**Trạng thái:**
- Đã chạy trên FF++: `smoke` (10/11), `extract` (83/999 video bị loại cả video, trong đó 14/140 video test), `select` (τ = 7.0; xem `report.md`).
- Chưa chạy thử trên FF++: `realign`, `export-raw`, `build-aug`, `qc`. Mới có test logic trên dữ liệu giả lập (MINH HỌA).
- Còn mở: chọn `min_mask_frac` trong {0.5%, 0.75%, 1%} trên val; thứ tự nhãn BiSeNet chưa kiểm chứng; 1 video real lỗi khi extract, chưa kiểm `error.json`.

## Cài đặt (máy chạy: Windows, CUDA)

1. Cài torch + torchvision bản CUDA theo hướng dẫn ở pytorch.org (chọn đúng phiên bản CUDA của driver).
2. `pip install -e .[gpu,dev]` trong thư mục này (cài thêm facexlib; weight RetinaFace/BiSeNet tự tải lần đầu).
3. Cài **ffmpeg có libx264** và thêm vào PATH (`ffmpeg -version` phải chạy được).
4. Sao `config.example.yaml` → `config.yaml`, sửa `data_root`, `out_root`, `splits_dir`.

Dữ liệu cần có: `data_root/{original, Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter}/*.mp4`. Tên fake là `target_source.mp4`. `DeepFakeDetection/` bị bỏ qua. **Không cần** ground-truth mask của FF++.

## Kiểm tra trước

```bash
pytest -v                                   # logic, dữ liệu giả lập
set FFPP_ROOT=F:/DeepFakeData/FaceForensics++_C23
pytest -v --run-gpu                         # thêm test model thật (RetinaFace, BiSeNet)
python -m compsynth_ff.cli smoke --config config.yaml --n-targets 3
```

Xem `out_root/smoke/overlays/*.png` (vùng tô màu + bản đồ ΔE từng method). Cần kiểm:
- template căn có giữ đủ trán, viền mặt và một phần nền không;
- **thứ tự nhãn BiSeNet** có đúng không (mắt, mũi, môi tô đúng chỗ). Thứ tự nhãn trong `parsing.py` **chưa kiểm chứng**;
- mũi có thường xuyên bị đánh dấu mất vùng không (ngưỡng nose ≥ 1% crop).

## Chạy toàn bộ

```bash
python -m compsynth_ff.cli extract    --config config.yaml --workers 2   # work/targets: crop căn chung, parse, ΔE
python -m compsynth_ff.cli select     --config config.yaml               # lệch hàng, τ (val), cells.parquet
#   lần đầu với cells.parquet cũ (10/11) và config.yaml chưa đổi tham số đo: select --adopt-legacy
python -m compsynth_ff.cli realign    --config config.yaml               # ma trận căn frame real (train), GPU
python -m compsynth_ff.cli export-raw --config config.yaml               # ffpp_raw/{train,val,test}, GPU
python -m compsynth_ff.cli build-aug  --config config.yaml               # ffpp_aug/train: rep + seam, K=4
python -m compsynth_ff.cli qc         --config config.yaml               # Q1, Q4, Q4b, Q7, Q8, Q9 → out_root/qc/report.md
```

Bố cục đầu ra (spec `spec_code_augmentation_can_bang_duong_noi_2026-11-11.md`):

```
out_root/ffpp_raw/<split>/{real, DF, F2F, FS, NT, FSh}/<video>/<frame>.png  + manifest.parquet
out_root/ffpp_aug/train/{rep, seam, masks}/…                               + manifest.parquet
out_root/targets/, out_root/select/                                         (trung gian)
```

Tùy chọn: `--force` (tính lại bước đó), `--skip-failed`, `--cpu`, `--no-progress`.
Chọn `min_mask_frac` trên val: `python scripts/diagnose_select.py --config config.yaml --min-mask-frac 0.005`, rồi `build-aug --force`.

## Tiêu chí (đặt trước, spec §6)

- **Q4 / Q4b**: probe DCT/FFT toàn ảnh, real vs `rep` / real vs `seam` (tid train 80/20); đạt khi cận trên CI ≤ 0.60.
- **Q7**: điền cột `ok` (1 hợp lý / 0 vô nghĩa) cho 100 `rep` + 100 `seam` trong `qc/manual_check.csv`; ≤ 5% vô nghĩa.
- **Q9**: tỉ lệ skip của `rep` (mỗi method) và `seam` (tổng) ≤ 20%; lý do skip ở `qc/q9_skips.md`.

## Dùng trong train

```python
from compsynth_ff.config import load_config
from compsynth_ff.dataset import AugCore, FFppRawCore
cfg = load_config("config.yaml")
raw = FFppRawCore(cfg, "train")      # items = [(tid, frame_idx, method)], method ∈ {real, DF, F2F, FS, NT, FSh}
aug = AugCore(cfg)                    # aug.rep(tid, f), aug.seam(tid, f) → danh sách ảnh JPEG đã tạo
```

Guard chống leakage nằm ở `guards.py`: `ffpp_aug` chỉ từ video train; chọn checkpoint chỉ trên `ffpp_raw/val`.
