# CompSynth-FF preprocessing (`compsynth_ff`)

Ghép **artifact thật** của frame fake FF++ (DF, F2F, FS, NT, FSh) vào frame real cùng chỉ số, để **tăng cường dữ liệu** khi train detector (spec `spec_code_augmentation_ghep_artifact_2026-11-11.md`). Mỗi ảnh ghép: bốc method, bốc 1–3 vùng trong {eyes, nose, mouth, skin}, mask = (các vùng) ∩ D_m (pixel fake thật sự khác real). Đầu ra: crop đã căn và số đo thô; τ chỉnh trên val và cells.parquet; ảnh val/test đã render; Dataset ghép online cho train; báo cáo QC.

**Trạng thái: chưa chạy thử trên FF++.** Test logic chạy trên dữ liệu giả lập (MINH HỌA). Thiết kế: `../spec_code_preprocessing_compsynth_ff_2026-11-09.md`; quyết định nghiệp vụ: `../pipeline_preprocessing_compsynth_ff_2026-11-09.md`.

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
python -m compsynth_ff.cli extract --config config.yaml --workers 2   # ~45 GB crop; resume được
python -m compsynth_ff.cli select  --config config.yaml               # lệch hàng, τ (val), cells.parquet, báo cáo B1–B5
#   lần đầu sau khi đổi sang spec 11/11, nếu đã có cells.parquet tính ngày 10/11 và config.yaml CHƯA sửa:
#   python -m compsynth_ff.cli select --config config.yaml --adopt-legacy   (không tính lại 3,5 giờ)
#   → đọc out_root/select/report.md (B4: tỉ lệ fallback) và select/overlays/ trước khi đi tiếp
python -m compsynth_ff.cli render  --config config.yaml --subset val
python -m compsynth_ff.cli qc      --config config.yaml               # Q1, Q4, Q7, Q8, Q9 → out_root/qc/report.md
python -m compsynth_ff.cli render  --config config.yaml --subset test # chỉ sau khi QC đạt
```

Tuỳ chọn: `--force` (tính lại bất chấp hash), `--skip-failed`, `--cpu`, `--no-progress`.
Đổi `geo_iou_min`, `min_mask_frac`, `k_choices`, `max_tries` **không** làm tính lại cells (chỉ đổi hash render).
Thử ngưỡng nhanh trên val: `python scripts/diagnose_select.py --config config.yaml --geo-iou-min 0.4`.

## Tiêu chí (đặt trước, spec §6)

- QC **Q4**: probe DCT/FFT toàn ảnh real vs ảnh ghép, cận trên CI ≤ 0.60 (dòng "fake gốc" chỉ để so).
- QC **Q7**: điền cột `ok` (1 hợp lý / 0 vô nghĩa) trong `qc/manual_check.csv` rồi chạy lại `qc`; ≤ 5% vô nghĩa.
- QC **Q9**: tỉ lệ phải dùng fake gốc thay thế (không bốc được mask ≥ 1% crop) ≤ 20% cho mọi method.

## Dùng trong train

```python
from compsynth_ff.config import load_config
from compsynth_ff.dataset import TrainDataset, EvalDataset, FFppRawDataset, TrainCore
cfg = load_config("config.yaml")
train = TrainDataset(cfg)            # real : ảnh ghép = 1 : 1, chỉ video train
core = TrainCore(cfg)                # detector: core.sample_mask(tid, f, rng, method) → MaskSample | None
val = EvalDataset(cfg, "val")
```

Guard chống leakage nằm ở `guards.py`: chỉ video train vào train, chỉ val dùng để chỉnh, test chỉ đọc trong `render`/`EvalDataset`.
