# CompSynth-FF preprocessing (`compsynth_ff`)

Ghép **một bộ phận mặt** (eyes, nose, mouth, skin, boundary) của frame fake FF++ (DF, F2F, FS, NT, FSh) vào frame real cùng chỉ số. Đầu ra gồm: crop đã căn và số đo thô; τ, c, ô hợp lệ và split `FF-01..05` chỉnh trên val; ảnh val/test đã render; Dataset ghép online cho train; báo cáo QC.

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
python -m compsynth_ff.cli select  --config config.yaml               # τ, c, ô hợp lệ, split (chỉ chỉnh trên val)
#   → đọc out_root/select/report.md và select/overlays/ trước khi đi tiếp
python -m compsynth_ff.cli render  --config config.yaml --subset val
python -m compsynth_ff.cli qc      --config config.yaml               # Q1–Q8 → out_root/qc/report.md
python -m compsynth_ff.cli render  --config config.yaml --subset test # chỉ sau khi QC đạt
```

Tuỳ chọn: `--force` (chạy lại bất chấp hash), `--skip-failed`, `--cpu`. Paraphrase (WSL2 + vLLM): `text --paraphrase --subset val --endpoint http://localhost:8000`.

## Tiêu chí dừng (đặt trước)

- `select` báo **< 15 ô giữ lại được** → dừng nhánh FF++.
- QC **Q3** AUC real vs A0-FF > 0.65 → cue nén/seam quá mạnh; chuyển sang ghép trên c0.
- QC **Q4/Q6** cận trên CI vượt ngưỡng → có shortcut (nén toàn cục / hình dạng mask).
- QC **Q5** macro acc < 0.90 → gộp cặp method bị nhầm.
- **Q7:** điền cột `ok` (1/0) trong `qc/manual_check.csv` rồi chạy lại `qc`; lỗi > 5% → sửa định nghĩa vùng.

## Dùng trong train

```python
from compsynth_ff.config import load_config
from compsynth_ff.dataset import TrainDataset, EvalDataset, FFppRawDataset
cfg = load_config("config.yaml")
train = TrainDataset(cfg, cfg.out_root / "splits/FF-01.json")   # ô seen của split; rho>0 → điều kiện I1
aug   = TrainDataset(cfg, None)                                 # mọi ô hợp lệ (arm augmentation)
val   = EvalDataset(cfg, "val")
```

Guard chống leakage nằm ở `guards.py`: chỉ video train vào train, chỉ val dùng để chỉnh, test chỉ đọc trong `render`/`EvalDataset`.
