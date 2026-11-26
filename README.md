# preprocess_ffpp — tiền xử lý FF++ và Celeb-DF v2

Một script (`preprocess_ffpp.py`) sinh crop mặt ở **độ phân giải gốc** (JPEG q95, 4:4:4; mask PNG; không resize) cho FF++ c23 (raw + ảnh tăng cường `rep`/`seam` cho train) và Celeb-DF v2 (test).

- Luồng v1: `CompFFD/luong_preprocessing_224_2026-11-14.md`.
- Thay đổi v2: `CompFFD/thiet_ke_preprocessing_v2_2026-11-26.md`.
- Bản v1 (ảnh PNG 224) giữ ở tag `preprocessing_v1`.

> **Detector:** đọc được dữ liệu này từ 26/11 (resize về 224 khi nạp, `detector/ffd/data/transforms.py::to_size`; chạy `python -m ffd.cli main` cho 3 arm `raw`, `raw_aug`, `raw_rep`). Run trên dữ liệu này phải so với đối chứng `raw` train lại trên chính nó, không so với run cũ (tag `detector_v1`).

## Cài môi trường (máy GPU, Windows, PowerShell)

```powershell
cd <đường_dẫn>\CompFFD\preprocessing
git pull

# venv riêng cho preprocessing (requirements-gpu.txt ghim cho Python 3.14, CUDA 13.0)
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
python -m pip freeze > freeze_gpu.txt      # lưu phiên bản thực tế (facexlib, retinaface-pytorch chưa ghim)
```

Kiểm tra:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import retinaface, facexlib, cv2, tqdm; print('ok')"
ffmpeg -version          # cần ffmpeg có libx264 trong PATH (cài ngoài pip)
```

- `Activate.ps1` bị chặn: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (một lần).
- Không có Python 3.14 (`py -0` để xem): đổi `torch`/`torchvision` trong `requirements-gpu.txt` sang bản có wheel cho Python đang có.
- Máy local không GPU chỉ để chạy test: `python -m pip install -r requirements.txt`.

## Cấu hình

```powershell
Copy-Item config.example.yaml config.yaml
```

Sửa trong `config.yaml`: `data_root` (thư mục FF++ c23 chứa `original/`, `Deepfakes/`, `Face2Face/`, `FaceSwap/`, `NeuralTextures/`, `FaceShifter/`), `out_root` (nơi ghi kết quả), `celebdf_root` (thư mục Celeb-DF v2 có `List_of_testing_videos.txt`; để `null` nếu chưa chạy Celeb-DF), `device` (`cuda` hoặc `cpu`). Các ngưỡng còn lại giữ như file mẫu (đã chốt; chỉ chỉnh trên val). Config v1 có khóa `save_size` sẽ bị báo lỗi khóa lạ: thay bằng `jpeg_quality: 95`.

## Chạy

Luôn kích hoạt venv của preprocessing (không dùng venv của `detector`).

```powershell
# Smoke: 3 target mỗi split (Celeb-DF: 3 video), 1 worker
python preprocess_ffpp.py --config config.yaml --limit 3 --workers 1

# Chạy toàn bộ (5060 Ti 16 GB, 32 GB RAM: bắt đầu 4 worker)
python preprocess_ffpp.py --config config.yaml --workers 4
```

| Cờ | Ý nghĩa |
|---|---|
| `--config` | file cấu hình (bắt buộc) |
| `--limit K` | chỉ K target đầu mỗi split (Celeb-DF: K video) |
| `--workers N` | số process; mỗi process nạp RetinaFace + BiSeNet lên GPU (~2–3 GB VRAM, ~3,5–4,5 GB RAM mỗi worker, ước lượng) |
| `--retry-failed` | chạy lại các target lỗi ở lần trước (mặc định bỏ qua) |
| `--no-progress` | tắt thanh tiến trình |
| `--show-warnings` | hiện cảnh báo của thư viện (mặc định tắt) |

- Thứ tự: FF++ val → test → train → Celeb-DF. Ngưỡng tăng cường chỉ tính trên val.
- Chạy tiếp được: ngắt giữa chừng rồi chạy lại cùng lệnh; target đã xong được bỏ qua, target dở tự dọn và chạy lại. Đổi tham số ảnh hưởng nội dung trong `config.yaml` làm các target liên quan tự chạy lại.
- Mã thoát: `0` ổn; `1` có target lỗi hoặc worker crash (chạy lại; crash thì giảm `--workers`); `2` chốt kiểm hỏng (xem dòng `GATE FAILED` đầu `summary.md`).

## Kết quả

```
<out_root>/
├─ ffpp/
│   ├─ raw/{train,val,test}/{real,DF,F2F,FS,NT,FSh}/<video_id>/<frame>.jpg
│   ├─ aug/train/{rep/<method>,seam}/<tid>/<frame>.jpg, aug/train/masks/.../<tid>/<frame>.png
│   ├─ manifest_raw.parquet, manifest_aug.parquet, drops.parquet
│   ├─ params.json        ← ngưỡng (từ val), config, phiên bản thư viện, git commit
│   ├─ summary.md         ← số liệu, lý do loại, seam_fraction trước/sau cân bằng
│   └─ summary_grid.png   ← 20 cặp rep | seam để xem tay
└─ celebdf/
    ├─ test/{real,fake}/<video_id>/<frame>.jpg
    └─ manifest.parquet, drops.parquet, summary.md
```

Ảnh và mask có cùng kích thước crop. Manifest có thêm các cột `w`, `h`, `jpeg_q`; `manifest_aug` có thêm `de_vis`.

### Quy tắc aug v2 và các lý do loại mới

- **F2F/NT bị cắt giữa theo chiều rộng** (ví dụ 720 → 704): fake được căn bằng `dx = (W_real − W_fake)//2`.
  - Khác chiều cao: `size_mismatch` (cả video).
  - Hộp crop vượt khung fake: `out_of_frame` (frame).
- **Video fake hỏng:** chỉ bỏ method đó (`unreadable`), không bỏ cả target.
- **Rep phải thấy được:** `de_vis` = median ΔE giữa ảnh real và **ảnh nguồn sắp dán** (đo trước paste), trên vùng {M > 0,5·r}. Phải ≥ `tau`; nếu không thì bốc lại mask, hết lượt thì loại `invisible`.
  - Đo trước paste nên r không tham gia chọn lọc, và phân bố r của seam và rep giữ như lúc bốc.
- **Seam:** duyệt mọi ứng viên δ, rồi chọn láng giềng có `de_vis` (ΔE real↔láng giềng trên cùng vùng) nhỏ nhất.
  - Nhận khi `de_vis < tau`.
  - Không còn láng giềng nào qua kiểm nền và `geo_iou`: `no_neighbor`. Có láng giềng nhưng mọi láng giềng đều thấy được: `seam_visible`.
  - Seam hỏng **không** kéo rep của frame đó theo (bỏ lý do `no_seam_pair`).
- **Cân bằng seam/rep theo từng target**, không cân toàn cục. Nhờ vậy seam và rep có cùng phân bố target, tức cùng phân bố cỡ mặt.
- Frame vượt độ dài video fake: `fake_short`.

Sau mỗi lần chạy, xem `ffpp/summary.md` (không có `GATE FAILED`; seam_fraction hai lớp chênh ≤ 0,05), `ffpp/summary_grid.png` (rep dán đúng bộ phận, seam không lệch) và `celebdf/summary.md`.

## Quét chốt kiểm (C1–C6)

```powershell
python scan_dataset.py --root <out_root> --out <thư_mục_kết_quả> [--v1 <out_root_v1>] [--workers 12]
```

- Ghi `gates.json` / `gates.md`, `scan_*.parquet`, `seam_bong_doi.csv`, `rep_khong_thay_dan.csv`.
- Mã thoát `1` nếu có chốt trượt.
- `d_in` đo giống lần quét v1: trung bình |aug − real raw| trong mask.

## Test (máy local, không cần GPU)

```powershell
python -m pytest test_preprocess_ffpp.py test_scan_dataset.py -q
```

Test dùng detector/parser giả và video tổng hợp; code GPU (RetinaFace, BiSeNet) chỉ kiểm được khi chạy thật trên máy GPU.
