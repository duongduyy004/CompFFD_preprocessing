# preprocess_ffpp — tiền xử lý FF++ và Celeb-DF v2

Một script (`preprocess_ffpp.py`) sinh crop mặt ở **độ phân giải gốc** (JPEG q95, 4:4:4; mask PNG; không resize) cho FF++ c23 (raw + ảnh tăng cường `rep` cho train) và Celeb-DF v2 (test).

- Luồng v1: `CompFFD/luong_preprocessing_224_2026-11-14.md`.
- Thay đổi v2: `CompFFD/thiet_ke_preprocessing_v2_2026-11-26.md`.
- Bản v1 (ảnh PNG 224) giữ ở tag `preprocessing_v1`.
- **Bản chính từ 22/12/2026: v2** (khôi phục từ commit `104430c`). Bản viết lại 18–21/12 (rep cân bằng vùng, 3 script) giữ ở tag `preprocessing_v3`.
- **Không chạy `preprocess_ffpp.py` trên `out_root` của v2 đã có** (`C:\duy_output\preprocessing_v2`): stamp đã đổi nên script sẽ làm lại toàn bộ. Sinh lại thì dùng thư mục mới.
- Phiên bản `retinaface-pytorch` lúc sinh v2 không được ghi lại; chưa ghim trong `requirements-gpu.txt`.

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
```

- `Activate.ps1` bị chặn: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (một lần).
- Không có Python 3.14 (`py -0` để xem): đổi `torch`/`torchvision` trong `requirements-gpu.txt` sang bản có wheel cho Python đang có.
- Máy local không GPU chỉ để chạy test: `python -m pip install -r requirements.txt`.

## Cấu hình

```powershell
Copy-Item config.example.yaml config.yaml
```

Sửa trong `config.yaml`: `data_root` (thư mục FF++ c23 chứa `original/`, `Deepfakes/`, `Face2Face/`, `FaceSwap/`, `NeuralTextures/`, `FaceShifter/`), `out_root` (nơi ghi kết quả), `celebdf_root` (thư mục Celeb-DF v2 có `List_of_testing_videos.txt`; để `null` nếu chưa chạy Celeb-DF), `device` (`cuda` hoặc `cpu`). Các ngưỡng còn lại giữ như file mẫu (đã chốt; chỉ chỉnh trên val). Config v1 có khóa `save_size` sẽ bị báo lỗi khóa lạ: thay bằng `jpeg_quality: 95`. Config cũ có `crf`, `seam_delta`, `seam_tries`, `seam_balance_max` cũng bị báo khóa lạ: xóa các khóa đó (seam đã bỏ ngày 02/12/2026).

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
│   ├─ aug/train/rep/<method>/<tid>/<frame>.jpg, aug/train/masks/rep_<method>/<tid>/<frame>.png
│   ├─ manifest_raw.parquet, manifest_aug.parquet, drops.parquet
│   ├─ params.json        ← ngưỡng (từ val), config, phiên bản thư viện, git commit
│   ├─ summary.md         ← số liệu, lý do loại, số ảnh train theo nguồn (raw real, raw fake, rep)
│   └─ summary_grid.png   ← 20 cặp rep | real gốc cùng frame để xem tay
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
  - Đo trước paste nên r không tham gia chọn lọc, và phân bố r của rep giữ như lúc bốc.
- **Không còn seam (02/12/2026).** Seam (real ghép vùng từ frame lân cận, nhãn REAL) đã bị bỏ, vì ghép ảnh là chỉnh sửa
  nên không được mang nhãn REAL. Kéo theo: bỏ bước encode lại video val (chỉ dùng cho ngưỡng nền của seam),
  bỏ cân bằng seam/rep (bước này sẽ xóa hết rep khi không còn seam), bỏ chốt kiểm `seam_fraction`.
  Chốt kiểm mới: `manifest_aug` chỉ chứa `kind = rep`, nhãn 1. Lý do: `CompFFD/de_xuat_da_dang_fake_2026-12-02.md`.
- Frame vượt độ dài video fake: `fake_short`.

Sau mỗi lần chạy, xem `ffpp/summary.md` (không có `GATE FAILED`), `ffpp/summary_grid.png` (rep dán đúng bộ phận) và `celebdf/summary.md`.

## Quét chốt kiểm (C1, C3–C6)

```powershell
python scan_dataset.py --root <out_root> --out <thư_mục_kết_quả> [--v1 <out_root_v1>] [--workers 12]
```

- Ghi `gates.json` / `gates.md`, `scan_*.parquet`, `rep_khong_thay_dan.csv`. C2 (seam sạch) đã bỏ cùng seam; manifest cũ còn dòng seam thì các dòng đó bị bỏ qua.
- Mã thoát `1` nếu có chốt trượt.
- `d_in` đo giống lần quét v1: trung bình |aug − real raw| trong mask.

## Test (máy local, không cần GPU)

```powershell
python -m pytest test_preprocess_ffpp.py test_scan_dataset.py -q
```

Test dùng detector/parser giả và video tổng hợp; code GPU (RetinaFace, BiSeNet) chỉ kiểm được khi chạy thật trên máy GPU.

## Bổ sung rep cho dữ liệu v2 đã có (`rebuild_aug_v2.py`)

Dữ liệu v2 (sinh trước 02/12/2026) bị bước cân bằng seam/rep cắt bớt rep. Rep bị cắt vẫn có ảnh trên đĩa và có dòng trong
`ffpp/_state/train/<tid>_aug.parquet`. Script dựng lại `manifest_aug` gồm mọi rep (bỏ seam), không chạy lại preprocessing.

```powershell
python rebuild_aug_v2.py --root C:\duy_output\preprocessing_v2           # dry-run: chỉ in báo cáo
python rebuild_aug_v2.py --root C:\duy_output\preprocessing_v2 --write   # ghi (sao lưu trước)
```

- Kiểm trước khi ghi: `.done` khớp params v2; mọi rep v2 có mặt và giống hệt; số rep thêm = số drops `balance` của rep
  (cả theo method và theo từng (tid, frame, method)); mọi file ảnh/mask tồn tại. Không đạt → mã 2, không ghi gì.
- Ghi: sao lưu `manifest_aug.parquet`, `drops.parquet` vào `ffpp/_backup_truoc_bo_sung_rep/`; ghi `ffpp/rebuild_aug_v2.json`.
- Sau khi ghi, **không** chạy `preprocess_ffpp.py` bản mới trên out_root này (stamp đã đổi, sẽ chạy lại toàn bộ).
