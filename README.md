# Tiền xử lý FF++ và Celeb-DF v2

Ba script độc lập, sinh crop mặt ở **độ phân giải gốc** (JPEG q95, 4:4:4; mask PNG; không resize):

| Script | Đầu ra | Model | Phụ thuộc |
|---|---|---|---|
| `ffpp_raw.py` | crop FF++ c23 (real + 5 method, train/val/test) | RetinaFace 0.0.7 | – |
| `ffpp_rep.py` | ngưỡng từ val, rồi ảnh `rep` cho train | BiSeNet | `ffpp_raw.py` đã chạy xong, không lỗi |
| `celebdf.py` | crop đủ 518 video test của Celeb-DF v2 | RetinaFace 0.0.7 | – |

`common.py` là phần dùng chung, `rep_core.py` là thuật toán rep.

- `test_golden.py` khóa đầu ra trùng từng byte với bản đã sinh dữ liệu chính.
- **Dữ liệu chính được bảo vệ:** cả ba script từ chối ghi vào `out_root` có `ffpp/_state/`, kể cả khi có `--fresh`. Sinh lại thì đặt `out_root` là thư mục mới.

## Cài môi trường (máy GPU, Windows, PowerShell)

```powershell
cd <đường_dẫn>\CompFFD\preprocessing
git pull

# venv riêng cho preprocessing (requirements-gpu.txt ghim cho Python 3.14, CUDA 13.0)
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
python -m pip freeze > freeze_gpu.txt      # lưu phiên bản thực tế
```

Kiểm tra:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import retinaface, facexlib, cv2, tqdm; print('ok')"
```

- **`retinaface-pytorch` phải là 0.0.7** (bản đã sinh dữ liệu chính). Bản 0.0.8 làm lệch 98.7% crop; `ffpp_raw.py` và `celebdf.py` từ chối chạy nếu sai bản.
- `Activate.ps1` bị chặn: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (một lần).
- Không có Python 3.14 (`py -0` để xem): đổi `torch`/`torchvision` trong `requirements-gpu.txt` sang bản có wheel cho Python đang có.
- Máy local không GPU chỉ để chạy test: `python -m pip install -r requirements.txt`.

## Cấu hình

```powershell
Copy-Item config.example.yaml config.yaml
```

Sửa trong `config.yaml`: `data_root` (thư mục FF++ c23 chứa `original/`, `Deepfakes/`, `Face2Face/`, `FaceSwap/`, `NeuralTextures/`, `FaceShifter/`), `out_root` (nơi ghi kết quả), `celebdf_root` (thư mục Celeb-DF v2 có `List_of_testing_videos.txt`; để `null` nếu chưa chạy Celeb-DF), `device` (`cuda` hoặc `cpu`). Các ngưỡng còn lại giữ như file mẫu (đã chốt; chỉ chỉnh trên val). Config v1 có khóa `save_size` sẽ bị báo lỗi khóa lạ: thay bằng `jpeg_quality: 95`. Config cũ có `crf`, `seam_delta`, `seam_tries`, `seam_balance_max` cũng bị báo khóa lạ: xóa các khóa đó (seam đã bỏ ngày 02/12/2026). `celebdf_dirname` cũng đã bỏ.

## Chạy

Luôn kích hoạt venv của preprocessing (không dùng venv của `detector`).

```powershell
# Smoke: 3 target mỗi split (Celeb-DF: 3 video)
python ffpp_raw.py --config config.yaml --limit 3
python ffpp_rep.py --config config.yaml --limit 3
python celebdf.py  --config config.yaml --limit 3

# Chạy toàn bộ (5060 Ti 16 GB, 32 GB RAM: bắt đầu 4 worker)
python ffpp_raw.py --config config.yaml --workers 4 --fresh
python ffpp_rep.py --config config.yaml --workers 4 --fresh
python celebdf.py  --config config.yaml --workers 4 --fresh
```

| Cờ | Ý nghĩa |
|---|---|
| `--config` | file cấu hình (bắt buộc) |
| `--limit K` | chỉ K target đầu mỗi split (Celeb-DF: K video) |
| `--workers N` | số process; mỗi process nạp một model lên GPU |
| `--fresh` | xóa đầu ra cũ **của chính script đó** rồi chạy từ đầu |
| `--retry-failed` | chạy lại đơn vị lỗi ở lần trước (mặc định bỏ qua) |
| `--no-progress`, `--show-warnings` | tắt thanh tiến trình; hiện cảnh báo thư viện |

- Bị ngắt thì chạy lại cùng lệnh **không có** `--fresh`: phần đã xong được giữ, phần dở tự dọn. Riêng khi bị ngắt lúc đang xóa, script yêu cầu chạy lại với `--fresh`.
- `ffpp_rep.py` từ chối nếu raw chạy với config khác, hoặc raw mới chạy thử bằng `--limit` nhỏ hơn.
- Đổi config, code hoặc đầu vào thì script từ chối trộn kết quả cũ và yêu cầu `--fresh`. `manifest_raw` đổi thì rep phải chạy lại.
- Mã thoát: `0` ổn; `1` có đơn vị lỗi hoặc worker crash (chạy lại; crash thì giảm `--workers`); `2` chốt kiểm hỏng (xem dòng `[GATE]`).

## Kết quả

```
<out_root>/
├─ ffpp/
│   ├─ raw/{train,val,test}/{real,DF,F2F,FS,NT,FSh}/<video_id>/<frame>.jpg       ← ffpp_raw.py
│   ├─ manifest_raw.parquet, drops.parquet, summary_raw.md, _state_raw/          ← ffpp_raw.py
│   ├─ aug/train/rep/<method>/<tid>/<frame>.jpg                                  ← ffpp_rep.py
│   ├─ aug/train/masks/rep_<method>/<tid>/<frame>.png                            ← ffpp_rep.py
│   └─ params.json, manifest_aug.parquet, drops_rep.parquet, summary_rep.md, summary_grid.png, _state_rep/
└─ celebdf/                                                                      ← celebdf.py
    └─ test/{real,fake}/<video_id>/<frame>.jpg, manifest.parquet, drops.parquet, summary.md
```

Ảnh và mask có cùng kích thước crop. Kiểm dữ liệu sinh lại bằng `compare_data.py` (mục cuối).

- Không có `manifest_aug_val/test.parquet` (đã bỏ rep val/test): phần đánh giá theo vùng của MLLM tự bỏ qua.
- Celeb-DF chỉ yêu cầu detect được mặt (không lọc mặt phụ, mặt nhỏ, góc xoay, số frame tối thiểu) để giữ đủ 518 video.

### Quy tắc aug và các lý do loại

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

Sau mỗi lần chạy, xem `ffpp/summary_raw.md` và `ffpp/summary_rep.md` (không có `GATE FAILED`), `ffpp/summary_grid.png` (rep dán đúng bộ phận) và `celebdf/summary.md`.

## Bộ đánh giá cross-dataset (DFD, UADFV, WildDeepfake)

Mỗi bộ một script, chạy độc lập. Đường dẫn nguồn và đích mặc định ghi ở `SRC`, `OUT` đầu mỗi script; đổi bằng `--src`, `--out`.

```powershell
python dfd.py --config config.yaml --limit 3                      # chạy thử 3 video mỗi nhãn
python dfd.py --config config.yaml --workers 4 --fresh --zip      # chạy đủ
python uadfv.py --config config.yaml --workers 4 --zip
python wilddeepfake.py --config config.yaml --workers 4 --zip
```

| Script | Nguồn (thư mục đã giải nén) | Số video | Cụm bootstrap |
|---|---|---|---|
| `dfd.py` | real dưới thư mục `original...`, fake dưới `manipulated...` | 363 real + 3.068 fake (toàn bộ DFD, bộ này không có split) | người đích |
| `uadfv.py` | `real/<id>.mp4`, `fake/<id>_fake.mp4` | 49 real + 49 fake | cặp real/fake |
| `wilddeepfake.py` | `real_test/`, `fake_test/` chứa `*.tar.gz` hoặc ảnh đã giải nén | 806 chuỗi ảnh | file tar |

Kết quả: `<OUT>/test/{real,fake}/<video_id>/<frame>.jpg`, `manifest.parquet`, `drops.parquet`, `summary.md`, và `<OUT>/<tên bộ>.zip` nếu có `--zip`.

- DFD, UADFV: chọn frame và crop giống hệt `celebdf.py`, tối đa 32 frame/video, mặt lớn nhất mỗi frame. Chỉ dùng để đánh giá.
- WildDeepfake chỉ có ảnh mặt đã cắt sẵn: không detect/crop lại, không cần GPU; lấy tối đa 32 ảnh cách đều mỗi chuỗi. Cách cắt mặt khác dữ liệu train, phải ghi rõ khi báo cáo.
- Số video khác bảng trên thì script dừng; chấp nhận số khác thì thêm `--allow-count` và ghi rõ khi báo cáo.
- Số video bị bỏ vì không detect được mặt ghi ở `summary.md`.

## Quét chốt kiểm (C1, C3–C6)

```powershell
python scan_dataset.py --root <out_root> --out <thư_mục_kết_quả> [--v1 <out_root_v1>] [--workers 12]
```

- Ghi `gates.json` / `gates.md`, `scan_*.parquet`, `rep_khong_thay_dan.csv`. C2 (seam sạch) đã bỏ cùng seam; manifest cũ còn dòng seam thì các dòng đó bị bỏ qua.
- Mã thoát `1` nếu có chốt trượt.
- `d_in` đo giống lần quét v1: trung bình |aug − real raw| trong mask.

## Test và đối chiếu (máy local, không cần GPU)

```powershell
python -m pytest -q
```

Test dùng detector/parser giả và video tổng hợp. `golden.json` là SHA-256 đầu ra chuẩn; chỉ dùng được với đúng phiên bản OpenCV ghi trong đó (khác bản thì test tự bỏ qua).

Đối chiếu với dữ liệu chính (cần torch, facexlib, retinaface-pytorch 0.0.7; chạy được trên CPU):

```powershell
python check_reference.py rep    --ref <dữ_liệu_chính> --data <FaceForensics++_C23> --tids 000 003
python check_reference.py detect --ref <dữ_liệu_chính> --data <FaceForensics++_C23> --tids 000
```

So **toàn bộ** dữ liệu sinh lại với dữ liệu chính (manifest, ngưỡng, từng byte ảnh và mask; chỉ đọc, không cần GPU):

```powershell
python compare_data.py --ref <dữ_liệu_chính> --new <out_root> --parts raw rep celebdf
```

Mã thoát `0`: trùng hết. `1`: có lệch, danh sách file ở `outputs/compare_data/lech_*.csv`.
