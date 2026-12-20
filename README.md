# Preprocessing FF++ và Celeb-DF v2

Ba script độc lập, dùng chung một `config.yaml`:

| Script | Việc | Model | Đầu ra chính |
|---|---|---|---|
| `ffpp_raw.py` | crop mặt mọi video FF++ (real + 5 method; train/val/test) | RetinaFace | `ffpp/raw/`, `manifest_raw.parquet`, `drops.parquet` |
| `ffpp_rep.py` | ngưỡng từ val → rep train (cân bằng vùng) → rep_val / rep_test | BiSeNet | `params.json`, `manifest_aug.parquet`, `manifest_aug_{val,test}.parquet`, `drops_rep.parquet` |
| `celebdf.py` | crop mặt 518 video test Celeb-DF (keep-all) | RetinaFace | `celebdf/manifest.parquet`, `drops.parquet` |

Thư viện: `common.py` (đọc video, detect, crop, bộ chạy song song, chốt "không tái sử dụng"), `rep_core.py` (thuật toán rep).
Thứ tự: `ffpp_raw.py` → `ffpp_rep.py`. `celebdf.py` chạy lúc nào cũng được.

Trạng thái: **chưa chạy thử trên FF++/GPU**. Chỉ có unit test trên video tổng hợp.

## Cài môi trường (máy GPU, Windows, PowerShell)

```powershell
cd <đường_dẫn>\CompFFD\preprocessing
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-gpu.txt
python -m pip install --no-deps retinaface-pytorch==0.0.8   # 0.0.8 ghim torch==1.9.0, phải cài riêng
python -c "import torch, importlib.metadata as m; print(torch.__version__, torch.cuda.is_available(), m.version('retinaface-pytorch'))"
```

Máy local không có GPU chỉ chạy được test: `python -m pip install -r requirements.txt`.

## Cấu hình

`Copy-Item config.example.yaml config.yaml`, rồi sửa `data_root`, `out_root`, `celebdf_root`, `device`. Các ngưỡng còn lại giữ như file mẫu.

Config cũ có `max_tries` hoặc `celebdf_dirname` sẽ báo lỗi khóa lạ: xóa hai khóa đó.

## Chạy (lần đầu, từ đầu)

```powershell
# smoke: 3 target mỗi split, xem summary trước khi chạy đủ
python ffpp_raw.py --config config.yaml --limit 3
python ffpp_rep.py --config config.yaml --limit 3
python celebdf.py  --config config.yaml --limit 3

# chạy đủ trên out_root mới (xóa kết quả smoke bằng --fresh)
python ffpp_raw.py --config config.yaml --workers 4 --fresh
python ffpp_rep.py --config config.yaml --workers 6 --fresh
python celebdf.py  --config config.yaml --workers 4 --fresh
```

| Cờ | Ý nghĩa |
|---|---|
| `--fresh` | xóa mọi đầu ra cũ **của stage này** rồi chạy từ đầu |
| `--workers N` | số process; mỗi process tự nạp model lên GPU |
| `--limit K` | K target đầu mỗi split (Celeb-DF: K video) |
| `--retry-failed` | chạy lại đơn vị đã lỗi |
| `--det-batch B` | (raw, celebdf) số frame mỗi lần forward RetinaFace, mặc định 4, chạy FP32; hết VRAM tự giảm |
| `--parse-batch B` | (rep) số ảnh mỗi lần forward BiSeNet, mặc định 16 |
| `--no-progress`, `--show-warnings` | tắt thanh tiến trình; hiện cảnh báo thư viện |

Mã thoát: `0` ổn; `1` có đơn vị lỗi hoặc worker crash (chạy lại cùng lệnh); `2` chốt kiểm hỏng (xem dòng `[GATE]` hoặc `GATE FAILED` đầu summary).

### Không tái sử dụng kết quả cũ

Mỗi stage ghi `run.json` gồm SHA-256 của config liên quan, của mã nguồn và của đầu vào. Với `ffpp_rep.py`, đầu vào là `manifest_raw.parquet`.

- Config, code hoặc đầu vào **khác** lần trước: script từ chối với mã 2. Muốn chạy thì thêm `--fresh`.
- Thư mục đã có dữ liệu không có `run.json` (dữ liệu v2 cũ): script cũng từ chối.
- Chạy `ffpp_raw.py` lại (manifest đổi) thì `ffpp_rep.py` buộc phải `--fresh`.
- Cùng config/code: chạy lại cùng lệnh sẽ **chạy tiếp** lần bị ngắt. Đơn vị dở dang được dọn và làm lại.

## Rep cân bằng vùng (thay đổi 18/12/2026)

Bản cũ lệch về skin (rep_test cũ: skin 0.954, nose 0.713, mouth 0.618, eyes 0.473). Nguyên nhân chính là ngưỡng tổng diện tích tính theo crop (`min_mask_frac`): mắt, mũi, miệng nhỏ, cộng lại thường không đủ, nên tổ hợp nào cũng phải kèm skin.

Bản mới:
1. **Vùng đủ điều kiện** (`rep_core.eligible_regions`): D_m phủ ≥ `region_frac` diện tích **của chính vùng đó**, và ≥ một sàn `min_region_px_frac` = 0.1% crop để chống nhiễu parsing (sàn cố định, không chỉnh).
2. **`region_frac` chọn trên val** từ `region_frac_grid`: lấy giá trị lớn nhất mà mọi method có ≤ `fallback_max` (20%) frame không có vùng nào đủ điều kiện. Nguyên tắc giống `min_mask_frac` cũ, chỉ dùng val. `params.json` ghi thêm tỉ lệ từng vùng đủ điều kiện theo từng giá trị lưới.
3. **Sampler cân bằng**: k = 4 với xác suất 0.2, còn lại k đều trong {1, 2, 3}. Trong cùng (target, method), chọn tổ hợp gồm các vùng đang được dán ít nhất.
4. **Sau mask mềm**, {M > 0.5·r} phải vẫn phủ ≥ `region_frac` diện tích các vùng đã chọn; không thì `small_mask`. Trượt `small_mask` thì được bốc lại cùng tổ hợp, vì lỗi đến từ tham số ngẫu nhiên. Trượt `invisible` thì loại tổ hợp đó.
5. Cột mới trong manifest: `region_px` (diện tích các vùng đã chọn), `mask_frac_region` (tỉ lệ phủ sau mask mềm).

`summary_rep.md` có:
- bảng tỉ lệ vùng, ĐẠT/TRƯỢT theo tiêu chí mỗi vùng ∈ [0.40, 0.65];
- bảng **tương thích với bộ lọc phía sau**, mô phỏng trên rep train: `filter_aug` (arm `raw_rep_filt`, MLLM).

rep_val/rep_test lọc theo median `mask_frac_final` **trong cùng tổ hợp vùng**. Median toàn cục làm rớt hàng loạt rep chỉ có một bộ phận.

**Cập nhật 20/12/2026 (sạch rep ngay từ đầu cho `raw_rep`):**
- Bỏ `0.5` khỏi `region_frac_grid` (chặn ở `0.35` để không làm `skin` tụt mạnh trên val).
- Đổi `blend_r` thành `[0.75, 1, 1]` (bỏ `0.25, 0.5`) và đo `invisible` **sau khi trộn** (`paste`), triệt tiêu nhóm rep dưới ngưỡng nhiễu nền `tau`.
- Đã gỡ `build_rep_blend.py` (không dùng `manifest_aug_blend`).

**Chưa sửa (phía detector):** `augfilter.filter_aug` vẫn lọc theo median toàn cục (chỉ ảnh hưởng arm `raw_rep_filt`, không ảnh hưởng `raw_rep`).

## Tăng tốc (18/12/2026)

- Raw: đếm frame và lấy frame ứng viên trong **một** lượt decode (bản cũ cần hai lượt). RetinaFace detect theo batch các frame cùng cỡ. Lần gọi đầu, mỗi process tự đối chiếu kết quả batch với detect từng ảnh; nếu lệch thì quay về detect từng ảnh.
- Rep:
  - Lab của real tính một lần cho mọi method và mọi độ lệch lag.
  - ΔE real↔fake dùng chung cho D_m và cho kiểm tra "thấy được".
  - Parse crop ngữ cảnh theo batch.
  - Video fake đọc một lượt, không đếm frame trước.
  - Raw và rep tách riêng: mỗi worker chỉ nạp một model, nên chạy được nhiều worker hơn.
- Mỗi worker giới hạn số luồng OpenCV/torch = số lõi / số worker. SHA-256 video được băm ở luồng nền trong lúc GPU chạy.

## Kết quả

```
<out_root>/
├─ ffpp/
│   ├─ raw/{train,val,test}/{real,DF,F2F,FS,NT,FSh}/<video_id>/<frame>.jpg
│   ├─ aug/{train,val,test}/rep/<method>/<tid>/<frame>.jpg, aug/*/masks/rep_<method>/<tid>/<frame>.png
│   ├─ manifest_raw.parquet, drops.parquet, summary_raw.md                      ← ffpp_raw.py
│   ├─ params.json, manifest_aug.parquet, manifest_aug_{val,test}.parquet,
│   │  drops_rep.parquet, summary_rep.md, summary_grid.png                      ← ffpp_rep.py
│   └─ _state_raw/, _state_rep/   ← trạng thái chạy tiếp, run.json, lỗi từng đơn vị
└─ celebdf/
    ├─ test/{real,fake}/<video_id>/<frame>.jpg
    └─ manifest.parquet, drops.parquet, summary.md, _state/
```

Định dạng cột giữ như v2, nên detector đọc được (`test_scripts.py` kiểm bằng `ffd.data.ffpp`). Hai điểm khác:
- drops của rep nằm ở file riêng `drops_rep.parquet`;
- rep_val/rep_test sinh luôn trong `ffpp_rep.py`, không còn `build_rep_eval.py`.

Sau khi chạy, xem:
- `summary_raw.md`, `summary_rep.md`: không có `GATE FAILED`, xem bảng cân bằng vùng;
- `summary_grid.png`: rep dán đúng bộ phận;
- `celebdf/summary.md`: đủ 518 video.

## Test (máy local, không cần GPU)

```powershell
python -m pytest -q
```

Test dùng detector/parser giả và video tổng hợp. Code GPU (RetinaFace batch, BiSeNet) chỉ kiểm được khi chạy thật.
