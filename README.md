# Preprocessing CompFFD (P1–P6)

Code này hiện thực Mục 2 của `../compositional_generalization_proposal.md`. Chi tiết lấy từ bản đầy đủ `../compositional_generalization_proposal.before_rewrite_2026-10-28.md`, Mục 3.2–3.4.

## Cấu trúc

| File | Giai đoạn | Nội dung |
|---|---|---|
| `config.py` | — | Lưới 5 vùng × 6 loại + A0, các ngưỡng (o_r, L2, PSNR), phân phối σ_m, tham số P6 |
| `splits.py` | — | Đọc `../compffd_splits/S-bal-*.json` và tra seen/unseen theo `pair`; đọc split video chuẩn của FF++ |
| `p1_face.py` | P1 | Lấy frame, RetinaFace, căn 336, landmark 81, BiSeNet, gộp 5 vùng không chồng lấp, QC (diện tích, yaw), cache `face_db/*.npz` |
| `artifacts.py` | P2 | Primitive A0–A6. Cường độ chuẩn hóa s ∈ [0,1] được ánh xạ sang tham số gốc |
| `compsynth.py` | P2 | Recipe → ảnh fake + L0–L3 trong cùng một lời gọi. Mask mềm, vùng bảo vệ, o_r |
| `companno.py` | P3 | L4 template, L6 hỏi–đáp, L5 (LLM paraphrase qua endpoint vLLM), verifier parse ngược, lọc leakage theo split |
| `validate.py` | P4 | Schema, khớp ảnh–nhãn, PSNR trong mask, khớp giữa các tầng, identity rời nhau, quét text, trùng lặp, overlay cho người kiểm |
| `storage.py` | P5 | Manifest (Parquet nếu có `pyarrow`, nếu không thì JSONL), mask PNG, ảnh PNG cho val/test, dataset card |
| `loader.py` | P6 | Train online: real:fake 1:1, fake chia đều các ô seen, có điều kiện I1 (`rho_a0`). Val/test offline (`cells="seen"` cho val). Adapter cho RegionFactor và MLLM |
| `synthetic_face.py` | — | Mặt vẽ bằng hình học, **MINH HỌA**, chỉ dùng để chạy thử khi chưa có FF++ |
| `paths.toml` | — | **Đường dẫn dataset, checkpoint, LLM, output**; mỗi khóa có comment đầy đủ |
| `paths.py` | — | Đọc `paths.toml`, resolve đường dẫn tương đối |
| `cli.py` | — | Các lệnh `paths`, `p1`, `render`, `validate`, `demo` |
| `tests/test_pipeline.py` | — | 12 test bất biến |

## Chạy

**Bước 1: khai báo đường dẫn.** Điền `paths.toml`, hoặc chép thành `paths.local.toml` (đã gitignore, được ưu tiên đọc trước) rồi điền bản local. Đường dẫn tương đối tính từ thư mục `preprocessing/`; các khóa trong `[output]` tính từ `output.root` (mặc định `CompFFD/data`). Kiểm tra bằng:

```bash
py -m preprocessing.cli paths      # in đường dẫn đã resolve, đánh dấu [có] / [CHƯA CÓ]
```

**Bước 2: chạy**, từ thư mục `CompFFD/`. Cờ dòng lệnh ghi đè giá trị trong file; `--paths <file>` dùng file cấu hình khác.

```bash
py -m unittest preprocessing.tests.test_pipeline -v     # 12 test, ~3 s
py -m preprocessing.cli demo                            # MINH HỌA: P1(gộp vùng)→P6 trên 6 mặt tổng hợp → output.demo

# Khi đã có FF++ và checkpoint (cần GPU):
py -m preprocessing.cli p1                                       # → output.face_db
py -m preprocessing.cli render --subset test --a6                # → output.compsynth
py -m preprocessing.cli render --subset val  --a6 --include-a0
py -m preprocessing.cli render --subset train_pool --per-frame 12 --a6
py -m preprocessing.cli validate
```

**Cài thư viện (một lượt, đã cố định version).** Máy train là **Windows**, dùng Python 3.12 (onnxruntime-gpu chưa có wheel cho 3.15).

```powershell
py install 3.12                         # hoặc cài Python 3.12 từ python.org
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install --no-deps -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import onnxruntime as o; o.preload_dlls(); print(o.get_available_providers())"   # phải có CUDAExecutionProvider
```

| File | Dùng cho |
|---|---|
| `requirements.in` | Các gói dùng trực tiếp, đã pin version. Sửa file này khi muốn đổi version |
| `requirements.txt` | Lock **Windows**: 66 gói, torch `2.15.0+cu132` (CUDA 13.2, hỗ trợ RTX 5060) |
| `requirements-linux.txt` | Lock Linux/WSL2: 78 gói, cùng nguồn `requirements.in` |
| `requirements-llm.in` / `requirements-llm.txt` | vLLM để sinh L5. **Chỉ chạy trong WSL2, venv riêng** |

- Hai lock được sinh bằng `uv pip compile`; lệnh sinh ghi ở đầu mỗi file. Cả hai đã dry-run cài thành công trên đúng platform; chưa cài thật.
- **Phải dùng `--no-deps`.** `insightface` khai báo phụ thuộc `onnxruntime` bản CPU; nếu để pip tự cài, bản CPU sẽ đè lên `onnxruntime-gpu`. Hai lock đã bỏ bản CPU và liệt kê đủ các gói còn lại. P1 kiểm tra điều này khi khởi động và báo lỗi nếu thiếu `CUDAExecutionProvider`.
- **dlib:** dùng `dlib-bin`, là wheel dựng sẵn, vẫn `import dlib` như bình thường. Không cần Visual Studio Build Tools hay CMake.
- **CUDA cho onnxruntime:** lấy từ các gói `nvidia-*` trong lock. P1 gọi `onnxruntime.preload_dlls()` trước khi nạp RetinaFace. Driver NVIDIA phải hỗ trợ CUDA 13.
- **Train trên Windows với `DataLoader(num_workers > 0)`:** đặt vòng train trong `if __name__ == "__main__":`, và gọi `ds.set_epoch(e)` trước khi tạo iterator ở mỗi epoch (`as_torch` trả về `TorchWrap`, pickle được).
- **LLM cho L5 trên Windows:** vLLM không chạy native trên Windows. Có hai cách:
  - (a) Chạy vLLM trong WSL2 bằng `requirements-llm.txt`. Từ Windows, gọi qua `http://localhost:8000/v1`.
  - (b) Dùng Ollama native, `[llm].url = "http://localhost:11434/v1"`. Client tự gọi lặp với seed + k nếu server không trả đủ `n=3` câu.
- Chỉ chạy unit test hoặc `demo` (không cần GPU) thì chỉ cần `numpy`, `scipy`, `opencv-python`, và `pyarrow` (tùy chọn).

## LLM cho annotation (L5)

Máy local: **RTX 5060 16 GB** (Blackwell, sm_120). Model 7–8B ở bf16 (khoảng 15 GB weights) không vừa kèm KV cache, nên phải dùng bản 4-bit hoặc model nhỏ hơn.

| Lựa chọn | Model | VRAM xấp xỉ | Ghi chú |
|---|---|---|---|
| **Mặc định** | `Qwen/Qwen2.5-7B-Instruct-AWQ` | khoảng 5.5 GB | AWQ chính thức của Qwen, Apache-2.0 |
| Khi MLLM được đánh giá thuộc họ Qwen | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` | khoảng 6 GB | Model paraphrase phải khác họ với MLLM, để MLLM không có lợi thế quen văn phong khi đo γ_explain. Bản lượng tử do cộng đồng làm |
| Không lượng tử | `microsoft/Phi-3.5-mini-instruct` (3.8B) | khoảng 8 GB | MIT. Nghe theo yêu cầu kém hơn, cần đo tỉ lệ giữ lại |
| Chạy native Windows | `qwen2.5:7b` qua Ollama (Q4_K_M) | khoảng 5 GB | Endpoint `http://localhost:11434/v1`. Có thể không hỗ trợ `n=3` (chưa kiểm chứng); nếu đúng thì client phải gọi lặp |

- Tránh `Qwen2.5-3B-Instruct`: theo hiểu biết hiện tại, bản này dùng Qwen Research License, không phải Apache-2.0 (chưa kiểm chứng lại).
- vLLM chỉ chạy trong WSL2 hoặc Linux. GPU Blackwell cần CUDA 12.8+ và bản PyTorch/vLLM có hỗ trợ sm_120. Lệnh khởi động: `vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --max-model-len 2048 --gpu-memory-utilization 0.85`.
- Ghi đúng tên bản lượng tử vào `[llm].model`, vì tên này được ghi vào dataset card và là một phần của cấu hình tái lập.
- LLM, BiSeNet và SD inpainting (A6) chạy tuần tự, không chạy cùng lúc trên GPU.
- Trước khi chạy toàn bộ, thử trên khoảng 1.000 câu L4 để đo tỉ lệ qua verifier. Lý do bị loại được ghi trong `L5_rejects`.
- **Không dùng FFTG (arXiv 2502.20698) làm nguồn L5.** FFTG để MLLM nhìn ảnh rồi viết nội dung, ngược với nguyên tắc CompAnno: nội dung lấy từ recipe, LLM chỉ đọc text. Dùng FFTG cũng làm mất điểm mới N2. FFTG chỉ dùng làm ablation: chạy annotation kiểu FFTG trên một tập con CompSynth rồi chấm bằng `verify()`, để định lượng nhiễu của nhãn do MLLM viết.

## Đã chạy thử và chưa chạy thử

- **Đã chạy thử, trên mặt tổng hợp:** P1 phần gộp vùng và QC; P2 với A0–A5; P3 phần template, QA, verifier và lọc leakage; P4; P5; P6 lõi numpy. Bản demo sinh đủ lưới test: 2 frame × (1 real + 25 ô + 5 ô A0). Quét leakage sau lọc trên cả 9 split cho 0 lỗi.
- **Chưa chạy thử:** các wrapper RetinaFace, dlib, BiSeNet; A6 (SD inpainting); client LLM; wrapper torch `as_torch`. Lý do: máy chưa có FF++ và checkpoint; lúc chạy thử chưa dùng GPU (RTX 5060).
- **Tốc độ render** (CPU local, một luồng): A0 khoảng 12 ms, A1–A3 khoảng 10–19 ms, A5 khoảng 32 ms, A4 khoảng 50–75 ms mỗi ảnh.

## Quyết định khi code, cần xác nhận

Các mục dưới đây chưa có trong đề cương. Nếu giữ, cần ghi vào nhật ký thay đổi của đề cương.

1. **Vùng bảo vệ** (`PROTECT_REGIONS`). Khi render ô (r, a), M được nhân với (1 − mask mềm của các vùng eyes/nose/mouth/boundary khác r). Lý do: chạy demo không có bước này thì mask skin sau dilate + blur phủ kín mắt, mũi, miệng và boundary (o_r ≈ 1). Khi đó mọi ô skin×A_k thành sửa toàn mặt, phá ý nghĩa của lưới. Quy tắc chỉ phụ thuộc vùng, không phụ thuộc loại, nên ràng buộc 1 vẫn giữ. Hệ quả cần đo ở pilot: ô skin có thêm seam cố định quanh mắt, mũi, miệng.
2. **Chặn σ theo độ dày vùng:** σ thực dùng = min(σ_m, 0.5 × độ dày vùng). σ_m vẫn bốc từ U(1, 15) chung cho mọi loại. Lý do: boundary chỉ dày 6–12 px; với σ = 15 rồi chuẩn hóa theo max, mask loang ra gần cả mặt.
3. **Bốc lại xác định ở val/test.** Mẫu không đạt P4 (o_r của vùng đích < 0.3, hoặc PSNR ≥ 45 dB) được render lại với tag `subset#k`, tối đa 5 lần. Số lần thử ghi vào `L3.attempt`. Lý do: loại hẳn mẫu sẽ làm thủng lưới ghép cặp theo frame. Cái giá: bước PSNR hơi thiên về mẫu mạnh hơn, nên cần báo cáo tỉ lệ bốc lại theo từng ô.
4. **Few-shot paraphrase dạng khuyết** (`[ARTIFACT] on the [REGION]`). Đề cương ghi "few-shot chỉ lấy từ tổ hợp seen". Nhưng pool annotation dùng chung cho cả 9 split, và ô nào cũng unseen ở 3 split. Vì vậy không có ví dụ lexical nào an toàn cho mọi split.
5. **Leakage xử lý ở lúc nạp.** Annotation sinh một lần, không phụ thuộc split. `train_text_for_split` bỏ ảnh của ô unseen và bỏ mọi câu hoặc QA nhắc tới ô unseen, ví dụ lựa chọn sai trong câu contrast. `validate` kiểm lại bước lọc này trên cả 9 split.
6. **A0 trong P6.** Ở train thường, A0 nhận `y_art = −100`. Ở điều kiện I1, ảnh A0 nhận nhãn real với `y_art = 0` và cờ `is_a0 = 1`.
7. **A3:** biến thể super-resolution mới có hook (`artifacts.SR_FN`, `SR_P = 0`); chưa gắn Real-ESRGAN.

## Việc còn mở (cho pilot P0)

- `STRENGTH_RANGE` đang là [0, 1] cho mọi loại (`STRENGTH_CALIBRATED = False`). Cần hiệu chỉnh để ResNet-50 tham chiếu đạt AUC 0.80–0.90 trên từng loại.
- Ngưỡng QC (`QC_MIN_AREA`) và chỉ số lớp BiSeNet (`PARSING_CLASSES`) cần kiểm lại trên frame FF++ thật.
- Trên mặt tổng hợp, ô eyes/nose/mouth/boundary hay làm skin rơi vào nhãn `ignore` (0.05 ≤ o_r < 0.3). Cần đo tỉ lệ này trên FF++ bằng EDA.
- Chưa có probe shortcut (classifier thống kê toàn ảnh, probe chỉ nhìn dải biên) và classifier tách loại artifact. Đây là thí nghiệm pilot, không thuộc preprocessing.
