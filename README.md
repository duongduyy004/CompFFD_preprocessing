# Preprocessing CompFFD (P1–P6)

Code này hiện thực Mục 2 của `../compositional_generalization_proposal.md`. Chi tiết lấy từ bản đầy đủ `../compositional_generalization_proposal.before_rewrite_2026-10-28.md`, Mục 3.2–3.4.

## Cấu trúc

| File | Giai đoạn | Nội dung |
|---|---|---|
| `config.py` | — | Lưới 5 vùng × 6 loại + A0, các ngưỡng (o_r, L2, PSNR), phân phối σ_m, tham số P6 |
| `splits.py` | — | Đọc `compffd_splits/S-bal-*.json` (trong repo), tra seen/unseen theo `pair` và theo toàn bộ nhãn L1 (`train_ok`); đọc split video chuẩn của FF++ |
| `p1_face.py` | P1 | Lấy frame, RetinaFace, căn 336, landmark 81, BiSeNet, gộp 5 vùng không chồng lấp, QC (diện tích, yaw), cache `face_db/*.npz` |
| `artifacts.py` | P2 | Primitive A0–A6. Cường độ chuẩn hóa s ∈ [0,1] được ánh xạ sang tham số gốc |
| `compsynth.py` | P2 | Recipe → ảnh fake + L0–L3 trong cùng một lời gọi. Mask mềm, vùng bảo vệ, o_r |
| `companno.py` | P3 | L4 template, L6 hỏi–đáp, L5 (LLM paraphrase qua endpoint vLLM), verifier parse ngược, lọc leakage theo split |
| `validate.py` | P4 | Schema, khớp ảnh–nhãn, PSNR trong mask, khớp giữa các tầng, identity rời nhau, quét text, trùng lặp, overlay cho người kiểm |
| `storage.py` | P5 | Manifest (Parquet nếu có `pyarrow`, nếu không thì JSONL), mask PNG, ảnh PNG cho val/test, dataset card |
| `loader.py` | P6 | Train online: real:fake 1:1, fake chia đều các ô seen, có điều kiện I1 (`rho_a0`). Val/test offline (`cells` bắt buộc ghi rõ; `"seen"` cho val). Adapter cho RegionFactor và MLLM |
| `synthetic_face.py` | — | Mặt vẽ bằng hình học, **MINH HỌA**, chỉ dùng để chạy thử khi chưa có FF++ |
| `paths.toml` | — | **Đường dẫn dataset, checkpoint, LLM, output**; mỗi khóa có comment đầy đủ |
| `paths.py` | — | Đọc `paths.toml`, resolve đường dẫn tương đối |
| `render_run.py` | P2–P5 | Render một subset bằng nhiều tiến trình CPU (A0–A5, real); A6 chạy ở tiến trình chính (GPU); kết quả không phụ thuộc số tiến trình |
| `smoke_run.py` | P1–P5 | Chạy thử nhỏ trên FF++ thật (mặc định 10 ảnh: 4 train, 3 val, 3 test), bỏ L5; output riêng ở `output.root/smoke` |
| `cli.py` | — | Các lệnh `paths`, `p1`, `render`, `validate`, `demo` |
| `tests/test_pipeline.py` | — | 22 test bất biến |

## Chạy

**Bước 1: khai báo đường dẫn.** Điền `paths.toml`, hoặc chép thành `paths.local.toml` (đã gitignore, được ưu tiên đọc trước) rồi điền bản local. Đường dẫn tương đối tính từ thư mục gốc repo; các khóa trong `[output]` tính từ `output.root` (mặc định `CompFFD/data`). Kiểm tra bằng:

```bash
python cli.py paths      # in đường dẫn đã resolve, đánh dấu [có] / [CHƯA CÓ]
```

**Bước 2: chạy.** Mọi lệnh chạy từ thư mục gốc repo (`./`). Cờ dòng lệnh ghi đè giá trị trong file; `--paths <file>` dùng file cấu hình khác.

```bash
python -m unittest tests.test_pipeline -v              # 22 test, ~4 s
python cli.py demo                                      # MINH HỌA: P1(gộp vùng)→P6 trên 6 mặt tổng hợp → output.demo

# Khi đã có FF++ và checkpoint (cần GPU):
python smoke_run.py                                    # chạy thử P1→P5 không LLM trên 10 ảnh → output.root/smoke
python cli.py p1                                       # → output.face_db
python cli.py render --subset test --a6                # → output.compsynth
python cli.py render --subset val  --a6 --include-a0
python cli.py render --subset train_pool --per-frame 12 --a6
python cli.py validate
```

**Cài thư viện (một lượt, đã cố định version).** Máy train là **Windows**, dùng Python 3.12 (onnxruntime-gpu chưa có wheel cho 3.15).

```powershell
py install 3.12                         # hoặc cài Python 3.12 từ python.org
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install --no-deps -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import torch, onnxruntime as o; o.preload_dlls(); print(o.get_available_providers())"   # nên có CUDAExecutionProvider
```

| File | Dùng cho |
|---|---|
| `requirements.in` | Các gói dùng trực tiếp, đã pin version. Sửa file này khi muốn đổi version |
| `requirements.txt` | Lock **Windows**: 60 gói, tải ~2,5 GB. torch `2.14.1+cu132` + torchvision `0.29.1+cu132` (CUDA 13.2, hỗ trợ RTX 5060). Không có gói `nvidia-*` |
| `requirements-linux.txt` | Lock Linux/WSL2: 78 gói, cùng nguồn `requirements.in` (trên Linux torch tự kéo các gói `nvidia-*`) |
| `requirements-llm.in` / `requirements-llm.txt` | vLLM để sinh L5. **Chỉ chạy trong WSL2, venv riêng** |

- Hai lock được sinh bằng `uv pip compile`; lệnh sinh ghi ở đầu mỗi file. Cả hai đã dry-run cài thành công trên đúng platform; chưa cài thật.
- **Phải dùng `--no-deps`.** `insightface` khai báo phụ thuộc `onnxruntime` bản CPU; nếu để pip tự cài, bản CPU sẽ đè lên `onnxruntime-gpu`. Hai lock đã bỏ bản CPU và liệt kê đủ các gói còn lại.
- **dlib:** dùng `dlib-bin`, là wheel dựng sẵn, vẫn `import dlib` như bình thường. Không cần Visual Studio Build Tools hay CMake.
- **CUDA cho onnxruntime (Windows):** dùng lại DLL CUDA/cuDNN đi kèm wheel torch, không tải thêm 7 gói `nvidia-*` (~1,17 GB). Điều kiện: torch và onnxruntime-gpu cùng CUDA 13, và `import torch` trước `onnxruntime` (cơ chế có sẵn, ghi trong docstring `onnxruntime.preload_dlls`); P1 tự làm việc này. Nếu onnxruntime vẫn không dùng được CUDA, RetinaFace chạy trên CPU (kết quả như nhau, chậm hơn; tốc độ chưa đo), P1 in cảnh báo và ghi `detector_provider` vào `face_db/index.json`. Chưa chạy thử trên máy train. Driver NVIDIA phải hỗ trợ CUDA 13.
- **torchvision:** `model.py` của BiSeNet import torchvision, nên lock có `torchvision 0.29.1+cu132`. Bản này phát hành cùng torch 2.14.1, nên torch được hạ từ 2.15.0 xuống 2.14.1.
- **SD inpainting (A6):** chỉ tải trọng số fp16 (`variant="fp16"`), pin `[models].sd_inpaint_revision`, tắt safety checker (có thể trả ảnh đen cho ảnh mặt). Unet + text encoder + VAE bản fp16 khoảng 2,1 GB; nếu diffusers vẫn tải safety checker dù đã tắt thì thêm 0,6 GB (chưa kiểm chứng).
- **Train trên Windows với `DataLoader(num_workers > 0)`:** đặt vòng train trong `if __name__ == "__main__":`, và gọi `ds.set_epoch(e)` trước khi tạo iterator ở mỗi epoch (`as_torch` trả về `TorchWrap`, pickle được).
- **LLM cho L5:** dùng vLLM trong WSL2 trên chính máy train. Xem mục "LLM cho annotation (L5)" bên dưới.
- Chỉ chạy unit test hoặc `demo` (không cần GPU) thì chỉ cần `numpy`, `scipy`, `opencv-python`, và `pyarrow` (tùy chọn).

## LLM cho annotation (L5)

**Đã chốt: vLLM + `Qwen/Qwen2.5-7B-Instruct-AWQ`**, chạy trong WSL2 trên chính máy train (RTX 5060 16 GB). Revision được pin ở `b25037543e9394b818fdfca67ab2a00ecc7dd641`. Lý do: vLLM có continuous batching và prefix caching, nên thông lượng cao hơn hẳn Ollama hoặc transformers khi phải sinh hàng trăm nghìn câu ngắn. vLLM không chạy native trên Windows, nhưng chạy trong WSL2 thì GPU gần như không mất hiệu năng. Từ Windows vẫn gọi được vào qua `localhost`.

**Cài và chạy** (trong terminal WSL):
```bash
bash vllm/setup_wsl.sh   # một lần: venv ~/.venv-llm + requirements-llm.txt
bash vllm/serve.sh       # mỗi lần render; render kèm --a6 thì: GPU_UTIL=0.45 bash vllm/serve.sh
```
Sau đó chạy `render` trên Windows như bình thường. `paths.toml` đã đặt sẵn `url`, `model`, `revision` và `concurrency = 32`.

- `render` gọi `GET /models` trước khi chạy. Nếu server chưa bật hoặc đang phục vụ model khác, lệnh báo lỗi kèm hướng dẫn. Muốn bỏ L5 cho một lượt thì thêm `--no-llm`.
- **Tham số sampling được gửi tường minh** trong mọi request, khớp với `generation_config.json` của model: `temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.05, max_tokens 120`, `n = 3`, kèm seed riêng cho từng mẫu. Vì vậy kết quả không phụ thuộc vào giá trị mặc định của server. Toàn bộ thông tin này cùng model, revision và hash của prompt được ghi vào mục `L5.llm` trong `p4_<subset>.json`.
- **Song song:** `[llm].concurrency` request chạy cùng lúc (đặt bằng `--llm-concurrency`), trong khi CPU vẫn render mẫu kế tiếp. Kết quả không phụ thuộc số luồng; đã kiểm tra với server giả, 1 luồng và 16 luồng cho L5 giống hệt nhau. Nên tăng dần trong khoảng 16–64 cho đến khi số mẫu/s trong log L5 không tăng nữa.
- **Lỗi request** được thử lại 3 lần (chờ 2, 4, rồi 8 s). Nếu vẫn lỗi thì mẫu đó có `L5 = []` và được đếm vào `L5.errors`; lượt render không dừng.
- **VRAM:** `serve.sh` mặc định cho vLLM dùng `GPU_UTIL=0.85`. Khi render kèm `--a6`, SD inpainting dùng chung GPU, nên hạ xuống 0.45. Không sinh L5 cùng lúc với lúc train.
- `MODEL` và `REVISION` trong `serve.sh` phải trùng với `[llm].model` và `[llm].revision` trong `paths.toml`. Nếu đổi model, revision hoặc tham số sampling thì phải sinh lại toàn bộ L5 và tăng `COMPSYNTH_VERSION`.
- **Ngoại lệ:** nếu MLLM được đánh giá thuộc họ Qwen thì đổi sang `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (khoảng 6 GB), để model paraphrase khác họ với MLLM và MLLM không được lợi vì quen văn phong khi đo γ_explain.
- Trước khi chạy toàn bộ, thử khoảng 1.000 mẫu (`render --limit 30`) rồi xem `L5.keep_rate` và `L5.reasons` trong `p4_<subset>.json`.
- **Không dùng FFTG (arXiv 2502.20698) làm nguồn L5.** FFTG để MLLM nhìn ảnh rồi tự viết nội dung, ngược với nguyên tắc của CompAnno (nội dung lấy từ recipe, LLM chỉ đọc text) và làm mất điểm mới N2. FFTG chỉ dùng làm ablation: chạy annotation kiểu FFTG trên một tập con CompSynth rồi chấm bằng `verify()`, để định lượng nhiễu của nhãn do MLLM viết.

## Render nhiều tiến trình

`render` chia frame cho `[run].render_workers` tiến trình CPU, mặc định 8, đổi bằng `--workers`. Mỗi tiến trình render ô A0–A5 và mẫu real, chạy P4, rồi ghi ảnh/mask.

- **A6** chỉ chạy ở tiến trình chính, vì GPU chỉ giữ một bản model SD; phần này chạy song song với các tiến trình CPU. L5 cũng do tiến trình chính gửi lên vLLM.
- **Kết quả không phụ thuộc số tiến trình.** Đã kiểm tra trên mặt tổng hợp: 1 và 8 tiến trình cho manifest và ảnh trùng từng byte, cả khi có A6 (dùng inpainter giả).
- **Tốc độ đo trên máy train** (12 luồng, 64 frame test, chưa gồm A6):

  | Số tiến trình | ms/mẫu | Nhanh hơn 1 tiến trình |
  |---|---|---|
  | 1 | 39 | 1,0× |
  | 4 | 15 | 2,6× |
  | 8 | 11 | 3,7× |
  | 11 | 11 | 3,5× |

  Với số mẫu nhỏ, thời gian khởi động tiến trình chiếm phần lớn: mỗi tiến trình mất 1–2 s để import thư viện.
- Trên Windows, tiến trình con được tạo bằng spawn. Vì vậy phải chạy qua `python cli.py`, hoặc từ một script có `if __name__ == "__main__":`. Không chạy được bằng code dán vào stdin.

## Đã chạy thử và chưa chạy thử

- **Đã chạy thử, trên mặt tổng hợp:** P1 phần gộp vùng và QC; P2 với A0–A5; P3 phần template, QA, verifier và lọc leakage; P4; P5; P6 lõi numpy. Bản demo sinh đủ lưới test: 2 frame × (1 real + 25 ô + 5 ô A0). Quét leakage sau lọc trên cả 9 split cho 0 lỗi.
- **Chưa chạy thử:** các wrapper RetinaFace, dlib, BiSeNet; A6 (SD inpainting); client LLM; wrapper torch `as_torch`. Lý do: máy chưa có FF++ và checkpoint; lúc chạy thử chưa dùng GPU (RTX 5060).
- **Tốc độ render** (CPU local, một luồng): A0 khoảng 12 ms, A1–A3 khoảng 10–19 ms, A5 khoảng 32 ms, A4 khoảng 50–75 ms mỗi ảnh.

## Quyết định khi code, cần xác nhận

Các mục dưới đây chưa có trong đề cương. Nếu giữ, cần ghi vào nhật ký thay đổi của đề cương.

1. **Vùng bảo vệ** (`PROTECT_REGIONS`, từ v1.1 gồm cả skin). Khi render ô (r, a), M được nhân với (1 − mask mềm của mọi vùng khác r). v1.0 không bảo vệ skin; review đo trên mặt tổng hợp (MINH HỌA) thấy mask của eyes/nose/mouth/boundary tràn sang skin ở 53–70% mẫu, tức A_k hiện trên skin, có thể là ô unseen. Hệ quả của v1.1 cần đo ở pilot: ô ngoài skin có seam theo biên vùng. Lý do: chạy demo không có bước này thì mask skin sau dilate + blur phủ kín mắt, mũi, miệng và boundary (o_r ≈ 1). Khi đó mọi ô skin×A_k thành sửa toàn mặt, phá ý nghĩa của lưới. Quy tắc chỉ phụ thuộc vùng, không phụ thuộc loại, nên ràng buộc 1 vẫn giữ. Hệ quả cần đo ở pilot: ô skin có thêm seam cố định quanh mắt, mũi, miệng.
2. **Chặn σ theo độ dày vùng:** σ thực dùng = min(σ_m, 0.5 × độ dày vùng). σ_m vẫn bốc từ U(1, 15) chung cho mọi loại. Lý do: boundary chỉ dày 6–12 px; với σ = 15 rồi chuẩn hóa theo max, mask loang ra gần cả mặt.
3. **Bốc lại xác định ở val/test.** Mẫu không đạt P4 (o_r của vùng đích < 0.3, hoặc PSNR ≥ 45 dB) được render lại với tag `subset#k`, tối đa 5 lần. Số lần thử ghi vào `L3.attempt`. Lý do: loại hẳn mẫu sẽ làm thủng lưới ghép cặp theo frame. Cái giá: bước PSNR hơi thiên về mẫu mạnh hơn, nên cần báo cáo tỉ lệ bốc lại theo từng ô.
4. **Few-shot paraphrase dạng khuyết** (`[ARTIFACT] on the [REGION]`). Đề cương ghi "few-shot chỉ lấy từ tổ hợp seen". Nhưng pool annotation dùng chung cho cả 9 split, và ô nào cũng unseen ở 3 split. Vì vậy không có ví dụ lexical nào an toàn cho mọi split.
5. **Leakage xử lý ở lúc nạp.** Annotation sinh một lần, không phụ thuộc split. `train_text_for_split` bỏ ảnh của ô unseen và bỏ mọi câu hoặc QA nhắc tới ô unseen, ví dụ lựa chọn sai trong câu contrast. `validate` kiểm lại bước lọc này trên cả 9 split.
8. **Lọc leakage trên mọi vùng artifact chạm tới, không chỉ trên ô đích** (sửa sau review 04/11/2026). Mẫu bị bỏ nếu một vùng có nhãn A_k **hoặc `ignore`** (0.05 ≤ o_r < 0.3, loại = loại của recipe) thuộc ô unseen (`CompSplit.train_ok(L1, pair)`). Áp ở train online, pool A6, text MLLM và `CompFFDEval(cells="seen")`. Với mục 1 (bảo vệ cả skin), trường hợp này hầu như không còn xảy ra; bộ lọc giữ làm lưới an toàn. Train online chọn ô **một lần** rồi chỉ bốc lại frame + recipe của ô đó, nên fake vẫn chia đều các ô seen. `validate` tính lại các ô bị chạm từ số đo o_r trong L3 (đường khác với L1 mà bộ lọc đọc), kiểm text L4/L5 bằng verifier và QA L6 bằng regex từ điển đồng nghĩa; lỗi thì exit 1, chưa có `train_pool` thì exit 2.
9. **A6 inpaint đúng vùng M > 0** (sửa sau review). Trước đây SD chỉ inpaint vùng đích nới 4 px, trong khi M rộng hơn tới khoảng 3σ_m; dải giữa hai mask mang dấu vết VAE và resize 336→512→336 (giống A3). Nay M được dựng trước artifact, mask SD = vùng M > `SUPPORT_EPS` (nới 1 px), và ngoài mask SD giữ nguyên pixel gốc.
10. **A1: alpha nằm trong I'** (sửa sau review). Trước đây ảnh được ghép bằng M·alpha còn nhãn tính trên M. Nay I' = alpha·nguồn + (1 − alpha)·I, ghép bằng M như mọi loại; ảnh fake không đổi (cùng công thức), nhưng `Sample.M` giờ trùng với mask tính nhãn.
11. **A5 không dùng warp lật tam giác** (sửa sau review). Nếu sau 5 lần giảm d vẫn lật thì báo `ArtifactFailed`; render (val/test) và train online bốc lại recipe. `disp_px` ghi đúng d đã dùng.
6. **A0 trong P6.** Ở train thường, A0 nhận `y_art = −100`. Ở điều kiện I1, ảnh A0 nhận nhãn real với `y_art = 0` và cờ `is_a0 = 1`.
7. **A3:** biến thể super-resolution mới có hook (`artifacts.SR_FN`, `SR_P = 0`); chưa gắn Real-ESRGAN.

## Việc còn mở (cho pilot P0)

- `STRENGTH_RANGE` đang là [0, 1] cho mọi loại (`STRENGTH_CALIBRATED = False`). Cần hiệu chỉnh để ResNet-50 tham chiếu đạt AUC 0.80–0.90 trên từng loại.
- Ngưỡng QC (`QC_MIN_AREA`) và chỉ số lớp BiSeNet (`PARSING_CLASSES`) cần kiểm lại trên frame FF++ thật.
- Trên mặt tổng hợp, ô eyes/nose/mouth/boundary hay làm skin rơi vào nhãn `ignore` (0.05 ≤ o_r < 0.3). Cần đo tỉ lệ này trên FF++ bằng EDA.
- Chưa có probe shortcut (classifier thống kê toàn ảnh, probe chỉ nhìn dải biên) và classifier tách loại artifact. Đây là thí nghiệm pilot, không thuộc preprocessing.
