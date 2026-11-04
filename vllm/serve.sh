#!/usr/bin/env bash
# Bật vLLM server phục vụ L5 (chạy trong WSL2; Windows gọi http://localhost:8000/v1). CHƯA CHẠY THỬ.
#
#   Trong WSL:  bash /mnt/d/deepfake-llm/CompFFD/preprocessing/vllm/serve.sh
#   Khi render kèm --a6 (SD inpainting cùng GPU 16 GB):  GPU_UTIL=0.45 bash .../serve.sh
#
# MODEL và REVISION phải trùng [llm].model và [llm].revision trong paths.toml. Đổi model/revision thì
# phải sinh lại toàn bộ L5 và tăng COMPSYNTH_VERSION.
set -euo pipefail

MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
REVISION="b25037543e9394b818fdfca67ab2a00ecc7dd641"   # commit Hugging Face, lấy ngày 04/11/2026
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.85}"        # phần VRAM vLLM giữ (weights ~5.5 GB + KV cache); 0.45 khi chạy chung SD
MAX_LEN="${MAX_LEN:-2048}"          # prompt L5 (system + few-shot + L4) + 120 token đầu ra << 2048
VENV="${VENV:-$HOME/.venv-llm}"

# shellcheck disable=SC1091
source "$VENV/bin/activate"
# Cache model trong hệ thống file WSL (nhanh hơn /mnt/d). Đổi bằng HF_HOME nếu ổ WSL không đủ chỗ (~6 GB).
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

exec vllm serve "$MODEL" \
  --revision "$REVISION" \
  --tokenizer-revision "$REVISION" \
  --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-prefix-caching \
  --seed 0
# --enable-prefix-caching: mọi request dùng chung system prompt + few-shot → chỉ tính phần đó một lần.
# Seed của từng mẫu gửi trong request (OpenAICompatLLM), nên --seed ở đây chỉ là mặc định cho request thiếu seed.
