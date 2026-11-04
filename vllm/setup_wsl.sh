#!/usr/bin/env bash
# Dựng môi trường vLLM trong WSL2 (Ubuntu) trên máy train — chạy MỘT lần. CHƯA CHẠY THỬ.
#
#   Trong WSL:  bash /mnt/d/deepfake-llm/CompFFD/preprocessing/vllm/setup_wsl.sh
#
# Yêu cầu: WSL2 + driver NVIDIA trên Windows hỗ trợ CUDA 13 (KHÔNG cài driver NVIDIA bên trong WSL;
# WSL dùng driver của Windows). Venv đặt trong hệ thống file của WSL ($HOME) để nạp nhanh, không đặt ở /mnt/d.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$HOME/.venv-llm}"

echo "== GPU nhìn từ WSL"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
  || { echo "LỖI: nvidia-smi không chạy trong WSL. Cập nhật driver NVIDIA trên Windows và WSL (wsl --update)."; exit 1; }

echo "== Python 3.12 + venv"
if ! command -v python3.12 >/dev/null; then
  sudo apt-get update && sudo apt-get install -y python3.12 python3.12-venv
fi
python3.12 -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip

echo "== Cài vLLM (lock đầy đủ, version cố định)"
pip install -r "$HERE/../requirements-llm.txt"

python - <<'PY'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "KHÔNG THẤY GPU")
PY
echo "== Xong. Bật server: bash $HERE/serve.sh"
