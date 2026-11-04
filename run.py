"""Điểm vào CLI khi đứng trong thư mục preprocessing/:  python run.py <lệnh> ...

Tương đương `python -m preprocessing.cli <lệnh> ...` chạy từ CompFFD/.
"""
import sys
from pathlib import Path

# Thay thư mục script (preprocessing/) bằng thư mục cha trên sys.path: import được package `preprocessing`,
# đồng thời tránh để các module bên trong (config, paths, tests, vllm/...) che tên thư viện khác.
sys.path[0] = str(Path(__file__).resolve().parent.parent)

from preprocessing.cli import main  # noqa: E402

if __name__ == "__main__":   # tiến trình con (spawn) nạp lại file này dưới tên __mp_main__ → không chạy main
    main()
