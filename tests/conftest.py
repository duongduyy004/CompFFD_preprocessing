import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def write_mp4(path, frames, fps=25):
    """Ghi danh sách frame BGR uint8 thành mp4 (mp4v). Dùng cho test (MINH HỌA)."""
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise IOError(f"Không mở được VideoWriter cho {path}")
    for f in frames:
        vw.write(f)
    vw.release()
    return path


def draw_label_face(size=336, mouth_h=12, glasses=False, scale=1.0):
    """Bản đồ nhãn CelebAMask-HQ vẽ tay, căn theo TEMPLATE_336 (MINH HỌA)."""
    import cv2
    import numpy as np

    from compsynth_ff.align import TEMPLATE_336

    lab = np.zeros((size, size), np.uint8)
    (exl, eyl), (exr, eyr), (nx, ny), (mlx, mly), (mrx, mry) = TEMPLATE_336
    cx, cy = (exl + exr) / 2, (eyl + mly) / 2
    cv2.ellipse(lab, (int(cx), int(cy)), (int(62 * scale), int(85 * scale)), 0, 0, 360, 1, -1)  # skin
    for (ex, ey), brow, eye in (((exl, eyl), 2, 4), ((exr, eyr), 3, 5)):
        cv2.ellipse(lab, (int(ex), int(ey - 14)), (14, 3), 0, 0, 360, brow, -1)
        cv2.ellipse(lab, (int(ex), int(ey)), (10, 5), 0, 0, 360, eye, -1)
    cv2.ellipse(lab, (int(nx), int(ny - 10)), (16, 26), 0, 0, 360, 10, -1)  # nose ~0.5×0.8 eye_dist
    my = int((mly + mry) / 2)
    cv2.ellipse(lab, (int((mlx + mrx) / 2), my - mouth_h // 4), (int((mrx - mlx) / 2), max(2, mouth_h // 4)), 0, 0, 360, 12, -1)
    cv2.ellipse(lab, (int((mlx + mrx) / 2), my + mouth_h // 4), (int((mrx - mlx) / 2), max(2, mouth_h // 4)), 0, 0, 360, 13, -1)
    if glasses:
        for ex, ey in ((exl, eyl), (exr, eyr)):
            cv2.rectangle(lab, (int(ex - 18), int(ey - 20)), (int(ex + 18), int(ey + 9)), 6, -1)
    return lab


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    from synth import make_synth_ffpp

    root = tmp_path_factory.mktemp("synth")
    make_synth_ffpp(root)
    return root


def make_cfg(root, out, **kw):
    from compsynth_ff.config import Config

    return Config(data_root=Path(root) / "data", out_root=Path(out), splits_dir=Path(root) / "splits", **kw)


def fake_reenc(src, dst, crf):
    """Encode lại bằng mp4v của OpenCV thay cho x264 (máy dev không có ffmpeg)."""
    from compsynth_ff.video import count_frames, read_frames

    n = count_frames(src)
    fr = read_frames(src, range(n))
    write_mp4(dst, [fr[i] for i in range(n)])


def pytest_addoption(parser):
    parser.addoption("--run-gpu", action="store_true", default=False, help="chạy test cần model thật/GPU")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-gpu"):
        return
    skip = pytest.mark.skip(reason="cần --run-gpu")
    for it in items:
        if "gpu" in it.keywords:
            it.add_marker(skip)
