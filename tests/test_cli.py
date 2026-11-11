import json
import os
from pathlib import Path

import pytest

from compsynth_ff import cli, video
from compsynth_ff.cli import build_parser, main
from compsynth_ff.runinfo import write as write_runinfo

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


def _cfg_file(tmp_path):
    p = tmp_path / "c.yaml"
    txt = EXAMPLE.read_text(encoding="utf-8").replace("F:/DeepFakeData/compsynth_ff", (tmp_path / "out").as_posix())
    p.write_text(txt, encoding="utf-8")
    return p


def test_cli_parses_all_commands():
    for cmd in ["extract", "select", "realign", "export-raw", "build-aug", "qc", "smoke"]:
        assert build_parser().parse_args([cmd, "--config", "x.yaml"]).cmd == cmd
    for gone in ("text", "render"):
        with pytest.raises(SystemExit):
            build_parser().parse_args([gone, "--config", "x.yaml"])
    a = build_parser().parse_args(["select", "--config", "x.yaml", "--adopt-legacy", "--force"])
    assert a.adopt_legacy and a.force


def test_extract_stops_without_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(video.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit) as e:
        main(["extract", "--config", str(_cfg_file(tmp_path))])
    assert e.value.code != 0


@pytest.mark.parametrize("cmd", ["realign", "export-raw", "build-aug"])
def test_gpu_steps_stop_without_ffmpeg(monkeypatch, tmp_path, cmd):
    monkeypatch.setattr(video.shutil, "which", lambda _: None)
    with pytest.raises(SystemExit) as e:
        main([cmd, "--config", str(_cfg_file(tmp_path))])
    assert e.value.code != 0


def test_runinfo(tmp_path):
    from compsynth_ff.config import load_config

    cfg = load_config(_cfg_file(tmp_path))
    p = write_runinfo(cfg, "extract")
    j = json.loads(p.read_text(encoding="utf-8"))
    assert j["stages"]["extract"]["config_hash"] and "numpy" in j["stages"]["extract"]["versions"]


def test_runinfo_smoke_uses_extract_hash(tmp_path):
    from compsynth_ff.config import load_config, stage_hash

    cfg = load_config(_cfg_file(tmp_path))
    j = json.loads(write_runinfo(cfg, "smoke").read_text(encoding="utf-8"))
    assert j["stages"]["smoke"]["config_hash"] == stage_hash(cfg, "extract")  # smoke chạy extract


@pytest.mark.gpu
def test_real_models_one_frame():
    root = os.environ.get("FFPP_ROOT")
    if not root:
        pytest.skip("đặt FFPP_ROOT")
    from compsynth_ff.align import RetinaFaceDetector, similarity_to_template, warp
    from compsynth_ff.parsing import BiSeNetParser
    from compsynth_ff.video import read_frames

    img = read_frames(Path(root) / "original" / "000.mp4", [0])[0]
    dets = RetinaFaceDetector().detect(img)
    assert len(dets) >= 1
    # BiSeNet chạy trên crop đã căn (như extract), không chạy trên nguyên frame
    main = max(dets, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
    crop = warp(img, similarity_to_template(main.kps), 336)
    lab = BiSeNetParser().parse([crop])[0]
    assert lab.shape == (336, 336)
    assert (lab == 1).mean() > 0.05 and (lab == 10).mean() > 0.005  # skin, nose
