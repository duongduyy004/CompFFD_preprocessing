import shutil

import numpy as np
import pytest

from conftest import write_mp4
from compsynth_ff import video
from compsynth_ff.video import check_ffmpeg, count_frames, keep_evenly, read_frames, reencode_x264, select_candidates


def _frames(n):
    return [np.full((64, 64, 3), 10 * i, np.uint8) for i in range(n)]


def test_read_frames_exact_content(tmp_path):
    p = write_mp4(tmp_path / "v id.mp4", _frames(20))
    assert count_frames(p) == 20
    fr = read_frames(p, [0, 7, 19])
    assert abs(int(fr[7].mean()) - 70) <= 6 and abs(int(fr[19].mean()) - 190) <= 6
    with pytest.raises(IndexError):
        read_frames(p, [20])


def test_corrupt_file_raises(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"\x00" * 100)
    with pytest.raises(IOError):
        count_frames(p)


def test_candidates():
    c = select_candidates(300, 48)
    assert len(c) == 48 == len(set(c)) and c[0] == 0 and c[-1] == 299
    assert select_candidates(30, 48) == list(range(30))
    k = keep_evenly(list(range(0, 100, 2)), 32)
    assert len(k) == 32 and k == sorted(set(k)) and k[0] == 0 and k[-1] == 98
    assert keep_evenly(list(range(10)), 32) == list(range(10))


def test_check_ffmpeg_missing(monkeypatch):
    monkeypatch.setattr(video.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="ffmpeg"):
        check_ffmpeg()


def test_reencode_uses_passthrough(monkeypatch, tmp_path):
    seen = {}

    class R:
        returncode, stderr = 0, ""

    monkeypatch.setattr(video.shutil, "which", lambda _: "ffmpeg")
    monkeypatch.setattr(video.subprocess, "run", lambda cmd, **kw: seen.setdefault("cmd", cmd) and R())
    reencode_x264(tmp_path / "a.mp4", tmp_path / "b.mp4", 23)
    c = seen["cmd"]
    assert c[c.index("-fps_mode") + 1] == "passthrough" and c[c.index("-crf") + 1] == "23"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_reencode_same_length(tmp_path):
    src = write_mp4(tmp_path / "a b" / "s.mp4", _frames(15))
    dst = tmp_path / "a b" / "d.mp4"
    reencode_x264(src, dst, 23)
    assert count_frames(dst) == 15
