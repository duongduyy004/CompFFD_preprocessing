import json

import numpy as np

from synth import FakeDetector, FakeParser, make_synth_ffpp, render_face_frame
from compsynth_ff.parsing import EYES, MOUTH, NOSE
from compsynth_ff.video import count_frames, read_frames


def test_synth_layout(tmp_path):
    make_synth_ffpp(tmp_path)
    d = tmp_path / "data"
    assert (d / "original/000.mp4").exists()
    assert not list((d / "FaceShifter").glob("005_*.mp4"))
    assert count_frames(next((d / "NeuralTextures").glob("001_*.mp4"))) == 40
    assert count_frames(d / "original/000.mp4") == 60
    sp = json.loads((tmp_path / "splits/val.json").read_text())
    assert sorted(p[0] for p in sp) == ["002", "003"]


def test_fake_detector_matches_truth(tmp_path):
    t = make_synth_ffpp(tmp_path)
    img = read_frames(tmp_path / "data/original/000.mp4", [5])[5]
    d = FakeDetector().detect(img)
    assert len(d) == 1 and np.abs(d[0].kps - t.kps("000", 5)).max() < 3


def test_fake_detector_sees_second_face(tmp_path):
    make_synth_ffpp(tmp_path)
    img = read_frames(tmp_path / "data/original/002.mp4", [3])[3]
    assert len(FakeDetector().detect(img)) == 2


def test_fake_parser_labels():
    img, geo = render_face_frame("000", 0, return_geometry=True)
    lab = FakeParser().parse([img])[0]
    assert lab[geo["eye_l"]] in EYES and lab[geo["nose"]] in NOSE and lab[geo["mouth"]] in MOUTH
    assert lab[2, 2] == 0 and lab[geo["cheek"]] == 1
