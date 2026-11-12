import numpy as np

from compsynth_ff.composite import item_seed, jpeg, jpeg_bytes


def _img(seed, h=64, w=64):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_jpeg_changes_but_keeps_shape():
    a = _img(4)
    b = jpeg(a, 75)
    assert b.shape == a.shape and b.dtype == np.uint8 and not (a == b).all()


def test_jpeg_bytes_is_jpeg():
    assert jpeg_bytes(_img(5), 90)[:2] == b"\xff\xd8"


def test_item_seed_deterministic():
    assert item_seed("003", "7", "0", "aug") == item_seed("003", "7", "0", "aug")
    assert item_seed("003", "7", "0", "aug") != item_seed("003", "8", "0", "aug")
