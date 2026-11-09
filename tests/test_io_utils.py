import cv2
import numpy as np
import pandas as pd

from compsynth_ff.io_utils import read_png, write_json_atomic, write_parquet_atomic, write_png


def test_atomic_png_roundtrip_path_with_space(tmp_path):
    p = tmp_path / "a b" / "x.png"
    arr = np.arange(30, dtype=np.uint8).reshape(5, 6)
    write_png(p, arr)
    assert (read_png(p, cv2.IMREAD_UNCHANGED) == arr).all()
    assert not list(p.parent.glob("*.tmp*"))


def test_parquet_and_json(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "h": [[1, 2], [3, 4]]})
    write_parquet_atomic(df, tmp_path / "d" / "f.parquet")
    assert pd.read_parquet(tmp_path / "d" / "f.parquet")["a"].tolist() == [1, 2]
    write_json_atomic({"x": 1}, tmp_path / "j.json")
    assert (tmp_path / "j.json").read_text(encoding="utf-8").strip().startswith("{")
