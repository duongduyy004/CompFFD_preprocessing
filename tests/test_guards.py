import pandas as pd
import pytest

from compsynth_ff.guards import LeakageError, assert_seen, assert_subset, assert_val_only


def test_guards_raise():
    with pytest.raises(LeakageError):
        assert_subset("test", {"train"}, "TrainDataset")
    with pytest.raises(LeakageError):
        assert_val_only(pd.DataFrame({"subset": ["val", "train"]}), "tau")
    with pytest.raises(LeakageError):
        assert_seen(("eyes", "NT"), {("mouth", "NT")})


def test_guards_pass():
    assert_subset("train", {"train"}, "x")
    assert_val_only(pd.DataFrame({"subset": ["val"]}), "tau")
    assert_seen(("mouth", "NT"), {("mouth", "NT")})
