import json

from compsynth_ff.splits import METHODS, REGIONS, build, verify, write_splits

ALL_25 = sorted((r, m) for r in REGIONS for m in METHODS)


def test_full_grid_one_square():
    s, m = build(20261109, 1, [])
    assert len(s) == 5 and all(len(x["unseen"]) == 5 for x in s)
    assert verify(s, m) == []
    assert sorted(tuple(c) for x in s for c in x["unseen"]) == ALL_25


def test_two_squares_pair_at_most_once():
    s, m = build(20261109, 2, [])
    assert len(s) == 10 and verify(s, m) == []


def test_nt_empty_scenario():
    s, m = build(20261109, 2, [("eyes", "NT"), ("nose", "NT"), ("skin", "NT")])
    assert m["always_seen_methods"] == ["NT"] and m["n_holdable"] == 20 and verify(s, m) == []


def test_write_splits(tmp_path):
    s, m = build(20261109, 1, [])
    ps = write_splits(s, m, tmp_path)
    assert [p.name for p in ps] == [f"FF-0{i}.json" for i in range(1, 6)]
    j = json.loads(ps[0].read_text(encoding="utf-8"))
    assert j["split_id"] == "FF-01" and len(j["seen"]) == 20
