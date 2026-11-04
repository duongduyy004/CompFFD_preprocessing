"""Kiểm tra bất biến của preprocessing trên mặt tổng hợp (MINH HỌA).
    Trong preprocessing/:  python -m unittest tests.test_pipeline -v
    Trong CompFFD/:        python -m unittest preprocessing.tests.test_pipeline -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # thư mục chứa package preprocessing

import numpy as np

from preprocessing import config as C
from preprocessing.companno import (annotate, l4_template, mentions_cell, parse_text, train_text_for_split,
                                    verify)
from preprocessing.compsynth import Recipe, fixed_recipe, real_sample, render, target_ok
from preprocessing.loader import geometric_aug, postprocess, to_regionfactor
from preprocessing.splits import load_all_splits, load_split
from preprocessing.synthetic_face import synthetic_face

ONLINE = [a for a in C.ARTIFACTS if a != "A6"] + [C.CONTROL]


class TestCompSynth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.face = synthetic_face(7)

    def test_qc_and_regions(self):
        self.assertTrue(self.face.meta["qc"]["pass"], self.face.meta["qc"])
        self.assertEqual(set(np.unique(self.face.region_map)) - {0}, {1, 2, 3, 4, 5})

    def test_deterministic(self):
        rec = fixed_recipe(self.face.frame_id, "mouth", "A1", "test")
        a, b = render(self.face, rec), render(self.face, rec)
        self.assertTrue(np.array_equal(a.image, b.image))
        self.assertEqual(a.L3["params"], b.L3["params"])

    def test_outside_mask_untouched(self):
        for r in C.REGIONS:
            for a in ONLINE:
                s = render(self.face, fixed_recipe(self.face.frame_id, r, a, "test"))
                out = s.M == 0
                self.assertTrue(np.array_equal(s.image[out], self.face.image[out]), (r, a))

    def test_sigma_independent_of_type(self):
        """Ràng buộc 1: cùng seed → cùng σ_m cho mọi loại (σ không phụ thuộc artifact)."""
        sig = {a: render(self.face, Recipe(self.face.frame_id, "nose", a, 0.5, 123)).L3["mask"]["sigma_m"]
               for a in ONLINE}
        self.assertEqual(len(set(sig.values())), 1, sig)

    def test_protected_regions_pristine(self):
        for a in ONLINE:
            s = render(self.face, fixed_recipe(self.face.frame_id, "skin", a, "test"))
            for q in ("eyes", "nose", "mouth", "boundary"):
                self.assertEqual(s.L1[q], "pristine", (a, q, s.L3["o_r"]))

    def test_real(self):
        s = real_sample(self.face)
        self.assertEqual(set(s.L1.values()), {"pristine"})
        self.assertFalse(s.L2["mask_bin"].any())


class TestCompAnno(unittest.TestCase):
    def test_template_roundtrip_all_cells(self):
        rng = np.random.default_rng(0)
        for r, a in C.CELLS + C.CONTROL_CELLS:
            L1 = {q: (a if q == r else "pristine") for q in C.REGIONS}
            for b in C.STRENGTH_BINS:
                L3 = {"strength_bin": b}
                for _ in range(5):
                    t = l4_template("fake", L1, L3, rng)
                    ok, why = verify(t, "fake", L1, L3)
                    self.assertTrue(ok, (t, why))

    def test_verifier_rejects(self):
        L1 = {q: ("A1" if q == "mouth" else "pristine") for q in C.REGIONS}
        L3 = {"strength_bin": "moderate"}
        good = "This face is manipulated: a moderate blending seam on the mouth, while the eyes look natural."
        self.assertTrue(verify(good, "fake", L1, L3)[0], verify(good, "fake", L1, L3))
        for bad in ["This face is manipulated: a moderate blending seam on the nose.",          # sai vùng
                    "Manipulated: a moderate color mismatch on the mouth.",                      # sai loại
                    "Manipulated: a moderate blending seam on the mouth and the chin.",          # vùng ngoài lưới
                    "Manipulated: an obvious blending seam on the mouth.",                       # sai mức độ
                    "This face is not manipulated; a moderate blending seam on the mouth.",      # sai verdict
                    "Manipulated: a moderate blending seam on the mouth; the mouth is pristine."]:
            self.assertFalse(verify(bad, "fake", L1, L3)[0], bad)

    def test_list_continuation(self):
        p = parse_text("Fake. A subtle blending seam on the mouth, nose and eyes.")
        self.assertEqual(p.pairs, {("mouth", "A1"), ("nose", "A1"), ("eyes", "A1")})

    def test_leakage_filter(self):
        sp = load_split("S-bal-01")
        r, a = sp.unseen_cells()[0]
        seen_r, seen_a = next(c for c in sp.seen_cells() if c[0] == r)
        L1 = {q: (seen_a if q == seen_r else "pristine") for q in C.REGIONS}
        ann = annotate("fake", L1, {"strength_bin": "subtle"}, seed=1)
        ann["L6"].append({"type": "contrast", "q": f"Is the artifact on the {r} x or y?", "a": "x"})
        ann["L5"] = ["leak: " + l4_template("fake", {q: (a if q == r else "pristine") for q in C.REGIONS},
                                             {"strength_bin": "subtle"}, np.random.default_rng(0))]
        kept = train_text_for_split(ann, C.cell_name(seen_r, seen_a), sp)
        self.assertEqual(kept["L5"], [])
        for t in [kept["L4"]] + [q["q"] + " " + q["a"] for q in kept["L6"]]:
            for ur, ua in sp.unseen_cells():
                self.assertFalse(mentions_cell(t, ur, ua), t)
        self.assertIsNone(train_text_for_split(ann, C.cell_name(r, a), sp))   # ảnh ô unseen: bỏ hẳn


class TestSplitsAndLoader(unittest.TestCase):
    def test_splits(self):
        sps = load_all_splits()
        self.assertEqual(len(sps), 9)
        cnt = {C.cell_name(*c): sum(C.cell_name(*c) in s.unseen for s in sps) for c in C.CELLS}
        self.assertEqual(set(cnt.values()), {3})

    def test_loader_shapes(self):
        face = synthetic_face(8)
        s = next(x for x in (render(face, fixed_recipe(face.frame_id, "eyes", "A5", f"test#{k}"))
                             for k in range(10)) if target_ok(x))
        rng = np.random.default_rng(0)
        g = None
        while g is None:
            g = geometric_aug(s.image, s.L2["mask_bin"], s.region_map, rng)
        img, _ = postprocess(g[0], rng)
        d = to_regionfactor(img, g[1], g[2], s.L0, s.L1, s.pair)
        self.assertEqual(d["image"].shape, (3, C.IMG_SIZE, C.IMG_SIZE))
        self.assertEqual(d["region_w"].shape, (5, C.PATCH_GRID, C.PATCH_GRID))
        self.assertEqual(int(d["y_art"][0]), C.ARTIFACTS.index("A5") + 1)
        self.assertEqual(d["y_bin"], 1)


if __name__ == "__main__":
    unittest.main()
