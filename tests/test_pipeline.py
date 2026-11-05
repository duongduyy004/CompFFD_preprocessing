"""Kiểm tra bất biến của preprocessing trên mặt tổng hợp (MINH HỌA).
Chạy từ thư mục gốc repo:  python -m unittest tests.test_pipeline -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # thư mục gốc repo

import numpy as np

import config as C
from companno import annotate, l4_template, mentions_cell, parse_text, train_text_for_split, verify
from compsynth import Recipe, fixed_recipe, real_sample, render, target_ok
from loader import geometric_aug, postprocess, to_regionfactor
from splits import load_all_splits, load_split
from synthetic_face import synthetic_face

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
        kept = train_text_for_split(ann, C.cell_name(seen_r, seen_a), sp, L1)
        self.assertEqual(kept["L5"], [])
        for t in [kept["L4"]] + [q["q"] + " " + q["a"] for q in kept["L6"]]:
            for ur, ua in sp.unseen_cells():
                self.assertFalse(mentions_cell(t, ur, ua), t)
        self.assertIsNone(train_text_for_split(ann, C.cell_name(r, a), sp, L1))   # ảnh ô unseen: bỏ hẳn
        ur, ua = next(c for c in sp.unseen_cells() if c[0] != seen_r)
        spill = {**L1, ur: ua}                   # ô đích seen nhưng mask tràn → nhãn có ô unseen
        self.assertTrue(sp.train_ok(L1, C.cell_name(seen_r, seen_a)))
        self.assertFalse(sp.train_ok(spill, C.cell_name(seen_r, seen_a)))
        self.assertIsNone(train_text_for_split(ann, C.cell_name(seen_r, seen_a), sp, spill))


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


class TestReviewFixes(unittest.TestCase):
    """Các lỗi tìm được khi review code 04/11/2026."""

    @classmethod
    def setUpClass(cls):
        cls.face = synthetic_face(11)
        cls.sp = load_split("S-bal-01")

    def test_train_online_never_labels_unseen(self):
        import tempfile
        from pathlib import Path
        from loader import CompFFDTrain
        with tempfile.TemporaryDirectory() as d:
            for i in range(3):
                synthetic_face(200 + i, subset="train").save(Path(d))
            fids = sorted(p.stem for p in Path(d).glob("*.npz"))
            tr = CompFFDTrain(Path(d), fids, self.sp, seed=1, epoch_len=60)
            outs = [tr[i] for i in range(len(tr))]
        n_fake = 0
        for o in outs:                                   # kiểm trên nhãn đầu ra y_art, không dùng lại bộ lọc
            for r, y in zip(C.REGIONS, o["y_art"].tolist()):
                if 1 <= y <= len(C.ARTIFACTS):
                    n_fake += 1
                    self.assertNotIn(C.cell_name(r, C.ARTIFACTS[y - 1]), self.sp.unseen, o["pair"])
        self.assertGreater(n_fake, 0)

    def _seen_unseen_same_type(self):
        """(ô seen, ô unseen) cùng loại, khác vùng — ca mask tràn gây leakage."""
        return next(((sr, a), (ur, a)) for sr, a in self.sp.seen_cells() for ur, b in self.sp.unseen_cells()
                    if a == b and ur != sr)

    def _row(self, L1, o_r, seen_cell, L6=()):
        return {"id": "x", "L0": "fake", "L1": L1, "split_tag": {"pair": C.cell_name(*seen_cell)},
                "recipe": {"artifact": seen_cell[1]}, "L3": {"o_r": o_r},
                "source": {"identity": "001"}, "L4": "", "L5": [], "L6": list(L6)}

    def test_ignore_region_counts_as_touch(self):
        (sr, a), (ur, _) = self._seen_unseen_same_type()
        L1 = {q: "pristine" for q in C.REGIONS}
        L1.update({sr: a, ur: "ignore"})               # 0.05 ≤ o_r < 0.3: có artifact trên ô unseen
        self.assertFalse(self.sp.train_ok(L1, C.cell_name(sr, a)))
        L1[ur] = "pristine"
        self.assertTrue(self.sp.train_ok(L1, C.cell_name(sr, a)))

    def test_hygiene_counts_label_spill(self):
        from validate import check_split_hygiene, hygiene_ok
        (sr, a), (ur, _) = self._seen_unseen_same_type()
        o_r = {q: 0.0 for q in C.REGIONS}
        o_r.update({sr: 0.8, ur: 0.1})
        L1 = {q: "pristine" for q in C.REGIONS}
        L1.update({sr: a, ur: "ignore"})
        h = check_split_hygiene({"train_pool": [self._row(L1, o_r, (sr, a))]}, [self.sp])
        self.assertEqual(h["label_spill_dropped"], {"S-bal-01/train_pool": 1})
        self.assertEqual(h["label_leaks_after_filter"], {})
        self.assertTrue(hygiene_ok(h))
        # L1 lệch với o_r (bộ lọc đọc L1 nên cho qua) → kiểm tra theo o_r phải bắt được
        L1[ur] = "pristine"
        h = check_split_hygiene({"train_pool": [self._row(L1, o_r, (sr, a))]}, [self.sp])
        self.assertEqual(h["label_leaks_after_filter"], {"S-bal-01/train_pool": 1})
        self.assertFalse(hygiene_ok(h))

    def test_hygiene_qa_regex_independent(self):
        import validate
        from validate import check_split_hygiene
        (sr, a), (ur, ua) = self._seen_unseen_same_type()
        L1 = {q: "pristine" for q in C.REGIONS}
        L1[sr] = a
        o_r = {q: (0.8 if q == sr else 0.0) for q in C.REGIONS}
        from companno import ARTIFACT_SYN, REGION_SYN
        qa = {"type": "contrast", "q": f"Is there {ARTIFACT_SYN[ua][1]} on the {REGION_SYN[ur][1]}?", "a": "no"}
        prev = validate.qa_mentions_cell
        validate.qa_mentions_cell = lambda q, r, x: False          # giả lập bộ lọc QA bị lỗi
        import companno
        prev_c = companno.qa_mentions_cell
        companno.qa_mentions_cell = validate.qa_mentions_cell
        try:
            h = check_split_hygiene({"train_pool": [self._row(L1, o_r, (sr, a), [qa])]}, [self.sp])
        finally:
            validate.qa_mentions_cell, companno.qa_mentions_cell = prev, prev_c
        self.assertEqual(h["qa_regex_leaks"], {"S-bal-01": 1})

    def test_protect_keeps_mask_off_other_regions(self):
        for r in ("eyes", "nose", "mouth", "boundary"):
            for art in ("A1", "A2", "A3", "A4"):
                s = render(self.face, fixed_recipe(self.face.frame_id, r, art, "test"))
                for q in C.REGIONS:
                    if q != r:
                        self.assertLess(s.L3["o_r"][q], C.O_R_NEG, (r, art, q, s.L3["o_r"]))

    def test_retry_keeps_cell(self):
        import tempfile
        from pathlib import Path
        from loader import CompFFDTrain
        with tempfile.TemporaryDirectory() as d:
            synthetic_face(300, subset="train").save(Path(d))
            fids = [p.stem for p in Path(d).glob("*.npz")]
            tr = CompFFDTrain(Path(d), fids, self.sp, seed=3, epoch_len=30)
            cells, orig = [], tr._draw

            def spy(rng, cell):
                cells.append(cell)
                if len(cells) % 3:                     # 2/3 lần bốc bị coi là hỏng → phải bốc lại CÙNG ô
                    raise __import__("artifacts").ArtifactFailed("giả lập")
                return orig(rng, cell)
            for i in range(len(tr)):
                n0 = len(cells)
                tr._draw = spy
                tr[i]
                self.assertEqual(len(set(cells[n0:])), 1, cells[n0:])

    def test_eval_cells_required_and_filtered(self):
        from loader import CompFFDEval
        with self.assertRaises(TypeError):
            CompFFDEval([], ".", ".", self.sp)
        sr, sa = self.sp.seen_cells()[0]
        ur, ua = next(c for c in self.sp.unseen_cells() if c[0] != sr)
        clean = {q: "pristine" for q in C.REGIONS}
        clean[sr] = sa
        rows = [{"L0": "fake", "L1": clean, "split_tag": {"pair": C.cell_name(sr, sa)}},
                {"L0": "fake", "L1": {**clean, ur: ua}, "split_tag": {"pair": C.cell_name(sr, sa)}},
                {"L0": "fake", "L1": {**clean, sr: "pristine", ur: ua}, "split_tag": {"pair": C.cell_name(ur, ua)}}]
        self.assertEqual(len(CompFFDEval(rows, ".", ".", self.sp, cells="seen")), 1)
        self.assertEqual(len(CompFFDEval(rows, ".", ".", self.sp, cells="unseen")), 1)

    def test_a6_outside_support_untouched(self):
        import artifacts
        prev = artifacts.INPAINTER
        noise = lambda img, m, st, seed: np.random.default_rng(seed).uniform(0, 255, img.shape).astype(np.float32)
        artifacts.INPAINTER = noise                      # đổi cả ảnh, như VAE decode + resize
        try:
            for r in C.REGIONS:
                s = render(self.face, fixed_recipe(self.face.frame_id, r, "A6", "test"))
                out = s.M <= C.SUPPORT_EPS
                self.assertTrue(np.array_equal(s.image[out], self.face.image[out]), r)
                self.assertGreater(int((s.image != self.face.image).any(-1).sum()), 0, r)
        finally:
            artifacts.INPAINTER = prev

    def test_a1_label_mask_is_blend_mask(self):
        s = render(self.face, fixed_recipe(self.face.frame_id, "mouth", "A1", "test"))
        self.assertTrue(np.array_equal(s.L2["mask_bin"], s.M > C.L2_BIN_THR))
        self.assertTrue(np.array_equal(s.image[s.M == 0], self.face.image[s.M == 0]))

    def test_a5_fails_instead_of_folding(self):
        import artifacts
        from artifacts import ArtifactFailed
        prev = artifacts._tri_area
        calls = [0]

        def flipped(pts, tris):                          # lần đầu (src) dương, mọi lần sau (dst) đều lật
            calls[0] += 1
            a = np.abs(prev(pts, tris))
            return a if calls[0] == 1 else -a
        artifacts._tri_area = flipped
        try:
            with self.assertRaises(ArtifactFailed):
                render(self.face, fixed_recipe(self.face.frame_id, "nose", "A5", "test"))
        finally:
            artifacts._tri_area = prev


if __name__ == "__main__":
    unittest.main()
