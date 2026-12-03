import sys
import unittest
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class SeamGuideDetectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = fitz.open(ROOT / "examples" / "1767-ПП-19-22.pdf")
        cls.panels = []
        for page in cls.doc:
            image = core.load_page_image(page, dpi=200)
            x0, y0, x1, y1, _ = core.detect_map_panel(image)
            pad_x = max(2, round((x1 - x0) * 0.03))
            pad_y = max(2, round((y1 - y0) * 0.03))
            x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            x1, y1 = min(image.shape[1], x1 + pad_x), min(image.shape[0], y1 + pad_y)
            panel, _ = core._trim_edge_frame_lines(
                image[y0:y1, x0:x1].copy(),
                max_scan=max(14, int(min(y1 - y0, x1 - x0) * 0.06)),
            )
            cls.panels.append(panel)

    @classmethod
    def tearDownClass(cls):
        cls.doc.close()

    def test_dashed_guides_take_precedence_over_the_solid_frames(self):
        a = core._detect_seam_coordinate(self.panels[0], "up")
        b = core._detect_seam_coordinate(self.panels[1], "down")
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertEqual(a["detection_mode"], "dashed_guide_inset_from_frame")
        self.assertEqual(b["detection_mode"], "dashed_guide_inset_from_frame")
        # If both neighbouring sides contain a visible dashed seam, it is the
        # fragment boundary; the solid perimeter frame is only the fallback.
        accepted, reason = core._validate_seam_pair(
            a, b, minimap_delta=[803.6896551724, -1436.55],
            axis_size=self.panels[0].shape[0],
        )
        self.assertIsNotNone(accepted, reason)
        self.assertEqual(accepted["boundary_pair_type"], "dashed+dashed")


    def test_side_without_dashed_guide_uses_solid_outer_frame(self):
        panel = core.np.full((500, 700, 3), 255, dtype=core.np.uint8)
        core.cv2.line(panel, (0, 6), (699, 6), (35, 35, 35), 2)
        candidate = core._detect_seam_coordinate(panel, "up")
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["detection_mode"], "solid_frame_boundary")
        self.assertAlmostEqual(candidate["coordinate"], 6, delta=2)

    def test_dashed_to_solid_frame_boundary_pair_is_accepted(self):
        dashed = {
            "axis": "y", "coordinate": 100, "side": "down",
            "score": 0.72, "run_fraction": 0.78,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        solid = {
            "axis": "y", "coordinate": 5, "side": "up",
            "score": 0.90, "run_fraction": 0.90,
            "detection_mode": "solid_frame_boundary",
        }
        accepted, reason = core._validate_seam_pair(
            dashed, solid, minimap_delta=[0.0, 95.0], axis_size=500
        )
        self.assertIsNotNone(accepted, reason)
        self.assertEqual(accepted["boundary_pair_type"], "dashed+solid_frame")
        self.assertAlmostEqual(accepted["delta_px"], 95.0, delta=0.1)

    def test_dark_hatched_mode_accepts_strong_paired_guides_beyond_nonmetric_minimap_prior(self):
        # In the 17-sheet staggered topology, row spacing on the mini-map is
        # not metric.  Both printed dashed guides are continuous and reliable,
        # so the physical boundary must be allowed to overrule the rough prior.
        a = {
            "axis": "y", "coordinate": 1241, "side": "down",
            "score": 0.882, "run_fraction": 0.945,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        b = {
            "axis": "y", "coordinate": 26, "side": "up",
            "score": 0.879, "run_fraction": 0.944,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        accepted, reason = core._validate_seam_pair(
            a, b, minimap_delta=[0.0, 1286.4], axis_size=1340,
            allow_strong_prior_disagreement=True,
        )
        self.assertIsNotNone(accepted, reason)
        self.assertAlmostEqual(accepted["delta_px"], 1215.0, delta=0.1)
        self.assertTrue(accepted["mini_map_prior_override"])

    def test_dark_hatched_mode_accepts_moderate_partial_pair_when_both_sides_support_it(self):
        # This represents the weaker 14-17 edge: one page retains only part of
        # its dashed guide, but both sides still exceed the dedicated override
        # threshold and the graph solver can reconcile the edge with neighbours.
        a = {
            "axis": "y", "coordinate": 1245, "side": "down",
            "score": 0.534, "run_fraction": 0.474,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        b = {
            "axis": "y", "coordinate": 26, "side": "up",
            "score": 0.908, "run_fraction": 0.943,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        accepted, reason = core._validate_seam_pair(
            a, b, minimap_delta=[0.0, 1283.4], axis_size=1340,
            allow_strong_prior_disagreement=True,
        )
        self.assertIsNotNone(accepted, reason)
        self.assertAlmostEqual(accepted["delta_px"], 1219.0, delta=0.1)
        self.assertTrue(accepted["mini_map_prior_override"])

    def test_dark_hatched_mode_rejects_single_tangent_tick_far_from_prior(self):
        candidate = {
            "candidate_pairs_in_consensus": 1,
            "best_pair_difference_px": 25.5,
        }
        self.assertFalse(core._should_apply_seam_corner_match(candidate, seam_first_mode=True, tangent_axis_size=800))
        # The same evidence remains accepted by the legacy path.
        self.assertTrue(core._should_apply_seam_corner_match(candidate, seam_first_mode=False, tangent_axis_size=1200))

    def test_dark_hatched_mode_keeps_repeated_tangent_tick_consensus(self):
        candidate = {
            "candidate_pairs_in_consensus": 2,
            "best_pair_difference_px": 32.0,
        }
        self.assertTrue(core._should_apply_seam_corner_match(candidate, seam_first_mode=True, tangent_axis_size=1200))

    def test_dark_hatched_mode_keeps_single_tangent_tick_near_prior(self):
        candidate = {
            "candidate_pairs_in_consensus": 1,
            "best_pair_difference_px": 16.5,
        }
        self.assertTrue(core._should_apply_seam_corner_match(candidate, seam_first_mode=True, tangent_axis_size=1200))

    def test_dark_hatched_single_corner_tolerance_scales_with_render_resolution(self):
        candidate = {
            "candidate_pairs_in_consensus": 1,
            "best_pair_difference_px": 25.5,
        }
        self.assertFalse(core._should_apply_seam_corner_match(
            candidate, seam_first_mode=True, tangent_axis_size=800
        ))
        self.assertTrue(core._should_apply_seam_corner_match(
            candidate, seam_first_mode=True, tangent_axis_size=2000
        ))

    def test_dark_hatched_mode_still_rejects_short_weak_guide_pair(self):
        a = {
            "axis": "y", "coordinate": 1141, "side": "down",
            "score": 0.505, "run_fraction": 0.197,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        b = {
            "axis": "y", "coordinate": 27, "side": "up",
            "score": 0.850, "run_fraction": 0.944,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        accepted, reason = core._validate_seam_pair(
            a, b, minimap_delta=[0.0, 1230.1], axis_size=1340,
            allow_strong_prior_disagreement=True,
        )
        self.assertIsNone(accepted)
        self.assertIn("strong paired-guide override not met", reason)

    def test_vertical_seam_between_sheets_2_and_3_is_accepted(self):
        a = core._detect_seam_coordinate(self.panels[1], "right")
        b = core._detect_seam_coordinate(self.panels[2], "left")
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        accepted, reason = core._validate_seam_pair(
            a, b, minimap_delta=[1323.724137931, 541.65],
            axis_size=self.panels[1].shape[1],
        )
        self.assertIsNotNone(accepted, reason)
        self.assertEqual(accepted["axis"], "x")
        self.assertAlmostEqual(accepted["delta_px"], 1332, delta=3)


if __name__ == "__main__":
    unittest.main()


class RedOutlineDashedGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = fitz.open(ROOT / "examples" / "complex_red_outline_13_sheets.pdf")
        cls.raw_panels = {}
        cls.full_pages = {}
        for page_number in (2, 3, 4, 8):
            image = core.load_page_image(cls.doc[page_number - 1], dpi=120)
            cls.full_pages[page_number] = image
            x0, y0, x1, y1, found = core.detect_map_panel(image)
            if found:
                pad_x = max(2, round((x1 - x0) * 0.03))
                pad_y = max(2, round((y1 - y0) * 0.03))
                x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
                x1, y1 = min(image.shape[1], x1 + pad_x), min(image.shape[0], y1 + pad_y)
            cls.raw_panels[page_number] = image[y0:y1, x0:x1].copy()

    @classmethod
    def tearDownClass(cls):
        cls.doc.close()

    def test_pages_3_4_choose_inset_dash_guide_not_outer_frame(self):
        page3 = core._detect_seam_coordinate(self.raw_panels[3], "right")
        page4 = core._detect_seam_coordinate(self.raw_panels[4], "left")
        self.assertIsNotNone(page3)
        self.assertIsNotNone(page4)
        self.assertEqual(page3["detection_mode"], "dashed_guide_inset_from_frame")
        self.assertEqual(page4["detection_mode"], "dashed_guide_inset_from_frame")
        # Rendered at 120 DPI: each selected guide is roughly 11 px inside
        # the continuous perimeter frame, rather than on the frame itself.
        self.assertGreater(page3["frame_coordinate_px"] - page3["coordinate"], 6)
        self.assertGreater(page4["coordinate"] - page4["frame_coordinate_px"], 6)
        self.assertLess(page3["frame_coordinate_px"] - page3["coordinate"], 24)
        self.assertLess(page4["coordinate"] - page4["frame_coordinate_px"], 24)

    def test_bottom_edge_guide_is_recovered_from_full_page_when_crop_clips_it(self):
        for page_number in (3, 4):
            cropped = core._detect_seam_coordinate(self.raw_panels[page_number], "down")
            full_page = core._detect_seam_coordinate(self.full_pages[page_number], "down")
            self.assertIsNotNone(cropped)
            self.assertIsNotNone(full_page)
            self.assertEqual(full_page["detection_mode"], "dashed_guide_inset_from_frame")
            self.assertGreater(full_page["run_fraction"], 0.75)
            # The crop may end exactly at the seam: in that case its solid
            # frame fallback is a good positional proxy, while the full page
            # retains the actual dashed guide. The two positions should agree
            # after converting the page coordinate to the cropped viewport.
            image = self.full_pages[page_number]
            x0, y0, x1, y1, _ = core.detect_map_panel(image)
            local_full = float(full_page["coordinate"]) - float(y0)
            self.assertAlmostEqual(float(cropped["coordinate"]), local_full, delta=4.0)

    def test_page8_uses_deep_dashed_top_seam_not_outer_frame(self):
        page8 = core._detect_seam_coordinate(self.raw_panels[8], "up")
        self.assertIsNotNone(page8)
        self.assertEqual(page8["detection_mode"], "dashed_guide_inset_from_frame")
        self.assertGreater(page8["frame_to_guide_inset_px"], 80)
        self.assertLess(page8["frame_to_guide_inset_px"], 140)
        self.assertAlmostEqual(page8["coordinate"], 248.0, delta=4.0)

    def test_sheet2_upper_frame_aligns_to_sheet3_detached_short_tick(self):
        page2 = self.raw_panels[2]
        page3 = self.raw_panels[3]
        seam3 = core._detect_seam_coordinate(page3, "left")
        self.assertIsNotNone(seam3)
        ticks3 = core._detect_seam_corner_candidates(page3, "left", seam3)
        match = core._match_solid_frame_to_short_tick(
            page2, ticks3, frame_side="up", frame_trim_px=2.0,
            tick_panel_height=page3.shape[0],
        )
        self.assertIsNotNone(match)
        self.assertTrue(match["delta_px"] < -1100)
        self.assertAlmostEqual(match["tick_coordinate_px"], 1168.9, delta=4.0)
        accepted, reason = core._validate_frame_tick_against_minimap(
            match, expected_delta=-714.7, axis_size=1189
        )
        self.assertIsNone(accepted)
        self.assertIn("differs from mini-map bridge", reason)

    def test_pages_2_8_accept_weak_paired_seam_after_crop_origin_correction(self):
        page2 = core._detect_seam_coordinate(self.raw_panels[2], "down")
        page8 = core._detect_seam_coordinate(self.raw_panels[8], "up")
        self.assertIsNotNone(page2)
        self.assertIsNotNone(page8)
        accepted, reason = core._validate_seam_pair(
            page2, page8, minimap_delta=[0.0, 944.0],
            axis_size=self.raw_panels[2].shape[0],
        )
        self.assertIsNotNone(accepted, reason)
        self.assertEqual(accepted["axis"], "y")
        self.assertEqual(accepted["boundary_pair_type"], "dashed+dashed")
        self.assertAlmostEqual(accepted["delta_px"], 931.0, delta=4.0)


    def test_weak_8_9_vertical_boundary_pick_is_rejected_by_minimap_prior(self):
        page8 = {
            "axis": "x", "coordinate": 928, "side": "right",
            "score": 0.4549, "run_fraction": 0.3248,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        page9 = {
            "axis": "x", "coordinate": 93, "side": "left",
            "score": 0.7395, "run_fraction": 0.9233,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        accepted, reason = core._validate_seam_pair(
            page8, page9, minimap_delta=[795.85, 0.0], axis_size=990
        )
        self.assertIsNone(accepted)
        self.assertIn("boundary offset differs from mini-map prior", reason)

    def test_thirteen_sheet_minimap_has_two_edge_connected_groups(self):
        cells = [
            core.SheetBox(15, 15, 67, 88, "1"),
            core.SheetBox(170, 238, 68, 88, "2"),
            core.SheetBox(238, 178, 68, 88, "3"),
            core.SheetBox(308, 178, 67, 88, "4"),
            core.SheetBox(378, 178, 68, 92, "5"),
            core.SheetBox(32, 327, 70, 90, "6"),
            core.SheetBox(102, 327, 68, 90, "7"),
            core.SheetBox(172, 328, 68, 88, "8"),
            core.SheetBox(240, 270, 67, 88, "9"),
            core.SheetBox(308, 270, 68, 88, "10"),
            core.SheetBox(33, 418, 67, 88, "11"),
            core.SheetBox(102, 418, 68, 88, "12"),
            core.SheetBox(172, 418, 68, 88, "13"),
        ]
        groups = core._sheet_connected_components(cells)
        self.assertEqual([[cells[i].label for i in group] for group in groups],
                         [["1"], [str(n) for n in range(2, 14)]])
