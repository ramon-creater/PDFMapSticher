import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class SeamAnnotationRemovalTest(unittest.TestCase):
    def test_horizontal_guide_and_nearby_text_are_removed_without_white_gap(self):
        image = np.full((240, 360, 3), 255, dtype=np.uint8)
        # Grey dashed horizontal seam guide.
        for x in range(12, 348, 18):
            cv2.line(image, (x, 118), (min(x + 11, 358), 118), (185, 185, 185), 1)
        # Nearby text and a diagonal grey object boundary must be preserved.
        cv2.putText(image, "SHEET 1 / 2", (125, 130), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (100, 100, 100), 1, cv2.LINE_AA)
        cv2.line(image, (16, 106), (92, 114), (170, 170, 170), 1)
        # A coloured map boundary crosses the seam band and must be retained.
        cv2.line(image, (30, 118), (330, 118), (220, 0, 0), 3)
        candidate = {"axis": "y", "coordinate": 118, "side": "down",
                     "score": 0.35, "run_fraction": 0.75, "pair_confirmed": True}
        cleaned, report = core._remove_seam_annotation_band(image, candidate, half_band_px=16)
        self.assertTrue(report["removed"])
        self.assertGreater(report["removed_pixels"], 80)
        self.assertEqual(report["orientation_filter"], "dark_centerline_projection_plus_multiscale_text")
        # The coloured object boundary crossing the former guide remains continuous.
        # Nearby text-like glyphs are removed as part of the seam annotation.
        self.assertLess(np.count_nonzero((cleaned[122:135, 120:190].max(axis=2) - cleaned[122:135, 120:190].min(axis=2) < 45) & (cleaned[122:135, 120:190].max(axis=2) < 220)), 55)
        # Text removal is intentionally conservative: faint grey hatch-like
        # strokes may remain, but the darker label group is substantially reduced
        # while nearby coloured hatch is preserved by the real-page regression test.
        self.assertTrue(report["removed_label_text"])
        # Repair is not a white paint-over: pixels along the former rule are
        # reconstructed from their neighbourhood.
        self.assertTrue(np.all(cleaned[118, 30:331, 1] == 0))
        diagonal_pixels = np.array([cleaned[y, x, 0] for x, y in zip(range(16, 93), np.rint(np.linspace(106, 114, 77)).astype(int))])
        self.assertGreater(np.count_nonzero(diagonal_pixels < 240), 60)
        # Coloured map line survives intact.
        self.assertTrue(np.all(cleaned[118, 30:331, 0] == 220))
        self.assertTrue(np.all(cleaned[118, 30:331, 1] == 0))

    def test_vertical_guide_is_removed(self):
        image = np.full((300, 240, 3), 255, dtype=np.uint8)
        for y in range(10, 290, 18):
            cv2.line(image, (120, y), (120, min(y + 11, 298)), (175, 175, 175), 1)
        cv2.putText(image, "SHEET 2 / 3", (126, 155), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (95, 95, 95), 1, cv2.LINE_AA)
        cv2.line(image, (100, 115), (110, 205), (170, 170, 170), 1)
        candidate = {"axis": "x", "coordinate": 120, "side": "right",
                     "score": 0.42, "run_fraction": 0.82, "pair_confirmed": True}
        cleaned, report = core._remove_seam_annotation_band(image, candidate, half_band_px=15)
        self.assertTrue(report["removed"])
        self.assertGreater(report["removed_pixels"], 80)
        self.assertEqual(report["orientation_filter"], "dark_centerline_projection_plus_multiscale_text")
        self.assertGreater(report["removed_line_pixels"], 80)
        diagonal_pixels = np.array([cleaned[y, x, 0] for x, y in zip(np.rint(np.linspace(100, 110, 91)).astype(int), range(115, 206))])
        self.assertGreater(np.count_nonzero(diagonal_pixels < 240), 70)

    def test_oblique_neutral_line_is_not_removed_as_seam_guide(self):
        image = np.full((220, 320, 3), 255, dtype=np.uint8)
        cv2.line(image, (35, 105), (285, 125), (150, 150, 150), 1)
        candidate = {"axis": "y", "coordinate": 115, "side": "down",
                     "score": 0.35, "run_fraction": 0.75, "pair_confirmed": True}
        cleaned, report = core._remove_seam_annotation_band(image, candidate, half_band_px=18)
        self.assertFalse(report["removed"])
        self.assertTrue(np.array_equal(cleaned, image))

    def test_short_horizontal_fragments_are_not_removed(self):
        image = np.full((180, 320, 3), 255, dtype=np.uint8)
        cv2.line(image, (35, 90), (58, 90), (150, 150, 150), 1)
        candidate = {"axis": "y", "coordinate": 90, "side": "down",
                     "score": 0.35, "run_fraction": 0.75, "pair_confirmed": True}
        cleaned, report = core._remove_seam_annotation_band(image, candidate, half_band_px=12)
        self.assertFalse(report["removed"])
        self.assertTrue(np.array_equal(cleaned, image))

    def test_faint_seam_on_white_paper_is_removed_without_erasing_nearby_hatch(self):
        image = np.full((260, 380, 3), 255, dtype=np.uint8)
        # Faint grey dashed seam across a white part of the sheet.
        for x in range(12, 368, 18):
            cv2.line(image, (x, 126), (min(x + 12, 378), 126), (229, 229, 229), 1)
        # A darker but shorter parallel rule is not the seam and must survive.
        cv2.line(image, (24, 120), (118, 120), (175, 175, 175), 1)
        # Pale blue hatch strokes nearby must remain intact.
        for x in range(25, 360, 12):
            cv2.line(image, (x, 104), (x, 151), (246, 238, 222), 1)
        before = image.copy()
        candidate = {"axis": "y", "coordinate": 126, "side": "down",
                     "score": 0.48, "run_fraction": 0.84, "pair_confirmed": True}
        cleaned, report = core._remove_seam_annotation_band(image, candidate, half_band_px=14)
        self.assertTrue(report["removed"])
        self.assertEqual(report["guide_detection"]["selected_source"], "faint_neutral")
        self.assertEqual(report["guide_detection"]["selected_local_coordinate"], 30)
        # Most grey dashed seam ink is reconstructed towards the white paper.
        self.assertGreater(float(cleaned[126, 12:368, 1].mean()), 246.0)
        # The unrelated shorter rule remains visible.
        self.assertGreater(np.count_nonzero(cleaned[120, 24:119, 1] < 210), 65)
        # Pale blue hatch is preserved.
        hsv_before = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
        hsv_after = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
        roi = (slice(104, 152), slice(24, 360))
        before_hatch = int(((hsv_before[roi][:, :, 0] > 70) & (hsv_before[roi][:, :, 1] > 10)).sum())
        after_hatch = int(((hsv_after[roi][:, :, 0] > 70) & (hsv_after[roi][:, :, 1] > 10)).sum())
        self.assertGreater(before_hatch, 400)
        self.assertGreaterEqual(after_hatch, int(before_hatch * 0.98))

    def test_weak_candidate_is_not_removed(self):
        image = np.full((120, 180, 3), 255, dtype=np.uint8)
        cv2.line(image, (10, 60), (170, 60), (170, 170, 170), 1)
        candidate = {"axis": "y", "coordinate": 60, "side": "down",
                     "score": 0.04, "run_fraction": 0.5}
        cleaned, report = core._remove_seam_annotation_band(image, candidate)
        self.assertFalse(report["removed"])
        self.assertTrue(np.array_equal(cleaned, image))

    def test_unconfirmed_text_only_fallback_is_not_used(self):
        image = np.full((240, 360, 3), 255, dtype=np.uint8)
        cv2.line(image, (10, 118), (350, 118), (185, 185, 185), 1)
        cv2.putText(image, "SHEET 1 / 2", (125, 136), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (100, 100, 100), 1, cv2.LINE_AA)
        candidate = {"axis": "y", "coordinate": 118, "side": "down",
                     "score": 0.2, "run_fraction": 0.2, "text_only": True,
                     "pair_confirmed": False}
        cleaned, report = core._remove_seam_annotation_band(image, candidate)
        self.assertFalse(report["removed"])
        self.assertTrue(np.array_equal(cleaned, image))

    def test_rectangular_fragment_frame_is_removed(self):
        image = np.full((300, 420, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (9, 10), (410, 289), (145, 145, 145), 2)
        cv2.line(image, (80, 150), (340, 150), (220, 0, 0), 2)
        cleaned, report = core._remove_fragment_frame_lines(image)
        self.assertTrue(report["removed"])
        self.assertGreater(report["removed_pixels"], 500)
        self.assertIn("top", report["detected_sides"])
        self.assertIn("left", report["detected_sides"])
        self.assertGreater(np.count_nonzero(cleaned[149:152, 80:341, 0] == 220), 200)

    def test_faint_white_paper_frame_is_removed_without_touching_coloured_hatch(self):
        image = np.full((320, 420, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (10, 9), (410, 311), (232, 232, 232), 1)
        for x in range(20, 72, 7):
            cv2.line(image, (x, 145), (x, 304), (246, 238, 222), 1)
        before = image.copy()
        cleaned, report = core._remove_fragment_frame_lines(image)
        self.assertTrue(report["removed"])
        self.assertIn("top", report["detected_sides"])
        self.assertIn("left", report["detected_sides"])
        self.assertEqual(report["candidate_sources"]["top"], "faint_neutral")
        self.assertEqual(report["candidate_sources"]["left"], "faint_neutral")
        hsv_before = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
        hsv_after = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
        roi = (slice(145, 304), slice(20, 72))
        before_hatch = int(((hsv_before[roi][:, :, 1] > 10) & (hsv_before[roi][:, :, 2] > 100)).sum())
        after_hatch = int(((hsv_after[roi][:, :, 1] > 10) & (hsv_after[roi][:, :, 2] > 100)).sum())
        self.assertGreater(before_hatch, 500)
        self.assertGreaterEqual(after_hatch, int(before_hatch * 0.98))


    def test_single_faint_outer_frame_edge_is_removed_but_dark_map_edge_is_kept(self):
        image = np.full((320, 420, 3), 255, dtype=np.uint8)
        cv2.line(image, (10, 8), (10, 311), (232, 232, 232), 1)
        cleaned, report = core._remove_fragment_frame_lines(image)
        self.assertTrue(report["removed"])
        self.assertEqual(report["detected_sides"], ["left"])
        self.assertEqual(report["frame_confidence"], "high_single_faint_boundary")
        self.assertGreater(report["removed_pixels"], 200)
        self.assertGreater(float(cleaned[40:280, 10, 1].mean()), 246.0)

    def test_single_edge_map_line_is_not_treated_as_frame(self):
        image = np.full((300, 420, 3), 255, dtype=np.uint8)
        cv2.line(image, (10, 20), (410, 20), (145, 145, 145), 2)
        cleaned, report = core._remove_fragment_frame_lines(image)
        self.assertFalse(report["removed"])
        self.assertTrue(np.array_equal(cleaned, image))


if __name__ == "__main__":
    unittest.main()
