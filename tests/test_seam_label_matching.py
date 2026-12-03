import sys
import unittest
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class SeamLabelMatchingTest(unittest.TestCase):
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
            panel = image[y0:y1, x0:x1].copy()
            panel, _ = core._trim_edge_frame_lines(
                panel, max_scan=max(14, int(min(panel.shape[:2]) * 0.06))
            )
            cls.panels.append(panel)

    @classmethod
    def tearDownClass(cls):
        cls.doc.close()

    def _match(self, a, b, side_a, side_b):
        seam_a = core._detect_seam_coordinate(self.panels[a - 1], side_a)
        seam_b = core._detect_seam_coordinate(self.panels[b - 1], side_b)
        return core._estimate_seam_label_translation(
            self.panels[a - 1], self.panels[b - 1], side_a, side_b, seam_a, seam_b
        )

    def test_sheet_1_2_aligns_two_row_sheet_labels_and_seam_caption(self):
        match = self._match(1, 2, "up", "down")
        self.assertIsNotNone(match)
        self.assertGreaterEqual(match["inliers"], 10)
        self.assertLess(match["rms_residual_px"], 2.0)
        # Horizontal seam labels are trusted only for vertical displacement.
        self.assertEqual(core._seam_label_measurement_axis("up"), 1)
        self.assertEqual(match["measured_axis"], "y")
        self.assertAlmostEqual(match["raw_sift_delta_diagnostic_only"][1], -1409.1, delta=4.0)

    def test_sheet_2_3_vertical_annotation_block_constrains_only_x(self):
        match = self._match(2, 3, "right", "left")
        self.assertIsNotNone(match)
        self.assertGreaterEqual(match["inliers"], 10)
        self.assertLess(match["rms_residual_px"], 2.0)
        self.assertEqual(core._seam_label_measurement_axis("right"), 0)
        self.assertEqual(match["measured_axis"], "x")
        self.assertAlmostEqual(match["raw_sift_delta_diagnostic_only"][0], 1332.5, delta=4.0)
        # The raw 2-D descriptor estimate is diagnostic only; Y is not trusted.


if __name__ == "__main__":
    unittest.main()
