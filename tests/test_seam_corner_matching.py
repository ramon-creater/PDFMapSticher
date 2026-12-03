import sys
import unittest
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class SeamCornerMatchingTest(unittest.TestCase):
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

    def _match(self, a, b, side_a, side_b, minimap_delta):
        seam_a = core._detect_seam_coordinate(self.panels[a - 1], side_a)
        seam_b = core._detect_seam_coordinate(self.panels[b - 1], side_b)
        ca = core._detect_seam_corner_candidates(self.panels[a - 1], side_a, seam_a)
        cb = core._detect_seam_corner_candidates(self.panels[b - 1], side_b, seam_b)
        tangent_axis = 0 if side_a in {"up", "down"} else 1
        axis_size = self.panels[a - 1].shape[1] if tangent_axis == 0 else self.panels[a - 1].shape[0]
        return core._match_seam_corner_pair(ca, cb, side_a, minimap_delta, axis_size)

    def test_sheet_1_2_corner_ticks_define_only_x(self):
        match = self._match(1, 2, "up", "down", [803.689655, -1436.55])
        self.assertIsNotNone(match)
        self.assertEqual(match["tangent_axis"], "x")
        # The 0.1.11 estimate (~795 px) was caused by matching text strokes.
        # Colour-supported boundary-corner candidates return ~768.7 px,
        # within 2 px of the prior 0.1.10 reference measurement (~770.35 px).
        self.assertAlmostEqual(match["delta_px"], 768.7, delta=2.0)
        self.assertTrue(match["colour_filter_used"])

    def test_sheet_2_3_corner_ticks_define_only_y(self):
        match = self._match(2, 3, "right", "left", [1323.724, 541.65])
        self.assertIsNotNone(match)
        self.assertEqual(match["tangent_axis"], "y")
        self.assertAlmostEqual(match["delta_px"], 549.0, delta=1.0)
        self.assertLess(match["difference_from_prior_px"], 15.0)


if __name__ == "__main__":
    unittest.main()
