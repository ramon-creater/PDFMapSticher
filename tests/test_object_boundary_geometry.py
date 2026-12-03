import sys
import unittest
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class ObjectBoundaryGeometryTests(unittest.TestCase):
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
                panel, max_scan=max(14, int(min(y1 - y0, x1 - x0) * 0.06))
            )
            cls.panels.append(panel)

    @classmethod
    def tearDownClass(cls):
        cls.doc.close()

    def test_sheet_1_2_uses_two_object_boundaries_for_x(self):
        seam_a = core._detect_seam_coordinate(self.panels[0], "up")
        seam_b = core._detect_seam_coordinate(self.panels[1], "down")
        label = core._estimate_seam_label_translation(
            self.panels[0], self.panels[1], "up", "down", seam_a, seam_b
        )
        self.assertIsNotNone(label)
        # Horizontal seam labels constrain only Y. Project the corresponding
        # seam guide on page 2 before measuring the coloured object boundaries.
        seam_b = {
            **seam_b,
            "coordinate": float(seam_a["coordinate"] - label["raw_sift_delta_diagnostic_only"][1]),
            "axis": "y",
            "side": "down",
            "projected_from_paired_label_axis": True,
        }
        match = core._estimate_object_boundary_geometry_translation(
            self.panels[0], self.panels[1], "up", "down", seam_a, seam_b,
            [803.689655, -1436.55],
        )
        self.assertIsNotNone(match)
        self.assertEqual(match["axis"], "x")
        self.assertEqual(match["applied"], False)  # Applied by the layout estimator.
        self.assertEqual(len(match["individual_boundary_deltas_px"]), 2)
        self.assertAlmostEqual(match["delta_px"], 763.0, delta=1.5)
        self.assertLess(match["boundary_delta_dispersion_px"], 7.0)
        self.assertLess(match["boundary_spacing_difference_px"], 7.0)
        self.assertLess(max(match["slope_differences"]), 0.02)
        self.assertGreater(match["confidence"], 0.55)


if __name__ == "__main__":
    unittest.main()
