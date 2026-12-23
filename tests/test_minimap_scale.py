import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import SheetBox, _estimate_minimap_scale


class MiniMapScaleTests(unittest.TestCase):
    def setUp(self):
        self.cells = [
            SheetBox(0, 0, 50, 40, "1"),
            SheetBox(50, 0, 50, 40, "2"),
            SheetBox(100, 0, 50, 40, "3"),
        ]

    @staticmethod
    def _panels(dimensions):
        return [np.empty((height, width, 3), dtype=np.uint8) for height, width in dimensions]

    def test_scale_uses_reference_page_when_its_crop_is_consistent(self):
        panels = self._panels([
            (1000, 800),
            (1020, 820),
            (1040, 840),
        ])
        scale_x, scale_y = _estimate_minimap_scale(panels, self.cells)
        self.assertAlmostEqual(scale_x, 16.0, places=6)
        self.assertAlmostEqual(scale_y, 25.0, places=6)

    def test_scale_falls_back_to_cross_page_median_for_reference_crop_outlier(self):
        panels = self._panels([
            (600, 500),
            (1000, 800),
            (1020, 820),
        ])
        scale_x, scale_y = _estimate_minimap_scale(panels, self.cells)
        self.assertAlmostEqual(scale_x, 16.0, places=6)
        self.assertAlmostEqual(scale_y, 25.0, places=6)

    def test_scale_falls_back_per_axis_independently(self):
        panels = self._panels([
            (600, 800),
            (1000, 820),
            (1020, 840),
        ])
        scale_x, scale_y = _estimate_minimap_scale(panels, self.cells)
        # X uses the valid reference-page width; Y falls back to the median.
        self.assertAlmostEqual(scale_x, 16.0, places=6)
        self.assertAlmostEqual(scale_y, 25.0, places=6)


if __name__ == "__main__":
    unittest.main()
