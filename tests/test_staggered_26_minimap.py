import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import auto_detect_minimap_mapping


class Staggered26MiniMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "staggered_26_sheet_minimap.pdf"

    def test_recognizes_26_sheet_staggered_grid_at_processing_resolutions(self):
        for dpi in (96, 120, 200):
            with self.subTest(dpi=dpi):
                result = auto_detect_minimap_mapping(str(self.pdf), 1, 1, dpi=dpi)
                self.assertEqual(result["method"], "dark_hatched_staggered_grid")
                self.assertEqual(result["minimap_cell_count"], 26)
                self.assertEqual(result["grid_row_counts"], [3, 3, 4, 3, 4, 4, 3, 2])
                self.assertEqual(result["active_cell_indices"], [0])
                self.assertEqual(result["page_sheet_numbers"], [1])
                self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 27)))
                self.assertEqual(len(result["page_minimap_rects"]), 1)
                self.assertGreaterEqual(result["confidence"]["detected_cell_count"], 25)
                self.assertGreaterEqual(result["confidence"]["supported_cells"], 24)
                self.assertGreaterEqual(result["confidence"]["minimum_active_cell_ratio"], 1.25)


if __name__ == "__main__":
    unittest.main()
