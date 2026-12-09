import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import auto_detect_minimap_mapping, assemble_pdf


class RedOutlineThirteenSheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "complex_red_outline_13_sheets.pdf"

    def test_red_frame_maps_all_thirteen_pages(self):
        result = auto_detect_minimap_mapping(str(self.pdf), 1, 13, dpi=200)
        self.assertEqual(result.get("method"), "red_outline_staggered_grid")
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 14)))
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 14)))
        self.assertEqual(result["minimap_cell_count"], 13)
        self.assertEqual(len(result["page_minimap_rects"]), 13)
        self.assertEqual(result["confidence"]["grid_matched_cells"], 12)
        self.assertEqual(result["confidence"]["red_frames_detected"], 13)

    def test_partial_range_is_rejected_for_thirteen_cell_minimap(self):
        with self.assertRaisesRegex(ValueError, "ровно"):
            auto_detect_minimap_mapping(str(self.pdf), 2, 5, dpi=200)

    def test_partial_range_is_rejected_before_alignment(self):
        with self.assertRaisesRegex(ValueError, "ровно"):
            auto_detect_minimap_mapping(str(self.pdf), 2, 5, dpi=120)


    def test_partial_range_is_rejected_for_disconnected_grid(self):
        with self.assertRaisesRegex(ValueError, "ровно"):
            auto_detect_minimap_mapping(str(self.pdf), 1, 4, dpi=120)


if __name__ == "__main__":
    unittest.main()
