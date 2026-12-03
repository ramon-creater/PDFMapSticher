import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import auto_detect_minimap_mapping


class AutomaticMinimapDetectionTests(unittest.TestCase):
    def _check_document(self, filename, page_count, expected_indices):
        pdf = ROOT / "examples" / filename
        result = auto_detect_minimap_mapping(str(pdf), 1, page_count, dpi=200)
        self.assertEqual(len(result["sheet_cells"]), page_count)
        self.assertEqual(result["page_sheet_numbers"], list(range(1, page_count + 1)))
        ids = [item[4] for item in result["sheet_cells"]]
        self.assertEqual(ids, list(range(1, page_count + 1)))
        self.assertEqual(result["active_cell_indices"], expected_indices)
        self.assertGreaterEqual(result["confidence"]["minimum_template_match"], 0.45)
        self.assertGreaterEqual(result["confidence"]["minimum_active_cell_score"], 0.12)

    def test_four_page_1767_document(self):
        self._check_document(
            "1767-ПП-19-22.pdf", 4, [3, 0, 1, 2]
        )

    def test_nine_page_ppt_25_document(self):
        self._check_document(
            "PPT_testpdf-25-33.pdf", 9, [0, 2, 1, 3, 4, 5, 6, 7, 8]
        )

    def test_nine_page_ppt_41_document(self):
        self._check_document(
            "PPT_testpdf-41-49.pdf", 9, [0, 2, 1, 3, 4, 5, 6, 7, 8]
        )

    def test_partial_range_maps_selected_pages_within_full_nine_cell_minimap(self):
        pdf = ROOT / "examples" / "PPT_testpdf-25-33.pdf"
        result = auto_detect_minimap_mapping(str(pdf), 2, 5, dpi=200)
        self.assertEqual(len(result["sheet_cells"]), 4)
        self.assertEqual(result["page_sheet_numbers"], [1, 2, 3, 4])
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], [1, 2, 3, 4])
        self.assertEqual(len(set(result["active_cell_indices"])), 4)
        self.assertGreaterEqual(result["confidence"]["minimum_template_match"], 0.45)


if __name__ == "__main__":
    unittest.main()
