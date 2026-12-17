import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import (
    SheetBox,
    auto_detect_minimap_mapping,
    _auto_detect_mapping_from_selected_minimap_roi,
)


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


    def test_selected_minimap_roi_still_detects_cells_and_active_page_numbers(self):
        import cv2
        import numpy as np
        from unittest.mock import patch

        images = []
        cells = [
            SheetBox(10, 10, 55, 35),
            SheetBox(80, 10, 55, 35),
            SheetBox(10, 60, 55, 35),
            SheetBox(80, 60, 55, 35),
        ]
        for active_index in (0, 3):
            page = np.full((260, 360, 3), 255, dtype=np.uint8)
            # Stable rectangular grid gives the template matcher fixed geometry.
            for index, cell in enumerate(cells):
                x, y = 40 + cell.x, 30 + cell.y
                cv2.rectangle(page, (x, y), (x + cell.w, y + cell.h), (0, 0, 0), 2)
                cv2.putText(
                    page, str(index + 1), (x + 20, y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                )
            # A red diagonal moves to the currently active sheet.
            active = cells[active_index]
            ax, ay = 40 + active.x, 30 + active.y
            cv2.line(
                page, (ax + 8, ay + 8), (ax + active.w - 8, ay + active.h - 8),
                (0, 0, 230), 3,
            )
            images.append(page)

        with patch("stitcher_core.find_sheet_boxes", return_value=cells):
            result = _auto_detect_mapping_from_selected_minimap_roi(
                images,
                start_page=1,
                dpi=120,
                probe_dpi=120,
                manual_minimap_rect=(40, 30, 180, 115),
            )

        self.assertTrue(result["manual_roi_assisted"])
        self.assertEqual(result["method"], "manual_roi_red_marker")
        self.assertEqual(result["active_cell_indices"], [0, 3])
        self.assertEqual(result["page_sheet_numbers"], [1, 2])
        self.assertEqual([item[4] for item in result["sheet_cells"]], [1, 2])


    def test_selected_roi_assistance_reuses_real_document_geometry(self):
        pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        baseline = auto_detect_minimap_mapping(str(pdf), 1, 4, dpi=200)
        assisted = auto_detect_minimap_mapping(
            str(pdf), 1, 4, dpi=200,
            manual_minimap_rect=baseline["mini_rect"],
        )

        self.assertTrue(assisted["manual_roi_assisted"])
        self.assertEqual(assisted["page_sheet_numbers"], [1, 2, 3, 4])
        self.assertEqual(
            assisted["active_cell_indices"],
            baseline["active_cell_indices"],
        )
        self.assertEqual(len(assisted["sheet_cells"]), 4)

    def test_partial_range_is_rejected_when_minimap_has_more_cells(self):
        pdf = ROOT / "examples" / "PPT_testpdf-25-33.pdf"
        with self.assertRaises(ValueError):
            auto_detect_minimap_mapping(str(pdf), 2, 5, dpi=200)


if __name__ == "__main__":
    unittest.main()
