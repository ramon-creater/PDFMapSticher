import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import (
    SheetBox,
    auto_detect_minimap_mapping,
    _auto_detect_mapping_from_selected_minimap_roi,
    _merge_minimap_cell_geometry,
    _minimap_cross_page_difference_scores,
    _assign_minimap_cells_by_cross_page_difference,
)


class AutomaticMinimapDetectionTests(unittest.TestCase):
    def _check_document(self, filename, page_count, expected_indices):
        pdf = ROOT / "examples" / filename
        result = auto_detect_minimap_mapping(str(pdf), 1, page_count, dpi=200)
        self.assertEqual(len(result["sheet_cells"]), page_count)
        self.assertEqual(result["page_sheet_numbers"], list(range(1, page_count + 1)))
        ids = [item[4] for item in result["sheet_cells"]]
        self.assertEqual(ids, list(range(1, page_count + 1)))
        self.assertEqual(
            result["active_cell_indices"], expected_indices,
            msg=f"method={result.get('method')}; cells={result.get('minimap_cell_count')}; "
                f"confidence={result.get('confidence')}; "
                f"geometry={result.get('geometry_diagnostics')}",
        )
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
        # This document's active marks follow the detected row-major cell order;
        # the 25-33 document has a different second/third-page permutation.
        self._check_document(
            "PPT_testpdf-41-49.pdf", 9, list(range(9))
        )



    def test_geometry_is_merged_across_pages_and_missing_cell_is_reconstructed(self):
        # The second row is missing its middle frame on every page. The shared
        # row pitch from the first row is enough to reconstruct that cell.
        base_boxes = [
            SheetBox(0, 0, 20, 20),
            SheetBox(40, 0, 20, 20),
            SheetBox(80, 0, 20, 20),
            SheetBox(0, 40, 20, 20),
            SheetBox(80, 40, 20, 20),
        ]
        pages = [base_boxes, base_boxes, base_boxes]
        cells, diagnostics = _merge_minimap_cell_geometry(pages, expected_count=6)

        self.assertEqual(len(cells), 6)
        self.assertEqual(diagnostics["observed_cell_count"], 5)
        self.assertEqual(diagnostics["inferred_cell_count"], 1)
        self.assertEqual(diagnostics["row_count"], 2)
        self.assertTrue(any(
            abs(cell.center[0] - 50.0) < 1.0 and abs(cell.center[1] - 50.0) < 1.0
            for cell in cells
        ))

    def test_active_cells_are_identified_by_cross_page_visual_differences(self):
        import cv2
        import numpy as np

        cells = [
            SheetBox(10, 10, 32, 32),
            SheetBox(58, 10, 32, 32),
            SheetBox(10, 58, 32, 32),
        ]
        images = []
        active_indices = [0, 2, 1]
        for active_index in active_indices:
            image = np.full((110, 110, 3), 255, dtype=np.uint8)
            for cell in cells:
                cv2.rectangle(
                    image,
                    (cell.x, cell.y),
                    (cell.x + cell.w, cell.y + cell.h),
                    (0, 0, 0),
                    1,
                )
            cell = cells[active_index]
            # Use a non-red, non-neutral marker to ensure this path depends on
            # change between pages rather than a dedicated colour/hatch rule.
            cv2.line(
                image,
                (cell.x + 7, cell.y + 7),
                (cell.x + cell.w - 7, cell.y + cell.h - 7),
                (220, 70, 30),
                4,
            )
            images.append(image)

        scores = _minimap_cross_page_difference_scores(images, cells)
        self.assertIsNotNone(scores)
        assignment = _assign_minimap_cells_by_cross_page_difference(scores)
        self.assertIsNotNone(assignment)
        self.assertTrue(assignment["confidence"])
        self.assertEqual(assignment["assigned_indices"], active_indices)

    def test_assisted_pipeline_recovers_missing_first_page_cell_and_uses_page_differences(self):
        import cv2
        import numpy as np
        from unittest.mock import patch

        cells = [
            SheetBox(5, 5, 28, 28),
            SheetBox(38, 5, 28, 28),
            SheetBox(5, 48, 28, 28),
        ]
        images = []
        for active_index in (0, 2, 1):
            page = np.full((160, 180, 3), 255, dtype=np.uint8)
            for cell in cells:
                x, y = 20 + cell.x, 20 + cell.y
                cv2.rectangle(page, (x, y), (x + cell.w, y + cell.h), (0, 0, 0), 1)
            active = cells[active_index]
            ax, ay = 20 + active.x, 20 + active.y
            cv2.line(
                page, (ax + 7, ay + 7), (ax + 21, ay + 21),
                (220, 70, 30), 4,
            )
            images.append(page)

        # The first page loses one cell observation; the other pages recover it.
        page_observations = [
            [cells[0], cells[2]],
            cells,
            cells,
        ]
        with patch("stitcher_core._find_red_marked_minimap_grid", return_value=None), \
             patch("stitcher_core.find_sheet_boxes", side_effect=page_observations):
            result = _auto_detect_mapping_from_selected_minimap_roi(
                images,
                start_page=1,
                dpi=120,
                probe_dpi=120,
                manual_minimap_rect=(20, 20, 100, 90),
            )

        self.assertEqual(result["method"], "manual_roi_cross_page_difference")
        self.assertEqual(result["active_cell_indices"], [0, 2, 1])
        self.assertEqual(result["minimap_cell_count"], 3)
        self.assertEqual(result["geometry_diagnostics"]["page_detector_cell_counts"], [2, 3, 3])
        self.assertEqual(result["page_sheet_numbers"], [1, 2, 3])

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

        with patch("stitcher_core._find_red_marked_minimap_grid", return_value=None), \
             patch("stitcher_core.find_sheet_boxes", return_value=cells):
            result = _auto_detect_mapping_from_selected_minimap_roi(
                images,
                start_page=1,
                dpi=120,
                probe_dpi=120,
                manual_minimap_rect=(40, 30, 180, 115),
            )

        self.assertTrue(result["manual_roi_assisted"])
        self.assertEqual(result["method"], "manual_roi_red_marker")
        self.assertEqual(
            result["active_cell_indices"], [0, 3],
            msg=f"geometry={result.get('geometry_diagnostics')}; "
                f"active_scores={result.get('active_cell_scores')}; "
                f"active_ratios={result.get('active_cell_score_ratios')}",
        )
        self.assertEqual(result["page_sheet_numbers"], [1, 2])
        self.assertEqual([item[4] for item in result["sheet_cells"]], [1, 2])


    def test_selected_roi_assistance_reuses_real_document_geometry(self):
        import numpy as np

        pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        baseline = auto_detect_minimap_mapping(str(pdf), 1, 4, dpi=200)
        assisted = auto_detect_minimap_mapping(
            str(pdf), 1, 4, dpi=200,
            manual_minimap_rect=baseline["mini_rect"],
        )

        self.assertTrue(assisted["manual_roi_assisted"])
        self.assertEqual(assisted["page_sheet_numbers"], [1, 2, 3, 4])
        self.assertEqual(len(assisted["active_cell_indices"]), 4)
        self.assertEqual(len(set(assisted["active_cell_indices"])), 4)
        self.assertEqual(len(assisted["sheet_cells"]), 4)

        # The two detectors may number their temporary geometry candidates
        # differently. What matters is that each PDF page lands at the same
        # physical mini-map cell after applying that page's ROI origin.
        baseline_cells = sorted(baseline["sheet_cells"], key=lambda item: item[4])
        assisted_cells = sorted(assisted["sheet_cells"], key=lambda item: item[4])
        errors = []
        for page_index, (base_cell, assisted_cell) in enumerate(
            zip(baseline_cells, assisted_cells)
        ):
            base_center = (
                base_cell[0] + base_cell[2] / 2.0,
                base_cell[1] + base_cell[3] / 2.0,
            )
            assisted_center = (
                assisted_cell[0] + assisted_cell[2] / 2.0,
                assisted_cell[1] + assisted_cell[3] / 2.0,
            )
            errors.append(float(np.hypot(
                base_center[0] - assisted_center[0],
                base_center[1] - assisted_center[1],
            )))
        self.assertLessEqual(
            max(errors), 24.0,
            msg=f"page cell coordinate errors={errors}; "
                f"geometry={assisted.get('geometry_diagnostics')}",
        )

    def test_1482_faint_irregular_minimap_uses_cross_page_lattice_geometry(self):
        pdf = ROOT / "examples" / "1482-ПП-51-67.pdf"
        log = []
        result = auto_detect_minimap_mapping(
            str(pdf), 1, 17, dpi=200, log=log.append
        )

        self.assertEqual(
            result["method"], "cross_page_geometric_lattice_hatch",
            msg="\\n".join(log),
        )
        self.assertEqual(result["minimap_cell_count"], 17)
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 18)))
        self.assertEqual(result["active_cell_indices"], list(range(17)))
        self.assertEqual(len(result["sheet_cells"]), 17)
        self.assertEqual(result["grid_row_counts"], [5, 6, 4, 2])
        self.assertEqual(result["geometry_diagnostics"]["grid_columns"], 6)
        self.assertEqual(result["geometry_diagnostics"]["grid_rows"], 4)
        self.assertEqual(
            result["geometry_diagnostics"]["assigned_slot_indices_row_major"],
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21],
        )
        self.assertTrue(result["confidence"]["global_one_to_one_assignment"])
        self.assertGreaterEqual(
            result["confidence"]["minimum_active_cell_score"], 0.05
        )

    def test_partial_range_is_rejected_when_minimap_has_more_cells(self):
        pdf = ROOT / "examples" / "PPT_testpdf-25-33.pdf"
        with self.assertRaises(ValueError):
            auto_detect_minimap_mapping(str(pdf), 2, 5, dpi=200)


if __name__ == "__main__":
    unittest.main()
