import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import (
    _find_red_marked_minimap_grid,
    _select_red_marked_minimap_reference,
    _generic_red_mark_mask,
    auto_detect_minimap_mapping,
    assemble_pdf,
    load_page_image,
)


class RedMarkedRectangularGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_pdf = ROOT / "examples" / "1432-ПП-165.pdf"
        cls.full_sample_pdf = ROOT / "examples" / "1432-ПП-165-185.pdf"
        with fitz.open(cls.sample_pdf) as source:
            cls.sample_page = load_page_image(source[0], dpi=96)

    @staticmethod
    def _small_red_grid_page(active_index, row_counts=(5, 4)):
        image = np.full((1100, 800, 3), 255, dtype=np.uint8)
        positions = [(row, col) for row, count in enumerate(row_counts)
                     for col in range(count)]
        for index, (row, col) in enumerate(positions):
            x = 155 + col * 48
            y = 420 + row * 68
            cv2.rectangle(image, (x, y), (x + 43, y + 63),
                          (0, 0, 0), 2, cv2.LINE_AA)
            if index == active_index:
                cv2.rectangle(image, (x + 3, y + 3), (x + 40, y + 60),
                              (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(image, (x + 8, y + 8), (x + 35, y + 55),
                         (0, 0, 255), 2, cv2.LINE_AA)
        return image

    def test_detects_compact_nine_cell_red_grid_with_two_rows(self):
        image = self._small_red_grid_page(active_index=6)
        result = _find_red_marked_minimap_grid(image)
        self.assertIsNotNone(result)
        self.assertEqual(len(result["cells"]), 9)
        self.assertEqual(result["row_counts"], [5, 4])
        self.assertEqual(result["active_index"], 6)
        self.assertGreater(result["active_score"], 0.018)
        self.assertGreaterEqual(result["active_score_ratio"], 2.2)

    def test_maps_compact_nine_cell_red_grid_across_pages(self):
        target_indices = list(range(9))
        synthetic_images = [
            self._small_red_grid_page(active_index=index)
            for index in target_indices
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            synthetic_pdf = Path(temp_dir) / "synthetic_nine_sheet_minimap.pdf"
            document = fitz.open()
            try:
                for image in synthetic_images:
                    ok, encoded = cv2.imencode(".png", image)
                    self.assertTrue(ok)
                    page = document.new_page(width=800 * 72 / 96, height=1100 * 72 / 96)
                    page.insert_image(page.rect, stream=encoded.tobytes())
                document.save(synthetic_pdf)
            finally:
                document.close()

            result = auto_detect_minimap_mapping(str(synthetic_pdf), 1, 9, dpi=96)

        self.assertEqual(result["method"], "red_marked_rectangular_grid")
        self.assertEqual(result["minimap_cell_count"], 9)
        self.assertEqual(result["grid_row_counts"], [5, 4])
        self.assertEqual(result["active_cell_indices"], target_indices)
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 10)))
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 10)))
        self.assertEqual(len(result["page_minimap_rects"]), 9)

    def test_recognizes_small_grids_without_a_fixed_nine_cell_minimum(self):
        for row_counts in ((2,), (2, 2), (3, 2), (4, 2), (4, 4)):
            with self.subTest(row_counts=row_counts):
                total = sum(row_counts)
                result = _find_red_marked_minimap_grid(
                    self._small_red_grid_page(active_index=total - 1,
                                              row_counts=row_counts)
                )
                self.assertIsNotNone(result)
                self.assertEqual(len(result["cells"]), total)
                self.assertEqual(result["row_counts"], list(row_counts))
                self.assertEqual(result["active_index"], total - 1)
                self.assertGreaterEqual(result["active_score_ratio"], 2.2)

    def test_maps_two_cell_minimap_across_two_pages(self):
        synthetic_images = [
            self._small_red_grid_page(active_index=index, row_counts=(2,))
            for index in (0, 1)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            synthetic_pdf = Path(temp_dir) / "synthetic_two_sheet_minimap.pdf"
            document = fitz.open()
            try:
                for image in synthetic_images:
                    ok, encoded = cv2.imencode(".png", image)
                    self.assertTrue(ok)
                    page = document.new_page(width=800 * 72 / 96, height=1100 * 72 / 96)
                    page.insert_image(page.rect, stream=encoded.tobytes())
                document.save(synthetic_pdf)
            finally:
                document.close()

            result = auto_detect_minimap_mapping(str(synthetic_pdf), 1, 2, dpi=96)

        self.assertEqual(result["method"], "red_marked_rectangular_grid")
        self.assertEqual(result["minimap_cell_count"], 2)
        self.assertEqual(result["grid_row_counts"], [2])
        self.assertEqual(result["active_cell_indices"], [0, 1])
        self.assertEqual(result["page_sheet_numbers"], [1, 2])

    def test_selects_later_page_when_it_has_the_clearest_reference_grid(self):
        blank = np.full((1100, 800, 3), 255, dtype=np.uint8)
        later_page = self._small_red_grid_page(active_index=5)
        selected = _select_red_marked_minimap_reference(
            [blank, later_page], minimum_cell_count=9
        )
        self.assertIsNotNone(selected)
        page_index, reference = selected
        self.assertEqual(page_index, 1)
        self.assertEqual(len(reference["cells"]), 9)
        self.assertEqual(reference["active_index"], 5)
        self.assertIsNone(_select_red_marked_minimap_reference(
            [blank, later_page], minimum_cell_count=2
        ))

    def test_detects_21_cells_and_current_diagonal_red_mark(self):
        # The supplied file contains only sheet 1 of a 21-sheet drawing.  It is
        # sufficient to verify the grid topology and the current-cell marker.
        for dpi in (96, 120, 200):
            with fitz.open(self.sample_pdf) as source:
                image = load_page_image(source[0], dpi=dpi)
            result = _find_red_marked_minimap_grid(image)
            self.assertIsNotNone(result, f"DPI={dpi}")
            self.assertEqual(len(result["cells"]), 21)
            self.assertEqual(result["row_counts"], [1, 2, 2, 4, 5, 5, 2])
            self.assertEqual(result["active_index"], 3)
            self.assertGreater(result["active_score"], 0.10)
            self.assertGreater(result["active_score_ratio"], 5.0)

    def test_rejects_red_grid_larger_than_selected_range(self):
        base = self.sample_page.copy()
        reference = _find_red_marked_minimap_grid(base)
        self.assertIsNotNone(reference)
        self.assertEqual(len(reference["cells"]), 21)
        with tempfile.TemporaryDirectory() as temp_dir:
            synthetic_pdf = Path(temp_dir) / "synthetic_partial_21_sheet_minimap.pdf"
            document = fitz.open()
            try:
                for _ in range(3):
                    ok, encoded = cv2.imencode(".png", base)
                    self.assertTrue(ok)
                    page = document.new_page(width=800 * 72 / 96, height=1100 * 72 / 96)
                    page.insert_image(page.rect, stream=encoded.tobytes())
                document.save(synthetic_pdf)
            finally:
                document.close()
            with self.assertRaisesRegex(ValueError, "ровно"):
                auto_detect_minimap_mapping(str(synthetic_pdf), 1, 3, dpi=96)

    def test_real_21_page_range_uses_reference_template_on_every_page(self):
        # This is the actual 21-page excerpt (the original large PDF pages
        # 165-185).  Some pages have cell borders interrupted/merged with map
        # geometry; the reference-template path must still identify all marks.
        result = auto_detect_minimap_mapping(
            str(self.full_sample_pdf), 1, 21, dpi=96
        )
        expected_active_indices = [
            3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 1, 2, 0, 5,
        ]
        self.assertEqual(result["method"], "red_marked_rectangular_grid")
        self.assertEqual(result["mapping_strategy"], "reference_template_and_red_mark")
        self.assertEqual(result["minimap_cell_count"], 21)
        self.assertEqual(result["grid_row_counts"], [1, 2, 2, 4, 5, 5, 2])
        self.assertEqual(result["active_cell_indices"], expected_active_indices)
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 22)))
        self.assertEqual(len(result["page_minimap_rects"]), 21)
        self.assertGreater(min(result["template_match_scores"]), 0.70)
        self.assertGreater(min(result["active_cell_score_ratios"]), 2.2)

        # Verify the actual spatial assignment: page k must point to the cell
        # whose red mark was detected on page k, not to the k-th row-major cell.
        with fitz.open(self.full_sample_pdf) as source:
            reference_image = load_page_image(source[0], dpi=96)
        reference = _find_red_marked_minimap_grid(reference_image)
        mapped = {cell[4]: cell for cell in result["sheet_cells"]}
        self.assertEqual(set(mapped), set(range(1, 22)))
        for page_id, cell_index in enumerate(expected_active_indices, start=1):
            expected = reference["cells"][cell_index]
            actual = mapped[page_id]
            self.assertAlmostEqual(
                actual[0], expected.x - reference["rect"][0], delta=1
            )
            self.assertAlmostEqual(
                actual[1], expected.y - reference["rect"][1], delta=1
            )

    def test_partial_range_maps_pages_to_their_marked_cells(self):
        result = auto_detect_minimap_mapping(
            str(self.full_sample_pdf), 2, 5, dpi=96
        )
        expected_active_indices = [4, 6, 7, 8]
        self.assertEqual(result["active_cell_indices"], expected_active_indices)
        self.assertEqual(result["page_sheet_numbers"], [1, 2, 3, 4])
        mapped = {cell[4]: cell for cell in result["sheet_cells"]}
        with fitz.open(self.full_sample_pdf) as source:
            reference = _find_red_marked_minimap_grid(
                load_page_image(source[1], dpi=96)
            )
        for page_id, cell_index in enumerate(expected_active_indices, start=1):
            expected = reference["cells"][cell_index]
            actual = mapped[page_id]
            self.assertAlmostEqual(
                actual[0], expected.x - reference["rect"][0], delta=1
            )
            self.assertAlmostEqual(
                actual[1], expected.y - reference["rect"][1], delta=1
            )



if __name__ == "__main__":
    unittest.main()
