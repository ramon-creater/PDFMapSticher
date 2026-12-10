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
    _find_dark_hatched_minimap_component,
    auto_detect_minimap_mapping,
)


class PartialDarkHatchedMinimapTests(unittest.TestCase):
    @staticmethod
    def _page_with_partial_grid(active_index, visible_indices):
        image = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        positions = [(row, col) for row in range(3) for col in range(3)]
        for index in visible_indices:
            row, col = positions[index]
            x, y = 110 + col * 65, 110 + row * 65
            cv2.rectangle(image, (x, y), (x + 48, y + 48),
                          (0, 0, 0), 2, cv2.LINE_AA)
            if index == active_index:
                # A dense diagonal hatch marks the current cell.
                for offset in range(-42, 50, 7):
                    x0 = max(x + 5, x + offset)
                    y0 = max(y + 5, y + 5 - offset)
                    x1 = min(x + 43, x + offset + 38)
                    y1 = min(y + 43, y + 5 - offset + 38)
                    if x1 > x0 and y1 > y0:
                        cv2.line(image, (x0, y0), (x1, y1),
                                 (0, 0, 0), 2, cv2.LINE_AA)
        return image

    def test_detector_accepts_partial_observation_instead_of_eight_of_nine(self):
        image = self._page_with_partial_grid(
            active_index=0, visible_indices=[0, 1, 3, 4]
        )
        result = _find_dark_hatched_minimap_component(image, expected_cell_count=9)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(len(result["cells"]), 2)
        self.assertLessEqual(len(result["cells"]), 9)


    def test_detects_the_real_five_plus_four_grid_on_source_pdf(self):
        sample = ROOT / "examples" / "46a60760-2b31-403e-85c0-ac42be21aecb-66-74.pdf"
        with fitz.open(sample) as document:
            image = __import__("stitcher_core").load_page_image(document[0], dpi=120)
        grid = __import__("stitcher_core")._find_nine_cell_minimap_grid(image)
        self.assertIsNotNone(grid)
        self.assertEqual(grid["row_counts"], [5, 4])
        self.assertEqual(len(grid["cells"]), 9)

    def test_recognizes_all_nine_pages_in_the_real_source_pdf(self):
        sample = ROOT / "examples" / "46a60760-2b31-403e-85c0-ac42be21aecb-66-74.pdf"
        result = auto_detect_minimap_mapping(str(sample), 1, 9, dpi=200, log=print)
        self.assertEqual(result["method"], "dark_hatched_nine_cell_grid_template")
        self.assertEqual(result["minimap_cell_count"], 9)
        self.assertEqual(result["grid_row_counts"], [5, 4])
        self.assertEqual(result["active_cell_indices"], list(range(9)))
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 10)))
        self.assertEqual(len(result["page_minimap_rects"]), 9)

    def test_nine_partial_page_observations_merge_to_exact_nine_cell_grid(self):
        # Each page contains only one 2x2 window of the 3x3 minimap. Across
        # pages every physical cell is observed repeatedly, while the active
        # hatch moves to a different cell on every page.
        top_two_rows = [0, 1, 2, 3, 4, 5]
        bottom_two_rows = [3, 4, 5, 6, 7, 8]
        windows = [top_two_rows] * 5 + [bottom_two_rows] * 4
        pages = [
            self._page_with_partial_grid(active_index=index, visible_indices=window)
            for index, window in enumerate(windows)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "partial_nine_cell_minimap.pdf"
            document = fitz.open()
            try:
                for image in pages:
                    ok, encoded = cv2.imencode(".png", image)
                    self.assertTrue(ok)
                    page = document.new_page(
                        width=1000 * 72 / 96, height=1000 * 72 / 96
                    )
                    page.insert_image(page.rect, stream=encoded.tobytes())
                document.save(pdf_path)
            finally:
                document.close()

            result = auto_detect_minimap_mapping(
                str(pdf_path), 1, 9, dpi=96
            )

        self.assertEqual(result["method"], "dark_hatched_staggered_grid")
        self.assertEqual(result["minimap_cell_count"], 9)
        self.assertEqual(result["active_cell_indices"], list(range(9)))
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 10)))
        self.assertEqual(len(result["page_minimap_rects"]), 9)


if __name__ == "__main__":
    unittest.main()
