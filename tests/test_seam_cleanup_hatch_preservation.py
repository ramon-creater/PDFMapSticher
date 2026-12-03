import json
import sys
import unittest
from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class SeamCleanupHatchPreservationTests(unittest.TestCase):
    def test_confirmed_seam_is_removed_without_erasing_nearby_hatch_on_4_5(self):
        pdf = ROOT / "examples" / "317e8b38-36-52.pdf"
        doc = fitz.open(str(pdf))
        self.addCleanup(doc.close)

        # Panel rectangles and candidate seam coordinates are from the recorded
        # 0.1.31 diagnostic run at 96 DPI, pages 4 and 5 of this regression PDF.
        cases = [
            (3, (151, 187, 756, 792), {
                "axis": "x", "coordinate": 592, "side": "right",
                "score": 0.6260195294, "run_fraction": 0.9486780715,
                "pair_confirmed": True,
            }),
            (4, (152, 188, 774, 796), {
                "axis": "x", "coordinate": 8, "side": "left",
                "score": 0.6148039810, "run_fraction": 0.6027820711,
                "pair_confirmed": True,
            }),
        ]
        for page_index, rect, candidate in cases:
            with self.subTest(page=page_index + 1):
                image = core.load_page_image(doc[page_index], dpi=96)
                x0, y0, x1, y1 = rect
                panel = image[y0:y1, x0:x1].copy()
                cleaned, details = core._remove_seam_annotation_band(panel, candidate)
                frame_cleaned, frame_details = core._remove_fragment_frame_lines(cleaned)
                self.assertTrue(details["removed"])
                self.assertGreater(details["removed_line_pixels"], 250)
                self.assertEqual(details["guide_detection"]["found"], True)

                # The pale-blue hatch in the left edge area on sheet 5 must stay.
                if page_index == 4:
                    hsv_before = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
                    hsv_after = cv2.cvtColor(frame_cleaned, cv2.COLOR_BGR2HSV)
                    roi = (slice(300, 600), slice(17, 45))
                    before = int(((hsv_before[roi][:, :, 1] > 25) &
                                  (hsv_before[roi][:, :, 2] > 100)).sum())
                    after = int(((hsv_after[roi][:, :, 1] > 25) &
                                 (hsv_after[roi][:, :, 2] > 100)).sum())
                    self.assertGreater(before, 200)
                    self.assertGreaterEqual(after, int(before * 0.98))

    def test_parallel_hatch_strokes_are_not_selected_as_fragment_frame(self):
        image = np.full((320, 420, 3), 255, dtype=np.uint8)
        # A true perimeter frame and a blue hatched area near the left edge.
        cv2.line(image, (10, 8), (410, 8), (35, 35, 35), 2)
        cv2.line(image, (10, 8), (10, 312), (35, 35, 35), 2)
        for x in range(20, 70, 7):
            cv2.line(image, (x, 145), (x, 305), (220, 235, 245), 1)
        before = image.copy()
        cleaned, report = core._remove_fragment_frame_lines(image)
        self.assertTrue(report["removed"])
        self.assertIn("left", report["detected_sides"])
        hsv_before = cv2.cvtColor(before, cv2.COLOR_BGR2HSV)
        hsv_after = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
        roi = (slice(145, 305), slice(20, 70))
        hatch_before = int(((hsv_before[roi][:, :, 1] > 15) &
                            (hsv_before[roi][:, :, 2] > 100)).sum())
        hatch_after = int(((hsv_after[roi][:, :, 1] > 15) &
                           (hsv_after[roi][:, :, 2] > 100)).sum())
        self.assertGreater(hatch_before, 500)
        self.assertGreaterEqual(hatch_after, int(hatch_before * 0.98))


if __name__ == "__main__":
    unittest.main()
