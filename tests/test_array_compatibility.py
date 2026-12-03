import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class ArrayCompatibilityTests(unittest.TestCase):
    def test_image_layouts_normalise_to_bgr(self):
        cases = [
            np.zeros((24, 32), dtype=np.uint8),
            np.zeros((24, 32, 1), dtype=np.uint8),
            np.zeros((24, 32, 3), dtype=np.uint8),
            np.zeros((24, 32, 4), dtype=np.uint8),
        ]
        for image in cases:
            with self.subTest(shape=image.shape):
                result = core._ensure_bgr_u8(image)
                self.assertEqual(result.shape, (24, 32, 3))
                self.assertEqual(result.dtype, np.uint8)
                self.assertTrue(result.flags.c_contiguous)

    def test_lsd_output_normalises_both_opencv_shapes(self):
        flat = np.arange(20, dtype=np.float32).reshape(5, 4)
        nested = flat.reshape(5, 1, 4)
        for raw in (flat, nested):
            with self.subTest(shape=raw.shape):
                result = core._normalise_lsd_segments(raw)
                self.assertEqual(result.shape, (5, 4))
                np.testing.assert_array_equal(result, flat)
        self.assertEqual(core._normalise_lsd_segments(None).shape, (0, 4))

    def test_corner_detection_accepts_grayscale_panels_and_2d_lsd(self):
        # On some Windows OpenCV wheels, LSD returns (N, 4), not (N, 1, 4).
        class FakeLSD:
            def detect(self, _edges):
                segments = np.asarray([[100.0, 156.0, 100.0, 179.0]], dtype=np.float32)
                return (segments, None, None, None)

        gray = np.full((200, 200), 255, dtype=np.uint8)
        with patch.object(core.cv2, "createLineSegmentDetector", return_value=FakeLSD()):
            candidates = core._detect_seam_corner_candidates(
                gray, "down", {"coordinate": 180, "axis": "y"}
            )
        self.assertTrue(candidates)
        self.assertAlmostEqual(candidates[0]["coordinate"], 100.0, delta=0.5)

    def test_hatch_scoring_accepts_grayscale_preview(self):
        gray = np.full((80, 100), 255, dtype=np.uint8)
        gray[25:55:3, 30:70:3] = 50
        match = core.Match(0, 0, 1.0, 1.0)
        cells = [core.SheetBox(20, 20, 60, 40, "1")]
        scores = core.hatch_scores(gray, match, cells)
        self.assertEqual(len(scores), 1)
        self.assertGreaterEqual(scores[0], 0.0)


if __name__ == "__main__":
    unittest.main()
