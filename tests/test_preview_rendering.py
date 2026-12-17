import unittest

import numpy as np

from stitcher_core import _make_preview_panels


class PreviewRenderingTests(unittest.TestCase):
    def test_applies_both_per_panel_dimension_and_total_pixel_limits(self):
        first = np.full((100, 200, 3), 255, dtype=np.uint8)
        second = np.full((200, 100, 3), 255, dtype=np.uint8)

        previews, scale = _make_preview_panels(
            [first, second], max_dimension=80, max_total_pixels=8000
        )

        self.assertLessEqual(max(max(panel.shape[:2]) for panel in previews), 80)
        self.assertLessEqual(
            sum(panel.shape[0] * panel.shape[1] for panel in previews), 8000
        )
        self.assertLess(scale, 1.0)
        self.assertEqual(first.shape, (100, 200, 3))
        self.assertEqual(second.shape, (200, 100, 3))

    def test_keeps_small_preview_panels_at_original_scale(self):
        panel = np.full((20, 30, 3), 127, dtype=np.uint8)
        previews, scale = _make_preview_panels(
            [panel], max_dimension=100, max_total_pixels=10000
        )
        self.assertEqual(scale, 1.0)
        self.assertEqual(previews[0].shape, panel.shape)
        np.testing.assert_array_equal(previews[0], panel)


if __name__ == "__main__":
    unittest.main()
