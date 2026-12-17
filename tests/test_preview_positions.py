import unittest

from stitcher_core import _apply_position_overrides


class PreviewPositionOverrideTests(unittest.TestCase):
    def test_without_overrides_keeps_estimated_positions(self):
        estimated = [(10, 20), (-30, 40)]
        self.assertEqual(_apply_position_overrides(estimated, None), estimated)

    def test_approved_positions_are_used_exactly(self):
        estimated = [(10, 20), (-30, 40), (500, -120)]
        approved = [(14, 17), (-30, 40), (490, -111)]
        self.assertEqual(_apply_position_overrides(estimated, approved), approved)

    def test_override_count_must_match_page_count(self):
        with self.assertRaisesRegex(ValueError, "количество"):
            _apply_position_overrides([(0, 0), (1, 1)], [(5, 6)])

    def test_each_override_requires_two_finite_coordinates(self):
        for invalid in (None, (1,), (1, 2, 3), (float("nan"), 0), (0, float("inf"))):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    _apply_position_overrides([(0, 0)], [invalid])

    def test_fractional_coordinates_are_rounded_to_pixel_grid(self):
        self.assertEqual(
            _apply_position_overrides([(0, 0)], [(1.6, -2.4)]),
            [(2, -2)],
        )


if __name__ == "__main__":
    unittest.main()
