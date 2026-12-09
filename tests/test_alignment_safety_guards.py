import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import (
    _seam_label_matches_minimap_prior,
    _should_use_full_page_crop_fallback,
)


class AlignmentSafetyGuardTests(unittest.TestCase):
    def test_partial_local_crop_detection_without_consensus_uses_full_pages(self):
        local = [
            (500, 140, 1500, 1880, True),
            (0, 0, 1653, 2339, False),
            (130, 180, 1220, 1550, True),
            *[(0, 0, 1653, 2339, False) for _ in range(6)],
        ]
        self.assertTrue(_should_use_full_page_crop_fallback(None, local))

    def test_complete_local_crop_detection_can_stay_per_page(self):
        local = [(100, 100, 1500, 2200, True) for _ in range(9)]
        self.assertFalse(_should_use_full_page_crop_fallback(None, local))

    def test_cross_page_consensus_takes_precedence_over_partial_local_hits(self):
        local = [
            (500, 140, 1500, 1880, True),
            (0, 0, 1653, 2339, False),
        ]
        consensus = [(100, 100, 1500, 2200), (100, 100, 1500, 2200)]
        self.assertFalse(_should_use_full_page_crop_fallback(consensus, local))

    def test_all_missing_local_detections_already_use_full_pages(self):
        local = [(0, 0, 1653, 2339, False) for _ in range(9)]
        self.assertFalse(_should_use_full_page_crop_fallback(None, local))

    def test_axis_specific_label_match_is_rejected_when_it_conflicts_with_grid_prior(self):
        # The report's sheet 6-7 label match measured 1335 px while the
        # mini-map predicts about 976 px. Only the measured X axis is checked.
        accepted, diagnostic = _seam_label_matches_minimap_prior(
            measured_page_delta_px=1335.0,
            expected_translation_to_align_px=-976.0,
            axis_length_px=1600.0,
        )
        self.assertFalse(accepted)
        self.assertEqual(diagnostic["expected_page_b_minus_page_a_px"], 976.0)
        self.assertAlmostEqual(diagnostic["difference_from_minimap_px"], 359.0)
        self.assertEqual(diagnostic["tolerance_px"], 160.0)
        self.assertTrue(diagnostic["measured_axis_only"])

    def test_axis_specific_label_match_within_grid_tolerance_is_retained(self):
        accepted, diagnostic = _seam_label_matches_minimap_prior(
            measured_page_delta_px=1015.0,
            expected_translation_to_align_px=-976.0,
            axis_length_px=1600.0,
        )
        self.assertTrue(accepted)
        self.assertAlmostEqual(diagnostic["difference_from_minimap_px"], 39.0)


if __name__ == "__main__":
    unittest.main()
