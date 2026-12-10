import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import (
    SheetBox,
    _enforce_regular_grid_alignment,
    _regular_grid_alignment_constraints,
    _seam_label_matches_minimap_prior,
    _validate_parallel_vertical_seams,
    _remove_fragment_frame_lines,
    _remove_seam_annotation_band,
    _is_confirmed_seam_cleanup_pair,
    _validate_seam_pair,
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

    def test_reported_five_plus_four_grid_produces_eleven_alignment_constraints(self):
        # Cell geometry transcribed from the 66-74 stitching report:
        # five sheets in the upper row and four in the lower row.
        cells = [
            SheetBox(32, 20, 87, 137, "1"),
            SheetBox(120, 20, 89, 136, "2"),
            SheetBox(209, 21, 90, 136, "3"),
            SheetBox(299, 21, 90, 136, "4"),
            SheetBox(389, 20, 88, 137, "5"),
            SheetBox(32, 157, 88, 135, "6"),
            SheetBox(119, 157, 90, 136, "7"),
            SheetBox(209, 157, 90, 137, "8"),
            SheetBox(299, 157, 88, 136, "9"),
        ]
        neighbour_pairs = [
            (0, 1), (0, 5), (1, 2), (1, 6), (2, 3), (2, 7),
            (3, 4), (3, 8), (5, 6), (6, 7), (7, 8),
        ]
        edges = []
        for i, j in neighbour_pairs:
            detail = {
                "page_b_minus_page_a": [0.0, 0.0],
                "axis_weights": [0.2, 0.2],
                "weight": 0.2,
                "applied_sources": [],
            }
            edges.append({
                "i": i, "j": j, "delta": [0.0, 0.0],
                "axis_weights": [0.2, 0.2], "detail": detail,
            })

        constraints = _regular_grid_alignment_constraints(
            edges, cells, [(0, 0)] * 9,
            panel_extent_px=(1597.0, 2254.0),
        )
        self.assertEqual(len(constraints), 11)
        self.assertEqual(sum(item["axis"] == "y" for item in constraints), 7)
        self.assertEqual(sum(item["axis"] == "x" for item in constraints), 4)
        self.assertTrue(all(item["delta_px"] == 0.0 for item in constraints))

        # Even deliberately displaced placements are projected back to the
        # two horizontal rows and four shared vertical columns.
        positions = [
            (0, 0), (806, -86), (1701, 281), (2555, 138), (3542, 72),
            (-529, 2235), (805, 2233), (1560, 2187), (2555, 2182),
        ]
        projection_constraints = [
            {
                "i": next(i for i, cell in enumerate(cells) if int(cell.label) == item["sheet_a"]),
                "j": next(i for i, cell in enumerate(cells) if int(cell.label) == item["sheet_b"]),
                "axis_index": 0 if item["axis"] == "x" else 1,
                "delta_px": item["delta_px"],
                "sheet_a": item["sheet_a"],
                "sheet_b": item["sheet_b"],
            }
            for item in constraints
        ]
        projected, diagnostics = _enforce_regular_grid_alignment(
            positions, projection_constraints
        )
        self.assertTrue(all(item["applied"] for item in diagnostics))
        self.assertEqual(len({projected[i][1] for i in range(5)}), 1)
        self.assertEqual(len({projected[i][1] for i in range(5, 9)}), 1)
        for upper, lower in zip(range(4), range(5, 9)):
            self.assertEqual(projected[upper][0], projected[lower][0])

    def test_parallel_inter_row_seams_reject_an_isolated_wrong_dashed_line(self):
        cells = [
            SheetBox(32, 20, 87, 137, "1"),
            SheetBox(120, 20, 89, 136, "2"),
            SheetBox(209, 21, 90, 136, "3"),
            SheetBox(299, 21, 90, 136, "4"),
            SheetBox(389, 20, 88, 137, "5"),
            SheetBox(32, 157, 88, 135, "6"),
            SheetBox(119, 157, 90, 136, "7"),
            SheetBox(209, 157, 90, 137, "8"),
            SheetBox(299, 157, 88, 136, "9"),
        ]

        def edge(i, j, measured_delta, with_label=False):
            detail = {
                "sheet_a": i + 1,
                "sheet_b": j + 1,
                "expected_translation_a_to_b": [0.0, -2051.0],
                "page_b_minus_page_a": [0.0, measured_delta],
                "axis_weights": [0.2, 132.0],
                "applied_sources": ["seam_guide_normal_axis"],
                "seam_constraint": {
                    "axis_index": 1,
                    "delta_px": measured_delta,
                    "applied": True,
                },
                "seam_candidate": {"accepted": True},
            }
            if with_label:
                detail["seam_label_match"] = {
                    "measured_axis_index": 1,
                    "raw_sift_delta_diagnostic_only": [0.0, 2049.25],
                    "confidence": 0.8,
                    "mini_map_prior_check": {"accepted": True},
                    "applied": False,
                }
            return {
                "i": i,
                "j": j,
                "delta": [0.0, measured_delta],
                "axis_weights": [0.2, 132.0],
                "detail": detail,
            }

        edges = [
            edge(0, 5, 2050.0),
            edge(1, 6, 2052.0),
            edge(3, 8, 2122.0, with_label=True),
        ]
        rejected = _validate_parallel_vertical_seams(
            edges, cells, panel_extent_px=(1597.0, 2254.0)
        )

        self.assertEqual(len(rejected), 1)
        self.assertEqual((rejected[0]["sheet_a"], rejected[0]["sheet_b"]), (4, 9))
        self.assertAlmostEqual(rejected[0]["consensus_delta_upper_to_lower_px"], 2052.0)
        self.assertAlmostEqual(rejected[0]["measured_delta_upper_to_lower_px"], 2122.0)
        self.assertEqual(rejected[0]["replacement_source"], "horizontal_labels_y")
        self.assertFalse(edges[2]["detail"]["seam_constraint"]["applied"])
        self.assertAlmostEqual(edges[2]["delta"][1], 2049.25)
        self.assertAlmostEqual(edges[2]["axis_weights"][1], 10.2)
        self.assertTrue(edges[0]["detail"]["seam_constraint"]["applied"])
        self.assertTrue(edges[1]["detail"]["seam_constraint"]["applied"])

    def test_parallel_inter_row_check_does_not_reject_two_measurements_without_consensus(self):
        cells = [
            SheetBox(32, 20, 87, 137, "1"),
            SheetBox(120, 20, 89, 136, "2"),
            SheetBox(32, 157, 88, 135, "3"),
            SheetBox(119, 157, 90, 136, "4"),
        ]
        edges = []
        for i, j, value in ((0, 2, 2050.0), (1, 3, 2122.0)):
            edges.append({
                "i": i,
                "j": j,
                "delta": [0.0, value],
                "axis_weights": [0.2, 100.0],
                "detail": {
                    "seam_constraint": {
                        "axis_index": 1,
                        "delta_px": value,
                        "applied": True,
                    },
                    "expected_translation_a_to_b": [0.0, -2051.0],
                },
            })

        rejected = _validate_parallel_vertical_seams(
            edges, cells, panel_extent_px=(1597.0, 2254.0)
        )
        self.assertEqual(rejected, [])
        self.assertTrue(all(edge["detail"]["seam_constraint"]["applied"] for edge in edges))

    def test_strong_paired_dashed_guides_remain_eligible_for_cleanup_only(self):
        pair = {
            "accepted": False,
            "rejection_reason": "boundary offset differs from mini-map prior",
            "candidate_a": {
                "axis": "x",
                "side": "right",
                "coordinate": 1524.0,
                "detection_mode": "dashed_guide_inset_from_frame",
                "score": 0.71,
                "run_fraction": 0.74,
            },
            "candidate_b": {
                "axis": "x",
                "side": "left",
                "coordinate": 154.0,
                "detection_mode": "dashed_guide_inset_from_frame",
                "score": 0.67,
                "run_fraction": 0.73,
            },
        }
        accepted, reason = _is_confirmed_seam_cleanup_pair(pair)
        self.assertTrue(accepted)
        self.assertEqual(reason, "strong_paired_dashed_cleanup_only")

    def test_weak_or_one_sided_rejected_guides_are_not_removed(self):
        weak = {
            "accepted": False,
            "candidate_a": {
                "axis": "y", "detection_mode": "dashed_guide_inset_from_frame",
                "score": 0.34, "run_fraction": 0.20,
            },
            "candidate_b": {
                "axis": "y", "detection_mode": "dashed_guide_inset_from_frame",
                "score": 0.66, "run_fraction": 0.70,
            },
        }
        one_sided = {"accepted": False, "candidate_a": weak["candidate_a"]}
        self.assertEqual(_is_confirmed_seam_cleanup_pair(weak),
                         (False, "rejected_pair_does_not_meet_cleanup_only_thresholds"))
        self.assertEqual(_is_confirmed_seam_cleanup_pair(one_sided),
                         (False, "missing_candidate_on_one_page"))

    def test_strong_paired_dashed_seam_can_pass_prior_filter_for_network_validation(self):
        seam_a = {
            "axis": "x", "coordinate": 1524.0, "side": "right",
            "score": 0.71, "run_fraction": 0.74,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        seam_b = {
            "axis": "x", "coordinate": 154.0, "side": "left",
            "score": 0.67, "run_fraction": 0.73,
            "detection_mode": "dashed_guide_inset_from_frame",
        }
        rejected, rejection = _validate_seam_pair(
            seam_a, seam_b, minimap_delta=(1306.5, 0.0), axis_size=1500,
            allow_strong_prior_disagreement=False,
        )
        accepted, accepted_rejection = _validate_seam_pair(
            seam_a, seam_b, minimap_delta=(1306.5, 0.0), axis_size=1500,
            allow_strong_prior_disagreement=True,
        )
        self.assertIsNone(rejected)
        self.assertIsNotNone(rejection)
        self.assertIsNotNone(accepted)
        self.assertIsNone(accepted_rejection)
        self.assertTrue(accepted["mini_map_prior_override"])

    def test_frame_removal_masks_the_complete_printed_stroke_width(self):
        image = np.full((600, 800, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (35, 35), (765, 565), (0, 0, 0), 3)

        cleaned, diagnostic = _remove_fragment_frame_lines(image)

        self.assertTrue(diagnostic["removed"])
        self.assertGreaterEqual(len(diagnostic["detected_sides"]), 2)
        self.assertEqual(
            diagnostic["mask_strategy"],
            "complete_adaptive_neutral_stripe_per_side",
        )
        self.assertTrue(diagnostic["removed_side_stripe_widths_px"])
        before_dark = int(np.count_nonzero(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 80))
        after_dark = int(np.count_nonzero(cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) < 80))
        self.assertLess(after_dark, before_dark * 0.35)

    def test_short_but_confirmed_dashed_seam_is_still_removed(self):
        image = np.full((500, 800, 3), 255, dtype=np.uint8)
        for x in range(20, 780, 40):
            cv2.line(image, (x, 200), (min(x + 9, 799), 200),
                     (0, 0, 0), 2, cv2.LINE_8)
        candidate = {
            "axis": "y",
            "coordinate": 200,
            "score": 0.62,
            "run_fraction": 0.18,
            "side": "down",
            "pair_confirmed": True,
            "detection_mode": "dashed_guide_inset_from_frame",
        }

        cleaned, diagnostic = _remove_seam_annotation_band(image, candidate)

        self.assertTrue(diagnostic["removed"])
        self.assertGreater(diagnostic["removed_line_pixels"], 0)
        self.assertEqual(diagnostic["run_fraction"], 0.18)
        before_dark = int(np.count_nonzero(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 80))
        after_dark = int(np.count_nonzero(cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) < 80))
        self.assertLess(after_dark, before_dark * 0.60)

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
