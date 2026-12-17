import sys
import unittest
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import (
    SheetBox,
    _find_panel_crop_origin_outliers,
    _mini_map_panel_origin_delta,
    _regular_grid_alignment_constraints,
    _should_apply_regular_grid_alignment,
    _solve_global_positions_isolating_pages,
    _apply_cycle_consistent_seam_overrides,
)


class ThreeSheetCropOriginOutlierTests(unittest.TestCase):
    def test_conflicting_seam_is_overridden_when_endpoint_path_confirms_visual(self):
        edges = [
            # Isolated title sheet 1 links to the stable network but must not
            # influence the cycle check for sheets 23 and 25.
            {"i": 0, "j": 1, "delta": np.array([1200.0, 50.0]),
             "axis_weights": [195.0, 169.0], "weight": 195.0, "detail": {}},
            {"i": 0, "j": 2, "delta": np.array([2400.0, 40.0]),
             "axis_weights": [195.0, 18.0], "weight": 195.0, "detail": {}},
            # Alternate Y path 23 -> 24 -> 26 -> 25.
            {"i": 1, "j": 2, "delta": np.array([1200.0, -0.8]),
             "axis_weights": [7.0, 7.8], "weight": 7.8, "detail": {}},
            {"i": 2, "j": 3, "delta": np.array([41.0, 1092.0]),
             "axis_weights": [4.7, 196.0], "weight": 196.0, "detail": {}},
            {"i": 4, "j": 3, "delta": np.array([1239.0, 6.5]),
             "axis_weights": [196.0, 3.5], "weight": 196.0, "detail": {}},
            {"i": 1, "j": 4, "delta": np.array([-1.2, 1064.0]),
             "axis_weights": [3.0, 151.9], "weight": 151.9,
             "detail": {
                 "sheet_a": 23, "sheet_b": 25,
                 "visual_page_b_minus_page_a": [-1.2, 1083.8],
                 "inliers": 41, "rms_residual_px": 0.49,
                 "page_b_minus_page_a": [-1.2, 1064.0],
                 "axis_weights": [3.0, 151.9],
                 "applied_sources": ["shared_pixel_registration", "seam_guide_normal_axis"],
                 "seam_constraint": {"axis_index": 1, "axis": "y", "delta_px": 1064.0,
                                     "applied": True, "applied_as_primary_normal_measurement": True},
             }},
            # An unrelated stable page has no Y-connection to this path.
            {"i": 5, "j": 1, "delta": np.array([100.0, 0.0]),
             "axis_weights": [10.0, 0.0], "weight": 10.0, "detail": {}},
        ]
        overrides = _apply_cycle_consistent_seam_overrides(
            6, edges, panel_extent_px=(1312.0, 1143.0), isolated_indices=[0]
        )
        self.assertEqual(len(overrides), 1)
        self.assertEqual(overrides[0]["sheet_a"], 23)
        self.assertEqual(overrides[0]["sheet_b"], 25)
        self.assertAlmostEqual(overrides[0]["independent_network_delta_px"], 1085.0, places=1)
        self.assertEqual(edges[5]["axis_weights"][1], 0.0)
        self.assertFalse(edges[5]["detail"]["seam_constraint"]["applied"])
        self.assertIn("independent_network_cycle_consensus", edges[5]["detail"]["applied_sources"])

    def test_conflicting_seam_is_not_overridden_without_an_alternate_path(self):
        edges = [
            {"i": 0, "j": 1, "delta": np.array([10.0, 100.0]),
             "axis_weights": [5.0, 150.0], "weight": 150.0,
             "detail": {
                 "sheet_a": 7, "sheet_b": 8,
                 "visual_page_b_minus_page_a": [10.0, 120.0],
                 "inliers": 40, "rms_residual_px": 0.5,
                 "page_b_minus_page_a": [10.0, 100.0],
                 "axis_weights": [5.0, 150.0],
                 "applied_sources": ["seam_guide_normal_axis"],
                 "seam_constraint": {"axis_index": 1, "axis": "y", "delta_px": 100.0,
                                     "applied": True, "applied_as_primary_normal_measurement": True},
             }},
            # This edge has X evidence only and cannot provide an alternate Y path.
            {"i": 1, "j": 2, "delta": np.array([500.0, 0.0]),
             "axis_weights": [100.0, 0.0], "weight": 100.0, "detail": {}},
        ]
        overrides = _apply_cycle_consistent_seam_overrides(
            3, edges, panel_extent_px=(1312.0, 1143.0)
        )
        self.assertEqual(overrides, [])
        self.assertEqual(edges[0]["axis_weights"][1], 150.0)
        self.assertTrue(edges[0]["detail"]["seam_constraint"]["applied"])

    def test_isolated_sheet_uses_equal_mean_of_two_neighbour_estimates(self):
        edges = [
            # Stable sheet 2 -> sheet 4 fixes the main network.
            {"i": 1, "j": 2, "delta": [1000.0, 1000.0],
             "axis_weights": [196.0, 169.0], "weight": 196.0,
             "detail": {"sheet_a": 2, "sheet_b": 4}},
            # Link from isolated sheet 1 to sheet 2 estimates (-1200, 4).
            {"i": 0, "j": 1, "delta": [1200.0, -4.0],
             "axis_weights": [195.0, 10.0], "weight": 195.0,
             "detail": {"sheet_a": 1, "sheet_b": 2}},
            # Link from isolated sheet 1 to sheet 4 estimates (2100, 20).
            # Its much stronger Y weight must not suppress the sheet-2 estimate.
            {"i": 0, "j": 2, "delta": [-1100.0, 980.0],
             "axis_weights": [10.0, 170.0], "weight": 170.0,
             "detail": {"sheet_a": 1, "sheet_b": 4}},
        ]
        result = _solve_global_positions_isolating_pages(3, edges, [0])
        self.assertIsNotNone(result)
        positions, diagnostic = result
        self.assertEqual(positions[0], (450, 12))
        self.assertEqual(diagnostic["stable_network_size"], 2)
        self.assertEqual(
            diagnostic["policy"],
            "solve stable sheet network first; place crop-origin outlier by equal-weight averaging of independent neighbour estimates without changing stable placements",
        )

    def test_crop_origin_outlier_does_not_move_the_stable_sheet_network(self):
        edges = [
            {"i": 0, "j": 1, "delta": [1200.0, 50.0],
             "axis_weights": [100.0, 20.0], "weight": 100.0,
             "detail": {"sheet_a": 1, "sheet_b": 2}},
            {"i": 0, "j": 2, "delta": [2300.0, 50.0],
             "axis_weights": [100.0, 20.0], "weight": 100.0,
             "detail": {"sheet_a": 1, "sheet_b": 3}},
            {"i": 1, "j": 2, "delta": [1000.0, 0.0],
             "axis_weights": [100.0, 100.0], "weight": 100.0,
             "detail": {"sheet_a": 2, "sheet_b": 3}},
        ]
        result = _solve_global_positions_isolating_pages(3, edges, [0])
        self.assertIsNotNone(result)
        positions, diagnostic = result
        # Sheets 2 and 3 retain their directly measured 1000 px separation;
        # conflicting links from sheet 1 cannot pull either one.
        self.assertEqual(positions[2][0] - positions[1][0], 1000)
        self.assertEqual(positions[2][1] - positions[1][1], 0)
        self.assertEqual(diagnostic["stable_network_size"], 2)
        # Diagnostics are JSON-compatible lists; solver positions are tuples.
        self.assertEqual(diagnostic["isolated_position_px"], list(positions[0]))

    def test_dark_hatched_mode_does_not_apply_exact_grid_alignment(self):
        self.assertFalse(_should_apply_regular_grid_alignment(True, seam_first_mode=True))
        self.assertTrue(_should_apply_regular_grid_alignment(True, seam_first_mode=False))
        self.assertFalse(_should_apply_regular_grid_alignment(False, seam_first_mode=False))

    def setUp(self):
        # The first page has a title block above its map viewport. The next
        # two pages have the same map viewport near the top of the page.
        self.cells = [
            SheetBox(0, 0, 80, 67, "1"),
            SheetBox(80, 0, 80, 67, "2"),
            SheetBox(160, 0, 80, 67, "3"),
        ]
        self.origins = [(0, 577), (0, 226), (0, 227)]
        self.panel_extent = (1330.0, 1143.0)

    def test_three_sheet_row_detects_single_crop_origin_outlier(self):
        result = _find_panel_crop_origin_outliers(
            self.cells, self.origins, panel_extent_px=self.panel_extent
        )
        self.assertIn(0, result["row_y"])
        self.assertEqual(result["row_y"][0]["members"], [1, 2, 3])
        self.assertAlmostEqual(result["row_y"][0]["median_px"], 227.0)

    def test_right_neighbour_prior_does_not_inherit_title_page_y_offset(self):
        result, diagnostic = _mini_map_panel_origin_delta(
            0, 1, "right", self.origins, self.cells,
            _find_panel_crop_origin_outliers(
                self.cells, self.origins, panel_extent_px=self.panel_extent
            ),
        )
        self.assertEqual(result, (0.0, 0.0))
        self.assertEqual(diagnostic["source_delta_px"], [0.0, -351.0])
        self.assertEqual(diagnostic["applied_delta_px"], [0.0, 0.0])
        self.assertEqual(
            diagnostic["ignored_axes"][0]["reason"],
            "single_panel_crop_origin_outlier_in_three_or_more_sheet_row",
        )

    def test_row_alignment_suppresses_outlier_and_overrides_weak_visual_axis(self):
        edges = [
            {
                "i": 0, "j": 1, "delta": [1251.0, -351.0],
                "axis_weights": [195.0, 18.0],
                "detail": {
                    "page_b_minus_page_a": [1251.0, -351.0],
                    "axis_weights": [195.0, 18.0],
                    "weight": 195.0,
                    "applied_sources": ["seam_guide_normal_axis"],
                    "status": "seam_regular_grid_aligned",
                    "visual_page_b_minus_page_a": None,
                },
            },
            {
                "i": 1, "j": 2, "delta": [1234.0, 1.0],
                "axis_weights": [196.0, 3.5],
                "detail": {
                    "page_b_minus_page_a": [1234.0, 1.0],
                    "axis_weights": [196.0, 3.5],
                    "weight": 196.0,
                    "applied_sources": ["shared_pixel_registration"],
                    "status": "matched",
                    "visual_page_b_minus_page_a": [1234.0, 1.0],
                },
            },
        ]
        constraints = _regular_grid_alignment_constraints(
            edges, self.cells, self.origins, panel_extent_px=self.panel_extent
        )
        first_pair = next(
            item for item in constraints
            if (item["sheet_a"], item["sheet_b"]) == (1, 2)
        )
        self.assertEqual(first_pair["axis"], "y")
        self.assertEqual(first_pair["delta_px"], 0.0)
        self.assertTrue(first_pair["crop_origin_delta_suppressed"])
        self.assertEqual(edges[0]["delta"][1], 0.0)
        # The second pair has a strong X match but weak Y evidence. Since
        # mini-map row alignment is stronger on Y, it must supply that axis.
        second_pair = next(
            item for item in constraints
            if (item["sheet_a"], item["sheet_b"]) == (2, 3)
        )
        self.assertEqual(second_pair["delta_px"], 1.0)
        self.assertFalse(second_pair["crop_origin_delta_suppressed"])
        self.assertEqual(edges[1]["delta"][1], 1.0)
        self.assertEqual(edges[1]["detail"]["regular_grid_alignment_constraint"]["axis"], "y")

    def test_two_sheet_group_is_not_guessed_as_an_outlier(self):
        result = _find_panel_crop_origin_outliers(
            self.cells[:2], self.origins[:2], panel_extent_px=self.panel_extent
        )
        self.assertEqual(result, {"row_y": {}, "column_x": {}})

    def test_multiple_shifted_pages_are_not_silently_classified(self):
        ambiguous = [(0, 577), (0, 226), (0, 250)]
        result = _find_panel_crop_origin_outliers(
            self.cells, ambiguous, panel_extent_px=self.panel_extent
        )
        self.assertEqual(result["row_y"], {})

    def test_column_outlier_is_suppressed_only_for_vertical_neighbours(self):
        cells = [
            SheetBox(0, 0, 80, 67, "1"),
            SheetBox(0, 67, 80, 67, "2"),
            SheetBox(0, 134, 80, 67, "3"),
        ]
        origins = [(577, 0), (226, 0), (227, 0)]
        outliers = _find_panel_crop_origin_outliers(
            cells, origins, panel_extent_px=self.panel_extent
        )
        self.assertIn(0, outliers["column_x"])
        result, diagnostic = _mini_map_panel_origin_delta(
            0, 1, "down", origins, cells, outliers
        )
        self.assertEqual(result, (0.0, 0.0))
        self.assertEqual(diagnostic["ignored_axes"][0]["axis"], "x")


if __name__ == "__main__":
    unittest.main()
