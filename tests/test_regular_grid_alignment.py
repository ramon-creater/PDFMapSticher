import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import SheetBox, _regular_grid_alignment_constraints, _enforce_regular_grid_alignment


class RegularGridAlignmentTests(unittest.TestCase):
    def setUp(self):
        # Mini-map coordinates from the attached 13-sheet PDF.  Two regular
        # grids are visible: 3/4/5 over 9/10, and 6/7/8 over 11/12/13.
        self.cells = [
            SheetBox(102, 143, 41, 53, "2"),
            SheetBox(143, 107, 40, 53, "3"),
            SheetBox(185, 107, 40, 53, "4"),
            SheetBox(227, 107, 41, 55, "5"),
            SheetBox(19, 196, 42, 54, "6"),
            SheetBox(61, 196, 41, 54, "7"),
            SheetBox(103, 197, 41, 53, "8"),
            SheetBox(144, 162, 40, 53, "9"),
            SheetBox(185, 162, 41, 53, "10"),
            SheetBox(20, 251, 40, 53, "11"),
            SheetBox(61, 251, 41, 53, "12"),
            SheetBox(103, 251, 41, 53, "13"),
        ]
        # Panel origins are in selected-page order, corresponding to sheets 2–13.
        self.origins = [
            (0, 144),  # 2
            (0, 144),  # 3
            (0, 148),  # 4
            (0, 145),  # 5
            (0, 144),  # 6
            (0, 0),    # 7
            (0, 0),    # 8
            (0, 145),  # 9
            (0, 147),  # 10
            (0, 144),  # 11
            (0, 144),  # 12
            (0, 146),  # 13
        ]

    @staticmethod
    def _edge(i, j, delta, weights, corner_axis=None):
        detail = {
            "i": i, "j": j,
            "sheet_a": i + 2, "sheet_b": j + 2,
            "status": "seam_corner_matched",
            "page_b_minus_page_a": list(delta),
            "axis_weights": list(weights),
            "weight": max(weights),
            "applied_sources": ["seam_guide_normal_axis", "paired_perpendicular_corners"],
            "seam_corner_match": ({"tangent_axis_index": corner_axis, "applied": True}
                                   if corner_axis is not None else None),
        }
        return {"i": i, "j": j, "delta": list(delta),
                "axis_weights": list(weights), "detail": detail}

    def test_sheet_5_is_aligned_to_row_of_sheets_3_and_4(self):
        edge = self._edge(2, 3, [818.0, 18.3], [15.0, 9.6], corner_axis=1)
        constraints = _regular_grid_alignment_constraints([edge], self.cells, self.origins)
        self.assertAlmostEqual(edge["delta"][1], -3.0, places=6)
        self.assertEqual(edge["axis_weights"][1], 18.0)
        self.assertEqual(edge["detail"]["regular_grid_alignment_constraint"]["grid_kind"], "row")
        self.assertTrue(edge["detail"]["seam_corner_match"]["superseded_by_regular_grid_alignment"])
        self.assertIn("mini_map_regular_grid_row_alignment", edge["detail"]["applied_sources"])
        self.assertTrue(any(c["sheet_a"] == 4 and c["sheet_b"] == 5 for c in constraints))

    def test_second_grid_row_alignment_corrects_single_tick_outlier(self):
        edge = self._edge(4, 5, [819.0, -164.85], [16.0, 9.7], corner_axis=1)
        constraints = _regular_grid_alignment_constraints([edge], self.cells, self.origins)
        # Sheet 6 is the one crop-origin outlier in the 6/7/8 row. Its
        # tangential crop delta is therefore suppressed; the mini-map row
        # alignment replaces the spurious corner/tick translation with zero.
        self.assertAlmostEqual(edge["delta"][1], 0.0, places=6)
        self.assertEqual(edge["axis_weights"][0], 16.0)  # seam-normal X preserved
        self.assertEqual(edge["axis_weights"][1], 18.0)
        check = edge["detail"]["regular_grid_alignment_check"]
        self.assertTrue(check["applied"])
        self.assertEqual(check["outlier_sheets"], ["6"])
        self.assertTrue(check["crop_origin_delta_suppressed"])
        self.assertEqual(check["source_crop_origin_delta_px"], -144.0)
        self.assertFalse(edge["detail"]["seam_corner_match"]["applied"])
        self.assertTrue(edge["detail"]["seam_corner_match"]["superseded_by_regular_grid_alignment"])
        self.assertEqual(len(constraints), 1)
        self.assertEqual(constraints[0]["delta_px"], 0.0)

    def test_sheet_2_to_8_keeps_horizontal_seam_y_and_aligns_column_x(self):
        edge = self._edge(0, 6, [-4.5, 987.0], [9.4, 13.0], corner_axis=0)
        _regular_grid_alignment_constraints([edge], self.cells, self.origins)
        self.assertAlmostEqual(edge["delta"][0], 0.0, places=6)
        self.assertAlmostEqual(edge["delta"][1], 987.0, places=6)
        self.assertEqual(edge["axis_weights"][0], 18.0)
        self.assertEqual(edge["axis_weights"][1], 13.0)
        self.assertEqual(edge["detail"]["regular_grid_alignment_constraint"]["grid_kind"], "column")

    def test_column_alignment_is_independent_of_vertical_seam_measurement(self):
        edge = self._edge(1, 7, [8.4, 1069.0], [10.0, 16.0], corner_axis=0)
        _regular_grid_alignment_constraints([edge], self.cells, self.origins)
        self.assertAlmostEqual(edge["delta"][0], 0.0, places=6)
        self.assertAlmostEqual(edge["delta"][1], 1069.0, places=6)
        self.assertEqual(edge["axis_weights"][1], 16.0)


    def test_hard_projection_keeps_regular_columns_and_rows_exact(self):
        # Simulate the drift seen in v0.1.23: sheet 8 was 16 px left of sheet 2,
        # and sheet 5 was a few pixels below the row of sheets 3 and 4.
        positions = [
            (0, 0),       # 2
            (811, -1168), # 3
            (1627, -1166),# 4
            (2445, -1169),# 5
            (-1666, 1080),# 6
            (-849, 928),  # 7
            (-16, 929),   # 8
            (814, -95),   # 9
            (1634, -91),  # 10
            (-1661, 2161),# 11
            (-848, 2168), # 12
            (-21, 2169),  # 13
        ]
        constraints = [
            {"i": 0, "j": 6, "axis_index": 0, "delta_px": 0, "sheet_a": 2, "sheet_b": 8},
            {"i": 6, "j": 11, "axis_index": 0, "delta_px": 0, "sheet_a": 8, "sheet_b": 13},
            {"i": 1, "j": 7, "axis_index": 0, "delta_px": 0, "sheet_a": 3, "sheet_b": 9},
            {"i": 2, "j": 8, "axis_index": 0, "delta_px": 0, "sheet_a": 4, "sheet_b": 10},
            {"i": 4, "j": 9, "axis_index": 0, "delta_px": 0, "sheet_a": 6, "sheet_b": 11},
            {"i": 5, "j": 10, "axis_index": 0, "delta_px": 0, "sheet_a": 7, "sheet_b": 12},
            {"i": 1, "j": 2, "axis_index": 1, "delta_px": 4, "sheet_a": 3, "sheet_b": 4},
            {"i": 2, "j": 3, "axis_index": 1, "delta_px": -3, "sheet_a": 4, "sheet_b": 5},
            {"i": 4, "j": 5, "axis_index": 1, "delta_px": -144, "sheet_a": 6, "sheet_b": 7},
            {"i": 5, "j": 6, "axis_index": 1, "delta_px": 0, "sheet_a": 7, "sheet_b": 8},
        ]
        projected, diagnostics = _enforce_regular_grid_alignment(positions, constraints)
        self.assertEqual(projected[0][0], projected[6][0])
        self.assertEqual(projected[6][0], projected[11][0])
        self.assertEqual(projected[1][0], projected[7][0])
        self.assertEqual(projected[2][0], projected[8][0])
        self.assertEqual(projected[1][1] + 4, projected[2][1])
        self.assertEqual(projected[2][1] - 3, projected[3][1])
        self.assertEqual(projected[4][1] - 144, projected[5][1])
        self.assertTrue(all(d["applied"] for d in diagnostics))


    def test_single_page_panel_origin_outlier_does_not_push_sheet_8_down(self):
        # The 21-sheet PDF has a stable 6-7-8-9-10 mini-map row. Page 8's
        # automatic viewport starts 15 px lower than the neighbours and is
        # classified as a single crop-origin outlier. Its tangential Y crop
        # delta is suppressed on both adjacent links; seam-normal X is retained.
        cells = [
            SheetBox(0, 0, 28, 29, "6"),
            SheetBox(28, 0, 28, 29, "7"),
            SheetBox(56, 0, 28, 29, "8"),
            SheetBox(84, 0, 28, 29, "9"),
            SheetBox(112, 0, 28, 29, "10"),
        ]
        origins = [(76, 123), (76, 122), (76, 137), (76, 123), (76, 122)]
        edges = [
            self._edge(0, 1, [680.0, -1.0], [16.0, 8.0], corner_axis=1),
            self._edge(1, 2, [680.0, 11.28], [16.0, 10.6], corner_axis=1),
            self._edge(2, 3, [680.0, 2.31], [16.0, 10.2], corner_axis=1),
            self._edge(3, 4, [680.0, -1.0], [16.0, 8.0], corner_axis=1),
        ]
        constraints = _regular_grid_alignment_constraints(
            edges, cells, origins, panel_extent_px=(698.0, 748.0)
        )
        # Ordinary neighbours still receive the crop-origin alignment; the
        # two edges touching sheet 8 are deliberately left to physical seams
        # and perpendicular ticks rather than the isolated crop detector.
        self.assertAlmostEqual(edges[0]["delta"][1], -1.0, places=6)
        self.assertAlmostEqual(edges[3]["delta"][1], -1.0, places=6)
        self.assertAlmostEqual(edges[1]["delta"][1], 0.0, places=6)
        self.assertAlmostEqual(edges[2]["delta"][1], 0.0, places=6)
        for edge in (edges[1], edges[2]):
            check = edge["detail"]["regular_grid_alignment_check"]
            self.assertTrue(check["applied"])
            self.assertEqual(check["outlier_sheets"], ["8"])
            self.assertTrue(check["crop_origin_delta_suppressed"])
            self.assertFalse(edge["detail"]["seam_corner_match"]["applied"])
            self.assertTrue(edge["detail"]["seam_corner_match"]["superseded_by_regular_grid_alignment"])
            self.assertEqual(edge["axis_weights"][0], 16.0)
            self.assertEqual(edge["axis_weights"][1], 18.0)
        self.assertEqual(len(constraints), 4)

    def test_visual_match_priority_is_evaluated_per_axis(self):
        edge = self._edge(2, 3, [818.0, 18.3], [15.0, 9.6], corner_axis=1)
        edge["detail"]["visual_page_b_minus_page_a"] = [818.0, 18.0]
        _regular_grid_alignment_constraints([edge], self.cells, self.origins)
        # The X visual estimate is preserved. Its weaker Y evidence does not
        # block the independent mini-map row constraint on Y.
        self.assertAlmostEqual(edge["delta"][0], 818.0, places=6)
        self.assertAlmostEqual(edge["delta"][1], -3.0, places=6)
        constraint = edge["detail"]["regular_grid_alignment_constraint"]
        self.assertEqual(constraint["axis"], "y")
        self.assertEqual(constraint["previous_delta_px"], 18.3)
        self.assertEqual(edge["axis_weights"][0], 15.0)
        self.assertEqual(edge["axis_weights"][1], 18.0)
        self.assertFalse(edge["detail"]["seam_corner_match"]["applied"])
        self.assertTrue(edge["detail"]["seam_corner_match"]["superseded_by_regular_grid_alignment"])

    def test_strong_visual_evidence_on_row_axis_is_not_overridden(self):
        edge = self._edge(2, 3, [818.0, 18.3], [15.0, 20.0], corner_axis=1)
        edge["detail"]["visual_page_b_minus_page_a"] = [818.0, 18.0]
        original = list(edge["delta"])
        _regular_grid_alignment_constraints([edge], self.cells, self.origins)
        self.assertEqual(edge["delta"], original)
        check = edge["detail"]["regular_grid_alignment_check"]
        self.assertFalse(check["applied"])
        self.assertEqual(check["axis"], "y")
        self.assertEqual(check["reason"], "visual registration has stronger evidence on the row-alignment axis")


    def test_reliable_visual_match_is_preserved_even_when_axis_weight_is_below_grid_weight(self):
        edge = self._edge(2, 3, [818.0, 18.3], [15.0, 5.4], corner_axis=1)
        edge["detail"].update({
            "visual_page_b_minus_page_a": [818.0, 18.0],
            "inliers": 54,
            "rms_residual_px": 0.72,
            "confidence": 0.54,
            "inlier_span_px": [51.9, 1210.4],
            "overlap_estimate_px": [73.0, 1482.4],
        })
        original = list(edge["delta"])
        constraints = _regular_grid_alignment_constraints(
            [edge], self.cells, self.origins, panel_extent_px=(1400.0, 1483.0)
        )
        self.assertEqual(edge["delta"], original)
        self.assertEqual(constraints, [])
        check = edge["detail"]["regular_grid_alignment_check"]
        self.assertFalse(check["applied"])
        self.assertTrue(check["visual_axis_quality_confirmed"])
        self.assertAlmostEqual(check["visual_delta_px"], 18.0, places=6)



if __name__ == "__main__":
    unittest.main()
