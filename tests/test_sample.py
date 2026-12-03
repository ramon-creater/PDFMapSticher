import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import assemble_pdf


class SamplePdfStitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        cls.out = ROOT / "tests" / "_output"
        cls.out.mkdir(exist_ok=True)
        # Coordinates relative to the selected minimap crop on page 1.
        # Labels were read from the printed numbers inside the four sheet boxes.
        cls.cells = [
            (75, 158, 29, 30, 1),
            (92, 127, 29, 31, 2),
            (120, 139, 29, 30, 3),
            (148, 138, 29, 30, 4),
        ]
        cls.mini = (420, 465, 180, 235)

    def test_full_range_uses_explicit_sheet_mapping(self):
        result = assemble_pdf(
            str(self.pdf), 1, 4, self.mini, str(self.out),
            remove_minimap=False, sheet_cells=self.cells,
            page_sheet_numbers=[1, 2, 3, 4],
        )
        self.assertEqual([p.page_number for p in result.pages], [1, 2, 3, 4])
        self.assertTrue(Path(result.output_path).exists())
        report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
        self.assertEqual(report["page_sheet_numbers"], [1, 2, 3, 4])
        self.assertIn("no hatch recognition", report["method"])
        self.assertTrue(Path(result.debug_path).exists())
        # Sheets 1/2 and 2/3 have little shared map content. Horizontal seam
        # labels constrain Y. For sheet 1/2, X is now measured from both
        # parallel coloured borders of the same road object; for 2/3, Y remains
        # measured from paired perpendicular ticks.
        pairs = {(m["sheet_a"], m["sheet_b"]): m for m in report["pairwise_matches"]}
        pair12 = pairs[(1, 2)]
        self.assertEqual(pair12["status"], "seam_label_object_boundary_matched")
        self.assertEqual(pair12["seam_label_match"]["measured_axis"], "y")
        self.assertGreaterEqual(pair12["seam_label_match"]["inliers"], 10)
        self.assertLess(pair12["seam_label_match"]["rms_residual_px"], 2.0)
        # The two parallel coloured road boundaries provide independent X
        # measurements. Their median is preferred over a single short tick.
        self.assertAlmostEqual(pair12["page_b_minus_page_a"][0], 763.0, delta=2.0)
        self.assertAlmostEqual(pair12["page_b_minus_page_a"][1], -1409.1, delta=4.0)
        self.assertIsNotNone(pair12["object_boundary_match"])
        self.assertTrue(pair12["object_boundary_match"]["applied"])
        self.assertEqual(len(pair12["object_boundary_match"]["individual_boundary_deltas_px"]), 2)
        self.assertLess(pair12["object_boundary_match"]["boundary_delta_dispersion_px"], 7.0)
        self.assertFalse(pair12["seam_corner_match"]["applied"])

        pair23 = pairs[(2, 3)]
        # The vertical physical seam supplies X; the matched vertical label
        # is retained as a validation signal, not counted as an applied source.
        self.assertEqual(pair23["status"], "seam_corner_matched")
        self.assertIsNone(pair23.get("object_boundary_match"))
        self.assertEqual(pair23["seam_label_match"]["measured_axis"], "x")
        self.assertFalse(pair23["seam_label_match"]["applied"])
        self.assertTrue(pair23["seam_label_match"]["used_as_boundary_validation_only"])
        self.assertGreaterEqual(pair23["seam_label_match"]["inliers"], 10)
        self.assertLess(pair23["seam_label_match"]["rms_residual_px"], 2.0)
        self.assertAlmostEqual(pair23["page_b_minus_page_a"][0], 1332.5, delta=4.0)
        self.assertAlmostEqual(pair23["page_b_minus_page_a"][1], 549.0, delta=5.0)
        self.assertEqual(pair23["seam_corner_match"]["tangent_axis"], "y")
        self.assertTrue(pair23["seam_corner_match"]["applied"])
        # Pages 3/4 have shared drawing content: SIFT determines both axes;
        # the seam guide independently confirms the measured X translation.
        pair34 = next(m for m in report["pairwise_matches"]
                      if (m["sheet_a"], m["sheet_b"]) == (3, 4))
        self.assertEqual(pair34["status"], "matched")
        self.assertGreater(pair34["inliers"], 30)
        self.assertTrue(pair34["seam_constraint"]["validated_by_visual_match"])
        self.assertFalse(pair34["seam_constraint"]["applied"])

    def test_range_can_start_at_second_pdf_page_and_use_sheet_ids(self):
        result = assemble_pdf(
            str(self.pdf), 2, 4, self.mini, str(self.out),
            remove_minimap=False, sheet_cells=self.cells,
            page_sheet_numbers=[2, 3, 4],
        )
        self.assertEqual([p.page_number for p in result.pages], [2, 3, 4])
        self.assertTrue(Path(result.output_path).exists())

    def test_wrong_number_count_is_reported(self):
        with self.assertRaisesRegex(ValueError, "номеров листов"):
            assemble_pdf(
                str(self.pdf), 1, 4, self.mini, str(self.out),
                remove_minimap=False, sheet_cells=self.cells,
                page_sheet_numbers=[1, 2, 3],
            )

    def test_unknown_sheet_id_is_reported(self):
        with self.assertRaisesRegex(ValueError, "не размечены номера листов"):
            assemble_pdf(
                str(self.pdf), 1, 4, self.mini, str(self.out),
                remove_minimap=False, sheet_cells=self.cells,
                page_sheet_numbers=[1, 2, 3, 5],
            )


if __name__ == "__main__":
    unittest.main()
