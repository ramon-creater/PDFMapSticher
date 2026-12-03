import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import auto_detect_minimap_mapping, assemble_pdf


class RedOutlineThirteenSheetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "complex_red_outline_13_sheets.pdf"

    def test_red_frame_maps_all_thirteen_pages(self):
        result = auto_detect_minimap_mapping(str(self.pdf), 1, 13, dpi=200)
        self.assertEqual(result.get("method"), "red_outline_staggered_grid")
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 14)))
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 14)))
        self.assertEqual(result["minimap_cell_count"], 13)
        self.assertEqual(len(result["page_minimap_rects"]), 13)
        self.assertEqual(result["confidence"]["grid_matched_cells"], 12)
        self.assertEqual(result["confidence"]["red_frames_detected"], 13)

    def test_partial_range_keeps_actual_sheet_numbers(self):
        result = auto_detect_minimap_mapping(str(self.pdf), 2, 5, dpi=200)
        self.assertEqual(result.get("method"), "red_outline_staggered_grid")
        self.assertEqual(result["page_sheet_numbers"], [2, 3, 4, 5])
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 14)))

    def test_paired_seam_guides_calibrate_both_axes(self):
        # Four sequential pages provide three horizontal mini-map adjacencies,
        # enough to calibrate the X scale from the printed seam guides.
        detected = auto_detect_minimap_mapping(str(self.pdf), 2, 5, dpi=120)
        with tempfile.TemporaryDirectory() as output_dir:
            result = assemble_pdf(
                str(self.pdf), 2, 5, detected["mini_rect"], output_dir,
                dpi=120, crop_rect=None,
                sheet_cells=detected["sheet_cells"],
                page_sheet_numbers=detected["page_sheet_numbers"],
                crop_reference_page=None, remove_seam_lines=False,
                minimap_method=detected.get("method"),
                page_minimap_rects=detected.get("page_minimap_rects"),
            )
            with open(result.report_path, "r", encoding="utf-8") as stream:
                report = json.load(stream)
            output_files_exist = all(Path(path).is_file() for path in result.output_paths)

        scales = report["relative_scale_px_per_index_px"]
        self.assertTrue(report["minimap_excluded_from_registration"])
        self.assertTrue(report["page_minimap_rects_detected"])
        self.assertGreater(scales["x"], 19.0)
        self.assertLess(scales["x"], 21.5)

        pairs = {
            (item["sheet_a"], item["sheet_b"]): item
            for item in report["pairwise_matches"]
        }
        for key in ((2, 3), (3, 4), (4, 5)):
            self.assertIsNotNone(pairs[key]["seam_constraint"], key)
            self.assertTrue(pairs[key]["seam_constraint"]["accepted"], key)
        # Pages 3 and 4 previously snapped to the outer page frame. The inset
        # dashed guides now determine the normal translation (~814 px at 120 DPI).
        self.assertAlmostEqual(pairs[(3, 4)]["seam_constraint"]["delta_px"], 814.0, delta=4.0)
        self.assertIn(pairs[(3, 4)]["status"], {"seam_corner_matched", "seam_assisted_fallback", "seam_regular_grid_aligned"})
        # The mini-map places sheets 3, 4 and 5 on one row. In particular,
        # sheet 5 must not be pulled downward by a single weak perpendicular tick.
        placements = {page["sheet_number"]: page["placement"] for page in report["pages"]}
        self.assertLessEqual(abs(placements[5][1] - placements[3][1]), 5)
        self.assertEqual(report["output_group_count"], 1)
        self.assertEqual(report["output_images"][0]["sheet_numbers"], [2, 3, 4, 5])
        self.assertEqual(len(result.output_paths), 1)
        self.assertTrue(output_files_exist)


    def test_disconnected_groups_export_separate_pngs(self):
        detected = auto_detect_minimap_mapping(str(self.pdf), 1, 4, dpi=120)
        with tempfile.TemporaryDirectory() as output_dir:
            result = assemble_pdf(
                str(self.pdf), 1, 4, detected["mini_rect"], output_dir,
                dpi=120, crop_rect=None,
                sheet_cells=detected["sheet_cells"],
                page_sheet_numbers=detected["page_sheet_numbers"],
                crop_reference_page=None, remove_seam_lines=False,
                minimap_method=detected.get("method"),
                page_minimap_rects=detected.get("page_minimap_rects"),
            )
            with open(result.report_path, "r", encoding="utf-8") as stream:
                report = json.load(stream)
            all_group_files_exist = all(
                Path(path).is_file() for path in result.output_paths + result.debug_paths
            )

        self.assertEqual(report["output_group_count"], 2)
        self.assertEqual([item["sheet_numbers"] for item in report["output_images"]],
                         [[1], [2, 3, 4]])
        self.assertEqual(len(result.output_paths), 2)
        self.assertEqual(len(result.debug_paths), 2)
        self.assertTrue(all_group_files_exist)


if __name__ == "__main__":
    unittest.main()
