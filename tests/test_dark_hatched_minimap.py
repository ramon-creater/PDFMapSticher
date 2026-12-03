import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import assemble_pdf, auto_detect_minimap_mapping


class DarkHatchedMinimapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "317e8b38-36-52.pdf"

    def test_full_seventeen_page_range_uses_cross_page_consensus(self):
        result = auto_detect_minimap_mapping(str(self.pdf), 1, 17, dpi=96)

        self.assertEqual(result["method"], "dark_hatched_staggered_grid")
        self.assertEqual(result["mapping_strategy"], "cross_page_grid_consensus_and_dark_hatch")
        self.assertEqual(result["minimap_cell_count"], 17)
        self.assertEqual(result["grid_row_counts"], [6, 5, 4, 2])
        self.assertEqual(result["active_cell_indices"], list(range(17)))
        self.assertEqual(result["page_sheet_numbers"], list(range(1, 18)))
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 18)))
        self.assertEqual(len(result["page_minimap_rects"]), 17)
        self.assertGreater(result["confidence"]["minimum_grid_consensus_coverage"], 0.80)
        self.assertGreater(result["confidence"]["minimum_active_cell_score"], 0.12)
        self.assertGreater(result["confidence"]["minimum_active_cell_ratio"], 1.60)

    def test_partial_range_keeps_range_relative_ids_and_actual_grid_positions(self):
        result = auto_detect_minimap_mapping(str(self.pdf), 2, 5, dpi=120)

        self.assertEqual(result["method"], "dark_hatched_staggered_grid")
        self.assertEqual(result["minimap_cell_count"], 17)
        self.assertEqual(result["grid_row_counts"], [6, 5, 4, 2])
        self.assertEqual(result["active_cell_indices"], [1, 2, 3, 4])
        self.assertEqual(result["page_sheet_numbers"], [1, 2, 3, 4])
        self.assertEqual([cell[4] for cell in result["sheet_cells"]], list(range(1, 18)))
        self.assertEqual(len(set(result["active_cell_indices"])), 4)

    def test_detected_mapping_is_accepted_by_the_assembler(self):
        result = auto_detect_minimap_mapping(str(self.pdf), 1, 2, dpi=96)

        with tempfile.TemporaryDirectory() as output_dir:
            assembled = assemble_pdf(
                str(self.pdf), 1, 2, result["mini_rect"], output_dir,
                dpi=96, crop_rect=None, sheet_cells=result["sheet_cells"],
                page_sheet_numbers=result["page_sheet_numbers"],
                crop_reference_page=None, remove_seam_lines=False,
                minimap_method=result["method"],
                page_minimap_rects=result["page_minimap_rects"],
            )
            report = json.loads(Path(assembled.report_path).read_text(encoding="utf-8"))
            files_exist = all(
                Path(path).is_file()
                for path in assembled.output_paths + assembled.debug_paths
            )

        self.assertEqual(report["minimap_detection_method"], "dark_hatched_staggered_grid")
        self.assertTrue(report["minimap_excluded_from_registration"])
        self.assertTrue(report["page_minimap_rects_detected"])
        self.assertTrue(files_exist)


if __name__ == "__main__":
    unittest.main()
