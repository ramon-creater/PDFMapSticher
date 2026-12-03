import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import assemble_pdf, auto_detect_minimap_mapping


class SeamCleanupIntegrationTest(unittest.TestCase):
    def test_1767_document_removes_detected_seam_guides(self):
        pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        calibration = auto_detect_minimap_mapping(str(pdf), 1, 4, dpi=200)
        with tempfile.TemporaryDirectory() as tmp:
            result = assemble_pdf(
                str(pdf), 1, 4, tuple(calibration["mini_rect"]), tmp,
                dpi=200,
                remove_minimap=False,
                remove_seam_lines=True,
                sheet_cells=calibration["sheet_cells"],
                page_sheet_numbers=calibration["page_sheet_numbers"],
            )
            self.assertTrue(Path(result.output_path).exists())
            report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
            self.assertTrue(report["removed_seam_annotations"])
            removed = [x for x in report["seam_annotation_removal"] if x.get("removed")]
            self.assertGreaterEqual(len(removed), 4)
            self.assertLessEqual(abs(report["output_size_px"][0] - 4893), 1)
            self.assertEqual(report["output_size_px"][1], 2838)


if __name__ == "__main__":
    unittest.main()
