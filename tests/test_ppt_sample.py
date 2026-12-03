import json
import sys
import unittest
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import assemble_pdf


class PPTTestPdfRangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "PPT_testpdf-25-33.pdf"
        cls.out = ROOT / "tests" / "_output"
        cls.out.mkdir(exist_ok=True)
        cls.dpi = 200
        doc = fitz.open(cls.pdf)

        # The test mini-map was measured from page 1's embedded raster, then
        # converted to the common 200-DPI full-page render coordinate system.
        def raw_to_render(page_index, rect_raw):
            page = doc[page_index]
            xref = page.get_images(full=True)[0][0]
            meta = doc.extract_image(xref)
            image_rect = page.get_image_rects(xref)[0]
            sx = image_rect.width / meta["width"] * cls.dpi / 72.0
            sy = image_rect.height / meta["height"] * cls.dpi / 72.0
            ox = image_rect.x0 * cls.dpi / 72.0
            oy = image_rect.y0 * cls.dpi / 72.0
            x, y, w, h = rect_raw
            return (round(ox + x * sx), round(oy + y * sy),
                    round(w * sx), round(h * sy))

        cls.mini = raw_to_render(0, (560, 789, 82, 120))
        page0 = doc[0]
        xref0 = page0.get_images(full=True)[0][0]
        meta0 = doc.extract_image(xref0)
        rect0 = page0.get_image_rects(xref0)[0]
        cell_sx = rect0.width / meta0["width"] * cls.dpi / 72.0
        cell_sy = rect0.height / meta0["height"] * cls.dpi / 72.0
        raw_cells = [
            (60, 0, 22, 31, 1),
            (0, 30, 30, 29, 2),
            (30, 30, 30, 29, 3),
            (60, 30, 22, 29, 4),
            (0, 58, 30, 31, 5),
            (30, 58, 30, 31, 6),
            (60, 58, 22, 31, 7),
            (30, 87, 30, 33, 8),
            (60, 87, 22, 33, 9),
        ]
        cls.cells = [
            (round(x * cell_sx), round(y * cell_sy),
             round(w * cell_sx), round(h * cell_sy), sid)
            for x, y, w, h, sid in raw_cells
        ]
        # Crop was calibrated on page 3, not on the first page of the range.
        cls.crop = raw_to_render(2, (23, 72, 628, 674))
        doc.close()

    def test_all_nine_pages_with_crop_reference_on_page_three(self):
        result = assemble_pdf(
            str(self.pdf), 1, 9, self.mini, str(self.out), dpi=self.dpi,
            crop_rect=self.crop, crop_reference_page=3,
            sheet_cells=self.cells, page_sheet_numbers=list(range(1, 10)),
        )
        self.assertTrue(Path(result.output_path).exists())
        self.assertTrue(Path(result.debug_path).exists())
        report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
        self.assertEqual(report["manual_crop_reference_pdf_page"], 3)
        self.assertEqual(report["page_sheet_numbers"], list(range(1, 10)))
        self.assertEqual(report["render_dpi_all_pages"], self.dpi)
        self.assertTrue(report["all_pages_rendered_at_common_dpi"])
        self.assertEqual(len(report["pages"]), 9)
        self.assertEqual(report["registration_model"]["transform"], "translation_only")
        self.assertFalse(report["registration_model"]["scale_allowed"])
        self.assertFalse(report["registration_model"]["rotation_allowed"])

        # Important regression: pages 2 and 3 have a real pixel overlap. The
        # old mini-map-only layout placed them edge-to-edge at 1310 px. Pixel
        # registration must refine that to about 1107 px (roughly 203 px overlap).
        pairs = {(m["sheet_a"], m["sheet_b"]): m for m in report["pairwise_matches"]}
        p23 = pairs[(2, 3)]
        self.assertEqual(p23["status"], "matched")
        self.assertGreater(p23["inliers"], 100)
        self.assertGreater(p23["overlap_estimate_px"][0], 150)
        self.assertLess(p23["overlap_estimate_px"][0], 260)

        # Pages 2 and 5 are a vertical neighbour pair and must also be aligned
        # using their shared content rather than the rough marked boxes alone.
        p25 = pairs[(2, 5)]
        self.assertEqual(p25["status"], "matched")
        self.assertGreater(p25["inliers"], 50)
        self.assertGreater(p25["overlap_estimate_px"][1], 120)
        self.assertLess(p25["overlap_estimate_px"][1], 240)

        # Accepted pixel matches remain primary; a seam candidate must not
        # override their measured translations.
        for pair in (p23, p25):
            seam = pair.get("seam_constraint")
            if seam is not None:
                self.assertFalse(seam.get("applied", False))

        # The pair constraints should agree after the global solve to within a
        # few pixels; this guards against independent tile placements.
        for edge in report["pairwise_matches"]:
            residual = edge.get("global_residual_px", [999, 999])
            self.assertLess(max(abs(residual[0]), abs(residual[1])), 5.0)


if __name__ == "__main__":
    unittest.main()
