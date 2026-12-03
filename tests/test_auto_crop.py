import json
import sys
import unittest
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import assemble_pdf, detect_map_panel, load_page_image


class AutoViewportStitchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "PPT_testpdf-25-33.pdf"
        cls.out = ROOT / "tests" / "_output_auto"
        cls.out.mkdir(exist_ok=True)
        cls.dpi = 200

        doc = fitz.open(cls.pdf)
        page = doc[0]
        xref = page.get_images(full=True)[0][0]
        meta = doc.extract_image(xref)
        rect = page.get_image_rects(xref)[0]
        sx = rect.width / meta["width"] * cls.dpi / 72.0
        sy = rect.height / meta["height"] * cls.dpi / 72.0
        ox = rect.x0 * cls.dpi / 72.0
        oy = rect.y0 * cls.dpi / 72.0
        x, y, w, h = (560, 789, 82, 120)
        cls.mini = (round(ox + x * sx), round(oy + y * sy),
                    round(w * sx), round(h * sy))
        raw_cells = [
            (60, 0, 22, 31, 1), (0, 30, 30, 29, 2),
            (30, 30, 30, 29, 3), (60, 30, 22, 29, 4),
            (0, 58, 30, 31, 5), (30, 58, 30, 31, 6),
            (60, 58, 22, 31, 7), (30, 87, 30, 33, 8),
            (60, 87, 22, 33, 9),
        ]
        cls.cells = [
            (round(cx * sx), round(cy * sy), round(cw * sx),
             round(ch * sy), sheet_id)
            for cx, cy, cw, ch, sheet_id in raw_cells
        ]
        doc.close()

    def test_inner_map_viewport_is_detected_on_each_page(self):
        doc = fitz.open(self.pdf)
        try:
            rectangles = []
            for page_no in range(9):
                image = load_page_image(doc[page_no], dpi=self.dpi)
                x0, y0, x1, y1, found = detect_map_panel(image)
                self.assertTrue(found, f"Не обнаружено внутреннее поле на странице {page_no + 1}")
                self.assertGreater(x1 - x0, int(image.shape[1] * 0.70))
                self.assertGreater(y1 - y0, int(image.shape[0] * 0.50))
                rectangles.append((x0, y0, x1, y1))
            # On page 3, this should reproduce the manual crop calibration from
            # v0.1.6 (approximately x=208, y=311, w=1310, h=1404).
            x0, y0, x1, y1 = rectangles[2]
            self.assertLessEqual(abs(x0 - 208), 4)
            self.assertLessEqual(abs(y0 - 311), 4)
            self.assertLessEqual(abs((x1 - x0) - 1310), 5)
            self.assertLessEqual(abs((y1 - y0) - 1404), 5)
        finally:
            doc.close()

    def test_nine_pages_stitch_without_manual_crop(self):
        result = assemble_pdf(
            str(self.pdf), 1, 9, self.mini, str(self.out), dpi=self.dpi,
            remove_minimap=False, sheet_cells=self.cells,
            page_sheet_numbers=list(range(1, 10)), crop_rect=None,
        )
        self.assertEqual((result.width, result.height), (3549, 5108))
        report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
        self.assertEqual(report["automatic_panel_detection"]["fallback_pages"], [])
        self.assertEqual(report["automatic_panel_detection"]["used_on_pages"], list(range(1, 10)))
        pairs = {(m["sheet_a"], m["sheet_b"]): m for m in report["pairwise_matches"]}
        self.assertEqual(pairs[(2, 3)]["status"], "matched")
        self.assertGreater(pairs[(2, 3)]["inliers"], 100)
        self.assertGreater(pairs[(2, 3)]["overlap_estimate_px"][0], 150)
        self.assertEqual(pairs[(2, 5)]["status"], "matched")
        self.assertGreater(pairs[(2, 5)]["inliers"], 50)
        self.assertGreater(pairs[(2, 5)]["overlap_estimate_px"][1], 120)
        for match in report["pairwise_matches"]:
            residual = match.get("global_residual_px", [999, 999])
            self.assertLess(max(abs(residual[0]), abs(residual[1])), 5.0)


if __name__ == "__main__":
    unittest.main()
