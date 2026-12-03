import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import stitcher_core as core


class MiniMapCacheAndRoiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_pdf = ROOT / "examples" / "staggered_26_sheet_minimap.pdf"

    def _make_two_page_26_pdf(self, folder: Path) -> Path:
        src = fitz.open(str(self.source_pdf))
        image = core.load_page_image(src[0], dpi=96)
        src.close()
        component = core._fit_staggered_26_dark_grid(image)
        self.assertIsNotNone(component)
        second = image.copy()
        for index in (0, 1):
            box = component["cells"][index]
            mx, my = int(box.w * 0.15), int(box.h * 0.15)
            x0, x1 = box.x + mx, box.x + box.w - mx
            y0, y1 = box.y + my, box.y + box.h - my
            second[y0:y1, x0:x1] = 255
            if index == 1:
                for x in range(x0 - (y1 - y0), x1, 6):
                    p1 = (max(x, x0), y0 + max(0, x0 - x))
                    p2 = (min(x + (y1 - y0), x1 - 1),
                          y0 + min(y1 - y0 - 1, x1 - 1 - x))
                    cv2.line(second, p1, p2, (15, 15, 15), 1)
        first_png = folder / "first.png"
        second_png = folder / "second.png"
        cv2.imwrite(str(first_png), image)
        cv2.imwrite(str(second_png), second)
        output = folder / "two_page_26.pdf"
        doc = fitz.open()
        for png in (first_png, second_png):
            page = doc.new_page(width=595, height=842)
            page.insert_image(page.rect, filename=str(png))
        doc.save(str(output))
        doc.close()
        return output

    def test_26_grid_uses_one_full_page_plus_roi_on_later_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = self._make_two_page_26_pdf(Path(tmp))
            result = core._auto_detect_minimap_mapping_uncached(str(pdf), 1, 2, dpi=96)
            self.assertEqual(result["mapping_strategy"], "staggered_26_per_page_thumbnail_roi_global_assignment")
            self.assertEqual(result["active_cell_indices"], [0, 1])
            self.assertEqual(result["confidence"]["full_page_renders"], 1)
            self.assertEqual(result["confidence"]["thumbnail_renders"], 1)
            self.assertEqual(result["confidence"]["minimap_roi_renders"], 1)
            self.assertEqual(result["minimap_cell_count"], 26)


    def _make_full_26_page_pdf(self, folder: Path) -> Path:
        src = fitz.open(str(self.source_pdf))
        reference = core.load_page_image(src[0], dpi=96)
        src.close()
        component = core._fit_staggered_26_dark_grid(reference, require_active_hatch=False)
        self.assertIsNotNone(component)
        rx, ry, rw, rh = map(int, component["rect"])
        crop = reference[ry:ry + rh, rx:rx + rw].copy()
        self.assertEqual(len(component["cells"]), 26)

        # Keep the 26-cell topology but erase every interior, so the active
        # page hatch is the only dark fill cue.  Grid rules and the blue route
        # annotation remain visible and may cross cell borders.
        for box in component["cells"]:
            mx, my = int(box.w * 0.15), int(box.h * 0.15)
            x0, y0 = box.x - rx + mx, box.y - ry + my
            x1, y1 = box.x - rx + box.w - mx, box.y - ry + box.h - my
            crop[y0:y1, x0:x1] = 255

        output = folder / "full_26_pages_variable_minimap_position.pdf"
        doc = fitz.open()
        page_h, page_w = reference.shape[:2]
        # Reproduce the layout variation seen in the user's two real pages:
        # the mini-map can move vertically by more than 12% of the page height.
        y_offsets = [0, -140, -92, -45, 28, -118, -64, 16, -24, -105,
                     36, -78, -12]
        x_offsets = [0, 0, 4, -5, 0, 6, -3]
        for active_index in range(26):
            image = np.full_like(reference, 255)
            ox = x_offsets[active_index % len(x_offsets)]
            oy = y_offsets[active_index % len(y_offsets)]
            paste_x = int(np.clip(rx + ox, 0, page_w - rw))
            paste_y = int(np.clip(ry + oy, 0, page_h - rh))
            local = crop.copy()
            active_box = component["cells"][active_index]
            mx, my = int(active_box.w * 0.15), int(active_box.h * 0.15)
            x0 = active_box.x - rx + mx
            y0 = active_box.y - ry + my
            x1 = active_box.x - rx + active_box.w - mx
            y1 = active_box.y - ry + active_box.h - my
            # Draw a dark diagonal hatch inside exactly the current cell.
            for x in range(x0 - (y1 - y0), x1, 6):
                p1 = (max(x, x0), y0 + max(0, x0 - x))
                p2 = (min(x + (y1 - y0), x1 - 1),
                      y0 + min(y1 - y0 - 1, x1 - 1 - x))
                cv2.line(local, p1, p2, (15, 15, 15), 1)
            image[paste_y:paste_y + rh, paste_x:paste_x + rw] = local
            page_png = folder / f"page_{active_index + 1:02d}.png"
            self.assertTrue(cv2.imwrite(str(page_png), image))
            page = doc.new_page(width=595, height=842)
            page.insert_image(page.rect, filename=str(page_png))
        doc.save(output)
        doc.close()
        return output

    def _make_actual_uploaded_pair_pdf(self, folder: Path) -> Path:
        first = self.source_pdf
        second = ROOT / "examples" / "staggered_26_sheet_minimap_page_2.pdf"
        self.assertTrue(second.is_file())
        output = folder / "actual_uploaded_pages_1_and_2.pdf"
        merged = fitz.open()
        for source_path in (first, second):
            src = fitz.open(str(source_path))
            src_page = src[0]
            page = merged.new_page(width=src_page.rect.width, height=src_page.rect.height)
            page.show_pdf_page(page.rect, src, 0)
            src.close()
        merged.save(output)
        merged.close()
        return output

    def test_full_26_page_document_uses_one_full_render_and_25_roi_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pdf = self._make_full_26_page_pdf(folder)
            result = core._auto_detect_minimap_mapping_uncached(str(pdf), 1, 26, dpi=96)
            self.assertEqual(result["mapping_strategy"], "staggered_26_per_page_thumbnail_roi_global_assignment")
            self.assertEqual(result["active_cell_indices"], list(range(26)))
            self.assertEqual(result["page_sheet_numbers"], list(range(1, 27)))
            self.assertEqual(result["confidence"]["full_page_renders"], 1)
            self.assertEqual(result["confidence"]["thumbnail_renders"], 25)
            self.assertEqual(result["confidence"]["minimap_roi_renders"], 25)
            self.assertTrue(result["confidence"]["page_specific_minimap_rects"])
            rect_y = [rect[1] for rect in result["page_minimap_rects"]]
            self.assertGreater(max(rect_y) - min(rect_y), 80)
            self.assertEqual(result["minimap_cell_count"], 26)

    def test_global_assignment_resolves_duplicate_local_hatch_winners(self):
        # Two pages prefer cell 1 locally. Cross-page evidence and a one-to-one
        # assignment should still map the second page to cell 2 when its hatch
        # remains a credible candidate after suppressing per-cell background.
        scores = np.full((8, 8), 0.01, dtype=np.float64)
        for index in range(8):
            scores[index, index] = 0.20
        scores[1, 0] = 0.32  # misleading local maximum on page 2
        result = core._assign_hatched_cells_globally(scores, cross_page_baseline=True)
        self.assertIsNotNone(result)
        self.assertTrue(result["confidence"])
        self.assertEqual(result["assigned_indices"], list(range(8)))
        self.assertEqual(result["local_best_indices"][:2], [0, 0])
        self.assertGreaterEqual(result["minimum_assignment_share"], 0.28)
        self.assertEqual(result["local_duplicate_count"], 1)

    def test_26_page_roi_assignment_recovers_when_two_pages_share_local_argmax(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pdf = self._make_full_26_page_pdf(folder)
            # Artificially add a denser hatch into cell 1 on page 2. This makes
            # page 2's local argmax point to cell 1 even though its true active
            # sheet remains cell 2. Global assignment should resolve the pair.
            image_path = folder / "page_02.png"
            page2 = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            # The synthetic fixture deliberately moves the mini-map upward on
            # page 2. Use that page's detected geometry; reusing page 1's cell
            # coordinates would edit unrelated map pixels and weaken the test.
            component = core._fit_staggered_26_dark_grid(
                page2, require_active_hatch=False
            )
            self.assertIsNotNone(component)
            box = component["cells"][0]
            mx, my = int(box.w * 0.15), int(box.h * 0.15)
            x0, y0 = box.x + mx, box.y + my
            x1, y1 = box.x + box.w - mx, box.y + box.h - my
            for x in range(x0 - (y1 - y0), x1, 3):
                p1 = (max(x, x0), y0 + max(0, x0 - x))
                p2 = (min(x + (y1 - y0), x1 - 1),
                      y0 + min(y1 - y0 - 1, x1 - 1 - x))
                cv2.line(page2, p1, p2, (10, 10, 10), 1)
            self.assertTrue(cv2.imwrite(str(image_path), page2))

            # Rebuild the 26-page PDF with the modified second sheet image.
            modified = fitz.open()
            for index in range(26):
                page = modified.new_page(width=595, height=842)
                page.insert_image(page.rect, filename=str(folder / f"page_{index + 1:02d}.png"))
            modified_pdf = folder / "ambiguous_local_argmax_26.pdf"
            modified.save(str(modified_pdf))
            modified.close()

            logs = []
            result = core._auto_detect_minimap_mapping_uncached(
                str(modified_pdf), 1, 26, dpi=96, log=logs.append
            )
            self.assertEqual(
                result["mapping_strategy"],
                "staggered_26_per_page_thumbnail_roi_global_assignment",
            )
            self.assertEqual(result["active_cell_indices"], list(range(26)))
            self.assertTrue(result["confidence"]["global_one_to_one_assignment"])
            self.assertGreaterEqual(result["confidence"]["local_duplicate_count"], 1)
            self.assertTrue(any("локальный максимум указывал" in item for item in logs))
            self.assertEqual(result["confidence"]["full_page_renders"], 1)
            self.assertEqual(result["confidence"]["minimap_roi_renders"], 25)

    def test_actual_uploaded_pages_1_and_2_use_page_specific_roi(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = self._make_actual_uploaded_pair_pdf(Path(tmp))
            for dpi in (96, 120, 200):
                with self.subTest(dpi=dpi):
                    result = core._auto_detect_minimap_mapping_uncached(
                        str(pdf), 1, 2, dpi=dpi
                    )
                    self.assertEqual(
                        result["mapping_strategy"],
                        "staggered_26_per_page_thumbnail_roi_global_assignment",
                    )
                    self.assertEqual(result["active_cell_indices"], [0, 1])
                    self.assertEqual(result["page_sheet_numbers"], [1, 2])
                    self.assertEqual(result["minimap_cell_count"], 26)
                    self.assertEqual(result["confidence"]["full_page_renders"], 1)
                    self.assertEqual(result["confidence"]["thumbnail_renders"], 1)
                    self.assertEqual(result["confidence"]["minimap_roi_renders"], 1)
                    self.assertGreater(
                        result["page_minimap_rects"][0][1]
                        - result["page_minimap_rects"][1][1],
                        int(0.10 * 842 * dpi / 72),
                    )

    def test_actual_uploaded_pair_passes_per_page_roi_rectangles_to_assembler(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pdf = self._make_actual_uploaded_pair_pdf(folder)
            mapping = core._auto_detect_minimap_mapping_uncached(
                str(pdf), 1, 2, dpi=96
            )
            result = core.assemble_pdf(
                str(pdf), 1, 2, tuple(mapping["mini_rect"]), str(folder),
                dpi=96,
                remove_minimap=True,
                sheet_cells=mapping["sheet_cells"],
                page_sheet_numbers=mapping["page_sheet_numbers"],
                minimap_method=mapping["method"],
                page_minimap_rects=mapping["page_minimap_rects"],
            )
            self.assertTrue(Path(result.output_path).is_file())
            self.assertGreater(Path(result.output_path).stat().st_size, 10_000)
            self.assertTrue(Path(result.report_path).is_file())

    def test_page_2_is_recognised_as_active_cell_2_on_its_own(self):
        page_2 = ROOT / "examples" / "staggered_26_sheet_minimap_page_2.pdf"
        for dpi in (96, 120, 200):
            with self.subTest(dpi=dpi):
                result = core.auto_detect_minimap_mapping(str(page_2), 1, 1, dpi=dpi)
                self.assertEqual(result["minimap_cell_count"], 26)
                self.assertEqual(result["active_cell_indices"], [1])
                self.assertEqual(result["page_sheet_numbers"], [2])

    def test_second_recognition_uses_persistent_cache_without_opening_pdf_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            os.environ["PDFMAPSTITCHER_CACHE_DIR"] = str(cache_dir)
            try:
                first = core.auto_detect_minimap_mapping(str(self.source_pdf), 1, 1, dpi=120)
                with patch.object(core.fitz, "open", side_effect=AssertionError("PDF page should not be opened on cache hit")):
                    logs = []
                    second = core.auto_detect_minimap_mapping(
                        str(self.source_pdf), 1, 1, dpi=120, log=logs.append
                    )
                self.assertEqual(first["active_cell_indices"], second["active_cell_indices"])
                self.assertTrue(any("кэш" in item.lower() for item in logs))
                self.assertEqual(len(list(cache_dir.glob("minimap_*.json"))), 1)
            finally:
                os.environ.pop("PDFMAPSTITCHER_CACHE_DIR", None)


if __name__ == "__main__":
    unittest.main()
