import sys
import unittest
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import tkinter as tk
    from app import PDFMapStitcherApp
    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False


@unittest.skipUnless(TK_AVAILABLE, "Tkinter is not available")
class UIWorkflowTest(unittest.TestCase):
    def setUp(self):
        try:
            self.app = PDFMapStitcherApp()
        except tk.TclError as exc:
            self.skipTest(f"No graphical display available: {exc}")
        self.addCleanup(self.app.destroy)

    def test_pdf_selection_does_not_start_recognition_automatically(self):
        pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        with patch("app.filedialog.askopenfilename", return_value=str(pdf)):
            self.app.choose_pdf()
        self.assertFalse(self.app.auto_running)
        self.assertEqual(str(self.app.auto_button["state"]), "normal")
        self.assertEqual(self.app.start_page.get(), "1")
        self.assertEqual(self.app.end_page.get(), "4")
        self.assertIn("нажмите", self.app.auto_status_label.cget("text").lower())

    def test_single_page_26_sheet_example_allows_minimap_recognition(self):
        pdf = ROOT / "examples" / "staggered_26_sheet_minimap.pdf"
        with patch("app.filedialog.askopenfilename", return_value=str(pdf)):
            self.app.choose_pdf()
        self.assertEqual(self.app.page_count, 1)
        self.assertEqual(str(self.app.auto_button["state"]), "normal")
        self.assertIn("26 листов", self.app.auto_status_label.cget("text"))

    def test_one_page_26_recognition_runs_after_button_press(self):
        pdf = ROOT / "examples" / "staggered_26_sheet_minimap.pdf"
        with patch("app.filedialog.askopenfilename", return_value=str(pdf)):
            self.app.choose_pdf()
        self.assertEqual(self.app.page_count, 1)
        self.assertFalse(self.app.auto_running)
        self.app.auto_button.invoke()
        deadline = time.time() + 10.0
        while self.app.auto_running and time.time() < deadline:
            self.app.update()
            time.sleep(0.02)
        self.app.update()
        self.assertFalse(self.app.auto_running)
        self.assertEqual(
            len(self.app.manual_cells or []), 26,
            msg=f"status={self.app.auto_status_label.cget('text')}; "
                f"manual_cells={self.app.manual_cells}; "
                f"log={self.app.log.get('1.0', 'end')}",
        )
        self.assertEqual(str(self.app.build_button["state"]), "normal")
        self.assertIn("26 ячеек", self.app.auto_status_label.cget("text"))

    def test_range_change_updates_sheet_numbers_but_waits_for_button(self):
        pdf = ROOT / "examples" / "PPT_testpdf-25-33.pdf"
        with patch("app.filedialog.askopenfilename", return_value=str(pdf)):
            self.app.choose_pdf()
        self.app.start_page.set("2")
        self.app.end_page.set("5")
        self.assertEqual(self.app.sheet_numbers.get(), "1,2,3,4")
        self.assertFalse(self.app.auto_running)
        self.assertIsNone(self.app.auto_signature)
        self.assertEqual(str(self.app.auto_button["state"]), "normal")


    def test_minimap_assistance_button_has_a_dedicated_full_width_row(self):
        self.assertEqual(self.app.assist_button.cget("text"), "Выделить мини-схему")
        self.assertIs(self.app.assist_button.master, self.app.auto_actions_row)
        self.assertIs(self.app.auto_main_row.master, self.app.auto_frame)
        self.assertIs(self.app.auto_actions_row.master, self.app.auto_frame)
        self.app.geometry("720x900")
        self.app.update_idletasks()
        self.app.assist_button.pack(side="left")
        self.app.update_idletasks()
        self.assertGreaterEqual(
            self.app.auto_actions_row.winfo_width(),
            self.app.assist_button.winfo_reqwidth(),
        )

    def test_recognition_failure_offers_roi_assistance_before_full_manual_fallback(self):
        pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        with patch("app.filedialog.askopenfilename", return_value=str(pdf)):
            self.app.choose_pdf()
        self.assertFalse(self.app.auto_running)
        with patch("app.auto_detect_minimap_mapping", side_effect=RuntimeError("controlled test failure")):
            self.app.auto_button.invoke()
            deadline = time.time() + 5.0
            while self.app.auto_running and time.time() < deadline:
                self.app.update()
                time.sleep(0.02)
            self.app.update()
        self.assertFalse(self.app.auto_running)
        self.assertFalse(self.app.manual_section_visible)
        self.assertTrue(self.app.assist_button.winfo_ismapped())
        self.assertEqual(str(self.app.assist_button["state"]), "normal")
        self.assertEqual(str(self.app.build_button["state"]), "disabled")
        self.assertEqual(str(self.app.auto_button["state"]), "normal")

    def test_assisted_recognition_failure_keeps_roi_and_shows_full_manual_fallback(self):
        pdf = ROOT / "examples" / "1767-ПП-19-22.pdf"
        with patch("app.filedialog.askopenfilename", return_value=str(pdf)):
            self.app.choose_pdf()
        roi = (120, 140, 420, 260)
        with patch("app.auto_detect_minimap_mapping", side_effect=RuntimeError("controlled assisted failure")):
            self.app._start_auto_detection(manual_minimap_rect=roi)
            deadline = time.time() + 5.0
            while self.app.auto_running and time.time() < deadline:
                self.app.update()
                time.sleep(0.02)
            self.app.update()
        self.assertFalse(self.app.auto_running)
        self.assertTrue(self.app.manual_section_visible)
        self.assertEqual(self.app.calibration_rect, roi)
        self.assertEqual(self.app.calibration_start, 1)
        self.assertFalse(self.app.assist_button.winfo_ismapped())
        self.assertEqual(str(self.app.build_button["state"]), "disabled")
        self.assertEqual(self.app.manual_toggle_button.cget("text"), "Отменить")

    def test_seam_removal_option_is_available_and_off_by_default(self):
        self.assertFalse(bool(self.app.remove_seam_lines.get()))
        self.assertTrue(hasattr(self.app, "remove_minimap"))


if __name__ == "__main__":
    unittest.main()
