import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import tkinter as tk
    from app import LayoutPreviewWindow
    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False


@unittest.skipUnless(TK_AVAILABLE, "Tkinter is not available")
class LayoutPreviewWindowTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"No graphical display available: {exc}")
        self.addCleanup(self.root.destroy)

    def make_preview(self):
        return SimpleNamespace(
            panels=[
                np.full((40, 60, 3), 255, dtype=np.uint8),
                np.full((45, 55, 3), 255, dtype=np.uint8),
            ],
            positions=[(100, 200), (180, 205)],
            page_numbers=[66, 67],
            sheet_numbers=[1, 2],
            components=[[0, 1]],
        )

    def test_numeric_axis_adjustments_are_returned_as_absolute_positions(self):
        received = []
        window = LayoutPreviewWindow(self.root, self.make_preview(), received.append)
        window.update_idletasks()

        window._select_index(1)
        window._nudge(0, 7)
        window._nudge(1, -12)
        self.assertEqual(window.dx_var.get(), "7")
        self.assertEqual(window.dy_var.get(), "-12")

        window.accept()
        self.assertEqual(received, [[(100, 200), (187, 193)]])

    def test_reset_selected_and_all_sheets(self):
        received = []
        window = LayoutPreviewWindow(self.root, self.make_preview(), received.append)
        window.update_idletasks()

        window._nudge(0, 5)
        window._nudge(1, 8)
        window._select_index(1)
        window._nudge(0, -3)
        window._nudge(1, 4)
        window._reset_selected()
        self.assertEqual(window.deltas[1], [0, 0])
        self.assertEqual(window.deltas[0], [5, 8])

        window._reset_all()
        self.assertEqual(window.deltas, [[0, 0], [0, 0]])
        window.accept()
        self.assertEqual(received, [[(100, 200), (180, 205)]])


if __name__ == "__main__":
    unittest.main()
