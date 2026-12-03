import sys
import unittest
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import _horizontal_seam_structural_translation


class ThickBoundariesHorizontalSeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = ROOT / "examples" / "fixtures"
        cls.sheet5 = cv2.imread(str(fixtures / "pair5_10_sheet5_bottom_120dpi.png"))
        cls.sheet10 = cv2.imread(str(fixtures / "pair5_10_sheet10_top_120dpi.png"))

    def test_thick_object_boundaries_override_repetitive_vertical_hatch(self):
        self.assertIsNotNone(self.sheet5)
        self.assertIsNotNone(self.sheet10)
        result = _horizontal_seam_structural_translation(
            self.sheet5,
            self.sheet10,
            {"coordinate": 745},
            {"coordinate": 15},
            "down",
            -363.0,
            width_a=self.sheet5.shape[1],
            width_b=self.sheet10.shape[1],
        )
        self.assertIsNotNone(result)
        self.assertTrue(result["accepted"], result.get("rejection_reason"))
        self.assertEqual(result["delta_px"], -380.0)
        self.assertIn("blue", result["colour_family_strong_votes"])
        self.assertFalse(result["colour_family_conflict"])
        self.assertLessEqual(result["colour_family_consensus_spread_px"], 2.0)


if __name__ == "__main__":
    unittest.main()
