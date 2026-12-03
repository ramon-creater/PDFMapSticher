import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import scheme_sheet_numbers

class RangeMappingTests(unittest.TestCase):
    def test_full_document_range(self):
        self.assertEqual(scheme_sheet_numbers(1, 9), list(range(1, 10)))

    def test_partial_range_is_renumbered_from_one(self):
        self.assertEqual(scheme_sheet_numbers(25, 33), list(range(1, 10)))

    def test_invalid_range_rejected(self):
        with self.assertRaises(ValueError):
            scheme_sheet_numbers(4, 3)

if __name__ == "__main__":
    unittest.main()
