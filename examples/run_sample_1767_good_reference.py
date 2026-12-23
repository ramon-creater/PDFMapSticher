"""Re-run the 1767 four-sheet case with the exact mini-map cell geometry
from the user's known-good report, to isolate algorithm regressions.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import assemble_pdf

PDF = ROOT / "examples" / "1767-ПП-19-22.pdf"
OUT = ROOT / "examples" / "preview" / "1767_good_reference"

# The reference report stores cell coordinates relative to the manually
# selected mini-map area. Use a sufficiently large enclosing ROI; mini-map
# removal is disabled, so this rectangle is only the coordinate reference.
MINI_RECT = (420, 465, 250, 180)
SHEET_CELLS = [
    (23, 90, 57, 57, 1),
    (57, 23, 58, 63, 2),
    (117, 47, 50, 63, 3),
    (173, 47, 58, 63, 4),
]

if __name__ == "__main__":
    result = assemble_pdf(
        str(PDF), 1, 4,
        mini_rect=MINI_RECT,
        output_dir=str(OUT),
        dpi=200,
        remove_minimap=False,
        sheet_cells=SHEET_CELLS,
        page_sheet_numbers=[1, 2, 3, 4],
        crop_rect=None,
    )
    print(f"PNG: {result.output_path}")
    print(f"Layout: {result.debug_path}")
    print(f"Report: {result.report_path}")
