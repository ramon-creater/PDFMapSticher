"""Reproduce the hybrid seam-guided assembly for the 1767 four-page PDF."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import assemble_pdf

PDF = ROOT / "examples" / "1767-ПП-19-22.pdf"
OUT = ROOT / "examples" / "preview" / "1767_hybrid"

# Mini-map crop and sheet cells were measured on page 1 at 200 DPI.
# The topology is the prior; it is not used as precise page geometry.
MINI_RECT = (420, 465, 180, 235)
SHEET_CELLS = [
    (75, 158, 29, 30, 1),
    (92, 127, 29, 31, 2),
    (120, 139, 29, 30, 3),
    (148, 138, 29, 30, 4),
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
