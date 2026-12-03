from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import assemble_pdf
PDF = ROOT / "examples" / "1767-ПП-19-22.pdf"
OUT = ROOT / "examples" / "sample_output"

# These coordinates are an example calibration on the first page's mini-map.
# In the GUI, mark each small sheet rectangle at 3x zoom and enter the number
# printed inside it instead of copying these coordinates.
SHEET_CELLS = [
    (75, 158, 29, 30, 1),
    (92, 127, 29, 31, 2),
    (120, 139, 29, 30, 3),
    (148, 138, 29, 30, 4),
]

if __name__ == "__main__":
    result = assemble_pdf(
        str(PDF), 1, 4,
        mini_rect=(420, 465, 180, 235),
        output_dir=str(OUT),
        dpi=200,
        remove_minimap=False,
        sheet_cells=SHEET_CELLS,
        page_sheet_numbers=[1, 2, 3, 4],
    )
    print(f"PNG: {result.output_path}")
    print(f"Layout: {result.debug_path}")
    print(f"Report: {result.report_path}")
