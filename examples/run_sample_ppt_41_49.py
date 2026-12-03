"""Run the 9-page regression sample with automatic cross-page crop consensus."""
from pathlib import Path
import sys
import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import assemble_pdf
PDF = ROOT / "examples" / "PPT_testpdf-41-49.pdf"
OUT = ROOT / "examples" / "preview" / "PPT_testpdf-41-49_auto_consensus"
DPI = 200
raw_mini = (560, 789, 82, 120)
raw_cells = [
    (60, 0, 22, 31, 1), (0, 30, 30, 29, 2), (30, 30, 30, 29, 3),
    (60, 30, 22, 29, 4), (0, 58, 30, 31, 5), (30, 58, 30, 31, 6),
    (60, 58, 22, 31, 7), (30, 87, 30, 33, 8), (60, 87, 22, 33, 9),
]

def convert_rect(page, rect):
    doc = page.parent
    xref = page.get_images(full=True)[0][0]
    meta = doc.extract_image(xref)
    image_rect = page.get_image_rects(xref)[0]
    sx = image_rect.width / meta["width"] * DPI / 72.0
    sy = image_rect.height / meta["height"] * DPI / 72.0
    ox = image_rect.x0 * DPI / 72.0
    oy = image_rect.y0 * DPI / 72.0
    x, y, w, h = rect
    return (round(ox + x * sx), round(oy + y * sy), round(w * sx), round(h * sy)), sx, sy

if __name__ == "__main__":
    doc = fitz.open(PDF)
    mini, sx, sy = convert_rect(doc[0], raw_mini)
    cells = []
    mini_w, mini_h = mini[2], mini[3]
    for x, y, w, h, n in raw_cells:
        px, py = round(x * sx), round(y * sy)
        pw, ph = round(w * sx), round(h * sy)
        # Independent rounding can put the last cell one pixel outside the
        # selected mini-map crop. Clip only that raster-rounding overrun.
        pw = min(pw, mini_w - px)
        ph = min(ph, mini_h - py)
        cells.append((px, py, pw, ph, n))
    doc.close()
    result = assemble_pdf(str(PDF), 1, 9, mini, str(OUT), dpi=DPI,
                          remove_minimap=False, sheet_cells=cells,
                          page_sheet_numbers=list(range(1,10)), crop_rect=None)
    print(result.output_path)
