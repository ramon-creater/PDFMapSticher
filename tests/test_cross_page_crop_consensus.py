import json
import sys
import unittest
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stitcher_core import assemble_pdf, detect_common_map_panel, load_page_image

class CrossPageCropConsensusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pdf = ROOT / "examples" / "PPT_testpdf-41-49.pdf"
        cls.out = ROOT / "tests" / "_output_consensus"
        cls.out.mkdir(exist_ok=True)
        cls.dpi = 200
        doc = fitz.open(cls.pdf)
        cls.images = [load_page_image(p, dpi=cls.dpi) for p in doc]
        p = doc[0]
        xref = p.get_images(full=True)[0][0]
        meta = doc.extract_image(xref)
        rect = p.get_image_rects(xref)[0]
        sx = rect.width / meta["width"] * cls.dpi / 72.0
        sy = rect.height / meta["height"] * cls.dpi / 72.0
        ox = rect.x0 * cls.dpi / 72.0
        oy = rect.y0 * cls.dpi / 72.0
        x,y,w,h = (560,789,82,120)
        cls.mini = (round(ox+x*sx),round(oy+y*sy),round(w*sx),round(h*sy))
        raw_cells = [
            (60,0,22,31,1),(0,30,30,29,2),(30,30,30,29,3),(60,30,22,29,4),
            (0,58,30,31,5),(30,58,30,31,6),(60,58,22,31,7),(30,87,30,33,8),(60,87,22,33,9),
        ]
        cls.cells = [(round(cx*sx),round(cy*sy),round(cw*sx),round(ch*sy),n)
                     for cx,cy,cw,ch,n in raw_cells]
        doc.close()

    def test_consensus_repairs_outlier_and_missed_pages(self):
        rects, info = detect_common_map_panel(self.images)
        self.assertTrue(info["used"])
        self.assertGreaterEqual(info["cluster_size"], 5)
        self.assertEqual(info["consensus_pages"], [1,2,4,5,7,9])
        self.assertEqual(info["outlier_pages"], [3,8])
        self.assertEqual(info["pages_without_local_detection"], [6])
        self.assertEqual(len(rects), 9)
        # The shared viewport is near the repeated inner frame in these PDFs.
        for x0,y0,x1,y1 in rects:
            self.assertTrue(195 <= x0 <= 220)
            self.assertTrue(295 <= y0 <= 325)
            self.assertTrue(1495 <= x1 <= 1530)
            self.assertTrue(1700 <= y1 <= 1730)


if __name__ == "__main__":
    unittest.main()
