"""Long-running full-network integration test for the 17-sheet dark-hatched sample.

Run explicitly with:
    PDFMAP_RUN_FULL_SEAM_INTEGRATION=1 python -m unittest -v tests.test_dark_hatched_full_seam_network
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stitcher_core as core


@unittest.skipUnless(
    os.environ.get("PDFMAP_RUN_FULL_SEAM_INTEGRATION") == "1",
    "set PDFMAP_RUN_FULL_SEAM_INTEGRATION=1 to run the full 17-page/31-edge render",
)
class DarkHatchedFullSeamNetworkIntegration(unittest.TestCase):
    def test_all_neighbour_seams_enter_global_solution(self):
        pdf = ROOT / "examples" / "317e8b38-36-52.pdf"
        with tempfile.TemporaryDirectory(prefix="pdfmap_dark_hatched_") as tmp:
            mapping = core.auto_detect_minimap_mapping(
                str(pdf), 1, 17, dpi=120, log=lambda _msg: None
            )
            self.assertEqual(mapping["method"], "dark_hatched_staggered_grid")
            self.assertEqual(len(mapping["page_sheet_numbers"]), 17)

            result = core.assemble_pdf(
                str(pdf), 1, 17, mapping["mini_rect"], tmp,
                dpi=120,
                remove_minimap=False,
                log=lambda _msg: None,
                sheet_cells=mapping["sheet_cells"],
                page_sheet_numbers=mapping["page_sheet_numbers"],
                minimap_method=mapping["method"],
                page_minimap_rects=mapping["page_minimap_rects"],
            )
            report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

        self.assertTrue(report["registration_model"]["seam_first_mode"])
        pairs = report["pairwise_matches"]
        self.assertEqual(len(pairs), 31)
        seam_pairs = [p for p in pairs if p.get("seam_constraint")]
        applied = [p for p in seam_pairs if p["seam_constraint"].get("applied")]
        self.assertEqual(len(seam_pairs), 30)
        self.assertEqual(len(applied), 30)

        by_pair = {(p["sheet_a"], p["sheet_b"]): p for p in pairs}
        for pair in ((13, 14), (13, 16), (13, 17), (14, 17), (7, 12), (10, 11)):
            item = by_pair[pair]
            seam = item["seam_constraint"]
            self.assertTrue(seam["applied"], f"physical seam not applied for {pair}")
            axis = int(seam["axis_index"])
            self.assertLess(
                abs(float(item["global_residual_px"][axis])), 10.0,
                f"normal-axis residual too large for {pair}: {item['global_residual_px']}",
            )

        # Inter-row tangential X is refined using short vertical notches
        # tied to the opposite fragment edges. The match must be two-sided,
        # and the global solution must remain close to the measured shift.
        for pair, max_error in (((7, 12), 7.0), ((10, 15), 9.0)):
            item = by_pair[pair]
            tick = item.get("horizontal_seam_tick_edge_match") or {}
            self.assertTrue(tick.get("accepted"), f"notch/edge X match not accepted for {pair}")
            self.assertTrue(tick.get("applied"), f"notch/edge X match not applied for {pair}")
            solved_x = float(item["solved_page_b_minus_page_a_px"][0])
            self.assertLessEqual(
                abs(solved_x - float(tick["delta_px"])), max_error,
                f"X placement does not follow paired notch/edge evidence for {pair}",
            )

        # Same-row horizontal joins are regression anchors and must stay put.
        for pair, expected in (((10, 11), (727, 1)), ((16, 17), (724, 2))):
            solved = by_pair[pair]["solved_page_b_minus_page_a_px"]
            self.assertLessEqual(abs(float(solved[0]) - expected[0]), 1.0, pair)
            self.assertLessEqual(abs(float(solved[1]) - expected[1]), 1.0, pair)

        # 10-15 has no reliable normal-axis seam candidate. X is supported by
        # the accepted paired notch-to-edge measurement; Y remains network-based.
        self.assertIsNone(by_pair[(10, 15)].get("seam_constraint"))
        norms = [
            (sum(float(v) ** 2 for v in p["global_residual_px"])) ** 0.5
            for p in pairs
        ]
        self.assertLess(max(norms), 20.0)


if __name__ == "__main__":
    unittest.main()
