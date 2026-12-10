"""Diagnose and run the nine-page minimap regression PDF."""
import json
from pathlib import Path
import sys

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import (
    _find_dark_hatched_minimap_component,
    _find_nine_cell_minimap_grid,
    _find_red_marked_minimap_grid,
    assemble_pdf,
    auto_detect_minimap_mapping,
    load_page_image,
)

PDF = ROOT / "examples" / "46a60760-2b31-403e-85c0-ac42be21aecb-66-74.pdf"
OUT = ROOT / "test-output" / "46a60760"


def save_page_diagnostics():
    OUT.mkdir(parents=True, exist_ok=True)
    thumbs = []
    with fitz.open(PDF) as doc:
        print(f"PDF pages: {len(doc)}", flush=True)
        for index in range(9):
            image = load_page_image(doc[index], dpi=120)
            debug = image.copy()
            dark = _find_dark_hatched_minimap_component(image, expected_cell_count=9)
            nine = _find_nine_cell_minimap_grid(image)
            red = _find_red_marked_minimap_grid(image)
            if nine:
                for box in nine.get("cells", []):
                    cv2.rectangle(debug, (box.x + nine["rect"][0], box.y + nine["rect"][1]),
                                  (box.x + box.w + nine["rect"][0], box.y + box.h + nine["rect"][1]),
                                  (255, 0, 0), 2)

            if dark:
                for box in dark.get("cells", []):
                    cv2.rectangle(debug, (box.x, box.y),
                                  (box.x + box.w, box.y + box.h),
                                  (0, 180, 0), 3)
                label = f"dark candidates: {len(dark.get('cells', []))}"
            else:
                label = "dark candidates: none"
            if red:
                for box in red.get("cells", []):
                    cv2.rectangle(debug, (box.x, box.y),
                                  (box.x + box.w, box.y + box.h),
                                  (0, 0, 255), 3)
                label += f"; red cells: {len(red.get('cells', []))}"
            else:
                label += "; red cells: none"
            cv2.putText(debug, f"PDF page {index + 1}: {label}",
                        (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 0, 0), 2, cv2.LINE_AA)
            cv2.imwrite(str(OUT / f"page_{index + 1:02d}_diagnostic.png"), debug)
            scale = 0.34
            thumb = cv2.resize(debug, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
            thumbs.append(thumb)
            print(f"Page {index + 1}: nine_grid={len(nine['cells']) if nine else 0}, "
                  f"dark={len(dark['cells']) if dark else 0}, "
                  f"red={len(red['cells']) if red else 0}", flush=True)

    thumb_h, thumb_w = thumbs[0].shape[:2]
    contact = np.full((thumb_h * 3, thumb_w * 3, 3), 245, dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        row, col = divmod(i, 3)
        contact[row * thumb_h:(row + 1) * thumb_h,
                col * thumb_w:(col + 1) * thumb_w] = thumb
    cv2.imwrite(str(OUT / "contact_sheet.png"), contact)


if __name__ == "__main__":
    save_page_diagnostics()
    log_lines = []

    def log(message):
        print(message, flush=True)
        log_lines.append(message)

    try:
        mapping = auto_detect_minimap_mapping(
            str(PDF), 1, 9, dpi=200, log=log
        )
        if mapping.get("minimap_cell_count") != 9:
            raise RuntimeError(
                f"Ожидалось ровно 9 ячеек мини-схемы, найдено "
                f"{mapping.get('minimap_cell_count')}."
            )
        if len(set(mapping.get("active_cell_indices", []))) != 9:
            raise RuntimeError("Сопоставление страниц с ячейками не является взаимно-однозначным.")

        (OUT / "mapping.json").write_text(
            json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result = assemble_pdf(
            str(PDF), 1, 9,
            mini_rect=tuple(mapping["mini_rect"]),
            output_dir=str(OUT),
            dpi=200,
            remove_minimap=True,
            sheet_cells=mapping["sheet_cells"],
            page_sheet_numbers=mapping["page_sheet_numbers"],
            minimap_method=mapping.get("method"),
            page_minimap_rects=mapping.get("page_minimap_rects"),
            remove_seam_lines=False,
            log=log,
        )
        report_data = json.loads(Path(result.report_path).read_text(encoding="utf-8"))
        if report_data.get("regular_grid_alignment_constraints"):
            raise RuntimeError(
                "Dark-hatched mini-map must not impose exact row/column alignment; "
                f"found {len(report_data['regular_grid_alignment_constraints'])} constraints."
            )
        (OUT / "run.log").write_text("\\n".join(log_lines), encoding="utf-8")
        print(f"PNG: {result.output_path}", flush=True)
        print(f"DEBUG: {result.debug_path}", flush=True)
        print(f"REPORT: {result.report_path}", flush=True)
        print(f"WIDTHxHEIGHT: {result.width}x{result.height}", flush=True)
    except Exception as exc:
        log(f"REGRESSION FAILED: {type(exc).__name__}: {exc}")
        (OUT / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
        (OUT / "recognition_error.txt").write_text(
            f"{type(exc).__name__}: {exc}", encoding="utf-8"
        )
        raise
