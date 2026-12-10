"""Run the nine-page regression PDF through recognition and full assembly."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import assemble_pdf, auto_detect_minimap_mapping

PDF = ROOT / "examples" / "46a60760-2b31-403e-85c0-ac42be21aecb-66-74.pdf"
OUT = ROOT / "test-output" / "46a60760"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    log_lines = []
    def log(message):
        print(message, flush=True)
        log_lines.append(message)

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
    (OUT / "run.log").write_text("\n".join(log_lines), encoding="utf-8")
    print(f"PNG: {result.output_path}", flush=True)
    print(f"DEBUG: {result.debug_path}", flush=True)
    print(f"REPORT: {result.report_path}", flush=True)
    print(f"WIDTHxHEIGHT: {result.width}x{result.height}", flush=True)
