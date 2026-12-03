"""Verify automatic recognition of the 17-sheet dark-hatched index example."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stitcher_core import auto_detect_minimap_mapping

PDF = ROOT / "examples" / "317e8b38-36-52.pdf"

if __name__ == "__main__":
    result = auto_detect_minimap_mapping(str(PDF), 1, 17, dpi=96, log=print)
    print("\nРезультат:")
    print(f"Метод: {result['method']}")
    print(f"Ячеек: {result['minimap_cell_count']}")
    print(f"Строки: {result['grid_row_counts']}")
    print(f"Индексы активных ячеек (с нуля): {result['active_cell_indices']}")
    print(f"Номера листов: {result['page_sheet_numbers']}")
    print(f"Область мини-схемы: {result['mini_rect']}")
    print(f"Уверенность: {result['confidence']}")
