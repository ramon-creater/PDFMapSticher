from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import fitz
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stitcher_core as sc


def serial_boxes(boxes):
    return [
        {
            "x": int(box.x), "y": int(box.y),
            "w": int(box.w), "h": int(box.h),
            "cx": round(float(box.center[0]), 2),
            "cy": round(float(box.center[1]), 2),
            "label": str(getattr(box, "label", "")),
        }
        for box in boxes
    ]


def main():
    source = ROOT / "examples" / "1482-ПП-51-67.pdf"
    out = ROOT / "test-output" / "1482"
    out.mkdir(parents=True, exist_ok=True)
    diagnostics = {
        "source": str(source),
        "dpi": 120,
        "pages": [],
        "automatic_recognition": {"success": False, "log": []},
    }

    with fitz.open(source) as doc:
        diagnostics["page_count"] = len(doc)
        images = [sc.load_page_image(page, dpi=120) for page in doc]

    # The mini-map in this drawing is faint and compact. Save a dedicated
    # 300-DPI crop of its lower-right page region so grid lines, numbering and
    # the moving hatch can be examined independently of the main map artwork.
    high_res_crops = []
    with fitz.open(source) as high_doc:
        for page_index, page in enumerate(high_doc):
            pix = page.get_pixmap(
                matrix=fitz.Matrix(300 / 72.0, 300 / 72.0),
                alpha=False,
            )
            high = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                high = cv2.cvtColor(high, cv2.COLOR_RGBA2BGR)
            else:
                high = cv2.cvtColor(high, cv2.COLOR_RGB2BGR)
            hh, hw = high.shape[:2]
            crop = high[
                int(round(0.79 * hh)):int(round(0.95 * hh)),
                int(round(0.63 * hw)):int(round(0.96 * hw)),
            ]
            crop_path = out / f"minimap-hi-page-{page_index + 1:02d}.jpg"
            cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 96])
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_image = Image.fromarray(crop_rgb)
            crop_image.thumbnail((420, 300))
            high_res_crops.append((page_index + 1, crop_image))

    crop_contact = Image.new("RGB", (4 * 430, 4 * 330), "white")
    crop_draw = ImageDraw.Draw(crop_contact)
    for i, (page_no, crop_image) in enumerate(high_res_crops):
        x = (i % 4) * 430 + 5
        y = (i // 4) * 330 + 24
        crop_contact.paste(crop_image, (x, y))
        crop_draw.text((x, y - 18), f"Mini-map page {page_no}", fill="black")
    crop_contact.save(out / "minimap-highres-contact.jpg", quality=94)

    previews = []
    for page_index, image in enumerate(images):
        page_no = page_index + 1
        bgr = sc._ensure_bgr_u8(image)
        h, w = bgr.shape[:2]
        red = sc._find_red_marked_minimap_grid(bgr)
        nine = sc._find_nine_cell_minimap_grid(bgr)
        dark = sc._find_dark_hatched_minimap_component(
            bgr, expected_cell_count=len(images)
        )
        boxes = sc._deduplicate_minimap_boxes(sc.find_sheet_boxes(bgr))

        roi_candidates = []
        for xf, yf, wf, hf in sc._minimap_candidate_regions((h, w)):
            x0, y0 = int(round(w * xf)), int(round(h * yf))
            x1 = min(w, int(round((xf + wf) * w)))
            y1 = min(h, int(round((yf + hf) * h)))
            roi = bgr[y0:y1, x0:x1]
            roi_boxes = sc._deduplicate_minimap_boxes(sc.find_sheet_boxes(roi))
            if roi_boxes:
                roi_candidates.append({
                    "rect": [x0, y0, x1 - x0, y1 - y0],
                    "count": len(roi_boxes),
                    "boxes": serial_boxes(roi_boxes[:40]),
                })
        roi_candidates.sort(key=lambda x: x["count"], reverse=True)

        red_cells = red.get("cells", []) if isinstance(red, dict) else []
        dark_cells = dark.get("cells", []) if isinstance(dark, dict) else []
        entry = {
            "page": page_no,
            "size_px": [w, h],
            "red_grid": None if red is None else {
                "count": len(red_cells),
                "row_counts": red.get("row_counts"),
                "rect": red.get("rect"),
                "active_index": red.get("active_cell_index"),
                "active_score": red.get("active_score"),
                "active_ratio": red.get("active_score_ratio"),
                "cells": serial_boxes(red_cells),
            },
            "nine_cell_grid": None if nine is None else {
                "row_counts": nine.get("row_counts"),
                "region": nine.get("region"),
                "score": nine.get("score"),
                "cells": serial_boxes(nine.get("cells", [])),
            },
            "dark_component": None if dark is None else {
                "count": len(dark_cells),
                "rect": dark.get("rect"),
                "pattern_key": dark.get("pattern_key"),
                "active_index": dark.get("active_cell_index"),
                "active_score": dark.get("active_cell_score"),
                "active_ratio": dark.get("active_cell_score_ratio"),
                "cells": serial_boxes(dark_cells),
            },
            "full_page_boxes": serial_boxes(boxes[:60]),
            "roi_candidates": roi_candidates[:20],
        }
        diagnostics["pages"].append(entry)

        # Annotated per-page preview: red-grid cells in green, dark component
        # cells in cyan, and the strongest generic ROI candidate in orange.
        annotated = bgr.copy()
        for box in red_cells:
            cv2.rectangle(annotated, (box.x, box.y), (box.x + box.w, box.y + box.h), (0, 180, 0), 3)
        for box in dark_cells:
            cv2.rectangle(annotated, (box.x, box.y), (box.x + box.w, box.y + box.h), (255, 180, 0), 2)
        for box in boxes:
            cv2.rectangle(annotated, (box.x, box.y), (box.x + box.w, box.y + box.h), (180, 0, 180), 1)
        if roi_candidates:
            rx, ry, rw, rh = roi_candidates[0]["rect"]
            cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (0, 140, 255), 3)

        scale = min(1.0, 1000.0 / max(w, h))
        thumb = cv2.resize(
            annotated, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        previews.append((page_no, pil))
        pil.save(out / f"page-{page_no:02d}-annotated.jpg", quality=88)

    # Contact sheet lets us see whether the mini-map changes location/scale
    # or topology between pages and whether any one detector is tracking noise.
    cols = 4
    cell_w, cell_h = 340, 480
    rows = (len(previews) + cols - 1) // cols
    contact = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(contact)
    for i, (page_no, image) in enumerate(previews):
        image.thumbnail((cell_w - 12, cell_h - 34))
        x = (i % cols) * cell_w + 6
        y = (i // cols) * cell_h + 28
        contact.paste(image, (x, y))
        draw.text((x, y - 20), f"Page {page_no}", fill="black")
    contact.save(out / "contact-sheet.jpg", quality=90)

    try:
        log = []
        result = sc.auto_detect_minimap_mapping(
            str(source), 1, len(images), dpi=200, log=log.append
        )
        diagnostics["automatic_recognition"] = {
            "success": True,
            "method": result.get("method"),
            "cell_count": result.get("minimap_cell_count"),
            "active_indices": result.get("active_cell_indices"),
            "page_sheet_numbers": result.get("page_sheet_numbers"),
            "confidence": result.get("confidence"),
            "log": log,
        }
    except Exception as exc:
        diagnostics["automatic_recognition"] = {
            "success": False,
            "error": repr(exc),
            "log": log if "log" in locals() else [],
        }

    with (out / "diagnostics.json").open("w", encoding="utf-8") as file:
        json.dump(diagnostics, file, ensure_ascii=False, indent=2)
    print(json.dumps({
        "page_count": diagnostics["page_count"],
        "automatic_recognition": diagnostics["automatic_recognition"],
        "detectors": [
            {
                "page": page["page"],
                "red_count": (page["red_grid"] or {}).get("count"),
                "red_active": (page["red_grid"] or {}).get("active_index"),
                "dark_count": (page["dark_component"] or {}).get("count"),
                "dark_active": (page["dark_component"] or {}).get("active_index"),
                "nine_grid": bool(page["nine_cell_grid"]),
                "max_roi_boxes": (page["roi_candidates"][0]["count"]
                                  if page["roi_candidates"] else 0),
                "max_roi": (page["roi_candidates"][0]["rect"]
                            if page["roi_candidates"] else None),
            }
            for page in diagnostics["pages"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
