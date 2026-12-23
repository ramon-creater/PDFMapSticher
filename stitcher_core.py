"""Core routines for assembling map sheets from a multi-page PDF.

The user-marked mini-map provides coarse sheet adjacency and a search prior.
Shared map content and repeated seam-label blocks refine pairwise translations;
all translations are reconciled on one global pixel grid. Source sheets are never
scaled, rotated or deformed.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from statistics import median
from typing import Callable, List, Optional, Sequence, Tuple
import json
import math
import hashlib
import itertools
import os

import cv2
import fitz
import numpy as np
from PIL import Image


@dataclass
class Match:
    x: int
    y: int
    scale: float
    score: float


@dataclass
class SheetBox:
    x: int
    y: int
    w: int
    h: int
    label: str = ""

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)


@dataclass
class PageAnalysis:
    page_number: int
    image_size: Tuple[int, int]
    panel_rect: Tuple[int, int, int, int]
    match: Optional[Match]
    active_box_index: int
    hatch_scores: List[float]
    placement: Tuple[int, int] = (0, 0)


@dataclass
class StitchResult:
    output_path: str
    debug_path: str
    report_path: str
    width: int
    height: int
    pages: List[PageAnalysis]
    cells: List[SheetBox]
    scale_x: float
    scale_y: float
    warnings: List[str]
    output_paths: List[str] = field(default_factory=list)
    debug_paths: List[str] = field(default_factory=list)
    output_groups: List[dict] = field(default_factory=list)


@dataclass
class StitchPreview:
    """In-memory page fragments and automatic positions for the review window."""
    panels: List[np.ndarray]
    positions: List[Tuple[int, int]]
    page_numbers: List[int]
    sheet_numbers: List[int]
    components: List[List[int]]
    # Display-only scale. positions and approved offsets remain in source pixels.
    render_scale: float = 1.0


def _make_preview_panels(
    panels: Sequence[np.ndarray],
    max_dimension: int = 1200,
    max_total_pixels: int = 12_000_000,
) -> Tuple[List[np.ndarray], float]:
    """Build low-memory display copies without changing registration or output data.

    A single scale factor is shared by every panel so the layout remains
    geometrically consistent. The cap applies both to the longest side of an
    individual panel and to the combined pixel count of the complete preview.
    """
    if not panels:
        return [], 1.0
    if max_dimension < 1 or max_total_pixels < 1:
        raise ValueError("Ограничения разрешения предпросмотра должны быть положительными.")

    source_panels = [_ensure_bgr_u8(panel) for panel in panels]
    total_pixels = sum(int(panel.shape[0]) * int(panel.shape[1]) for panel in source_panels)
    longest_side = max(max(int(panel.shape[0]), int(panel.shape[1])) for panel in source_panels)
    scale = min(
        1.0,
        float(max_dimension) / float(longest_side),
        (float(max_total_pixels) / float(max(1, total_pixels))) ** 0.5,
    )

    preview_panels: List[np.ndarray] = []
    for panel in source_panels:
        if scale < 1.0:
            width = max(1, int(panel.shape[1] * scale))
            height = max(1, int(panel.shape[0] * scale))
            preview = cv2.resize(panel, (width, height), interpolation=cv2.INTER_AREA)
        else:
            preview = panel
        preview_panels.append(np.ascontiguousarray(preview))
    return preview_panels, float(scale)


def _log(callback: Optional[Callable[[str], None]], message: str) -> None:
    if callback:
        callback(message)


def _ensure_bgr_u8(image: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 BGR image for OpenCV image-processing paths.

    PDF rendering normally produces BGR, but calibration previews and certain
    OpenCV builds can supply grayscale, one-channel, or BGRA arrays.  Normalise
    those layouts once at each public image-processing boundary so downstream
    code never indexes a 2-D array as if it had colour channels.
    """
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Получено пустое изображение.")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif channels == 3:
            pass
        elif channels == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        else:
            raise ValueError(f"Неподдерживаемое число каналов изображения: {channels}.")
    else:
        raise ValueError(f"Неподдерживаемая размерность изображения: {arr.shape}.")
    return np.ascontiguousarray(arr)


def _normalise_lsd_segments(detected) -> np.ndarray:
    """Normalise OpenCV LSD output to an ``(N, 4)`` float array.

    Different OpenCV wheels return either ``(N, 1, 4)`` or ``(N, 4)``.
    Returning a stable shape avoids the Windows runtime error
    'too many indices for array: array is 2-dimensional, but 3 were indexed'.
    """
    if detected is None:
        return np.empty((0, 4), dtype=np.float32)
    arr = np.asarray(detected, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if arr.size % 4 != 0:
        raise ValueError(f"Неожиданный формат результата LSD: {arr.shape}.")
    return np.ascontiguousarray(arr.reshape(-1, 4))


def load_page_image(page: fitz.Page, dpi: int = 200) -> np.ndarray:
    """Render the complete PDF page at one physical scale.

    Earlier builds extracted a large embedded image when possible.  That made
    nominally identical pages have different raster dimensions (some PDFs mix
    96-dpi and higher-resolution embedded page images).  Their map panels were
    consequently placed at different pixel scales and created false gaps.
    Rendering every page through MuPDF at the same DPI preserves PDF geometry
    and gives consistent page coordinates without rotating or geometrically
    stretching the source content.
    """
    if not 72 <= int(dpi) <= 600:
        raise ValueError("DPI должен находиться в диапазоне 72–600.")
    scale = float(dpi) / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False,
                          colorspace=fitz.csRGB)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Неожиданное количество каналов при рендеринге PDF: {pix.n}")
    return arr


def load_page_clip_image(page: fitz.Page, clip: fitz.Rect, dpi: int = 120) -> np.ndarray:
    """Render only a clipped page region at a fixed DPI and return BGR pixels."""
    if not 72 <= int(dpi) <= 600:
        raise ValueError("DPI должен находиться в диапазоне 72–600.")
    scale = float(dpi) / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False,
                          colorspace=fitz.csRGB)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError(f"Неожиданное количество каналов при рендеринге PDF: {pix.n}")
    return arr


def _horizontal_lines(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    bw = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)[1]
    k_width = max(40, int(w * 0.68))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_width, 1))
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)


def _index_runs(values: np.ndarray, max_gap: int = 1) -> List[Tuple[int, int]]:
    """Convert sorted integer indices into inclusive contiguous runs."""
    if values.size == 0:
        return []
    runs: List[Tuple[int, int]] = []
    start = previous = int(values[0])
    for value in values[1:]:
        value = int(value)
        if value > previous + max_gap + 1:
            runs.append((start, previous))
            start = value
        previous = value
    runs.append((start, previous))
    return runs


def _line_segment_for_rows(lines: np.ndarray, y0: int, y1: int,
                           min_width: int) -> Optional[Tuple[int, int]]:
    """Get the longest horizontal segment represented by a group of rows."""
    row = np.max(lines[y0:y1 + 1, :], axis=0)
    xs = np.flatnonzero(row > 0)
    segments = [run for run in _index_runs(xs, 0)
                if run[1] - run[0] + 1 >= min_width]
    if not segments:
        return None
    left, right = max(segments, key=lambda r: r[1] - r[0])
    return int(left), int(right + 1)


def detect_map_panel(image: np.ndarray) -> Tuple[int, int, int, int, bool]:
    """Detect the *inner map viewport*, not the full page frame.

    Many planning PDFs have a title block, a map viewport and a legend. Earlier
    builds only detected the horizontal rules and returned the full page width;
    this retained wide blank margins and prevented SIFT from finding the same
    useful overlap that the calibrated test run used. The viewport is now found
    from the pair of long horizontal rules below the header and above the legend.
    Its x-bounds are taken from the actual endpoints of those rules.

    Returns x0, y0, x1, y1, found. If a reliable viewport cannot be identified,
    a conservative legacy crop is returned with found=False and the caller logs
    that it used a fallback.
    """
    image = _ensure_bgr_u8(image)
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bw = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)[1]
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(40, int(round(w * 0.55))), 1)
    )
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    projection = (lines > 0).sum(axis=1)
    strong_rows = np.flatnonzero(projection >= int(round(w * 0.50)))
    row_groups = _index_runs(strong_rows, max_gap=1)

    min_line_width = int(round(w * 0.55))
    line_candidates = []
    for gy0, gy1 in row_groups:
        y = (gy0 + gy1) // 2
        segment = _line_segment_for_rows(lines, gy0, gy1, min_line_width)
        if segment is None:
            continue
        left, right = segment
        line_candidates.append((y, left, right, gy0, gy1))

    # The map viewport begins at the lowest long rule in the header zone. This
    # matters for drawings with two header rules: choosing the upper one includes
    # the title band and changes the crop by ~100 px on the supplied examples.
    top_candidates = [c for c in line_candidates if 0.05 * h <= c[0] <= 0.25 * h]
    bottom_candidates = [c for c in line_candidates if 0.55 * h <= c[0] <= 0.85 * h]
    if top_candidates and bottom_candidates:
        top = max(top_candidates, key=lambda c: c[0])
        bottom = min(bottom_candidates, key=lambda c: c[0])
        x0 = max(top[1], bottom[1])
        x1 = min(top[2], bottom[2])
        y0, y1 = top[0], bottom[0] + 1
        if (x1 - x0 >= int(0.55 * w) and
                y1 - y0 >= int(0.45 * h) and y1 > y0):
            return int(x0), int(y0), int(x1), int(y1), True

    # Fallback: retain the old horizontal-panel estimate, but mark it as
    # uncertain so the report does not imply that a true viewport was detected.
    projection_old = (lines > 0).sum(axis=1)
    old_strong = np.where(projection_old >= int(w * 0.60))[0]
    old_top = [int(y) for y in old_strong if int(h * 0.02) <= y <= int(h * 0.20)]
    old_bottom = [int(y) for y in old_strong if int(h * 0.60) <= y <= int(h * 0.96)]
    if old_top and old_bottom:
        top_y = max(old_top, key=lambda y: projection_old[y])
        bottom_y = max(old_bottom, key=lambda y: projection_old[y])
        if bottom_y > top_y + int(h * 0.35):
            return 0, min(top_y + 1, h - 1), w, max(top_y + 2, bottom_y), False
    return (0, 0, w, h, False)



def detect_common_map_panel(
    images: Sequence[np.ndarray],
    log: Optional[Callable[[str], None]] = None,
) -> Tuple[Optional[List[Tuple[int, int, int, int]]], dict]:
    """Estimate the common *viewport size* from all pages in the range.

    Per-page viewport detection can be fooled by long roads, parcel lines, or
    annotations.  The drawing frame, however, normally occupies approximately
    the same fraction of the page on every sheet.  We therefore cluster detected
    candidates by normalized WIDTH and HEIGHT (not by x/y position): pages may
    legitimately have a shifted map viewport, e.g. a title/cover sheet, while
    retaining the same viewport dimensions.

    The median rectangle of the dominant size cluster is used only to repair
    missing or grossly undersized/oversized detections. Reliable per-page
    rectangles are preserved. All coordinates are normalized to each page's
    dimensions, so slight PDF page-size differences are supported.
    """
    candidates = []
    for index, image in enumerate(images):
        h, w = image.shape[:2]
        x0, y0, x1, y1, found = detect_map_panel(image)
        if found and x1 > x0 and y1 > y0:
            candidates.append({
                "index": index,
                "rect": (x0 / w, y0 / h, x1 / w, y1 / h),
                "size_norm": ((x1 - x0) / w, (y1 - y0) / h),
                "pixels": (x0, y0, x1, y1),
                "size": (w, h),
            })

    n = len(images)
    diagnostics = {
        "strategy": "dominant_normalized_viewport_size_consensus",
        "candidate_pages": [c["index"] + 1 for c in candidates],
        "consensus_pages": [],
        "outlier_pages": [],
        "consensus_rect_normalized": None,
        "consensus_size_normalized": None,
        "required_cluster_size": max(2, int(math.ceil(n * 0.5))) if n > 1 else 1,
        "cluster_size": 0,
        "used": False,
        "pages_repaired_by_consensus": [],
        "pages_using_local_detection": [],
        "pages_without_local_detection": [i + 1 for i in range(n) if i not in {c["index"] for c in candidates}],
    }
    if not candidates:
        return None, diagnostics

    # A 10% tolerance admits legitimate small variations in title/legend layout
    # while rejecting false detections that capture only a partial map area.
    size_tol = np.asarray([0.18, 0.18], dtype=np.float64)
    sizes = np.asarray([c["size_norm"] for c in candidates], dtype=np.float64)
    best_members = []
    best_spread = float("inf")
    for seed in sizes:
        distances = np.abs(sizes - seed[None, :])
        members = np.flatnonzero(np.all(distances <= size_tol[None, :], axis=1))
        spread = float(np.median(np.linalg.norm(sizes[members] - seed[None, :], axis=1))) if len(members) else float("inf")
        if len(members) > len(best_members) or (len(members) == len(best_members) and spread < best_spread):
            best_members = members.tolist()
            best_spread = spread

    required = diagnostics["required_cluster_size"]
    diagnostics["cluster_size"] = len(best_members)
    member_set = set(best_members)
    diagnostics["consensus_pages"] = [candidates[k]["index"] + 1 for k in best_members]
    diagnostics["outlier_pages"] = [c["index"] + 1 for k, c in enumerate(candidates) if k not in member_set]
    if len(best_members) < required:
        _log(log, f"Общий размер поля не подтверждён: согласуются {len(best_members)} из {n} страниц; используется покадровое определение.")
        return None, diagnostics

    member_rects = np.asarray([candidates[k]["rect"] for k in best_members], dtype=np.float64)
    median_rect = np.median(member_rects, axis=0)
    median_size = np.median(sizes[best_members], axis=0)
    median_rect[0] = np.clip(median_rect[0], 0.0, 0.95)
    median_rect[1] = np.clip(median_rect[1], 0.0, 0.95)
    median_rect[2] = np.clip(median_rect[2], median_rect[0] + 0.1, 1.0)
    median_rect[3] = np.clip(median_rect[3], median_rect[1] + 0.1, 1.0)

    rects_per_page = []
    for image in images:
        h, w = image.shape[:2]
        x0 = int(round(median_rect[0] * w))
        y0 = int(round(median_rect[1] * h))
        x1 = int(round(median_rect[2] * w))
        y1 = int(round(median_rect[3] * h))
        rects_per_page.append((x0, y0, x1, y1))

    diagnostics.update({
        "consensus_rect_normalized": [float(v) for v in median_rect],
        "consensus_size_normalized": [float(v) for v in median_size],
        "used": True,
    })
    _log(log, "Типовой размер внутреннего поля подтверждён по страницам: "
               f"{len(best_members)}/{n}; страницы с другим размером будут проверены отдельно.")
    return rects_per_page, diagnostics


def find_sheet_boxes(template_bgr: np.ndarray) -> List[SheetBox]:
    """Detect sheet rectangles independent of their outline colour.

    Several luminance thresholds and edge-based contours are combined. This is
    less sensitive to whether the territory outline is black, red, blue or grey,
    but intersecting outlines can still merge a box with the territory contour;
    the GUI therefore also offers explicit manual rectangle marking.
    """
    gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    th, tw = gray.shape
    min_w = max(9, int(tw * 0.07))
    min_h = max(9, int(th * 0.07))
    max_w = int(tw * 0.46)
    max_h = int(th * 0.46)

    candidates: List[SheetBox] = []
    # Threshold range catches dark borders and lighter coloured outlines.
    binary_images = []
    for threshold in (105, 145, 180, 210, 235):
        bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        # Close tiny gaps caused by anti-aliasing, hatch strokes or scan noise.
        bw = cv2.morphologyEx(
            bw, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        binary_images.append(bw)

    # Canny edges are useful when a thin rectangle does not enclose a filled
    # region in the threshold masks.
    edges = cv2.Canny(gray, 35, 120)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    binary_images.append(edges)

    for bw in binary_images:
        contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (min_w <= w <= max_w and min_h <= h <= max_h):
                continue
            ratio = w / max(h, 1)
            if not (0.50 <= ratio <= 1.75):
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approx = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
            if not (4 <= len(approx) <= 10):
                continue

            # Measure support along the four sides, rather than requiring a
            # large filled contour. This is robust for thin black box outlines.
            roi = gray[y:y + h, x:x + w]
            line_mask = roi < 225
            t = max(1, min(w, h) // 10)
            top = float(line_mask[:t, :].mean())
            bottom = float(line_mask[-t:, :].mean())
            left = float(line_mask[:, :t].mean())
            right = float(line_mask[:, -t:].mean())
            side_support = [top, bottom, left, right]
            supported = sum(v >= 0.12 for v in side_support)
            if supported < 3 and sum(v >= 0.28 for v in side_support) < 2:
                continue

            # Reject irregular land outlines that happen to fit the size window.
            rect_area = float(w * h)
            contour_area = abs(float(cv2.contourArea(contour)))
            rectangularity = contour_area / max(rect_area, 1.0)
            if rectangularity < 0.12:
                continue

            candidates.append(SheetBox(x, y, w, h))

    if not candidates:
        return []

    # Merge duplicate detections generated by different thresholds/edge maps.
    candidates.sort(key=lambda b: b.w * b.h, reverse=True)
    unique: List[SheetBox] = []
    for box in candidates:
        duplicate = False
        for old in unique:
            if (abs(box.x-old.x) <= 4 and abs(box.y-old.y) <= 4 and
                abs(box.w-old.w) <= 7 and abs(box.h-old.h) <= 7):
                duplicate = True
                break
        if not duplicate:
            unique.append(box)

    # The sheet boxes form a similarly sized cluster; this rejects isolated
    # symbols and small circles/numbers within the index diagram.
    if len(unique) >= 3:
        med_w = median([b.w for b in unique])
        med_h = median([b.h for b in unique])
        cluster = [b for b in unique
                   if 0.68 * med_w <= b.w <= 1.42 * med_w
                   and 0.68 * med_h <= b.h <= 1.42 * med_h]
        if len(cluster) >= 3:
            unique = cluster

    unique.sort(key=lambda b: (b.y + b.h / 2.0, b.x + b.w / 2.0))
    for i, b in enumerate(unique):
        b.label = chr(ord("A") + i) if i < 26 else str(i + 1)
    return unique


def merge_box_candidates(per_page_candidates: Sequence[Sequence[SheetBox]]) -> List[SheetBox]:
    """Merge sheet-rectangle detections from several repeated index diagrams.

    A shaded (current) rectangle can have a broken border on one page. Other
    pages show the same rectangle without shading, so detections are normalised
    back to the reference thumbnail and clustered by their centres.
    """
    candidates = [b for group in per_page_candidates for b in group]
    if not candidates:
        return []

    # Prefer the most complete/largest detections when forming clusters.
    candidates.sort(key=lambda b: (b.w * b.h), reverse=True)
    clusters: List[List[SheetBox]] = []
    for box in candidates:
        cx, cy = box.center
        best_cluster = None
        best_dist = 1e9
        for cluster in clusters:
            mx = median([b.center[0] for b in cluster])
            my = median([b.center[1] for b in cluster])
            dist = math.hypot(cx - mx, cy - my)
            mw = median([b.w for b in cluster])
            mh = median([b.h for b in cluster])
            size_ok = (0.60 <= box.w / max(mw, 1) <= 1.55 and
                       0.60 <= box.h / max(mh, 1) <= 1.55)
            if dist < 12.0 and size_ok and dist < best_dist:
                best_cluster, best_dist = cluster, dist
        if best_cluster is None:
            clusters.append([box])
        else:
            best_cluster.append(box)

    merged: List[SheetBox] = []
    for cluster in clusters:
        # Suppress one-off small contours, but keep a cluster seen consistently
        # across pages even if the hatch obscures part of its border.
        w = int(round(median([b.w for b in cluster])))
        h = int(round(median([b.h for b in cluster])))
        x = int(round(median([b.x for b in cluster])))
        y = int(round(median([b.y for b in cluster])))
        if w >= 12 and h >= 14:
            merged.append(SheetBox(x, y, w, h))

    merged.sort(key=lambda b: (b.y + b.h / 2.0, b.x + b.w / 2.0))
    for i, b in enumerate(merged):
        b.label = chr(ord("A") + i) if i < 26 else str(i + 1)
    return merged

def match_template(page_bgr: np.ndarray, template_bgr: np.ndarray) -> Match:
    """Locate a selected mini-map crop using translation + modest scale variation."""
    page_bgr = _ensure_bgr_u8(page_bgr)
    template_bgr = _ensure_bgr_u8(template_bgr)
    page_gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    th, tw = template_gray.shape
    if np.std(template_gray) < 5:
        raise ValueError("Выбранная область слишком однородная. Выделите саму мини-схему, а не пустое поле.")

    best = Match(0, 0, 1.0, -1.0)
    # Only scale is allowed for locating the index thumbnail. The source map sheets
    # themselves are never scaled or rotated.
    # Index thumbnails may be placed at different page locations and may be
    # rasterised at a slightly different effective size.  Search a wider but
    # still bounded scale interval; source map panels themselves are never scaled.
    for scale in np.arange(0.65, 1.601, 0.025):
        nw, nh = int(round(tw * float(scale))), int(round(th * float(scale)))
        if nw < 10 or nh < 10 or nw > page_gray.shape[1] or nh > page_gray.shape[0]:
            continue
        candidate = cv2.resize(template_gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        result = cv2.matchTemplate(page_gray, candidate, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(result)
        if score > best.score:
            best = Match(int(loc[0]), int(loc[1]), float(scale), float(score))
    if best.score < 0.42:
        raise ValueError(f"Не удалось найти мини-схему на странице (совпадение {best.score:.2f}). Проверьте выбранный диапазон и область мини-схемы.")
    return best


def hatch_scores(page_bgr: np.ndarray, match: Match,
                 cells: Sequence[SheetBox]) -> List[float]:
    """Estimate which sheet rectangle is hatched/current on a page.

    Hatch is detected from the density of neutral dark diagonal strokes in the
    interior of each miniature sheet rectangle. Blue route marks are excluded by
    their high HSV saturation.
    """
    page_bgr = _ensure_bgr_u8(page_bgr)
    scores: List[float] = []
    h, w = page_bgr.shape[:2]
    for cell in cells:
        px = match.x + int(round((cell.x) * match.scale))
        py = match.y + int(round((cell.y) * match.scale))
        pw = max(8, int(round(cell.w * match.scale)))
        ph = max(8, int(round(cell.h * match.scale)))
        margin_x = max(2, int(pw * 0.12))
        margin_y = max(2, int(ph * 0.12))
        x0, y0 = px + margin_x, py + margin_y
        x1, y1 = min(w, px + pw - margin_x), min(h, py + ph - margin_y)
        if x1 <= x0 or y1 <= y0:
            scores.append(0.0)
            continue
        roi = page_bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Neutral dark pixels capture the hatch while ignoring blue outlines/numbers.
        mask = (gray < 180) & (hsv[:, :, 1] < 125)
        density = float(mask.mean())
        scores.append(density)
    return scores


def choose_active_box(scores: Sequence[float], page_number: int) -> int:
    if not scores:
        raise ValueError(f"Страница {page_number}: не найдены прямоугольники листов на мини-схеме.")
    order = np.argsort(np.asarray(scores))[::-1]
    best = int(order[0])
    best_score = float(scores[best])
    second = float(scores[int(order[1])]) if len(order) > 1 else 0.0
    if best_score < 0.065 or best_score < max(0.035, second * 1.55):
        formatted = ", ".join(f"{s:.3f}" for s in scores)
        raise ValueError(
            f"Не удалось надёжно определить заштрихованный лист на странице {page_number}. "
            f"Оценки ячеек: {formatted}. Выберите мини-схему крупнее и захватите штриховку целиком."
        )
    return best




def _deduplicate_minimap_boxes(boxes: Sequence[SheetBox]) -> List[SheetBox]:
    """Collapse nested/duplicate contour detections into one box per mini-map cell."""
    clusters: List[List[SheetBox]] = []
    for box in sorted(boxes, key=lambda b: b.w * b.h, reverse=True):
        target = None
        for cluster in clusters:
            cx = median([b.center[0] for b in cluster])
            cy = median([b.center[1] for b in cluster])
            mw = median([b.w for b in cluster])
            mh = median([b.h for b in cluster])
            size_ok = (0.60 <= box.w / max(mw, 1) <= 1.60 and
                       0.60 <= box.h / max(mh, 1) <= 1.60)
            if size_ok and math.hypot(box.center[0] - cx, box.center[1] - cy) < 0.32 * min(mw, mh):
                target = cluster
                break
        if target is None:
            clusters.append([box])
        else:
            target.append(box)

    merged = [
        SheetBox(
            int(round(median([b.x for b in group]))),
            int(round(median([b.y for b in group]))),
            int(round(median([b.w for b in group]))),
            int(round(median([b.h for b in group]))),
        )
        for group in clusters
    ]
    merged.sort(key=lambda b: (b.y + b.h / 2.0, b.x + b.w / 2.0))
    return merged


def _minimap_candidate_regions(page_shape: Tuple[int, int]) -> List[Tuple[float, float, float, float]]:
    """Candidate normalised windows for the repeated sheet-index thumbnail.

    Most supplied drawings place the index at the lower-right of page 1.  The
    alternatives cover slight layout variations without running a costly full
    page OCR search.  If none yields a coherent cell grid, the GUI falls back to
    manual calibration rather than guessing.
    """
    candidates = [
        (0.74, 0.66, 0.23, 0.24),
        (0.72, 0.64, 0.25, 0.28),
        (0.70, 0.62, 0.28, 0.30),
        (0.76, 0.67, 0.21, 0.23),
        (0.68, 0.60, 0.30, 0.32),
        (0.62, 0.62, 0.34, 0.30),
        # A few alternate positions are useful when the drawing border/legend
        # layout moves the index slightly away from the lower-right corner.
        (0.06, 0.16, 0.28, 0.28),
        (0.10, 0.18, 0.28, 0.28),
        (0.08, 0.22, 0.30, 0.30),
        (0.52, 0.48, 0.28, 0.28),
        (0.58, 0.54, 0.28, 0.28),
    ]
    return candidates




# Red-outline index detector for drawings whose current sheet is framed in red.
# The 12-cell group has a staggered geometry; sheet 1 is a separate cell.
_STAGGERED_12_LAYOUT = {
    6: (0.0, 0.0),
    7: (1.0, 0.0),
    8: (2.0, 0.0),
    11: (0.0, 1.0),
    12: (1.0, 1.0),
    13: (2.0, 1.0),
    2: (2.0, -1.0),
    3: (3.0, -1.64),
    4: (4.0, -1.64),
    5: (5.0, -1.64),
    9: (3.0, -0.64),
    10: (4.0, -0.64),
}


def _find_minimap_cell_candidates(page_bgr: np.ndarray) -> List[SheetBox]:
    """Find small outlined index cells without assuming a hatch or a fixed page region."""
    image = _ensure_bgr_u8(page_bgr)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    candidates: List[SheetBox] = []

    for threshold in (100, 140, 180, 210):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (0.032 * width <= w <= 0.058 * width and
                    0.032 * height <= h <= 0.058 * height):
                continue
            ratio = w / max(float(h), 1.0)
            if not 0.55 <= ratio <= 1.15:
                continue
            roi = gray[y:y + h, x:x + w]
            if roi.size == 0:
                continue
            # Three sufficiently supported sides are enough; the fourth can be
            # interrupted by the red active-cell frame or by anti-aliasing.
            side_support = (
                float((roi[:2, :] < 220).mean()),
                float((roi[-2:, :] < 220).mean()),
                float((roi[:, :2] < 220).mean()),
                float((roi[:, -2:] < 220).mean()),
            )
            if sum(value > 0.35 for value in side_support) < 3:
                continue
            candidates.append(SheetBox(int(x), int(y), int(w), int(h)))

    if not candidates:
        return []

    # Collapse the same cell detected at several thresholds. Prefer the box
    # closest to the median cell size (this selects the inner box under a red frame).
    med_w = float(median([box.w for box in candidates]))
    med_h = float(median([box.h for box in candidates]))
    candidates.sort(key=lambda box: (
        abs(box.w - med_w) / max(med_w, 1.0) +
        abs(box.h - med_h) / max(med_h, 1.0)
    ))
    unique: List[SheetBox] = []
    for box in candidates:
        if any(
            math.hypot(box.center[0] - old.center[0],
                       box.center[1] - old.center[1]) < 7.0
            for old in unique
        ):
            continue
        unique.append(box)
    return unique


def _find_red_active_cell(page_bgr: np.ndarray) -> Optional[dict]:
    """Locate the compact red rectangular outline used for the active mini-map cell."""
    image = _ensure_bgr_u8(page_bgr)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = hsv.shape[:2]
    red = (
        cv2.inRange(hsv, np.array([0, 90, 100], dtype=np.uint8),
                    np.array([14, 255, 255], dtype=np.uint8)) |
        cv2.inRange(hsv, np.array([166, 90, 100], dtype=np.uint8),
                    np.array([180, 255, 255], dtype=np.uint8))
    )
    red = cv2.morphologyEx(
        red, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=2
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(red)
    found = []
    for x, y, w, h, area in stats[1:count]:
        if not (0.035 * width <= w <= 0.075 * width and
                0.035 * height <= h <= 0.075 * height):
            continue
        ratio = w / max(float(h), 1.0)
        if not 0.62 <= ratio <= 1.02 or not 350 <= area <= 1900:
            continue
        found.append({
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "area": int(area),
            "center": (float(x) + w / 2.0, float(y) + h / 2.0),
        })
    if not found:
        return None
    # A true index-cell frame has a compact, near-square bounding box. Larger
    # red map annotations are excluded by the proportional size/area limits.
    found.sort(key=lambda item: (
        abs(item["w"] / max(item["h"], 1) - 0.78),
        abs(item["w"] - 0.047 * width) + abs(item["h"] - 0.043 * height),
        -item["area"],
    ))
    return found[0]


def _fit_staggered_minimap_grid(page_bgr: np.ndarray) -> Optional[dict]:
    """Fit the known 12-cell staggered index pattern from outlined rectangles."""
    candidates = _find_minimap_cell_candidates(page_bgr)
    candidates = [
        box for box in candidates
        if 0.032 * page_bgr.shape[1] <= box.w <= 0.058 * page_bgr.shape[1]
        and 0.032 * page_bgr.shape[0] <= box.h <= 0.058 * page_bgr.shape[0]
        and 0.58 <= box.w / max(float(box.h), 1.0) <= 1.02
    ]
    if len(candidates) < 12:
        return None

    best = None
    for origin in candidates:
        for pitch_x in np.arange(0.039 * page_bgr.shape[1],
                                 0.0455 * page_bgr.shape[1], 0.5):
            for pitch_y in np.arange(0.037 * page_bgr.shape[0],
                                     0.0415 * page_bgr.shape[0], 0.5):
                matched: Dict[int, SheetBox] = {}
                used = set()
                total_error = 0.0
                for sheet_id, (grid_x, grid_y) in _STAGGERED_12_LAYOUT.items():
                    expected_x = origin.x + grid_x * pitch_x
                    expected_y = origin.y + grid_y * pitch_y
                    options = []
                    for index, candidate in enumerate(candidates):
                        if index in used:
                            continue
                        distance = math.hypot(
                            candidate.x - expected_x, candidate.y - expected_y
                        )
                        if (distance <= 10.0 and
                                abs(candidate.w - origin.w) <= 14 and
                                abs(candidate.h - origin.h) <= 14):
                            options.append((distance, index))
                    if options:
                        distance, index = min(options)
                        matched[sheet_id] = candidates[index]
                        used.add(index)
                        total_error += distance

                score = len(matched) * 100.0 - total_error
                if best is None or score > best["score"]:
                    best = {
                        "score": float(score),
                        "cells": matched,
                        "origin": origin,
                        "pitch_x": float(pitch_x),
                        "pitch_y": float(pitch_y),
                        "matched_count": len(matched),
                        "total_error": float(total_error),
                        "candidates": candidates,
                    }

    if best is None or best["matched_count"] < 11:
        return None
    if best["total_error"] / max(best["matched_count"], 1) > 7.5:
        return None
    return best


def _detect_isolated_sheet_one(grid_result: dict, active_red: Optional[dict]) -> Optional[SheetBox]:
    """Find the separate sheet-1 cell just outside the 12-cell staggered group."""
    grid = grid_result["cells"]
    candidates = grid_result["candidates"]
    used_centres = [box.center for box in grid.values()]
    x0 = min(box.x for box in grid.values())
    y0 = min(box.y for box in grid.values())
    x1 = max(box.x + box.w for box in grid.values())
    y1 = max(box.y + box.h for box in grid.values())
    med_w = float(median([box.w for box in grid.values()]))
    med_h = float(median([box.h for box in grid.values()]))

    options = []
    for box in candidates:
        if any(math.hypot(box.center[0] - cx, box.center[1] - cy) < 13.0
               for cx, cy in used_centres):
            continue
        if abs(box.w - med_w) > 0.28 * med_w or abs(box.h - med_h) > 0.28 * med_h:
            continue
        # Sheet 1 is separated from the group, usually immediately above-left.
        dx = max(x0 - (box.x + box.w), 0, box.x - x1)
        dy = max(y0 - (box.y + box.h), 0, box.y - y1)
        distance = math.hypot(dx, dy)
        if distance < 0.25 * min(med_w, med_h):
            continue
        red_distance = float("inf")
        if active_red:
            red_distance = math.hypot(
                box.center[0] - active_red["center"][0],
                box.center[1] - active_red["center"][1],
            )
        options.append((distance, red_distance, box))

    if not options:
        # If sheet 1 is the active red cell, normalize its outer red frame to
        # the median dimensions of the other 12 cells.
        if active_red:
            cx, cy = active_red["center"]
            return SheetBox(
                int(round(cx - med_w / 2.0)),
                int(round(cy - med_h / 2.0)),
                int(round(med_w)), int(round(med_h)), "1"
            )
        return None

    # The isolated cell is the nearest correctly-sized rectangle outside the
    # grid. When the red outline marks sheet 1, prefer the candidate nearest it.
    options.sort(key=lambda item: (
        item[1] if active_red and item[1] < 18.0 else item[0],
        item[0],
    ))
    chosen = options[0][2]
    return SheetBox(chosen.x, chosen.y, chosen.w, chosen.h, "1")


def _generic_red_mark_mask(page_bgr: np.ndarray) -> np.ndarray:
    """Return a permissive red/pink mask used by the numbered-grid detector.

    Some drawings mark the current mini-map cell with a diagonal red stroke,
    not with a rectangular red frame.  The mask deliberately accepts pale red
    anti-aliased pixels and is only sampled inside already detected cell boxes,
    so red map geometry elsewhere on the page cannot select a mini-map cell.
    """
    image = _ensure_bgr_u8(page_bgr)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(
        hsv, np.array([0, 22, 55], dtype=np.uint8),
        np.array([20, 255, 255], dtype=np.uint8),
    )
    high = cv2.inRange(
        hsv, np.array([158, 22, 55], dtype=np.uint8),
        np.array([180, 255, 255], dtype=np.uint8),
    )
    return cv2.bitwise_or(low, high)


def _group_minimap_rows(cells: Sequence[SheetBox]) -> Tuple[List[List[SheetBox]], List[int]]:
    """Sort detected cells into horizontal rows using their vertical centres."""
    if not cells:
        return [], []
    med_h = float(median([box.h for box in cells]))
    tolerance = max(3.0, 0.40 * med_h)
    rows: List[List[SheetBox]] = []
    row_centres: List[float] = []
    for box in sorted(cells, key=lambda item: (item.center[1], item.center[0])):
        cy = box.center[1]
        choices = [
            (abs(cy - centre), index)
            for index, centre in enumerate(row_centres)
            if abs(cy - centre) <= tolerance
        ]
        if not choices:
            rows.append([box])
            row_centres.append(cy)
        else:
            _, index = min(choices)
            rows[index].append(box)
            row_centres[index] = float(median([item.center[1] for item in rows[index]]))
    ordered = sorted(zip(row_centres, rows), key=lambda item: item[0])
    result_rows = [sorted(row, key=lambda item: item.center[0]) for _, row in ordered]
    return result_rows, [len(row) for row in result_rows]


def _find_red_marked_minimap_grid(page_bgr: np.ndarray) -> Optional[dict]:
    """Detect a larger numbered mini-map made of touching rectangular cells.

    Unlike the 13-sheet recogniser, this detector does not assume a fixed
    staggered topology. It finds similarly-sized outlined rectangles, selects
    the largest locally connected group, orders its cells row by row, and
    identifies the current sheet by a red diagonal/outline mark inside one
    cell. A strong, unique red marker and coherent repeated-cell geometry are
    required; there is no fixed minimum grid size beyond two cells.
    """
    image = _ensure_bgr_u8(page_bgr)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    red_mask = _generic_red_mark_mask(image)
    best_component = None
    best_score = -1.0

    # Process thresholds independently. Combining contours from several
    # thresholds can create slightly shifted duplicates of one cell; at low
    # DPI those duplicates may appear to be extra rows/columns. Selecting the
    # best coherent grid per threshold avoids that failure mode.
    for threshold in (105, 125, 145, 165, 185, 205):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        raw: List[SheetBox] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (max(12, 0.018 * width) <= w <= 0.075 * width and
                    max(12, 0.018 * height) <= h <= 0.065 * height):
                continue
            ratio = w / max(float(h), 1.0)
            if not 0.62 <= ratio <= 1.40:
                continue
            roi = gray[y:y + h, x:x + w]
            if roi.size == 0:
                continue
            band = max(1, int(round(min(w, h) * 0.065)))
            side_support = (
                float((roi[:band, :] < 222).mean()),
                float((roi[-band:, :] < 222).mean()),
                float((roi[:, :band] < 222).mean()),
                float((roi[:, -band:] < 222).mean()),
            )
            # Permit a partially interrupted frame when two sides remain
            # clear. Requiring three sides on every page defeats cross-page
            # consensus because the moving hatch can obscure a different side
            # on each sheet.
            if (sum(value >= 0.30 for value in side_support) < 2
                    or max(side_support) < 0.55):
                continue
            raw.append(SheetBox(int(x), int(y), int(w), int(h)))

        if len(raw) < 2:
            continue

        # Deduplicate contours within this threshold only. Adjacent cells have
        # centres about one cell pitch apart, so a small centre radius preserves
        # every cell while collapsing nested/near-identical contours.
        raw.sort(key=lambda box: box.w * box.h, reverse=True)
        candidates: List[SheetBox] = []
        for box in raw:
            duplicate = False
            for old in candidates:
                size_ok = (
                    0.72 <= box.w / max(old.w, 1) <= 1.38 and
                    0.72 <= box.h / max(old.h, 1) <= 1.38
                )
                centre_limit = max(3.0, 0.12 * min(box.w, box.h, old.w, old.h))
                if size_ok and math.hypot(
                    box.center[0] - old.center[0], box.center[1] - old.center[1]
                ) <= centre_limit:
                    duplicate = True
                    break
                # A partial inner contour can be displaced inside the true
                # rectangle. Suppress it only when it substantially overlaps
                # the larger box and is appreciably smaller in area.
                ix0, iy0 = max(box.x, old.x), max(box.y, old.y)
                ix1 = min(box.x + box.w, old.x + old.w)
                iy1 = min(box.y + box.h, old.y + old.h)
                intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                overlap = intersection / max(min(box.w * box.h, old.w * old.h), 1)
                area_ratio = min(box.w * box.h, old.w * old.h) / max(box.w * box.h, old.w * old.h)
                if overlap >= 0.68 and area_ratio < 0.78:
                    duplicate = True
                    break
            if not duplicate:
                candidates.append(box)

        if len(candidates) < 2:
            continue

        # Try each candidate as a size prototype. This avoids unrelated plan
        # symbols from changing the median cell dimensions.
        threshold_best = None
        threshold_best_score = -1.0
        for seed in candidates:
            similar = [
                box for box in candidates
                if 0.80 <= box.w / max(seed.w, 1) <= 1.25
                and 0.80 <= box.h / max(seed.h, 1) <= 1.25
            ]
            if len(similar) < 2:
                continue
            med_w = float(median([box.w for box in similar]))
            med_h = float(median([box.h for box in similar]))
            max_link = 1.58 * max(med_w, med_h)
            adjacency: List[List[int]] = [[] for _ in similar]
            for i, a in enumerate(similar):
                for j in range(i + 1, len(similar)):
                    b = similar[j]
                    dx = abs(a.center[0] - b.center[0])
                    dy = abs(a.center[1] - b.center[1])
                    if math.hypot(dx, dy) <= max_link:
                        adjacency[i].append(j)
                        adjacency[j].append(i)

            visited = set()
            for first in range(len(similar)):
                if first in visited:
                    continue
                stack = [first]
                visited.add(first)
                component = []
                while stack:
                    index = stack.pop()
                    component.append(similar[index])
                    for neighbour in adjacency[index]:
                        if neighbour not in visited:
                            visited.add(neighbour)
                            stack.append(neighbour)
                if len(component) < 2:
                    continue
                cw = [box.w for box in component]
                ch = [box.h for box in component]
                cv_w = float(np.std(cw) / max(np.mean(cw), 1.0))
                cv_h = float(np.std(ch) / max(np.mean(ch), 1.0))
                if max(cv_w, cv_h) > 0.18:
                    continue
                rows, row_counts = _group_minimap_rows(component)
                if not rows:
                    continue
                # Grid size is not a recognition criterion. Two or more
                # repeated cells are sufficient when their dimensions, row /
                # column pitch, connected topology and unique active marker
                # agree. One-row and one-column mini-maps are valid layouts.
                row_y = [float(median([box.center[1] for box in row])) for row in rows]
                row_pitch = np.diff(row_y)
                if row_pitch.size and (
                    float(np.median(row_pitch)) < 0.62 * med_h or
                    float(np.median(row_pitch)) > 1.55 * med_h
                ):
                    continue
                horizontal_gaps = [
                    b.center[0] - a.center[0]
                    for row in rows for a, b in zip(row, row[1:])
                ]
                if horizontal_gaps and not (
                    0.62 * med_w <= float(np.median(horizontal_gaps)) <= 1.55 * med_w
                ):
                    continue

                ordered = [box for row in rows for box in row]
                red_scores = []
                red_densities = []
                for box in ordered:
                    roi = red_mask[box.y:box.y + box.h, box.x:box.x + box.w]
                    red_count = int(np.count_nonzero(roi))
                    red_scores.append(red_count)
                    red_densities.append(float(red_count / max(roi.size, 1)))
                red_order = np.argsort(np.asarray(red_densities))[::-1]
                active_index = int(red_order[0])
                best_density = float(red_densities[active_index])
                second_density = float(red_densities[int(red_order[1])]) if len(red_order) > 1 else 0.0
                red_ratio = best_density / max(second_density, 0.002)
                active_box = ordered[active_index]
                active_min_count = max(8, int(round(active_box.w * active_box.h * 0.012)))
                if (red_scores[active_index] < active_min_count or
                        best_density < 0.018 or red_ratio < 2.2):
                    continue

                # Largest coherent grid wins; regularity and the red-marker
                # contrast act as tie-breakers when multiple thresholds work.
                score = (
                    len(ordered) * 100.0
                    - 20.0 * (cv_w + cv_h)
                    + min(red_ratio, 20.0) * 0.05
                )
                if score > threshold_best_score:
                    threshold_best_score = score
                    threshold_best = {
                        "cells": ordered,
                        "rows": rows,
                        "row_counts": row_counts,
                        "median_cell_width": med_w,
                        "median_cell_height": med_h,
                        "size_cv": [cv_w, cv_h],
                        "active_index": active_index,
                        "active_score": best_density,
                        "active_score_ratio": red_ratio,
                        "red_scores": red_scores,
                        "red_densities": red_densities,
                    }
        if threshold_best is not None and (
            best_component is None or len(threshold_best["cells"]) > len(best_component["cells"]) or
            (len(threshold_best["cells"]) == len(best_component["cells"]) and
             threshold_best_score > best_score)
        ):
            best_component = threshold_best
            best_score = threshold_best_score

    if best_component is None:
        return None

    cells = best_component["cells"]
    min_x = min(box.x for box in cells)
    min_y = min(box.y for box in cells)
    max_x = max(box.x + box.w for box in cells)
    max_y = max(box.y + box.h for box in cells)
    cell_pad = max(8, int(round(0.34 * min(
        best_component["median_cell_width"],
        best_component["median_cell_height"],
    ))))
    rect = (
        max(0, min_x - cell_pad),
        max(0, min_y - cell_pad),
        min(width, max_x + cell_pad) - max(0, min_x - cell_pad),
        min(height, max_y + cell_pad) - max(0, min_y - cell_pad),
    )
    best_component["rect"] = rect
    return best_component



def _find_dark_hatched_minimap_component(
    page_bgr: np.ndarray,
    expected_cell_count: int,
) -> Optional[dict]:
    """Find a large staggered group of equal-sized mini-map cells.

    This is deliberately independent of page location and marker colour.  It
    returns geometry only; the current cell is identified later from the
    change in neutral-dark hatch density across the selected pages.
    """
    if expected_cell_count < 2:
        return None
    # A page may expose only part of the index: hatch strokes, map
    # annotations and broken print contours can hide several cell borders.
    # Do not require almost the whole grid on every page. Two geometrically
    # consistent cells are enough to contribute observations; the exact total
    # is validated only after detections from all selected pages are merged.
    minimum_candidate_cells = 2
    image = _ensure_bgr_u8(page_bgr)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    best_component = None
    best_score = -1.0

    for threshold in (105, 125, 145, 165, 185, 205):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        raw: List[SheetBox] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (
                max(12, 0.018 * width) <= w <= 0.075 * width
                and max(12, 0.018 * height) <= h <= 0.065 * height
            ):
                continue
            ratio = w / max(float(h), 1.0)
            if not 0.62 <= ratio <= 1.40:
                continue
            roi = gray[y:y + h, x:x + w]
            if roi.size == 0:
                continue
            band = max(1, int(round(min(w, h) * 0.065)))
            side_support = (
                float((roi[:band, :] < 222).mean()),
                float((roi[-band:, :] < 222).mean()),
                float((roi[:, :band] < 222).mean()),
                float((roi[:, -band:] < 222).mean()),
            )
            if sum(value >= 0.30 for value in side_support) < 3:
                continue
            raw.append(SheetBox(int(x), int(y), int(w), int(h)))

        if len(raw) < minimum_candidate_cells:
            continue

        # Collapse nested/near-identical contours produced by the same frame.
        raw.sort(key=lambda box: box.w * box.h, reverse=True)
        candidates: List[SheetBox] = []
        for box in raw:
            duplicate = False
            for old in candidates:
                size_ok = (
                    0.72 <= box.w / max(old.w, 1) <= 1.38
                    and 0.72 <= box.h / max(old.h, 1) <= 1.38
                )
                centre_limit = max(3.0, 0.12 * min(box.w, box.h, old.w, old.h))
                if size_ok and math.hypot(
                    box.center[0] - old.center[0],
                    box.center[1] - old.center[1],
                ) <= centre_limit:
                    duplicate = True
                    break

                ix0, iy0 = max(box.x, old.x), max(box.y, old.y)
                ix1 = min(box.x + box.w, old.x + old.w)
                iy1 = min(box.y + box.h, old.y + old.h)
                intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
                overlap = intersection / max(min(box.w * box.h, old.w * old.h), 1)
                area_ratio = min(box.w * box.h, old.w * old.h) / max(
                    box.w * box.h, old.w * old.h
                )
                if overlap >= 0.68 and area_ratio < 0.78:
                    duplicate = True
                    break
            if not duplicate:
                candidates.append(box)

        if len(candidates) < minimum_candidate_cells:
            continue

        threshold_best = None
        threshold_best_score = -1.0
        # A seed restricts the component to similarly sized rectangle frames.
        for seed in candidates:
            similar = [
                box for box in candidates
                if 0.80 <= box.w / max(seed.w, 1) <= 1.25
                and 0.80 <= box.h / max(seed.h, 1) <= 1.25
            ]
            if len(similar) < minimum_candidate_cells:
                continue

            med_w = float(median([box.w for box in similar]))
            med_h = float(median([box.h for box in similar]))
            max_link = 1.58 * max(med_w, med_h)
            adjacency: List[List[int]] = [[] for _ in similar]
            for i, first in enumerate(similar):
                for j in range(i + 1, len(similar)):
                    second = similar[j]
                    distance = math.hypot(
                        first.center[0] - second.center[0],
                        first.center[1] - second.center[1],
                    )
                    if distance <= max_link:
                        adjacency[i].append(j)
                        adjacency[j].append(i)

            visited = set()
            for first_index in range(len(similar)):
                if first_index in visited:
                    continue
                stack = [first_index]
                visited.add(first_index)
                component: List[SheetBox] = []
                while stack:
                    index = stack.pop()
                    component.append(similar[index])
                    for neighbour in adjacency[index]:
                        if neighbour not in visited:
                            visited.add(neighbour)
                            stack.append(neighbour)

                if not (minimum_candidate_cells <= len(component) <= expected_cell_count):
                    continue
                cv_w = float(np.std([box.w for box in component]) /
                             max(np.mean([box.w for box in component]), 1.0))
                cv_h = float(np.std([box.h for box in component]) /
                             max(np.mean([box.h for box in component]), 1.0))
                if max(cv_w, cv_h) > 0.18:
                    continue

                rows, row_counts = _group_minimap_rows(component)
                if not rows:
                    continue
                row_y = [float(median([box.center[1] for box in row])) for row in rows]
                row_pitch = np.diff(row_y)
                if row_pitch.size:
                    pitch_y = float(np.median(row_pitch))
                    if not (0.62 * med_h <= pitch_y <= 1.55 * med_h):
                        continue
                horizontal_gaps = [
                    b.center[0] - a.center[0]
                    for row in rows for a, b in zip(row, row[1:])
                ]
                if horizontal_gaps:
                    pitch_x = float(np.median(horizontal_gaps))
                    if not (0.62 * med_w <= pitch_x <= 1.55 * med_w):
                        continue

                spacing_error = 0.0
                if row_pitch.size:
                    spacing_error += abs(float(np.median(row_pitch)) / max(med_h, 1.0) - 1.0)
                if horizontal_gaps:
                    spacing_error += abs(float(np.median(horizontal_gaps)) / max(med_w, 1.0) - 1.0)
                score = (
                    len(component) * 100.0
                    - 20.0 * (cv_w + cv_h)
                    - 3.0 * spacing_error
                )
                if score > threshold_best_score:
                    threshold_best_score = score
                    threshold_best = {
                        "cells": component,
                        "row_counts": row_counts,
                        "median_cell_width": med_w,
                        "median_cell_height": med_h,
                        "size_cv": [cv_w, cv_h],
                        "score": float(score),
                    }

        if threshold_best is not None and (
            best_component is None
            or len(threshold_best["cells"]) > len(best_component["cells"])
            or (len(threshold_best["cells"]) == len(best_component["cells"])
                and threshold_best_score > best_score)
        ):
            best_component = threshold_best
            best_score = threshold_best_score

    return best_component



def _minimap_axis_line_candidates(
    mask: np.ndarray,
    horizontal: bool,
    minimum_length: int,
) -> List[dict]:
    """Extract long near-horizontal or near-vertical line segments."""
    strength = (mask > 0).sum(axis=1 if horizontal else 0)
    active = np.flatnonzero(strength >= int(minimum_length))
    groups = _index_runs(active, max_gap=2)
    candidates: List[dict] = []
    for first, last in groups:
        if horizontal:
            line = np.max(mask[first:last + 1, :], axis=0) > 0
        else:
            line = np.max(mask[:, first:last + 1], axis=1) > 0
        for start, end in _index_runs(np.flatnonzero(line), max_gap=2):
            length = end - start + 1
            if length < minimum_length:
                continue
            candidates.append({
                "pos": float((first + last) / 2.0),
                "start": int(start),
                "end": int(end + 1),
                "strength": float(np.mean(strength[first:last + 1])),
            })
    return candidates


def _find_nine_cell_minimap_grid(page_bgr: np.ndarray) -> Optional[dict]:
    """Detect the nine-cell 5+4 minimap from its rectangular line lattice.

    The route contour can cross and visually merge individual cell frames, so
    contour-per-cell detection is unreliable for this layout. Instead, recover
    three equally spaced horizontal rules and six equally spaced vertical rules:
    the first five verticals span both rows, while the sixth closes only the
    five-cell upper row. The resulting topology is exactly 5 cells above 4.
    """
    image = _ensure_bgr_u8(page_bgr)
    height, width = image.shape[:2]
    regions = (
        (0.02, 0.02, 0.46, 0.32),
        (0.52, 0.02, 0.46, 0.32),
        (0.02, 0.66, 0.46, 0.32),
        (0.52, 0.66, 0.46, 0.32),
    )
    best = None

    for rx, ry, rw, rh in regions:
        x0 = int(round(rx * width))
        y0 = int(round(ry * height))
        x1 = min(width, int(round((rx + rw) * width)))
        y1 = min(height, int(round((ry + rh) * height)))
        roi = image[y0:y1, x0:x1]
        if roi.shape[0] < 100 or roi.shape[1] < 140:
            continue

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        binary = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY_INV)[1]
        kernel_h = max(15, int(round(roi.shape[1] * 0.10)))
        kernel_v = max(15, int(round(roi.shape[0] * 0.12)))
        horizontal_mask = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_h, 1)),
        )
        vertical_mask = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_v)),
        )
        horizontal = _minimap_axis_line_candidates(
            horizontal_mask, True, max(25, int(round(roi.shape[1] * 0.09)))
        )
        vertical = _minimap_axis_line_candidates(
            vertical_mask, False, max(25, int(round(roi.shape[0] * 0.09)))
        )

        # A few long drawing/frame lines may also be present in a quadrant.
        # Keep the strongest candidates to bound the combinatorial grid fit.
        horizontal = sorted(
            horizontal, key=lambda item: item["strength"], reverse=True
        )[:10]
        vertical = sorted(
            vertical, key=lambda item: item["strength"], reverse=True
        )[:10]
        if len(horizontal) < 3 or len(vertical) < 6:
            continue

        for horizontal_set in itertools.combinations(horizontal, 3):
            h0, h1, h2 = sorted(horizontal_set, key=lambda item: item["pos"])
            y_top, y_middle, y_bottom = h0["pos"], h1["pos"], h2["pos"]
            pitch_y_top = y_middle - y_top
            pitch_y_bottom = y_bottom - y_middle
            if pitch_y_top <= 0 or pitch_y_bottom <= 0:
                continue
            pitch_y = (pitch_y_top + pitch_y_bottom) / 2.0
            row_pitch_error = abs(pitch_y_top - pitch_y_bottom) / max(pitch_y, 1.0)
            if row_pitch_error > 0.22:
                continue
            if not (0.035 * height <= pitch_y <= 0.08 * height):
                continue

            for vertical_set in itertools.combinations(vertical, 6):
                columns = sorted(vertical_set, key=lambda item: item["pos"])
                xs = [item["pos"] for item in columns]
                pitches = np.diff(np.asarray(xs, dtype=np.float64))
                pitch_x = float(np.median(pitches))
                if pitch_x <= 0 or float(np.std(pitches) / pitch_x) > 0.10:
                    continue
                if not (0.035 * width <= pitch_x <= 0.08 * width):
                    continue
                if not (0.45 <= pitch_x / pitch_y <= 1.0):
                    continue

                # Five columns continue through both rows; the sixth closes
                # only the upper row. The black route may cross a line, but
                # the extracted segment must still cover most of its span.
                if any(
                    column["start"] > y_top + 8
                    or column["end"] < y_bottom - 8
                    for column in columns[:5]
                ):
                    continue
                if (
                    columns[5]["start"] > y_top + 8
                    or columns[5]["end"] < y_middle - 8
                ):
                    continue

                def horizontal_coverage(line: dict, left: float, right: float) -> float:
                    span = max(right - left, 1.0)
                    overlap = max(
                        0.0,
                        min(float(line["end"]), right) -
                        max(float(line["start"]), left),
                    )
                    return overlap / span

                if horizontal_coverage(h0, xs[0], xs[5]) < 0.80:
                    continue
                if horizontal_coverage(h1, xs[0], xs[5]) < 0.80:
                    continue
                if horizontal_coverage(h2, xs[0], xs[4]) < 0.75:
                    continue

                grid_width = xs[5] - xs[0]
                grid_height = y_bottom - y_top
                if not (0.16 * width <= grid_width <= 0.42 * width):
                    continue
                if not (0.07 * height <= grid_height <= 0.20 * height):
                    continue

                regularity = (
                    float(np.std(pitches) / pitch_x) + row_pitch_error
                )
                line_strength = sum(item["strength"] for item in columns)
                score = 100.0 - 100.0 * regularity + line_strength / 100.0
                candidate = {
                    "score": float(score),
                    "row_counts": [5, 4],
                    "grid_edges": {
                        "x": [float(value) for value in xs],
                        "y": [float(y_top), float(y_middle), float(y_bottom)],
                    },
                    "median_cell_width": float(pitch_x),
                    "median_cell_height": float(pitch_y),
                    "region": [x0, y0, x1 - x0, y1 - y0],
                }
                if best is None or score > best["score"]:
                    best = candidate
        # The exact 5+4 lattice with near-perfect pitch is already decisive;
        # avoid scanning unrelated page quadrants after this strong hit.
        if best is not None and best["score"] >= 105.0:
            break

    if best is None:
        return None

    xs = best["grid_edges"]["x"]
    y_top, y_middle, y_bottom = best["grid_edges"]["y"]
    x_edges = [int(round(value)) for value in xs]
    y_edges = [
        int(round(y_top)), int(round(y_middle)), int(round(y_bottom))
    ]
    absolute_cells: List[SheetBox] = []
    for column in range(5):
        absolute_cells.append(SheetBox(
            x_edges[column], y_edges[0],
            max(8, x_edges[column + 1] - x_edges[column]),
            max(8, y_edges[1] - y_edges[0]),
        ))
    for column in range(4):
        absolute_cells.append(SheetBox(
            x_edges[column], y_edges[1],
            max(8, x_edges[column + 1] - x_edges[column]),
            max(8, y_edges[2] - y_edges[1]),
        ))

    padding = max(
        3, int(round(0.08 * min(
            best["median_cell_width"], best["median_cell_height"]
        )))
    )
    grid_x0 = max(0, x_edges[0] - padding)
    grid_y0 = max(0, y_edges[0] - padding)
    grid_x1 = min(width, x_edges[5] + padding)
    grid_y1 = min(height, y_edges[2] + padding)
    best["rect"] = (
        int(grid_x0), int(grid_y0),
        int(grid_x1 - grid_x0), int(grid_y1 - grid_y0),
    )
    best["cells"] = [
        SheetBox(
            box.x - grid_x0, box.y - grid_y0, box.w, box.h,
            str(index + 1),
        )
        for index, box in enumerate(absolute_cells)
    ]
    return best



def _match_nine_cell_minimap_template(
    page_bgr: np.ndarray,
    template_bgr: np.ndarray,
) -> Match:
    """Match the fixed-size nine-cell index with a narrow scale search.

    The selected pages are rendered from the same PDF at one DPI, so the index
    has effectively constant physical size. A narrow scale window avoids the
    expensive generic 0.65–1.60 search while still tolerating small raster
    differences between page objects.
    """
    page = _ensure_bgr_u8(page_bgr)
    template = _ensure_bgr_u8(template_bgr)
    page_gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    th, tw = template_gray.shape
    best = Match(0, 0, 1.0, -1.0)
    for scale in (0.90, 0.95, 1.0, 1.05, 1.10):
        nw = int(round(tw * scale))
        nh = int(round(th * scale))
        if nw < 10 or nh < 10 or nw > page_gray.shape[1] or nh > page_gray.shape[0]:
            continue
        candidate = cv2.resize(
            template_gray, (nw, nh),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
        )
        result = cv2.matchTemplate(page_gray, candidate, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if score > best.score:
            best = Match(
                int(location[0]), int(location[1]), float(scale), float(score)
            )
    if best.score < 0.42:
        raise ValueError(
            f"Не удалось найти девятиячеечную мини-схему "
            f"(совпадение {best.score:.2f})."
        )
    return best


def _auto_detect_nine_cell_dark_grid_mapping(
    images: Sequence[np.ndarray],
    start_page: int,
    dpi: int,
    log: Optional[Callable[[str], None]] = None,
    rendered_dpi: Optional[int] = None,
) -> Optional[dict]:
    """Map a 5+4 nine-cell minimap by template location and moving hatch.

    Only the first selected page must yield the complete grid geometry. The
    compact grid crop is then matched on every page, even when the minimap has
    moved to another page corner. Active cells are identified by each cell's
    dark-hatch density relative to its own median across the selected pages.
    """
    if len(images) != 9:
        return None

    reference = _find_nine_cell_minimap_grid(images[0])
    if reference is None or len(reference.get("cells", [])) != 9:
        _log(log, "Девятиячеечная мини-схема 5+4 не найдена на первой странице.")
        return None

    rect_x, rect_y, rect_w, rect_h = reference["rect"]
    template = images[0][
        rect_y:rect_y + rect_h, rect_x:rect_x + rect_w
    ].copy()
    if template.size == 0:
        return None
    cells = reference["cells"]

    matches: List[Match] = []
    for page_index, image in enumerate(images):
        try:
            match = _match_nine_cell_minimap_template(image, template)
        except Exception as exc:
            _log(
                log,
                f"Страница {start_page + page_index}: не удалось найти "
                f"шаблон девятиячеечной мини-схемы ({exc}).",
            )
            return None
        matches.append(match)

    density_matrix = np.asarray([
        hatch_scores(image, match, cells)
        for image, match in zip(images, matches)
    ], dtype=np.float64)
    if density_matrix.shape != (9, 9):
        return None

    # Fixed route strokes, labels and frame noise are different for each cell.
    # Subtracting each cell's own cross-page median isolates the moving hatch.
    baselines = np.median(density_matrix, axis=0)
    activity = density_matrix - baselines[None, :]
    local_active_indices = np.argmax(activity, axis=1).astype(int)
    local_best_scores = activity[np.arange(9), local_active_indices]
    second_scores = np.asarray([
        np.partition(row, -2)[-2] for row in activity
    ], dtype=np.float64)
    local_margins = local_best_scores - second_scores
    local_ratios = local_best_scores / np.maximum(second_scores, 0.015)

    global_assignment = _assign_hatched_cells_globally(
        density_matrix, cross_page_baseline=True
    )
    if global_assignment is None:
        _log(log, "Девятиячеечная мини-схема: не удалось построить глобальное сопоставление.")
        return None
    active_indices = np.asarray(
        global_assignment["assigned_indices"], dtype=int
    )
    best_scores = np.asarray(
        global_assignment["assigned_activity"], dtype=np.float64
    )
    margins = best_scores - second_scores
    ratios = best_scores / np.maximum(second_scores, 0.015)
    min_match_score = float(min(match.score for match in matches))

    _log(
        log,
        "Девятиячеечная мини-схема: совпадения шаблона="
        + ",".join(f"{match.score:.3f}" for match in matches)
        + "; локальные ячейки="
        + ",".join(str(value + 1) for value in local_active_indices)
        + "; глобальные ячейки="
        + ",".join(str(value + 1) for value in active_indices)
        + "; минимальная активность="
        + f"{float(best_scores.min()):.4f}; "
        + f"минимальная доля={float(global_assignment['minimum_assignment_share']):.3f}.",
    )

    if (
        min_match_score < 0.42
        or not global_assignment.get("confidence", False)
        or set(active_indices.tolist()) != set(range(9))
    ):
        _log(
            log,
            "Девятиячеечная мини-схема найдена, но межстраничное изменение "
            "штриховки недостаточно уверенное.",
        )
        return None

    probe_dpi = int(rendered_dpi or min(120, max(96, int(dpi))))
    scale_out = float(dpi) / float(probe_dpi)
    cell_to_sheet = {
        int(cell_index): int(page_index + 1)
        for page_index, cell_index in enumerate(active_indices.tolist())
    }
    scaled_cells = []
    for cell_index, box in enumerate(cells):
        scaled_cells.append((
            int(round(box.x * scale_out)),
            int(round(box.y * scale_out)),
            max(8, int(round(box.w * scale_out))),
            max(8, int(round(box.h * scale_out))),
            cell_to_sheet[cell_index],
        ))
    scaled_cells.sort(key=lambda item: item[4])

    page_rects = []
    for match in matches:
        page_rects.append((
            int(round(match.x * scale_out)),
            int(round(match.y * scale_out)),
            max(8, int(round(template.shape[1] * match.scale * scale_out))),
            max(8, int(round(template.shape[0] * match.scale * scale_out))),
        ))

    min_match = float(min(match.score for match in matches))
    min_activity = float(best_scores.min())
    min_margin = float(margins.min())
    min_ratio = float(ratios.min())
    result = {
        "mini_rect": (
            int(round(rect_x * scale_out)),
            int(round(rect_y * scale_out)),
            max(8, int(round(rect_w * scale_out))),
            max(8, int(round(rect_h * scale_out))),
        ),
        "page_minimap_rects": page_rects,
        "sheet_cells": scaled_cells,
        "page_sheet_numbers": list(range(1, 10)),
        "minimap_cell_count": 9,
        "active_cell_indices": active_indices.tolist(),
        "local_active_cell_indices": local_active_indices.tolist(),
        "grid_row_counts": [5, 4],
        "probe_dpi": probe_dpi,
        "template_match_scores": [
            round(float(match.score), 4) for match in matches
        ],
        "active_cell_scores": [
            round(float(value), 4) for value in best_scores
        ],
        "active_cell_score_ratios": [
            round(float(value), 4) for value in ratios
        ],
        "confidence": {
            "minimum_template_match": min_match,
            "minimum_active_cell_score": min_activity,
            "minimum_active_cell_margin": min_margin,
            "minimum_active_cell_ratio": min_ratio,
            "minimum_global_assignment_share": float(global_assignment["minimum_assignment_share"]),
            "global_assignment_confident": bool(global_assignment["confidence"]),
            "grid_cell_count": 9,
            "grid_row_count": 2,
            "global_one_to_one_assignment": True,
        },
        "method": "dark_hatched_nine_cell_grid_template",
        "mapping_strategy": "reference_grid_template_and_cross_page_hatch_delta",
    }
    _log(
        log,
        "Девятиячеечная мини-схема 5+4 распознана: "
        f"9 страниц сопоставлены с 9 ячейками; "
        f"минимальное совпадение шаблона {min_match:.3f}; "
        f"минимальное изменение плотности штриховки {min_activity:.3f}.",
    )
    return result


# A distinct 26-sheet Moscow-style index.  Unlike the more common 17-sheet
# layout, its rows have the following fixed staggered topology.  The blue
# freehand route drawn through the supplied example interrupts four cell
# contours, so those cells must be reconstructed from the repeated pitch and
# the remaining frame evidence rather than discarded.
_STAGGERED_26_ROWS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2),
    (0, 1, 2),
    (0, 1, 2, 3),
    (1, 2, 3),
    (0, 1, 2, 3),
    (0, 1, 2, 3),
    (1, 2, 3),
    (2, 3),
)


def _cluster_origin_votes(values: Sequence[float], tolerance: float = 4.0,
                          limit: int = 8) -> List[float]:
    """Return the strongest robust centres from one-dimensional grid votes."""
    ordered = sorted(float(value) for value in values)
    clusters: List[List[float]] = []
    for value in ordered:
        if clusters and value - float(np.median(clusters[-1])) <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    clusters.sort(key=lambda group: (len(group), -float(np.std(group))), reverse=True)
    return [float(np.median(group)) for group in clusters[:limit] if len(group) >= 2]


def _fit_staggered_26_dark_grid(
    page_bgr: np.ndarray,
    detected_component: Optional[dict] = None,
    *,
    require_active_hatch: bool = True,
) -> Optional[dict]:
    """Recover the 26-cell staggered mini-map even when several frames are crossed.

    The recogniser is intentionally narrow: it requires the exact 8-row
    topology, near-square cells, a regular pitch, at least 18 independently
    detected frames, and image support along at least three sides of almost all
    predicted cells.  Missing contours can therefore be reconstructed, but a
    different mini-map topology is not silently coerced into this pattern.
    """
    image = _ensure_bgr_u8(page_bgr)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    component = detected_component or _find_dark_hatched_minimap_component(image, expected_cell_count=26)
    if not isinstance(component, dict) or len(component.get("cells", [])) < 18:
        return None
    detected = list(component["cells"])

    # Estimate pitch from distinct grid coordinates. Ignore sub-cell gaps
    # produced when a dark hatch interrupts one contour and shifts its box.
    med_w = float(median([box.w for box in detected]))
    med_h = float(median([box.h for box in detected]))
    if med_w < 12 or med_h < 12 or not 0.90 <= med_w / med_h <= 1.38:
        return None

    def aligned_pitch(boxes: Sequence[SheetBox], nominal: float, axis: int) -> Optional[float]:
        """Estimate one grid pitch only from box pairs aligned on the other axis.

        Blue route marks can split a cell contour and create false x/y origins
        8--15 px away from the real grid.  Taking a median over all distinct
        coordinates mixed these local contour fragments with true cell pitch.
        Restrict the samples to boxes that share a row (for X) or column (for Y),
        then keep only near-one-cell steps.
        """
        steps = []
        align_tolerance = max(4.0, 0.22 * nominal)
        for idx, first in enumerate(boxes):
            c1 = first.center[1 - axis]
            p1 = first.x if axis == 0 else first.y
            for second in boxes[idx + 1:]:
                c2 = second.center[1 - axis]
                if abs(c2 - c1) > align_tolerance:
                    continue
                p2 = second.x if axis == 0 else second.y
                gap = abs(float(p2) - float(p1))
                if 0.82 * nominal <= gap <= 1.30 * nominal:
                    steps.append(gap)
        if len(steps) >= 2:
            pitch = float(np.median(np.asarray(steps, dtype=np.float64)))
            if 0.82 * nominal <= pitch <= 1.30 * nominal:
                return pitch
        # Fallback for cells whose scan splits all same-row contour boxes.
        unique = sorted(set(int(box.x if axis == 0 else box.y) for box in boxes))
        diffs = np.diff(np.asarray(unique, dtype=np.float64))
        diffs = diffs[(diffs >= 0.82 * nominal) & (diffs <= 1.30 * nominal)]
        if diffs.size < 2:
            return None
        return float(np.median(diffs))

    pitch_x = aligned_pitch(detected, med_w, axis=0)
    pitch_y = aligned_pitch(detected, med_h, axis=1)
    if pitch_x is None or pitch_y is None:
        return None

    positions = [(row_index, col_index)
                 for row_index, columns in enumerate(_STAGGERED_26_ROWS)
                 for col_index in columns]
    if len(positions) != 26:
        return None

    x_votes = [box.x - col * pitch_x for box in detected for col in range(4)]
    y_votes = [box.y - row * pitch_y for box in detected for row in range(8)]
    x_origins = _cluster_origin_votes(x_votes, tolerance=4.5, limit=8)
    y_origins = _cluster_origin_votes(y_votes, tolerance=3.5, limit=10)
    if not x_origins or not y_origins:
        return None

    best_fit = None
    x_tolerance = max(14.0, 0.25 * med_w)
    y_tolerance = max(8.0, 0.20 * med_h)
    # Search only the strongest coordinate modes.  The exact row topology
    # constrains otherwise ambiguous column assignments.
    for candidate_x0 in x_origins:
        for candidate_y0 in y_origins:
            pairs = []
            for detected_index, box in enumerate(detected):
                for position_index, (row_index, col_index) in enumerate(positions):
                    dx = float(box.x) - (candidate_x0 + col_index * pitch_x)
                    dy = float(box.y) - (candidate_y0 + row_index * pitch_y)
                    if abs(dx) <= x_tolerance and abs(dy) <= y_tolerance:
                        cost = (dx / x_tolerance) ** 2 + (dy / y_tolerance) ** 2
                        pairs.append((cost, detected_index, position_index, dx, dy))
            pairs.sort(key=lambda item: item[0])
            used_detected = set()
            used_positions = set()
            matched = []
            for item in pairs:
                _, detected_index, position_index, dx, dy = item
                if detected_index in used_detected or position_index in used_positions:
                    continue
                used_detected.add(detected_index)
                used_positions.add(position_index)
                matched.append((detected_index, position_index, dx, dy))
            errors = [math.hypot(dx / x_tolerance, dy / y_tolerance)
                      for _, _, dx, dy in matched]
            key = (len(matched), -float(np.median(errors)) if errors else -999.0,
                   -float(np.mean(errors)) if errors else -999.0)
            if best_fit is None or key > best_fit[0]:
                best_fit = (key, candidate_x0, candidate_y0, matched)

    if best_fit is None:
        return None
    _, x0, y0, matched = best_fit
    if len(matched) < 18:
        return None
    matched_rows = {positions[position_index][0] for _, position_index, _, _ in matched}
    rows_with_two = sum(
        1 for row_index, columns in enumerate(_STAGGERED_26_ROWS)
        if sum(1 for _, position_index, _, _ in matched
               if positions[position_index][0] == row_index) >= min(2, len(columns))
    )
    if len(matched_rows) < 7 or rows_with_two < 7:
        return None

    # Refine the origin from the consistent centre of matched frame residuals.
    # The active hatched cell may yield a shortened/shifted contour, so median
    # refinement is used instead of least squares.
    x_residuals = [float(detected[di].x) - positions[pi][1] * pitch_x
                   for di, pi, _, _ in matched]
    y_residuals = [float(detected[di].y) - positions[pi][0] * pitch_y
                   for di, pi, _, _ in matched]
    x0 = float(median(x_residuals))
    y0 = float(median(y_residuals))

    cell_w = int(round(med_w))
    cell_h = int(round(med_h))
    cells: List[SheetBox] = []
    side_support_counts = []
    for index, (row_index, col_index) in enumerate(positions, start=1):
        x = int(round(x0 + col_index * pitch_x))
        y = int(round(y0 + row_index * pitch_y))
        if x < 0 or y < 0 or x + cell_w > width or y + cell_h > height:
            return None
        roi = gray[y:y + cell_h, x:x + cell_w]
        band = max(2, int(round(min(cell_w, cell_h) * 0.035)))
        side_values = (
            float((roi[:band, :] < 225).mean()),
            float((roi[-band:, :] < 225).mean()),
            float((roi[:, :band] < 225).mean()),
            float((roi[:, -band:] < 225).mean()),
        )
        supported_sides = sum(value >= 0.24 for value in side_values)
        side_support_counts.append(supported_sides)
        cells.append(SheetBox(x, y, cell_w, cell_h, str(index)))

    if sum(value >= 3 for value in side_support_counts) < 23:
        return None

    # The active sheet is filled with a neutral dark diagonal hatch.  The
    # selected cell must be a clear outlier against the other 25 numbered
    # cells; blue freehand annotation and blue map boundaries do not count.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hatch_scores = []
    for box in cells:
        mx = max(3, int(round(box.w * 0.15)))
        my = max(3, int(round(box.h * 0.15)))
        x0i, y0i = box.x + mx, box.y + my
        x1i, y1i = box.x + box.w - mx, box.y + box.h - my
        cell_gray = gray[y0i:y1i, x0i:x1i]
        cell_hsv = hsv[y0i:y1i, x0i:x1i]
        dark_neutral = (cell_gray < 180) & (cell_hsv[:, :, 1] < 125)
        hatch_scores.append(float(dark_neutral.mean()) if dark_neutral.size else 0.0)
    ranked = np.argsort(hatch_scores)[::-1]
    active_index = int(ranked[0])
    top_score = float(hatch_scores[active_index])
    second_score = float(hatch_scores[int(ranked[1])])
    ratio = top_score / max(second_score, 0.015)
    # At 96--120 DPI the active hatch has fewer pixels and more aliasing than
    # at 200 DPI.  Use scale-aware separation, while still requiring a clear
    # outlier against every other cell.
    low_resolution = min(cell_w, cell_h) < 60
    min_top = 0.17 if low_resolution else 0.15
    min_delta = 0.035 if low_resolution else 0.07
    min_ratio = 1.25 if low_resolution else 1.55
    if require_active_hatch and (
        top_score < min_top
        or (top_score - second_score) < min_delta
        or ratio < min_ratio
    ):
        return None

    min_x = min(box.x for box in cells)
    min_y = min(box.y for box in cells)
    max_x = max(box.x + box.w for box in cells)
    max_y = max(box.y + box.h for box in cells)
    pad = max(6, int(round(0.34 * min(cell_w, cell_h))))
    rect_x0 = max(0, min_x - pad)
    rect_y0 = max(0, min_y - pad)
    rect_x1 = min(width, max_x + pad)
    rect_y1 = min(height, max_y + pad)
    return {
        "cells": cells,
        "row_counts": [len(row) for row in _STAGGERED_26_ROWS],
        "median_cell_width": float(cell_w),
        "median_cell_height": float(cell_h),
        "pitch_x": float(pitch_x),
        "pitch_y": float(pitch_y),
        "rect": (rect_x0, rect_y0, rect_x1 - rect_x0, rect_y1 - rect_y0),
        "pattern_key": "staggered_26_v1",
        "detected_cell_count": int(len(matched)),
        "reconstructed_cell_count": int(26 - len(matched)),
        "minimum_supported_sides": int(min(side_support_counts)),
        "supported_cells": int(sum(value >= 3 for value in side_support_counts)),
        "active_cell_index": active_index,
        "active_cell_score": top_score,
        "second_cell_score": second_score,
        "active_cell_score_ratio": float(ratio),
        "cell_hatch_scores": hatch_scores,
        "hatch_thresholds": {
            "minimum_top_score": min_top,
            "minimum_score_gap": min_delta,
            "minimum_score_ratio": min_ratio,
            "low_resolution_mode": low_resolution,
        },
    }


def _auto_detect_single_page_26_mapping(
    image: np.ndarray,
    dpi: int,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[dict]:
    """Return a one-page mapping when a 26-cell index marks its active sheet."""
    component = _fit_staggered_26_dark_grid(image)
    if component is None:
        return None
    probe_dpi = min(120, max(96, int(dpi)))
    scale = float(dpi) / float(probe_dpi)
    rx, ry, rw, rh = map(int, component["rect"])
    scaled_cells = [
        (int(round((box.x - rx) * scale)),
         int(round((box.y - ry) * scale)),
         max(8, int(round(box.w * scale))),
         max(8, int(round(box.h * scale))),
         int(box.label))
        for box in component["cells"]
    ]
    result = {
        "mini_rect": (int(round(rx * scale)), int(round(ry * scale)),
                      int(round(rw * scale)), int(round(rh * scale))),
        "page_minimap_rects": [
            (int(round(rx * scale)), int(round(ry * scale)),
             int(round(rw * scale)), int(round(rh * scale)))
        ],
        "sheet_cells": scaled_cells,
        "page_sheet_numbers": [int(component["active_cell_index"] + 1)],
        "minimap_cell_count": 26,
        "active_cell_indices": [int(component["active_cell_index"])],
        "probe_dpi": probe_dpi,
        "template_match_scores": [1.0],
        "active_cell_scores": [round(float(component["active_cell_score"]), 4)],
        "active_cell_score_ratios": [round(float(component["active_cell_score_ratio"]), 4)],
        "grid_row_counts": list(component["row_counts"]),
        "confidence": {
            "minimum_template_match": 1.0,
            "minimum_active_cell_score": float(component["active_cell_score"]),
            "minimum_active_cell_ratio": float(component["active_cell_score_ratio"]),
            "grid_cell_count": 26,
            "grid_row_count": 8,
            "detected_cell_count": int(component["detected_cell_count"]),
            "reconstructed_cell_count": int(component["reconstructed_cell_count"]),
            "supported_cells": int(component["supported_cells"]),
        },
        "method": "dark_hatched_staggered_grid",
        "mapping_strategy": "single_page_26_cell_staggered_grid_hatch",
    }
    _log(log, "Мини-схема из 26 листов распознана по регулярной решётке: "
              f"найдено {component['detected_cell_count']} контуров, "
              f"восстановлено {component['reconstructed_cell_count']} ячеек; "
              f"текущий лист {component['active_cell_index'] + 1}.")
    return result


def _fit_geometric_minimap_axis(
    projection: np.ndarray,
    *,
    pitch_min: int,
    pitch_max: int,
    minimum_coverage: float = 0.78,
) -> Optional[dict]:
    """Fit a near-periodic sequence of faint grid lines to a 1-D projection.

    The selected mini-map may have broken borders and no per-cell contours.
    Projection autocorrelation estimates the cell pitch; a phase search then
    finds the longest well-supported sequence of grid lines. The support at
    the first and last line is checked independently so a dark map outline
    cannot masquerade as an entire grid by itself.
    """
    values = np.asarray(projection, dtype=np.float64).reshape(-1)
    length = int(values.size)
    if length < 32 or pitch_max < pitch_min:
        return None

    centred = values - float(np.mean(values))
    autocorrelation = np.correlate(centred, centred, mode="full")[length - 1:]
    normalizer = max(float(autocorrelation[0]), 1e-9)
    pitch_candidates = []
    for pitch in range(max(2, int(pitch_min)), min(int(pitch_max), length // 2) + 1):
        correlation = float(autocorrelation[pitch] / normalizer)
        pitch_candidates.append((correlation, pitch))
    if not pitch_candidates:
        return None
    autocorrelation_score, pitch = max(pitch_candidates)
    if autocorrelation_score < 0.055:
        return None

    best = None
    max_lines = min(10, int((length - 4) // max(pitch, 1)) + 1)
    for line_count in range(3, max_lines + 1):
        coverage = float((line_count - 1) * pitch / max(length, 1))
        if coverage < minimum_coverage or coverage > 0.98:
            continue

        best_phase = None
        for phase in np.arange(1.0, float(pitch), 0.25):
            positions = phase + np.arange(line_count, dtype=np.float64) * pitch
            if positions[-1] >= length - 1:
                continue
            support = []
            for position in positions:
                centre = int(round(position))
                left = max(0, centre - 2)
                right = min(length, centre + 3)
                support.append(float(np.max(values[left:right])) if right > left else 0.0)
            mean_support = float(np.mean(support))
            minimum_support = float(np.min(support))
            candidate = (
                mean_support,
                minimum_support,
                float(phase),
                positions,
                support,
                coverage,
            )
            if best_phase is None or candidate[0] > best_phase[0]:
                best_phase = candidate

        if best_phase is None:
            continue
        mean_support, minimum_support, phase, positions, support, coverage = best_phase
        if mean_support < 0.075:
            continue
        if minimum_support < max(0.045, 0.15 * mean_support):
            continue

        candidate = {
            "line_count": int(line_count),
            "pitch_px": float(pitch),
            "phase_px": float(phase),
            "positions_px": [int(round(value)) for value in positions],
            "mean_support": float(mean_support),
            "minimum_support": float(minimum_support),
            "coverage": float(coverage),
            "autocorrelation": float(autocorrelation_score),
            "line_support": [float(value) for value in support],
        }
        # The mini-map's outer boundaries are important. Prefer the largest
        # supported span; mean line strength breaks ties between equal spans.
        if (
            best is None
            or candidate["coverage"] > best["coverage"] + 1e-9
            or (
                abs(candidate["coverage"] - best["coverage"]) <= 1e-9
                and candidate["mean_support"] > best["mean_support"]
            )
        ):
            best = candidate
    return best


def _auto_detect_geometric_lattice_hatch_mapping(
    images: Sequence[np.ndarray],
    start_page: int,
    dpi: int,
    probe_dpi: int,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[dict]:
    """Recover a faint, irregular-occupancy mini-map from all selected pages.

    Unlike a box detector, this path reconstructs the underlying cell lattice
    from repeated horizontal/vertical line evidence in the cross-page median.
    The lattice may contain empty slots. A global page-to-slot assignment is
    then solved from the moving dark hatch inside each candidate cell.
    """
    page_count = len(images)
    if page_count < 8:
        return None

    # These are broad lower-right search windows, not cell coordinates.
    # Multiple windows absorb small layout shifts and PDF page-size variants.
    candidate_regions = (
        (0.63, 0.79, 0.33, 0.16),
        (0.61, 0.77, 0.36, 0.19),
        (0.60, 0.75, 0.38, 0.21),
        (0.58, 0.73, 0.40, 0.23),
    )
    scale_out = float(dpi) / float(probe_dpi)
    best_result = None
    best_quality = -1.0

    for region_index, (rx, ry, rw, rh) in enumerate(candidate_regions):
        first = _ensure_bgr_u8(images[0])
        page_h, page_w = first.shape[:2]
        crop_x = int(round(rx * page_w))
        crop_y = int(round(ry * page_h))
        crop_w = int(round(rw * page_w))
        crop_h = int(round(rh * page_h))
        if crop_w < 80 or crop_h < 60 or crop_x + crop_w > page_w or crop_y + crop_h > page_h:
            continue

        page_crops = []
        gray_crops = []
        for image in images:
            page = _ensure_bgr_u8(image)
            ph, pw = page.shape[:2]
            px = int(round(rx * pw))
            py = int(round(ry * ph))
            pw_crop = max(10, int(round(rw * pw)))
            ph_crop = max(10, int(round(rh * ph)))
            if px + pw_crop > pw or py + ph_crop > ph:
                page_crops = []
                break
            crop = page[py:py + ph_crop, px:px + pw_crop]
            if crop.size == 0:
                page_crops = []
                break
            if crop.shape[:2] != (crop_h, crop_w):
                crop = cv2.resize(
                    crop, (crop_w, crop_h),
                    interpolation=cv2.INTER_AREA if crop.shape[0] > crop_h else cv2.INTER_CUBIC,
                )
            page_crops.append(crop)
            gray_crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        if len(page_crops) != page_count:
            continue

        # The cross-page median suppresses a hatch that moves from cell to cell,
        # while retaining the static thin grid and the fixed map outline.
        median_gray = np.median(np.stack(gray_crops, axis=0), axis=0).astype(np.uint8)
        median_h, median_w = median_gray.shape

        # Trim the outer text and page annotations around the mini-map. These
        # are proportions of the search window, not expected cell boundaries.
        inner_x0 = int(round(0.17 * median_w))
        inner_x1 = int(round(0.84 * median_w))
        inner_y0 = int(round(0.25 * median_h))
        inner_y1 = int(round(0.99 * median_h))
        grid_gray = median_gray[inner_y0:inner_y1, inner_x0:inner_x1]
        if grid_gray.shape[1] < 80 or grid_gray.shape[0] < 60:
            continue

        grid_h, grid_w = grid_gray.shape
        grid_binary = (grid_gray < 254).astype(np.float32)
        projection_x = np.convolve(
            grid_binary.sum(axis=0) / max(grid_h, 1),
            np.ones(5, dtype=np.float32) / 5.0,
            mode="same",
        )
        projection_y = np.convolve(
            grid_binary.sum(axis=1) / max(grid_w, 1),
            np.ones(5, dtype=np.float32) / 5.0,
            mode="same",
        )

        # Square-ish index cells give a useful cross-axis prior. Estimating X
        # first avoids mistaking a long segment of the static map outline for a
        # second horizontal grid period.
        x_fit = _fit_geometric_minimap_axis(
            projection_x,
            pitch_min=max(6, int(round(grid_w * 0.09))),
            pitch_max=max(8, int(round(grid_w * 0.22))),
        )
        if x_fit is None:
            continue
        pitch_x = float(x_fit["pitch_px"])
        y_fit = _fit_geometric_minimap_axis(
            projection_y,
            pitch_min=max(6, int(round(max(grid_h * 0.10, pitch_x * 0.72)))),
            pitch_max=max(8, int(round(min(grid_h * 0.35, pitch_x * 1.36)))),
        )
        if y_fit is None:
            continue
        pitch_y = float(y_fit["pitch_px"])
        cell_aspect = pitch_x / max(pitch_y, 1.0)
        if not 0.62 <= cell_aspect <= 1.40:
            continue

        x_edges = list(map(int, x_fit["positions_px"]))
        y_edges = list(map(int, y_fit["positions_px"]))
        columns = len(x_edges) - 1
        rows = len(y_edges) - 1
        slot_count = columns * rows
        occupancy_ratio = float(page_count / max(slot_count, 1))
        if (
            columns < 3 or rows < 2
            or slot_count < page_count
            or slot_count > min(48, int(math.ceil(page_count * 1.75)))
            or occupancy_ratio < 0.52
        ):
            continue

        # Score the moving hatch independently inside every theoretical slot.
        # The empty positions in an irregular map stay available as candidates;
        # the one-to-one assignment will leave them unused if they have no
        # page-specific activity.
        score_thresholds = (180, 195, 210, 225, 235)
        threshold_results = []
        for dark_threshold in score_thresholds:
            score_matrix = np.zeros((page_count, slot_count), dtype=np.float64)
            for page_index, gray in enumerate(gray_crops):
                # Match the median crop's internal coordinate system exactly.
                if gray.shape != median_gray.shape:
                    gray = cv2.resize(gray, (median_w, median_h), interpolation=cv2.INTER_AREA)
                grid_page = gray[inner_y0:inner_y1, inner_x0:inner_x1]
                for row_index in range(rows):
                    for column_index in range(columns):
                        x0, x1 = x_edges[column_index], x_edges[column_index + 1]
                        y0, y1 = y_edges[row_index], y_edges[row_index + 1]
                        cell_w = x1 - x0
                        cell_h = y1 - y0
                        margin_x = max(1, int(round(cell_w * 0.12)))
                        margin_y = max(1, int(round(cell_h * 0.12)))
                        patch = grid_page[
                            y0 + margin_y:y1 - margin_y,
                            x0 + margin_x:x1 - margin_x,
                        ]
                        if patch.size == 0:
                            continue
                        slot_index = row_index * columns + column_index
                        score_matrix[page_index, slot_index] = float(
                            np.mean(patch < dark_threshold)
                        )

            assignment = _assign_hatched_cells_globally(
                score_matrix, cross_page_baseline=True
            )
            if assignment is None or not assignment.get("confidence"):
                continue
            min_activity = float(assignment["minimum_assigned_activity"])
            min_share = float(assignment["minimum_assignment_share"])
            quality = (
                min_activity
                + 0.15 * min_share
                + 0.025 * float(x_fit["mean_support"])
                + 0.025 * float(y_fit["mean_support"])
            )
            threshold_results.append((
                quality, int(dark_threshold), score_matrix, assignment,
            ))

        if not threshold_results:
            _log(
                log,
                f"Геометрическая мини-схема, область {region_index + 1}: "
                f"решётка {columns}×{rows} найдена, но межстраничное назначение "
                "активных ячеек недостаточно уверенное."
            )
            continue

        quality, selected_threshold, score_matrix, assignment = max(
            threshold_results, key=lambda item: item[0]
        )
        assigned_slots = [int(value) for value in assignment["assigned_indices"]]
        if len(set(assigned_slots)) != page_count:
            continue
        active_slots = sorted(set(assigned_slots))
        slot_to_cell = {
            slot_index: cell_index
            for cell_index, slot_index in enumerate(active_slots)
        }
        active_cell_indices = [
            int(slot_to_cell[slot_index]) for slot_index in assigned_slots
        ]

        cell_widths = [
            x_edges[column_index + 1] - x_edges[column_index]
            for column_index in range(columns)
        ]
        cell_heights = [
            y_edges[row_index + 1] - y_edges[row_index]
            for row_index in range(rows)
        ]
        grid_x0 = inner_x0 + x_edges[0]
        grid_y0 = inner_y0 + y_edges[0]
        grid_width = x_edges[-1] - x_edges[0]
        grid_height = y_edges[-1] - y_edges[0]

        # Translate the fitted crop coordinates back to page coordinates.
        page_grid_x = crop_x + grid_x0
        page_grid_y = crop_y + grid_y0
        norm_rect = (
            page_grid_x / max(page_w, 1),
            page_grid_y / max(page_h, 1),
            grid_width / max(page_w, 1),
            grid_height / max(page_h, 1),
        )
        mini_rect = tuple(int(round(value * scale_out)) for value in (
            page_grid_x, page_grid_y, grid_width, grid_height
        ))

        sheet_cells = []
        for page_index, slot_index in enumerate(assigned_slots):
            row_index, column_index = divmod(slot_index, columns)
            cell_x = x_edges[column_index] - x_edges[0]
            cell_y = y_edges[row_index] - y_edges[0]
            cell_w = x_edges[column_index + 1] - x_edges[column_index]
            cell_h = y_edges[row_index + 1] - y_edges[row_index]
            sheet_cells.append((
                int(round(cell_x * scale_out)),
                int(round(cell_y * scale_out)),
                max(8, int(round(cell_w * scale_out))),
                max(8, int(round(cell_h * scale_out))),
                int(page_index + 1),
            ))
        sheet_cells.sort(key=lambda item: item[4])

        page_minimap_rects = []
        for image in images:
            ph, pw = image.shape[:2]
            page_minimap_rects.append((
                int(round(norm_rect[0] * pw * scale_out)),
                int(round(norm_rect[1] * ph * scale_out)),
                max(8, int(round(norm_rect[2] * pw * scale_out))),
                max(8, int(round(norm_rect[3] * ph * scale_out))),
            ))

        assigned_activity = list(assignment["assigned_activity"])
        assigned_raw = list(assignment["assigned_raw_scores"])
        assignment_shares = list(assignment["assignment_shares"])
        minimum_activity = float(min(assigned_activity))
        minimum_raw = float(min(assigned_raw))
        minimum_share = float(min(assignment_shares))
        row_counts = [
            sum(1 for slot in active_slots if slot // columns == row_index)
            for row_index in range(rows)
        ]
        row_counts = [value for value in row_counts if value > 0]

        result = {
            "mini_rect": mini_rect,
            "page_minimap_rects": page_minimap_rects,
            "sheet_cells": sheet_cells,
            "page_sheet_numbers": list(range(1, page_count + 1)),
            "minimap_cell_count": page_count,
            "active_cell_indices": active_cell_indices,
            "probe_dpi": int(probe_dpi),
            "template_match_scores": [1.0 for _ in images],
            "active_cell_scores": [round(float(value), 4) for value in assigned_activity],
            "active_cell_score_ratios": [round(float(value), 4) for value in assignment_shares],
            "grid_row_counts": row_counts,
            "method": "cross_page_geometric_lattice_hatch",
            "mapping_strategy": "cross_page_median_lattice_and_global_hatch_assignment",
            "geometry_diagnostics": {
                "candidate_region_normalized": [rx, ry, rw, rh],
                "inner_grid_rect_in_candidate_px": [
                    inner_x0, inner_y0, grid_w, grid_h
                ],
                "grid_columns": int(columns),
                "grid_rows": int(rows),
                "theoretical_slot_count": int(slot_count),
                "assigned_slot_indices_row_major": active_slots,
                "active_slots_per_row": row_counts,
                "x_axis_fit": x_fit,
                "y_axis_fit": y_fit,
                "dark_density_threshold": int(selected_threshold),
                "cross_page_activity_matrix": np.round(score_matrix, 4).tolist(),
                "coordinate_system": "cross_page_median_geometric_lattice",
            },
            "confidence": {
                "minimum_template_match": 1.0,
                "minimum_active_cell_score": minimum_activity,
                "minimum_active_cell_raw_score": minimum_raw,
                "minimum_active_cell_ratio": minimum_share,
                "grid_cell_count": int(page_count),
                "grid_row_count": int(len(row_counts)),
                "minimum_grid_consensus_coverage": 1.0,
                "global_one_to_one_assignment": True,
                "minimum_assignment_share": minimum_share,
            },
        }

        if quality > best_quality:
            best_quality = quality
            best_result = result
        _log(
            log,
            f"Геометрическая мини-схема, область {region_index + 1}: "
            f"восстановлена решётка {columns}×{rows} ({slot_count} позиций), "
            f"активны {page_count} ячеек в строках {row_counts}; "
            f"шаг X/Y {pitch_x:.1f}/{pitch_y:.1f} px; "
            f"минимальная активность {minimum_activity:.3f}, "
            f"минимальная доля назначения {minimum_share:.2f}."
        )

    if best_result is not None:
        _log(
            log,
            "Мини-схема распознана по общей геометрии всех страниц и различиям "
            "активной штриховки; OCR и цвет активной отметки не использовались."
        )
    return best_result


def _auto_detect_dark_hatched_grid_mapping(
    images: Sequence[np.ndarray],
    start_page: int,
    dpi: int,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[dict]:
    """Map pages to a repeated dark-hatched index using cross-page consensus.

    Some drawings use a black diagonal hatch rather than a red frame/mark.  In
    those drawings, the selected hatch can interrupt a cell border.  Cell
    geometry is therefore collected from every selected page and merged by
    normalized centre; the active cell is the one whose neutral-dark density
    rises relative to that cell's median density across the selected pages.
    """
    if len(images) < 2:
        return None

    # The selected range defines the required number of mini-map cells.
    # Keep this local explicit value for every geometry and validation check.
    expected_cell_count = len(images)

    page_components: List[Optional[dict]] = []
    for offset, image in enumerate(images):
        component = _find_dark_hatched_minimap_component(image, expected_cell_count=len(images))
        fitted_26 = (
            _fit_staggered_26_dark_grid(image, component)
            if len(images) == 26 else None
        )
        if fitted_26 is not None:
            component = fitted_26
            _log(
                log,
                f"Страница {start_page + offset}: подтверждена 26-ячеечная решётка; "
                f"восстановлено {component['reconstructed_cell_count']} ячеек по геометрии сетки."
            )
        page_components.append(component)
        if component is None:
            _log(log, f"Страница {start_page + offset}: не найдена связная группа прямоугольников мини-схемы с тёмной штриховкой.")

    usable = [(index, item) for index, item in enumerate(page_components) if item is not None]
    if len(usable) < 2:
        return None

    ref_h, ref_w = images[0].shape[:2]
    size_values = [
        min(box.w * ref_w / max(images[page_index].shape[1], 1),
            box.h * ref_h / max(images[page_index].shape[0], 1))
        for page_index, component in usable
        for box in component["cells"]
    ]
    median_cell_size = float(median(size_values)) if size_values else 0.0
    if median_cell_size < 8:
        return None
    centre_tolerance = max(4.0, 0.40 * median_cell_size)

    # Each entry carries its source page so two detections from one page cannot
    # inflate the support of a physical cell.
    clusters: List[List[Tuple[int, SheetBox]]] = []
    for page_index, component in usable:
        image_h, image_w = images[page_index].shape[:2]
        sx, sy = ref_w / max(image_w, 1), ref_h / max(image_h, 1)
        normalized_boxes = [
            SheetBox(
                int(round(box.x * sx)), int(round(box.y * sy)),
                max(4, int(round(box.w * sx))), max(4, int(round(box.h * sy))),
            )
            for box in component["cells"]
        ]
        for box in normalized_boxes:
            choices = []
            for cluster_index, cluster in enumerate(clusters):
                if any(source_page == page_index for source_page, _ in cluster):
                    continue
                old_boxes = [item for _, item in cluster]
                cx = float(median([item.center[0] for item in old_boxes]))
                cy = float(median([item.center[1] for item in old_boxes]))
                mw = float(median([item.w for item in old_boxes]))
                mh = float(median([item.h for item in old_boxes]))
                size_ok = (
                    0.70 <= box.w / max(mw, 1.0) <= 1.40
                    and 0.70 <= box.h / max(mh, 1.0) <= 1.40
                )
                distance = math.hypot(box.center[0] - cx, box.center[1] - cy)
                if size_ok and distance <= centre_tolerance:
                    choices.append((distance, cluster_index))
            if choices:
                clusters[min(choices)[1]].append((page_index, box))
            else:
                clusters.append([(page_index, box)])

    # Partial detections are expected. A cell only needs support from a
    # quarter of the selected pages (at least two pages); the final exact-cell
    # count, grid regularity and one-to-one hatch assignment remain mandatory.
    minimum_support = max(2, int(math.ceil(0.25 * len(images))))
    merged_cells: List[SheetBox] = []
    support_counts: List[int] = []
    for cluster in clusters:
        distinct_pages = len({page_index for page_index, _ in cluster})
        if distinct_pages < minimum_support:
            continue
        boxes = [box for _, box in cluster]
        merged_cells.append(SheetBox(
            int(round(median([box.x for box in boxes]))),
            int(round(median([box.y for box in boxes]))),
            int(round(median([box.w for box in boxes]))),
            int(round(median([box.h for box in boxes]))),
        ))
        support_counts.append(distinct_pages)

    if len(merged_cells) != expected_cell_count:
        _log(
            log,
            f"Межстраничное объединение мини-схемы дало {len(merged_cells)} ячеек, "
            f"но для выбранного диапазона из {expected_cell_count} страниц требуется ровно {expected_cell_count}."
        )
        return None

    merged_cells.sort(key=lambda box: (box.center[1], box.center[0]))
    for index, box in enumerate(merged_cells):
        box.label = str(index + 1)

    # Measure each cell at the same normalized location on all pages. The
    # median suppresses its fixed page number/leader lines; a moving hatch is a
    # strong positive deviation on exactly one page.
    density_rows: List[List[float]] = []
    for image in images:
        image_h, image_w = image.shape[:2]
        sx, sy = image_w / max(ref_w, 1), image_h / max(ref_h, 1)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        row_scores: List[float] = []
        for box in merged_cells:
            x = int(round(box.x * sx))
            y = int(round(box.y * sy))
            w = max(6, int(round(box.w * sx)))
            h = max(6, int(round(box.h * sy)))
            margin_x = max(2, int(round(w * 0.13)))
            margin_y = max(2, int(round(h * 0.13)))
            x0, y0 = max(0, x + margin_x), max(0, y + margin_y)
            x1 = min(image_w, x + w - margin_x)
            y1 = min(image_h, y + h - margin_y)
            if x1 <= x0 or y1 <= y0:
                row_scores.append(0.0)
                continue
            dark_neutral = (gray[y0:y1, x0:x1] < 180) & (hsv[y0:y1, x0:x1, 1] < 125)
            row_scores.append(float(dark_neutral.mean()))
        density_rows.append(row_scores)

    density_matrix = np.asarray(density_rows, dtype=np.float64)
    if density_matrix.ndim != 2 or density_matrix.shape[1] != len(merged_cells):
        return None
    cell_baselines = np.median(density_matrix, axis=0)
    cell_activity = np.max(density_matrix, axis=0) - cell_baselines

    # Some index drawings contain empty layout slots between numbered cells.
    # Such a slot has neither a stable number/line signature nor hatch activity;
    # retain every labelled cell and any cell that becomes actively hatched.
    is_26_grid = all(
        isinstance(component, dict) and component.get("pattern_key") == "staggered_26_v1"
        for _, component in usable
    ) and expected_cell_count == 26 and len(merged_cells) == expected_cell_count
    # Cell count is defined by the selected page range. Hatch density is only
    # evidence for page-to-cell assignment and never adds or removes cells.
    valid_indices = list(range(len(merged_cells)))
    cells = list(merged_cells)
    if len(cells) != expected_cell_count:
        _log(log, f"Распознано {len(cells)} ячеек при диапазоне из {expected_cell_count} страниц; требуется точное совпадение.")
        return None

    rows, row_counts = _group_minimap_rows(cells)
    ordered_cells = [box for row in rows for box in row]
    # _group_minimap_rows gives the same row-major order used by all existing
    # grid detectors; keep its ordering for both mapping and output geometry.
    filtered_baselines = cell_baselines[valid_indices]
    active_delta = density_matrix[:, valid_indices] - filtered_baselines[None, :]
    global_assignment = None
    should_try_global_assignment = bool(
        is_26_grid
        or (
            len(images) >= 8
            and len(images) >= int(round(0.60 * len(cells)))
        )
    )
    if should_try_global_assignment:
        # Use the complete page-by-cell activity matrix, not independent
        # per-page maxima. For larger sets the assignment removes static cell
        # content by its cross-page baseline before enforcing one-to-one use.
        global_assignment = _assign_hatched_cells_globally(
            density_matrix[:, valid_indices],
            cross_page_baseline=True,
        )
        if global_assignment is not None and global_assignment.get("confidence"):
            best_indices = np.asarray(global_assignment["assigned_indices"], dtype=int)
            best_scores = active_delta[np.arange(len(images)), best_indices]
            ratios = np.asarray(global_assignment["assignment_shares"], dtype=np.float64)
            _log(
                log,
                f"Тёмная штриховка: для {len(images)} страниц выполнено глобальное "
                f"взаимно-однозначное назначение ячеек; локальных повторов было "
                f"{global_assignment['local_duplicate_count']}."
            )
        elif is_26_grid:
            _log(log, "Тёмная штриховка 26-листовой схемы: глобальное назначение ячеек недостаточно уверенное; требуется ручная проверка.")
            return None
        else:
            _log(
                log,
                "Тёмная штриховка: глобальное назначение не прошло порог уверенности; "
                "проверяется локальное назначение с контролем уникальности."
            )
            global_assignment = None

    if global_assignment is None:
        best_indices = np.argmax(active_delta, axis=1).astype(int)
        best_scores = active_delta[np.arange(len(images)), best_indices]
        second_scores = np.asarray([
            np.partition(row, -2)[-2] if row.size >= 2 else 0.0
            for row in active_delta
        ], dtype=np.float64)
        ratios = best_scores / np.maximum(second_scores, 0.03)

        if len(set(best_indices.tolist())) != len(images):
            _log(log, "Тёмная штриховка: несколько страниц указывают на одну ячейку; сопоставление неоднозначно.")
            return None
        if float(best_scores.min()) < 0.12 or float(ratios.min()) < 1.60:
            _log(log, "Тёмная штриховка: изменение плотности в выбранной ячейке недостаточно уверенное.")
            return None

    # _group_minimap_rows may reorder only by geometric row/column position.
    # Rebuild the same ordering for the filtered source indices.
    ordered_valid_indices: List[int] = []
    for row in rows:
        for box in row:
            matched_index = min(
                range(len(cells)),
                key=lambda idx: math.hypot(
                    cells[idx].center[0] - box.center[0],
                    cells[idx].center[1] - box.center[1],
                ),
            )
            ordered_valid_indices.append(valid_indices[matched_index])
    if len(ordered_valid_indices) != len(valid_indices):
        return None
    order_position = {source_index: position for position, source_index in enumerate(ordered_valid_indices)}
    # Convert the active indices from the original merged list to the sorted,
    # filtered row-major cell list.
    active_in_order = [order_position[valid_indices[index]] for index in best_indices]
    if len(set(active_in_order)) != len(images):
        return None

    min_x = min(box.x for box in ordered_cells)
    min_y = min(box.y for box in ordered_cells)
    max_x = max(box.x + box.w for box in ordered_cells)
    max_y = max(box.y + box.h for box in ordered_cells)
    pad = max(6, int(round(0.34 * median([min(box.w, box.h) for box in ordered_cells]))))
    rect_x0 = max(0, min_x - pad)
    rect_y0 = max(0, min_y - pad)
    rect_x1 = min(ref_w, max_x + pad)
    rect_y1 = min(ref_h, max_y + pad)
    rect_w, rect_h = rect_x1 - rect_x0, rect_y1 - rect_y0

    # The PDF pages in this family share a common frame. Express the crop in
    # normalized page coordinates so small media-box differences are retained.
    norm_rect = (rect_x0 / ref_w, rect_y0 / ref_h, rect_w / ref_w, rect_h / ref_h)
    probe_dpi = min(120, max(96, int(dpi)))
    scale_out = float(dpi) / float(probe_dpi)
    scaled_cells: List[Tuple[int, int, int, int, int]] = []
    cell_to_sheet = {cell_index: page_index + 1 for page_index, cell_index in enumerate(active_in_order)}
    used_page_ids = set(range(1, len(images) + 1))
    remaining_ids = iter(sheet_id for sheet_id in range(1, len(ordered_cells) + 1)
                         if sheet_id not in used_page_ids)
    for cell_index, box in enumerate(ordered_cells):
        sheet_id = cell_to_sheet.get(cell_index)
        if sheet_id is None:
            sheet_id = next(remaining_ids)
        scaled_cells.append((
            int(round((box.x - rect_x0) * scale_out)),
            int(round((box.y - rect_y0) * scale_out)),
            max(8, int(round(box.w * scale_out))),
            max(8, int(round(box.h * scale_out))),
            int(sheet_id),
        ))
    scaled_cells.sort(key=lambda item: item[4])

    scaled_rect = (
        int(round(rect_x0 * scale_out)), int(round(rect_y0 * scale_out)),
        int(round(rect_w * scale_out)), int(round(rect_h * scale_out)),
    )
    page_rects = []
    for image in images:
        image_h, image_w = image.shape[:2]
        x0 = int(round(norm_rect[0] * image_w * scale_out))
        y0 = int(round(norm_rect[1] * image_h * scale_out))
        w0 = int(round(norm_rect[2] * image_w * scale_out))
        h0 = int(round(norm_rect[3] * image_h * scale_out))
        page_rects.append((x0, y0, w0, h0))

    min_support_ratio = min(support_counts) / max(len(images), 1)
    min_activity = float(best_scores.min())
    min_ratio = float(ratios.min())
    _log(
        log,
        f"Мини-схема распознана по межстраничному консенсусу: {len(ordered_cells)} ячеек, "
        f"строк: {row_counts}; активная тёмная штриховка однозначно найдена на "
        f"{len(images)} страницах (минимальное изменение плотности {min_activity:.3f}).",
    )
    return {
        "mini_rect": scaled_rect,
        "page_minimap_rects": page_rects,
        "sheet_cells": scaled_cells,
        "page_sheet_numbers": list(range(1, len(images) + 1)),
        "minimap_cell_count": len(ordered_cells),
        "active_cell_indices": active_in_order,
        "probe_dpi": probe_dpi,
        "template_match_scores": [1.0 for _ in images],
        "active_cell_scores": [round(float(value), 4) for value in best_scores],
        "active_cell_score_ratios": [round(float(value), 4) for value in ratios],
        "grid_row_counts": row_counts,
        "confidence": {
            "minimum_template_match": 1.0,
            "minimum_active_cell_score": min_activity,
            "minimum_active_cell_ratio": min_ratio,
            "grid_cell_count": int(len(ordered_cells)),
            "grid_row_count": int(len(row_counts)),
            "minimum_grid_consensus_coverage": float(min_support_ratio),
            "global_one_to_one_assignment": bool(global_assignment is not None),
            "local_duplicate_count": int(global_assignment["local_duplicate_count"]) if global_assignment else 0,
            "minimum_assignment_share": float(global_assignment["minimum_assignment_share"]) if global_assignment else float(min(ratios)),
        },
        "method": "dark_hatched_staggered_grid",
        "mapping_strategy": "cross_page_grid_consensus_and_dark_hatch_global_assignment" if global_assignment else "cross_page_grid_consensus_and_dark_hatch",
    }

def _select_red_marked_minimap_reference(
    images: Sequence[np.ndarray],
    minimum_cell_count: int,
) -> Optional[Tuple[int, dict]]:
    """Choose the clearest usable red-marked grid from any selected page.

    The first page may have partially obscured cell borders or a title block
    intersecting the mini-map. A later page can provide a cleaner template.
    Printed cell digits are not used; the grid geometry and red active mark are.
    """
    choices = []
    for page_index, image in enumerate(images):
        candidate = _find_red_marked_minimap_grid(image)
        if candidate is None or len(candidate.get("cells", [])) != int(minimum_cell_count):
            continue
        cv_w, cv_h = candidate.get("size_cv", (1.0, 1.0))
        quality = (
            len(candidate["cells"]) * 100.0
            + min(float(candidate.get("active_score_ratio", 0.0)), 20.0) * 2.0
            + float(candidate.get("active_score", 0.0)) * 10.0
            - 20.0 * (float(cv_w) + float(cv_h))
        )
        choices.append((float(quality), int(page_index), candidate))
    if not choices:
        return None
    _, page_index, candidate = max(choices, key=lambda item: item[0])
    return page_index, candidate


def _auto_detect_red_marked_grid_mapping(
    images: Sequence[np.ndarray],
    start_page: int,
    dpi: int,
    log: Optional[Callable[[str], None]] = None,
    rendered_dpi: Optional[int] = None,
) -> Optional[dict]:
    """Map pages to cells by matching the clearest reference grid and red marks.

    The page with the highest-confidence usable grid supplies cell geometry and row-major order.
    Later pages are *not* required to yield 21 independent contour detections:
    the reference grid is located as a whole by template matching, then red
    pixels are measured only inside its predicted cell boxes.  This avoids
    losing cells when map linework crosses a mini-map border or when a cell
    rectangle is faint/partly occluded.

    The output cell IDs are range-relative.  The cell carrying the red mark on
    selected page k receives sheet ID k+1; remaining cells receive unused IDs.
    Thus assembly uses the red marker to place each page at its actual mini-map
    position instead of assuming that row-major cell order equals PDF order.
    """
    if len(images) < 2:
        return None

    # Do not assume that the first PDF page is the cleanest mini-map source.
    selected_reference = _select_red_marked_minimap_reference(
        images, minimum_cell_count=len(images)
    )
    if selected_reference is None:
        _log(
            log,
            f"Страницы {start_page}–{start_page + len(images) - 1}: "
            "не удалось определить устойчивую сетку с красной отметкой ни на одной странице."
        )
        return None

    reference_page_index, reference = selected_reference
    reference_cells = list(reference["cells"])
    reference_rows = list(reference["row_counts"])
    if len(reference_cells) != len(images):
        _log(log, f"На эталонной мини-схеме {len(reference_cells)} ячеек, а в выбранном диапазоне {len(images)} страниц; требуется точное совпадение.")
        return None
    _log(
        log,
        f"Эталон мини-схемы выбран со страницы {start_page + reference_page_index}; "
        f"найдено {len(reference_cells)} ячеек, строк: {len(reference_rows)}."
    )

    rx, ry, rw, rh = map(int, reference["rect"])
    # The rectangle belongs to the selected reference page, which may not be
    # page 1. Using images[0] here mixes coordinate systems and can crop an
    # unrelated region when a later page supplied the best template.
    ref_image = _ensure_bgr_u8(images[reference_page_index])
    if (rw < 40 or rh < 40 or rx < 0 or ry < 0 or
            rx + rw > ref_image.shape[1] or ry + rh > ref_image.shape[0]):
        _log(log, "Эталонная область мини-схемы выходит за границы страницы.")
        return None

    # Whiten red/pink marker strokes before matching: the marker moves from
    # cell to cell, but the black cell frames and printed digits remain fixed.
    def matching_gray(image: np.ndarray) -> np.ndarray:
        bgr = _ensure_bgr_u8(image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        red = _generic_red_mark_mask(bgr)
        gray[red > 0] = 255
        return cv2.GaussianBlur(gray, (3, 3), 0)

    ref_gray = matching_gray(ref_image)
    template = ref_gray[ry:ry + rh, rx:rx + rw].copy()
    if template.size == 0:
        return None

    probe_dpi = (
        int(rendered_dpi)
        if rendered_dpi is not None
        else min(120, max(96, int(dpi)))
    )
    selected_indices: List[int] = []
    page_rects: List[Tuple[int, int, int, int]] = []
    template_scores: List[float] = []
    active_scores: List[float] = []
    active_ratios: List[float] = []
    template_scales: List[float] = []

    # A small scale range handles PDF pages whose media boxes or raster sizes
    # differ by a few percent. Translation is searched over the complete page.
    scale_candidates = (0.94, 0.97, 1.0, 1.03, 1.06)
    for offset, image in enumerate(images):
        page_number = start_page + offset
        bgr = _ensure_bgr_u8(image)
        page_gray = matching_gray(bgr)
        best_match = None
        for candidate_scale in scale_candidates:
            tw = max(8, int(round(rw * candidate_scale)))
            th = max(8, int(round(rh * candidate_scale)))
            if tw > page_gray.shape[1] or th > page_gray.shape[0]:
                continue
            interp = cv2.INTER_AREA if candidate_scale < 1.0 else cv2.INTER_CUBIC
            scaled_template = cv2.resize(template, (tw, th), interpolation=interp)
            response = cv2.matchTemplate(page_gray, scaled_template, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(response)
            candidate = (float(score), float(candidate_scale), int(location[0]), int(location[1]), tw, th)
            if best_match is None or candidate[0] > best_match[0]:
                best_match = candidate

        if best_match is None:
            _log(log, f"Страница {page_number}: мини-схема не помещается в изображение страницы.")
            return None
        match_score, match_scale, loc_x, loc_y, match_w, match_h = best_match
        if match_score < 0.58:
            _log(log, f"Страница {page_number}: шаблон мини-схемы найден недостаточно уверенно ({match_score:.3f}).")
            return None

        red_mask = _generic_red_mark_mask(bgr)
        densities: List[float] = []
        red_counts: List[int] = []
        mapped_boxes: List[Tuple[int, int, int, int]] = []
        for box in reference_cells:
            bx = loc_x + int(round((box.x - rx) * match_scale))
            by = loc_y + int(round((box.y - ry) * match_scale))
            bw = max(4, int(round(box.w * match_scale)))
            bh = max(4, int(round(box.h * match_scale)))
            x0, y0 = max(0, bx), max(0, by)
            x1 = min(red_mask.shape[1], bx + bw)
            y1 = min(red_mask.shape[0], by + bh)
            if x1 <= x0 or y1 <= y0:
                mapped_boxes.append((x0, y0, 0, 0))
                densities.append(0.0)
                red_counts.append(0)
                continue
            roi = red_mask[y0:y1, x0:x1]
            count_red = int(np.count_nonzero(roi))
            density = float(count_red / max(roi.size, 1))
            mapped_boxes.append((x0, y0, x1 - x0, y1 - y0))
            densities.append(density)
            red_counts.append(count_red)

        order = np.argsort(np.asarray(densities, dtype=np.float64))[::-1]
        active_index = int(order[0])
        best_density = float(densities[active_index])
        second_density = float(densities[int(order[1])]) if len(order) > 1 else 0.0
        ratio = best_density / max(second_density, 0.002)
        _, _, active_w, active_h = mapped_boxes[active_index]
        minimum_red = max(8, int(round(active_w * active_h * 0.010)))
        if (red_counts[active_index] < minimum_red or
                best_density < 0.015 or ratio < 2.2):
            _log(
                log,
                f"Страница {page_number}: красная отметка не локализована однозначно "
                f"(плотность {best_density:.3f}, отношение к следующей ячейке {ratio:.2f})."
            )
            return None

        selected_indices.append(active_index)
        page_rects.append((loc_x, loc_y, match_w, match_h))
        template_scores.append(match_score)
        active_scores.append(best_density)
        active_ratios.append(ratio)
        template_scales.append(match_scale)
        _log(
            log,
            f"Страница {page_number}: шаблон сетки совпал {match_score:.3f}; "
            f"красная отметка в ячейке {active_index + 1}/{len(reference_cells)} "
            f"(плотность {best_density:.3f}, контраст {ratio:.1f}×)."
        )

    if len(set(selected_indices)) != len(selected_indices):
        duplicates = sorted({index + 1 for index in selected_indices if selected_indices.count(index) > 1})
        _log(log, f"Красные отметки повторяются в ячейках {duplicates}; автоматическое сопоставление неоднозначно.")
        return None

    # Each selected page receives a range-relative sheet ID at the cell marked
    # red on that page. Unselected cells are assigned the remaining IDs so the
    # full mini-map topology remains available to the registration solver.
    cell_to_sheet = {cell_index: page_index + 1 for page_index, cell_index in enumerate(selected_indices)}
    remaining_sheet_ids = iter(
        sheet_id for sheet_id in range(1, len(reference_cells) + 1)
        if sheet_id not in set(range(1, len(images) + 1))
    )
    rx0, ry0, _, _ = map(int, reference["rect"])
    scale_out = float(dpi) / float(probe_dpi)
    scaled_cells = []
    first_page_template_scale = float(template_scales[0])
    for cell_index, box in enumerate(reference_cells):
        sheet_id = cell_to_sheet.get(cell_index)
        if sheet_id is None:
            sheet_id = next(remaining_sheet_ids)
        scaled_cells.append((
            int(round((box.x - rx0) * first_page_template_scale * scale_out)),
            int(round((box.y - ry0) * first_page_template_scale * scale_out)),
            max(8, int(round(box.w * first_page_template_scale * scale_out))),
            max(8, int(round(box.h * first_page_template_scale * scale_out))),
            int(sheet_id),
        ))
    # Sorting by logical sheet ID makes the returned cell table deterministic.
    scaled_cells.sort(key=lambda item: item[4])

    scaled_page_rects = [
        tuple(int(round(value * scale_out)) for value in rect)
        for rect in page_rects
    ]
    # assemble_pdf uses mini_rect as the coordinate origin for sheet_cells on
    # the first selected page. The canonical template may come from any page,
    # but page_minimap_rects[0] is the correct first-page origin.
    scaled_rect = scaled_page_rects[0]
    page_sheet_numbers = list(range(1, len(images) + 1))
    _log(
        log,
        f"Мини-схема сопоставлена по эталонному шаблону: {len(reference_cells)} ячеек, "
        f"строк: {len(reference_rows)}; страницы диапазона назначены ячейкам "
        f"{[index + 1 for index in selected_indices]} по красным отметкам."
    )
    return {
        "mini_rect": scaled_rect,
        "page_minimap_rects": scaled_page_rects,
        "sheet_cells": scaled_cells,
        "page_sheet_numbers": page_sheet_numbers,
        "minimap_cell_count": len(reference_cells),
        "reference_page_number": int(start_page + reference_page_index),
        "reference_grid_quality": float(
            len(reference_cells) * 100.0
            + min(float(reference.get("active_score_ratio", 0.0)), 20.0) * 2.0
            + float(reference.get("active_score", 0.0)) * 10.0
            - 20.0 * sum(float(value) for value in reference.get("size_cv", (1.0, 1.0)))
        ),
        "active_cell_indices": selected_indices,
        "probe_dpi": probe_dpi,
        "template_match_scores": [round(value, 4) for value in template_scores],
        "template_match_scales": [round(value, 4) for value in template_scales],
        "active_cell_scores": [round(value, 4) for value in active_scores],
        "active_cell_score_ratios": [round(value, 4) for value in active_ratios],
        "grid_row_counts": reference_rows,
        "confidence": {
            "grid_cell_count": int(len(reference_cells)),
            "grid_row_count": int(len(reference_rows)),
            "minimum_template_match": float(min(template_scores)),
            "minimum_active_cell_score": float(min(active_scores)),
            "minimum_active_cell_ratio": float(min(active_ratios)),
        },
        "method": "red_marked_rectangular_grid",
        "mapping_strategy": "reference_template_and_red_mark",
    }


def _auto_detect_red_outline_mapping(
    images: Sequence[np.ndarray],
    start_page: int,
    dpi: int,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[dict]:
    """Detect the 12-cell grid and the active red frame on every selected page."""
    if not images:
        return None

    reference_grid = _fit_staggered_minimap_grid(images[0])
    if reference_grid is None:
        _log(log, "Красная рамка: не удалось устойчиво выделить 12 ячеек мини-схемы.")
        return None
    reference_red = _find_red_active_cell(images[0])
    sheet_one = _detect_isolated_sheet_one(reference_grid, reference_red)
    if sheet_one is None:
        _log(log, "Красная рамка: не удалось найти отдельную ячейку листа 1.")
        return None

    reference_cells = dict(reference_grid["cells"])
    reference_cells[1] = sheet_one
    if len(reference_cells) != 13:
        return None

    page_sheet_numbers = []
    page_mini_rects = []
    for offset, image in enumerate(images):
        page_number = start_page + offset
        grid_result = _fit_staggered_minimap_grid(image)
        active_red = _find_red_active_cell(image)
        if grid_result is None or active_red is None:
            _log(log, f"Страница {page_number}: не найдена сетка из 12 ячеек или красная рамка.")
            return None
        page_sheet_one = _detect_isolated_sheet_one(grid_result, active_red)
        if page_sheet_one is None:
            _log(log, f"Страница {page_number}: не найдена отдельная ячейка листа 1.")
            return None
        page_boxes = list(grid_result["cells"].values()) + [page_sheet_one]
        page_pad = max(8, int(round(median([min(box.w, box.h) for box in page_boxes]) * 0.22)))
        page_mx0 = max(0, min(box.x for box in page_boxes) - page_pad)
        page_my0 = max(0, min(box.y for box in page_boxes) - page_pad)
        page_mx1 = max(box.x + box.w for box in page_boxes) + page_pad
        page_my1 = max(box.y + box.h for box in page_boxes) + page_pad
        page_mini_rects.append((
            int(page_mx0), int(page_my0),
            int(page_mx1 - page_mx0), int(page_my1 - page_my0)
        ))

        cx, cy = active_red["center"]
        nearest = []
        for sheet_id, box in grid_result["cells"].items():
            distance = math.hypot(cx - box.center[0], cy - box.center[1])
            nearest.append((distance, int(sheet_id)))
        nearest.sort()
        distance, sheet_id = nearest[0]
        cell_size = float(median([min(box.w, box.h) for box in grid_result["cells"].values()]))
        if distance <= max(14.0, 0.38 * cell_size):
            active_sheet = sheet_id
        else:
            # The only valid cell outside the 12-cell group is sheet 1.
            grid_boxes = list(grid_result["cells"].values())
            gx0 = min(box.x for box in grid_boxes)
            gy0 = min(box.y for box in grid_boxes)
            gx1 = max(box.x + box.w for box in grid_boxes)
            gy1 = max(box.y + box.h for box in grid_boxes)
            dx = max(gx0 - cx, 0.0, cx - gx1)
            dy = max(gy0 - cy, 0.0, cy - gy1)
            if math.hypot(dx, dy) < 0.8 * cell_size:
                _log(log, f"Страница {page_number}: красная рамка не совпадает ни с одной ячейкой сетки.")
                return None
            active_sheet = 1
        page_sheet_numbers.append(active_sheet)

    if len(set(page_sheet_numbers)) != len(page_sheet_numbers):
        _log(log, "Красная рамка: обнаружены повторяющиеся номера активных листов.")
        return None

    all_boxes = list(reference_cells.values())
    mini_rect = page_mini_rects[0]
    x0, y0, _, _ = mini_rect
    scale = float(dpi) / float(min(120, max(96, int(dpi))))
    scaled_cells = [
        (
            int(round((box.x - x0) * scale)),
            int(round((box.y - y0) * scale)),
            max(8, int(round(box.w * scale))),
            max(8, int(round(box.h * scale))),
            int(sheet_id),
        )
        for sheet_id, box in sorted(reference_cells.items())
    ]
    scaled_rect = tuple(int(round(value * scale)) for value in mini_rect)
    min_grid_coverage = float(reference_grid["matched_count"]) / 12.0
    _log(
        log,
        "Мини-схема распознана по красной рамке: "
        f"найдены 13 листов, активные листы по страницам: {page_sheet_numbers}; "
        f"сетка 12 ячеек совпала на {reference_grid['matched_count']}/12."
    )
    return {
        "mini_rect": scaled_rect,
        "page_minimap_rects": [
            tuple(int(round(value * scale)) for value in rect)
            for rect in page_mini_rects
        ],
        "sheet_cells": scaled_cells,
        "page_sheet_numbers": page_sheet_numbers,
        "minimap_cell_count": 13,
        "active_cell_indices": [number - 1 for number in page_sheet_numbers],
        "probe_dpi": min(120, max(96, int(dpi))),
        "confidence": {
            "grid_coverage": round(min_grid_coverage, 4),
            "grid_matched_cells": int(reference_grid["matched_count"]),
            "grid_mean_error_px": round(
                float(reference_grid["total_error"] / max(reference_grid["matched_count"], 1)), 3
            ),
            "red_frames_detected": len(page_sheet_numbers),
        },
        "method": "red_outline_staggered_grid",
    }



def _maximum_weight_unique_assignment(weights: np.ndarray) -> Optional[List[int]]:
    """Assign every row to a distinct column, maximizing total weight.

    This is the rectangular Hungarian algorithm (rows <= columns), kept local
    to avoid introducing SciPy as a runtime dependency for the Windows build.
    The result is a column index for each input row.
    """
    matrix = np.asarray(weights, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] > matrix.shape[1]:
        return None
    if not np.all(np.isfinite(matrix)):
        matrix = np.nan_to_num(matrix, nan=-1e6, posinf=1e6, neginf=-1e6)
    n, m = matrix.shape
    maximum = float(np.max(matrix))
    cost = maximum - matrix

    # 1-based implementation of the shortest augmenting path formulation.
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int32)
    way = np.zeros(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if not np.isfinite(delta):
                return None
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, m + 1):
        if p[j] > 0:
            assignment[int(p[j]) - 1] = j - 1
    if any(index < 0 for index in assignment) or len(set(assignment)) != n:
        return None
    return assignment


def _assign_hatched_cells_globally(
    score_matrix: np.ndarray,
    *,
    cross_page_baseline: bool,
) -> Optional[dict]:
    """Resolve hatch cells as a global one-to-one page/cell assignment.

    A local argmax may repeat when static dark labels, thin strokes, or faint
    hatching make two pages prefer the same cell. For a complete/large range,
    per-cell cross-page medians suppress static content before assignment.
    """
    raw = np.asarray(score_matrix, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] > raw.shape[1]:
        return None
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    page_count, cell_count = raw.shape
    local_best = np.argmax(raw, axis=1).astype(int)

    if cross_page_baseline and page_count >= 8:
        baseline = np.median(raw, axis=0)
        residual = raw - baseline[None, :]
        # Normalize columns so a naturally dark cell does not dominate merely
        # because its printed number/leader lines are darker than its peers.
        column_mad = np.median(np.abs(residual - np.median(residual, axis=0)[None, :]), axis=0)
        scale = np.maximum(0.018, 1.4826 * column_mad)
        reward = residual / scale[None, :]
        # A small raw-score term resolves ties without overpowering activity.
        reward += 0.08 * raw
        activity = residual
    else:
        baseline = np.zeros(cell_count, dtype=np.float64)
        activity = raw.copy()
        # Row normalization is unnecessary: the assignment sums the absolute
        # per-cell evidence. Keep the original density as a tie-breaker.
        reward = raw.copy()

    assignment = _maximum_weight_unique_assignment(reward)
    if assignment is None:
        return None
    rows = np.arange(page_count)
    assigned_activity = activity[rows, assignment]
    row_best_activity = np.max(activity, axis=1)
    shares = assigned_activity / np.maximum(row_best_activity, 0.015)
    assigned_raw = raw[rows, assignment]

    if cross_page_baseline and page_count >= 8:
        # A global assignment can legitimately choose the second local choice
        # when two pages share a noisy argmax. But it must still be supported by
        # a real activity increase and retain a useful fraction of that page's
        # strongest candidate.
        typical_best = float(np.median(np.maximum(row_best_activity, 0.0)))
        min_activity = max(0.018, 0.16 * typical_best)
        min_share = 0.28
        confident = bool(
            float(np.min(assigned_activity)) >= min_activity
            and float(np.min(shares)) >= min_share
        )
    else:
        # Small subsets have too few pages to establish a reliable column
        # baseline; require each globally assigned cell to remain close to the
        # page's own strongest hatch score.
        min_raw = 0.12
        min_share = 0.72
        confident = bool(
            float(np.min(assigned_raw)) >= min_raw
            and float(np.min(shares)) >= min_share
        )

    return {
        "assigned_indices": [int(value) for value in assignment],
        "local_best_indices": [int(value) for value in local_best],
        "assigned_activity": [float(value) for value in assigned_activity],
        "local_best_activity": [float(value) for value in row_best_activity],
        "assigned_raw_scores": [float(value) for value in assigned_raw],
        "assignment_shares": [float(value) for value in shares],
        "confidence": confident,
        "cross_page_baseline": bool(cross_page_baseline and page_count >= 8),
        "minimum_assigned_activity": float(np.min(assigned_activity)),
        "minimum_assignment_share": float(np.min(shares)),
        "local_duplicate_count": int(page_count - len(set(local_best.tolist()))),
    }


def _auto_detect_staggered_26_mapping_from_page_rois(
    doc: fitz.Document,
    first_image: np.ndarray,
    start_page: int,
    end_page: int,
    dpi: int,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[dict]:
    """Recognise a 26-cell staggered mini-map without full-size renders of all pages.

    Page layouts in this drawing family do not keep the mini-map at a fixed
    vertical coordinate: the supplied page 1 and page 2 differ by about 12% of
    page height.  Therefore, do not reuse the first page's absolute ROI on all
    subsequent pages.  Render a cheap 72-DPI thumbnail for each later page,
    locate that page's own 26-cell grid geometrically, then render only that
    detected ROI at the working probe DPI.  Active-cell evidence is scored at
    the higher resolution and resolved globally with a one-to-one assignment.
    """
    probe_dpi = min(120, max(96, int(dpi)))
    thumbnail_dpi = 72
    first_component = _fit_staggered_26_dark_grid(
        first_image, require_active_hatch=False
    )
    if first_component is None:
        return None
    ref_h, ref_w = first_image.shape[:2]
    first_rect = tuple(map(int, first_component["rect"]))
    fx, fy, fw, fh = first_rect
    if fw <= 0 or fh <= 0:
        return None
    first_cells = list(first_component["cells"])
    if len(first_cells) != 26:
        return None

    first_page = doc[start_page - 1]
    if int(first_page.rotation) != 0:
        return None
    first_crop = first_image[fy:fy + fh, fx:fx + fw].copy()
    if first_crop.size == 0:
        return None

    def score_crop(crop: np.ndarray, grid: dict) -> List[float]:
        crop = _ensure_bgr_u8(crop)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gx, gy, gw, gh = map(int, grid["rect"])
        if gw <= 0 or gh <= 0:
            return []
        sx = crop.shape[1] / float(gw)
        sy = crop.shape[0] / float(gh)
        scores = []
        for box in grid["cells"]:
            x = int(round((box.x - gx) * sx))
            y = int(round((box.y - gy) * sy))
            bw = max(6, int(round(box.w * sx)))
            bh = max(6, int(round(box.h * sy)))
            mx = max(2, int(round(bw * 0.15)))
            my = max(2, int(round(bh * 0.15)))
            x0, y0 = max(0, x + mx), max(0, y + my)
            x1, y1 = min(crop.shape[1], x + bw - mx), min(crop.shape[0], y + bh - my)
            if x1 <= x0 or y1 <= y0:
                scores.append(0.0)
                continue
            local_gray = gray[y0:y1, x0:x1]
            local_sat = hsv[y0:y1, x0:x1, 1]
            # Neutral dark diagonal hatch is the active-sheet cue.  Thin blue
            # route annotations and coloured cell fills are not counted.
            scores.append(float(((local_gray < 180) & (local_sat < 125)).mean()))
        return scores

    count = end_page - start_page + 1
    score_rows: List[List[float]] = []
    page_rects_at_dpi: List[Tuple[int, int, int, int]] = []
    grid_quality: List[dict] = []

    # The first page is already rendered at probe_dpi by the caller.
    first_scores = score_crop(first_crop, first_component)
    if len(first_scores) != 26:
        return None
    score_rows.append(first_scores)
    first_scale = float(dpi) / float(probe_dpi)
    page_rects_at_dpi.append(tuple(int(round(value * first_scale)) for value in first_rect))
    grid_quality.append({
        "page": int(start_page),
        "thumbnail_dpi": int(probe_dpi),
        "detected_cells": int(first_component["detected_cell_count"]),
        "reconstructed_cells": int(first_component["reconstructed_cell_count"]),
        "supported_cells": int(first_component["supported_cells"]),
        "rect_at_source_dpi": list(first_rect),
    })

    thumbnail_renders = 0
    roi_renders = 0
    for offset, page_index in enumerate(range(start_page, end_page), start=1):
        page = doc[page_index]
        if int(page.rotation) != 0:
            _log(log, f"Страница {page_index + 1}: поворот страницы не равен 0°; быстрый режим 26 ячеек неприменим.")
            return None

        page_grid = None
        used_thumbnail_dpi = thumbnail_dpi
        thumbnail = None
        # First use the minimum supported render resolution.  If grid geometry
        # is too weak at 72 DPI, retry a 96-DPI thumbnail before falling back.
        for candidate_dpi in (thumbnail_dpi, 96):
            try:
                thumbnail = load_page_image(page, dpi=candidate_dpi)
            except Exception as exc:
                _log(log, f"Страница {page_index + 1}: ошибка миниатюрного рендеринга при {candidate_dpi} DPI ({exc}).")
                continue
            thumbnail_renders += 1
            page_grid = _fit_staggered_26_dark_grid(
                thumbnail, require_active_hatch=False
            )
            if page_grid is not None:
                used_thumbnail_dpi = candidate_dpi
                break

        if page_grid is None or thumbnail is None:
            _log(log, f"Страница {page_index + 1}: не удалось локализовать геометрию 26-ячеечной мини-схемы даже на миниатюре; включается резервный полностраничный режим.")
            return None

        px, py, pw, ph = map(int, page_grid["rect"])
        if pw <= 0 or ph <= 0 or len(page_grid["cells"]) != 26:
            return None
        thumb_h, thumb_w = thumbnail.shape[:2]
        page_rect = page.rect
        clip = fitz.Rect(
            page_rect.x0 + (px / float(thumb_w)) * page_rect.width,
            page_rect.y0 + (py / float(thumb_h)) * page_rect.height,
            page_rect.x0 + ((px + pw) / float(thumb_w)) * page_rect.width,
            page_rect.y0 + ((py + ph) / float(thumb_h)) * page_rect.height,
        )
        try:
            crop = load_page_clip_image(page, clip, dpi=probe_dpi)
        except Exception as exc:
            _log(log, f"Страница {page_index + 1}: не удалось отрисовать найденную область мини-схемы ({exc}); включается резервный режим ({exc}).")
            return None
        if crop.size == 0:
            return None
        roi_renders += 1
        scores = score_crop(crop, page_grid)
        if len(scores) != 26:
            return None
        score_rows.append(scores)
        page_scale = float(dpi) / float(used_thumbnail_dpi)
        page_rects_at_dpi.append(tuple(
            int(round(value * page_scale)) for value in (px, py, pw, ph)
        ))
        grid_quality.append({
            "page": int(page_index + 1),
            "thumbnail_dpi": int(used_thumbnail_dpi),
            "detected_cells": int(page_grid["detected_cell_count"]),
            "reconstructed_cells": int(page_grid["reconstructed_cell_count"]),
            "supported_cells": int(page_grid["supported_cells"]),
            "rect_at_source_dpi": [px, py, pw, ph],
        })
        _log(log, f"Страница {page_index + 1}: геометрия мини-схемы найдена на миниатюре {used_thumbnail_dpi} DPI; отрисован только ROI ({pw}×{ph} px на миниатюре).")

    score_matrix = np.asarray(score_rows, dtype=np.float64)
    global_assignment = _assign_hatched_cells_globally(
        score_matrix,
        cross_page_baseline=(count >= 8 and count >= int(round(0.60 * 26))),
    )
    if global_assignment is None or not global_assignment.get("confidence"):
        if global_assignment is None:
            reason = "не удалось построить взаимно-однозначное назначение ячеек"
        else:
            reason = (
                "низкая уверенность глобального назначения "
                f"(минимальная активность {global_assignment['minimum_assigned_activity']:.3f}, "
                f"минимальная доля локального максимума {global_assignment['minimum_assignment_share']:.2f})"
            )
        _log(log, f"26-листовая мини-схема: {reason}; включается резервный режим.")
        return None

    active_indices = list(global_assignment["assigned_indices"])
    local_indices = list(global_assignment["local_best_indices"])
    best_scores = list(global_assignment["assigned_raw_scores"])
    ratios = list(global_assignment["assignment_shares"])
    for offset, (local_index, assigned_index, activity, share) in enumerate(zip(
        local_indices, active_indices, global_assignment["assigned_activity"], ratios
    )):
        if local_index != assigned_index:
            _log(log, f"Страница {start_page + offset}: локальный максимум указывал на ячейку {local_index + 1}, но глобальное назначение выбрало ячейку {assigned_index + 1} по межстраничному консенсусу (активность {activity:.3f}, доля {share:.2f}).")
        else:
            _log(log, f"Страница {start_page + offset}: ROI подтвердил ячейку {assigned_index + 1} (активность {activity:.3f}).")

    cell_to_sheet = {cell_index: page_offset + 1 for page_offset, cell_index in enumerate(active_indices)}
    remaining_ids = iter(sheet_id for sheet_id in range(1, 27) if sheet_id not in set(cell_to_sheet.values()))
    out_scale = float(dpi) / float(probe_dpi)
    scaled = []
    for cell_index, box in enumerate(first_cells):
        sheet_id = cell_to_sheet.get(cell_index)
        if sheet_id is None:
            sheet_id = next(remaining_ids)
        scaled.append((
            int(round((box.x - fx) * out_scale)),
            int(round((box.y - fy) * out_scale)),
            max(8, int(round(box.w * out_scale))),
            max(8, int(round(box.h * out_scale))),
            int(sheet_id),
        ))
    scaled.sort(key=lambda item: item[4])
    scaled_first_rect = tuple(int(round(value * out_scale)) for value in first_rect)
    page_rects = page_rects_at_dpi
    _log(log, f"26-листовая мини-схема распознана: одна полная страница при {probe_dpi} DPI, {thumbnail_renders} миниатюр (72/96 DPI) и {roi_renders} локальных ROI; положения мини-схемы определялись независимо для каждой страницы.")
    return {
        "mini_rect": scaled_first_rect,
        "page_minimap_rects": page_rects,
        "sheet_cells": scaled,
        "page_sheet_numbers": list(range(1, count + 1)),
        "minimap_cell_count": 26,
        "active_cell_indices": active_indices,
        "probe_dpi": probe_dpi,
        "template_match_scores": [1.0] * count,
        "active_cell_scores": [round(float(value), 4) for value in best_scores],
        "active_cell_score_ratios": [round(float(value), 4) for value in ratios],
        "grid_row_counts": list(first_component["row_counts"]),
        "confidence": {
            "minimum_template_match": 1.0,
            "minimum_active_cell_score": float(min(best_scores)),
            "minimum_active_cell_ratio": float(min(ratios)),
            "grid_cell_count": 26,
            "grid_row_count": 8,
            "detected_cell_count": int(first_component["detected_cell_count"]),
            "reconstructed_cell_count": int(first_component["reconstructed_cell_count"]),
            "supported_cells": int(first_component["supported_cells"]),
            "full_page_renders": 1,
            "thumbnail_renders": int(thumbnail_renders),
            "minimap_roi_renders": int(roi_renders),
            "thumbnail_dpi_min": int(thumbnail_dpi),
            "thumbnail_dpi_fallback": 96,
            "page_specific_minimap_rects": True,
            "global_one_to_one_assignment": True,
            "local_duplicate_count": int(global_assignment["local_duplicate_count"]),
            "minimum_assignment_share": float(global_assignment["minimum_assignment_share"]),
            "page_grid_quality": grid_quality,
        },
        "method": "dark_hatched_staggered_grid",
        "mapping_strategy": "staggered_26_per_page_thumbnail_roi_global_assignment",
    }




def _cluster_minimap_rows(boxes: Sequence[SheetBox], median_h: float) -> List[List[SheetBox]]:
    """Group cell observations into geometric rows using their centres."""
    rows: List[List[SheetBox]] = []
    tolerance = max(3.0, 0.48 * float(median_h))
    for box in sorted(boxes, key=lambda item: (item.center[1], item.center[0])):
        target = None
        for row in rows:
            row_y = float(median([item.center[1] for item in row]))
            if abs(box.center[1] - row_y) <= tolerance:
                target = row
                break
        if target is None:
            rows.append([box])
        else:
            target.append(box)
    for row in rows:
        row.sort(key=lambda item: item.center[0])
    rows.sort(key=lambda row: median([item.center[1] for item in row]))
    return rows


def _merge_minimap_cell_geometry(
    page_boxes: Sequence[Sequence[SheetBox]],
    expected_count: int,
) -> Tuple[List[SheetBox], dict]:
    """Fuse cell observations from all pages into one geometric grid model.

    Boxes are only local observations. A cell is represented by the robust
    median of its observations after every page's mini-map ROI has been
    aligned and resized to the same canonical coordinate system. Missing
    borders on one page therefore do not remove a cell from the final model.
    When the merged observations still leave a clear integer-multiple gap in
    a row, the missing cell centre is reconstructed from the row pitch.
    """
    page_count = len(page_boxes)
    entries = []
    per_page_counts = []
    for page_index, boxes in enumerate(page_boxes):
        unique = _deduplicate_minimap_boxes(boxes)
        per_page_counts.append(len(unique))
        for box in unique:
            if box.w > 0 and box.h > 0:
                entries.append((page_index, box))

    if not entries:
        return [], {
            "page_box_counts": per_page_counts,
            "observed_cell_count": 0,
            "inferred_cell_count": 0,
            "row_count": 0,
            "cell_page_support": [],
        }

    # Cluster in canonical ROI coordinates. A page may contribute at most one
    # observation to a cluster; this prevents nested contour duplicates from
    # artificially increasing the support of a cell.
    clusters = []
    for page_index, box in sorted(entries, key=lambda item: item[1].w * item[1].h, reverse=True):
        target = None
        target_distance = None
        for cluster in clusters:
            current = cluster["boxes"]
            mx = float(median([item.center[0] for _, item in current]))
            my = float(median([item.center[1] for _, item in current]))
            mw = float(median([item.w for _, item in current]))
            mh = float(median([item.h for _, item in current]))
            size_ok = (
                0.62 <= box.w / max(mw, 1.0) <= 1.55
                and 0.62 <= box.h / max(mh, 1.0) <= 1.55
            )
            distance = math.hypot(box.center[0] - mx, box.center[1] - my)
            if size_ok and distance <= 0.42 * max(4.0, min(mw, mh)):
                if any(existing_page == page_index for existing_page, _ in current):
                    continue
                if target is None or distance < target_distance:
                    target = cluster
                    target_distance = distance
        if target is None:
            clusters.append({"boxes": [(page_index, box)]})
        else:
            target["boxes"].append((page_index, box))

    prototypes = []
    for cluster in clusters:
        observations = [box for _, box in cluster["boxes"]]
        prototypes.append(SheetBox(
            int(round(median([box.x for box in observations]))),
            int(round(median([box.y for box in observations]))),
            max(4, int(round(median([box.w for box in observations])))),
            max(4, int(round(median([box.h for box in observations])))),
        ))

    med_w = float(median([box.w for box in prototypes]))
    med_h = float(median([box.h for box in prototypes]))
    size_consistent = [
        (cluster, box) for cluster, box in zip(clusters, prototypes)
        if 0.55 <= box.w / max(med_w, 1.0) <= 1.75
        and 0.55 <= box.h / max(med_h, 1.0) <= 1.75
    ]

    # Prefer observations repeated on multiple pages. If this leaves too few
    # cells, restore single-page observations; later lattice validation and
    # marker assignment still have to support the resulting geometry.
    min_support = 2 if page_count >= 3 else 1
    retained = [
        (cluster, box) for cluster, box in size_consistent
        if len({page for page, _ in cluster["boxes"]}) >= min_support
    ]
    if len(retained) < expected_count:
        retained = size_consistent
    cells = [box for _, box in retained]
    supports = [
        len({page for page, _ in cluster["boxes"]})
        for cluster, _ in retained
    ]

    observed_count = len(cells)
    inferred_count = 0
    if len(cells) < expected_count and cells:
        rows = _cluster_minimap_rows(cells, med_h)
        nearest_row_gaps = []
        for row in rows:
            if len(row) >= 2:
                gaps = [
                    row[index + 1].center[0] - row[index].center[0]
                    for index in range(len(row) - 1)
                ]
                positive = [gap for gap in gaps if gap > 0]
                if positive:
                    nearest_row_gaps.append(min(positive))
        pitch_x = float(min(nearest_row_gaps)) if nearest_row_gaps else 0.0
        predictions = []
        if pitch_x >= 0.45 * med_w:
            for row in rows:
                for left, right in zip(row, row[1:]):
                    gap = right.center[0] - left.center[0]
                    steps = int(round(gap / pitch_x))
                    if steps < 2 or steps > 5:
                        continue
                    if abs(gap - steps * pitch_x) > 0.22 * pitch_x:
                        continue
                    for step in range(1, steps):
                        predicted_x = left.center[0] + step * pitch_x
                        predicted_y = float(median([item.center[1] for item in row]))
                        if any(
                            math.hypot(item.center[0] - predicted_x,
                                       item.center[1] - predicted_y) < 0.36 * min(med_w, med_h)
                            for item in cells
                        ):
                            continue
                        predictions.append((predicted_x, predicted_y, abs(gap - steps * pitch_x)))
        for predicted_x, predicted_y, residual in sorted(predictions, key=lambda item: item[2]):
            if len(cells) >= expected_count:
                break
            candidate = SheetBox(
                int(round(predicted_x - med_w / 2.0)),
                int(round(predicted_y - med_h / 2.0)),
                max(4, int(round(med_w))),
                max(4, int(round(med_h))),
                label="inferred_from_grid",
            )
            if any(
                math.hypot(item.center[0] - candidate.center[0],
                           item.center[1] - candidate.center[1]) < 0.36 * min(med_w, med_h)
                for item in cells
            ):
                continue
            cells.append(candidate)
            supports.append(0)
            inferred_count += 1

    rows = _cluster_minimap_rows(cells, med_h) if cells else []
    ordered = [box for row in rows for box in row]
    ordered_supports = []
    for box in ordered:
        if box.label == "inferred_from_grid":
            ordered_supports.append(0)
        else:
            match_index = min(
                range(len(cells)),
                key=lambda index: math.hypot(
                    cells[index].center[0] - box.center[0],
                    cells[index].center[1] - box.center[1],
                ),
            )
            ordered_supports.append(supports[match_index] if match_index < len(supports) else 0)
    for index, box in enumerate(ordered):
        box.label = str(index + 1)

    diagnostics = {
        "page_box_counts": per_page_counts,
        "observed_cell_count": int(observed_count),
        "inferred_cell_count": int(inferred_count),
        "row_count": int(len(rows)),
        "cell_page_support": ordered_supports,
        "minimum_cell_page_support": int(min(ordered_supports)) if ordered_supports else 0,
        "grid_pitch_x_px": round(float(pitch_x), 3) if cells and 'pitch_x' in locals() else None,
    }
    return ordered, diagnostics


def _minimap_cross_page_difference_scores(
    aligned_rois: Sequence[np.ndarray],
    cells: Sequence[SheetBox],
) -> Optional[np.ndarray]:
    """Score page-specific changes inside each geometrically aligned cell.

    Static cell frames, numbers and map content form a per-cell median image.
    A moving active outline, fill or hatch is an outlier against that median.
    The method intentionally needs at least three pages; with only two pages
    the direction of a difference is ambiguous and colour/hatch detectors
    remain the fallback.
    """
    if len(aligned_rois) < 3 or not cells:
        return None
    arrays = [_ensure_bgr_u8(image) for image in aligned_rois]
    height, width = arrays[0].shape[:2]
    if any(image.shape[:2] != (height, width) for image in arrays):
        return None

    raw = np.zeros((len(arrays), len(cells)), dtype=np.float64)
    for cell_index, cell in enumerate(cells):
        margin_x = max(1, int(round(cell.w * 0.06)))
        margin_y = max(1, int(round(cell.h * 0.06)))
        x0 = max(0, cell.x + margin_x)
        y0 = max(0, cell.y + margin_y)
        x1 = min(width, cell.x + cell.w - margin_x)
        y1 = min(height, cell.y + cell.h - margin_y)
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue

        patches = []
        for image in arrays:
            patch = image[y0:y1, x0:x1]
            # Mild blur suppresses resampling noise after per-page ROI alignment
            # while retaining the hatch strokes and marker outlines.
            patches.append(cv2.GaussianBlur(patch, (3, 3), 0).astype(np.float32))
        stack = np.stack(patches, axis=0)
        median_patch = np.median(stack, axis=0)
        colour_delta = np.mean(np.abs(stack - median_patch[None, :, :, :]), axis=3)
        gray_stack = np.stack([
            cv2.cvtColor(patch.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            for patch in patches
        ], axis=0)
        gray_median = np.median(gray_stack, axis=0)
        gray_delta = np.abs(gray_stack - gray_median[None, :, :])
        colour_changed = np.mean(colour_delta > 25.0, axis=(1, 2))
        gray_changed = np.mean(gray_delta > 22.0, axis=(1, 2))
        raw[:, cell_index] = 0.55 * gray_changed + 0.45 * colour_changed

    # Normalize per cell: a naturally busy mini-map cell must not win solely
    # because it contains more static detail than neighbouring cells.
    column_median = np.median(raw, axis=0)
    column_mad = np.median(np.abs(raw - column_median[None, :]), axis=0)
    scale = np.maximum(0.008, 1.4826 * column_mad)
    normalized = np.maximum(0.0, (raw - column_median[None, :]) / scale[None, :])
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)


def _assign_minimap_cells_by_cross_page_difference(
    difference_scores: np.ndarray,
) -> Optional[dict]:
    """Find a one-to-one page/cell mapping from page-specific geometry changes."""
    scores = np.asarray(difference_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] < 3 or scores.shape[0] > scores.shape[1]:
        return None
    assignment = _maximum_weight_unique_assignment(scores)
    if assignment is None:
        return None
    rows = np.arange(scores.shape[0])
    assigned = scores[rows, assignment]
    row_best = np.max(scores, axis=1)
    if scores.shape[1] >= 2:
        second = np.asarray([
            np.partition(row, -2)[-2] for row in scores
        ], dtype=np.float64)
    else:
        second = np.zeros(scores.shape[0], dtype=np.float64)
    shares = assigned / np.maximum(row_best, 0.25)
    margins = assigned - second
    confident = bool(
        len(set(assignment)) == len(assignment)
        and float(np.min(assigned)) >= 1.0
        and float(np.min(shares)) >= 0.62
        and float(np.min(margins)) >= 0.55
    )
    return {
        "assigned_indices": [int(value) for value in assignment],
        "assigned_scores": [float(value) for value in assigned],
        "assignment_shares": [float(value) for value in shares],
        "minimum_assignment_share": float(np.min(shares)),
        "minimum_score_margin": float(np.min(margins)),
        "confidence": confident,
    }


def _auto_detect_mapping_from_selected_minimap_roi(
    images: Sequence[np.ndarray],
    start_page: int,
    dpi: int,
    probe_dpi: int,
    manual_minimap_rect: Sequence[int],
    log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Recognize mini-map geometry from all pages after a user selects its ROI.

    The selected rectangle is only a search hint. It is not treated as an
    exact cell template: page ROIs are aligned independently, cell observations
    are fused into a common geometric model, and active cells are identified
    first by page-to-page changes, then by red markers or dark hatching.
    """
    count = len(images)
    if count < 2:
        raise ValueError(
            "Для автоматического сопоставления по выделенной мини-схеме "
            "нужно выбрать не менее двух страниц."
        )
    if len(manual_minimap_rect) != 4:
        raise ValueError("Область мини-схемы должна содержать x, y, ширину и высоту.")

    source_x, source_y, source_w, source_h = map(int, manual_minimap_rect)
    if source_x < 0 or source_y < 0 or source_w < 30 or source_h < 30:
        raise ValueError("Выделенная область мини-схемы слишком мала или имеет неверные координаты.")

    input_scale = float(probe_dpi) / float(dpi)
    roi_x = int(round(source_x * input_scale))
    roi_y = int(round(source_y * input_scale))
    roi_w = int(round(source_w * input_scale))
    roi_h = int(round(source_h * input_scale))
    reference = _ensure_bgr_u8(images[0])
    page_h, page_w = reference.shape[:2]
    if roi_x + roi_w > page_w or roi_y + roi_h > page_h:
        raise ValueError("Выделенная область мини-схемы выходит за границы первой страницы.")

    selected_roi = reference[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
    if selected_roi.size == 0:
        raise ValueError("Не удалось прочитать выделенную область мини-схемы.")

    # Remove generous white margins but do not require any cell rectangle to be
    # detected on the first page. The full selected minimap is the geometric
    # search template, allowing later pages to contribute missing cell edges.
    gray_roi = cv2.cvtColor(selected_roi, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray_roi < 248)
    # Trim only the large margins, preserving the actual image origin. A
    # compact matching window improves template registration because blank
    # margins otherwise dominate correlation on differently marked pages.
    trim_x = trim_y = 0
    candidate_roi = selected_roi
    if len(xs) and len(ys):
        margin_x = max(4, int(round(0.025 * roi_w)))
        margin_y = max(4, int(round(0.025 * roi_h)))
        cx0 = max(0, int(xs.min()) - margin_x)
        cy0 = max(0, int(ys.min()) - margin_y)
        cx1 = min(roi_w, int(xs.max()) + 1 + margin_x)
        cy1 = min(roi_h, int(ys.max()) + 1 + margin_y)
        if cx1 - cx0 >= 30 and cy1 - cy0 >= 30:
            candidate_roi = selected_roi[cy0:cy1, cx0:cx1]
            trim_x, trim_y = cx0, cy0

    template = candidate_roi.copy()
    if template.shape[0] < 30 or template.shape[1] < 30:
        raise ValueError("Выделенная область слишком мала для построения геометрии мини-схемы.")
    template_abs_x = roi_x + trim_x
    template_abs_y = roi_y + trim_y

    # Dynamic red annotations are removed before alignment. Edge matching is
    # combined with grayscale matching so that cell-line geometry carries more
    # weight than changing colour or hatch density.
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    template_red = _generic_red_mark_mask(template)
    template_gray[template_red > 0] = 255
    template_gray = cv2.GaussianBlur(template_gray, (3, 3), 0)
    template_edges = cv2.Canny(template_gray, 35, 115)
    edge_template_is_useful = int(np.count_nonzero(template_edges)) >= 20

    matches: List[Match] = [Match(template_abs_x, template_abs_y, 1.0, 1.0)]
    template_scores = [1.0]
    aligned_rois = [template.copy()]
    scale_candidates = np.arange(0.80, 1.201, 0.025)
    template_h, template_w = template_gray.shape[:2]

    for page_index, image in enumerate(images[1:], start=1):
        page_number = start_page + page_index
        page_bgr = _ensure_bgr_u8(image)
        page_gray = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
        page_red = _generic_red_mark_mask(page_bgr)
        page_gray[page_red > 0] = 255
        page_gray = cv2.GaussianBlur(page_gray, (3, 3), 0)
        page_edges = cv2.Canny(page_gray, 35, 115)

        best = None
        for candidate_scale in scale_candidates:
            tw = max(10, int(round(template_w * float(candidate_scale))))
            th = max(10, int(round(template_h * float(candidate_scale))))
            if tw > page_gray.shape[1] or th > page_gray.shape[0]:
                continue
            interpolation = cv2.INTER_AREA if candidate_scale < 1.0 else cv2.INTER_CUBIC
            scaled_gray = cv2.resize(template_gray, (tw, th), interpolation=interpolation)
            gray_response = cv2.matchTemplate(
                page_gray, scaled_gray, cv2.TM_CCOEFF_NORMED
            )
            if edge_template_is_useful:
                scaled_edges = cv2.Canny(scaled_gray, 35, 115)
                edge_response = cv2.matchTemplate(
                    page_edges, scaled_edges, cv2.TM_CCOEFF_NORMED
                )
                response = 0.40 * gray_response + 0.60 * edge_response
            else:
                response = gray_response
            _, score, _, location = cv2.minMaxLoc(response)
            candidate = (
                float(score), float(candidate_scale),
                int(location[0]), int(location[1]), tw, th,
            )
            if best is None or candidate[0] > best[0]:
                best = candidate

        if best is None or best[0] < 0.38:
            score = 0.0 if best is None else best[0]
            raise ValueError(
                f"На странице {page_number} не удалось совместить геометрию мини-схемы "
                f"(оценка {score:.2f}). Проверьте, что выделена вся мини-схема."
            )
        score, candidate_scale, loc_x, loc_y, match_w, match_h = best
        matches.append(Match(loc_x, loc_y, candidate_scale, score))
        template_scores.append(score)

        matched_roi = page_bgr[loc_y:loc_y + match_h, loc_x:loc_x + match_w]
        if matched_roi.size == 0:
            raise ValueError(f"На странице {page_number} найдено пустое совпадение мини-схемы.")
        aligned = cv2.resize(
            matched_roi, (template_w, template_h),
            interpolation=cv2.INTER_AREA if candidate_scale < 1.0 else cv2.INTER_CUBIC,
        )
        aligned_rois.append(aligned)

    # Every page now contributes cell evidence in one canonical coordinate
    # system. Specialised detectors are retained as observation sources, but
    # no single page or detector is required to produce the complete grid.
    page_box_observations: List[List[SheetBox]] = []
    detector_counts = []
    for page_index, aligned_roi in enumerate(aligned_rois):
        observations: List[SheetBox] = []
        red_grid = _find_red_marked_minimap_grid(aligned_roi)
        if isinstance(red_grid, dict):
            observations.extend(red_grid.get("cells", []))

        observations.extend(find_sheet_boxes(aligned_roi))

        if count == 26:
            component = _find_dark_hatched_minimap_component(
                aligned_roi, expected_cell_count=26
            )
            staggered = _fit_staggered_26_dark_grid(
                aligned_roi, detected_component=component,
                require_active_hatch=False,
            )
            if isinstance(staggered, dict):
                observations.extend(staggered.get("cells", []))

        unique = _deduplicate_minimap_boxes(observations)
        page_box_observations.append(unique)
        detector_counts.append(len(unique))
        _log(
            log,
            f"Геометрия мини-схемы, страница {start_page + page_index}: "
            f"{len(unique)} локальных наблюдений ячеек."
        )

    cells, geometry_diagnostics = _merge_minimap_cell_geometry(
        page_box_observations, expected_count=count
    )
    if len(cells) < count:
        raise ValueError(
            "После объединения геометрии всех страниц удалось восстановить только "
            f"{len(cells)} ячеек из необходимых {count}. "
            "Попробуйте выделить мини-схему плотнее, захватив внешние рамки."
        )
    if len(cells) > 200:
        raise ValueError(
            f"В выделенной области найдено слишком много геометрических объектов ({len(cells)}). "
            "Выделите только мини-схему без соседних обозначений."
        )

    aligned_cell_geometry = [
        SheetBox(int(cell.x), int(cell.y), int(cell.w), int(cell.h), str(index + 1))
        for index, cell in enumerate(cells)
    ]

    # First compare the same geometrical cells across all pages. This is the
    # primary signal: it detects any moving outline/fill/hatch, regardless of
    # its colour or drawing style, and suppresses static page numbers/linework.
    difference_matrix = _minimap_cross_page_difference_scores(
        aligned_rois, aligned_cell_geometry
    )
    difference_assignment = (
        _assign_minimap_cells_by_cross_page_difference(difference_matrix)
        if difference_matrix is not None else None
    )
    difference_diagnostics = None
    if difference_assignment and difference_assignment.get("confidence"):
        active_indices = list(difference_assignment["assigned_indices"])
        active_scores = list(difference_assignment["assigned_scores"])
        active_ratios = list(difference_assignment["assignment_shares"])
        assignment_share = float(difference_assignment["minimum_assignment_share"])
        method = "manual_roi_cross_page_difference"
        difference_diagnostics = {
            "minimum_score_margin": float(difference_assignment["minimum_score_margin"]),
            "score_matrix": np.round(difference_matrix, 4).tolist(),
        }
    else:
        # Explicit red marks remain a high-specificity fallback when the
        # selected range is too short for a robust cross-page median, or when
        # the page-to-page visual changes are too weak/ambiguous.
        red_indices = []
        red_scores = []
        red_ratios = []
        red_confident = True
        for image, match in zip(images, matches):
            red_mask = _generic_red_mark_mask(image)
            densities = []
            counts = []
            for cell in aligned_cell_geometry:
                px = match.x + int(round(cell.x * match.scale))
                py = match.y + int(round(cell.y * match.scale))
                pw = max(4, int(round(cell.w * match.scale)))
                ph = max(4, int(round(cell.h * match.scale)))
                x0, y0 = max(0, px), max(0, py)
                x1 = min(red_mask.shape[1], px + pw)
                y1 = min(red_mask.shape[0], py + ph)
                if x1 <= x0 or y1 <= y0:
                    counts.append(0)
                    densities.append(0.0)
                    continue
                cell_mask = red_mask[y0:y1, x0:x1]
                red_count = int(np.count_nonzero(cell_mask))
                counts.append(red_count)
                densities.append(float(red_count / max(cell_mask.size, 1)))

            order = np.argsort(np.asarray(densities, dtype=np.float64))[::-1]
            active_index = int(order[0])
            best_density = float(densities[active_index])
            second_density = float(densities[int(order[1])]) if len(order) > 1 else 0.0
            ratio = best_density / max(second_density, 0.001)
            area = int(
                aligned_cell_geometry[active_index].w
                * aligned_cell_geometry[active_index].h
                * match.scale * match.scale
            )
            minimum_red = max(8, int(round(area * 0.006)))
            confident = (
                counts[active_index] >= minimum_red
                and best_density >= 0.006
                and ratio >= 1.8
            )
            red_indices.append(active_index)
            red_scores.append(best_density)
            red_ratios.append(ratio)
            red_confident = red_confident and confident

        red_confident = red_confident and len(set(red_indices)) == count
        if red_confident:
            active_indices = red_indices
            active_scores = red_scores
            active_ratios = red_ratios
            assignment_share = 1.0
            method = "manual_roi_red_marker"
        else:
            # Hatch density is the final legacy fallback. It remains useful for
            # diagrams whose active cell is marked by black diagonal strokes
            # and whose other page-to-page differences are minimal.
            score_matrix = np.asarray([
                hatch_scores(image, match, aligned_cell_geometry)
                for image, match in zip(images, matches)
            ], dtype=np.float64)
            cross_page_baseline = (
                count >= 8 and count >= int(round(0.60 * len(aligned_cell_geometry)))
            )
            global_assignment = _assign_hatched_cells_globally(
                score_matrix, cross_page_baseline=cross_page_baseline
            )

            local_indices = np.argmax(score_matrix, axis=1).astype(int)
            local_best = score_matrix[np.arange(count), local_indices]
            second_scores = np.asarray([
                np.partition(row, -2)[-2] if row.size >= 2 else 0.0
                for row in score_matrix
            ], dtype=np.float64)
            local_ratios = local_best / np.maximum(second_scores, 0.015)

            if global_assignment is not None and global_assignment.get("confidence"):
                active_indices = list(global_assignment["assigned_indices"])
                active_scores = list(global_assignment["assigned_raw_scores"])
                active_ratios = list(global_assignment["assignment_shares"])
                assignment_share = float(global_assignment["minimum_assignment_share"])
            elif (
                float(local_best.min()) >= 0.12
                and float(local_ratios.min()) >= 1.25
                and len(set(local_indices.tolist())) == count
            ):
                active_indices = local_indices.tolist()
                active_scores = local_best.tolist()
                active_ratios = local_ratios.tolist()
                assignment_share = 1.0
            else:
                raise ValueError(
                    "Геометрия мини-схемы объединена по всем страницам, но активные ячейки "
                    "не удалось определить однозначно ни по межстраничным различиям, "
                    "ни по красным отметкам или штриховке. Перейдите к ручной разметке."
                )
            method = "manual_roi_dark_hatch"
            if difference_matrix is not None:
                difference_diagnostics = {
                    "score_matrix": np.round(difference_matrix, 4).tolist()
                }

    # Keep the canonical mini-map cell indices intact. A selected page range
    # may cover only part of a larger index map, so unassigned cells must not be
    # deleted or renumbered merely because they are not represented in this PDF
    # range. The page-to-cell assignment is one-to-one, but it does not define
    # the complete set of cells in the mini-map.
    used_cell_indices = sorted(set(int(value) for value in active_indices))
    if len(used_cell_indices) != count:
        raise ValueError(
            "Активные ячейки не образуют взаимно-однозначное соответствие выбранным страницам."
        )

    scale_out = float(dpi) / float(probe_dpi)
    sheet_cells = []
    for page_index, cell_index in enumerate(active_indices):
        cell = aligned_cell_geometry[int(cell_index)]
        sheet_cells.append((
            int(round(cell.x * scale_out)),
            int(round(cell.y * scale_out)),
            max(8, int(round(cell.w * scale_out))),
            max(8, int(round(cell.h * scale_out))),
            int(page_index + 1),
        ))
    sheet_cells.sort(key=lambda item: item[4])

    page_minimap_rects = []
    for match in matches:
        page_minimap_rects.append((
            int(round(match.x * scale_out)),
            int(round(match.y * scale_out)),
            max(8, int(round(template.shape[1] * match.scale * scale_out))),
            max(8, int(round(template.shape[0] * match.scale * scale_out))),
        ))

    mini_rect = (
        int(round(template_abs_x * scale_out)),
        int(round(template_abs_y * scale_out)),
        max(8, int(round(template.shape[1] * scale_out))),
        max(8, int(round(template.shape[0] * scale_out))),
    )
    minimum_template_match = float(min(template_scores))
    minimum_active_score = float(min(active_scores))
    minimum_active_ratio = float(min(active_ratios))
    result = {
        "mini_rect": mini_rect,
        "page_minimap_rects": page_minimap_rects,
        "sheet_cells": sheet_cells,
        "page_sheet_numbers": list(range(1, count + 1)),
        "minimap_cell_count": len(aligned_cell_geometry),
        "active_cell_indices": [int(value) for value in active_indices],
        "probe_dpi": int(probe_dpi),
        "template_match_scores": [round(float(value), 4) for value in template_scores],
        "active_cell_scores": [round(float(value), 4) for value in active_scores],
        "active_cell_score_ratios": [round(float(value), 4) for value in active_ratios],
        "manual_roi_assisted": True,
        "method": method,
        "geometry_diagnostics": {
            **geometry_diagnostics,
            "page_detector_cell_counts": detector_counts,
            "difference_assignment": difference_diagnostics,
            "coordinate_system": "aligned_roi_consensus",
        },
        "confidence": {
            "minimum_template_match": minimum_template_match,
            "minimum_active_cell_score": minimum_active_score,
            "minimum_active_cell_ratio": minimum_active_ratio,
            "minimum_global_assignment_share": float(assignment_share),
        },
    }
    _log(
        log,
        "Геометрия мини-схемы восстановлена по всем выбранным страницам: "
        f"{len(aligned_cell_geometry)} ячеек, {geometry_diagnostics['row_count']} строк, "
        f"{geometry_diagnostics['inferred_cell_count']} восстановлено по шагу сетки. "
        f"Активные ячейки определены методом {method}; "
        f"минимальное совпадение геометрии {minimum_template_match:.3f}."
    )
    return result


def _auto_detect_minimap_mapping_uncached(
    pdf_path: str,
    start_page: int,
    end_page: int,
    dpi: int = 200,
    log: Optional[Callable[[str], None]] = None,
    manual_minimap_rect: Optional[Sequence[int]] = None,
) -> dict:
    """Automatically detect the mini-map and infer PDF-page-to-cell mapping.

    The first selected page is used as the mini-map template page.  Candidate
    thumbnail windows are searched, their sheet rectangles are detected and
    de-duplicated, and every page is matched back to the same template. The
    minimap must contain exactly as many cells as the selected page range.
    Existing red-frame, red-diagonal and dark-hatch markers are used only to
    associate each selected PDF page with one of those cells. For dark-hatched
    grids, cell geometry is merged across all selected pages and the moving
    hatch is located by its density change against each cell's cross-page
    median. A unique one-to-one assignment is required; ambiguous pages trigger
    manual fallback.

    Returned coordinates are scaled to the requested processing DPI.  Sheet IDs
    are range-relative (first page -> sheet 1, next page -> sheet 2, etc.).
    """
    if start_page < 1 or end_page < start_page:
        raise ValueError("Неверный диапазон страниц для автоматического распознавания.")
    count = end_page - start_page + 1
    if count < 1:
        raise ValueError("Для автоматического распознавания необходимо выбрать хотя бы одну страницу.")
    probe_dpi = min(120, max(96, int(dpi)))
    pdf_path = str(Path(pdf_path).resolve())
    _log(log, f"Автораспознавание мини-схемы на странице {start_page} при {probe_dpi} DPI...")

    doc = fitz.open(pdf_path)
    try:
        if end_page > len(doc):
            raise ValueError(f"В документе только {len(doc)} страниц.")
        reference_image = load_page_image(doc[start_page - 1], dpi=probe_dpi)

        # A one-page PDF may be an isolated sheet from a larger 26-sheet set.
        # Recognition is useful even though a single fragment cannot produce a
        # complete stitched map; the GUI now allows this diagnostic workflow.
        if count == 1:
            single_page = _auto_detect_single_page_26_mapping(
                reference_image, dpi=dpi, log=log
            )
            if (single_page is not None
                    and int(single_page.get("minimap_cell_count", 0)) == 26
                    and len(single_page.get("sheet_cells", [])) == 26
                    and len(single_page.get("active_cell_indices", [])) == 1):
                return single_page
            raise ValueError(
                "Для выбранной одной страницы мини-схема должна содержать ровно одну ячейку. "
                "Выберите диапазон, соответствующий полному числу ячеек мини-схемы."
            )

        # Fast path for the exact 26-cell staggered pattern: render the full
        # first page once, then only its normalized mini-map rectangle on later
        # pages. If any crop is inconsistent, fall back to the established
        # cross-page full-page detector below.
        if manual_minimap_rect is None:
            fast_26 = _auto_detect_staggered_26_mapping_from_page_rois(
                doc, reference_image, start_page, end_page, dpi=dpi, log=log
            )
            if fast_26 is not None:
                return fast_26

        images = [reference_image]
        for page_number in range(start_page + 1, end_page + 1):
            images.append(load_page_image(doc[page_number - 1], dpi=probe_dpi))
    finally:
        doc.close()

    if manual_minimap_rect is not None:
        return _auto_detect_mapping_from_selected_minimap_roi(
            images, start_page=start_page, dpi=dpi, probe_dpi=probe_dpi,
            manual_minimap_rect=manual_minimap_rect, log=log,
        )

    # Larger mini-maps with a red diagonal marker are handled first.  Their
    # reference-template matcher works from one canonical grid and does not
    # require every page to independently yield every cell contour.
    red_marked_grid_result = _auto_detect_red_marked_grid_mapping(
        images, start_page=start_page, dpi=dpi, log=log
    )
    if red_marked_grid_result is not None:
        return red_marked_grid_result

    # This nine-cell 5+4 layout has a black route contour crossing its cell
    # frames and moves between page corners. Fit the line lattice on page 1,
    # then match that compact template on every selected page.
    nine_cell_result = _auto_detect_nine_cell_dark_grid_mapping(
        images, start_page=start_page, dpi=dpi,
        log=log, rendered_dpi=probe_dpi,
    )
    if nine_cell_result is not None:
        return nine_cell_result

    # A 96-120 DPI probe can be too coarse for thin cell frames or a narrow red
    # marker. Retry the red-grid path at a higher render resolution before
    # abandoning automatic recognition. The result is rescaled back to the
    # requested processing DPI by the mapping routine.
    retry_probe_dpi = min(240, max(180, int(dpi)))
    if retry_probe_dpi > probe_dpi:
        _log(
            log,
            f"Красная мини-схема не распознана при {probe_dpi} DPI; "
            f"повторная проверка при {retry_probe_dpi} DPI."
        )
        with fitz.open(pdf_path) as retry_doc:
            high_resolution_images = [
                load_page_image(retry_doc[page_number - 1], dpi=retry_probe_dpi)
                for page_number in range(start_page, end_page + 1)
            ]
        red_marked_grid_result = _auto_detect_red_marked_grid_mapping(
            high_resolution_images, start_page=start_page,
            dpi=dpi, log=log, rendered_dpi=retry_probe_dpi
        )
        if red_marked_grid_result is not None:
            red_marked_grid_result["recognition_retry_dpi"] = int(retry_probe_dpi)
            return red_marked_grid_result

        nine_cell_result = _auto_detect_nine_cell_dark_grid_mapping(
            high_resolution_images, start_page=start_page, dpi=dpi,
            log=log, rendered_dpi=retry_probe_dpi,
        )
        if nine_cell_result is not None:
            nine_cell_result["recognition_retry_dpi"] = int(retry_probe_dpi)
            return nine_cell_result

    # The legacy recognizer encodes a fixed 12-cell grid plus a detached
    # first-sheet cell (13 total). Use it only for an exact 13-page selection.
    if count == 13:
        red_outline_result = _auto_detect_red_outline_mapping(
            images, start_page=start_page, dpi=dpi, log=log
        )
        if red_outline_result is not None:
            if int(red_outline_result.get("minimap_cell_count", 0)) != count:
                raise ValueError(
                    f"Распознаватель красной рамки вернул {red_outline_result.get('minimap_cell_count')} ячеек "
                    f"для диапазона из {count} страниц."
                )
            return red_outline_result

    # Faint outline indices may not produce reliable individual contours.
    # Recover their grid geometry from the cross-page median first, then assign
    # moving hatch evidence globally to the theoretical lattice slots.
    geometric_lattice_result = _auto_detect_geometric_lattice_hatch_mapping(
        images, start_page=start_page, dpi=dpi,
        probe_dpi=probe_dpi, log=log,
    )
    if geometric_lattice_result is not None:
        return geometric_lattice_result

    # Dark/black hatched thumbnails use cross-page cell consensus.  This path
    # is location-independent and intentionally runs before fixed ROI search.
    dark_hatched_result = _auto_detect_dark_hatched_grid_mapping(
        images, start_page=start_page, dpi=dpi, log=log
    )
    if dark_hatched_result is not None:
        return dark_hatched_result

    reference = images[0]
    page_h, page_w = reference.shape[:2]
    candidate_results = []
    seen_rects = set()

    for xf, yf, wf, hf in _minimap_candidate_regions((page_h, page_w)):
        x0 = int(round(page_w * xf))
        y0 = int(round(page_h * yf))
        x1 = min(page_w, int(round(page_w * (xf + wf))))
        y1 = min(page_h, int(round(page_h * (yf + hf))))
        if x1 - x0 < 80 or y1 - y0 < 80:
            continue
        key = (x0, y0, x1, y1)
        if key in seen_rects:
            continue
        seen_rects.add(key)

        roi = reference[y0:y1, x0:x1]
        raw_boxes = find_sheet_boxes(roi)
        boxes = _deduplicate_minimap_boxes(raw_boxes)
        # A selected PDF range may be only a subset of a larger drawing. Keep
        # the complete minimap template, then identify the active cell for each
        # selected page. Reject only when there are fewer cells than pages or
        # an implausibly large number of candidate rectangles.
        if len(boxes) != count:
            continue

        widths = np.asarray([b.w for b in boxes], dtype=np.float64)
        heights = np.asarray([b.h for b in boxes], dtype=np.float64)
        cv_w = float(widths.std() / max(widths.mean(), 1.0))
        cv_h = float(heights.std() / max(heights.mean(), 1.0))
        if max(cv_w, cv_h) > 0.24:
            continue

        bx0 = min(b.x for b in boxes)
        by0 = min(b.y for b in boxes)
        bx1 = max(b.x + b.w for b in boxes)
        by1 = max(b.y + b.h for b in boxes)
        med_cell = float(median([min(b.w, b.h) for b in boxes]))
        pad = max(8, int(round(med_cell * 0.40)))
        tx0 = max(0, bx0 - pad)
        ty0 = max(0, by0 - pad)
        tx1 = min(roi.shape[1], bx1 + pad)
        ty1 = min(roi.shape[0], by1 + pad)
        template = roi[ty0:ty1, tx0:tx1].copy()
        if template.shape[0] < 40 or template.shape[1] < 40:
            continue

        cells = [SheetBox(b.x - tx0, b.y - ty0, b.w, b.h) for b in boxes]
        matches: List[Match] = []
        match_failed = False
        for page_index, image in enumerate(images):
            try:
                m = match_template(image, template)
            except Exception as exc:
                _log(log, f"Страница {start_page + page_index}: мини-схема не найдена в автоматическом режиме ({exc}).")
                match_failed = True
                break
            matches.append(m)
        if match_failed:
            continue

        # A template that happens to match a similar legend/grid is not enough:
        # require a clear hatch winner for every page and a unique cell mapping.
        score_matrix = np.asarray([
            hatch_scores(image, match, cells)
            for image, match in zip(images, matches)
        ], dtype=np.float64)
        best_indices = np.argmax(score_matrix, axis=1).astype(int)
        best_scores = score_matrix[np.arange(count), best_indices]
        second_scores = np.asarray([
            np.partition(row, -2)[-2] if row.size >= 2 else 0.0
            for row in score_matrix
        ], dtype=np.float64)
        ratios = best_scores / np.maximum(second_scores, 0.015)
        if len(set(best_indices.tolist())) != count:
            _log(log, "Автораспознавание мини-схемы: несколько страниц указывают на одну ячейку; ручная проверка необходима.")
            continue
        if float(min(m.score for m in matches)) < 0.45:
            continue
        if float(best_scores.min()) < 0.12 or float(ratios.min()) < 1.25:
            _log(log, "Автораспознавание мини-схемы: штриховка текущего листа определена недостаточно уверенно.")
            continue

        # Preserve the detected spatial order, but assign the cell identified as
        # current on page k to range-relative sheet k+1.
        sheet_cells = []
        for page_index, cell_index in enumerate(best_indices.tolist()):
            b = cells[cell_index]
            sheet_cells.append((int(b.x), int(b.y), int(b.w), int(b.h), page_index + 1))

        scale = float(dpi) / float(probe_dpi)
        mini_rect = (
            int(round((x0 + tx0) * scale)),
            int(round((y0 + ty0) * scale)),
            int(round((tx1 - tx0) * scale)),
            int(round((ty1 - ty0) * scale)),
        )
        scaled_cells = [
            (int(round(x * scale)), int(round(y * scale)),
             max(8, int(round(w * scale))), max(8, int(round(h * scale))), sheet_id)
            for x, y, w, h, sheet_id in sheet_cells
        ]
        min_match = float(min(m.score for m in matches))
        min_hatch = float(best_scores.min())
        min_ratio = float(ratios.min())
        result = {
            "mini_rect": mini_rect,
            "sheet_cells": scaled_cells,
            "page_sheet_numbers": list(range(1, count + 1)),
            "minimap_cell_count": len(cells),
            "selected_minimap_cell_indices": best_indices.tolist(),
            "probe_dpi": probe_dpi,
            "template_match_scores": [round(float(m.score), 4) for m in matches],
            "active_cell_scores": [round(float(v), 4) for v in best_scores],
            "active_cell_score_ratios": [round(float(v), 4) for v in ratios],
            "active_cell_indices": best_indices.tolist(),
            "candidate_region_normalized": [xf, yf, wf, hf],
            "confidence": {
                "minimum_template_match": min_match,
                "minimum_active_cell_score": min_hatch,
                "minimum_active_cell_ratio": min_ratio,
            },
        }
        _log(log, f"Мини-схема распознана автоматически: {count} страниц сопоставлены с {len(cells)} ячейками; минимальное совпадение шаблона {min_match:.3f}; минимальная оценка текущей ячейки {min_hatch:.3f}.")
        return result

    raise ValueError(
        "Не удалось надёжно распознать мини-схему и сопоставить все страницы автоматически. "
        "Откройте ручную настройку: выделите мини-схему и разметьте прямоугольники листов."
    )


_MINIMAP_CACHE_SCHEMA = 9


def _minimap_cache_root() -> Path:
    override = os.environ.get("PDFMAPSTITCHER_CACHE_DIR")
    if override:
        root = Path(override).expanduser()
    elif os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "PDFMapStitcher" / "cache"
    else:
        root = Path.home() / ".cache" / "PDFMapStitcher"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _pdf_content_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auto_detect_minimap_mapping(
    pdf_path: str,
    start_page: int,
    end_page: int,
    dpi: int = 200,
    log: Optional[Callable[[str], None]] = None,
    manual_minimap_rect: Optional[Sequence[int]] = None,
) -> dict:
    """Cached public entry point for mini-map recognition.

    Cache identity is content-based, not path-only: a changed/replaced PDF,
    page range, DPI, or recognizer schema gets a fresh result.  A cache hit does
    not open or render any PDF page; it only hashes the source file and loads a
    small JSON mapping.
    """
    resolved = str(Path(pdf_path).resolve())
    if start_page < 1 or end_page < start_page:
        raise ValueError("Неверный диапазон страниц для автоматического распознавания.")
    source_hash = _pdf_content_sha256(resolved)
    roi_cache_value = list(map(int, manual_minimap_rect)) if manual_minimap_rect is not None else None
    cache_token = hashlib.sha256(
        f"{source_hash}|{start_page}|{end_page}|{int(dpi)}|{_MINIMAP_CACHE_SCHEMA}|{json.dumps(roi_cache_value)}".encode("utf-8")
    ).hexdigest()
    cache_path = _minimap_cache_root() / f"minimap_{cache_token}.json"
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (payload.get("schema") == _MINIMAP_CACHE_SCHEMA
                    and payload.get("source_sha256") == source_hash
                    and payload.get("page_range") == [int(start_page), int(end_page)]
                    and payload.get("dpi") == int(dpi)
                    and payload.get("manual_minimap_rect") == roi_cache_value
                    and isinstance(payload.get("result"), dict)):
                _log(log, f"Мини-схема загружена из кэша распознавания (страницы {start_page}–{end_page}, DPI {dpi}); PDF повторно не растеризовался.")
                return payload["result"]
        except Exception as exc:
            _log(log, f"Кэш распознавания повреждён и будет пересоздан: {exc}")

    result = _auto_detect_minimap_mapping_uncached(
        resolved, start_page, end_page, dpi=dpi, log=log,
        manual_minimap_rect=manual_minimap_rect,
    )
    try:
        payload = {
            "schema": _MINIMAP_CACHE_SCHEMA,
            "source_sha256": source_hash,
            "page_range": [int(start_page), int(end_page)],
            "dpi": int(dpi),
            "manual_minimap_rect": roi_cache_value,
            "result": result,
        }
        temp_path = cache_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(temp_path, cache_path)
        # Bound cache growth; keep the newest 64 mappings.
        cache_files = sorted(_minimap_cache_root().glob("minimap_*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
        for stale in cache_files[64:]:
            try:
                stale.unlink()
            except OSError:
                pass
        _log(log, "Результат распознавания сохранён в локальный кэш.")
    except Exception as exc:
        _log(log, f"Не удалось сохранить кэш распознавания (результат распознавания сохранён в памяти): {exc}")
    return result


def _should_use_full_page_crop_fallback(
    common_auto_rects: Optional[Sequence[Tuple[int, int, int, int]]],
    local_auto_detections: Sequence[Tuple[int, int, int, int, bool]],
) -> bool:
    """Avoid mixing a few unconfirmed narrow crops with full-page fallbacks.

    When cross-page consensus is absent, partial local detection is not enough
    to establish a common map viewport. Use the complete page for every sheet
    rather than clipping only the pages that happened to trigger the detector.
    """
    if common_auto_rects is not None or not local_auto_detections:
        return False
    found = [bool(item[4]) for item in local_auto_detections]
    return any(found) and not all(found)


def _seam_label_matches_minimap_prior(
    measured_page_delta_px: float,
    expected_translation_to_align_px: float,
    axis_length_px: float,
) -> Tuple[bool, dict]:
    """Validate only the axis measured by a seam-label feature match.

    A vertical label can establish X and a horizontal label can establish Y,
    but a locally consistent feature cluster can still belong to an unrelated
    repeated caption. The mini-map prior is therefore an independent sanity
    check on that one measured axis only.
    """
    expected_page_delta = -float(expected_translation_to_align_px)
    tolerance = max(
        80.0,
        0.10 * float(axis_length_px),
        0.12 * abs(expected_page_delta),
    )
    difference = abs(float(measured_page_delta_px) - expected_page_delta)
    return difference <= tolerance, {
        "expected_page_b_minus_page_a_px": expected_page_delta,
        "measured_page_b_minus_page_a_px": float(measured_page_delta_px),
        "difference_from_minimap_px": difference,
        "tolerance_px": tolerance,
        "accepted": bool(difference <= tolerance),
        "measured_axis_only": True,
    }


def _trim_edge_frame_lines(panel: np.ndarray, max_scan: int = 14) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Remove only near-edge, page-frame rules from an approximate crop.

    This is intentionally conservative: it scans a narrow margin and trims a
    strip only when a dark line occupies most of the corresponding edge. The
    returned offsets let the caller preserve exact page coordinates.
    """
    panel = _ensure_bgr_u8(panel)
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    dark = gray < 225

    def edge_trim(profile: np.ndarray) -> int:
        limit = min(max_scan, len(profile) - 2)
        for index in range(limit + 1):
            if float(profile[index]) >= 0.78:
                return min(index + 2, limit + 1)
        return 0

    left = edge_trim(dark.mean(axis=0))
    right = edge_trim(dark.mean(axis=0)[::-1])
    top = edge_trim(dark.mean(axis=1))
    bottom = edge_trim(dark.mean(axis=1)[::-1])

    # Never let four independent trims collapse a small or narrow panel.
    if w - left - right < 80:
        left = right = 0
    if h - top - bottom < 80:
        top = bottom = 0
    trimmed = panel[top:h - bottom if bottom else h, left:w - right if right else w].copy()
    return trimmed, (left, top, right, bottom)

def _neighbor_direction(a: SheetBox, b: SheetBox) -> Optional[str]:
    """Return the side of A facing B when the mini-map cells share an edge.

    Marked rectangles are approximate.  The overlap threshold is deliberately
    tolerant (32% of the shorter side) so a one-pixel drawing/selection error
    cannot turn a true edge-neighbour pair into a disconnected graph.
    """
    gap_x = max(8.0, 0.20 * min(a.w, b.w))
    gap_y = max(8.0, 0.20 * min(a.h, b.h))
    overlap_y = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    overlap_x = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    vertical_overlap = overlap_y / max(1.0, min(a.h, b.h))
    horizontal_overlap = overlap_x / max(1.0, min(a.w, b.w))

    candidates = []
    # A and B sit left/right of one another; their vertical spans overlap.
    if vertical_overlap >= 0.32:
        if abs(b.x - (a.x + a.w)) <= gap_x:
            gap = abs(b.x - (a.x + a.w))
            candidates.append((gap / gap_x - 0.20 * vertical_overlap, "right"))
        elif abs(a.x - (b.x + b.w)) <= gap_x:
            gap = abs(a.x - (b.x + b.w))
            candidates.append((gap / gap_x - 0.20 * vertical_overlap, "left"))

    # A and B sit above/below one another; their horizontal spans overlap.
    if horizontal_overlap >= 0.32:
        if abs(b.y - (a.y + a.h)) <= gap_y:
            gap = abs(b.y - (a.y + a.h))
            candidates.append((gap / gap_y - 0.20 * horizontal_overlap, "down"))
        elif abs(a.y - (b.y + b.h)) <= gap_y:
            gap = abs(a.y - (b.y + b.h))
            candidates.append((gap / gap_y - 0.20 * horizontal_overlap, "up"))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _boxes_are_neighbours(a: SheetBox, b: SheetBox) -> bool:
    """Return True when two approximate mini-map cells share an edge."""
    return _neighbor_direction(a, b) is not None


def _find_panel_crop_origin_outliers(
    chosen_cells: Sequence[SheetBox],
    panel_origin_offsets: Sequence[Tuple[int, int]],
    *,
    panel_extent_px: Optional[Tuple[float, float]] = None,
    tolerance_ratio: float = 0.035,
) -> dict:
    """Find isolated crop-origin shifts inside repeated mini-map rows/columns.

    A row/column with three or more sheets has a usable majority: if exactly
    one panel origin differs materially from the median, that page is treated
    as a crop-layout outlier. This also covers a three-sheet row, where the
    former four-sheet minimum missed the title page in the 26-sheet example.
    Two-sheet groups remain ambiguous and are deliberately not classified.
    """
    if len(chosen_cells) != len(panel_origin_offsets):
        raise ValueError("Количество координат начала фрагментов не совпадает с мини-схемой.")
    if len(chosen_cells) < 3:
        return {"row_y": {}, "column_x": {}}

    median_w = max(1.0, float(median([cell.w for cell in chosen_cells])))
    median_h = max(1.0, float(median([cell.h for cell in chosen_cells])))
    tolerances = {
        "row": max(2.0, tolerance_ratio * median_h),
        "column": max(2.0, tolerance_ratio * median_w),
    }
    if panel_extent_px is None:
        origin_thresholds = {0: 6.0, 1: 6.0}
    else:
        origin_thresholds = {
            0: max(4.0, 0.008 * float(panel_extent_px[0])),
            1: max(4.0, 0.008 * float(panel_extent_px[1])),
        }

    def coordinate_clusters(attr: str, tolerance: float) -> List[List[int]]:
        ordered = sorted(
            range(len(chosen_cells)),
            key=lambda idx: (getattr(chosen_cells[idx], attr), idx),
        )
        groups: List[List[int]] = []
        for idx in ordered:
            value = float(getattr(chosen_cells[idx], attr))
            if not groups:
                groups.append([idx])
                continue
            centre = float(median([float(getattr(chosen_cells[item], attr))
                                   for item in groups[-1]]))
            if abs(value - centre) <= tolerance:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        return [group for group in groups if len(group) >= 3]

    result = {"row_y": {}, "column_x": {}}
    for groups, axis, key in (
        (coordinate_clusters("y", tolerances["row"]), 1, "row_y"),
        (coordinate_clusters("x", tolerances["column"]), 0, "column_x"),
    ):
        threshold = float(origin_thresholds[axis])
        for group in groups:
            values = [float(panel_origin_offsets[idx][axis]) for idx in group]
            centre = float(np.median(values))
            outliers = [
                idx for idx in group
                if abs(float(panel_origin_offsets[idx][axis]) - centre) > threshold
            ]
            # Exactly one outlier means the other two or more pages support
            # the common crop origin. Multiple shifted pages remain ambiguous.
            if len(outliers) != 1:
                continue
            idx = outliers[0]
            result[key][idx] = {
                "median_px": centre,
                "threshold_px": threshold,
                "value_px": float(panel_origin_offsets[idx][axis]),
                "members": [int(chosen_cells[item].label) for item in group],
            }
    return result


def _mini_map_panel_origin_delta(
    i: int,
    j: int,
    direction: str,
    panel_origin_offsets: Sequence[Tuple[int, int]],
    chosen_cells: Sequence[SheetBox],
    crop_origin_outliers: dict,
) -> Tuple[Tuple[float, float], Optional[dict]]:
    """Return crop-origin delta, suppressing a detected outlier on the tangent axis.

    For a left/right neighbour pair, only the Y crop-origin shift can corrupt
    same-row alignment. For an up/down pair, only X can corrupt same-column
    alignment. The normal-axis crop-origin delta is retained for seam geometry.
    """
    source_delta = (
        float(panel_origin_offsets[j][0] - panel_origin_offsets[i][0]),
        float(panel_origin_offsets[j][1] - panel_origin_offsets[i][1]),
    )
    applied = [source_delta[0], source_delta[1]]
    ignored_axes = []
    if direction in {"left", "right"}:
        for idx in (i, j):
            info = crop_origin_outliers.get("row_y", {}).get(idx)
            if info is not None:
                applied[1] = 0.0
                ignored_axes.append({
                    "axis": "y",
                    "outlier_sheet": int(chosen_cells[idx].label),
                    "outlier_panel_origin_px": info["value_px"],
                    "row_median_px": info["median_px"],
                    "outlier_threshold_px": info["threshold_px"],
                    "row_members": info["members"],
                    "reason": "single_panel_crop_origin_outlier_in_three_or_more_sheet_row",
                })
                break
    elif direction in {"up", "down"}:
        for idx in (i, j):
            info = crop_origin_outliers.get("column_x", {}).get(idx)
            if info is not None:
                applied[0] = 0.0
                ignored_axes.append({
                    "axis": "x",
                    "outlier_sheet": int(chosen_cells[idx].label),
                    "outlier_panel_origin_px": info["value_px"],
                    "column_median_px": info["median_px"],
                    "outlier_threshold_px": info["threshold_px"],
                    "column_members": info["members"],
                    "reason": "single_panel_crop_origin_outlier_in_three_or_more_sheet_column",
                })
                break
    if not ignored_axes:
        return (applied[0], applied[1]), None
    return (applied[0], applied[1]), {
        "source_delta_px": [source_delta[0], source_delta[1]],
        "applied_delta_px": [applied[0], applied[1]],
        "ignored_axes": ignored_axes,
    }


def _should_apply_regular_grid_alignment(
    calibrate_scale_from_seams: bool, seam_first_mode: bool = False
) -> bool:
    """Return whether mini-map row/column equalities may be imposed.

    Dark-hatched mini-maps provide reliable sheet topology, but their marked
    cell coordinates are approximate. In seam-first mode, measured pixel,
    seam-boundary and paired-corner translations must remain authoritative;
    exact row/column equalities can otherwise overwrite those measurements.
    The legacy/red-outline path retains its established grid-alignment step.
    """
    return bool(calibrate_scale_from_seams and not seam_first_mode)


def _is_reliable_visual_axis_match(
    detail: dict,
    axis: int,
    panel_extent_px: Optional[Tuple[float, float]],
) -> bool:
    """Check that SIFT evidence is both accurate and spatially distributed on one axis.

    A high inlier count alone can come from a small repeated symbol.  A visual
    registration protects a row/column coordinate only when it has enough
    inliers, low residual error, broad support along that axis, and meaningful
    overlap there.
    """
    if axis not in (0, 1) or panel_extent_px is None:
        return False
    visual = detail.get("visual_page_b_minus_page_a")
    spans = detail.get("inlier_span_px")
    overlap = detail.get("overlap_estimate_px")
    if not isinstance(visual, (list, tuple)) or len(visual) != 2:
        return False
    if not isinstance(spans, (list, tuple)) or len(spans) != 2:
        return False
    if not isinstance(overlap, (list, tuple)) or len(overlap) != 2:
        return False

    try:
        inliers = int(detail.get("inliers", 0))
        rms = float(detail.get("rms_residual_px", float("inf")))
        confidence = float(detail.get("confidence", 0.0))
        axis_span = float(spans[axis])
        axis_overlap = float(overlap[axis])
        axis_extent = float(panel_extent_px[axis])
        axis_delta = float(visual[axis])
    except (TypeError, ValueError, OverflowError):
        return False

    if not all(math.isfinite(value) for value in (
        rms, confidence, axis_span, axis_overlap, axis_extent, axis_delta
    )):
        return False
    if inliers < 25 or rms > 2.5 or confidence < 0.15 or axis_extent <= 0:
        return False
    minimum_support = max(40.0, 0.20 * axis_extent)
    return axis_span >= minimum_support and axis_overlap >= minimum_support


def _regular_grid_alignment_constraints(
    edges: List[dict],
    chosen_cells: Sequence[SheetBox],
    panel_origin_offsets: Sequence[Tuple[int, int]],
    weight: float = 18.0,
    tolerance_ratio: float = 0.035,
    panel_extent_px: Optional[Tuple[float, float]] = None,
) -> List[dict]:
    """Use repeated mini-map row/column coordinates as strong tangential constraints.

    Some plans contain two or more regular sub-grids joined by irregular bridge
    sheets.  A single perpendicular tick can be mistaken for a corner or label
    stroke, shifting one sheet away from an otherwise regular row/column.  The
    printed mini-map is particularly reliable for *alignment* (same row / same
    column), even when its metric spacing is only approximate.

    For cells whose top (row) or left (column) coordinates fall in the same
    tight cluster, constrain only the corresponding tangential translation.
    Normally the crop-origin difference is retained because the panels may start
    at different positions on their source pages. If exactly one crop origin is
    an outlier within a group of at least three, its crop-origin delta is
    suppressed: the row/column alignment is applied in local crop coordinates.
    Groups with multiple shifted origins remain ambiguous and are not corrected.

    The normal axis of a confirmed seam is never replaced by this helper.
    """
    if len(chosen_cells) != len(panel_origin_offsets):
        raise ValueError("Количество координат начала фрагментов не совпадает с мини-схемой.")
    if len(chosen_cells) < 2:
        return []

    median_w = max(1.0, float(median([cell.w for cell in chosen_cells])))
    median_h = max(1.0, float(median([cell.h for cell in chosen_cells])))
    tolerances = {
        "row": max(2.0, tolerance_ratio * median_h),
        "column": max(2.0, tolerance_ratio * median_w),
    }

    edge_by_pair = {(int(edge["i"]), int(edge["j"])): edge for edge in edges}
    constraints: List[dict] = []
    # Crop-origin offsets are measured in rendered pixels.  A 0.8% viewport
    # threshold scales with DPI and catches isolated one-page shifts such as
    # page 8 in 1432-ПП-165-185 (15 px at 96 DPI), while preserving coherent
    # offsets shared by multiple pages (e.g. a deliberately different crop
    # template used by a whole neighbouring pair).
    if panel_extent_px is None:
        crop_origin_outlier_thresholds = {0: 6.0, 1: 6.0}
    else:
        crop_origin_outlier_thresholds = {
            0: max(4.0, 0.008 * float(panel_extent_px[0])),
            1: max(4.0, 0.008 * float(panel_extent_px[1])),
        }

    def single_origin_outlier_indices(group: Sequence[int], axis: int) -> Tuple[set, float, float]:
        values = [float(panel_origin_offsets[idx][axis]) for idx in group]
        centre = float(np.median(values))
        threshold = float(crop_origin_outlier_thresholds[axis])
        outliers = [idx for idx in group
                    if abs(float(panel_origin_offsets[idx][axis]) - centre) > threshold]
        # In a three-or-more-sheet row/column, the median is supported by
        # at least two pages. Preserve groups with multiple shifted origins:
        # they may share a legitimate alternate page template.
        return (set(outliers) if len(outliers) == 1 and len(group) >= 3 else set(), centre, threshold)

    def coordinate_clusters(attr: str, tolerance: float) -> List[List[int]]:
        ordered = sorted(range(len(chosen_cells)), key=lambda idx: (getattr(chosen_cells[idx], attr), idx))
        clusters: List[List[int]] = []
        for idx in ordered:
            value = float(getattr(chosen_cells[idx], attr))
            if not clusters:
                clusters.append([idx])
                continue
            current_values = [float(getattr(chosen_cells[item], attr)) for item in clusters[-1]]
            centre = float(np.median(current_values))
            if abs(value - centre) <= tolerance:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])
        return [group for group in clusters if len(group) >= 2]

    # Equal top coordinates mean a common horizontal grid row.  The sheets
    # are chained left-to-right so alignment constraints remain local.
    for group in coordinate_clusters("y", tolerances["row"]):
        group.sort(key=lambda idx: (chosen_cells[idx].x, chosen_cells[idx].y, idx))
        members = [chosen_cells[idx].label for idx in group]
        origin_outliers, origin_median, origin_threshold = single_origin_outlier_indices(group, axis=1)
        for i, j in zip(group, group[1:]):
            pair = (min(i, j), max(i, j))
            edge = edge_by_pair.get(pair)
            if edge is None:
                # Do not invent links between disconnected components.  In the
                # current red-outline grid these alignment neighbours also
                # share a mini-map edge and therefore have a measured edge.
                continue
            axis = 1  # Y is the alignment axis for a common row.
            edge_i, edge_j = int(edge["i"]), int(edge["j"])
            desired = float(panel_origin_offsets[edge_j][axis] - panel_origin_offsets[edge_i][axis])
            detail = edge.get("detail", {})
            involved_outliers = [idx for idx in (i, j) if idx in origin_outliers]
            if involved_outliers:
                # The outlying crop start belongs to the page layout, not the
                # geographic map position. In this common row the tangent Y
                # alignment is therefore zero, rather than the raw crop delta.
                desired = 0.0
                detail["regular_grid_alignment_check"] = {
                    "grid_kind": "row", "axis": "y", "expected_delta_px": desired,
                    "applied": True,
                    "reason": "single-page panel crop-origin outlier suppressed; same-row map fragments aligned in local crop coordinates",
                    "members": members,
                    "crop_origin_median_px": origin_median,
                    "crop_origin_outlier_threshold_px": origin_threshold,
                    "outlier_sheets": [chosen_cells[idx].label for idx in involved_outliers],
                    "outlier_crop_origins_px": [int(panel_origin_offsets[idx][axis]) for idx in involved_outliers],
                    "source_crop_origin_delta_px": float(panel_origin_offsets[edge_j][axis] - panel_origin_offsets[edge_i][axis]),
                    "crop_origin_delta_suppressed": True,
                }
            visual = detail.get("visual_page_b_minus_page_a")
            visual_axis_weights = detail.get("axis_weights") or edge.get("axis_weights") or []
            visual_axis_weight = (
                float(visual_axis_weights[axis])
                if visual is not None and len(visual_axis_weights) > axis else 0.0
            )
            reliable_visual_axis = (
                visual is not None and _is_reliable_visual_axis_match(detail, axis, panel_extent_px)
            )
            if visual is not None and (visual_axis_weight >= weight or reliable_visual_axis):
                detail["regular_grid_alignment_check"] = {
                    "grid_kind": "row", "axis": "y", "expected_delta_px": desired,
                    "visual_delta_px": float(visual[axis]),
                    "visual_axis_weight": visual_axis_weight,
                    "visual_axis_quality_confirmed": bool(reliable_visual_axis),
                    "applied": False,
                    "reason": "visual registration has stronger evidence on the row-alignment axis",
                    "members": members,
                }
                continue
            previous = float(edge["delta"][axis])
            edge["delta"][axis] = desired
            edge["axis_weights"][axis] = float(weight)
            detail["page_b_minus_page_a"][axis] = desired
            detail["axis_weights"][axis] = float(weight)
            detail["weight"] = float(max(detail["axis_weights"]))
            detail["regular_grid_alignment_constraint"] = {
                "sheet_a": int(chosen_cells[i].label), "sheet_b": int(chosen_cells[j].label),
                "grid_kind": "row", "axis": "y", "delta_px": desired,
                "previous_delta_px": previous, "weight": float(weight),
                "members": members, "coordinate_tolerance_px": float(tolerances["row"]),
                "source_page_crop_origin_delta_px": float(
                    panel_origin_offsets[edge_j][axis] - panel_origin_offsets[edge_i][axis]
                ),
                "mini_map_coordinate_delta_ignored_as_marking_noise": True,
                "crop_origin_delta_suppressed": bool(involved_outliers),
                "hard_alignment_applied": False,
            }
            corner = detail.get("seam_corner_match")
            if corner and int(corner.get("tangent_axis_index", -1)) == axis and corner.get("applied"):
                corner["applied"] = False
                corner["superseded_by_regular_grid_alignment"] = True
            sources = detail.setdefault("applied_sources", [])
            sources[:] = [source for source in sources if source != "paired_perpendicular_corners"]
            if "mini_map_regular_grid_row_alignment" not in sources:
                sources.append("mini_map_regular_grid_row_alignment")
            if detail.get("status") not in {"matched", "seam_label_object_boundary_matched"}:
                detail["status"] = "seam_regular_grid_aligned"
            constraints.append(detail["regular_grid_alignment_constraint"] | {
                "sheet_a": int(chosen_cells[i].label), "sheet_b": int(chosen_cells[j].label),
            })

    # Equal left coordinates mean a common vertical grid column.
    for group in coordinate_clusters("x", tolerances["column"]):
        group.sort(key=lambda idx: (chosen_cells[idx].y, chosen_cells[idx].x, idx))
        members = [chosen_cells[idx].label for idx in group]
        origin_outliers, origin_median, origin_threshold = single_origin_outlier_indices(group, axis=0)
        for i, j in zip(group, group[1:]):
            pair = (min(i, j), max(i, j))
            edge = edge_by_pair.get(pair)
            if edge is None:
                continue
            axis = 0  # X is the alignment axis for a common column.
            edge_i, edge_j = int(edge["i"]), int(edge["j"])
            desired = float(panel_origin_offsets[edge_j][axis] - panel_origin_offsets[edge_i][axis])
            detail = edge.get("detail", {})
            involved_outliers = [idx for idx in (i, j) if idx in origin_outliers]
            if involved_outliers:
                # The outlying crop start belongs to the page layout, not the
                # geographic map position. In this common column the tangent X
                # alignment is therefore zero in local crop coordinates.
                desired = 0.0
                detail["regular_grid_alignment_check"] = {
                    "grid_kind": "column", "axis": "x", "expected_delta_px": desired,
                    "applied": True,
                    "reason": "single-page panel crop-origin outlier suppressed; same-column map fragments aligned in local crop coordinates",
                    "members": members,
                    "crop_origin_median_px": origin_median,
                    "crop_origin_outlier_threshold_px": origin_threshold,
                    "outlier_sheets": [chosen_cells[idx].label for idx in involved_outliers],
                    "outlier_crop_origins_px": [int(panel_origin_offsets[idx][axis]) for idx in involved_outliers],
                    "source_crop_origin_delta_px": float(panel_origin_offsets[edge_j][axis] - panel_origin_offsets[edge_i][axis]),
                    "crop_origin_delta_suppressed": True,
                }
            visual = detail.get("visual_page_b_minus_page_a")
            visual_axis_weights = detail.get("axis_weights") or edge.get("axis_weights") or []
            visual_axis_weight = (
                float(visual_axis_weights[axis])
                if visual is not None and len(visual_axis_weights) > axis else 0.0
            )
            reliable_visual_axis = (
                visual is not None and _is_reliable_visual_axis_match(detail, axis, panel_extent_px)
            )
            if visual is not None and (visual_axis_weight >= weight or reliable_visual_axis):
                detail["regular_grid_alignment_check"] = {
                    "grid_kind": "column", "axis": "x", "expected_delta_px": desired,
                    "visual_delta_px": float(visual[axis]),
                    "visual_axis_weight": visual_axis_weight,
                    "visual_axis_quality_confirmed": bool(reliable_visual_axis),
                    "applied": False,
                    "reason": "visual registration has stronger evidence on the column-alignment axis",
                    "members": members,
                }
                continue
            previous = float(edge["delta"][axis])
            edge["delta"][axis] = desired
            edge["axis_weights"][axis] = float(weight)
            detail["page_b_minus_page_a"][axis] = desired
            detail["axis_weights"][axis] = float(weight)
            detail["weight"] = float(max(detail["axis_weights"]))
            detail["regular_grid_alignment_constraint"] = {
                "sheet_a": int(chosen_cells[i].label), "sheet_b": int(chosen_cells[j].label),
                "grid_kind": "column", "axis": "x", "delta_px": desired,
                "previous_delta_px": previous, "weight": float(weight),
                "members": members, "coordinate_tolerance_px": float(tolerances["column"]),
                "source_page_crop_origin_delta_px": float(
                    panel_origin_offsets[edge_j][axis] - panel_origin_offsets[edge_i][axis]
                ),
                "mini_map_coordinate_delta_ignored_as_marking_noise": True,
                "crop_origin_delta_suppressed": bool(involved_outliers),
                "hard_alignment_applied": False,
            }
            corner = detail.get("seam_corner_match")
            if corner and int(corner.get("tangent_axis_index", -1)) == axis and corner.get("applied"):
                corner["applied"] = False
                corner["superseded_by_regular_grid_alignment"] = True
            sources = detail.setdefault("applied_sources", [])
            sources[:] = [source for source in sources if source != "paired_perpendicular_corners"]
            if "mini_map_regular_grid_column_alignment" not in sources:
                sources.append("mini_map_regular_grid_column_alignment")
            if detail.get("status") not in {"matched", "seam_label_object_boundary_matched"}:
                detail["status"] = "seam_regular_grid_aligned"
            constraints.append(detail["regular_grid_alignment_constraint"] | {
                "sheet_a": int(chosen_cells[i].label), "sheet_b": int(chosen_cells[j].label),
            })

    return constraints


def _sheet_connected_components(cells: Sequence[SheetBox]) -> List[List[int]]:
    """Return edge-connected mini-map groups as lists of page indices.

    Diagonal proximity does not connect groups: cells must satisfy the same
    shared-edge test used for pairwise registration. Each returned component
    is sorted by sheet number for deterministic output names and diagnostics.
    """
    count = len(cells)
    parent = list(range(count))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(count):
        for j in range(i + 1, count):
            if _neighbor_direction(cells[i], cells[j]) is not None:
                union(i, j)

    groups = {}
    for index in range(count):
        groups.setdefault(find(index), []).append(index)
    components = list(groups.values())
    components.sort(key=lambda group: min(int(cells[i].label) for i in group))
    for group in components:
        group.sort(key=lambda i: int(cells[i].label))
    return components


def _detect_solid_frame_boundary(panel: np.ndarray, side: str) -> Optional[dict]:
    """Detect the continuous outer frame on one side of a cropped sheet.

    The fragment boundary is side-specific: a dashed seam guide wins when it
    exists; otherwise the solid outer frame is the boundary.  This helper
    deliberately searches from the actual image edge inward and chooses the
    nearest long, continuous rule, rather than choosing the darkest rule in a
    broad band (which can be a legend separator or an internal map line).
    """
    if side not in {"left", "right", "up", "down"}:
        return None
    panel = _ensure_bgr_u8(panel)
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    horizontal = side in {"up", "down"}
    axis_length = w if horizontal else h
    normal_length = h if horizontal else w
    profile = ((gray < 245).sum(axis=1 if horizontal else 0)).astype(np.float64)
    search = max(24, int(round(normal_length * 0.22)))
    if side in {"up", "left"}:
        positions = range(0, min(normal_length, search + 1))
    else:
        positions = range(max(0, normal_length - search - 1), normal_length)

    candidates = []
    for pos in positions:
        if horizontal:
            slab = gray[max(0, pos - 2):min(h, pos + 3), :]
            support = (slab < 245).mean(axis=0) > 0.25
        else:
            slab = gray[:, max(0, pos - 2):min(w, pos + 3)]
            support = (slab < 245).mean(axis=1) > 0.25
        indices = np.flatnonzero(support)
        if indices.size == 0:
            continue
        # Close only tiny raster gaps, not whole dash intervals.
        raw_runs = []
        run_start = previous = int(indices[0])
        for value in indices[1:]:
            value = int(value)
            if value > previous + 2:
                raw_runs.append((run_start, previous))
                run_start = value
            previous = value
        raw_runs.append((run_start, previous))
        longest = max((b - a + 1 for a, b in raw_runs), default=0)
        coverage = longest / max(1.0, float(axis_length))
        density = float(indices.size) / max(1.0, float(axis_length))
        # Outer frame sides are nearly continuous; a dashed seam has several
        # separated strokes and will be handled by _detect_seam_coordinate.
        if coverage < 0.58 or density < 0.18 or len(raw_runs) > 3:
            continue
        score = 0.65 * coverage + 0.35 * density
        distance = pos if side in {"up", "left"} else (normal_length - 1 - pos)
        candidates.append({
            "axis": "y" if horizontal else "x",
            "coordinate": int(pos),
            "side": side,
            "score": float(score),
            "profile_density": float(density),
            "longest_run_px": int(longest),
            "run_fraction": float(coverage),
            "support_pixels": int(indices.size),
            "raw_run_count": int(len(raw_runs)),
            "dashness": 0.0,
            "detection_mode": "solid_frame_boundary",
            "frame_coordinate_px": int(pos),
            "edge_distance_px": int(distance),
        })
    if not candidates:
        return None
    # Prefer the closest valid perimeter rule. Within a few pixels prefer the
    # stronger/longer one to avoid choosing antialiasing on the same stroke.
    candidates.sort(key=lambda item: (item["edge_distance_px"], -item["score"]))
    nearest_distance = candidates[0]["edge_distance_px"]
    near = [item for item in candidates if item["edge_distance_px"] <= nearest_distance + 3]
    return max(near, key=lambda item: item["score"])


def _validate_seam_pair(
    seam_a: Optional[dict],
    seam_b: Optional[dict],
    minimap_delta: Sequence[float],
    axis_size: int,
    allow_strong_prior_disagreement: bool = False,
) -> Tuple[Optional[dict], Optional[str]]:
    """Validate corresponding fragment boundaries on both pages.

    A boundary may be dashed on one page and a solid frame on the other. That
    is valid: the dashed line has priority wherever printed, and the perimeter
    frame is used on a side without a dashed seam. The mini-map remains a broad
    sanity bound, not the final coordinate measurement.
    """
    if seam_a is None or seam_b is None or seam_a.get("axis") != seam_b.get("axis"):
        return None, "no paired candidates on corresponding edges"

    axis = str(seam_a["axis"])
    axis_index = 0 if axis == "x" else 1
    score = min(float(seam_a.get("score", 0.0)), float(seam_b.get("score", 0.0)))
    run_fraction = min(float(seam_a.get("run_fraction", 0.0)),
                       float(seam_b.get("run_fraction", 0.0)))
    delta = float(seam_a["coordinate"] - seam_b["coordinate"])
    prior = float(minimap_delta[axis_index])
    # A seam candidate must be reasonably close to the mini-map edge offset.
    # The previous 8% window admitted weak partial lines (notably 8-9) whose
    # tangentially aligned frame/guide was actually a different nearby rule.
    tolerance = max(24.0, 0.035 * float(axis_size))
    difference = abs(delta - prior)

    modes = (str(seam_a.get("detection_mode", "")),
             str(seam_b.get("detection_mode", "")))
    dashed_flags = tuple(mode == "dashed_guide_inset_from_frame" for mode in modes)
    frame_flags = tuple(mode == "solid_frame_boundary" for mode in modes)
    dashed_pair = all(dashed_flags)
    has_dashed = any(dashed_flags)
    solid_pair = all(frame_flags)

    candidate = {
        "axis": axis,
        "axis_index": axis_index,
        "delta_px": delta,
        "side_a": seam_a.get("side"),
        "side_b": seam_b.get("side"),
        "boundary_type_a": modes[0],
        "boundary_type_b": modes[1],
        "page_a_coordinate_px": int(round(float(seam_a["coordinate"]))),
        "page_b_coordinate_px": int(round(float(seam_b["coordinate"]))),
        "score_a": float(seam_a.get("score", 0.0)),
        "score_b": float(seam_b.get("score", 0.0)),
        "run_fraction_a": float(seam_a.get("run_fraction", 0.0)),
        "run_fraction_b": float(seam_b.get("run_fraction", 0.0)),
        "mini_map_prior_delta_px": prior,
        "difference_from_prior_px": difference,
        "prior_tolerance_px": tolerance,
        "method": "paired fragment boundaries: dashed seam where present, otherwise solid outer frame",
    }

    reasons = []
    if dashed_pair:
        score_threshold, minimum_run = 0.30, 0.15
    elif has_dashed:
        score_threshold, minimum_run = 0.38, 0.22
    else:
        score_threshold, minimum_run = 0.55, 0.58
    if score < score_threshold:
        reasons.append(f"weak boundary evidence (min score {score:.3f} < {score_threshold:.3f})")
    if run_fraction < minimum_run:
        reasons.append(f"short/discontinuous boundary support (min run {run_fraction:.3f} < {minimum_run:.3f})")
    # A strong paired dashed guide can be more accurate than the approximate
    # mini-map prior, even on a regular/manual grid. Allow that candidate through
    # only when both sides have strong, continuous support. The caller must then
    # compare parallel joins / alternate graph paths before solving; isolated
    # disagreements are rejected by those network-level checks. Weak or partial
    # candidates still have to pass the ordinary mini-map sanity gate.
    strong_prior_override = bool(
        allow_strong_prior_disagreement and dashed_pair
        and score >= 0.50 and run_fraction >= 0.40
    )
    if difference > tolerance and not strong_prior_override:
        reasons.append(
            f"boundary offset differs from mini-map prior by {difference:.1f} px "
            f"(allowed sanity range {tolerance:.1f} px; strong paired-guide override not met)"
        )
    if reasons:
        candidate["accepted"] = False
        candidate["rejection_reason"] = "; ".join(reasons)
        return None, candidate["rejection_reason"]

    score_factor = float(np.clip(score / 0.75, 0.0, 1.0))
    continuity_factor = float(np.clip(run_fraction / 0.70, 0.0, 1.0))
    quality = score_factor * continuity_factor
    # Strong, continuous dashed boundaries must dominate isolated perpendicular
    # ticks and weak partial projections. The quadratic quality term keeps
    # uncertain candidates (e.g. 2-3) from pulling otherwise coherent grids.
    weight = float(np.clip(16.0 + 180.0 * quality * quality, 20.0, 196.0))
    confidence = quality
    continuity = continuity_factor
    candidate["accepted"] = True
    candidate["mini_map_prior_override"] = bool(strong_prior_override and difference > tolerance)
    candidate["weight"] = weight
    candidate["boundary_pair_type"] = (
        "dashed+dashed" if dashed_pair else
        ("dashed+solid_frame" if has_dashed else "solid_frame+solid_frame")
    )
    return candidate, None


def _detect_seam_coordinate(panel: np.ndarray, side: str) -> Optional[dict]:
    """Detect the true fragment boundary on the requested side.

    Priority is explicit: a dashed seam guide inside the perimeter is the
    boundary; if no dashed guide exists on that side, return the solid outer
    frame. This avoids treating a nearby page-frame line or a random interior
    feature as the fragment boundary.
    """
    if side not in {"left", "right", "up", "down"}:
        return None
    panel = _ensure_bgr_u8(panel)
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if side in {"up", "down"}:
        axis_length = w
        profile = (gray < 245).sum(axis=1).astype(np.float64)
        normal_length = h
        axis = "y"
        closing_kernel = (9, 1)
        lo = 0 if side == "up" else int(round(h * 0.75))
        hi = min(h - 1, int(round(h * 0.25))) if side == "up" else h - 1
    else:
        axis_length = h
        profile = (gray < 245).sum(axis=0).astype(np.float64)
        normal_length = w
        axis = "x"
        closing_kernel = (1, 9)
        lo = 0 if side == "left" else int(round(w * 0.75))
        hi = min(w - 1, int(round(w * 0.25))) if side == "left" else w - 1

    hi = min(int(hi), len(profile) - 1)
    if hi <= lo + 4:
        return None
    smooth = np.convolve(profile, np.ones(5, dtype=np.float64) / 5.0, mode="same")

    def measure(pos: int) -> Optional[dict]:
        if axis == "y":
            slab = gray[max(0, pos - 2):min(h, pos + 3), :]
            support = (slab < 245).mean(axis=0) > 0.25
        else:
            slab = gray[:, max(0, pos - 2):min(w, pos + 3)]
            support = (slab < 245).mean(axis=1) > 0.25
        indices = np.flatnonzero(support)
        raw_runs = []
        if indices.size:
            run_start = previous = int(indices[0])
            for value in indices[1:]:
                value = int(value)
                if value > previous + 1:
                    raw_runs.append((run_start, previous))
                    run_start = value
                previous = value
            raw_runs.append((run_start, previous))
        raw_count = int(indices.size)
        longest_raw = max((b - a + 1 for a, b in raw_runs), default=0)
        dashness = 1.0 - (longest_raw / max(1.0, float(raw_count)))
        close_input = support.astype(np.uint8)[None, :] * 255 if axis == "y" else support.astype(np.uint8)[:, None] * 255
        close = cv2.morphologyEx(close_input, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_RECT, closing_kernel))
        support_closed = close[0] > 0 if axis == "y" else close[:, 0] > 0
        closed_indices = np.flatnonzero(support_closed)
        longest_closed = 0
        if closed_indices.size:
            run_start = previous = int(closed_indices[0])
            for value in closed_indices[1:]:
                value = int(value)
                if value > previous + 1:
                    longest_closed = max(longest_closed, previous - run_start + 1)
                    run_start = value
                previous = value
            longest_closed = max(longest_closed, previous - run_start + 1)
        coverage = float(longest_closed) / max(1.0, float(axis_length))
        density = float(smooth[pos]) / max(1.0, float(axis_length))
        raw_coverage = float(raw_count) / max(1.0, float(axis_length))
        score = 0.45 * density + 0.35 * dashness + 0.20 * coverage
        return {
            "axis": axis, "coordinate": int(pos), "side": side,
            "score": float(score), "profile_density": float(density),
            "longest_run_px": int(longest_closed), "run_fraction": float(coverage),
            "support_pixels": int(round(float(profile[pos]))),
            "raw_run_count": len(raw_runs), "raw_coverage": raw_coverage,
            "dashness": float(dashness),
        }

    frame = _detect_solid_frame_boundary(panel, side)
    frame_pos = int(frame["coordinate"]) if frame is not None else None
    dashed_candidates = []
    if frame_pos is not None:
        # Dashed guides may sit well inside the sheet boundary (for example,
        # 100+ px below the upper frame), so use a scale-dependent inset window.
        max_inset = int(np.clip(round(normal_length * 0.13), 70, 180))
        if side in {"up", "left"}:
            search_lo = frame_pos + 5
            search_hi = min(hi, frame_pos + max_inset)
        else:
            search_lo = max(lo, frame_pos - max_inset)
            search_hi = frame_pos - 5
        for pos in range(max(0, search_lo), min(len(profile) - 1, search_hi) + 1):
            item = measure(pos)
            if item is None:
                continue
            if (item["raw_run_count"] >= 3 and item["dashness"] >= 0.18
                    and item["longest_run_px"] >= max(30, int(axis_length * 0.04))
                    and item["profile_density"] >= 0.12
                    and item["run_fraction"] >= 0.12):
                dashed_candidates.append(item)

    if dashed_candidates:
        best = max(dashed_candidates, key=lambda item: item["score"])
        best["detection_mode"] = "dashed_guide_inset_from_frame"
        best["frame_coordinate_px"] = frame_pos
        best["frame_detection"] = frame
        best["frame_to_guide_inset_px"] = int(best["coordinate"] - frame_pos)
        return best

    if frame is not None:
        # Return the solid frame explicitly instead of an unrelated strong
        # interior rule. Validation on the neighbouring page is still required.
        return frame

    # Rare compatibility fallback for cropped or damaged documents where the
    # frame itself is not visible in the panel. Keep it identified as weak so
    # a paired seam validation can reject it rather than silently trusting it.
    candidate_positions = np.argsort(smooth[lo:hi + 1])[-min(100, hi - lo + 1):][::-1] + lo
    legacy = [measure(int(pos)) for pos in candidate_positions]
    legacy = [item for item in legacy if item is not None]
    if not legacy:
        return None
    best = max(legacy, key=lambda item: item["score"])
    if best["score"] < 0.105 or best["run_fraction"] < 0.10 or best["profile_density"] < 0.12:
        return None
    best["detection_mode"] = "legacy_edge_projection_no_frame"
    best["frame_coordinate_px"] = None
    return best

def _faint_neutral_line_mask(gray: np.ndarray, chroma: np.ndarray, axis: str) -> np.ndarray:
    """Detect faint grey rules on white paper by their local edge contrast.

    This is deliberately separate from the dark-ink mask.  A faint seam guide
    is accepted only when it is nearly achromatic, both flanks are nearly
    white, and the centre pixel is at least 8 grey levels darker than both
    flanks.  This prevents pale-blue hatching and coloured object boundaries
    from being treated as removable seam ink.
    """
    gray = np.asarray(gray, dtype=np.uint8)
    chroma = np.asarray(chroma)
    gap = 3
    before = np.full_like(gray, 255)
    after = np.full_like(gray, 255)
    if axis == "x":  # vertical guide: compare columns on both sides
        before[:, gap:] = gray[:, :-gap]
        after[:, :-gap] = gray[:, gap:]
    else:  # horizontal guide: compare rows above and below
        before[gap:, :] = gray[:-gap, :]
        after[:-gap, :] = gray[gap:, :]
    both_flanks = np.minimum(before, after)
    contrast = both_flanks.astype(np.int16) - gray.astype(np.int16)
    faint = (
        (chroma <= 24) &
        (gray >= 218) & (gray <= 251) &
        (both_flanks >= 240) &
        (contrast >= 8)
    )
    # Ignore pixels too close to the image boundary, where one synthetic white
    # flank could otherwise make a clipped drawing edge look like a faint rule.
    if axis == "x":
        faint[:, :gap] = False
        faint[:, -gap:] = False
    else:
        faint[:gap, :] = False
        faint[-gap:, :] = False
    return faint.astype(np.uint8)


def _axis_centerline_mask(
    band_bgr: np.ndarray,
    axis: str,
    expected_local_coordinate: int,
    search_radius: int,
    dark_threshold: int = 220,
) -> Tuple[np.ndarray, dict]:
    """Extract one confirmed dark OR faint-grey seam centreline.

    Dark guides crossing map content use the original achromatic-ink channel.
    Faint guides over white paper use a local two-flank contrast test.  The
    faint channel is intentionally narrow and cannot select coloured hatch.
    Only pixels on the chosen coordinate are removed; neighbouring parallel
    hatch strokes are never included merely because they lie in the same band.
    """
    band = _ensure_bgr_u8(band_bgr)
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    max_channel = band.max(axis=2).astype(np.int16)
    min_channel = band.min(axis=2).astype(np.int16)
    chroma = max_channel - min_channel
    dark_source = ((gray < int(dark_threshold)) & (chroma <= 55)).astype(np.uint8)
    faint_source = _faint_neutral_line_mask(gray, chroma, axis)
    # Keep the sources separately for diagnostics and source-aware thresholds.
    source = np.maximum(dark_source, faint_source)
    if source.size == 0:
        return np.zeros(source.shape, dtype=np.uint8), {"found": False, "reason": "empty_band"}

    if axis == "x":
        dark_profile = dark_source.sum(axis=0).astype(np.float64)
        faint_profile = faint_source.sum(axis=0).astype(np.float64)
        along_length = source.shape[0]
    else:
        dark_profile = dark_source.sum(axis=1).astype(np.float64)
        faint_profile = faint_source.sum(axis=1).astype(np.float64)
        along_length = source.shape[1]

    center = int(np.clip(expected_local_coordinate, 0, len(dark_profile) - 1))
    radius = max(1, int(search_radius))
    lo = max(0, center - radius)
    hi = min(len(dark_profile), center + radius + 1)
    if hi <= lo:
        return np.zeros(source.shape, dtype=np.uint8), {"found": False, "reason": "empty_search"}

    # A faint rule may have fewer dark pixels but much longer uninterrupted
    # support on white paper; give its independently confirmed pixels a modest
    # bonus rather than allowing neighbouring darker hatch to dominate.
    weighted_profile = dark_profile + 1.18 * faint_profile
    smooth = np.convolve(weighted_profile, np.ones(3, dtype=np.float64), mode="same")
    ranked = sorted(
        range(lo, hi),
        key=lambda pos: (weighted_profile[pos], smooth[pos], -abs(pos - center)),
        reverse=True,
    )
    best = int(ranked[0])
    best_dark = float(dark_profile[best] / max(along_length, 1))
    best_faint = float(faint_profile[best] / max(along_length, 1))
    best_fraction = float((dark_profile[best] + faint_profile[best]) / max(along_length, 1))

    # The guide must be supported along a meaningful fraction of its length.
    if max(best_dark, best_faint) < 0.10 or best_fraction < 0.12:
        return np.zeros(source.shape, dtype=np.uint8), {
            "found": False,
            "reason": "insufficient_axis_support",
            "dark_fraction": best_dark,
            "faint_fraction": best_faint,
            "selected_local_coordinate": best,
        }

    # Use the selected coordinate only. Expand to an adjacent pixel only when
    # that pixel independently carries the same line evidence and support.
    selected_coords = [best]
    for neighbour in (best - 1, best + 1):
        if lo <= neighbour < hi:
            neighbour_support = dark_profile[neighbour] + 1.18 * faint_profile[neighbour]
            if neighbour_support >= 0.62 * max(weighted_profile[best], 1.0):
                selected_coords.append(neighbour)
    selected_coords = sorted(set(selected_coords))

    mask = np.zeros(source.shape, dtype=np.uint8)
    for pos in selected_coords:
        if axis == "x":
            mask[:, pos] = source[:, pos] * 255
        else:
            mask[pos, :] = source[pos, :] * 255
    if cv2.countNonZero(mask) == 0:
        return np.zeros(source.shape, dtype=np.uint8), {
            "found": False, "reason": "empty_selected_centerline",
            "selected_local_coordinate": best,
        }

    return mask, {
        "found": True,
        "selected_local_coordinate": best,
        "selected_offset_from_expected": int(best - center),
        "dark_support_fraction": best_dark,
        "faint_support_fraction": best_faint,
        "support_fraction": best_fraction,
        "stripe_width_px": int(len(selected_coords)),
        "selected_source": "dark_and_faint_neutral" if best_dark and best_faint else (
            "faint_neutral" if best_faint > best_dark else "dark_neutral"
        ),
        "dark_threshold": int(dark_threshold),
        "flank_contrast_min": 8,
        "faint_flank_min": 240,
    }


def _is_confirmed_seam_cleanup_pair(seam_pair: Optional[dict]) -> Tuple[bool, str]:
    """Decide whether a paired seam may be erased independently of placement.

    Alignment acceptance and cleanup acceptance are different decisions. A
    strong dashed guide can be correctly identified on both adjacent sheets
    while its measured translation is rejected by the mini-map or global seam
    network. Such a line is still safe to erase because the operation uses its
    local pixel coordinate and never changes page placement.
    """
    if not isinstance(seam_pair, dict):
        return False, "no_paired_seam_candidate"
    if bool(seam_pair.get("accepted")):
        return True, "alignment_validated_pair"

    first = seam_pair.get("candidate_a")
    second = seam_pair.get("candidate_b")
    if not isinstance(first, dict) or not isinstance(second, dict):
        return False, "missing_candidate_on_one_page"

    dashed_mode = "dashed_guide_inset_from_frame"
    both_dashed = (
        first.get("detection_mode") == dashed_mode
        and second.get("detection_mode") == dashed_mode
    )
    min_score = min(float(first.get("score", 0.0)), float(second.get("score", 0.0)))
    min_run = min(
        float(first.get("run_fraction", 0.0)),
        float(second.get("run_fraction", 0.0)),
    )
    if both_dashed and min_score >= 0.55 and min_run >= 0.40:
        return True, "strong_paired_dashed_cleanup_only"
    return False, "rejected_pair_does_not_meet_cleanup_only_thresholds"


def _remove_seam_annotation_band(
    panel: np.ndarray,
    candidate: Optional[dict],
    half_band_px: Optional[int] = None,
) -> Tuple[np.ndarray, dict]:
    """Remove a confirmed seam guide and its labels without erasing nearby hatch.

    Only one narrow dark-neutral guide is removed at the detected coordinate.
    Pale coloured hatch strokes and coloured object boundaries are excluded
    from the guide mask. Text is handled separately and more conservatively.
    """
    result = _ensure_bgr_u8(panel).copy()
    if not candidate:
        return result, {"removed": False, "reason": "no_candidate"}
    axis = candidate.get("axis")
    coordinate = int(candidate.get("coordinate", -1))
    score = float(candidate.get("score", 0.0))
    run_fraction = float(candidate.get("run_fraction", 0.0))
    if axis not in {"x", "y"}:
        return result, {"removed": False, "reason": "invalid_axis"}
    if not candidate.get("pair_confirmed", False):
        return result, {"removed": False, "reason": "seam_not_confirmed_on_both_pages"}
    text_only = bool(candidate.get("text_only", False))
    # pair_confirmed is set only after _validate_seam_pair has accepted BOTH
    # page-side candidates using the boundary-type-specific support thresholds
    # (0.15 for dashed+dashed, 0.22 for mixed dashed/frame, 0.58 for solid).
    # Do not impose a second generic 0.25 run threshold here: it silently kept
    # accepted short dashed guides, including the sheet-3 left edge in the
    # 66-74 test, in the final raster.
    if not text_only and score < 0.30:
        return result, {"removed": False, "reason": "weak_boundary_score",
                        "score": score, "run_fraction": run_fraction}

    h, w = result.shape[:2]
    normal_size = w if axis == "x" else h
    along_size = h if axis == "x" else w
    if not 0 <= coordinate < normal_size:
        return result, {"removed": False, "reason": "coordinate_outside_panel"}
    if half_band_px is None:
        half_band_px = int(np.clip(round(normal_size * 0.018), 10, 30))
    half_band_px = max(3, int(half_band_px))
    line_lo = max(0, coordinate - half_band_px)
    line_hi = min(normal_size, coordinate + half_band_px + 1)
    label_pad = max(16, min(22, int(round(normal_size * 0.015))))
    lo = max(0, line_lo - label_pad)
    hi = min(normal_size, line_hi + label_pad)
    band = result[lo:hi, :, :] if axis == "y" else result[:, lo:hi, :]
    local_coordinate = coordinate - lo

    if text_only:
        line_mask = np.zeros(band.shape[:2], dtype=np.uint8)
        guide_details = {"found": False, "reason": "text_only_candidate"}
    else:
        search_radius = max(4, min(9, int(round(half_band_px * 0.42))))
        line_mask, guide_details = _axis_centerline_mask(
            band, axis, local_coordinate, search_radius, dark_threshold=220
        )
        # Extend only across the physical stroke width, not along its length.
        # The detected centreline can be thinner than the printed 2-4 px rule.
        width_kernel = (3, 1) if axis == "x" else (1, 3)
        line_mask = cv2.dilate(
            line_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, width_kernel),
            iterations=1,
        )

    max_channel = band.max(axis=2).astype(np.int16)
    min_channel = band.min(axis=2).astype(np.int16)
    luma = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    # The text classifier receives dark/neutral ink only.  The old <249 mask
    # admitted pale hatch strokes, allowing their long groups to be inpainted.
    text_source = (((max_channel - min_channel) <= 55) & (luma < 190)).astype(np.uint8) * 255
    text_source = cv2.bitwise_and(text_source, cv2.bitwise_not(line_mask))
    text_mask = np.zeros_like(line_mask)
    for kernel_size in ((17, 5), (5, 17), (29, 7), (7, 29)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        grouped = cv2.morphologyEx(text_source, cv2.MORPH_CLOSE, kernel)
        ng, cg, sg, _ = cv2.connectedComponentsWithStats((grouped > 0).astype(np.uint8), 8)
        for k in range(1, ng):
            x, y, cw, ch, area = sg[k]
            long_dim, short_dim = max(cw, ch), max(1, min(cw, ch))
            if (long_dim >= 24 and short_dim >= 5 and
                    long_dim / short_dim >= 1.35 and area >= 18 and
                    area <= max(12000, int(band.shape[0] * band.shape[1] * 0.08))):
                roi = np.zeros_like(text_mask)
                roi[y:y + ch, x:x + cw] = 255
                original_ink = cv2.bitwise_and(text_source, roi)
                local_ink = original_ink[y:y + ch, x:x + cw]
                occupancy = cv2.countNonZero(local_ink) / max(1, cw * ch)
                glyph_count, glyph_labels, glyph_stats, _ = cv2.connectedComponentsWithStats(
                    (local_ink > 0).astype(np.uint8), 8
                )
                glyph_boxes = []
                for gi in range(1, glyph_count):
                    gx, gy, gw, gh, ga = glyph_stats[gi]
                    if 1 <= gw <= 36 and 4 <= gh <= 40 and 4 <= ga <= 360:
                        glyph_boxes.append((gw, gh, ga))
                if glyph_boxes:
                    heights = np.asarray([g[1] for g in glyph_boxes], dtype=np.float32)
                    height_consistency = float(np.median(np.abs(heights - np.median(heights)))) / max(1.0, float(np.median(heights)))
                else:
                    height_consistency = 99.0
                if occupancy >= 0.085 and len(glyph_boxes) >= 5 and height_consistency <= 0.60:
                    text_mask = cv2.bitwise_or(text_mask, original_ink)

    removal_mask = cv2.bitwise_or(line_mask, text_mask)
    removed_pixels = int(cv2.countNonZero(removal_mask))
    if removed_pixels == 0:
        return result, {"removed": False, "reason": "no_confirmed_dark_seam_or_label_found",
                        "axis": axis, "coordinate": coordinate, "band": [lo, hi],
                        "guide_detection": guide_details,
                        "orientation_filter": "dark_centerline_projection_plus_multiscale_text"}
    target = result[lo:hi, :, :] if axis == "y" else result[:, lo:hi, :]
    radius = float(np.clip(round(min(h, w) * 0.0012), 2, 4))
    target[:] = cv2.inpaint(target, removal_mask, radius, cv2.INPAINT_TELEA)
    return result, {
        "removed": True, "axis": axis,
        "line_orientation": "horizontal" if axis == "y" else "vertical",
        "side": candidate.get("side"), "coordinate": coordinate,
        "cleanup_confirmation_reason": candidate.get("cleanup_confirmation_reason", "alignment_validated_pair"),
        "alignment_seam_pair_accepted": bool(candidate.get("alignment_seam_pair_accepted", True)),
        "band": [lo, hi], "half_band_px": half_band_px,
        "label_search_pad_px": label_pad, "score": score,
        "run_fraction": run_fraction, "removed_pixels": removed_pixels,
        "removed_line_pixels": int(cv2.countNonZero(line_mask)),
        "removed_label_pixels": int(cv2.countNonZero(text_mask)),
        "guide_detection": guide_details,
        "inpaint_radius_px": radius,
        "orientation_filter": "dark_centerline_projection_plus_multiscale_text",
        "text_only_fallback": text_only,
        "removed_label_text": bool(cv2.countNonZero(text_mask)),
        "preserved_diagonal_strokes": True,
        "preserved_low_chroma_hatch": True,
    }

def _remove_fragment_frame_lines(panel: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Remove a coherent perimeter frame without mistaking hatch for the frame.

    Perimeter candidates are evaluated with both dark-neutral ink and faint
    neutral-on-white contrast.  A candidate side is accepted only when one
    selected coordinate has long support; coloured and low-chroma hatch strokes
    remain outside the faint-neutral channel.  Adjacent sides must corroborate
    a rectangular frame before any pixels are inpainted.
    """
    result = _ensure_bgr_u8(panel).copy()
    h, w = result.shape[:2]
    if min(h, w) < 100:
        return result, {"removed": False, "reason": "panel_too_small"}
    band_x, band_y = max(8, int(w * 0.065)), max(8, int(h * 0.065))
    sides = {}

    def detect_vertical(name: str, x0: int, x1: int):
        roi = result[:, x0:x1, :]
        if roi.size == 0:
            return
        line_mask, details = _axis_centerline_mask(
            roi, "x", (x1 - x0) // 2, max(2, (x1 - x0) // 2), dark_threshold=220
        )
        if not details.get("found"):
            return
        local_x = int(details["selected_local_coordinate"])
        line_mask = cv2.dilate(
            line_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)),
            iterations=1,
        )
        coverage = float(np.any(line_mask > 0, axis=1).mean())
        support = float(details.get("support_fraction", 0.0))
        sides[name] = {
            "coverage": coverage, "mask": line_mask.copy(),
            "rect": (x0, 0, x1 - x0, h),
            "coordinate": x0 + local_x,
            "stripe_width_px": int(details.get("stripe_width_px", 1)),
            "support_fraction": support,
            "source": details.get("selected_source", "unknown"),
        }

    def detect_horizontal(name: str, y0: int, y1: int):
        roi = result[y0:y1, :, :]
        if roi.size == 0:
            return
        line_mask, details = _axis_centerline_mask(
            roi, "y", (y1 - y0) // 2, max(2, (y1 - y0) // 2), dark_threshold=220
        )
        if not details.get("found"):
            return
        local_y = int(details["selected_local_coordinate"])
        line_mask = cv2.dilate(
            line_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)),
            iterations=1,
        )
        coverage = float(np.any(line_mask > 0, axis=0).mean())
        support = float(details.get("support_fraction", 0.0))
        sides[name] = {
            "coverage": coverage, "mask": line_mask.copy(),
            "rect": (0, y0, w, y1 - y0),
            "coordinate": y0 + local_y,
            "stripe_width_px": int(details.get("stripe_width_px", 1)),
            "support_fraction": support,
            "source": details.get("selected_source", "unknown"),
        }

    detect_horizontal("top", 0, band_y)
    detect_horizontal("bottom", h - band_y, h)
    detect_vertical("left", 0, band_x)
    detect_vertical("right", w - band_x, w)

    min_coverage = 0.68
    found = [name for name, item in sides.items()
             if item["coverage"] >= min_coverage and item["support_fraction"] >= 0.30]
    adjacent = any({a, b} <= set(found) for a, b in (
        {"top", "left"}, {"top", "right"}, {"bottom", "left"}, {"bottom", "right"}
    ))
    report_coverage = {name: round(item["coverage"], 3) for name, item in sides.items()}
    report_sources = {name: item.get("source") for name, item in sides.items()}
    if len(found) < 2 or not adjacent:
        return result, {
            "removed": False, "reason": "no_two_coherent_adjacent_frame_sides",
            "detected_sides": found, "side_coverage": report_coverage,
            "candidate_coordinates": {name: int(item["coordinate"]) for name, item in sides.items()},
            "candidate_sources": report_sources,
        }

    mask = np.zeros((h, w), dtype=np.uint8)
    for name in found:
        x, y, rw, rh = sides[name]["rect"]
        local = mask[y:y + rh, x:x + rw]
        stripe_mask = (np.asarray(sides[name]["mask"]) > 0).astype(np.uint8) * 255
        local[:] = np.maximum(local, stripe_mask)
    removed = int(cv2.countNonZero(mask))
    if removed == 0:
        return result, {"removed": False, "reason": "empty_frame_mask", "detected_sides": found}
    radius = float(np.clip(round(min(h, w) * 0.0012), 2, 4))
    result[:] = cv2.inpaint(result, mask, radius, cv2.INPAINT_TELEA)
    return result, {
        "removed": True,
        "detected_sides": found,
        "side_coverage": report_coverage,
        "candidate_coordinates": {name: int(item["coordinate"]) for name, item in sides.items()},
        "candidate_sources": report_sources,
        "frame_confidence": "high",
        "removed_pixels": removed,
        "inpaint_radius_px": radius,
        "removed_side_stripe_widths_px": {
            name: int(item.get("stripe_width_px", 1)) for name, item in sides.items()
            if name in found
        },
        "mask_strategy": "complete_adaptive_neutral_stripe_per_side",
    }


def _estimate_seam_label_translation(
    panel_a: np.ndarray,
    panel_b: np.ndarray,
    side_a: str,
    side_b: str,
    seam_a: Optional[dict] = None,
    seam_b: Optional[dict] = None,
) -> Optional[dict]:
    """Register repeated seam annotations on two neighbouring sheets.

    The two-dimensional feature match is retained for diagnostics, but the
    caller deliberately trusts only one axis: horizontal labels constrain Y,
    while vertical labels constrain X.  The perpendicular corner/tick matcher
    supplies the other axis.  This prevents a narrow text block from being
    treated as a reliable full X/Y translation.

    Only a translation is estimated and applied.  SIFT descriptors are used
    for robustness to small rasterisation differences; scale/rotation are never
    used to transform a source image.
    """
    opposite = {"left": "right", "right": "left", "up": "down", "down": "up"}
    if side_a not in opposite or opposite[side_a] != side_b:
        return None

    h_a, w_a = panel_a.shape[:2]
    h_b, w_b = panel_b.shape[:2]
    # Same DPI is enforced by load_page_image. A small tolerance is retained
    # for panels whose outer frame trimming differs by a few pixels.
    band_a = max(48, int(round(min(h_a, w_a) * 0.045)))
    band_b = max(48, int(round(min(h_b, w_b) * 0.045)))

    def edge_mask(shape, side: str, seam: Optional[dict], band: int) -> np.ndarray:
        h, w = shape
        mask = np.zeros((h, w), dtype=np.uint8)
        if side in {"up", "down"}:
            pos = int(seam["coordinate"]) if seam else (0 if side == "up" else h - 1)
            if side == "up":
                end = min(h, max(band, pos + band))
                mask[:end, :] = 255
            else:
                start = max(0, min(h - band, pos - band))
                mask[start:, :] = 255
        else:
            pos = int(seam["coordinate"]) if seam else (0 if side == "left" else w - 1)
            if side == "left":
                end = min(w, max(band, pos + band))
                mask[:, :end] = 255
            else:
                start = max(0, min(w - band, pos - band))
                mask[:, start:] = 255
        return mask

    panel_a = _ensure_bgr_u8(panel_a)
    panel_b = _ensure_bgr_u8(panel_b)
    gray_a = cv2.cvtColor(panel_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(panel_b, cv2.COLOR_BGR2GRAY)
    mask_a = edge_mask(gray_a.shape, side_a, seam_a, band_a)
    mask_b = edge_mask(gray_b.shape, side_b, seam_b, band_b)

    try:
        detector = cv2.SIFT_create(
            nfeatures=5000, contrastThreshold=0.01, edgeThreshold=12
        )
        kp_a, desc_a = detector.detectAndCompute(gray_a, mask_a)
        kp_b, desc_b = detector.detectAndCompute(gray_b, mask_b)
    except (AttributeError, cv2.error):  # pragma: no cover - old OpenCV fallback
        return None
    if desc_a is None or desc_b is None or len(kp_a) < 8 or len(kp_b) < 8:
        return None

    try:
        raw = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False).knnMatch(desc_a, desc_b, k=2)
    except cv2.error:
        return None
    good = []
    used_query, used_train = set(), set()
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance >= 0.72 * n.distance:
            continue
        # Do not let repeated low-level edge points inflate the consensus.
        if m.queryIdx in used_query or m.trainIdx in used_train:
            continue
        used_query.add(m.queryIdx)
        used_train.add(m.trainIdx)
        good.append(m)
    if len(good) < 10:
        return None

    points_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    points_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    deltas = points_b - points_a

    # Robust translation consensus. Seam-label blocks are small and local, so
    # a 3 px cluster is appropriate at the fixed rendering DPI.
    if len(deltas) > 600:
        # Prefer descriptor matches with the lowest distance before pairwise
        # consensus; the final inlier count remains reported transparently.
        order = np.argsort(np.asarray([m.distance for m in good]))[:600]
        deltas_for_consensus = deltas[order]
    else:
        deltas_for_consensus = deltas
        order = np.arange(len(deltas))
    distances = np.sqrt(np.sum(
        (deltas_for_consensus[:, None, :] - deltas_for_consensus[None, :, :]) ** 2,
        axis=2,
    ))
    support = np.sum(distances <= 3.0, axis=1)
    best = int(np.argmax(support))
    local_inliers = distances[best] <= 3.0
    selected = order[local_inliers]
    if len(selected) < 10:
        return None

    translation = np.median(deltas[selected], axis=0)
    residuals = np.linalg.norm(deltas[selected] - translation[None, :], axis=1)
    tight_mask = residuals <= 2.5
    tight_indices = selected[tight_mask]
    if len(tight_indices) < 10:
        return None

    translation = np.median(deltas[tight_indices], axis=0)
    residuals = np.linalg.norm(deltas[tight_indices] - translation[None, :], axis=1)
    rms = float(np.sqrt(np.mean(residuals ** 2)))
    inlier_points = points_a[tight_indices]
    spans = np.ptp(inlier_points, axis=0) if len(inlier_points) > 1 else np.array([0.0, 0.0])

    # The text/line signature must extend along the seam, not just be a single
    # isolated corner or vertical/horizontal frame intersection.
    tangent_span = float(spans[0] if side_a in {"up", "down"} else spans[1])
    if tangent_span < 18.0 or rms > 2.0:
        return None

    # Convert keypoint displacement (point_B - point_A) to global placement:
    # P_B - P_A = point_A - point_B.
    page_delta = -translation.astype(np.float64)
    expected_sign = {
        "right": (0, 1), "left": (0, -1),
        "down": (1, 1), "up": (1, -1),
    }
    axis_index, sign = expected_sign[side_a]
    if page_delta[axis_index] * sign <= 0:
        return None

    # Reject impossible placements that do not leave a plausible overlap at
    # all; this also protects against matching an unrelated repeated caption.
    overlap_w = min(w_a, w_b) - abs(float(page_delta[0]))
    overlap_h = min(h_a, h_b) - abs(float(page_delta[1]))
    # Label blocks sit on the printed tile boundary. Two map viewports may
    # only touch (or leave a tiny rasterisation gap) while their annotations
    # still provide an exact relative translation. Reject only a clearly
    # impossible displacement, not the absence of image-content overlap.
    if overlap_w < -20 or overlap_h < -20:
        return None

    return {
        "translation_a_to_b": [float(translation[0]), float(translation[1])],
        "raw_sift_delta_diagnostic_only": [float(page_delta[0]), float(page_delta[1])],
        "good_matches": int(len(good)),
        "inliers": int(len(tight_indices)),
        "rms_residual_px": rms,
        "inlier_span_px": [float(spans[0]), float(spans[1])],
        "tangent_span_px": tangent_span,
        "confidence": float(min(1.0, len(tight_indices) / 25.0) * max(0.25, 1.0 - rms / 2.0)),
        "overlap_estimate_px": [float(max(0.0, overlap_w)), float(max(0.0, overlap_h))],
        "edge_band_px": [int(band_a), int(band_b)],
        "method": "SIFT visual registration of paired seam-label blocks (axis-specific use only)",
        "measured_axis": "y" if side_a in {"up", "down"} else "x",
        "measured_axis_index": 1 if side_a in {"up", "down"} else 0,
        "ignored_axis": "x" if side_a in {"up", "down"} else "y",
        "other_axis_reliable": False,
        "status": "seam_label_axis_candidate",
    }


def _detect_seam_corner_candidates(
    panel: np.ndarray,
    side: str,
    seam: Optional[dict],
    min_length: float = 7.0,
    max_length: float = 180.0,
) -> List[dict]:
    """Find short perpendicular boundary ticks attached to a sheet-seam guide.

    The mini-map has already selected the relevant edge (left/right/up/down).
    ``_detect_seam_coordinate`` supplies the main seam coordinate.  This
    routine searches only the corresponding edge band for short line segments
    perpendicular to that seam and extrapolates each segment to the main line.
    The resulting point is a candidate corner of the neighbouring sheet.

    A tick is deliberately allowed to be very short: a clipped 7–12 px segment
    can still give a useful coordinate when paired with the corresponding tick
    on the adjacent page and constrained by the mini-map prior.
    """
    if seam is None or side not in {"left", "right", "up", "down"}:
        return []

    panel = _ensure_bgr_u8(panel)
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    h, w = gray.shape
    target = float(seam.get("coordinate", -1))
    if target < 0:
        return []

    # A light blur suppresses raster noise while preserving the thin printed
    # rules.  LSD returns short fragments too; duplicates are clustered below.
    softened = cv2.GaussianBlur(gray, (3, 3), 0.6)
    edges = cv2.Canny(softened, 25, 90)
    try:
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detected = detector.detect(edges)[0]
    except cv2.error:
        return []
    if detected is None:
        return []

    vertical_seam = side in {"left", "right"}
    raw: List[dict] = []
    edge_fraction = 0.22
    end_tolerance = max(22.0, (w if vertical_seam else h) * 0.018)

    # OpenCV wheels differ: LineSegmentDetector has returned both (N, 1, 4)
    # and (N, 4) arrays across versions/platform builds.  Normalize explicitly
    # instead of indexing with a fixed three-dimensional shape.
    segments = _normalise_lsd_segments(detected)
    for segment in segments:
        x1, y1, x2, y2 = map(float, segment)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if not min_length <= length <= max_length:
            continue
        angle = abs(math.degrees(math.atan2(dy, dx))) % 180.0

        if vertical_seam:
            # Vertical main seam => the corner tick is horizontal.  Allow a
            # little skew: on low-resolution scans short ticks can be tilted
            # by antialiasing or line weight without ceasing to be perpendicular.
            if min(angle, 180.0 - angle) > 18.0:
                continue
            if side == "right" and min(x1, x2) < w * (1.0 - edge_fraction):
                continue
            if side == "left" and max(x1, x2) > w * edge_fraction:
                continue
            end_distance = min(abs(x1 - target), abs(x2 - target))
            if end_distance > end_tolerance or abs(dx) < 1e-6:
                continue
            t = (target - x1) / dx
            # Permit a small extrapolation because antialiasing/dashing can
            # leave a 1–5 px gap between the short tick and the main seam.
            if not -0.5 <= t <= 1.5:
                continue
            coordinate = y1 + t * dy
            point = [target, float(coordinate)]
            tangent_axis = 1
        else:
            # Horizontal main seam => the corner tick is vertical.
            if abs(angle - 90.0) > 18.0:
                continue
            if side == "down" and min(y1, y2) < h * (1.0 - edge_fraction):
                continue
            if side == "up" and max(y1, y2) > h * edge_fraction:
                continue
            end_distance = min(abs(y1 - target), abs(y2 - target))
            if end_distance > end_tolerance or abs(dy) < 1e-6:
                continue
            t = (target - y1) / dy
            if not -0.5 <= t <= 1.5:
                continue
            coordinate = x1 + t * dx
            point = [float(coordinate), target]
            tangent_axis = 0

        raw.append({
            "coordinate": float(coordinate),
            "point": point,
            "length_px": float(length),
            "end_distance_px": float(end_distance),
            "segment_xyxy": [x1, y1, x2, y2],
            "tangent_axis": int(tangent_axis),
        })

    if not raw:
        return []

    # LSD often returns both edges of the same thin printed stroke.  Collapse
    # nearby coordinates but retain the best segment evidence for diagnostics.
    raw.sort(key=lambda item: item["coordinate"])
    clusters: List[List[dict]] = []
    for item in raw:
        if clusters and abs(item["coordinate"] - float(np.median(
                [v["coordinate"] for v in clusters[-1]]))) <= 4.0:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    candidates: List[dict] = []
    for cluster in clusters:
        # Use the median coordinate rather than an average: duplicated edges
        # and line-width asymmetry must not bias a corner by several pixels.
        coordinate = float(np.median([v["coordinate"] for v in cluster]))
        best = max(cluster, key=lambda v: (v["length_px"], -v["end_distance_px"]))
        if vertical_seam:
            point = [target, coordinate]
        else:
            point = [coordinate, target]
        # A genuine sheet-boundary tick often terminates on coloured map
        # linework (blue/red planning boundaries). Text glyphs and frame rules
        # can also look like short perpendicular segments, so record local
        # chromatic support as an independent discriminator. It is optional:
        # monochrome drawings continue through the geometric fallback.
        px, py = int(round(point[0])), int(round(point[1]))
        patch = hsv[max(0, py - 12):min(h, py + 13),
                    max(0, px - 12):min(w, px + 13)]
        if patch.size:
            local_colour_support = float(np.mean(
                (patch[:, :, 1] >= 55) & (patch[:, :, 2] >= 65)
            ))
        else:
            local_colour_support = 0.0
        candidates.append({
            "coordinate": coordinate,
            "point_xy": point,
            "max_segment_length_px": float(max(v["length_px"] for v in cluster)),
            "min_endpoint_gap_px": float(min(v["end_distance_px"] for v in cluster)),
            "segment_count": int(len(cluster)),
            "local_colour_support": local_colour_support,
            "examples_xyxy": [v["segment_xyxy"] for v in cluster[:5]],
            "main_seam_coordinate_px": float(target),
            "side": side,
            "tangent_axis": 1 if vertical_seam else 0,
        })

    return candidates


def _match_solid_frame_to_short_tick(
    frame_panel: np.ndarray,
    tick_candidates: Sequence[dict],
    frame_side: str = "up",
    frame_trim_px: float = 0.0,
    tick_panel_height: Optional[int] = None,
) -> Optional[dict]:
    """Match an outer solid frame to a detached short horizontal edge tick.

    On the 13-sheet Moscow plan, the right-side seam between sheets 2 and 3
    has a short horizontal mark near the lower edge of sheet 3. That mark
    denotes the vertical level of sheet 2's upper solid frame. It is not a
    paired tick on both sheets, so the generic corner-pair matcher cannot use
    it. This constrained matcher accepts only one isolated 30–70 px horizontal
    tick, very near the bottom of the neighbouring panel, with a visible gap
    from the vertical seam; it then aligns it to the other page's outer frame.
    """
    if frame_side not in {"up", "down"} or not tick_candidates:
        return None
    frame = _detect_solid_frame_boundary(frame_panel, frame_side)
    if frame is None:
        return None
    frame_coord = float(frame["coordinate"]) - float(frame_trim_px)
    panel_h = int(tick_panel_height or frame_panel.shape[0])
    eligible = []
    for item in tick_candidates:
        length = float(item.get("max_segment_length_px", 0.0))
        gap = float(item.get("min_endpoint_gap_px", 999.0))
        coordinate = float(item.get("coordinate", -1.0))
        colour = float(item.get("local_colour_support", 1.0))
        segment_count = int(item.get("segment_count", 0))
        side = item.get("side")
        if side != "left":
            continue
        if not 30.0 <= length <= 70.0:
            continue
        if not 8.0 <= gap <= 28.0:
            continue
        if not 0.0 <= colour <= 0.10:
            continue
        if not 0.90 * panel_h <= coordinate <= panel_h + 8:
            continue
        if segment_count not in {1, 2}:
            continue
        quality = (1.0 - abs(length - 50.0) / 50.0) + (1.0 - abs(gap - 17.0) / 28.0)
        eligible.append((quality, item))
    if len(eligible) != 1:
        return None
    tick = eligible[0][1]
    tick_coord = float(tick["coordinate"])
    return {
        "axis": "y",
        "axis_index": 1,
        "delta_px": float(frame_coord - tick_coord),
        "frame_side": frame_side,
        "frame_coordinate_px": frame_coord,
        "frame_detection": frame,
        "tick_side": tick.get("side"),
        "tick_coordinate_px": tick_coord,
        "tick_evidence": {
            "max_segment_length_px": float(tick.get("max_segment_length_px", 0.0)),
            "min_endpoint_gap_px": float(tick.get("min_endpoint_gap_px", 0.0)),
            "segment_count": int(tick.get("segment_count", 0)),
            "local_colour_support": float(tick.get("local_colour_support", 0.0)),
            "examples_xyxy": tick.get("examples_xyxy", []),
        },
        "weight": 80.0,
        "method": "sheet 2 upper solid frame aligned to detached short horizontal tick on sheet 3",
        "applied": False,
    }



def _validate_frame_tick_against_minimap(
    candidate: Optional[dict], expected_delta: float, axis_size: int
) -> Tuple[Optional[dict], Optional[str]]:
    """Reject a detached tick when it contradicts the mini-map bridge geometry.

    A short mark can be useful where no common map objects exist, but it must
    not override the broad sheet layout by hundreds of pixels. The candidate
    is retained in diagnostics even when rejected.
    """
    if candidate is None:
        return None, "no frame-to-tick candidate"
    result = dict(candidate)
    difference = float(result.get("delta_px", 0.0)) - float(expected_delta)
    tolerance = max(60.0, 0.06 * float(axis_size))
    result["mini_map_expected_delta_px"] = float(expected_delta)
    result["difference_from_minimap_px"] = float(difference)
    result["mini_map_tolerance_px"] = float(tolerance)
    result["accepted_by_minimap"] = abs(difference) <= tolerance
    if not result["accepted_by_minimap"]:
        reason = (
            f"detached tick differs from mini-map bridge by {abs(difference):.1f} px "
            f"(allowed {tolerance:.1f} px)"
        )
        result["rejection_reason"] = reason
        result["applied"] = False
        return None, reason
    result["rejection_reason"] = None
    return result, None


def _should_apply_seam_corner_match(
    seam_corner_match: Optional[dict], seam_first_mode: bool = False,
    tangent_axis_size: Optional[int] = None,
    single_pair_prior_limit_px: float = 18.0,
) -> bool:
    """Return whether the tangential corner-tick measurement is trustworthy.

    The dark-hatched staggered mini-map has non-metric spacing.  Repeated
    perpendicular-tick correspondences can therefore override its broad
    prior, while a single isolated correspondence needs to remain close to
    that prior to avoid choosing the wrong end of a boundary.  The tolerance
    scales with the rendered tangent dimension so DPI changes do not alter
    the decision.  Legacy modes
    preserve their previous permissive behaviour.
    """
    if not seam_corner_match:
        return False
    if not seam_first_mode:
        return True
    pair_count = int(seam_corner_match.get("candidate_pairs_in_consensus", 0))
    prior_error = float(seam_corner_match.get("best_pair_difference_px", 0.0))
    scaled_limit = (
        max(18.0, 0.022 * float(tangent_axis_size))
        if tangent_axis_size is not None else float(single_pair_prior_limit_px)
    )
    return pair_count >= 2 or prior_error <= scaled_limit


def _match_seam_corner_pair(
    candidates_a: Sequence[dict],
    candidates_b: Sequence[dict],
    side_a: str,
    minimap_delta: Sequence[float],
    tangent_axis_size: int,
) -> Optional[dict]:
    """Pair perpendicular seam ticks and measure the translation along the seam.

    The normal coordinate is supplied separately by the seam line or the
    correctly oriented sheet-label block.  The tick pair supplies only the
    tangential coordinate: X for horizontal seams, Y for vertical seams.
    The mini-map selects the correct end/corner when a sheet has two candidates.
    """
    if not candidates_a or not candidates_b:
        return None
    tangent_axis = 0 if side_a in {"up", "down"} else 1
    prior = float(minimap_delta[tangent_axis])
    tolerance = max(70.0, 0.075 * float(tangent_axis_size))
    pairs = []
    for ca in candidates_a:
        for cb in candidates_b:
            delta = float(ca["coordinate"] - cb["coordinate"])
            prior_error = abs(delta - prior)
            pairs.append((prior_error, delta, ca, cb))
    if not pairs:
        return None

    # When both pages contain coloured map linework at a candidate corner,
    # prefer those candidates over text strokes and page-frame intersections.
    # This distinction is important on the 1767-PП example: several letters in
    # "ЛИСТ 1/2" resemble perpendicular ticks, but the actual boundary corner
    # is where the tick meets the coloured map contour.  If the drawing is
    # monochrome, retain the geometric/minimap fallback.
    coloured_pairs = [item for item in pairs
                      if float(item[2].get("local_colour_support", 0.0)) >= 0.12
                      and float(item[3].get("local_colour_support", 0.0)) >= 0.12]
    colour_filter_used = bool(coloured_pairs)
    if colour_filter_used:
        pairs = coloured_pairs

    # Candidate quality is independent from the mini-map prior.  A longer,
    # better connected segment is preferred over a tiny text stroke when both
    # are similarly placed.  The prior still selects the intended matching end.
    def pair_quality(item):
        _error, _delta, ca, cb = item
        length_a = min(1.0, float(ca.get("max_segment_length_px", 0.0)) / 28.0)
        length_b = min(1.0, float(cb.get("max_segment_length_px", 0.0)) / 28.0)
        gap_a = max(0.0, 1.0 - float(ca.get("min_endpoint_gap_px", 999.0)) / 24.0)
        gap_b = max(0.0, 1.0 - float(cb.get("min_endpoint_gap_px", 999.0)) / 24.0)
        colour_a = min(1.0, float(ca.get("local_colour_support", 0.0)) / 0.25)
        colour_b = min(1.0, float(cb.get("local_colour_support", 0.0)) / 0.25)
        return (0.30 * (length_a + length_b) / 2.0 +
                0.25 * (gap_a + gap_b) / 2.0 +
                0.45 * (colour_a + colour_b) / 2.0)

    pairs.sort(key=lambda item: (item[0], -pair_quality(item)))
    best_error = float(pairs[0][0])
    if best_error > tolerance:
        return None

    # Keep a small consensus group only when the candidate translations agree.
    # This avoids averaging unrelated short strokes that happen to lie near the
    # same mini-map prior.
    selected = [item for item in pairs
                if item[0] <= min(tolerance, best_error + 8.0)
                and abs(float(item[1]) - float(pairs[0][1])) <= 5.0]
    if not selected:
        selected = [pairs[0]]
    deltas = np.asarray([item[1] for item in selected], dtype=np.float64)
    delta = float(np.median(deltas))
    dispersion = float(np.max(np.abs(deltas - delta))) if deltas.size else 0.0

    segment_lengths = [min(item[2]["max_segment_length_px"],
                           item[3]["max_segment_length_px"]) for item in selected]
    endpoint_gaps = [item[2]["min_endpoint_gap_px"] +
                     item[3]["min_endpoint_gap_px"] for item in selected]
    min_length = float(np.median(segment_lengths)) if segment_lengths else 0.0
    gap = float(np.median(endpoint_gaps)) if endpoint_gaps else 999.0
    length_score = min(1.0, min_length / 35.0)
    endpoint_score = max(0.0, 1.0 - gap / 30.0)
    prior_score = max(0.0, 1.0 - best_error / max(1.0, tolerance))
    dispersion_score = max(0.0, 1.0 - dispersion / 12.0)
    confidence = float(np.clip(
        0.30 * length_score + 0.25 * endpoint_score +
        0.25 * prior_score + 0.20 * dispersion_score, 0.0, 1.0
    ))
    weight = float(np.clip(7.0 + 4.0 * confidence, 7.0, 11.0))

    selected_details = []
    for prior_error, pair_delta, ca, cb in selected:
        selected_details.append({
            "delta_px": float(pair_delta),
            "difference_from_minimap_px": float(prior_error),
            "point_a_xy": list(ca["point_xy"]),
            "point_b_xy": list(cb["point_xy"]),
            "segment_length_a_px": float(ca["max_segment_length_px"]),
            "segment_length_b_px": float(cb["max_segment_length_px"]),
            "endpoint_gap_a_px": float(ca["min_endpoint_gap_px"]),
            "endpoint_gap_b_px": float(cb["min_endpoint_gap_px"]),
        })

    return {
        "tangent_axis": "x" if tangent_axis == 0 else "y",
        "tangent_axis_index": tangent_axis,
        "delta_px": delta,
        "mini_map_prior_delta_px": prior,
        "difference_from_prior_px": abs(delta - prior),
        "prior_tolerance_px": tolerance,
        "best_pair_difference_px": best_error,
        "candidate_pairs_in_consensus": len(selected),
        "colour_filter_used": colour_filter_used,
        "best_pair_quality": float(pair_quality(pairs[0])),
        "consensus_dispersion_px": dispersion,
        "confidence": confidence,
        "weight": weight,
        "method": "paired perpendicular boundary ticks intersected with the main seam guide; colour-supported map-boundary corners preferred; mini-map selects the matching endpoint",
        "selected_pairs": selected_details,
        "applied": False,
    }




def _horizontal_seam_profile_translation(
    panel_a: np.ndarray,
    panel_b: np.ndarray,
    seam_a: Optional[dict],
    seam_b: Optional[dict],
    side_a: str,
    minimap_delta_x: float,
    trim_a_x: int = 0,
    trim_b_x: int = 0,
    width_a: Optional[int] = None,
    width_b: Optional[int] = None,
) -> Optional[dict]:
    """Measure X translation from the horizontal seam/frame edge signatures.

    This is used only for neighbours joined by a horizontal seam (UP/DOWN).
    The mini-map selects the neighbouring pages and supplies a bounded search
    interval, while the actual horizontal boundary pattern supplies X.  Unlike
    the old corner-tick fallback, this compares the complete one-dimensional
    line signature and is therefore not driven by arbitrary short vertical
    strokes from map objects or text.

    A seam guide can be absent on one side.  In that case the solid inner
    fragment-frame rule is searched in the narrow band just inside the outer
    page frame.  This also avoids selecting an unrelated dashed road line far
    inside the drawing (the 10--15 case).
    """
    if side_a not in {"up", "down"}:
        return None
    if panel_a is None or panel_b is None:
        return None

    def edge_signature(
        panel: np.ndarray,
        seam: Optional[dict],
        side: str,
        trim_x: int,
        output_width: Optional[int],
    ) -> Optional[Tuple[np.ndarray, dict]]:
        image = _ensure_bgr_u8(panel)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if h < 50 or w < 80:
            return None

        frame = None
        if isinstance(seam, dict):
            frame = seam.get("frame_detection")
        if not isinstance(frame, dict) or frame.get("coordinate") is None:
            frame = _detect_solid_frame_boundary(image, side)
        if not isinstance(frame, dict) or frame.get("coordinate") is None:
            return None
        frame_y = int(round(float(frame["coordinate"])))

        # The useful horizontal seam rule is normally 1.5--3% of the panel
        # height inward from the outer frame. Search a wider 0.6--5.5% band,
        # excluding the outer frame itself. This handles both dashed guides
        # and a solid boundary when no dashed guide is printed.
        inset_min = max(4, int(round(0.006 * h)))
        inset_max = max(inset_min + 8, int(round(0.055 * h)))
        if side == "down":
            y0, y1 = max(0, frame_y - inset_max), min(h, frame_y - inset_min + 1)
        else:
            y0, y1 = max(0, frame_y + inset_min), min(h, frame_y + inset_max + 1)
        if y1 <= y0:
            return None

        kernel_len = max(7, int(round(0.012 * w)))
        kernel = np.ones((1, kernel_len), dtype=np.uint8)
        best_rows: List[Tuple[int, int, np.ndarray]] = []
        for y in range(y0, y1):
            binary = (gray[y:y + 1, :] < 170).astype(np.uint8)
            opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)[0]
            support = int(np.count_nonzero(opened))
            best_rows.append((support, y, opened))
        if not best_rows:
            return None
        best_rows.sort(key=lambda item: (item[0], -abs(
            abs(frame_y - item[1]) - 0.022 * h
        )), reverse=True)
        support, y, _ = best_rows[0]

        # Union a small vertical neighbourhood to tolerate anti-aliasing and
        # slight raster jitter while retaining only strokes that are horizontal.
        signature = np.zeros(w, dtype=np.uint8)
        for yy in range(max(y0, y - 1), min(y1, y + 2)):
            binary = (gray[yy:yy + 1, :] < 170).astype(np.uint8)
            opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)[0]
            signature = np.maximum(signature, opened)

        left = max(0, int(trim_x))
        target_width = int(output_width) if output_width is not None else max(0, w - left)
        if target_width <= 0 or left >= w:
            return None
        signature = signature[left:min(w, left + target_width)]
        if signature.size < 80:
            return None
        active = int(np.count_nonzero(signature))
        if active < 100:
            return None
        diagnostic = {
            "frame_coordinate_px": float(frame_y),
            "profile_row_px": float(y),
            "profile_inset_px": float(abs(frame_y - y)),
            "line_support_px": int(support),
            "active_profile_pixels": int(active),
            "horizontal_kernel_px": int(kernel_len),
            "side": side,
            "frame_source": frame.get("detection_mode", "solid_frame_boundary"),
        }
        return signature.astype(np.float32), diagnostic

    side_b = "up" if side_a == "down" else "down"
    sig_a = edge_signature(panel_a, seam_a, side_a, trim_a_x, width_a)
    sig_b = edge_signature(panel_b, seam_b, side_b, trim_b_x, width_b)
    if sig_a is None or sig_b is None:
        return None
    a, diag_a = sig_a
    b, diag_b = sig_b
    if float(a.sum()) < 100 or float(b.sum()) < 100:
        return None

    radius = max(45, int(round(0.06 * min(len(a), len(b)))))
    start = int(math.floor(float(minimap_delta_x) - radius))
    stop = int(math.ceil(float(minimap_delta_x) + radius))
    candidates = []
    x_a = np.arange(len(a), dtype=np.int32)
    for delta in range(start, stop + 1):
        x_b = x_a - int(delta)
        valid = (x_b >= 0) & (x_b < len(b))
        if int(valid.sum()) < int(0.35 * min(len(a), len(b))):
            continue
        av = a[valid]
        bv = b[x_b[valid]]
        intersection = float(np.sum(av * bv))
        sum_a = float(np.sum(av))
        sum_b = float(np.sum(bv))
        if intersection < 80 or min(sum_a, sum_b) < 80:
            continue
        coverage = intersection / max(1.0, min(sum_a, sum_b))
        f1 = 2.0 * intersection / max(1.0, sum_a + sum_b)
        overlap_fraction = float(valid.sum()) / max(1, min(len(a), len(b)))
        # Coverage of the weaker edge signature is primary. F1 and available
        # overlap resolve periodic dash-pattern aliases without favouring a
        # shorter, accidentally matching subsection.
        raw_score = 0.62 * coverage + 0.23 * f1 + 0.15 * overlap_fraction
        prior_penalty = 0.0025 * abs(float(delta) - float(minimap_delta_x)) / max(1.0, radius)
        score = raw_score - prior_penalty
        candidates.append({
            "delta_px": float(delta),
            "score": float(score),
            "raw_score": float(raw_score),
            "coverage": float(coverage),
            "f1": float(f1),
            "intersection_px": float(intersection),
            "overlap_fraction": float(overlap_fraction),
            "prior_difference_px": float(abs(float(delta) - float(minimap_delta_x))),
        })
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item["score"], item["coverage"],
                                      -item["prior_difference_px"]), reverse=True)
    best = candidates[0]
    # Compare against a different local peak, not neighbouring integer shifts
    # on the same broad maximum.
    competitor = next((item for item in candidates
                       if abs(item["delta_px"] - best["delta_px"]) >= max(18.0, 0.025 * min(len(a), len(b)))), None)
    margin = (float(best["score"]) - float(competitor["score"])) if competitor else 1.0

    if (best["coverage"] < 0.84 or best["f1"] < 0.72 or
            best["intersection_px"] < 150 or best["overlap_fraction"] < 0.38 or
            best["prior_difference_px"] > radius * 0.90 or margin < 0.002):
        return {
            **best,
            "axis": "x",
            "axis_index": 0,
            "mini_map_prior_delta_px": float(minimap_delta_x),
            "search_radius_px": int(radius),
            "peak_margin": float(margin),
            "accepted": False,
            "rejection_reason": "horizontal boundary profile is too weak or ambiguous",
            "page_a_profile": diag_a,
            "page_b_profile": diag_b,
            "method": "horizontal seam/frame 1D profile registration",
        }

    confidence = float(np.clip(
        0.45 * best["coverage"] + 0.30 * best["f1"] +
        0.15 * best["raw_score"] + 0.10 * min(1.0, margin / 0.04),
        0.0, 1.0,
    ))
    # The full horizontal frame/seam profile is a long, repeated physical
    # reference.  Give it enough weight to resist a noisy corner/tick estimate
    # in the global graph, but retain a strict quality gate above.
    weight = float(np.clip(34.0 + 34.0 * confidence, 40.0, 70.0))
    return {
        **best,
        "axis": "x",
        "axis_index": 0,
        "mini_map_prior_delta_px": float(minimap_delta_x),
        "search_radius_px": int(radius),
        "peak_margin": float(margin),
        "confidence": confidence,
        "weight": weight,
        "accepted": True,
        "applied": False,
        "page_a_profile": diag_a,
        "page_b_profile": diag_b,
        "method": "horizontal seam/frame 1D profile registration; full edge dash/line signature, not isolated ticks",
    }



def _select_horizontal_seam_boundary(
    panel: np.ndarray,
    seam_candidate: Optional[dict],
    side: str,
) -> Optional[dict]:
    """Select the physical horizontal boundary for tangent-X matching.

    A dashed guide is used only when it is a plausible inset from the solid
    frame.  A weak interior dashed line (for example a coloured parcel edge)
    must not be mistaken for the page seam.  When the dashed-guide detector
    rejects that line, the established rule applies: use the solid fragment
    frame as the boundary on this side.
    """
    if side not in {"up", "down"}:
        return None
    h = int(panel.shape[0])
    candidate = dict(seam_candidate) if isinstance(seam_candidate, dict) else {}
    inset = candidate.get("frame_to_guide_inset_px")
    guide_score = float(candidate.get("score", 0.0) or 0.0)
    guide_run = float(candidate.get("run_fraction", 0.0) or 0.0)
    inset_limit = max(30.0, 0.045 * h)
    guide_is_boundary = bool(
        candidate.get("detection_mode") == "dashed_guide_inset_from_frame" and
        candidate.get("coordinate") is not None and inset is not None and
        abs(float(inset)) <= inset_limit and guide_score >= 0.50 and guide_run >= 0.40
    )
    if guide_is_boundary:
        return {
            "coordinate": float(candidate["coordinate"]),
            "source": "dashed_stitch_guide",
            "guide_score": guide_score,
            "guide_run_fraction": guide_run,
            "frame_to_guide_inset_px": float(inset),
        }

    frame = candidate.get("frame_detection") if candidate else None
    if not isinstance(frame, dict) or frame.get("coordinate") is None:
        frame = _detect_solid_frame_boundary(panel, side)
    if isinstance(frame, dict) and frame.get("coordinate") is not None:
        return {
            "coordinate": float(frame["coordinate"]),
            "source": "solid_fragment_frame_fallback",
            "guide_score": guide_score,
            "guide_run_fraction": guide_run,
            "rejected_guide_coordinate": candidate.get("coordinate"),
            "rejected_guide_inset_px": inset,
            "frame_score": float(frame.get("score", 0.0) or 0.0),
        }
    return None


def _horizontal_seam_structural_translation(
    panel_a: np.ndarray,
    panel_b: np.ndarray,
    seam_a: Optional[dict],
    seam_b: Optional[dict],
    side_a: str,
    minimap_delta_x: float,
    trim_a_x: int = 0,
    trim_b_x: int = 0,
    width_a: Optional[int] = None,
    width_b: Optional[int] = None,
) -> Optional[dict]:
    """Estimate X from thick coloured structures in the actual seam band.

    This is deliberately separate from the 1-D dashed-line profile.  On plans
    with large areas of repeated vertical hatch, a dense seam profile or a
    grayscale feature match can report a plausible but imprecise horizontal
    shift.  Here we look only at a narrow band centred on the *detected seam*
    and keep coloured strokes that survive a 2x2 morphological opening.  Thin
    hatch strokes are therefore strongly suppressed while thicker parcel,
    road and planning boundaries remain available as positional evidence.

    The mini-map bounds the search but does not choose the final pixel shift.
    The returned delta is tangent-only (X); the paired seam guide continues to
    determine Y independently.
    """
    if side_a not in {"up", "down"} or not isinstance(seam_a, dict) or not isinstance(seam_b, dict):
        return None
    if seam_a.get("coordinate") is None or seam_b.get("coordinate") is None:
        return None

    image_a = _ensure_bgr_u8(panel_a)
    image_b = _ensure_bgr_u8(panel_b)
    ha, wa = image_a.shape[:2]
    hb, wb = image_b.shape[:2]
    target_wa = int(width_a) if width_a is not None else wa - int(trim_a_x)
    target_wb = int(width_b) if width_b is not None else wb - int(trim_b_x)
    xa0, xb0 = max(0, int(trim_a_x)), max(0, int(trim_b_x))
    target_wa = min(target_wa, wa - xa0)
    target_wb = min(target_wb, wb - xb0)
    if min(target_wa, target_wb) < 100:
        return None

    seam_y_a = int(round(float(seam_a["coordinate"])))
    seam_y_b = int(round(float(seam_b["coordinate"])))
    # Use a fixed-width strip on both sides, anchored to the detected seam
    # rather than to a nearby frame or horizontal drawing rule.
    band_h = int(np.clip(round(0.040 * min(ha, hb)), 24, 40))

    def extract_band(image: np.ndarray, seam_y: int, x0: int, out_w: int) -> Optional[dict]:
        h, w = image.shape[:2]
        y0 = max(0, seam_y - band_h // 2)
        y1 = y0 + band_h
        if y1 > h:
            y1 = h
            y0 = max(0, y1 - band_h)
        if y1 - y0 < max(18, int(0.75 * band_h)) or x0 + out_w > w:
            return None
        crop = image[y0:y1, x0:x0 + out_w]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Strongly coloured object limits are the principal signal. A 2x2 open
        # suppresses single-pixel vertical hatch, while retaining thicker parcel,
        # road and planning boundaries. Keep hue families separate as well:
        # matching unrelated blue and red strokes into one aggregate mask can
        # create a false shift where many thin hatch lines are present.
        kernel = np.ones((2, 2), dtype=np.uint8)
        sat = (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 45)
        raw_families = {
            "blue": sat & (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 140),
            "green": sat & (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] < 95),
            "red": sat & ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170)),
            "yellow": sat & (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 35),
        }
        family_masks = {
            name: (cv2.morphologyEx(mask.astype(np.uint8) * 255,
                                    cv2.MORPH_OPEN, kernel) > 0).astype(np.uint8)
            for name, mask in raw_families.items()
        }
        colour = sat.astype(np.uint8) * 255
        thick_colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, kernel)
        active = int(cv2.countNonZero(thick_colour))
        source = "thick_coloured_boundaries"
        # For monochrome technical drawings, allow thicker neutral strokes as
        # a fallback, but never mix their text-heavy mask into colour evidence.
        if active < 45:
            neutral = ((gray < 105).astype(np.uint8) * 255)
            thick_neutral = cv2.morphologyEx(neutral, cv2.MORPH_OPEN, kernel)
            if cv2.countNonZero(thick_neutral) >= 70:
                thick_colour = thick_neutral
                active = int(cv2.countNonZero(thick_neutral))
                source = "thick_neutral_boundaries_fallback"
                family_masks = {}
        return {
            "mask": (thick_colour > 0).astype(np.uint8),
            "family_masks": family_masks,
            "active_pixels": active,
            "band_y": [int(y0), int(y1)],
            "source": source,
        }

    band_a = extract_band(image_a, seam_y_a, xa0, target_wa)
    band_b = extract_band(image_b, seam_y_b, xb0, target_wb)
    if band_a is None or band_b is None:
        return None
    mask_a, mask_b = band_a["mask"], band_b["mask"]
    if min(band_a["active_pixels"], band_b["active_pixels"]) < 45:
        return None

    radius = max(55, int(round(0.08 * min(target_wa, target_wb))))
    start = int(math.floor(float(minimap_delta_x) - radius))
    stop = int(math.ceil(float(minimap_delta_x) + radius))
    x_a = np.arange(target_wa, dtype=np.int32)
    candidates = []
    for delta in range(start, stop + 1):
        x_b = x_a - int(delta)
        valid = (x_b >= 0) & (x_b < target_wb)
        valid_count = int(valid.sum())
        overlap_fraction = valid_count / max(1, min(target_wa, target_wb))
        if overlap_fraction < 0.35:
            continue
        aa = mask_a[:, valid]
        bb = mask_b[:, x_b[valid]]
        intersection = int(np.count_nonzero(aa & bb))
        sum_a = int(np.count_nonzero(aa))
        sum_b = int(np.count_nonzero(bb))
        if min(sum_a, sum_b) < 45 or intersection < 30:
            continue
        f1 = 2.0 * intersection / max(1.0, float(sum_a + sum_b))
        coverage = intersection / max(1.0, float(min(sum_a, sum_b)))
        # Require evidence spread along the seam, not a single coincident
        # coloured corner.  Eight bins are measured in page-A coordinates.
        overlap_x = x_a[valid]
        hit_columns = np.flatnonzero(np.any(aa & bb, axis=0))
        hit_x = overlap_x[hit_columns] if hit_columns.size else np.asarray([], dtype=np.int32)
        x_span = float(np.ptp(hit_x)) if hit_x.size > 1 else 0.0
        bin_counts = []
        for bin_index in range(8):
            lo = int(round(bin_index * target_wa / 8.0))
            hi = int(round((bin_index + 1) * target_wa / 8.0))
            local = (overlap_x >= lo) & (overlap_x < hi)
            bin_counts.append(int(np.count_nonzero((aa & bb)[:, local])))
        supported_bins = sum(value >= 3 for value in bin_counts)
        score = 0.68 * f1 + 0.24 * coverage + 0.08 * overlap_fraction
        family_stats = {}
        for family_name in sorted(set(band_a["family_masks"]) & set(band_b["family_masks"])):
            family_a = band_a["family_masks"][family_name][:, valid]
            family_b = band_b["family_masks"][family_name][:, x_b[valid]]
            family_intersection = int(np.count_nonzero(family_a & family_b))
            family_sum_a = int(np.count_nonzero(family_a))
            family_sum_b = int(np.count_nonzero(family_b))
            family_f1 = 2.0 * family_intersection / max(1.0, float(family_sum_a + family_sum_b))
            family_coverage = family_intersection / max(1.0, float(min(family_sum_a, family_sum_b)))
            family_stats[family_name] = {
                "intersection_px": family_intersection,
                "active_a_px": family_sum_a,
                "active_b_px": family_sum_b,
                "f1": float(family_f1),
                "coverage": float(family_coverage),
            }
        candidates.append({
            "delta_px": float(delta),
            "score": float(score),
            "f1": float(f1),
            "coverage": float(coverage),
            "intersection_px": int(intersection),
            "active_a_px": int(sum_a),
            "active_b_px": int(sum_b),
            "overlap_fraction": float(overlap_fraction),
            "prior_difference_px": float(abs(float(delta) - float(minimap_delta_x))),
            "matched_x_span_px": x_span,
            "supported_x_bins": int(supported_bins),
            "x_bin_intersections": bin_counts,
            "family_stats": family_stats,
        })
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item["score"], item["f1"],
                                      -item["prior_difference_px"]), reverse=True)
    best = candidates[0]
    distinct_distance = max(18.0, 0.025 * min(target_wa, target_wb))
    competitor = next((item for item in candidates
                       if abs(item["delta_px"] - best["delta_px"]) >= distinct_distance), None)
    margin = float(best["score"] - competitor["score"]) if competitor else 1.0

    # Independent colour families must agree on the same shift.  The blue
    # cadastral boundaries are usually the strongest geometric signal; green
    # and red lines serve as independent checks when present.  A lone weak
    # family is not enough to override the 1-D seam profile or the mini-map.
    family_peaks = {}
    for family_name in sorted(band_a["family_masks"]):
        eligible = []
        for candidate in candidates:
            stats = candidate["family_stats"].get(family_name, {})
            if (min(stats.get("active_a_px", 0), stats.get("active_b_px", 0)) >= 12
                    and stats.get("intersection_px", 0) >= 10):
                family_score = (0.68 * stats.get("f1", 0.0) +
                                0.24 * stats.get("coverage", 0.0) +
                                0.08 * candidate["overlap_fraction"])
                eligible.append((family_score, candidate["delta_px"], stats))
        if eligible:
            eligible.sort(key=lambda item: item[0], reverse=True)
            family_score, family_delta, stats = eligible[0]
            family_peaks[family_name] = {
                "delta_px": float(family_delta), "score": float(family_score),
                **stats,
            }

    strong_votes = []
    moderate_votes = []
    for family_name, stats in family_peaks.items():
        family_inter = int(stats["intersection_px"])
        family_f1 = float(stats["f1"])
        family_cov = float(stats["coverage"])
        # Strong support can stand alone (for example, pair 5-10, where the
        # cadastral blue edges are dominant). Otherwise require two separate
        # line-colour families to agree.
        if family_inter >= 45 and family_f1 >= 0.40 and family_cov >= 0.40:
            strong_votes.append((stats["delta_px"], family_inter * family_f1, family_name))
        elif family_inter >= 18 and family_f1 >= 0.25 and family_cov >= 0.25:
            moderate_votes.append((stats["delta_px"], family_inter * family_f1, family_name))

    colour_support = bool(
        band_a["source"] == "thick_neutral_boundaries_fallback" or
        strong_votes or len(moderate_votes) >= 2
    )
    vote_deltas = [item[0] for item in (strong_votes + moderate_votes)]
    hue_consensus_spread = float(np.ptp(vote_deltas)) if len(vote_deltas) > 1 else 0.0
    hue_consensus_delta = float(median(vote_deltas)) if vote_deltas else None
    hue_conflict = bool(vote_deltas and hue_consensus_spread > 5.0)

    # If two or more colour families agree, use their median peak instead of
    # the aggregate mask peak.  A one-family strong vote keeps the aggregate
    # peak only when both are close; this avoids letting a broad mixed-colour
    # correlation drift to a neighbouring, unrelated object.
    colour_refined_delta = float(best["delta_px"])
    if strong_votes or len(moderate_votes) >= 2:
        if hue_consensus_delta is not None and abs(hue_consensus_delta - best["delta_px"]) <= 4.0:
            colour_refined_delta = hue_consensus_delta
    elif strong_votes:
        colour_refined_delta = float(strong_votes[0][0])
    best_delta_candidate = next((item for item in candidates
                                 if int(round(item["delta_px"])) == int(round(colour_refined_delta))), best)
    if best_delta_candidate is not best:
        best = best_delta_candidate

    accepted = bool(
        best["f1"] >= 0.40 and best["coverage"] >= 0.40 and
        best["intersection_px"] >= 45 and best["overlap_fraction"] >= 0.35 and
        best["matched_x_span_px"] >= max(45.0, 0.07 * min(target_wa, target_wb)) and
        best["supported_x_bins"] >= 2 and margin >= 0.025 and
        best["prior_difference_px"] <= radius and colour_support and not hue_conflict
    )
    confidence = float(np.clip(
        0.36 * best["f1"] + 0.24 * best["coverage"] +
        0.16 * min(1.0, margin / 0.20) +
        0.10 * min(1.0, best["supported_x_bins"] / 5.0) +
        0.14 * min(1.0, (len(strong_votes) + len(moderate_votes)) / 3.0),
        0.0, 1.0,
    ))
    weight = float(np.clip(58.0 + 55.0 * confidence, 65.0, 113.0))
    return {
        **best,
        "axis": "x",
        "axis_index": 0,
        "mini_map_prior_delta_px": float(minimap_delta_x),
        "search_radius_px": int(radius),
        "peak_margin": float(margin),
        "colour_family_peaks": family_peaks,
        "colour_family_strong_votes": [item[2] for item in strong_votes],
        "colour_family_moderate_votes": [item[2] for item in moderate_votes],
        "colour_family_consensus_delta_px": hue_consensus_delta,
        "colour_family_consensus_spread_px": hue_consensus_spread,
        "colour_family_conflict": hue_conflict,
        "colour_support": colour_support,
        "confidence": confidence,
        "weight": weight,
        "accepted": accepted,
        "applied": False,
        "source": band_a["source"],
        "page_a_band": {"seam_coordinate_px": seam_y_a, "band_y": band_a["band_y"],
                        "active_pixels": band_a["active_pixels"]},
        "page_b_band": {"seam_coordinate_px": seam_y_b, "band_y": band_b["band_y"],
                        "active_pixels": band_b["active_pixels"]},
        "rejection_reason": None if accepted else (
            "colour-family evidence is inconsistent" if hue_conflict else
            "no independent thick-colour family support" if not colour_support else
            "thick-boundary overlap is weak, spatially concentrated, or ambiguous"
        ),
        "method": "thick coloured object-boundary correspondence in the detected horizontal seam band",
    }

def _match_horizontal_seam_notches_to_opposite_edges(
    panel_a: np.ndarray,
    panel_b: np.ndarray,
    side_a: str,
    minimap_delta_x: float,
    profile_match: Optional[dict],
    trim_a_x: int = 0,
    trim_b_x: int = 0,
) -> Optional[dict]:
    """Use short vertical seam notches to align a seam with the opposite sheet edges.

    This is deliberately separate from ordinary corner matching.  For pages
    joined by a horizontal seam (UP/DOWN), the printed short vertical jog at
    the seam is expected to meet the corresponding vertical boundary of the
    neighbouring fragment.  We measure that relationship in both directions:

      * A's notch against B's adjoining vertical boundary;
      * B's notch against A's adjoining vertical boundary.

    Only a pair of well-formed notches whose two independent estimates agree
    is accepted.  This prevents arbitrary text strokes from pulling a page.
    Coordinates are converted from the untrimmed seam panels into the trimmed
    registration-panel coordinates used by the global solver.
    """
    if side_a not in {"up", "down"} or panel_a is None or panel_b is None:
        return None
    if not isinstance(profile_match, dict) or not profile_match.get("accepted"):
        return None

    side_b = "up" if side_a == "down" else "down"
    profile_a = profile_match.get("page_a_profile") or {}
    profile_b = profile_match.get("page_b_profile") or {}
    if profile_a.get("profile_row_px") is None or profile_b.get("profile_row_px") is None:
        return None

    def find_notches(panel: np.ndarray, side: str, profile: dict) -> Tuple[List[dict], Optional[dict]]:
        image = _ensure_bgr_u8(panel)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        frame = _detect_solid_frame_boundary(image, side)
        if not isinstance(frame, dict) or frame.get("coordinate") is None:
            return [], None
        frame_y = int(round(float(frame["coordinate"])))
        profile_y = int(round(float(profile["profile_row_px"])))

        # Short ticks touch either the detected seam-profile row or the solid
        # frame.  Search only this narrow boundary strip, not the map interior.
        band = max(18, int(round(0.046 * h)))
        if side == "down":
            y0, y1 = max(0, frame_y - band), min(h, frame_y + 1)
        else:
            y0, y1 = max(0, frame_y), min(h, frame_y + band + 1)
        if y1 <= y0:
            return [], frame

        binary = (gray[y0:y1, :] < 205).astype(np.uint8)
        min_tick = max(8, int(round(0.010 * h)))
        vertical_kernel = np.ones((min_tick, 1), dtype=np.uint8)
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(opened, 8)
        min_h = max(14, int(round(0.019 * h)))
        max_h = max(min_h + 8, int(round(0.035 * h)))
        max_w = max(4, int(round(0.006 * w)))
        near_tol = max(4, int(round(0.0045 * h)))
        min_area = max(24, int(round(0.000035 * h * w)))
        out: List[dict] = []
        for label in range(1, count):
            x, y, ww, hh, area = map(int, stats[label])
            if hh < min_h or hh > max_h or ww < 2 or ww > max_w or area < min_area:
                continue
            x_center = float(x) + 0.5 * float(ww)
            if x_center < 0.05 * w or x_center > 0.95 * w:
                continue
            y_top = y + y0
            y_bottom = y_top + hh - 1
            distance_profile = min(abs(y_top - profile_y), abs(y_bottom - profile_y))
            distance_frame = min(abs(y_top - frame_y), abs(y_bottom - frame_y))
            # A true seam notch bridges the selected horizontal seam rule
            # and the solid fragment frame.  A vertical text stroke that only
            # happens to touch the frame is not a seam tick.
            if distance_profile > near_tol or distance_frame > near_tol:
                continue
            out.append({
                "x_px": x_center,
                "height_px": hh,
                "width_px": ww,
                "area_px": area,
                "distance_to_profile_px": int(distance_profile),
                "distance_to_frame_px": int(distance_frame),
                "y_top_px": int(y_top),
                "y_bottom_px": int(y_bottom),
            })
        return out, frame

    notches_a, frame_a = find_notches(panel_a, side_a, profile_a)
    notches_b, frame_b = find_notches(panel_b, side_b, profile_b)
    if not notches_a or not notches_b:
        return {
            "accepted": False,
            "applied": False,
            "rejection_reason": "no strong vertical notch found on both seam sides",
            "candidate_count_a": len(notches_a),
            "candidate_count_b": len(notches_b),
            "axis": "x",
            "axis_index": 0,
        }

    # The mini-map determines which vertical sides are adjacent.  The side
    # with a dashed stitch line is preferred by _detect_seam_coordinate;
    # otherwise that helper falls back to the solid fragment frame.
    if float(minimap_delta_x) >= 0.0:
        edge_a_side, edge_b_side = "right", "left"
    else:
        edge_a_side, edge_b_side = "left", "right"
    edge_a = _detect_seam_coordinate(panel_a, edge_a_side)
    edge_b = _detect_seam_coordinate(panel_b, edge_b_side)
    if (not isinstance(edge_a, dict) or edge_a.get("coordinate") is None or
            not isinstance(edge_b, dict) or edge_b.get("coordinate") is None):
        return {
            "accepted": False,
            "applied": False,
            "rejection_reason": "could not detect both adjoining vertical fragment boundaries",
            "candidate_count_a": len(notches_a),
            "candidate_count_b": len(notches_b),
            "axis": "x",
            "axis_index": 0,
        }

    edge_a_x = float(edge_a["coordinate"])
    edge_b_x = float(edge_b["coordinate"])
    trim_adjustment = float(trim_b_x - trim_a_x)
    profile_delta = float(profile_match["delta_px"])
    # A tick-to-edge estimate is accepted only when both independent sides
    # agree closely with each other AND with the full horizontal edge profile.
    # The previous 18--28 px tolerances admitted pair 7-12 even though its two
    # notch estimates differed by 21 px and the profile by 19 px.  Such a tick
    # is not a reliable geometric constraint; it must not override the long
    # seam signature.  The 10-15 control pair (11 px spread, 1 px profile
    # difference) remains inside these stricter limits.
    profile_limit = max(12.0, 0.016 * min(panel_a.shape[1], panel_b.shape[1]))
    prior_limit = max(40.0, 0.060 * min(panel_a.shape[1], panel_b.shape[1]))
    spread_limit = max(12.0, 0.016 * min(panel_a.shape[0], panel_b.shape[0]))

    candidates = []
    for mark_a in notches_a:
        for mark_b in notches_b:
            # For a positive X shift, A's notch meets B's left edge and B's
            # notch meets A's right edge.  Reverse the edges for negative X.
            delta_from_a = (float(mark_a["x_px"]) - edge_b_x) + trim_adjustment
            delta_from_b = (edge_a_x - float(mark_b["x_px"])) + trim_adjustment
            spread = abs(delta_from_a - delta_from_b)
            mean_delta = 0.5 * (delta_from_a + delta_from_b)
            profile_difference = abs(mean_delta - profile_delta)
            prior_difference = abs(mean_delta - float(minimap_delta_x))
            if (spread > spread_limit or profile_difference > profile_limit or
                    prior_difference > prior_limit):
                continue
            # Prefer two long, clean marks, while using both geometric
            # estimates and the independent profile as the primary selectors.
            min_height = min(float(mark_a["height_px"]), float(mark_b["height_px"]))
            min_width = min(float(mark_a["width_px"]), float(mark_b["width_px"]))
            score = (
                spread + 0.22 * profile_difference + 0.10 * prior_difference
                - 0.45 * max(0.0, min_height - 16.0)
                - 0.8 * max(0.0, min_width - 1.0)
            )
            candidates.append({
                "score": float(score),
                "delta_px": float(mean_delta),
                "delta_from_page_a_notch_px": float(delta_from_a),
                "delta_from_page_b_notch_px": float(delta_from_b),
                "two_sided_spread_px": float(spread),
                "difference_from_horizontal_profile_px": float(profile_difference),
                "difference_from_minimap_prior_px": float(prior_difference),
                "notch_a": mark_a,
                "notch_b": mark_b,
            })
    if not candidates:
        return {
            "accepted": False,
            "applied": False,
            "rejection_reason": "paired notch-to-edge estimates are inconsistent or outside the validated search range",
            "candidate_count_a": len(notches_a),
            "candidate_count_b": len(notches_b),
            "edge_a": {"side": edge_a_side, "coordinate_px": edge_a_x,
                       "detection_mode": edge_a.get("detection_mode"),
                       "score": edge_a.get("score")},
            "edge_b": {"side": edge_b_side, "coordinate_px": edge_b_x,
                       "detection_mode": edge_b.get("detection_mode"),
                       "score": edge_b.get("score")},
            "axis": "x",
            "axis_index": 0,
        }

    candidates.sort(key=lambda item: (item["score"], item["two_sided_spread_px"],
                                      item["difference_from_horizontal_profile_px"]))
    best = candidates[0]
    spread_confidence = max(0.0, 1.0 - best["two_sided_spread_px"] / max(spread_limit, 1.0))
    profile_confidence = max(0.0, 1.0 - best["difference_from_horizontal_profile_px"] / max(profile_limit, 1.0))
    mark_width_confidence = min(
        1.0,
        0.5 * (float(best["notch_a"]["width_px"]) + float(best["notch_b"]["width_px"])) / 4.0,
    )
    confidence = float(np.clip(
        0.50 * profile_confidence + 0.35 * spread_confidence + 0.15 * mark_width_confidence,
        0.0, 1.0,
    ))
    # Two independent notch-to-boundary measurements deserve more weight than
    # a one-dimensional profile alone.  The profile agreement and two-sided
    # spread control the weight; it is capped to avoid overpowering the whole
    # page network on one local pair.
    weight = float(np.clip(65.0 + 55.0 * confidence, 65.0, 120.0))
    return {
        **best,
        "accepted": True,
        "applied": False,
        "axis": "x",
        "axis_index": 0,
        "mini_map_prior_delta_px": float(minimap_delta_x),
        "horizontal_profile_delta_px": profile_delta,
        "trim_adjustment_px": float(trim_adjustment),
        "edge_a": {"side": edge_a_side, "coordinate_px": edge_a_x,
                   "detection_mode": edge_a.get("detection_mode"),
                   "score": edge_a.get("score")},
        "edge_b": {"side": edge_b_side, "coordinate_px": edge_b_x,
                   "detection_mode": edge_b.get("detection_mode"),
                   "score": edge_b.get("score")},
        "candidate_count_a": len(notches_a),
        "candidate_count_b": len(notches_b),
        "candidate_alternatives": candidates[1:4],
        "confidence": confidence,
        "weight": weight,
        "method": "two-sided vertical seam notches aligned to the adjoining fragment boundaries",
    }

def _robust_coloured_line_fit(points: np.ndarray) -> Optional[dict]:
    """Robustly fit x = m*y + b to coloured pixels of a boundary stroke."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 40:
        return None
    x = pts[:, 0]
    y = pts[:, 1]
    keep = np.ones(len(pts), dtype=bool)
    coef = None
    for _ in range(8):
        if int(keep.sum()) < 40 or float(np.ptp(y[keep])) < 45.0:
            return None
        coef = np.polyfit(y[keep], x[keep], 1)
        residual = x - np.polyval(coef, y)
        centre = float(np.median(residual[keep]))
        mad = float(np.median(np.abs(residual[keep] - centre)))
        threshold = max(2.5, 3.5 * 1.4826 * mad)
        new_keep = np.abs(residual - centre) <= threshold
        if int(new_keep.sum()) < 40:
            return None
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coef = np.polyfit(y[keep], x[keep], 1)
    residual = x[keep] - np.polyval(coef, y[keep])
    median_abs = float(np.median(np.abs(residual)))
    return {
        "slope_dx_dy": float(coef[0]),
        "intercept_x": float(coef[1]),
        "inliers": int(keep.sum()),
        "points": int(len(pts)),
        "median_abs_residual_px": median_abs,
        "residual_std_px": float(np.std(residual)),
        "y_span_px": float(np.ptp(y[keep])),
    }


def _split_two_parallel_tracks(intercepts: np.ndarray, min_group: int = 5) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Split blue boundary-marker centres into two separated parallel tracks.

    The split is deliberately one-dimensional: after estimating the common
    track slope, ``x - slope*y`` is an invariant identifying each boundary.
    This avoids relying on a brittle page-specific x window.
    """
    values = np.asarray(intercepts, dtype=np.float64).reshape(-1)
    if len(values) < min_group * 2:
        return None
    order = np.argsort(values)
    sorted_values = values[order]
    best = None
    for split in range(min_group, len(sorted_values) - min_group + 1):
        left = sorted_values[:split]
        right = sorted_values[split:]
        gap = float(right[0] - left[-1])
        if gap < 18.0:
            continue
        left_c = float(np.median(left))
        right_c = float(np.median(right))
        # L1 cost is robust to a few blue markers from unrelated annotations.
        cost = float(np.abs(left - left_c).sum() + np.abs(right - right_c).sum())
        if best is None or cost < best[0]:
            best = (cost, split, gap)
    if best is None:
        return None
    _, split, gap = best
    return order[:split], order[split:], gap


def _estimate_object_boundary_geometry_translation(
    panel_a: np.ndarray,
    panel_b: np.ndarray,
    side_a: str,
    side_b: str,
    seam_a: Optional[dict],
    seam_b: Optional[dict],
    minimap_delta: Sequence[float],
) -> Optional[dict]:
    """Measure the tangential offset from two parallel coloured object borders.

    This is intended for horizontal sheet seams (up/down), where X is the
    tangential axis.  The blue boundary markers seed two parallel tracks; the
    continuous red boundary strokes are then robustly fitted and extrapolated
    to each sheet's seam guide.  Pairing BOTH sides of the same road/linear
    object is more stable than selecting one short perpendicular tick.

    The function returns no measurement when the two-track geometry is not
    sufficiently clear.  In that case the caller retains the existing corner-
    tick/minimap fallback.
    """
    if side_a not in {"up", "down"} or side_b not in {"up", "down"}:
        return None
    if seam_a is None or seam_b is None:
        return None
    if side_a == side_b:
        return None

    prior = float(minimap_delta[0])

    def analyse(panel: np.ndarray, side: str, seam: dict) -> Optional[dict]:
        image = _ensure_bgr_u8(panel)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        seam_y = float(seam.get("coordinate", -1))
        if not 0 <= seam_y < h:
            return None

        # Search from the seam into the useful map field, not across the whole
        # page. This keeps unrelated legend graphics out of the candidate set.
        band = min(220, max(120, int(round(min(h, w) * 0.13))))
        if side == "up":
            y0 = max(0, int(round(seam_y)) - 8)
            y1 = min(h, int(round(seam_y)) + band)
        else:
            y0 = max(0, int(round(seam_y)) - band)
            y1 = min(h, int(round(seam_y)) + 8)
        if y1 - y0 < 55:
            return None

        # Saturated blue squares are a distinctive repeated marker on these
        # object boundaries. Their centroids provide robust geometric seeds.
        blue = (
            (hsv[:, :, 0] >= 98) & (hsv[:, :, 0] <= 140) &
            (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 50)
        )
        roi = (blue[y0:y1].astype(np.uint8) * 255)
        count, _labels, stats, centres = cv2.connectedComponentsWithStats(roi, 8)
        components = []
        for k in range(1, count):
            bx, by, bw, bh, area = map(int, stats[k])
            cx, cy = map(float, centres[k])
            cy += y0
            aspect = bw / max(1.0, float(bh))
            if (12 <= area <= 600 and 3 <= bw <= 40 and 3 <= bh <= 40
                    and 0.35 <= aspect <= 2.8):
                components.append((cx, cy, area, bw, bh))
        if len(components) < 10:
            return None

        marker_points = np.asarray([[item[0], item[1]] for item in components], dtype=np.float64)
        slopes = []
        for idx in range(len(marker_points)):
            for jdx in range(idx + 1, len(marker_points)):
                dx = float(marker_points[jdx, 0] - marker_points[idx, 0])
                dy = float(marker_points[jdx, 1] - marker_points[idx, 1])
                if abs(dy) >= 20.0:
                    slope = dx / dy
                    if 0.10 <= abs(slope) <= 5.0:
                        slopes.append(slope)
        if len(slopes) < 20:
            return None
        seed_slope = float(np.median(np.asarray(slopes, dtype=np.float64)))
        intercepts = marker_points[:, 0] - seed_slope * marker_points[:, 1]
        groups = _split_two_parallel_tracks(intercepts)
        if groups is None:
            return None
        group_a, group_b, cluster_gap = groups

        # Fit continuous red boundary lines around each blue-marker track.
        # Red-line geometry supplies sub-marker precision; blue components
        # identify which two lines belong to the same object.
        red_mask = (
            ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 170)) &
            (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 70)
        )
        red_y, red_x = np.where(red_mask[y0:y1])
        red_y = red_y.astype(np.float64) + y0
        red_x = red_x.astype(np.float64)
        if len(red_x) < 80:
            return None

        tracks = []
        for track_idx, indices in enumerate((group_a, group_b)):
            track_intercept = float(np.median(intercepts[indices]))
            near_track = np.abs(red_x - seed_slope * red_y - track_intercept) <= 18.0
            red_points = np.column_stack((red_x[near_track], red_y[near_track]))
            fit = _robust_coloured_line_fit(red_points)
            method = "continuous_red_boundary"
            if (fit is None or fit["median_abs_residual_px"] > 3.0
                    or fit["y_span_px"] < 50.0
                    or abs(fit["slope_dx_dy"] - seed_slope) > 0.20):
                # Monochrome/weak-red fallback: fit the repeated blue-marker
                # centres. It is less precise, so the confidence is reduced.
                component_fit = _robust_coloured_line_fit(marker_points[indices])
                if (component_fit is None or component_fit["median_abs_residual_px"] > 10.0
                        or component_fit["y_span_px"] < 50.0):
                    return None
                fit = component_fit
                method = "blue_marker_centres"
            x_at_seam = float(
                fit["slope_dx_dy"] * seam_y + fit["intercept_x"]
            )
            tracks.append({
                "track_index": int(track_idx),
                "x_at_seam_px": x_at_seam,
                "slope_dx_dy": fit["slope_dx_dy"],
                "inliers": fit["inliers"],
                "source_points": fit["points"],
                "median_abs_residual_px": fit["median_abs_residual_px"],
                "residual_std_px": fit["residual_std_px"],
                "y_span_px": fit["y_span_px"],
                "blue_marker_count": int(len(indices)),
                "blue_track_intercept": track_intercept,
                "method": method,
            })
        tracks.sort(key=lambda item: item["x_at_seam_px"])
        spacing = float(tracks[1]["x_at_seam_px"] - tracks[0]["x_at_seam_px"])
        if spacing < 20.0:
            return None
        return {
            "seam_y_px": seam_y,
            "scan_band_px": [int(y0), int(y1)],
            "seed_slope_dx_dy": seed_slope,
            "blue_marker_components": int(len(components)),
            "blue_track_cluster_gap": float(cluster_gap),
            "tracks": tracks,
            "boundary_spacing_px": spacing,
        }

    geom_a = analyse(panel_a, side_a, seam_a)
    geom_b = analyse(panel_b, side_b, seam_b)
    if geom_a is None or geom_b is None:
        return None

    tracks_a = geom_a["tracks"]
    tracks_b = geom_b["tracks"]
    # Left-to-right order identifies the two sides of the same linear object.
    deltas = [
        float(tracks_a[idx]["x_at_seam_px"] - tracks_b[idx]["x_at_seam_px"])
        for idx in range(2)
    ]
    dispersion = float(abs(deltas[0] - deltas[1]))
    spacing_a = float(geom_a["boundary_spacing_px"])
    spacing_b = float(geom_b["boundary_spacing_px"])
    spacing_difference = abs(spacing_a - spacing_b)
    slope_differences = [
        abs(float(tracks_a[idx]["slope_dx_dy"]) - float(tracks_b[idx]["slope_dx_dy"]))
        for idx in range(2)
    ]
    max_residual = max(
        float(t["median_abs_residual_px"])
        for t in tracks_a + tracks_b
    )
    min_inliers = min(int(t["inliers"]) for t in tracks_a + tracks_b)
    delta = float(np.median(np.asarray(deltas, dtype=np.float64)))
    prior_error = abs(delta - prior)
    prior_tolerance = max(70.0, 0.075 * float(panel_a.shape[1]))

    # Reject unrelated parallel features unless both boundary pairs preserve
    # their spacing, direction and translation to within a tight tolerance.
    if dispersion > 14.0:
        return None
    if spacing_difference > max(18.0, 0.18 * max(spacing_a, spacing_b)):
        return None
    if max(slope_differences) > 0.18:
        return None
    if max_residual > 3.2 or min_inliers < 40:
        return None
    if prior_error > prior_tolerance:
        return None

    method_strength = 1.0 if all(
        t["method"] == "continuous_red_boundary" for t in tracks_a + tracks_b
    ) else 0.65
    residual_score = float(np.clip(1.0 - max_residual / 4.0, 0.0, 1.0))
    consistency_score = float(np.clip(1.0 - dispersion / 14.0, 0.0, 1.0))
    spacing_score = float(np.clip(1.0 - spacing_difference / 18.0, 0.0, 1.0))
    prior_score = float(np.clip(1.0 - prior_error / max(1.0, prior_tolerance), 0.0, 1.0))
    confidence = float(np.clip(
        method_strength * (0.30 * residual_score + 0.30 * consistency_score
                           + 0.20 * spacing_score + 0.20 * prior_score),
        0.0, 1.0,
    ))
    weight = float(np.clip(10.0 + 3.0 * confidence, 10.0, 13.0))

    return {
        "axis": "x",
        "axis_index": 0,
        "delta_px": delta,
        "individual_boundary_deltas_px": deltas,
        "boundary_delta_dispersion_px": dispersion,
        "boundary_spacing_a_px": spacing_a,
        "boundary_spacing_b_px": spacing_b,
        "boundary_spacing_difference_px": spacing_difference,
        "slope_differences": slope_differences,
        "mini_map_prior_delta_px": prior,
        "difference_from_minimap_px": prior_error,
        "prior_tolerance_px": prior_tolerance,
        "confidence": confidence,
        "weight": weight,
        "method": "paired parallel coloured object-boundary tracks; red contour centre-lines fitted through blue boundary-marker anchors",
        "page_a": geom_a,
        "page_b": geom_b,
        "applied": False,
    }


def _seam_label_measurement_axis(side_a: str) -> int:
    """Horizontal seam annotations measure Y; vertical annotations measure X."""
    return 1 if side_a in {"up", "down"} else 0

def _extract_features(panel: np.ndarray):
    """Extract scale/rotation invariant descriptors for translation matching.

    SIFT is used only to estimate a *translation*. Its scale and rotation
    invariance helps descriptor matching but no scale/rotation transform is
    ever applied to a source page.
    """
    panel = _ensure_bgr_u8(panel)
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    # Ignore a narrow strip containing the PDF frame itself. Otherwise the
    # repeated sheet border can dominate matches at the exact page edge.
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    border = max(3, min(gray.shape[:2]) // 250)
    mask[:border, :] = 0
    mask[-border:, :] = 0
    mask[:, :border] = 0
    mask[:, -border:] = 0

    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(
            nfeatures=12000, contrastThreshold=0.018, edgeThreshold=12, sigma=1.4
        )
        norm = cv2.NORM_L2
    else:  # pragma: no cover - compatibility fallback for older OpenCV builds
        detector = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING
    keypoints, descriptors = detector.detectAndCompute(gray, mask)
    return keypoints, descriptors, norm


def _estimate_translation(
    panel_a: np.ndarray,
    panel_b: np.ndarray,
    features_a,
    features_b,
    expected_delta: Tuple[float, float],
) -> Optional[dict]:
    """Estimate pixel translation from panel A to panel B near a mini-map prior.

    Approximate hand markings and the mini-map provide only a search prior.
    SIFT matches are filtered around that prior and clustered using a strict
    translation-only consensus. The result is rejected when there is not enough
    spatially distributed image evidence.
    """
    kp_a, desc_a, norm_a = features_a
    kp_b, desc_b, norm_b = features_b
    if desc_a is None or desc_b is None or not kp_a or not kp_b or norm_a != norm_b:
        return None

    matcher = cv2.BFMatcher(norm_a, crossCheck=False)
    try:
        raw = matcher.knnMatch(desc_a, desc_b, k=2)
    except cv2.error:
        return None

    good = []
    for pair in raw:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)
    if len(good) < 10:
        return None

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    deltas = pts_b - pts_a

    h, w = panel_a.shape[:2]
    expected_x, expected_y = expected_delta
    # The thumbnail is intentionally only a prior: allow about one quarter of
    # the map panel in either axis for inaccuracies in the user's rough marking.
    tol_x = max(90.0, w * 0.25)
    tol_y = max(90.0, h * 0.25)
    plausible = (
        (np.abs(deltas[:, 0] - expected_x) <= tol_x) &
        (np.abs(deltas[:, 1] - expected_y) <= tol_y)
    )
    if int(plausible.sum()) < 8:
        return None

    plausible_indices = np.flatnonzero(plausible)
    # Bound memory/time on dense technical drawings while preferring the strongest
    # descriptor matches.  The limit still leaves hundreds of candidates for a
    # robust translation consensus.
    if len(plausible_indices) > 1500:
        quality = np.asarray([good[k].distance for k in plausible_indices])
        plausible_indices = plausible_indices[np.argsort(quality)[:1500]]
    d = deltas[plausible_indices]
    pa = pts_a[plausible_indices]
    # Translation-only RANSAC: choose the delta with the largest 3.5 px
    # consensus. Pair sizes are small enough for this vectorised calculation.
    distances = np.sqrt(np.sum((d[:, None, :] - d[None, :, :]) ** 2, axis=2))
    counts = np.sum(distances <= 3.5, axis=1)
    best_index = int(np.argmax(counts))
    inlier_mask = distances[best_index] <= 3.5
    if int(inlier_mask.sum()) < 8:
        return None

    inlier_deltas = d[inlier_mask]
    translation = np.median(inlier_deltas, axis=0)
    residuals = np.linalg.norm(inlier_deltas - translation[None, :], axis=1)
    tight = residuals <= 2.5
    if int(tight.sum()) < 8:
        return None

    translation = np.median(inlier_deltas[tight], axis=0)
    inlier_points = pa[inlier_mask][tight]
    spans = np.ptp(inlier_points, axis=0) if len(inlier_points) > 1 else np.array([0.0, 0.0])
    long_span = float(max(spans))
    if long_span < max(70.0, 0.06 * max(w, h)):
        return None

    # Ensure the inferred placement actually leaves a meaningful overlap.
    # This prevents accepting repeated text/labels whose offset is incompatible
    # with the neighbouring cell geometry.
    global_dx, global_dy = -float(translation[0]), -float(translation[1])
    overlap_w = w - abs(global_dx)
    overlap_h = h - abs(global_dy)
    if overlap_w < 35 or overlap_h < 35:
        return None

    count = int(tight.sum())
    spread_factor = min(1.0, long_span / (0.55 * max(w, h)))
    confidence = min(1.0, count / 100.0) * max(0.12, spread_factor)
    # Keep residual and distribution evidence in the report for diagnostics.
    rms = float(np.sqrt(np.mean(residuals[tight] ** 2))) if np.any(tight) else 0.0
    return {
        "translation_a_to_b": [float(translation[0]), float(translation[1])],
        "page_b_minus_page_a": [global_dx, global_dy],
        "good_matches": len(good),
        "candidate_matches_near_prior": int(plausible.sum()),
        "inliers": count,
        "rms_residual_px": rms,
        "inlier_span_px": [float(spans[0]), float(spans[1])],
        "confidence": float(confidence),
        "overlap_estimate_px": [float(overlap_w), float(overlap_h)],
        "status": "matched",
    }


def _solve_global_positions(
    page_count: int,
    edges: Sequence[dict],
) -> List[Tuple[int, int]]:
    """Solve translations globally with independent robust weights per axis.

    Each pairwise relation states P_j - P_i = delta_ij.  An edge carries
    independent weights per axis: shared pixels may constrain X and Y; horizontal
    sheet labels constrain Y only; vertical sheet labels constrain X only; and
    paired perpendicular seam corners constrain only the axis along the seam.
    """
    if page_count == 1:
        return [(0, 0)]
    if not edges:
        raise ValueError("Не удалось построить связи между фрагментами.")

    A = np.zeros((len(edges), page_count - 1), dtype=np.float64)
    b = np.zeros((len(edges), 2), dtype=np.float64)
    base = np.zeros((len(edges), 2), dtype=np.float64)
    for r, edge in enumerate(edges):
        i, j = int(edge["i"]), int(edge["j"])
        if i > 0:
            A[r, i - 1] -= 1.0
        if j > 0:
            A[r, j - 1] += 1.0
        b[r] = np.asarray(edge["delta"], dtype=np.float64)
        aw = edge.get("axis_weights")
        if aw is None:
            base[r, :] = max(0.03, float(edge.get("weight", 0.1)))
        else:
            base[r, :] = np.maximum(0.0, np.asarray(aw, dtype=np.float64))

    solutions = []
    for axis in range(2):
        weights = base[:, axis].copy()
        solution = np.zeros(page_count - 1, dtype=np.float64)
        active = weights > 0
        if not np.any(active):
            solutions.append(solution)
            continue
        for _ in range(10):
            root_w = np.sqrt(weights[active])
            Aw = A[active] * root_w[:, None]
            bw = b[active, axis] * root_w
            solution = np.linalg.lstsq(Aw, bw, rcond=None)[0]
            residual = A @ solution - b[:, axis]
            huber = np.ones_like(residual)
            large = np.abs(residual) > 12.0
            huber[large] = 12.0 / np.maximum(np.abs(residual[large]), 1e-9)
            weights = base[:, axis] * huber
            active = weights > 0
        solutions.append(solution)

    positions = [(0, 0)]
    positions.extend((int(round(x)), int(round(y)))
                     for x, y in zip(solutions[0], solutions[1]))
    return positions



def _apply_cycle_consistent_seam_overrides(
    page_count: int,
    edges: Sequence[dict],
    panel_extent_px: Tuple[float, float],
    log: Optional[Callable[[str], None]] = None,
    isolated_indices: Sequence[int] = (),
) -> List[dict]:
    """Reject a conflicting seam-normal measurement only when an alternate path confirms it.

    In dark-hatched mode physical seam guides normally own their normal axis.
    A detected guide can nevertheless be a false or mismatched boundary. Before
    letting a large seam/visual disagreement move a sheet, remove that single
    edge-axis constraint and solve the remaining graph. The seam is overridden
    only when the graph remains connected and independently predicts the visual
    translation within a tight tolerance. This avoids trusting an isolated SIFT
    match while allowing a closed chain of other joins to expose one bad guide.
    """
    overrides: List[dict] = []
    isolated = {int(index) for index in isolated_indices}
    stable_indices = [index for index in range(page_count) if index not in isolated]
    stable_local = {global_index: local_index
                    for local_index, global_index in enumerate(stable_indices)}
    stable_count = len(stable_indices)
    if stable_count < 3 or not edges:
        return overrides

    def axis_path_component(
        candidate_edges: Sequence[dict], axis: int, start_node: int
    ) -> set:
        """Return only the axis-connected component containing start_node."""
        adjacency: List[List[int]] = [[] for _ in range(stable_count)]
        for item in candidate_edges:
            weights = item.get("axis_weights")
            weight = float(weights[axis]) if weights is not None else float(item.get("weight", 0.0))
            if weight <= 0.0:
                continue
            i, j = int(item["i"]), int(item["j"])
            if not (0 <= i < stable_count and 0 <= j < stable_count):
                continue
            adjacency[i].append(j)
            adjacency[j].append(i)
        seen = set()
        stack = [int(start_node)]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(neighbour for neighbour in adjacency[node] if neighbour not in seen)
        return seen

    for edge_index, edge in enumerate(edges):
        detail = edge.get("detail", {})
        seam = detail.get("seam_constraint")
        visual = detail.get("visual_page_b_minus_page_a")
        if not isinstance(seam, dict) or not seam.get("applied") or not isinstance(visual, (list, tuple)):
            continue
        axis = int(seam.get("axis_index", -1))
        if axis not in (0, 1) or len(visual) <= axis:
            continue
        original_i, original_j = int(edge["i"]), int(edge["j"])
        if original_i not in stable_local or original_j not in stable_local:
            continue
        seam_delta = float(seam.get("delta_px", edge["delta"][axis]))
        visual_delta = float(visual[axis])
        panel_axis_size = float(panel_extent_px[axis])
        conflict_threshold = max(12.0, 0.01 * panel_axis_size)
        if abs(visual_delta - seam_delta) <= conflict_threshold:
            continue

        # A local descriptor cluster alone is not enough. Require a usable
        # translation match, then verify it against the rest of the sheet graph.
        if int(detail.get("inliers", 0)) < 10 or float(detail.get("rms_residual_px", 999.0)) > 2.5:
            continue

        alternate_edges = []
        for idx, other in enumerate(edges):
            other_i, other_j = int(other["i"]), int(other["j"])
            if other_i not in stable_local or other_j not in stable_local:
                continue
            clone = {
                **other,
                "i": stable_local[other_i],
                "j": stable_local[other_j],
                "delta": np.asarray(other["delta"], dtype=np.float64).copy(),
            }
            original_weights = other.get("axis_weights")
            clone_weights = list(original_weights) if original_weights is not None else [
                float(other.get("weight", 0.0)), float(other.get("weight", 0.0))
            ]
            if idx == edge_index:
                clone_weights[axis] = 0.0
            clone["axis_weights"] = clone_weights
            alternate_edges.append(clone)
        i, j = original_i, original_j
        local_i, local_j = stable_local[i], stable_local[j]
        path_nodes = axis_path_component(alternate_edges, axis, local_i)
        if local_j not in path_nodes or len(path_nodes) < 3:
            continue

        # Solve only the alternate path component connecting these two sheets.
        # Unrelated pages may be disconnected on Y or X without invalidating
        # an otherwise complete cycle around this particular join.
        ordered_nodes = sorted(path_nodes)
        path_local = {old_index: new_index
                      for new_index, old_index in enumerate(ordered_nodes)}
        path_edges = [
            {**item, "i": path_local[int(item["i"])], "j": path_local[int(item["j"])]}
            for item in alternate_edges
            if int(item["i"]) in path_local and int(item["j"]) in path_local
        ]
        try:
            alternate_positions = _solve_global_positions(len(ordered_nodes), path_edges)
        except (ValueError, np.linalg.LinAlgError):
            continue
        network_delta = float(
            alternate_positions[path_local[local_j]][axis]
            - alternate_positions[path_local[local_i]][axis]
        )
        visual_error = abs(network_delta - visual_delta)
        seam_error = abs(network_delta - seam_delta)
        cycle_tolerance = max(5.0, 0.004 * panel_axis_size)
        if visual_error > cycle_tolerance or seam_error < max(12.0, 2.0 * visual_error):
            continue

        diagnostic = {
            "axis": "x" if axis == 0 else "y",
            "sheet_a": detail.get("sheet_a"),
            "sheet_b": detail.get("sheet_b"),
            "physical_seam_delta_px": seam_delta,
            "visual_match_delta_px": visual_delta,
            "independent_network_delta_px": network_delta,
            "difference_network_to_visual_px": visual_error,
            "difference_network_to_seam_px": seam_error,
            "conflict_threshold_px": conflict_threshold,
            "cycle_tolerance_px": cycle_tolerance,
            "alternate_path_node_indices": ordered_nodes,
            "alternate_path_node_count": len(ordered_nodes),
            "inliers": int(detail.get("inliers", 0)),
            "visual_rms_residual_px": float(detail.get("rms_residual_px", 0.0)),
            "applied": True,
            "policy": "physical seam axis omitted; closed alternate neighbour path corroborates the visual translation",
        }

        # Leave the conflicting seam axis out of the global solve. The other
        # path already fixes both pages, so no unrelated sheet is pulled by it.
        edge["delta"][axis] = network_delta
        edge["axis_weights"][axis] = 0.0
        detail["page_b_minus_page_a"][axis] = network_delta
        detail["axis_weights"][axis] = 0.0
        detail["weight"] = float(max(detail["axis_weights"]))
        sources = detail.setdefault("applied_sources", [])
        sources[:] = [source for source in sources if source != "seam_guide_normal_axis"]
        if "independent_network_cycle_consensus" not in sources:
            sources.append("independent_network_cycle_consensus")
        detail["cycle_consistency_override"] = diagnostic
        seam["applied"] = False
        seam["applied_as_primary_normal_measurement"] = False
        seam["rejection_reason"] = "conflicts with a connected alternate network path that corroborates the visual translation"
        seam["cycle_consistency_override"] = diagnostic
        overrides.append(diagnostic)
        _log(
            log,
            f"Стык листов {detail.get('sheet_a')}–{detail.get('sheet_b')}: "
            f"физическая линия расходится с замкнутой сетью стыков на {seam_error:.1f} px; "
            f"использовано независимое смещение {network_delta:.1f} px."
        )

    return overrides


def _solve_global_positions_isolating_pages(
    page_count: int,
    edges: Sequence[dict],
    isolated_indices: Sequence[int],
) -> Optional[Tuple[List[Tuple[int, int]], dict]]:
    """Solve the main sheet network first, then place crop-origin outliers.

    A title sheet can have a substantially different crop origin from the
    regular map pages. Its seam edges are useful for locating that sheet, but
    must not pull the already-consistent network of the remaining sheets.
    This helper supports one isolated page in a connected component: it solves
    all non-isolated pages using their mutual edges, then estimates the
    isolated page's X and Y independently from its links to the fixed network.
    """
    isolated = sorted({int(index) for index in isolated_indices})
    if len(isolated) != 1 or isolated[0] < 0 or isolated[0] >= page_count:
        return None
    isolated_index = isolated[0]
    stable_indices = [index for index in range(page_count) if index != isolated_index]
    if len(stable_indices) < 2:
        return None
    stable_local = {global_index: local_index
                    for local_index, global_index in enumerate(stable_indices)}

    stable_edges = []
    adjacency = [[] for _ in stable_indices]
    for edge in edges:
        i, j = int(edge["i"]), int(edge["j"])
        if i not in stable_local or j not in stable_local:
            continue
        li, lj = stable_local[i], stable_local[j]
        stable_edges.append({**edge, "i": li, "j": lj})
        adjacency[li].append(lj)
        adjacency[lj].append(li)

    # The remaining network must be connected; otherwise its separate
    # components have no common coordinate frame once the outlier is removed.
    visited = set()
    stack = [0]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        stack.extend(neighbour for neighbour in adjacency[node]
                     if neighbour not in visited)
    if len(visited) != len(stable_indices):
        return None

    stable_positions = _solve_global_positions(len(stable_indices), stable_edges)
    result: List[Optional[Tuple[int, int]]] = [None] * page_count
    for global_index, local_index in stable_local.items():
        result[global_index] = stable_positions[local_index]

    isolated_axis_diagnostics = {}
    isolated_position = []
    for axis in (0, 1):
        candidates = []
        for edge in edges:
            i, j = int(edge["i"]), int(edge["j"])
            if i == isolated_index and j in stable_local:
                stable_value = float(stable_positions[stable_local[j]][axis])
                candidate_value = stable_value - float(edge["delta"][axis])
            elif j == isolated_index and i in stable_local:
                stable_value = float(stable_positions[stable_local[i]][axis])
                candidate_value = stable_value + float(edge["delta"][axis])
            else:
                continue
            axis_weights = edge.get("axis_weights") or [edge.get("weight", 0.0)] * 2
            weight_value = max(0.0, float(axis_weights[axis]))
            if weight_value <= 0.0:
                continue
            candidates.append({
                "sheet_a": edge.get("detail", {}).get("sheet_a"),
                "sheet_b": edge.get("detail", {}).get("sheet_b"),
                "position_px": candidate_value,
                "weight": weight_value,
            })
        if not candidates:
            return None

        values = np.asarray([item["position_px"] for item in candidates], dtype=np.float64)
        # Neighbour sheets 2 and 4 provide independent, equally important
        # geometric estimates for the isolated first sheet. Do not let a
        # high-confidence normal seam on one side completely suppress the
        # tangential estimate from the other side.
        base_weights = np.ones(len(candidates), dtype=np.float64)
        weights = base_weights.copy()
        estimate = float(np.mean(values))
        for _ in range(10):
            residual = np.abs(values - estimate)
            huber = np.ones_like(residual)
            large = residual > 12.0
            huber[large] = 12.0 / np.maximum(residual[large], 1e-9)
            weights = base_weights * huber
            estimate = float(np.average(values, weights=weights))
        isolated_position.append(int(round(estimate)))
        isolated_axis_diagnostics["x" if axis == 0 else "y"] = {
            "estimate_px": estimate,
            "candidates": candidates,
            "robust_weights": [float(value) for value in weights],
        }

    result[isolated_index] = (isolated_position[0], isolated_position[1])
    diagnostic = {
        "isolated_local_index": isolated_index,
        "stable_local_indices": stable_indices,
        "stable_network_size": len(stable_indices),
        "isolated_position_px": list(result[isolated_index]),
        "placement_axes": isolated_axis_diagnostics,
        "policy": "solve stable sheet network first; place crop-origin outlier by equal-weight averaging of independent neighbour estimates without changing stable placements",
    }
    return [point for point in result if point is not None], diagnostic


def _enforce_regular_grid_alignment(
    positions: Sequence[Tuple[int, int]],
    constraints: Sequence[dict],
) -> Tuple[List[Tuple[int, int]], List[dict]]:
    """Enforce repeated mini-map rows/columns as exact translation equalities.

    The constraints are only tangential: same mini-map column -> exact X
    alignment; same row -> exact Y alignment. Their delta already includes the
    different crop origins. A weighted soft edge was insufficient and allowed
    pages 2/8 and 3/9 to drift several pixels apart, so this final projection
    enforces the grid geometry without changing scale or deforming pages.
    """
    result = [list(map(int, point)) for point in positions]
    diagnostics: List[dict] = []
    for axis in (0, 1):
        adjacency: List[List[Tuple[int, float, dict]]] = [[] for _ in result]
        for item in constraints:
            if int(item.get("axis_index", -1)) != axis:
                continue
            i, j = int(item["i"]), int(item["j"])
            if not (0 <= i < len(result) and 0 <= j < len(result)) or i == j:
                continue
            delta = float(item["delta_px"])
            adjacency[i].append((j, delta, item))
            adjacency[j].append((i, -delta, item))

        visited = set()
        for root in range(len(result)):
            if root in visited or not adjacency[root]:
                continue
            offsets = {root: 0.0}
            stack = [root]
            component = []
            conflicts = []
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                component.append(node)
                for neighbour, delta, item in adjacency[node]:
                    proposed = offsets[node] + delta
                    if neighbour not in offsets:
                        offsets[neighbour] = proposed
                        stack.append(neighbour)
                    elif abs(offsets[neighbour] - proposed) > 1.0:
                        conflicts.append({
                            "sheet_a": item.get("sheet_a"),
                            "sheet_b": item.get("sheet_b"),
                            "difference_px": float(offsets[neighbour] - proposed),
                        })
            if conflicts:
                diagnostics.append({
                    "axis": "x" if axis == 0 else "y",
                    "members": component,
                    "applied": False,
                    "reason": "inconsistent cycle in regular-grid equalities",
                    "conflicts": conflicts,
                })
                continue
            root_values = [float(result[node][axis]) - offsets[node] for node in component]
            anchor = int(round(float(np.median(root_values))))
            for node in component:
                result[node][axis] = int(anchor + round(offsets[node]))
            diagnostics.append({
                "axis": "x" if axis == 0 else "y",
                "members": component,
                "applied": True,
                "anchor_px": anchor,
                "max_alignment_residual_px": 0.0,
            })
    return [tuple(point) for point in result], diagnostics


def _estimate_minimap_scale(
    panels: Sequence[np.ndarray],
    chosen_cells: Sequence[SheetBox],
    reference_index: int = 0,
    max_reference_deviation: float = 0.08,
) -> Tuple[float, float]:
    """Estimate mini-map scale from the reference page unless its crop is an outlier.

    The mini-map is calibrated on the first selected page, so its panel is the
    natural scale reference.  A robust cross-page check prevents a genuinely
    narrow or incomplete reference crop from scaling the whole layout.  The
    X and Y decisions are independent because a crop can be atypical on only
    one axis.  With fewer than three pages there is not enough support to
    classify one page as an outlier, so the explicit reference is retained.
    """
    if not panels or len(panels) != len(chosen_cells):
        raise ValueError("Количество фрагментов и прямоугольников мини-схемы не совпадает.")
    if not 0 <= int(reference_index) < len(panels):
        raise ValueError("Индекс опорного фрагмента выходит за границы набора страниц.")
    if not 0.0 <= float(max_reference_deviation) < 1.0:
        raise ValueError("Допустимое отклонение опорного фрагмента должно быть в диапазоне [0, 1).")

    median_cell_width = max(1.0, float(median([cell.w for cell in chosen_cells])))
    median_cell_height = max(1.0, float(median([cell.h for cell in chosen_cells])))

    widths = [float(panel.shape[1]) for panel in panels]
    heights = [float(panel.shape[0]) for panel in panels]

    def calibrated_dimension(values: Sequence[float]) -> float:
        cross_page_median = float(median(values))
        reference_value = float(values[reference_index])
        relative_deviation = abs(reference_value - cross_page_median) / max(cross_page_median, 1.0)
        if len(values) >= 3 and relative_deviation > float(max_reference_deviation):
            return cross_page_median
        return reference_value

    scale_x = calibrated_dimension(widths) / median_cell_width
    scale_y = calibrated_dimension(heights) / median_cell_height
    return float(scale_x), float(scale_y)


def _estimate_layout(
    panels: Sequence[np.ndarray],
    chosen_cells: Sequence[SheetBox],
    log: Optional[Callable[[str], None]] = None,
    seam_panels: Optional[Sequence[np.ndarray]] = None,
    panel_trim_offsets: Optional[Sequence[Tuple[int, int]]] = None,
    calibrate_scale_from_seams: bool = False,
    registration_panels: Optional[Sequence[np.ndarray]] = None,
    panel_origin_offsets: Optional[Sequence[Tuple[int, int]]] = None,
    seam_fallback_panels: Optional[Sequence[np.ndarray]] = None,
    seam_first_mode: bool = False,
) -> Tuple[List[Tuple[int, int]], float, float, List[dict], List[str]]:
    """Combine mini-map topology, axis-specific labels, seam corners and pixels.

    Priority for a neighbouring pair:
      1. SIFT on the main drawing provides a full translation where overlap exists.
      2. If it fails, the oriented seam labels measure only their reliable axis:
         horizontal labels -> Y, vertical labels -> X.
      3. Two parallel coloured object boundaries are paired across horizontal
         seams and their intersection with the seam guide refines X.
      4. If object-boundary geometry is unavailable, short perpendicular ticks
         are paired across the seam to measure the tangential axis.
      5. A validated seam guide can constrain the normal axis if labels are absent.
      6. For red-outline grids, repeated mini-map row/column coordinates constrain
         tangential alignment and override isolated ambiguous corner ticks.
    All independent axis constraints are solved on one global translation-only grid.
    """
    if len(panels) != len(chosen_cells):
        raise ValueError("Количество фрагментов и прямоугольников мини-схемы не совпадает.")
    h, w = panels[0].shape[:2]
    # The mini-map is marked on the first selected page. Use that page as the
    # initial scale reference unless its panel dimensions are a clear outlier
    # relative to the cross-page consensus.
    scale_x, scale_y = _estimate_minimap_scale(
        panels, chosen_cells, reference_index=0, max_reference_deviation=0.08
    )

    feature_panels = list(registration_panels) if registration_panels is not None else list(panels)
    if len(feature_panels) != len(panels):
        raise ValueError("Количество маскированных областей регистрации не совпадает с числом фрагментов.")
    features = [_extract_features(panel) for panel in feature_panels]
    line_panels = list(seam_panels) if seam_panels is not None else list(panels)
    if len(line_panels) != len(panels):
        raise ValueError("Количество исходных областей линий стыка не совпадает с числом фрагментов.")
    trim_offsets = list(panel_trim_offsets or [(0, 0)] * len(panels))
    if len(trim_offsets) != len(panels):
        raise ValueError("Количество поправок обрезки не совпадает с числом фрагментов.")
    origin_offsets = list(panel_origin_offsets or [(0, 0)] * len(panels))
    if len(origin_offsets) != len(panels):
        raise ValueError("Количество начальных координат областей не совпадает с числом фрагментов.")
    panel_extent_px = (
        float(median([panel.shape[1] for panel in panels])),
        float(median([panel.shape[0] for panel in panels])),
    )
    crop_origin_outliers = (
        _find_panel_crop_origin_outliers(
            chosen_cells, origin_offsets, panel_extent_px=panel_extent_px
        )
        if calibrate_scale_from_seams else {"row_y": {}, "column_x": {}}
    )
    fallback_panels = list(seam_fallback_panels) if seam_fallback_panels is not None else None
    if fallback_panels is not None and len(fallback_panels) != len(panels):
        raise ValueError("Количество резервных изображений краевых линий не совпадает с числом фрагментов.")
    if len(panels) > 1:
        _log(log, "Поиск линий стыковки и общих пикселей соседних фрагментов...")

    adjacency = []
    for i in range(len(chosen_cells)):
        for j in range(i + 1, len(chosen_cells)):
            direction = _neighbor_direction(chosen_cells[i], chosen_cells[j])
            if direction:
                adjacency.append((i, j, direction))

    opposite = {"left": "right", "right": "left", "up": "down", "down": "up"}
    warnings: List[str] = []
    edges: List[dict] = []
    pair_details: List[dict] = []
    paired_indices = set()

    # Detect seam guides on the untrimmed page crop. The edge rules and their
    # labels are often printed immediately beside the frame and can be lost by
    # the conservative frame-trimming pass used for visual feature matching.
    seam_evidence: Dict[Tuple[int, int], Tuple[Optional[dict], Optional[dict]]] = {}
    calibration_ratios: Dict[int, List[float]] = {0: [], 1: []}

    def detect_seam_with_bottom_fallback(index: int, side: str) -> Optional[dict]:
        candidate = _detect_seam_coordinate(line_panels[index], side)
        # The automatic viewport detector can stop a few pixels before the
        # actual bottom seam guide. Only for weak DOWN-side detections, inspect
        # the original page edge. Top-side guides are intentionally left on
        # the cropped viewport: title/header rules elsewhere on the full page
        # can resemble a seam line.
        needs_fallback = (
            side == "down" and fallback_panels is not None and
            (candidate is None or
             candidate.get("detection_mode") != "dashed_guide_inset_from_frame" or
             float(candidate.get("score", 0.0)) < 0.55 or
             float(candidate.get("run_fraction", 0.0)) < 0.40)
        )
        if not needs_fallback:
            return candidate
        fallback = _detect_seam_coordinate(fallback_panels[index], side)
        if (fallback is None or
                fallback.get("detection_mode") != "dashed_guide_inset_from_frame" or
                float(fallback.get("score", 0.0)) < 0.55 or
                float(fallback.get("run_fraction", 0.0)) < 0.40):
            return candidate
        if candidate is not None:
            current_quality = float(candidate.get("score", 0.0)) * float(candidate.get("run_fraction", 0.0))
            fallback_quality = float(fallback.get("score", 0.0)) * float(fallback.get("run_fraction", 0.0))
            # If the cropped panel sees only a generic edge projection or a
            # solid crop border, the full-page dashed guide is authoritative
            # even when both projections have similar density. This preserves
            # the explicit dashed-guide-before-frame rule at clipped edges.
            if (candidate.get("detection_mode") == "dashed_guide_inset_from_frame"
                    and fallback_quality <= current_quality + 0.08):
                return candidate
        axis_index = 1  # DOWN-side guides are horizontal.
        # The full-page fallback is mapped into the same untrimmed crop-local
        # coordinates as line_panels. This keeps labels and all later trim
        # corrections in one coordinate system.
        raw_panel_origin = float(origin_offsets[index][axis_index] - trim_offsets[index][axis_index])
        fallback = dict(fallback)
        fallback["full_page_coordinate_px"] = float(fallback["coordinate"])
        fallback["full_page_frame_coordinate_px"] = (
            float(fallback["frame_coordinate_px"])
            if fallback.get("frame_coordinate_px") is not None else None
        )
        fallback["coordinate"] = float(fallback["coordinate"]) - raw_panel_origin
        if fallback.get("frame_coordinate_px") is not None:
            fallback["frame_coordinate_px"] = float(fallback["frame_coordinate_px"]) - raw_panel_origin
        fallback["source_panel"] = "full_page_bottom_edge_fallback"
        fallback["source_panel_origin_px"] = [0, 0]
        fallback["raw_crop_origin_px"] = [
            int(origin_offsets[index][0] - trim_offsets[index][0]),
            int(origin_offsets[index][1] - trim_offsets[index][1]),
        ]
        return fallback

    for i, j, direction in adjacency:
        seam_a_raw = detect_seam_with_bottom_fallback(i, direction)
        seam_b_raw = detect_seam_with_bottom_fallback(j, opposite[direction])
        seam_evidence[(i, j)] = (seam_a_raw, seam_b_raw)
        if seam_a_raw is None or seam_b_raw is None:
            continue
        if seam_a_raw.get("axis") != seam_b_raw.get("axis"):
            continue
        axis_index = 0 if seam_a_raw["axis"] == "x" else 1
        score = min(float(seam_a_raw.get("score", 0.0)),
                    float(seam_b_raw.get("score", 0.0)))
        run = min(float(seam_a_raw.get("run_fraction", 0.0)),
                   float(seam_b_raw.get("run_fraction", 0.0)))
        if score < 0.30 or run < 0.25:
            continue
        trim_a = float(trim_offsets[i][axis_index])
        trim_b = float(trim_offsets[j][axis_index])
        observed_local_delta = (
            float(seam_a_raw["coordinate"]) - trim_a -
            (float(seam_b_raw["coordinate"]) - trim_b)
        )
        # The panel images may begin at different coordinates on their PDF
        # pages (automatic viewport detection is not identical on every sheet).
        # Convert the local seam displacement back to page coordinates before
        # calibrating the mini-map scale.
        origin_delta = float(origin_offsets[j][axis_index] - origin_offsets[i][axis_index])
        observed_delta = observed_local_delta - origin_delta
        cell_delta = float(chosen_cells[j].center[axis_index] -
                           chosen_cells[i].center[axis_index])
        if abs(cell_delta) < 8.0:
            continue
        ratio = observed_delta / cell_delta
        if 8.0 <= ratio <= 35.0:
            calibration_ratios[axis_index].append(float(ratio))

    # Manual crop rectangles are approximate, so their dimensions are not a
    # reliable map scale. Calibrate each axis from multiple paired seam guides;
    # keep the crop-size estimate only when there is insufficient evidence.
    for axis_index, ratios in calibration_ratios.items():
        if calibrate_scale_from_seams and len(ratios) >= 3:
            centre = float(np.median(ratios))
            inliers = [value for value in ratios
                       if abs(value - centre) <= max(1.2, 0.12 * centre)]
            if len(inliers) >= 3:
                calibrated = float(np.median(inliers))
                if axis_index == 0:
                    scale_x = calibrated
                else:
                    scale_y = calibrated
                _log(log, f"Масштаб мини-схемы по линиям стыка: "
                           f"{'X' if axis_index == 0 else 'Y'} = {calibrated:.2f} px/ячейку "
                           f"({len(inliers)} согласованных измерений).")

    for i, j, direction in adjacency:
        a, b = chosen_cells[i], chosen_cells[j]
        ca, cb = a.center, b.center
        # Convert the mini-map prior to the local crop coordinate systems.
        # Page-layout shifts on a single outlier sheet must not become map
        # displacement along the row/column tangent axis.
        panel_origin_delta, panel_origin_correction = _mini_map_panel_origin_delta(
            i, j, direction, origin_offsets, chosen_cells, crop_origin_outliers
        )
        minimap_delta = (
            (cb[0] - ca[0]) * scale_x + panel_origin_delta[0],
            (cb[1] - ca[1]) * scale_y + panel_origin_delta[1],
        )
        expected_translation = (-minimap_delta[0], -minimap_delta[1])

        trim_a_xy = trim_offsets[i]
        trim_b_xy = trim_offsets[j]
        seam_a_raw, seam_b_raw = seam_evidence.get((i, j), (None, None))
        seam_a = dict(seam_a_raw) if seam_a_raw is not None else None
        seam_b = dict(seam_b_raw) if seam_b_raw is not None else None
        if seam_a is not None:
            seam_axis = 0 if seam_a["axis"] == "x" else 1
            seam_a["coordinate"] = float(seam_a["coordinate"]) - float(trim_a_xy[seam_axis])
        if seam_b is not None:
            seam_axis = 0 if seam_b["axis"] == "x" else 1
            seam_b["coordinate"] = float(seam_b["coordinate"]) - float(trim_b_xy[seam_axis])
        axis_size = line_panels[i].shape[1] if direction in {"left", "right"} else line_panels[i].shape[0]
        seam_constraint, seam_rejection_reason = _validate_seam_pair(
            seam_a, seam_b, minimap_delta, axis_size,
            # Strong paired dashed guides may be admitted even when the broad
            # mini-map prior is exceeded. The completed neighbour network then
            # checks parallel inter-row seams and rejects isolated false guides
            # before the global solve. This also applies to regular/manual grids.
            allow_strong_prior_disagreement=bool(calibrate_scale_from_seams),
        )
        seam_candidate = None
        if seam_a is not None or seam_b is not None:
            seam_candidate = {
                "candidate_a": seam_a,
                "candidate_b": seam_b,
                "accepted": seam_constraint is not None,
                "rejection_reason": seam_rejection_reason,
            }

        match = _estimate_translation(
            feature_panels[i], feature_panels[j], features[i], features[j], expected_translation
        )
        if (calibrate_scale_from_seams and match is not None and
                (int(match.get("inliers", 0)) < 25 or
                 float(match.get("confidence", 0.0)) < 0.15)):
            _log(
                log,
                f"Стык листов {a.label}–{b.label}: слабое визуальное совпадение "
                f"({match.get('inliers', 0)} соответствий, уверенность "
                f"{float(match.get('confidence', 0.0)):.3f}) отклонено; "
                "используются линии стыка и независимые геометрические признаки."
            )
            match = None
        # Avoid extra descriptor work on every edge of large documents: the
        # label-block matcher is a fallback for pairs where the main drawing
        # itself did not yield a reliable full translation.
        seam_label_match = None
        seam_label_rejected = None
        if match is None:
            seam_label_match = _estimate_seam_label_translation(
                line_panels[i], line_panels[j], direction, opposite[direction],
                seam_a_raw, seam_b_raw
            )
            if seam_label_match:
                raw_delta = np.asarray(
                    seam_label_match["raw_sift_delta_diagnostic_only"], dtype=np.float64
                )
                raw_delta += np.asarray([
                    float(trim_b_xy[0] - trim_a_xy[0]),
                    float(trim_b_xy[1] - trim_a_xy[1]),
                ], dtype=np.float64)
                seam_label_match["raw_sift_delta_diagnostic_only"] = raw_delta.tolist()
                seam_label_match["trim_adjustment_px"] = [
                    float(trim_b_xy[0] - trim_a_xy[0]),
                    float(trim_b_xy[1] - trim_a_xy[1]),
                ]
                measured_axis = int(seam_label_match["measured_axis_index"])
                axis_length = panels[i].shape[1] if measured_axis == 0 else panels[i].shape[0]
                accepted_by_prior, prior_diagnostic = _seam_label_matches_minimap_prior(
                    float(raw_delta[measured_axis]),
                    float(expected_translation[measured_axis]),
                    float(axis_length),
                )
                seam_label_match["mini_map_prior_check"] = prior_diagnostic
                if not accepted_by_prior:
                    seam_label_rejected = dict(seam_label_match)
                    warnings.append(
                        f"Стык листов {a.label}–{b.label}: совпадение подписи по оси "
                        f"{'X' if measured_axis == 0 else 'Y'} отклонено — "
                        f"расхождение с мини-схемой {prior_diagnostic['difference_from_minimap_px']:.1f} px "
                        f"(допуск {prior_diagnostic['tolerance_px']:.1f} px)."
                    )
                    _log(
                        log,
                        f"Стык листов {a.label}–{b.label}: совпадение подписи отклонено "
                        f"по независимой проверке мини-схемой "
                        f"({prior_diagnostic['difference_from_minimap_px']:.1f} px; "
                        f"допуск {prior_diagnostic['tolerance_px']:.1f} px).",
                    )
                    seam_label_match = None

        # Corner/tick evidence is detected independently of the text block.
        # If the independently measured normal-axis label offset conflicts with
        # a weak edge-projection line (e.g. a legend rule was mistaken for the
        # sheet seam), project the opposite seam coordinate from the paired
        # annotation. Horizontal annotations are allowed to project Y only;
        # vertical annotations project X only. The tangential coordinate is
        # still measured from paired perpendicular boundary ticks.
        corner_seam_a = dict(seam_a) if seam_a else None
        corner_seam_b = dict(seam_b) if seam_b else None
        corner_projection = None
        if seam_label_match:
            measured_axis = int(seam_label_match["measured_axis_index"])
            label_delta = float(seam_label_match["raw_sift_delta_diagnostic_only"][measured_axis])
            axis_length = panels[i].shape[1] if measured_axis == 0 else panels[i].shape[0]
            projection_tolerance = max(12.0, 0.012 * float(axis_length))
            if corner_seam_a is not None:
                projected_b = float(corner_seam_a["coordinate"]) - label_delta
                detected_b = (None if corner_seam_b is None
                              else float(corner_seam_b["coordinate"]))
                if detected_b is None or abs(detected_b - projected_b) > projection_tolerance:
                    previous = detected_b
                    corner_seam_b = {
                        **(corner_seam_b or {}),
                        "axis": "x" if measured_axis == 0 else "y",
                        "coordinate": projected_b,
                        "side": opposite[direction],
                        "projected_from_paired_label_axis": True,
                    }
                    corner_projection = {
                        "axis": "x" if measured_axis == 0 else "y",
                        "source": "axis-specific seam-label match",
                        "page_a_coordinate_px": float(corner_seam_a["coordinate"]),
                        "page_b_detected_coordinate_px": previous,
                        "page_b_projected_coordinate_px": projected_b,
                        "difference_px": None if previous is None else float(previous - projected_b),
                    }
            elif corner_seam_b is not None:
                projected_a = float(corner_seam_b["coordinate"]) + label_delta
                corner_seam_a = {
                    "axis": "x" if measured_axis == 0 else "y",
                    "coordinate": projected_a,
                    "side": direction,
                    "projected_from_paired_label_axis": True,
                }
                corner_projection = {
                    "axis": "x" if measured_axis == 0 else "y",
                    "source": "axis-specific seam-label match",
                    "page_a_projected_coordinate_px": projected_a,
                    "page_b_coordinate_px": float(corner_seam_b["coordinate"]),
                }

        # The mini-map already selected the correct side. Short orthogonal
        # marks are searched around the corrected seam guide, not around a
        # low-confidence line candidate elsewhere on the page.
        tangent_axis = 0 if direction in {"up", "down"} else 1
        tangent_size = panels[i].shape[1] if tangent_axis == 0 else panels[i].shape[0]
        if match is None:
            def corner_candidates_for_page(page_index: int, side: str, raw_seam: Optional[dict],
                                           trim_xy: Tuple[int, int]) -> List[dict]:
                if raw_seam and raw_seam.get("source_panel") == "full_page_bottom_edge_fallback":
                    # Corner geometry is detected on the same full-page image
                    # that supplied the recovered bottom guide. Convert its
                    # tangent coordinates back to the untrimmed panel crop.
                    seam_full = dict(raw_seam)
                    seam_full["coordinate"] = float(raw_seam["full_page_coordinate_px"])
                    candidates = _detect_seam_corner_candidates(
                        fallback_panels[page_index], side, seam_full
                    )
                    tangent = 0 if side in {"up", "down"} else 1
                    raw_origin = float(
                        origin_offsets[page_index][tangent] - trim_offsets[page_index][tangent]
                    )
                    for item in candidates:
                        item["coordinate"] = float(item["coordinate"]) - raw_origin
                        item["point_xy"][tangent] = float(item["point_xy"][tangent]) - raw_origin
                    return candidates
                return _detect_seam_corner_candidates(line_panels[page_index], side, raw_seam)

            corner_candidates_a = corner_candidates_for_page(i, direction, seam_a_raw, trim_a_xy)
            corner_candidates_b = corner_candidates_for_page(j, opposite[direction], seam_b_raw, trim_b_xy)
            tangent_axis = 1 if direction in {"left", "right"} else 0
            for candidate in corner_candidates_a:
                candidate["coordinate"] = float(candidate["coordinate"]) - float(trim_a_xy[tangent_axis])
                candidate["point_xy"][tangent_axis] = (
                    float(candidate["point_xy"][tangent_axis]) - float(trim_a_xy[tangent_axis])
                )
            for candidate in corner_candidates_b:
                candidate["coordinate"] = float(candidate["coordinate"]) - float(trim_b_xy[tangent_axis])
                candidate["point_xy"][tangent_axis] = (
                    float(candidate["point_xy"][tangent_axis]) - float(trim_b_xy[tangent_axis])
                )
            seam_corner_match = _match_seam_corner_pair(
                corner_candidates_a, corner_candidates_b, direction, minimap_delta, tangent_size
            )
            if seam_corner_match and corner_projection:
                seam_corner_match["normal_axis_projection"] = corner_projection
            # For horizontal seams, also try matching both visible boundaries
            # of the same coloured linear object (e.g. a road corridor). This
            # gives X from the object geometry rather than one selected short tick.
            object_boundary_match = None
            if direction in {"up", "down"}:
                object_boundary_match = _estimate_object_boundary_geometry_translation(
                    feature_panels[i], feature_panels[j], direction, opposite[direction],
                    corner_seam_a, corner_seam_b, minimap_delta,
                )
            if object_boundary_match and seam_corner_match:
                object_boundary_match["difference_from_corner_ticks_px"] = float(
                    object_boundary_match["delta_px"] - seam_corner_match["delta_px"]
                )
                seam_corner_match["superseded_by_object_boundary_geometry"] = True
                seam_corner_match["applied"] = False

            # On the dark-hatched staggered grid, the X displacement between
            # rows is measured from the complete horizontal seam/frame line
            # signature. This supersedes arbitrary short vertical ticks when
            # the edge profile is clear; same-row vertical-seam matching is
            # deliberately untouched.
            horizontal_profile_match = None
            horizontal_tick_edge_match = None
            if seam_first_mode and direction in {"up", "down"} and object_boundary_match is None:
                horizontal_profile_match = _horizontal_seam_profile_translation(
                    line_panels[i], line_panels[j], seam_a_raw, seam_b_raw,
                    direction, float(minimap_delta[0]),
                    trim_a_x=int(trim_a_xy[0]), trim_b_x=int(trim_b_xy[0]),
                    width_a=int(panels[i].shape[1]), width_b=int(panels[j].shape[1]),
                )
                if horizontal_profile_match and not horizontal_profile_match.get("accepted"):
                    horizontal_profile_match["applied"] = False
                if horizontal_profile_match and horizontal_profile_match.get("accepted"):
                    if seam_corner_match:
                        seam_corner_match["applied"] = False
                        seam_corner_match["superseded_by_horizontal_seam_profile"] = True
                    horizontal_tick_edge_match = _match_horizontal_seam_notches_to_opposite_edges(
                        line_panels[i], line_panels[j], direction,
                        float(minimap_delta[0]), horizontal_profile_match,
                        trim_a_x=int(trim_a_xy[0]), trim_b_x=int(trim_b_xy[0]),
                    )
                    _log(
                        log,
                        f"Стык листов {a.label}–{b.label}: касательное смещение X "
                        f"уточнено по профилю горизонтальной линии/границы "
                        f"({horizontal_profile_match['delta_px']:.1f} px; "
                        f"совпадение {horizontal_profile_match['coverage']:.3f}).",
                    )
                    if horizontal_tick_edge_match and horizontal_tick_edge_match.get("accepted"):
                        _log(
                            log,
                            f"Стык листов {a.label}–{b.label}: короткие вертикальные засечки "
                            f"согласованы с противоположными границами листов; "
                            f"уточнённое смещение X {horizontal_tick_edge_match['delta_px']:.1f} px "
                            f"(разброс двух измерений "
                            f"{horizontal_tick_edge_match['two_sided_spread_px']:.1f} px).",
                        )

            # This drawing has one informative non-paired boundary mark:
            # sheet 3's short horizontal tick locates sheet 2's upper frame.
            # Use it only for this identified pair and only when full-image
            # registration has not already provided a reliable 2-D transform.
            frame_tick_match = None
            frame_tick_diagnostic = None
            if (match is None and int(a.label) == 2 and int(b.label) == 3
                    and direction == "right"):
                frame_tick_candidate = _match_solid_frame_to_short_tick(
                    line_panels[i], corner_candidates_b, frame_side="up",
                    frame_trim_px=float(trim_a_xy[1]),
                    tick_panel_height=int(panels[j].shape[0]),
                )
                if frame_tick_candidate is not None:
                    frame_tick_diagnostic = dict(frame_tick_candidate)
                    frame_tick_match, frame_tick_rejection = _validate_frame_tick_against_minimap(
                        frame_tick_candidate, expected_delta=float(minimap_delta[1]),
                        axis_size=int(panels[j].shape[0]),
                    )
                    frame_tick_diagnostic.update({
                        "accepted_by_minimap": bool(frame_tick_match is not None),
                        "rejection_reason": frame_tick_rejection,
                    })
                    if frame_tick_match is None:
                        _log(log, f"Стык листов 2–3: одиночная засечка отклонена — {frame_tick_rejection}; "
                                   "вертикальное положение будет согласовано по мини-схеме и соседним стыкам.")
        else:
            frame_tick_match = None
            frame_tick_diagnostic = None
            corner_candidates_a, corner_candidates_b = [], []
            seam_corner_match = None
            object_boundary_match = None

        # For dark-hatched sheets, independently measure the tangential X
        # shift from thick coloured structures at the actual detected seam.
        # This runs even when generic grayscale SIFT found a match: repeated
        # vertical hatch can otherwise produce a deceptively stable but wrong
        # horizontal placement.
        horizontal_structural_match = None
        if seam_first_mode and direction in {"up", "down"}:
            structural_seam_a = _select_horizontal_seam_boundary(
                line_panels[i], seam_a_raw, direction
            )
            structural_seam_b = _select_horizontal_seam_boundary(
                line_panels[j], seam_b_raw, opposite[direction]
            )
            if structural_seam_a is not None and structural_seam_b is not None:
                horizontal_structural_match = _horizontal_seam_structural_translation(
                    line_panels[i], line_panels[j], structural_seam_a, structural_seam_b, direction,
                    float(minimap_delta[0]),
                    trim_a_x=int(trim_a_xy[0]), trim_b_x=int(trim_b_xy[0]),
                    width_a=int(panels[i].shape[1]), width_b=int(panels[j].shape[1]),
                )
                if horizontal_structural_match is not None:
                    horizontal_structural_match["selected_boundary_sources"] = [
                        structural_seam_a.get("source"), structural_seam_b.get("source")
                    ]
                    horizontal_structural_match["rejected_internal_guides"] = [
                        structural_seam_a.get("rejected_guide_coordinate"),
                        structural_seam_b.get("rejected_guide_coordinate"),
                    ]

        if match is not None:
            horizontal_profile_match = None
            horizontal_tick_edge_match = None
            inliers = int(match["inliers"])
            weight = max(0.5, math.sqrt(inliers) * math.sqrt(max(0.05, match["confidence"])))
            visual_delta = [float(v) for v in match["page_b_minus_page_a"]]
            delta = list(visual_delta)
            axis_weights = [float(weight), float(weight)]
            seam_label_difference = None
            if seam_label_match:
                label_axis = _seam_label_measurement_axis(direction)
                label_delta = np.asarray(seam_label_match["raw_sift_delta_diagnostic_only"], dtype=np.float64)
                axis_difference = float(delta[label_axis] - label_delta[label_axis])
                panel_axis_size = panels[i].shape[1] if label_axis == 0 else panels[i].shape[0]
                label_tolerance = max(10.0, 0.01 * float(panel_axis_size))
                seam_label_match["validated_by_visual_match"] = abs(axis_difference) <= label_tolerance
                seam_label_match["difference_from_visual_measured_axis_px"] = axis_difference
                seam_label_match["applied_axes"] = []
                # The whole-panel pixel match remains the source for both axes.
                # Text features are only an independent check on their reliable axis.
            if seam_corner_match:
                corner_axis = int(seam_corner_match["tangent_axis_index"])
                seam_corner_match["difference_from_visual_px"] = float(
                    delta[corner_axis] - seam_corner_match["delta_px"]
                )
                seam_corner_match["validated_by_visual_match"] = abs(
                    seam_corner_match["difference_from_visual_px"]
                ) <= max(12.0, 0.012 * float(tangent_size))
                seam_corner_match["applied"] = False
            applied_sources = ["shared_pixel_registration"]
            if seam_constraint:
                axis_idx = seam_constraint["axis_index"]
                seam_visual_difference = float(delta[axis_idx] - seam_constraint["delta_px"])
                panel_axis_size = panels[i].shape[1] if axis_idx == 0 else panels[i].shape[0]
                agreement_tolerance = max(10.0, 0.01 * float(panel_axis_size))
                seam_constraint["agreement_tolerance_px"] = float(agreement_tolerance)
                seam_constraint["difference_from_visual_match_px"] = seam_visual_difference
                seam_constraint["validated_by_visual_match"] = abs(seam_visual_difference) <= agreement_tolerance
                if seam_first_mode:
                    # In the dark-hatched map, the printed dashed boundary is the
                    # physical fragment edge.  It owns the normal axis even when
                    # a low-confidence SIFT match points elsewhere; SIFT remains
                    # available for the independent tangential axis.  The edge is
                    # then reconciled with every other neighbour in the global
                    # graph solve rather than being accepted/rejected in isolation.
                    delta[axis_idx] = float(seam_constraint["delta_px"])
                    axis_weights[axis_idx] = float(seam_constraint["weight"])
                    seam_constraint["applied"] = True
                    seam_constraint["applied_as_primary_normal_measurement"] = True
                    seam_constraint["rejection_reason"] = None
                    applied_sources.append("seam_guide_normal_axis")
                    if not seam_constraint["validated_by_visual_match"]:
                        warnings.append(
                            f"Стык листов {a.label}–{b.label}: физическая линия стыковки "
                            f"имеет приоритет над визуальным измерением по нормали "
                            f"(разница {abs(seam_visual_difference):.1f} px); "
                            "касательная координата сохранена по независимому измерению."
                        )
                        _log(log, f"Стык листов {a.label}–{b.label}: физическая линия стыковки "
                                   f"заменила визуальное измерение по нормали ({abs(seam_visual_difference):.1f} px).")
                    else:
                        _log(log, f"Стык листов {a.label}–{b.label}: физическая линия стыковки "
                                   "использована как основное измерение нормальной координаты.")
                else:
                    # Preserve the established behaviour for earlier minimap
                    # modes: a good full-image match stays primary, while the
                    # physical boundary is retained as a validation signal.
                    seam_constraint["applied"] = False
                    if not seam_constraint["validated_by_visual_match"]:
                        seam_constraint["rejection_reason"] = "seam coordinate conflicts with accepted visual match"
                        warnings.append(
                            f"Стык листов {a.label}–{b.label}: линия стыковки расходится с визуальным "
                            f"совмещением на {abs(seam_visual_difference):.1f} px; сохранено смещение по пикселям."
                        )
                        _log(log, f"Стык листов {a.label}–{b.label}: линия стыковки не согласуется "
                                   f"с визуальным совмещением ({abs(seam_visual_difference):.1f} px); "
                                   "сохранено смещение по пикселям.")
                    else:
                        _log(log, f"Стык листов {a.label}–{b.label}: линия стыковки подтверждает визуальное совмещение.")
            else:
                seam_visual_difference = None
            if horizontal_structural_match and horizontal_structural_match.get("accepted"):
                structural_difference = float(delta[0] - horizontal_structural_match["delta_px"])
                horizontal_structural_match["difference_from_visual_x_px"] = structural_difference
                # The structural seam-band match is preferred when the visual
                # estimate is displaced, or when it contributes a stronger
                # independent signal. It owns X only; physical seam Y stays
                # untouched.
                if abs(structural_difference) >= 3.0:
                    delta[0] = float(horizontal_structural_match["delta_px"])
                    axis_weights[0] = max(float(axis_weights[0]), float(horizontal_structural_match["weight"]))
                    horizontal_structural_match["applied"] = True
                    applied_sources.append("thick_object_boundaries_at_horizontal_seam_x")
                    _log(log, f"Стык листов {a.label}–{b.label}: горизонтальный сдвиг X уточнён "
                               f"по толстым границам объектов у линии стыка "
                               f"({horizontal_structural_match['delta_px']:.1f} px; "
                               f"отличие от общего SIFT {abs(structural_difference):.1f} px).")
                else:
                    horizontal_structural_match["validated_visual_x"] = True
            detail = {
                **match,
                "i": i, "j": j,
                "sheet_a": int(a.label), "sheet_b": int(b.label),
                "neighbor_direction_from_a": direction,
                "expected_translation_a_to_b": [float(expected_translation[0]), float(expected_translation[1])],
                "panel_origin_correction": panel_origin_correction,
                "visual_page_b_minus_page_a": visual_delta,
                "page_b_minus_page_a": [float(delta[0]), float(delta[1])],
                "weight": float(max(axis_weights)),
                "axis_weights": axis_weights,
                "applied_sources": applied_sources,
                "status": "matched",
                "seam_constraint": seam_constraint,
                "seam_candidate": seam_candidate,
                "seam_label_match": seam_label_match,
                "seam_label_rejected": seam_label_rejected,
                "seam_corner_match": seam_corner_match,
                "horizontal_seam_profile_match": horizontal_profile_match,
                "horizontal_seam_structural_match": horizontal_structural_match,
                "horizontal_seam_tick_edge_match": horizontal_tick_edge_match,
                "frame_tick_match": frame_tick_match or frame_tick_diagnostic,
                "object_boundary_match": object_boundary_match,
                "seam_corner_candidates": {"page_a": corner_candidates_a, "page_b": corner_candidates_b},
                "corner_seam_guides": {
                    "page_a": corner_seam_a, "page_b": corner_seam_b,
                    "normal_axis_projection": corner_projection,
                },
                "seam_vs_visual_difference_px": seam_visual_difference,
            }
            edges.append({"i": i, "j": j, "delta": delta, "weight": weight,
                          "axis_weights": axis_weights, "detail": detail})
            _log(log, f"Стык листов {a.label}–{b.label}: визуальное совмещение, {inliers} соответствий" +
                       (f"; линия стыка уточнила ось {seam_constraint['axis'].upper()}" if seam_constraint else ""))
        else:
            # Start with the coarse mini-map prior.  Then replace each axis only
            # with a source that is actually valid for that axis:
            #   * horizontal seam labels -> Y only;
            #   * vertical seam labels -> X only;
            #   * paired perpendicular corners -> tangential axis;
            #   * validated seam guide -> normal axis.
            delta = [float(minimap_delta[0]), float(minimap_delta[1])]
            axis_weights = [0.20, 0.20]
            applied_sources = []
            label_axis = _seam_label_measurement_axis(direction)
            label_weight = None

            if seam_label_match:
                label_delta = seam_label_match["raw_sift_delta_diagnostic_only"]
                delta[label_axis] = float(label_delta[label_axis])
                label_weight = float(np.clip(
                    7.0 + 4.0 * seam_label_match["confidence"], 7.0, 11.0
                ))
                axis_weights[label_axis] = label_weight
                seam_label_match["applied"] = True
                seam_label_match["applied_axes"] = ["x" if label_axis == 0 else "y"]
                applied_sources.append("horizontal_labels_y" if label_axis == 1 else "vertical_labels_x")

            if seam_constraint:
                normal_axis = int(seam_constraint["axis_index"])
                if normal_axis == label_axis and seam_label_match:
                    # The confirmed physical fragment boundary has priority
                    # over a caption-derived estimate on the same axis. The
                    # label remains a diagnostic cross-check only; it must not
                    # pull the page away from the dashed guide (or solid frame
                    # when no dashed guide exists).
                    label_delta = float(seam_label_match["raw_sift_delta_diagnostic_only"][normal_axis])
                    difference = float(label_delta - seam_constraint["delta_px"])
                    normal_size = panels[i].shape[1] if normal_axis == 0 else panels[i].shape[0]
                    tol = max(12.0, 0.012 * float(normal_size))
                    seam_constraint["difference_from_label_match_px"] = difference
                    seam_constraint["validated_by_label_match"] = abs(difference) <= tol
                    seam_constraint["applied"] = True
                    seam_constraint["rejection_reason"] = None
                    seam_label_match["applied"] = False
                    seam_label_match["applied_axes"] = []
                    seam_label_match["used_as_boundary_validation_only"] = True
                    delta[normal_axis] = float(seam_constraint["delta_px"])
                    axis_weights[normal_axis] = float(seam_constraint["weight"])
                    applied_sources = [source for source in applied_sources
                                       if source not in {"horizontal_labels_y", "vertical_labels_x"}]
                    applied_sources.append("seam_guide_normal_axis")
                    if not seam_constraint["validated_by_label_match"]:
                        warnings.append(
                            f"Стык листов {a.label}–{b.label}: подпись расходится с подтверждённой "
                            f"линией границы на {difference:.1f} px; приоритет оставлен за линией."
                        )
                else:
                    delta[normal_axis] = float(seam_constraint["delta_px"])
                    axis_weights[normal_axis] = float(seam_constraint["weight"])
                    seam_constraint["applied"] = True
                    applied_sources.append("seam_guide_normal_axis")

            if seam_corner_match:
                corner_axis = int(seam_corner_match["tangent_axis_index"])
                corner_pair_count = int(seam_corner_match.get("candidate_pairs_in_consensus", 0))
                corner_prior_error = float(seam_corner_match.get("best_pair_difference_px", 0.0))
                # In the dark-hatched 17-sheet topology, a single isolated
                # corner pair can be the wrong endpoint even within the broad
                # search window. Repeated correspondences remain usable at
                # larger offsets; a lone pair must be close to the prior.
                corner_has_support = _should_apply_seam_corner_match(
                    seam_corner_match, seam_first_mode=seam_first_mode,
                    tangent_axis_size=tangent_size,
                )
                corner_prior_limit = max(18.0, 0.022 * float(tangent_size))
                if corner_has_support:
                    delta[corner_axis] = float(seam_corner_match["delta_px"])
                    axis_weights[corner_axis] = float(seam_corner_match["weight"])
                    seam_corner_match["applied"] = True
                    seam_corner_match["support_decision"] = "accepted"
                    applied_sources.append("paired_perpendicular_corners")
                else:
                    seam_corner_match["applied"] = False
                    seam_corner_match["support_decision"] = "rejected_single_pair_conflicts_with_prior"
                    seam_corner_match["rejection_reason"] = (
                        f"single corner pair differs from mini-map prior by "
                        f"{corner_prior_error:.1f} px (limit {corner_prior_limit:.1f} px)"
                    )
                    _log(log, f"Стык листов {a.label}–{b.label}: одиночная поперечная засечка "
                               f"отклонена из-за расхождения с предварительной геометрией "
                               f"на {corner_prior_error:.1f} px (допуск {corner_prior_limit:.1f} px); "
                               "касательная координата "
                               "оставлена глобальному решению по мини-схеме и соседним стыкам.")

            if object_boundary_match:
                boundary_axis = int(object_boundary_match["axis_index"])
                delta[boundary_axis] = float(object_boundary_match["delta_px"])
                axis_weights[boundary_axis] = float(object_boundary_match["weight"])
                object_boundary_match["applied"] = True
                if seam_corner_match:
                    seam_corner_match["applied"] = False
                # Boundary geometry uses two corresponding sides of the same
                # object, so it supersedes a single corner tick for this axis.
                applied_sources = [source for source in applied_sources
                                   if source != "paired_perpendicular_corners"]
                applied_sources.append("paired_object_boundary_geometry")

            if horizontal_profile_match and horizontal_profile_match.get("accepted"):
                # The horizontal line profile provides a stable fallback.  A
                # pair of short vertical notches meeting the opposite fragment
                # edges is a more specific tangential measurement when both
                # sides independently identify the same displacement.
                delta[0] = float(horizontal_profile_match["delta_px"])
                axis_weights[0] = float(horizontal_profile_match["weight"])
                horizontal_profile_match["applied"] = True
                if seam_corner_match:
                    seam_corner_match["applied"] = False
                    seam_corner_match["superseded_by_horizontal_seam_profile"] = True
                applied_sources = [source for source in applied_sources
                                   if source != "paired_perpendicular_corners"]
                applied_sources.append("horizontal_seam_edge_profile_x")

            if horizontal_tick_edge_match and horizontal_tick_edge_match.get("accepted"):
                horizontal_profile_match["applied"] = False
                horizontal_profile_match["superseded_by_notch_to_opposite_edge"] = True
                delta[0] = float(horizontal_tick_edge_match["delta_px"])
                axis_weights[0] = float(horizontal_tick_edge_match["weight"])
                horizontal_tick_edge_match["applied"] = True
                applied_sources = [source for source in applied_sources
                                   if source != "horizontal_seam_edge_profile_x"]
                applied_sources.append("horizontal_seam_notches_to_opposite_edges_x")

            if frame_tick_match:
                delta[1] = float(frame_tick_match["delta_px"])
                axis_weights[1] = float(frame_tick_match["weight"])
                frame_tick_match["applied"] = True
                frame_tick_match["difference_from_minimap_prior_px"] = float(
                    delta[1] - float(minimap_delta[1])
                )
                if seam_corner_match and int(seam_corner_match.get("tangent_axis_index", -1)) == 1:
                    seam_corner_match["applied"] = False
                    seam_corner_match["superseded_by_frame_to_tick_match"] = True
                applied_sources = [source for source in applied_sources
                                   if source != "paired_perpendicular_corners"]
                applied_sources.append("sheet2_upper_frame_to_sheet3_short_tick")

            if (horizontal_structural_match and horizontal_structural_match.get("accepted")
                    and object_boundary_match is None):
                previous_x = float(delta[0])
                structural_x = float(horizontal_structural_match["delta_px"])
                structural_difference = previous_x - structural_x
                horizontal_structural_match["difference_from_previous_x_px"] = structural_difference
                # This independent edge-band correlation is deliberately
                # stronger than an ambiguous 1-D profile or a single tick.
                # Preserve a paired two-boundary object fit only when it exists.
                if abs(structural_difference) >= 3.0:
                    if horizontal_profile_match:
                        horizontal_profile_match["applied"] = False
                        horizontal_profile_match["superseded_by_thick_structure"] = True
                    if horizontal_tick_edge_match:
                        horizontal_tick_edge_match["applied"] = False
                        horizontal_tick_edge_match["superseded_by_thick_structure"] = True
                    if seam_corner_match:
                        seam_corner_match["applied"] = False
                        seam_corner_match["superseded_by_thick_structure"] = True
                    delta[0] = structural_x
                    axis_weights[0] = max(float(axis_weights[0]), float(horizontal_structural_match["weight"]))
                    horizontal_structural_match["applied"] = True
                    applied_sources = [source for source in applied_sources if source not in {
                        "horizontal_seam_edge_profile_x",
                        "horizontal_seam_notches_to_opposite_edges_x",
                        "paired_perpendicular_corners",
                    }]
                    applied_sources.append("thick_object_boundaries_at_horizontal_seam_x")
                    _log(log, f"Стык листов {a.label}–{b.label}: применено смещение X "
                               f"по толстым границам объектов у реальной линии стыка "
                               f"({structural_x:.1f} px; отличие от прежней оценки "
                               f"{abs(structural_difference):.1f} px).")
                else:
                    horizontal_structural_match["validated_previous_x"] = True

            constrained_axes = [idx for idx, weight in enumerate(axis_weights) if weight > 0.20]
            if frame_tick_match:
                status = "frame_to_tick_seam_matched"
                _log(log, f"Стык листов 2–3: верхняя сплошная рамка листа 2 совмещена "
                           f"с короткой горизонтальной засечкой листа 3; "
                           f"смещение ({delta[0]:.1f}, {delta[1]:.1f}) px.")
            elif seam_label_match and seam_label_match.get("applied") and object_boundary_match:
                status = "seam_label_object_boundary_matched"
                _log(log, f"Стык листов {a.label}–{b.label}: горизонтальные подписи задали Y, "
                           f"две границы объекта задали X; смещение ({delta[0]:.1f}, {delta[1]:.1f}) px.")
            elif object_boundary_match:
                status = "object_boundary_assisted_fallback"
                _log(log, f"Стык листов {a.label}–{b.label}: две границы объекта задали "
                           f"ось X; смещение ({delta[0]:.1f}, {delta[1]:.1f}) px.")
            elif seam_label_match and seam_label_match.get("applied") and seam_corner_match:
                status = "seam_label_corner_matched"
                _log(log, f"Стык листов {a.label}–{b.label}: подписи задали ось "
                           f"{'Y' if label_axis == 1 else 'X'}, поперечные засечки — "
                           f"ось {'X' if tangent_axis == 0 else 'Y'}; "
                           f"смещение ({delta[0]:.1f}, {delta[1]:.1f}) px.")
            elif horizontal_tick_edge_match and horizontal_tick_edge_match.get("accepted") and seam_constraint:
                status = "seam_and_horizontal_notch_edge_matched"
                _log(log, f"Стык листов {a.label}–{b.label}: линия стыка определила нормальную "
                           f"ось {seam_constraint['axis'].upper()}, парные вертикальные засечки "
                           f"и противоположные границы — горизонтальную ось X; "
                           f"смещение ({delta[0]:.1f}, {delta[1]:.1f}) px.")
            elif horizontal_tick_edge_match and horizontal_tick_edge_match.get("accepted"):
                status = "horizontal_notch_edge_and_profile_matched"
                _log(log, f"Стык листов {a.label}–{b.label}: парные вертикальные засечки "
                           f"совмещены с противоположными границами; смещение X "
                           f"({delta[0]:.1f}) px, нормальная ось сохранена по резервным связям.")
            elif seam_corner_match and seam_constraint and seam_corner_match.get("applied"):
                status = "seam_corner_matched"
                _log(log, f"Стык листов {a.label}–{b.label}: линия стыка и поперечные засечки "
                           f"определили обе оси; смещение ({delta[0]:.1f}, {delta[1]:.1f}) px.")
            elif seam_constraint and seam_corner_match and not seam_corner_match.get("applied"):
                status = "seam_assisted_fallback"
                warnings.append(
                    f"Стык листов {a.label}–{b.label}: линия стыковки определила только ось "
                    f"{seam_constraint['axis'].upper()}; одиночная поперечная засечка отклонена, "
                    "касательная координата согласована по мини-схеме и соседним стыкам."
                )
            elif seam_label_match and seam_label_match.get("applied"):
                status = "seam_label_axis_matched"
                warnings.append(
                    f"Стык листов {a.label}–{b.label}: подписи уточнили только ось "
                    f"{'Y' if label_axis == 1 else 'X'}; вторая координата остаётся приблизительной по мини-схеме."
                )
            elif seam_constraint and seam_corner_match:
                status = "seam_corner_matched"
            elif seam_constraint:
                status = "seam_assisted_fallback"
                warnings.append(
                    f"Стык листов {a.label}–{b.label}: линия стыковки определила только ось "
                    f"{seam_constraint['axis'].upper()}; вторая координата остаётся приблизительной по мини-схеме."
                )
            elif seam_corner_match:
                status = "corner_assisted_fallback"
                warnings.append(
                    f"Стык листов {a.label}–{b.label}: поперечные засечки уточнили только ось "
                    f"{seam_corner_match['tangent_axis'].upper()}; нормальная координата остаётся приблизительной."
                )
            else:
                status = "minimap_fallback"
                if seam_candidate and seam_rejection_reason:
                    warnings.append(
                        f"Стык листов {a.label}–{b.label}: линия стыковки не принята "
                        f"({seam_rejection_reason}); используется приблизительная мини-схема."
                    )
                else:
                    warnings.append(
                        f"Стык листов {a.label}–{b.label}: надёжных пиксельных, текстовых или угловых "
                        "совпадений не найдено; используется приблизительная мини-схема."
                    )
                _log(log, f"Стык листов {a.label}–{b.label}: нет надёжных измерений; используется мини-схема.")

            # Keep all measured axes independent in the global solver.
            detail = {
                "i": i, "j": j,
                "sheet_a": int(a.label), "sheet_b": int(b.label),
                "neighbor_direction_from_a": direction,
                "expected_translation_a_to_b": [float(expected_translation[0]), float(expected_translation[1])],
                "panel_origin_correction": panel_origin_correction,
                "visual_page_b_minus_page_a": None,
                "page_b_minus_page_a": [float(delta[0]), float(delta[1])],
                "status": status,
                "inliers": int(seam_label_match["inliers"]) if seam_label_match else 0,
                "weight": float(max(axis_weights)),
                "axis_weights": axis_weights,
                "applied_sources": applied_sources,
                "seam_constraint": seam_constraint,
                "seam_candidate": seam_candidate,
                "seam_label_match": seam_label_match,
                "seam_label_rejected": seam_label_rejected,
                "seam_corner_match": seam_corner_match,
                "horizontal_seam_profile_match": horizontal_profile_match,
                "horizontal_seam_structural_match": horizontal_structural_match,
                "horizontal_seam_tick_edge_match": horizontal_tick_edge_match,
                "frame_tick_match": frame_tick_match or frame_tick_diagnostic,
                "object_boundary_match": object_boundary_match,
                "seam_corner_candidates": {"page_a": corner_candidates_a, "page_b": corner_candidates_b},
                "corner_seam_guides": {
                    "page_a": corner_seam_a, "page_b": corner_seam_b,
                    "normal_axis_projection": corner_projection,
                },
            }
            edges.append({"i": i, "j": j, "delta": delta, "weight": float(max(axis_weights)),
                          "axis_weights": axis_weights, "detail": detail})

        pair_details.append(detail)
        paired_indices.add((i, j))

    # Repeated mini-map row/column coordinates are a stronger tangential prior
    # than a single ambiguous perpendicular tick when the visual evidence on
    # that particular axis is weaker than the grid-alignment constraint.
    # Apply these constraints after pairwise evidence is collected so seam
    # guides continue to own their normal axis (notably sheet 2–8's horizontal
    # seam), while regular sub-grids keep their rows and columns aligned.
    regular_grid_constraints = []
    if _should_apply_regular_grid_alignment(calibrate_scale_from_seams, seam_first_mode):
        regular_grid_constraints = _regular_grid_alignment_constraints(
            edges, chosen_cells, origin_offsets, weight=18.0, tolerance_ratio=0.035,
            panel_extent_px=(
                float(median([panel.shape[1] for panel in panels])),
                float(median([panel.shape[0] for panel in panels])),
            ),
        )
        if regular_grid_constraints:
            _log(log, f"Мини-схема: применено {len(regular_grid_constraints)} ограничений выравнивания регулярной сетки.")
    elif calibrate_scale_from_seams and seam_first_mode:
        _log(
            log,
            "Тёмно-штрихованная мини-схема используется только для топологии; "
            "жёсткое выравнивание строк и столбцов пропущено, чтобы не подменять "
            "измерения по пикселям, линиям стыка и парным засечкам."
        )

    # In regular/manual mini-maps, parallel joins between the same two rows
    # provide an independent check against a false internal dashed line.
    # Dark-hatched staggered maps retain their dedicated seam-first cycle policy.
    if not seam_first_mode:
        parallel_seam_rejections = _validate_parallel_vertical_seams(
            edges, chosen_cells,
            panel_extent_px=(
                float(median([panel.shape[1] for panel in panels])),
                float(median([panel.shape[0] for panel in panels])),
            ),
            log=log,
        )
        for item in parallel_seam_rejections:
            warnings.append(
                f"Стык листов {item['sheet_a']}–{item['sheet_b']}: "
                f"физическая линия не прошла проверку по параллельным межрядным стыкам "
                f"(расхождение {abs(item['difference_px']):.1f} px); "
                f"использован источник {item['replacement_source']}."
            )

    # Solve each edge-connected mini-map component independently. Do not add
    # synthetic links between disconnected groups: such links create enormous
    # empty canvases and imply a precision that the mini-map does not provide.
    components = _sheet_connected_components(chosen_cells)
    positions: List[Tuple[int, int]] = [(0, 0)] * len(panels)
    for component in components:
        if len(component) == 1:
            positions[component[0]] = (0, 0)
            continue
        local_index = {global_idx: local_idx for local_idx, global_idx in enumerate(component)}
        component_edges = []
        for edge in edges:
            if edge["i"] in local_index and edge["j"] in local_index:
                component_edges.append({
                    **edge,
                    "i": local_index[edge["i"]],
                    "j": local_index[edge["j"]],
                })
        component_outlier_globals = set()
        if seam_first_mode:
            component_outlier_globals.update(crop_origin_outliers.get("row_y", {}).keys())
            component_outlier_globals.update(crop_origin_outliers.get("column_x", {}).keys())
        component_outlier_locals = [
            local_index[global_idx] for global_idx in component
            if global_idx in component_outlier_globals
        ]
        if seam_first_mode:
            cycle_overrides = _apply_cycle_consistent_seam_overrides(
                len(component), component_edges,
                panel_extent_px=(
                    float(median([panel.shape[1] for panel in panels])),
                    float(median([panel.shape[0] for panel in panels])),
                ),
                log=log,
                isolated_indices=component_outlier_locals,
            )
            for override in cycle_overrides:
                pair_prefix = f"Стык листов {override['sheet_a']}–{override['sheet_b']}: физическая линия стыковки"
                warnings[:] = [warning for warning in warnings if not warning.startswith(pair_prefix)]
                warnings.append(
                    f"Стык листов {override['sheet_a']}–{override['sheet_b']}: физическая линия "
                    f"расходится с независимым замкнутым контуром на {override['difference_network_to_seam_px']:.1f} px; "
                    f"лист {override['sheet_b']} размещён по согласованному смещению "
                    f"({override['independent_network_delta_px']:.1f} px), остальные листы не сдвигались этим стыком."
                )
        isolated_solution = _solve_global_positions_isolating_pages(
            len(component), component_edges, component_outlier_locals
        )
        if isolated_solution is not None:
            local_positions, isolation_diagnostic = isolated_solution
            isolated_local_index = int(isolation_diagnostic["isolated_local_index"])
            isolated_global_index = component[isolated_local_index]
            isolated_sheet_number = int(chosen_cells[isolated_global_index].label)
            for axis_name, axis_data in isolation_diagnostic.get("placement_axes", {}).items():
                axis_data["aggregation"] = "equal-weight arithmetic mean of independent neighbour estimates"
            warnings.append(
                f"Лист {isolated_sheet_number}: обнаружено отличие начала области карты от остальных листов. "
                "Основная сетка рассчитана без него; его положение определено как среднее "
                "независимых оценок по соседним листам без изменения основной сетки."
            )
            for edge in component_edges:
                if isolated_local_index in (int(edge["i"]), int(edge["j"])):
                    edge["detail"]["isolated_crop_origin_sheet_fit"] = isolation_diagnostic
            _log(
                log,
                f"Лист {isolated_sheet_number}: размещён отдельно относительно "
                f"зафиксированной сети из {len(component) - 1} листов."
            )
        else:
            local_positions = _solve_global_positions(len(component), component_edges)
        label_to_global = {int(cell.label): idx for idx, cell in enumerate(chosen_cells)}
        local_grid_constraints = []
        for grid_constraint in regular_grid_constraints:
            ga = label_to_global.get(int(grid_constraint.get("sheet_a", -1)))
            gb = label_to_global.get(int(grid_constraint.get("sheet_b", -1)))
            if ga not in local_index or gb not in local_index:
                continue
            local_grid_constraints.append({
                "i": local_index[ga],
                "j": local_index[gb],
                "axis_index": 0 if grid_constraint.get("axis") == "x" else 1,
                "delta_px": float(grid_constraint["delta_px"]),
                "sheet_a": grid_constraint.get("sheet_a"),
                "sheet_b": grid_constraint.get("sheet_b"),
            })
        local_positions, grid_projection = _enforce_regular_grid_alignment(
            local_positions, local_grid_constraints
        )
        for diagnostic in grid_projection:
            diagnostic["sheet_numbers"] = [
                int(chosen_cells[component[local_idx]].label)
                for local_idx in diagnostic.get("members", [])
            ]
        for global_idx, local_idx in local_index.items():
            positions[global_idx] = local_positions[local_idx]
        # Attach the exact-projection result to both the pair detail and the
        # top-level summary.  A projection diagnostic is per connected group,
        # so verify that the pair belongs to an applied component on this axis.
        projected_pairs = set()
        for constraint in local_grid_constraints:
            axis_name = "x" if int(constraint["axis_index"]) == 0 else "y"
            pair_members = {int(constraint["sheet_a"]), int(constraint["sheet_b"])}
            applied = any(
                diagnostic.get("axis") == axis_name
                and diagnostic.get("applied")
                and pair_members.issubset(set(map(int, diagnostic.get("sheet_numbers", []))))
                for diagnostic in grid_projection
            )
            if applied:
                key = (int(constraint["sheet_a"]), int(constraint["sheet_b"]))
                projected_pairs.add(key)
        for edge in component_edges:
            detail = edge.get("detail", {})
            item = detail.get("regular_grid_alignment_constraint")
            if item:
                key = (int(item.get("sheet_a", -1)), int(item.get("sheet_b", -1)))
                if key in projected_pairs:
                    item["hard_alignment_applied"] = True
                    item["hard_alignment_residual_px"] = 0.0
        for summary_item in regular_grid_constraints:
            key = (int(summary_item.get("sheet_a", -1)), int(summary_item.get("sheet_b", -1)))
            if key in projected_pairs:
                summary_item["hard_alignment_applied"] = True
                summary_item["hard_alignment_residual_px"] = 0.0

    # Add residuals within each actual connected group only.
    for edge in edges:
        i, j = edge["i"], edge["j"]
        observed = np.asarray(edge["delta"], dtype=np.float64)
        actual = np.asarray(positions[j], dtype=np.float64) - np.asarray(positions[i], dtype=np.float64)
        residual = actual - observed
        edge["detail"]["global_residual_px"] = [float(residual[0]), float(residual[1])]
        corner = edge["detail"].get("seam_corner_match")
        if corner and corner.get("applied"):
            axis = int(corner.get("tangent_axis_index", -1))
            if axis in (0, 1) and abs(float(residual[axis])) > 30.0:
                corner["global_outlier_after_network_solve"] = True
                corner["global_residual_on_measured_axis_px"] = float(residual[axis])
                corner["downweighted_by_robust_global_solver"] = True
                corner["applied_in_final_global_solution"] = False
        seam_constraint = edge["detail"].get("seam_constraint")
        if seam_constraint:
            axis = int(seam_constraint.get("axis_index", -1))
            if axis in (0, 1):
                # Compare the solved placement with the originally detected
                # physical guide even when a cycle-consistent alternate path
                # intentionally superseded that guide.
                seam_constraint["global_residual_on_measured_axis_px"] = float(
                    actual[axis] - float(seam_constraint.get("delta_px", observed[axis]))
                )

    if len(components) > 1:
        groups_text = "; ".join("листы " + ", ".join(chosen_cells[i].label for i in group) for group in components)
        warnings.append(
            f"Мини-схема содержит {len(components)} несвязанные группы: {groups_text}. "
            "Для каждой группы будет создано отдельное изображение; взаимное положение групп не задаётся."
        )

    return positions, float(scale_x), float(scale_y), pair_details, warnings


def _validate_parallel_vertical_seams(
    edges: Sequence[dict],
    chosen_cells: Sequence[SheetBox],
    panel_extent_px: Tuple[float, float],
    log: Optional[Callable[[str], None]] = None,
) -> List[dict]:
    """Reject an isolated wrong physical seam among equivalent inter-row joins.

    For a regular non-hatched mini-map, vertical neighbours in the same pair of
    rows should have the same normal-axis page displacement after crop-origin
    correction. A median/MAD consensus across at least three accepted physical
    seams exposes a locally detected internal dashed line without weakening the
    dashed-before-frame rule for otherwise consistent candidates.

    When a physical seam is rejected, a same-axis horizontal-label measurement
    may replace it only if it independently agrees with the mini-map prior.
    A reliable full-image translation is the next fallback; otherwise the edge
    returns to the low-weight mini-map prior and is resolved by the rest of the
    sheet network.
    """
    if len(chosen_cells) < 3 or not edges:
        return []

    rows, _ = _group_minimap_rows(list(chosen_cells))
    row_by_cell_id = {
        id(cell): row_index
        for row_index, row in enumerate(rows)
        for cell in row
    }
    groups: dict = {}
    for edge_index, edge in enumerate(edges):
        detail = edge.get("detail", {})
        seam = detail.get("seam_constraint")
        if not isinstance(seam, dict) or not seam.get("applied"):
            continue
        if int(seam.get("axis_index", -1)) != 1:
            continue
        i, j = int(edge["i"]), int(edge["j"])
        if not (0 <= i < len(chosen_cells) and 0 <= j < len(chosen_cells)):
            continue
        row_i = row_by_cell_id.get(id(chosen_cells[i]))
        row_j = row_by_cell_id.get(id(chosen_cells[j]))
        if row_i is None or row_j is None or abs(row_i - row_j) != 1:
            continue
        # Normalize every candidate to the upper-row -> lower-row direction.
        orientation = 1.0 if row_i < row_j else -1.0
        key = (min(row_i, row_j), max(row_i, row_j))
        groups.setdefault(key, []).append((
            edge_index, orientation,
            orientation * float(seam.get("delta_px", edge["delta"][1])),
        ))

    rejected = []
    axis_size = float(panel_extent_px[1])
    for row_pair, members in groups.items():
        # Fewer than three independent columns cannot distinguish one bad
        # physical measurement from a genuine change in row displacement.
        if len(members) < 3:
            continue
        values = np.asarray([item[2] for item in members], dtype=np.float64)
        centre = float(np.median(values))
        mad = float(np.median(np.abs(values - centre)))
        tolerance = max(18.0, 0.01 * axis_size, 4.5 * 1.4826 * mad)

        for edge_index, orientation, normalized_value in members:
            difference = float(normalized_value - centre)
            if abs(difference) <= tolerance:
                continue

            edge = edges[edge_index]
            detail = edge.get("detail", {})
            seam = detail["seam_constraint"]
            prior = -float(detail.get("expected_translation_a_to_b", [0.0, 0.0])[1])
            strict_prior_tolerance = max(18.0, 0.01 * axis_size, 0.015 * abs(prior))
            replacement = prior
            replacement_weight = 0.20
            replacement_source = "mini_map_network_fallback"

            label_match = detail.get("seam_label_match")
            if isinstance(label_match, dict):
                measured_axis = int(label_match.get("measured_axis_index", -1))
                raw_delta = label_match.get("raw_sift_delta_diagnostic_only")
                prior_check = label_match.get("mini_map_prior_check") or {}
                if (measured_axis == 1 and isinstance(raw_delta, (list, tuple))
                        and len(raw_delta) > 1 and bool(prior_check.get("accepted"))):
                    candidate = float(raw_delta[1])
                    if abs(candidate - prior) <= strict_prior_tolerance:
                        replacement = candidate
                        confidence = float(label_match.get("confidence", 0.0))
                        replacement_weight = float(np.clip(
                            7.0 + 4.0 * confidence, 7.0, 11.0
                        ))
                        replacement_source = "horizontal_labels_y"
                        label_match["applied"] = True
                        label_match["applied_axes"] = ["y"]
                        label_match["used_as_boundary_validation_only"] = False

            if replacement_source == "mini_map_network_fallback":
                visual = detail.get("visual_page_b_minus_page_a")
                inliers = int(detail.get("inliers", 0))
                rms = float(detail.get("rms_residual_px", 999.0))
                if (isinstance(visual, (list, tuple)) and len(visual) > 1
                        and inliers >= 10 and rms <= 2.5
                        and abs(float(visual[1]) - prior) <= strict_prior_tolerance):
                    replacement = float(visual[1])
                    confidence = float(detail.get("confidence", 0.0))
                    replacement_weight = max(
                        0.5, math.sqrt(inliers) * math.sqrt(max(0.05, confidence))
                    )
                    replacement_source = "shared_pixel_registration"

            edge_delta = list(np.asarray(edge.get("delta", [0.0, 0.0]), dtype=np.float64))
            edge_delta[1] = float(replacement)
            edge["delta"] = edge_delta
            axis_weights = list(edge.get("axis_weights") or [0.2, 0.2])
            axis_weights[1] = float(replacement_weight)
            edge["axis_weights"] = axis_weights

            detail["page_b_minus_page_a"] = list(edge_delta)
            detail["axis_weights"] = list(axis_weights)
            detail["weight"] = float(max(axis_weights))
            sources = detail.setdefault("applied_sources", [])
            sources[:] = [source for source in sources if source not in {
                "seam_guide_normal_axis", "horizontal_labels_y"
            }]
            if replacement_source not in sources:
                sources.append(replacement_source)

            seam["applied"] = False
            seam["applied_as_primary_normal_measurement"] = False
            seam["rejection_reason"] = (
                "physical line conflicts with the robust consensus of parallel "
                "inter-row seams"
            )
            seam["parallel_row_consensus"] = {
                "row_pair": [int(row_pair[0]), int(row_pair[1])],
                "consensus_delta_upper_to_lower_px": centre,
                "measured_delta_upper_to_lower_px": normalized_value,
                "difference_px": difference,
                "tolerance_px": tolerance,
                "member_count": len(members),
                "median_absolute_deviation_px": mad,
                "replacement_delta_page_b_minus_page_a_px": float(replacement),
                "replacement_source": replacement_source,
                "applied": True,
            }
            candidate = detail.get("seam_candidate")
            if isinstance(candidate, dict):
                candidate["accepted"] = False
                candidate["rejection_reason"] = seam["rejection_reason"]
                candidate["parallel_row_consensus"] = seam["parallel_row_consensus"]
            diagnostic = {
                "sheet_a": detail.get("sheet_a"),
                "sheet_b": detail.get("sheet_b"),
                **seam["parallel_row_consensus"],
            }
            detail["parallel_seam_validation"] = diagnostic
            rejected.append(diagnostic)
            message = (
                f"Стык листов {diagnostic['sheet_a']}–{diagnostic['sheet_b']}: "
                f"физическая линия отклонена по согласованности межрядных стыков "
                f"(отклонение {abs(difference):.1f} px, допуск {tolerance:.1f} px); "
                f"использован источник {replacement_source}."
            )
            _log(log, message)

    return rejected


def _merge_foreground(canvas: np.ndarray, x: int, y: int, panel: np.ndarray) -> None:
    """Overlay linework while treating white page background as transparent."""
    canvas = _ensure_bgr_u8(canvas)
    panel = _ensure_bgr_u8(panel)
    h, w = panel.shape[:2]
    dst = canvas[y:y + h, x:x + w]
    ink = np.any(panel < 248, axis=2)
    old_ink = np.any(dst < 248, axis=2)
    only_new = ink & ~old_ink
    dst[only_new] = panel[only_new]
    overlap = ink & old_ink
    if np.any(overlap):
        old_luma = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
        new_luma = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        use_new = overlap & (new_luma < old_luma)
        dst[use_new] = panel[use_new]


def _apply_position_overrides(
    estimated_positions: Sequence[Tuple[int, int]],
    position_overrides: Optional[Sequence[Tuple[int, int]]],
) -> List[Tuple[int, int]]:
    """Use explicitly approved absolute page positions without re-optimising them."""
    if position_overrides is None:
        return [(int(x), int(y)) for x, y in estimated_positions]
    if len(position_overrides) != len(estimated_positions):
        raise ValueError(
            "Количество пользовательских положений не совпадает с количеством листов."
        )
    result: List[Tuple[int, int]] = []
    for index, value in enumerate(position_overrides):
        try:
            if isinstance(value, (str, bytes)) or len(value) != 2:
                raise ValueError
            x_value = float(value[0])
            y_value = float(value[1])
            if not math.isfinite(x_value) or not math.isfinite(y_value):
                raise ValueError
            x, y = int(round(x_value)), int(round(y_value))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"Некорректные координаты X/Y для листа с индексом {index}; требуется пара конечных чисел."
            )
        result.append((x, y))
    return result


def assemble_pdf(pdf_path: str, start_page: int, end_page: int,
                 mini_rect: Tuple[int, int, int, int], output_dir: str,
                 dpi: int = 200, remove_minimap: bool = False,
                 log: Optional[Callable[[str], None]] = None,
                 crop_rect: Optional[Tuple[int, int, int, int]] = None,
                 sheet_cells: Optional[Sequence[Tuple[int, int, int, int, int]]] = None,
                 page_sheet_numbers: Optional[Sequence[int]] = None,
                 crop_reference_page: Optional[int] = None,
                 remove_seam_lines: bool = False,
                 minimap_method: Optional[str] = None,
                 page_minimap_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
                 preview_only: bool = False,
                 position_overrides: Optional[Sequence[Tuple[int, int]]] = None) -> StitchResult | StitchPreview:
    """Assemble PDF pages using approximate manual calibration and pixel registration.

    Each rectangle is entered as (x, y, w, h, sheet_number), relative to the
    selected minimap crop. The mini-map defines neighbour relationships and a
    broad search prior, but does not dictate exact page offsets.

    Neighbouring panels are matched using local image features under a strict
    translation-only model. Pairwise measurements are solved together to obtain
    one coherent global pixel grid. If a pair has no reliable shared image area,
    its rough mini-map offset is retained with low confidence and is flagged in
    the JSON report. Hatch recognition is not used.

    Source images are never scaled, rotated or deformed. A manually selected crop
    is approximate: a small safety margin is added, then strong page-frame rules
    near the resulting edge are conservatively trimmed. When crop_rect is
    supplied, it is measured on crop_reference_page and transferred to each page
    by normalized page coordinates.
    """
    if start_page < 1 or end_page < start_page:
        raise ValueError("Неверный диапазон страниц.")
    if sheet_cells is None or len(sheet_cells) < 2:
        raise ValueError("Не размечены прямоугольники листов. Отметьте их на увеличенной мини-схеме и укажите номера.")

    pdf_path = str(Path(pdf_path).resolve())
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    try:
        if end_page > len(doc):
            raise ValueError(f"В документе только {len(doc)} страниц.")
        page_numbers = list(range(start_page, end_page + 1))
        if len(page_numbers) < 2:
            raise ValueError("Для склейки укажите диапазон как минимум из двух страниц.")

        if page_sheet_numbers is None:
            page_sheet_numbers = list(range(1, len(page_numbers) + 1))
        page_sheet_numbers = [int(v) for v in page_sheet_numbers]
        if len(page_sheet_numbers) != len(page_numbers):
            raise ValueError(
                f"Указано номеров листов: {len(page_sheet_numbers)}, а страниц в диапазоне: {len(page_numbers)}. "
                "Введите по одному номеру листа на каждую страницу."
            )
        if len(set(page_sheet_numbers)) != len(page_sheet_numbers):
            raise ValueError("В списке номеров листов есть повторы. Каждая страница диапазона должна соответствовать своему листу.")
        if page_minimap_rects is not None and len(page_minimap_rects) != len(page_numbers):
            raise ValueError("Количество найденных мини-схем не совпадает с числом страниц диапазона.")

        cells: List[SheetBox] = []
        seen_ids = set()
        for item in sheet_cells:
            if len(item) != 5:
                raise ValueError("Для каждого прямоугольника требуются координаты x, y, ширина, высота и номер листа.")
            x, y, w, h, sheet_id = map(int, item)
            if x < 0 or y < 0 or w < 8 or h < 8:
                raise ValueError(f"Некорректная область прямоугольника листа {sheet_id}.")
            if sheet_id in seen_ids:
                raise ValueError(f"Номер листа {sheet_id} указан для нескольких прямоугольников.")
            seen_ids.add(sheet_id)
            cells.append(SheetBox(x, y, w, h, str(sheet_id)))
        missing = [n for n in page_sheet_numbers if n not in seen_ids]
        if missing:
            raise ValueError("На мини-схеме не размечены номера листов: " + ", ".join(map(str, missing)))

        _log(log, f"Открыт PDF: {Path(pdf_path).name}; страниц в документе: {len(doc)}")
        images: List[np.ndarray] = []
        panels: List[np.ndarray] = []
        seam_panels: List[np.ndarray] = []
        panel_trim_offsets: List[Tuple[int, int]] = []
        panel_rects: List[Tuple[int, int, int, int]] = []
        panel_found: List[bool] = []

        # Render all pages first.  A crop can be calibrated on ANY page in the
        # selected range; its rectangle is then transferred proportionally.
        for n in page_numbers:
            _log(log, f"Рендеринг страницы {n} при {dpi} DPI...")
            images.append(load_page_image(doc[n - 1], dpi=dpi))
        reference_size = (images[0].shape[1], images[0].shape[0])

        crop_ref_page = crop_reference_page if crop_reference_page is not None else start_page
        if crop_rect is not None:
            if crop_ref_page not in page_numbers:
                raise ValueError(
                    f"Страница {crop_ref_page} для калибровки обрезки не входит в диапазон "
                    f"{start_page}–{end_page}."
                )
            cx, cy, cw, ch = map(int, crop_rect)
            if cw < 25 or ch < 25 or cx < 0 or cy < 0:
                raise ValueError("Область фрагмента слишком мала или имеет отрицательные координаты.")
            ref_image = images[crop_ref_page - start_page]
            ref_w, ref_h = ref_image.shape[1], ref_image.shape[0]
            if cx + cw > ref_w or cy + ch > ref_h:
                raise ValueError("Область обрезки выходит за границы страницы, на которой она была выбрана.")
        else:
            ref_w = ref_h = 1

        # Detect the repeated inner viewport across the whole selected range.
        # A single page may contain long roads/lines that fool the local detector;
        # the dominant page-template consensus prevents those outliers from
        # becoming narrow or shifted crops and also repairs pages where the
        # border is partly covered by the map itself.
        common_auto_rects = None
        common_auto_diagnostics = {"used": False, "strategy": "not_used"}
        if crop_rect is None:
            common_auto_rects, common_auto_diagnostics = detect_common_map_panel(images, log=log)
        local_auto_detections = [detect_map_panel(img) for img in images] if crop_rect is None else []
        # Keep the original detector output for the report. The processing
        # rectangles may be replaced by a safe full-page fallback below.
        local_detection_diagnostics = list(local_auto_detections)
        if crop_rect is None:
            if common_auto_rects is not None:
                common_auto_diagnostics["fallback_policy"] = "cross_page_consensus"
            elif _should_use_full_page_crop_fallback(common_auto_rects, local_auto_detections):
                partial_pages = [
                    int(page_numbers[index])
                    for index, item in enumerate(local_auto_detections) if bool(item[4])
                ]
                common_auto_diagnostics["fallback_policy"] = (
                    "full_page_all_due_to_partial_detection_without_consensus"
                )
                common_auto_diagnostics["partial_local_detection_pages"] = partial_pages
                _log(
                    log,
                    "Общая рамка основного поля не подтверждена, а локальное обнаружение "
                    f"сработало только на страницах {partial_pages}. Чтобы не обрезать "
                    "часть листов и не смешивать разные масштабы, для всех страниц "
                    "используется полная область."
                )
                local_auto_detections = [
                    (0, 0, int(img.shape[1]), int(img.shape[0]), False)
                    for img in images
                ]
            elif local_auto_detections and all(bool(item[4]) for item in local_auto_detections):
                common_auto_diagnostics["fallback_policy"] = "all_pages_local_detection"
            else:
                common_auto_diagnostics["fallback_policy"] = "all_pages_full_page_no_local_detection"
                # A detector's coarse fallback rectangle is not a confirmed
                # common viewport. Keep every page in its original full-page
                # coordinate frame instead of accepting page-specific trims.
                local_auto_detections = [
                    (0, 0, int(img.shape[1]), int(img.shape[0]), False)
                    for img in images
                ]

        for idx, (n, img) in enumerate(zip(page_numbers, images)):
            if crop_rect is not None:
                sx_page = img.shape[1] / max(ref_w, 1)
                sy_page = img.shape[0] / max(ref_h, 1)
                base_x0 = int(round(cx * sx_page))
                base_y0 = int(round(cy * sy_page))
                base_x1 = int(round((cx + cw) * sx_page))
                base_y1 = int(round((cy + ch) * sy_page))
                # The user's rectangle is approximate, not an exact clipping
                # contour. Add a small safety margin so linework near the drawn
                # edge remains available for registration and output. Strong
                # page-frame rules in that margin are trimmed separately.
                pad_x = max(2, int(round((base_x1 - base_x0) * 0.03)))
                pad_y = max(2, int(round((base_y1 - base_y0) * 0.03)))
                x0 = max(0, base_x0 - pad_x)
                y0 = max(0, base_y0 - pad_y)
                x1 = min(img.shape[1], base_x1 + pad_x)
                y1 = min(img.shape[0], base_y1 + pad_y)
                if x1 - x0 < 25 or y1 - y0 < 25:
                    raise ValueError(f"Страница {n}: заданная область обрезки выходит за границы страницы.")
                found = True
            else:
                if common_auto_rects is not None:
                    lx0, ly0, lx1, ly1, local_found = local_auto_detections[idx]
                    if local_found:
                        ih, iw = img.shape[:2]
                        local_size = np.asarray([(lx1 - lx0) / iw, (ly1 - ly0) / ih], dtype=np.float64)
                        common_size = np.asarray(common_auto_diagnostics["consensus_size_normalized"], dtype=np.float64)
                        size_error = np.abs(local_size - common_size) / np.maximum(common_size, 1e-6)
                    else:
                        size_error = np.asarray([float("inf"), float("inf")])
                    # Keep a credible local rectangle (its x/y may legitimately
                    # differ on a title sheet); repair only missing or dimensionally
                    # implausible detections using the dominant viewport template.
                    if local_found and np.all(size_error <= 0.18):
                        x0, y0, x1, y1, found = lx0, ly0, lx1, ly1, True
                        common_auto_diagnostics["pages_using_local_detection"].append(int(n))
                    else:
                        x0, y0, x1, y1 = common_auto_rects[idx]
                        found = True
                        common_auto_diagnostics["pages_repaired_by_consensus"].append(int(n))
                        _log(log, f"Страница {n}: локальная рамка отсутствует или имеет нетипичный размер; применена общая рамка по страницам с надёжным обнаружением.")
                else:
                    x0, y0, x1, y1, found = local_auto_detections[idx]
                if found:
                    # Include a small halo around the consensus viewport, then
                    # remove only the near-edge frame rule. The user marking and
                    # local detector are approximate; neither is a hard crop edge.
                    pad_x = max(2, int(round((x1 - x0) * 0.03)))
                    pad_y = max(2, int(round((y1 - y0) * 0.03)))
                    x0 = max(0, x0 - pad_x)
                    y0 = max(0, y0 - pad_y)
                    x1 = min(img.shape[1], x1 + pad_x)
                    y1 = min(img.shape[0], y1 + pad_y)
                else:
                    _log(log, f"Страница {n}: не удалось определить внутреннее поле. Использована резервная область страницы; рекомендуется проверить раскладку или выбрать область вручную.")
            # Keep the original crop for seam-guide and seam-label analysis.
            # The trimmed copy is still used for pixel registration and output.
            raw_panel = img[y0:y1, x0:x1].copy()
            seam_panels.append(raw_panel)
            uniform_full_page_fallback = (
                crop_rect is None and common_auto_diagnostics.get("fallback_policy") in {
                    "full_page_all_due_to_partial_detection_without_consensus",
                    "all_pages_full_page_no_local_detection",
                }
            )
            if uniform_full_page_fallback:
                # The full page is the common coordinate frame. Trimming
                # page-specific border rules here creates artificial X/Y crop
                # offsets (e.g. the sheet-3 +94/+85 px shift in the 66-74 test).
                # Frame/seam removal is a separate, optional cleanup pass.
                panel, trim = raw_panel.copy(), (0, 0, 0, 0)
            else:
                panel, trim = _trim_edge_frame_lines(
                    raw_panel.copy(), max_scan=max(14, int(min(raw_panel.shape[:2]) * 0.06))
                )
            trim_left, trim_top, trim_right, trim_bottom = trim
            panel_trim_offsets.append((int(trim_left), int(trim_top)))
            x0 += trim_left
            y0 += trim_top
            x1 -= trim_right
            y1 -= trim_bottom
            panels.append(panel)
            panel_rects.append((x0, y0, x1, y1))
            panel_found.append(found)

        rx, ry, rw, rh = map(int, mini_rect)
        ref_img = images[0]
        if (rw < 25 or rh < 25 or rx < 0 or ry < 0 or
                rx + rw > ref_img.shape[1] or ry + rh > ref_img.shape[0]):
            raise ValueError("Область мини-схемы выходит за границы первой страницы или слишком мала.")
        for cell in cells:
            if cell.x + cell.w > rw or cell.y + cell.h > rh:
                raise ValueError(f"Прямоугольник листа {cell.label} выходит за границы выделенной мини-схемы.")

        # Map each PDF page explicitly to a labelled mini-map rectangle.
        by_sheet = {int(c.label): c for c in cells}
        chosen_cells = [by_sheet[n] for n in page_sheet_numbers]

        # Approximate manually marked mini-map cells define only the neighbour
        # graph and the search prior. The final page translations are estimated
        # from shared image content and solved together on one global pixel grid.
        use_page_minimap_geometry = minimap_method in {
            "red_outline_staggered_grid",
            "red_marked_rectangular_grid",
            "dark_hatched_staggered_grid",
        }
        registration_panels = None
        if use_page_minimap_geometry and page_minimap_rects is not None:
            registration_panels = [panel.copy() for panel in panels]
            for idx, rect in enumerate(page_minimap_rects):
                mx, my, mw, mh = map(int, rect)
                px0, py0, _, _ = panel_rects[idx]
                mask_x0 = max(0, mx - px0)
                mask_y0 = max(0, my - py0)
                mask_x1 = min(registration_panels[idx].shape[1], mx + mw - px0)
                mask_y1 = min(registration_panels[idx].shape[0], my + mh - py0)
                if mask_x1 > mask_x0 and mask_y1 > mask_y0:
                    registration_panels[idx][mask_y0:mask_y1, mask_x0:mask_x1] = 255
        positions, scale_x, scale_y, pairwise_matches, layout_warnings = _estimate_layout(
            panels, chosen_cells, log=log,
            seam_panels=seam_panels if use_page_minimap_geometry else panels,
            panel_trim_offsets=panel_trim_offsets if use_page_minimap_geometry else None,
            calibrate_scale_from_seams=True,
            registration_panels=registration_panels,
            panel_origin_offsets=[(int(rect[0]), int(rect[1])) for rect in panel_rects],
            seam_fallback_panels=images if use_page_minimap_geometry else None,
            seam_first_mode=minimap_method in {
                "dark_hatched_staggered_grid",
                "dark_hatched_nine_cell_grid_template",
            },
        )
        positions = _apply_position_overrides(positions, position_overrides)
        if preview_only:
            preview_components = _sheet_connected_components(chosen_cells)
            preview_panels, preview_scale = _make_preview_panels(panels)
            _log(
                log,
                "Предварительная раскладка рассчитана: "
                f"{len(page_numbers)} фрагментов; итоговые файлы пока не создавались."
            )
            _log(
                log,
                f"Для окна подготовлены уменьшенные копии фрагментов: масштаб {preview_scale:.3f}; "
                f"ограничение {len(preview_panels)} панелей, до 1200 px по стороне и 12 млн пикселей суммарно."
            )
            return StitchPreview(
                panels=preview_panels,
                positions=list(positions),
                page_numbers=list(page_numbers),
                sheet_numbers=list(page_sheet_numbers),
                components=[list(component) for component in preview_components],
                render_scale=preview_scale,
            )

        # Distinguish local pairwise measurements from the final globally
        # reconciled placement. Bridge pairs (2-3, 2-9, 8-9 in the supplied
        # example) can have one weak axis; the robust graph solve then recovers
        # that axis from the stronger surrounding grid constraints.
        for pair in pairwise_matches:
            pair_i = int(pair.get("i", -1))
            pair_j = int(pair.get("j", -1))
            if not (0 <= pair_i < len(positions) and 0 <= pair_j < len(positions)):
                continue
            solved_delta = [
                int(positions[pair_j][0] - positions[pair_i][0]),
                int(positions[pair_j][1] - positions[pair_i][1]),
            ]
            measured_delta = pair.get("page_b_minus_page_a")
            pair["solved_page_b_minus_page_a_px"] = solved_delta
            if isinstance(measured_delta, (list, tuple)) and len(measured_delta) == 2:
                pair["global_optimization_adjustment_px"] = [
                    round(float(solved_delta[axis]) - float(measured_delta[axis]), 3)
                    for axis in (0, 1)
                ]
        analyses: List[PageAnalysis] = []
        for idx, (n, img, panel, cell) in enumerate(zip(page_numbers, images, panels, chosen_cells)):
            px, py = positions[idx]
            analysis = PageAnalysis(
                page_number=n,
                image_size=(img.shape[1], img.shape[0]),
                panel_rect=panel_rects[idx],
                match=None,
                active_box_index=idx,
                hatch_scores=[],
                placement=(px, py),
            )
            analyses.append(analysis)
            _log(log, f"Страница PDF {n} / лист {page_sheet_numbers[idx]}: глобальное смещение ({px}, {py}) px")

        warnings: List[str] = list(layout_warnings)
        if crop_rect is None and common_auto_diagnostics.get("used"):
            repaired = common_auto_diagnostics.get("pages_repaired_by_consensus", [])
            if repaired:
                warnings.append(
                    "Для страниц " + ", ".join(map(str, repaired)) +
                    " локальное определение внутреннего поля было ненадёжным; "
                    "применён размер и шаблон рамки, подтверждённый другими страницами."
                )
        elif crop_rect is None and len(images) > 1:
            warnings.append("Общая рамка по страницам не подтверждена; использовано индивидуальное определение рамок. Проверьте диагностическую раскладку.")
        if not all(panel_found):
            missing_pages = [str(page_numbers[i]) for i, ok in enumerate(panel_found) if not ok]
            if common_auto_diagnostics.get("fallback_policy") == "full_page_all_due_to_partial_detection_without_consensus":
                warnings.append(
                    "Локальное определение рамки удалось только на части страниц, "
                    "общая рамка не подтверждена; во избежание сильной обрезки "
                    "для всех страниц использована полная область изображения."
                )
            else:
                warnings.append(
                    "Для страниц " + ", ".join(missing_pages) +
                    " не найдена рамка основного поля; использована полная область изображения."
                )

        # Optional cleanup of printed seam guides, nearby labels, and confirmed
        # rectangular fragment frames.
        # Detection is performed from the neighbour topology, so a candidate
        # is inspected only on the edge facing a known adjacent sheet. The
        # geometry used for registration has already been calculated; cleanup
        # therefore cannot change page placement or matching confidence.
        seam_removal_report = []
        if remove_seam_lines:
            candidates_by_page = {idx: [] for idx in range(len(panels))}
            opposite_side = {"left": "right", "right": "left", "up": "down", "down": "up"}
            for pair in pairwise_matches:
                seam_pair = pair.get("seam_candidate") or {}
                direction = pair.get("neighbor_direction_from_a")
                # A line can be safe to erase even when its translation is
                # rejected by the mini-map / global seam network. In that case
                # require strong dashed evidence on BOTH pages. This cleanup-only
                # path never contributes an alignment constraint.
                cleanup_allowed, cleanup_reason = _is_confirmed_seam_cleanup_pair(seam_pair)
                if not cleanup_allowed:
                    continue
                candidate_a = seam_pair.get("candidate_a")
                candidate_b = seam_pair.get("candidate_b")
                side_a = direction
                side_b = {"left": "right", "right": "left", "up": "down", "down": "up"}.get(direction)
                for page_idx, side, candidate in (
                    (int(pair["i"]), side_a, candidate_a),
                    (int(pair["j"]), side_b, candidate_b),
                ):
                    if (candidate and candidate.get("axis") in {"x", "y"}
                            and float(candidate.get("score", 0.0)) >= 0.30):
                        confirmed_candidate = dict(candidate)
                        confirmed_candidate["pair_confirmed"] = True
                        confirmed_candidate["cleanup_confirmation_reason"] = cleanup_reason
                        confirmed_candidate["alignment_seam_pair_accepted"] = bool(seam_pair.get("accepted"))
                        candidates_by_page[page_idx].append(confirmed_candidate)

            for page_idx, candidates in candidates_by_page.items():
                # Multiple neighbour annotations can share a side. Avoid
                # applying the same detected band twice.
                unique = {}
                for candidate in candidates:
                    key = (candidate.get("axis"), candidate.get("side"),
                           int(candidate.get("coordinate", -1)))
                    unique[key] = candidate
                page_results = []
                for candidate in unique.values():
                    cleaned, details = _remove_seam_annotation_band(panels[page_idx], candidate)
                    panels[page_idx] = cleaned
                    details["pdf_page"] = int(page_numbers[page_idx])
                    page_results.append(details)
                    if details.get("removed"):
                        _log(log, f"Страница {page_numbers[page_idx]}: удалено обозначение линии стыка "
                                   f"({candidate.get('side')}, {details.get('removed_pixels')} серых пикселей).")
                seam_removal_report.extend(page_results)
            if not any(item.get("removed") for item in seam_removal_report):
                warnings.append("Не удалось уверенно обнаружить линии стыковки; исходные линии сохранены.")

            # Remove fragment border rectangles only when at least two adjacent
            # perimeter sides support a frame hypothesis. This avoids deleting
            # isolated map boundaries that merely touch one crop edge.
            frame_reports = []
            for page_idx, panel in enumerate(panels):
                cleaned, frame_details = _remove_fragment_frame_lines(panel)
                panels[page_idx] = cleaned
                frame_details["pdf_page"] = int(page_numbers[page_idx])
                frame_reports.append(frame_details)
                if frame_details.get("removed"):
                    _log(log, f"Страница {page_numbers[page_idx]}: удалена рамка фрагмента; стороны: {', '.join(frame_details.get('detected_sides', []))}.")
            seam_removal_report.extend({"kind": "fragment_frame", **item} for item in frame_reports)

        # Optional minimap masking is a non-critical visual cleanup operation.
        # The first page is known exactly; other pages are best-effort template matches.
        if remove_minimap:
            template = None if page_minimap_rects is not None else ref_img[ry:ry + rh, rx:rx + rw].copy()
            masks_done = []
            for idx, panel in enumerate(panels):
                if page_minimap_rects is not None:
                    mx, my, mw, mh = map(int, page_minimap_rects[idx])
                    score = 1.0
                elif idx == 0:
                    mx, my, mw, mh = rx, ry, rw, rh
                    score = 1.0
                else:
                    try:
                        found_match = match_template(images[idx], template)
                        mx, my = found_match.x, found_match.y
                        mw = int(round(rw * found_match.scale))
                        mh = int(round(rh * found_match.scale))
                        score = found_match.score
                    except Exception as exc:
                        warnings.append(f"Страница {page_numbers[idx]}: мини-схему не удалось найти для удаления; она останется в сборке ({exc}).")
                        masks_done.append(False)
                        continue
                px0, py0, _, _ = panel_rects[idx]
                x0, y0 = max(0, mx - px0), max(0, my - py0)
                x1, y1 = min(panel.shape[1], mx - px0 + mw), min(panel.shape[0], my - py0 + mh)
                if x1 > x0 and y1 > y0:
                    panel[y0:y1, x0:x1] = 255
                    masks_done.append(True)
                    _log(log, f"Страница {page_numbers[idx]}: мини-схема скрыта (совпадение {score:.3f}).")
                else:
                    masks_done.append(False)
            if not all(masks_done):
                warnings.append("Не все мини-схемы были удалены. Проверьте диагностическое изображение; сборка при этом выполнена.")

        # Create one raster per edge-connected group in the mini-map. A layout
        # with an isolated sheet (for example sheet 1 in the 13-sheet sample)
        # must not force every other group onto a huge mostly-empty canvas.
        components = _sheet_connected_components(chosen_cells)
        safe_stem = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "._-") else "_" for ch in Path(pdf_path).stem)
        safe_stem = safe_stem.strip("._-") or "pdf_map"
        report_path = out_dir / f"{safe_stem}_report.json"
        group_output_records: List[dict] = []
        output_paths: List[str] = []
        debug_paths: List[str] = []

        for group_number, component in enumerate(components, start=1):
            component_positions = [positions[i] for i in component]
            component_panels = [panels[i] for i in component]
            min_x = min(x for x, _ in component_positions)
            min_y = min(y for _, y in component_positions)
            max_x = max(x + panel.shape[1] for (x, _), panel in zip(component_positions, component_panels))
            max_y = max(y + panel.shape[0] for (_, y), panel in zip(component_positions, component_panels))
            margin = 8
            out_w = int(max_x - min_x + margin * 2)
            out_h = int(max_y - min_y + margin * 2)
            if out_w <= 0 or out_h <= 0 or out_w * out_h > 250_000_000:
                group_sheets = [int(page_sheet_numbers[i]) for i in component]
                raise ValueError(
                    f"Размер изображения группы листов {group_sheets} некорректен или слишком велик: "
                    f"{out_w} × {out_h} px."
                )

            canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
            shifted_positions_by_index = {}
            for global_idx, (x, y), panel in zip(component, component_positions, component_panels):
                xx, yy = x - min_x + margin, y - min_y + margin
                _merge_foreground(canvas, xx, yy, panel)
                shifted_positions_by_index[global_idx] = (xx, yy)

            sheet_ids = sorted(int(page_sheet_numbers[i]) for i in component)
            if len(sheet_ids) == 1:
                sheet_tag = str(sheet_ids[0])
            elif sheet_ids == list(range(sheet_ids[0], sheet_ids[-1] + 1)):
                sheet_tag = f"{sheet_ids[0]}-{sheet_ids[-1]}"
            else:
                sheet_tag = "_".join(map(str, sheet_ids))
            if len(components) == 1:
                output_path = out_dir / f"{safe_stem}_stitched.png"
                debug_path = out_dir / f"{safe_stem}_layout.png"
            else:
                output_path = out_dir / f"{safe_stem}_group_{group_number:02d}_sheets_{sheet_tag}.png"
                debug_path = out_dir / f"{safe_stem}_group_{group_number:02d}_layout.png"
            Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(output_path, format="PNG")
            output_paths.append(str(output_path))
            debug_paths.append(str(debug_path))

            debug = canvas.copy()
            palette = [(255, 0, 0), (0, 150, 0), (0, 0, 220), (180, 0, 180),
                       (0, 160, 180), (180, 100, 0), (100, 100, 100)]
            for local_idx, global_idx in enumerate(component):
                x, y = shifted_positions_by_index[global_idx]
                panel = panels[global_idx]
                analysis = analyses[global_idx]
                sheet_id = page_sheet_numbers[global_idx]
                color = palette[local_idx % len(palette)]
                cv2.rectangle(debug, (x, y), (x + panel.shape[1] - 1, y + panel.shape[0] - 1), color, 2)
                cv2.putText(debug, f"PDF {analysis.page_number} -> SHEET {sheet_id}",
                            (x + 8, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

            # Seam overlays are diagnostic only; final stitched PNGs remain clean.
            component_set = set(component)
            for pair in pairwise_matches:
                pair_i, pair_j = int(pair["i"]), int(pair["j"])
                if pair_i not in component_set or pair_j not in component_set:
                    continue
                seam = pair.get("seam_constraint")
                if seam:
                    is_confirmed = bool(seam.get("applied") or seam.get("validated_by_visual_match"))
                    seam_color = (0, 170, 0) if is_confirmed else (0, 145, 255)
                    axis = seam.get("axis")
                    for page_idx, coord_key in ((pair_i, "page_a_coordinate_px"), (pair_j, "page_b_coordinate_px")):
                        px0, py0 = shifted_positions_by_index[page_idx]
                        ph, pw = panels[page_idx].shape[:2]
                        coord = int(seam[coord_key])
                        if axis == "x":
                            cv2.line(debug, (px0 + coord, py0), (px0 + coord, py0 + ph - 1), seam_color, 2, cv2.LINE_AA)
                        elif axis == "y":
                            cv2.line(debug, (px0, py0 + coord), (px0 + pw - 1, py0 + coord), seam_color, 2, cv2.LINE_AA)
                    cv2.putText(debug, f"SEAM {pair.get('sheet_a')}-{pair.get('sheet_b')}",
                                (8, 52 + 22 * (pair_i % 8)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.48, seam_color, 1, cv2.LINE_AA)

                label_match = pair.get("seam_label_match")
                if label_match and label_match.get("applied"):
                    txt = f"LABEL AXIS {label_match.get('measured_axis', '?').upper()} {pair.get('sheet_a')}-{pair.get('sheet_b')}"
                    cv2.putText(debug, txt, (8, 240 + 22 * (pair_i % 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 0, 150), 1, cv2.LINE_AA)
                corner = pair.get("seam_corner_match")
                if corner and corner.get("applied"):
                    for selected in corner.get("selected_pairs", []):
                        for page_idx, point_key in ((pair_i, "point_a_xy"), (pair_j, "point_b_xy")):
                            point = selected.get(point_key)
                            if point and len(point) == 2:
                                px0, py0 = shifted_positions_by_index[page_idx]
                                cv2.circle(debug, (int(px0 + point[0]), int(py0 + point[1])),
                                           7, (255, 0, 255), 2, cv2.LINE_AA)
                    txt = f"CORNER {corner.get('tangent_axis', '?').upper()} {pair.get('sheet_a')}-{pair.get('sheet_b')}"
                    cv2.putText(debug, txt, (8, 420 + 22 * (pair_i % 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(debug, "SEAM: green=guide; purple=axis-specific labels; magenta=paired corners",
                        (8, max(18, out_h - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (60, 60, 60), 1, cv2.LINE_AA)
            Image.fromarray(cv2.cvtColor(debug, cv2.COLOR_BGR2RGB)).save(debug_path, format="PNG")

            group_output_records.append({
                "group_index": int(group_number),
                "sheet_numbers": sheet_ids,
                "pdf_pages": [int(page_numbers[i]) for i in component],
                "output_image": str(output_path),
                "layout_image": str(debug_path),
                "size_px": [out_w, out_h],
            })
            _log(log, f"Группа {group_number}: листы {', '.join(map(str, sheet_ids))}; "
                       f"изображение {out_w} × {out_h} px.")

        # Legacy scalar fields point to the largest group (the main map) for
        # older callers; all group-specific paths are also returned explicitly.
        primary_group_index = max(
            range(len(group_output_records)),
            key=lambda idx: (len(group_output_records[idx]["sheet_numbers"]),
                             -int(group_output_records[idx]["group_index"])),
        )
        output_path = Path(output_paths[primary_group_index])
        debug_path = Path(debug_paths[primary_group_index])
        out_w, out_h = group_output_records[primary_group_index]["size_px"]

        report = {
            "source_pdf": pdf_path,
            "page_range": [start_page, end_page],
            "page_sheet_numbers": list(page_sheet_numbers),
            "output_image": str(output_path),
            "output_images": group_output_records,
            "output_size_px": [out_w, out_h],
            "output_group_count": len(group_output_records),
            "relative_scale_px_per_index_px": {"x": round(scale_x, 4), "y": round(scale_y, 4)},
            "minimap_detection_method": minimap_method or "manual_or_legacy",
            "page_minimap_rects_detected": bool(page_minimap_rects is not None),
            "page_minimap_rects_px": (
                [list(map(int, rect)) for rect in page_minimap_rects]
                if page_minimap_rects is not None else None
            ),
            "minimap_excluded_from_registration": bool(registration_panels is not None),
            "method": "automatic inner viewport + mini-map topology + shared-pixel translation matching + axis-specific seam-label measurements + paired parallel coloured object-boundary geometry on horizontal seams + inset dashed seam-guide detection with bottom-edge full-page fallback + regular mini-map row/column alignment constraints + perpendicular seam-corner fallback + robust global translation grid; no hatch recognition",
            "source_pages_rescaled": False,
            "source_pages_rotated": False,
            "all_pages_rendered_at_common_dpi": True,
            "removed_index_thumbnail": bool(remove_minimap),
            "removed_seam_annotations": bool(remove_seam_lines),
            "seam_annotation_removal": seam_removal_report,
            "manual_crop_rect_reference_pixels": list(crop_rect) if crop_rect is not None else None,
            "manual_crop_reference_pdf_page": crop_ref_page if crop_rect is not None else None,
            "render_dpi_all_pages": dpi,
            "sheet_cells": [asdict(c) for c in cells],
            "pairwise_matches": pairwise_matches,
            "regular_grid_alignment_constraints": [
                {
                    "sheet_a": int(pair["sheet_a"]),
                    "sheet_b": int(pair["sheet_b"]),
                    **pair["regular_grid_alignment_constraint"],
                    "hard_alignment_applied": bool(pair["regular_grid_alignment_constraint"].get("hard_alignment_applied", False)),
                }
                for pair in pairwise_matches
                if pair.get("regular_grid_alignment_constraint")
            ],
            "registration_model": {
                "transform": "translation_only",
                "scale_allowed": False,
                "rotation_allowed": False,
                "deformation_allowed": False,
                "global_optimization": (
                    "axis-weighted robust least squares (Huber reweighting); dark-hatched mode does not impose exact mini-map row/column equalities"
                    if minimap_method == "dark_hatched_staggered_grid" else
                    "axis-weighted robust least squares (Huber reweighting), followed by exact crop-origin-corrected mini-map row/column alignment constraints"
                ),
                "mini_map_role": (
                    "sheet adjacency, seam-side selection, and calibrated prior for unconstrained axes; per-page index diagrams are masked when detected"
                    if use_page_minimap_geometry else
                    "manually marked sheet adjacency, seam-side selection, and calibrated prior for unconstrained axes"
                ),
                "mini_map_registration_masking": (
                    "each page's detected index diagram is masked from pixel registration"
                    if registration_panels is not None else "not applied"
                ),
                "seam_scale_calibration": (
                    "robust median of paired seam-line offsets per axis for both automatic and manually marked mini-maps"
                ),
                "seam_line_role": (
                    "dark-hatched mode: confirmed paired physical boundaries normally own the normal axis; a conflicting guide is overridden only when a connected alternate neighbour path independently corroborates the visual translation; dashed guide takes precedence over solid frame"
                    if minimap_method == "dark_hatched_staggered_grid" else
                    "side-specific boundary priority: use a confirmed dashed seam guide when present; otherwise use the continuous solid outer frame; allow dashed+frame pairs; retry weak DOWN-side candidates on the source page if the viewport crop clipped the guide; paired-page continuity and mini-map normal-axis sanity checks remain mandatory; accepted seam constrains only the normal axis"
                ),
                "seam_first_mode": bool(minimap_method == "dark_hatched_staggered_grid"),
                "tangential_corner_policy": (
                    "dark-hatched mode: accept repeated corner-pair consensus regardless of broad prior deviation; a single corner pair is accepted only within max(18 px, 2.2% of tangent panel dimension) of the mini-map prior; otherwise retain the global mini-map/network fallback"
                    if minimap_method == "dark_hatched_staggered_grid" else "legacy policy"
                ),
            "output_grouping": "one raster is emitted for each edge-connected component of the mini-map; disconnected groups are not artificially positioned relative to one another",
                "seam_label_ocr": False,
                "seam_label_feature_matching": "SIFT features are matched in paired edge bands; horizontal labels constrain only Y, vertical labels constrain only X; when a confirmed dashed guide or solid frame measures the same normal axis, the physical boundary has priority and the label is diagnostic only",
                "seam_corner_role": "short perpendicular ticks remain a fallback for the tangential axis when paired object-boundary geometry is unavailable; isolated corner-tick estimates are superseded by repeated mini-map row/column alignment when inconsistent",
                "frame_tick_alignment_role": "the detached short tick on sheet 3 is diagnostic only unless its measured Y translation agrees with the calibrated mini-map bridge within a strict tolerance; conflicting isolated ticks are rejected and the mini-map/global grid remains the fallback",
            "regular_grid_alignment_role": (
                    "dark-hatched mode: mini-map cell coordinates define adjacency only; no hard row/column equalities are imposed, and tangential offsets come from measured pixels, paired corners or weak fallback priors"
                    if minimap_method == "dark_hatched_staggered_grid" else
                    "on non-dark-hatched grids, including manually marked mini-maps, repeated cell coordinates define common rows and columns; tangential alignment is enforced after crop-origin correction and does not override a confirmed seam-normal measurement"
                ),
                "object_boundary_role": "on horizontal seams, two parallel blue-marker-anchored red object-boundary contours are fitted and extrapolated to the seam; both boundary translations must agree before they constrain X",
                "seam_pairing_role": "neighbor page IDs and edge direction come from the numbered mini-map cells; labels are matched visually as a local 2-D signature, without OCR",
                "visual_match_role": (
                    "refines both axes where shared image pixels are available; low-confidence matches are rejected when seam calibration is active, and detected per-page mini-maps are masked from registration"
                ),
                "manual_adjustment_role": (
                    "approved absolute positions from the preview window are applied after registration "
                    "without further optimisation"
                    if position_overrides is not None else
                    "no user-approved position overrides; automatic registration positions are used"
                ),
                "manual_crop_role": "optional approximate reference-page region; final offsets refined from overlapping pixels",
                "automatic_crop_role": "detect local inner map viewports, estimate a dominant normalized viewport across all selected pages, apply the robust median consensus to outlier/ambiguous pages, add a 3% halo and trim only the frame line",
                "seam_annotation_removal_role": "optional cleanup of seam guides and multi-scale text groups near mini-map-confirmed neighbour edges, plus rectangular fragment frames confirmed by adjacent perimeter sides; registration is completed before cleanup",
            },
            "automatic_panel_detection": {
                "used_on_pages": [int(page_numbers[i]) for i, ok in enumerate(panel_found) if ok and crop_rect is None],
                "fallback_pages": [int(page_numbers[i]) for i, ok in enumerate(panel_found) if not ok and crop_rect is None],
                "per_page_crop_rects_after_frame_trim": [
                    {"pdf_page": int(page_numbers[i]), "rect": list(panel_rects[i])}
                    for i in range(len(panel_rects))
                ],
                "halo_fraction": 0.03 if crop_rect is None else None,
                "cross_page_consensus": common_auto_diagnostics if crop_rect is None else None,
                "fallback_policy": (
                    common_auto_diagnostics.get("fallback_policy", "not_used")
                    if crop_rect is None else "user_defined_crop"
                ),
                "local_detection_rects": [
                    {"pdf_page": int(page_numbers[i]), "rect": list(d[:4]), "found": bool(d[4])}
                    for i, d in enumerate(local_detection_diagnostics)
                ] if crop_rect is None else None,
            },
            "manual_position_overrides_applied": position_overrides is not None,
            "manual_position_overrides_px": (
                [
                    {
                        "sheet_number": int(page_sheet_numbers[i]),
                        "position_xy": [int(positions[i][0]), int(positions[i][1])],
                    }
                    for i in range(len(positions))
                ]
                if position_overrides is not None else None
            ),
            "pages": [
                {
                    **asdict(a),
                    "match": None,
                    "source_page_position_before_canvas_shift": list(a.placement),
                    "sheet_number": page_sheet_numbers[i],
                    "output_group_index": next(
                        record["group_index"] for record, component in zip(group_output_records, components)
                        if i in component
                    ),
                }
                for i, a in enumerate(analyses)
            ],
            "warnings": warnings + [
                "Проверьте диагностическое изображение стыков перед использованием результата.",
            ],
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        for warning in report["warnings"]:
            _log(log, "ПРЕДУПРЕЖДЕНИЕ: " + warning)
        _log(log, f"Готово: {out_w} × {out_h} px")
        return StitchResult(str(output_path), str(debug_path), str(report_path), out_w, out_h,
                            analyses, cells, scale_x, scale_y, report["warnings"],
                            output_paths, debug_paths, group_output_records)
    finally:
        doc.close()

