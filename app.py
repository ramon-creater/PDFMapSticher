from __future__ import annotations

import math
import os
from collections import OrderedDict
import queue
import subprocess
import threading
import sys
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from tkinter.scrolledtext import ScrolledText

import fitz
from PIL import Image, ImageTk
import numpy as np

from stitcher_core import assemble_pdf, load_page_image, auto_detect_minimap_mapping


APP_TITLE = "Сборщик схем из PDF — 1.0"


def scheme_sheet_numbers(start_page: int, end_page: int) -> list[int]:
    """Return range-relative mini-scheme IDs for selected PDF pages."""
    if start_page < 1 or end_page < start_page:
        raise ValueError("Неверный диапазон страниц для нумерации мини-схемы.")
    return list(range(1, end_page - start_page + 2))


def _capture_canvas_zoom_anchor(canvas, anchor=None):
    """Capture the canvas-space point that must remain under a screen point."""
    if anchor is None:
        anchor = (max(1, canvas.winfo_width()) / 2.0,
                  max(1, canvas.winfo_height()) / 2.0)
    screen_x, screen_y = float(anchor[0]), float(anchor[1])
    return (
        (screen_x, screen_y),
        (float(canvas.canvasx(screen_x)), float(canvas.canvasy(screen_y))),
    )


def _restore_canvas_zoom_anchor_fast(canvas, anchor, base_canvas_point, scale_ratio):
    """Move the viewport to keep a canvas point under the cursor without idle updates."""
    screen_x, screen_y = anchor
    target_x = float(base_canvas_point[0]) * float(scale_ratio) - float(screen_x)
    target_y = float(base_canvas_point[1]) * float(scale_ratio) - float(screen_y)
    try:
        region = tuple(float(value) for value in canvas.cget("scrollregion").split())
        if len(region) != 4:
            return
        left, top, right, bottom = region
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        canvas.xview_moveto(min(1.0, max(0.0, (target_x - left) / width)))
        canvas.yview_moveto(min(1.0, max(0.0, (target_y - top) / height)))
    except (tk.TclError, ValueError, TypeError):
        return


def _restore_canvas_zoom_anchor(canvas, anchor, canvas_point, scale_ratio):
    """Restore a zoom anchor after the canvas scrollregion has been recalculated."""
    screen_x, screen_y = anchor
    target_x = float(canvas_point[0]) * float(scale_ratio) - screen_x
    target_y = float(canvas_point[1]) * float(scale_ratio) - screen_y
    try:
        region = tuple(float(value) for value in canvas.cget("scrollregion").split())
        if len(region) != 4:
            return
        left, top, right, bottom = region
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)

        for axis, target, start, extent, view_method, coord_method in (
            ("x", target_x, left, width, canvas.xview_moveto, canvas.canvasx),
            ("y", target_y, top, height, canvas.yview_moveto, canvas.canvasy),
        ):
            fraction = min(1.0, max(0.0, (target - start) / extent))
            # Tk clamps the requested view when the image does not fill the
            # viewport. Read back the actual origin and correct for rounding.
            for _ in range(2):
                view_method(fraction)
                canvas.update_idletasks()
                actual = float(coord_method(0))
                difference = target - actual
                if abs(difference) <= 0.75:
                    break
                fraction = min(1.0, max(0.0, fraction + difference / extent))
    except (tk.TclError, ValueError, TypeError):
        return



class _ZoomableImageWindow(tk.Toplevel):
    """Scrollable image canvas with fixed, always-visible toolbar and footer."""
    def __init__(self, parent, image, title, initial_zoom=1.0,
                 instruction="", extra_instruction=""):
        super().__init__(parent)
        self.transient(parent)
        self.grab_set()
        self.image_bgr = image
        image_array = np.asarray(image)
        if image_array.ndim == 2:
            # Some calibration/diagnostic paths provide a single-channel
            # preview. The selection window must accept it without trying to
            # index a nonexistent third colour dimension.
            self.pil_original = Image.fromarray(image_array.astype("uint8", copy=False)).convert("RGB")
        elif image_array.ndim == 3 and image_array.shape[2] == 1:
            self.pil_original = Image.fromarray(image_array[:, :, 0].astype("uint8", copy=False)).convert("RGB")
        elif image_array.ndim == 3 and image_array.shape[2] == 3:
            self.pil_original = Image.fromarray(image_array[:, :, ::-1])
        elif image_array.ndim == 3 and image_array.shape[2] == 4:
            self.pil_original = Image.fromarray(image_array[:, :, [2, 1, 0, 3]], mode="RGBA").convert("RGB")
        else:
            raise ValueError(f"Неподдерживаемый формат изображения для окна разметки: {image_array.shape}")
        self.zoom = float(initial_zoom)
        self.photo = None
        self.title(title)

        # Top controls are packed first, then the footer is reserved at the
        # bottom BEFORE the expanding canvas is packed.  This is important:
        # packing an expanding canvas first can push footer buttons below the
        # visible window on Windows/high-DPI displays.
        toolbar = ttk.Frame(self, padding=(10, 7, 10, 4))
        toolbar.pack(side="top", fill="x")
        ttk.Button(toolbar, text="−", width=4,
                   command=lambda: self.change_zoom(0.75)).pack(side="left")
        ttk.Button(toolbar, text="+", width=4,
                   command=lambda: self.change_zoom(1.35)).pack(side="left", padx=(4, 8))
        ttk.Button(toolbar, text="По размеру окна",
                   command=self.fit_image).pack(side="left")
        self.zoom_label = ttk.Label(toolbar, text="")
        self.zoom_label.pack(side="left", padx=10)

        if instruction:
            ttk.Label(self, text=instruction, wraplength=1000,
                      padding=(10, 2, 10, 5)).pack(side="top", anchor="w", fill="x")
        if extra_instruction:
            ttk.Label(self, text=extra_instruction, foreground="#555555",
                      wraplength=1000, padding=(10, 0, 10, 5)).pack(
                          side="top", anchor="w", fill="x")

        # Subclasses add their action buttons to this fixed-height footer.
        self.footer = ttk.Frame(self, padding=(8, 5, 8, 7))
        self.footer.pack(side="bottom", fill="x")

        frame = ttk.Frame(self)
        frame.pack(side="top", fill="both", expand=True, padx=10, pady=4)
        self.canvas = tk.Canvas(
            frame, width=960, height=560, cursor="crosshair",
            highlightthickness=1, highlightbackground="#999999"
        )
        hbar = ttk.Scrollbar(frame, orient="horizontal", command=self.canvas.xview)
        vbar = ttk.Scrollbar(frame, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        # Adapt the window to the available screen area instead of requiring
        # an 800 px tall window that can clip the footer on smaller displays.
        self.update_idletasks()
        screen_w = max(800, self.winfo_screenwidth() - 60)
        screen_h = max(560, self.winfo_screenheight() - 100)
        win_w = min(1080, screen_w)
        win_h = min(780, screen_h)
        self.geometry(f"{win_w}x{win_h}")
        self.minsize(min(760, win_w), min(540, win_h))
        self.render_image()
        self.canvas.bind("<Control-MouseWheel>", self.on_ctrl_wheel)
        self.canvas.bind("<Control-Button-4>", lambda e: self.change_zoom(1.25, anchor=(e.x, e.y)))
        self.canvas.bind("<Control-Button-5>", lambda e: self.change_zoom(0.8, anchor=(e.x, e.y)))

    def render_image(self):
        width = max(1, int(round(self.pil_original.width * self.zoom)))
        height = max(1, int(round(self.pil_original.height * self.zoom)))
        resampling = Image.Resampling.LANCZOS if self.zoom < 1 else Image.Resampling.NEAREST
        shown = self.pil_original.resize((width, height), resampling)
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("image")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo, tags="image")
        self.canvas.configure(scrollregion=(0, 0, width, height))
        self.zoom_label.configure(text=f"Увеличение: {self.zoom:.2f}×")
        if hasattr(self, "redraw_overlays"):
            self.redraw_overlays()

    def change_zoom(self, factor, anchor=None):
        old_zoom = self.zoom
        new_zoom = min(8.0, max(0.35, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-9:
            return
        anchor_screen, anchor_canvas = _capture_canvas_zoom_anchor(self.canvas, anchor)
        self.zoom = new_zoom
        self.render_image()
        _restore_canvas_zoom_anchor(
            self.canvas, anchor_screen, anchor_canvas, self.zoom / old_zoom
        )

    def fit_image(self):
        self.update_idletasks()
        avail_w = max(400, self.canvas.winfo_width() - 4)
        avail_h = max(300, self.canvas.winfo_height() - 4)
        self.zoom = min(1.0, avail_w / self.pil_original.width,
                        avail_h / self.pil_original.height)
        self.render_image()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def on_ctrl_wheel(self, event):
        self.change_zoom(
            1.2 if event.delta > 0 else 0.83,
            anchor=(event.x, event.y),
        )

    def image_coords(self, event):
        x = self.canvas.canvasx(event.x) / self.zoom
        y = self.canvas.canvasy(event.y) / self.zoom
        return (int(round(x)), int(round(y)))


class RegionSelector(_ZoomableImageWindow):
    """Select a rectangular region on a full-resolution page with zoom/pan."""
    def __init__(self, parent, image, page_number, on_save,
                 window_title=None, primary_instruction=None, secondary_instruction=None):
        instruction = (primary_instruction or "Обведите нужную область прямоугольником.")
        instruction += " Увеличивайте кнопкой + и перемещайтесь полосами прокрутки."
        self.selection = None
        self.rect_id = None
        super().__init__(parent, image, window_title or f"Выбор области — страница {page_number}",
                         initial_zoom=min(1.0, 900 / image.shape[1], 650 / image.shape[0]),
                         instruction=instruction, extra_instruction=secondary_instruction or "")
        self.on_save = on_save
        self.start = None
        self.selection_label = ttk.Label(self.footer, text="Область не выделена", foreground="#555555")
        self.selection_label.pack(side="left")
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        ttk.Button(self.footer, text="Отмена", command=self.request_close).pack(side="right")
        ttk.Button(self.footer, text="Сохранить выделение", command=self.save).pack(side="right", padx=(0, 8))
        self.protocol("WM_DELETE_WINDOW", self.request_close)
        self.bind("<Control-s>", lambda _event: self.save())

    def on_press(self, event):
        self.start = self.image_coords(event)
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        x, y = self.start
        self.rect_id = self.canvas.create_rectangle(x*self.zoom, y*self.zoom, x*self.zoom, y*self.zoom,
                                                     outline="#ff2020", width=3, tags="selection")

    def redraw_overlays(self):
        self.canvas.delete("selection")
        if self.selection:
            x, y, w, h = self.selection
            self.rect_id = self.canvas.create_rectangle(x*self.zoom, y*self.zoom, (x+w)*self.zoom, (y+h)*self.zoom,
                                                        outline="#ff2020", width=3, tags="selection")

    def on_drag(self, event):
        if self.start and self.rect_id:
            x, y = self.image_coords(event)
            self.canvas.coords(self.rect_id, self.start[0]*self.zoom, self.start[1]*self.zoom,
                               x*self.zoom, y*self.zoom)

    def on_release(self, event):
        if not self.start:
            return
        x0, y0 = self.start
        x1, y1 = self.image_coords(event)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        self.selection = (x0, y0, x1-x0, y1-y0)
        self.selection_label.configure(
            text=f"Выделено: {self.selection[2]} × {self.selection[3]} px",
            foreground="#176b2c",
        )
        self.redraw_overlays()

    def request_close(self):
        if self.selection is None:
            self.destroy()
            return
        answer = messagebox.askyesnocancel(
            "Сохранить выделенную область?",
            "Область уже выделена.\n\n"
            "Да — сохранить и закрыть окно.\n"
            "Нет — закрыть без сохранения.\n"
            "Отмена — вернуться к выделению.",
            parent=self,
        )
        if answer is True:
            self.save()
        elif answer is False:
            self.destroy()

    def save(self):
        if not self.selection or self.selection[2] < 20 or self.selection[3] < 20:
            messagebox.showwarning("Область не выделена", "Увеличьте изображение и обведите прямоугольник.", parent=self)
            return
        try:
            self.on_save(self.selection)
        except Exception as exc:
            messagebox.showerror("Не удалось сохранить выделение", str(exc), parent=self)
            return
        self.destroy()


class MultiRectSelector(_ZoomableImageWindow):
    """Mark sheet rectangles on a zoomed minimap and assign explicit sheet IDs."""
    def __init__(self, parent, image, page_number, on_save, max_sheet_number=9999):
        self.max_sheet_number = int(max_sheet_number)
        instruction = (
            "На увеличенной мини-схеме обведите прямоугольники листов. "
            "После каждого выделения введите номер, напечатанный ВНУТРИ ячейки мини-схемы. "
            "Это номер листа схемы, а не номер страницы PDF. "
            "Штриховку определять не нужно."
        )
        self.items = []
        self.active_rect = None
        super().__init__(parent, image, f"Разметка мини-схемы — страница {page_number}",
                         initial_zoom=3.0, instruction=instruction)
        self.on_save = on_save
        self.start = None
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.count_label = ttk.Label(self.footer, text="Размечено листов: 0")
        self.count_label.pack(side="left")
        ttk.Button(self.footer, text="Отмена", command=self.request_close).pack(side="right")
        ttk.Button(self.footer, text="Отменить последний", command=self.undo).pack(side="right", padx=(0, 8))
        self.save_button = ttk.Button(self.footer, text="Сохранить разметку", command=self.finish)
        self.save_button.pack(side="right", padx=(0, 8))
        self.protocol("WM_DELETE_WINDOW", self.request_close)
        self.bind("<Control-s>", lambda _event: self.finish())

    def on_press(self, event):
        self.start = self.image_coords(event)
        if self.active_rect:
            self.canvas.delete(self.active_rect)
        x, y = self.start
        self.active_rect = self.canvas.create_rectangle(x*self.zoom, y*self.zoom, x*self.zoom, y*self.zoom,
                                                         outline="#ff2020", width=3, tags="selection")

    def on_drag(self, event):
        if self.start and self.active_rect:
            x, y = self.image_coords(event)
            self.canvas.coords(self.active_rect, self.start[0]*self.zoom, self.start[1]*self.zoom,
                               x*self.zoom, y*self.zoom)

    def on_release(self, event):
        if not self.start or not self.active_rect:
            return
        x0, y0 = self.start
        x1, y1 = self.image_coords(event)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        rect = (x0, y0, x1-x0, y1-y0)
        self.start = None
        if rect[2] < 6 or rect[3] < 6:
            self.canvas.delete(self.active_rect)
            self.active_rect = None
            return
        sheet_id = simpledialog.askinteger(
            "Номер листа на мини-схеме",
            "Введите номер, напечатанный внутри выделенной ячейки мини-схемы\n"
            "(не номер страницы PDF):",
            parent=self, minvalue=1, maxvalue=self.max_sheet_number,
        )
        if sheet_id is None:
            self.canvas.delete(self.active_rect)
            self.active_rect = None
            return
        if any(item[4] == sheet_id for item in self.items):
            messagebox.showwarning("Повтор номера", f"Лист {sheet_id} уже размечен.", parent=self)
            self.canvas.delete(self.active_rect)
            self.active_rect = None
            return
        self.items.append((*rect, int(sheet_id)))
        self.active_rect = None
        self.redraw_overlays()
        self.count_label.configure(text=f"Размечено листов: {len(self.items)}")

    def redraw_overlays(self):
        self.canvas.delete("selection")
        self.canvas.delete("selection_label")
        for x, y, w, h, sheet_id in getattr(self, "items", []):
            self.canvas.create_rectangle(x*self.zoom, y*self.zoom, (x+w)*self.zoom, (y+h)*self.zoom,
                                         outline="#ff2020", width=3, tags="selection")
            cx = (x + w/2) * self.zoom
            cy = (y + h/2) * self.zoom
            self.canvas.create_text(cx, cy, text=str(sheet_id), fill="#ff0000",
                                    font=("Segoe UI", max(12, int(13*self.zoom/2)), "bold"), tags="selection_label")

    def undo(self):
        if not self.items:
            return
        self.items.pop()
        self.redraw_overlays()
        self.count_label.configure(text=f"Размечено листов: {len(self.items)}")

    def request_close(self):
        if not self.items:
            self.destroy()
            return
        answer = messagebox.askyesnocancel(
            "Сохранить разметку?",
            "Вы уже отметили прямоугольники листов.\n\n"
            "Да — сохранить разметку и закрыть окно.\n"
            "Нет — закрыть без сохранения.\n"
            "Отмена — вернуться к разметке.",
            parent=self,
        )
        if answer is True:
            self.finish()
        elif answer is False:
            self.destroy()

    def finish(self):
        if len(self.items) < 2:
            messagebox.showwarning(
                "Недостаточно данных",
                "Отметьте минимум два прямоугольника листов перед сохранением.",
                parent=self,
            )
            return
        try:
            self.on_save(list(self.items))
        except Exception as exc:
            messagebox.showerror("Не удалось сохранить разметку", str(exc), parent=self)
            return
        self.destroy()


class LayoutPreviewWindow(tk.Toplevel):
    """Interactive review of the automatic sheet layout before final assembly."""

    def __init__(self, parent, preview, on_accept):
        super().__init__(parent)
        self.parent = parent
        self.preview = preview
        self.on_accept = on_accept
        # Keep standard Windows title-bar controls (minimize, maximize/restore).
        # A transient tool window suppresses those controls on some platforms.
        self.resizable(True, True)
        self.grab_set()
        self.title("Предварительный просмотр раскладки")
        screen_w = max(980, self.winfo_screenwidth() - 50)
        screen_h = max(650, self.winfo_screenheight() - 90)
        win_w = min(1320, screen_w)
        win_h = min(900, screen_h)
        self.geometry(f"{win_w}x{win_h}")
        self.minsize(min(900, win_w), min(600, win_h))
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Escape>", lambda _event: self.close())

        self.positions = [(int(x), int(y)) for x, y in preview.positions]
        self.deltas = [[0, 0] for _ in self.positions]
        self.selected_index = 0
        self._syncing_controls = False
        self._drag_state = None
        self._canvas_items = {}
        self._photos = []
        self._panel_photo_refs = {}
        self._render_after_id = None
        self._zoom_animation_after_id = None
        self._zoom_animation_generation = 0
        self._zoom_animating = False
        self._zoom_target_zoom = None
        self._zoom_anchor_screen = None
        self._zoom_anchor_base_canvas = None
        self._zoom_last_input_time = 0.0
        self._zoom_last_tick_time = 0.0
        self._zoom_frame_interval_ms = 33
        self._zoom_easing_seconds = 0.055
        self._zoom_idle_settle_seconds = 0.085
        self._zoom_proxy_item = None
        self._zoom_proxy_photo = None
        self._zoom_proxy_buffer = None
        self._zoom_proxy_source = None
        self._zoom_proxy_logical_size = None
        self._zoom_proxy_origin = None
        self._zoom_proxy_base_zoom = None
        self._initial_fit_after_id = None
        self._render_debounce_ms = 40
        self._render_overscan_fraction = 0.20
        self._tile_photo_cache = OrderedDict()
        self._tile_photo_cache_bytes = 0
        self._tile_photo_cache_limit = 96 * 1024 * 1024
        self._tile_cache_hits = 0
        self._tile_cache_misses = 0
        self.preview_scale = max(
            0.000001, min(1.0, float(getattr(preview, "render_scale", 1.0)))
        )
        # Keep the low-resolution BGR arrays only. RGB/alpha conversion and
        # PIL/Tk image creation are deferred until a panel crop is visible.
        self._panel_arrays = []
        self._panel_sizes = []
        for panel in preview.panels:
            array = np.asarray(panel)
            if array.ndim != 3 or array.shape[2] != 3:
                raise ValueError(
                    f"Неподдерживаемый формат фрагмента предпросмотра: {array.shape}"
                )
            self._panel_arrays.append(array)
            self._panel_sizes.append((int(array.shape[1]), int(array.shape[0])))
        self.preview_components = (
            [list(component) for component in preview.components]
            if preview.components else []
        )
        self.preview_sheet_numbers = list(preview.sheet_numbers)
        self.preview_page_numbers = list(preview.page_numbers)
        self.preview = None  # Release the wrapper (and its full list of page arrays).
        preview_pixels = sum(width * height for width, height in self._panel_sizes)
        # Bound the total number of pixels converted into Tk PhotoImages at
        # once. Large multi-sheet previews therefore get a lower zoom ceiling.
        self._max_zoom = min(
            8.0, max(1.0, (48_000_000.0 / max(1, preview_pixels)) ** 0.5)
        )
        self.zoom = 1.0
        self._fullscreen = False
        self._left_shift_pressed = False

        self.display_base_positions, self.layout_width, self.layout_height = self._layout_components()

        toolbar = ttk.Frame(self, padding=(10, 7, 10, 4))
        toolbar.pack(side="top", fill="x")
        ttk.Button(toolbar, text="−", width=4, command=lambda: self.change_zoom(0.75)).pack(side="left")
        ttk.Button(toolbar, text="+", width=4, command=lambda: self.change_zoom(1.35)).pack(side="left", padx=(4, 8))
        ttk.Button(toolbar, text="По размеру окна", command=self.fit_image).pack(side="left")
        self.fullscreen_button = ttk.Button(
            toolbar, text="На весь экран", command=self._toggle_fullscreen
        )
        self.fullscreen_button.pack(side="left", padx=(8, 0))
        self.zoom_label = ttk.Label(toolbar, text="")
        self.zoom_label.pack(side="left", padx=10)
        ttk.Label(
            toolbar,
            text="Стрелки: 10 px; левый Shift + стрелка: 1 px; колесо: масштаб; F11: весь экран.",
            foreground="#555555",
        ).pack(side="left", padx=(12, 0))

        body = ttk.Frame(self, padding=(10, 4, 10, 4))
        body.pack(fill="both", expand=True)

        canvas_frame = ttk.Frame(body)
        canvas_frame.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(
            canvas_frame, background="#f4f4f4", cursor="fleur",
            highlightthickness=1, highlightbackground="#999999",
        )
        self.hbar = ttk.Scrollbar(
            canvas_frame, orient="horizontal", command=self._scroll_x
        )
        self.vbar = ttk.Scrollbar(
            canvas_frame, orient="vertical", command=self._scroll_y
        )
        self.canvas.configure(
            xscrollcommand=self._on_xscroll_changed,
            yscrollcommand=self._on_yscroll_changed,
        )
        hbar, vbar = self.hbar, self.vbar
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)
        self.canvas.bind("<ButtonPress-1>", self._drag_start)
        self.canvas.bind("<B1-Motion>", self._drag_motion)
        self.canvas.bind("<ButtonRelease-1>", self._drag_end)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._on_mouse_wheel_step(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._on_mouse_wheel_step(event, -1))
        self.canvas.bind("<Configure>", self._on_canvas_configure, add="+")

        controls = ttk.LabelFrame(body, text="Положение листа", padding=10)
        controls.pack(side="right", fill="y", padx=(10, 0))
        controls.configure(width=250)
        controls.pack_propagate(False)

        self.sheet_var = tk.StringVar()
        sheet_labels = [
            f"Лист {sheet_id}  (PDF стр. {page_number})"
            for sheet_id, page_number in zip(preview.sheet_numbers, preview.page_numbers)
        ]
        self.sheet_combo = ttk.Combobox(
            controls, textvariable=self.sheet_var, values=sheet_labels,
            state="readonly", width=27,
        )
        self.sheet_combo.pack(fill="x", pady=(3, 12))
        self.sheet_combo.current(0)
        self.sheet_combo.bind("<<ComboboxSelected>>", self._sheet_changed)

        ttk.Label(controls, text="Смещение относительно автоматики, пиксели:").pack(anchor="w", pady=(0, 7))
        self.dx_var = tk.StringVar(value="0")
        self.dy_var = tk.StringVar(value="0")
        ttk.Label(controls, text="ΔX — вправо / влево").pack(anchor="w")
        x_spin = ttk.Spinbox(
            controls, from_=-100000, to=100000, increment=1,
            textvariable=self.dx_var, width=12, command=self._apply_controls,
        )
        x_spin.pack(anchor="w", pady=(2, 8))
        ttk.Label(controls, text="ΔY — вверх (+) / вниз (−)").pack(anchor="w")
        y_spin = ttk.Spinbox(
            controls, from_=-100000, to=100000, increment=1,
            textvariable=self.dy_var, width=12, command=self._apply_controls,
        )
        y_spin.pack(anchor="w", pady=(2, 5))
        for widget in (x_spin, y_spin):
            widget.bind("<Return>", self._apply_controls)
            widget.bind("<FocusOut>", self._apply_controls)

        ttk.Separator(controls).pack(fill="x", pady=10)
        ttk.Label(controls, text="Перемещение по X").pack(anchor="w")
        x_row = ttk.Frame(controls)
        x_row.pack(fill="x", pady=(4, 9))
        for label, amount in (("−10", -10), ("−1", -1), ("+1", 1), ("+10", 10)):
            ttk.Button(
                x_row, text=label, width=5,
                command=lambda value=amount: self._nudge(0, value),
            ).pack(side="left", expand=True, padx=1)

        ttk.Label(controls, text="Перемещение по Y").pack(anchor="w")
        y_row = ttk.Frame(controls)
        y_row.pack(fill="x", pady=(4, 9))
        for label, amount in (("−10", -10), ("−1", -1), ("+1", 1), ("+10", 10)):
            ttk.Button(
                y_row, text=label, width=5,
                command=lambda value=amount: self._nudge(1, value),
            ).pack(side="left", expand=True, padx=1)

        ttk.Separator(controls).pack(fill="x", pady=10)
        ttk.Button(controls, text="Сбросить смещение листа", command=self._reset_selected).pack(fill="x")
        ttk.Button(controls, text="Сбросить все смещения", command=self._reset_all).pack(fill="x", pady=(6, 0))
        ttk.Label(
            controls,
            text="Синим выделен выбранный лист. Изменения задаются в пикселях исходного изображения.",
            wraplength=220, foreground="#555555",
        ).pack(anchor="w", pady=(12, 0))

        footer = ttk.Frame(self, padding=(10, 5, 10, 9))
        footer.pack(side="bottom", fill="x")
        ttk.Button(footer, text="Отмена", command=self.close).pack(side="right")
        ttk.Button(
            footer, text="Собрать итоговое изображение",
            command=self.accept,
        ).pack(side="right", padx=(0, 8))

        self._update_scrollregion()
        self._render_visible_canvas()
        self._initial_fit_after_id = self.after(120, self._run_initial_fit)
        self.bind("<F11>", self._toggle_fullscreen)
        self.bind("<Escape>", self._on_escape)
        self._bind_keyboard_controls(self)

    def _bind_keyboard_controls(self, widget):
        """Install arrow bindings before widget-class bindings on every child."""
        for key in ("Left", "Right", "Up", "Down"):
            widget.bind(f"<KeyPress-{key}>", self._on_arrow_key, add="+")
        widget.bind("<KeyPress-Shift_L>", self._on_left_shift_press, add="+")
        widget.bind("<KeyRelease-Shift_L>", self._on_left_shift_release, add="+")
        for child in widget.winfo_children():
            self._bind_keyboard_controls(child)

    @staticmethod
    def _prepare_visible_crop(panel, bounds):
        """Convert only a visible BGR crop into a transparent PIL image."""
        left, top, right, bottom = bounds
        source_crop = np.asarray(panel)[top:bottom, left:right]
        rgb = np.ascontiguousarray(source_crop[:, :, ::-1])
        alpha = np.where(np.min(rgb, axis=2) < 248, 255, 0).astype(np.uint8)
        return Image.fromarray(np.dstack((rgb, alpha)))

    def _layout_components(self):
        count = len(self.positions)
        components = self.preview_components or [list(range(count))]
        display_positions = [None] * count
        scaled_positions = [
            (int(round(x * self.preview_scale)), int(round(y * self.preview_scale)))
            for x, y in self.positions
        ]
        cursor_y = 24
        total_width = 0
        for component in components:
            if not component:
                continue
            min_x = min(scaled_positions[i][0] for i in component)
            min_y = min(scaled_positions[i][1] for i in component)
            max_x = max(
                scaled_positions[i][0] + self._panel_sizes[i][0] for i in component
            )
            max_y = max(
                scaled_positions[i][1] + self._panel_sizes[i][1] for i in component
            )
            for i in component:
                x, y = scaled_positions[i]
                display_positions[i] = (x - min_x + 24, y - min_y + cursor_y)
            total_width = max(total_width, max_x - min_x + 48)
            cursor_y += max_y - min_y + 72
        for i, value in enumerate(display_positions):
            if value is None:
                display_positions[i] = (24, cursor_y)
                cursor_y += self._panel_sizes[i][1] + 48
        return display_positions, max(1, total_width), max(1, cursor_y + 24)

    def _display_xy(self, index):
        x, y = self.display_base_positions[index]
        dx, dy = self.deltas[index]
        # Position deltas are stored and returned in original source pixels.
        # Only their on-screen representation is multiplied by preview_scale.
        return (
            int(round((x + dx * self.preview_scale) * self.zoom)),
            int(round((y - dy * self.preview_scale) * self.zoom)),
        )

    def _panel_canvas_bounds(self, index):
        x, y = self._display_xy(index)
        panel_width, panel_height = self._panel_sizes[index]
        width = max(1, int(round(panel_width * self.zoom)))
        height = max(1, int(round(panel_height * self.zoom)))
        return x, y, x + width, y + height

    def _schedule_render(self, delay_ms=None, throttle=False):
        """Schedule one viewport render; optionally throttle continuous dragging."""
        if self._zoom_animating:
            return
        if self._render_after_id is not None:
            if throttle:
                return
            try:
                self.after_cancel(self._render_after_id)
            except tk.TclError:
                pass
            self._render_after_id = None

        delay = self._render_debounce_ms if delay_ms is None else max(0, int(delay_ms))
        try:
            self._render_after_id = self.after(delay, self._run_scheduled_render)
        except tk.TclError:
            self._render_after_id = None

    def _run_scheduled_render(self):
        self._render_after_id = None
        try:
            if self.winfo_exists():
                self._render_visible_canvas()
        except tk.TclError:
            pass

    def _on_canvas_configure(self, _event=None):
        self._schedule_render()

    def _on_xscroll_changed(self, first, last):
        self.hbar.set(first, last)
        self._schedule_render()

    def _on_yscroll_changed(self, first, last):
        self.vbar.set(first, last)
        self._schedule_render()

    def _scroll_x(self, *args):
        self.canvas.xview(*args)
        self._schedule_render()

    def _scroll_y(self, *args):
        self.canvas.yview(*args)
        self._schedule_render()

    def _current_render_bounds(self):
        viewport_left = float(self.canvas.canvasx(0))
        viewport_top = float(self.canvas.canvasy(0))
        viewport_width = max(1, self.canvas.winfo_width())
        viewport_height = max(1, self.canvas.winfo_height())
        margin_x = viewport_width * self._render_overscan_fraction
        margin_y = viewport_height * self._render_overscan_fraction
        return (
            viewport_left - margin_x,
            viewport_top - margin_y,
            viewport_left + viewport_width + margin_x,
            viewport_top + viewport_height + margin_y,
        )

    def _tile_size_for_zoom(self):
        # Keep a tile close to 512 screen pixels, avoiding hundreds of tiny
        # Tk image objects at overview scale and huge images at high zoom.
        return max(64, min(2048, int(round(512.0 / max(self.zoom, 0.025)))))

    def _tile_photo(self, index, tile_bounds):
        """Return a cached Tk image for one source tile at the current zoom."""
        left, top, right, bottom = tile_bounds
        cache_key = (
            index, left, top, right, bottom, round(float(self.zoom), 4)
        )
        cached = self._tile_photo_cache.get(cache_key)
        if cached is not None:
            self._tile_photo_cache.move_to_end(cache_key)
            self._tile_cache_hits += 1
            return cached

        self._tile_cache_misses += 1
        panel = self._panel_arrays[index]
        tile = self._prepare_visible_crop(panel, tile_bounds)
        display_width = max(1, int(round(tile.width * self.zoom)))
        display_height = max(1, int(round(tile.height * self.zoom)))
        if tile.size != (display_width, display_height):
            if self.zoom < 0.35:
                resampling = Image.Resampling.BOX
            elif self.zoom < 0.85:
                resampling = Image.Resampling.BILINEAR
            elif self.zoom < 1.0:
                resampling = Image.Resampling.LANCZOS
            else:
                resampling = Image.Resampling.NEAREST
            tile = tile.resize((display_width, display_height), resampling)

        photo = ImageTk.PhotoImage(tile, master=self.canvas)
        estimated_bytes = display_width * display_height * 4
        if estimated_bytes <= self._tile_photo_cache_limit:
            self._tile_photo_cache[cache_key] = photo
            self._tile_photo_cache_bytes += estimated_bytes
            while self._tile_photo_cache_bytes > self._tile_photo_cache_limit:
                _old_key, old_photo = self._tile_photo_cache.popitem(last=False)
                self._tile_photo_cache_bytes -= old_photo.width() * old_photo.height() * 4
        return photo

    def _render_panel(self, index, render_bounds):
        """Create cached image tiles and overlays for one visible panel."""
        render_left, render_top, render_right, render_bottom = render_bounds
        x, y, right, bottom = self._panel_canvas_bounds(index)
        if (right <= render_left or x >= render_right
                or bottom <= render_top or y >= render_bottom):
            return False

        crop_left = max(0, int(math.floor((render_left - x) / self.zoom)))
        crop_top = max(0, int(math.floor((render_top - y) / self.zoom)))
        panel_width, panel_height = self._panel_sizes[index]
        crop_right = min(
            panel_width, int(math.ceil((render_right - x) / self.zoom))
        )
        crop_bottom = min(
            panel_height, int(math.ceil((render_bottom - y) / self.zoom))
        )
        if crop_right <= crop_left or crop_bottom <= crop_top:
            return False

        tile_size = self._tile_size_for_zoom()
        first_tile_x = (crop_left // tile_size) * tile_size
        first_tile_y = (crop_top // tile_size) * tile_size
        tile_items = []
        photo_refs = []
        for tile_top in range(first_tile_y, crop_bottom, tile_size):
            for tile_left in range(first_tile_x, crop_right, tile_size):
                tile_right = min(panel_width, tile_left + tile_size)
                tile_bottom = min(panel_height, tile_top + tile_size)
                tile_bounds = (tile_left, tile_top, tile_right, tile_bottom)
                photo = self._tile_photo(index, tile_bounds)
                image_id = self.canvas.create_image(
                    x + tile_left * self.zoom,
                    y + tile_top * self.zoom,
                    anchor="nw",
                    image=photo,
                    tags=("rendered", "sheet", f"sheet_{index}"),
                )
                tile_items.append((image_id, tile_left, tile_top))
                photo_refs.append(photo)

        frame_color = "#1769d2" if index == self.selected_index else "#777777"
        frame_id = self.canvas.create_rectangle(
            x, y, right, bottom,
            outline=frame_color,
            width=3 if index == self.selected_index else 1,
            tags=("rendered", "overlay", f"sheet_{index}"),
        )
        label_id = None
        if (render_left <= x + 7 <= render_right
                and render_top <= y + 6 <= render_bottom):
            label_id = self.canvas.create_text(
                x + 7, y + 6, anchor="nw",
                text=f"Лист {self.preview_sheet_numbers[index]}  /  PDF {self.preview_page_numbers[index]}",
                fill=frame_color, font=("Segoe UI", 10, "bold"),
                tags=("rendered", "overlay", f"sheet_{index}"),
            )

        coverage = (
            min(tile_left for _image_id, tile_left, _tile_top in tile_items),
            min(tile_top for _image_id, _tile_left, tile_top in tile_items),
            max(
                min(panel_width, tile_left + tile_size)
                for _image_id, tile_left, _tile_top in tile_items
            ),
            max(
                min(panel_height, tile_top + tile_size)
                for _image_id, _tile_left, tile_top in tile_items
            ),
        )
        self._canvas_items[index] = {
            "tiles": tile_items,
            "frame": frame_id,
            "label": label_id,
            "coverage": coverage,
        }
        self._panel_photo_refs[index] = photo_refs
        return True

    def _sync_visible_photo_refs(self):
        self._photos = [
            photo
            for panel_photos in self._panel_photo_refs.values()
            for photo in panel_photos
        ]

    def _rerender_panel(self, index):
        """Refresh only one moved sheet, reusing cached tiles where possible."""
        self.canvas.delete(f"sheet_{index}")
        self._canvas_items.pop(index, None)
        self._panel_photo_refs.pop(index, None)
        self._render_panel(index, self._current_render_bounds())
        self._sync_visible_photo_refs()

    def _panel_needs_refresh(self, index):
        """Check whether the current visible crop is still covered by its tiles."""
        items = self._canvas_items.get(index)
        if items is None:
            return True

        render_left, render_top, render_right, render_bottom = self._current_render_bounds()
        x, y, right, bottom = self._panel_canvas_bounds(index)
        if (right <= render_left or x >= render_right
                or bottom <= render_top or y >= render_bottom):
            return False

        panel_width, panel_height = self._panel_sizes[index]
        needed = (
            max(0, int(math.floor((render_left - x) / self.zoom))),
            max(0, int(math.floor((render_top - y) / self.zoom))),
            min(panel_width, int(math.ceil((render_right - x) / self.zoom))),
            min(panel_height, int(math.ceil((render_bottom - y) / self.zoom))),
        )
        covered = items["coverage"]
        return (
            needed[0] < covered[0] or needed[1] < covered[1]
            or needed[2] > covered[2] or needed[3] > covered[3]
        )

    def _render_visible_canvas(self):
        """Draw visible panels as cached tiles, leaving off-screen panels unrendered."""
        self.canvas.delete("rendered")
        self._photos = []
        self._panel_photo_refs = {}
        self._canvas_items = {}
        render_bounds = self._current_render_bounds()
        for index in range(len(self._panel_arrays)):
            self._render_panel(index, render_bounds)
        self._sync_visible_photo_refs()
        self.zoom_label.configure(text=f"Масштаб: {self.zoom:.2f}×")

    def _scrollregion_for_zoom(self, zoom):
        # Include every panel, including those not currently rendered.
        bounds = []
        for index, (panel_width, panel_height) in enumerate(self._panel_sizes):
            base_x, base_y = self.display_base_positions[index]
            dx, dy = self.deltas[index]
            x = int(round((base_x + dx * self.preview_scale) * zoom))
            y = int(round((base_y - dy * self.preview_scale) * zoom))
            width = max(1, int(round(panel_width * zoom)))
            height = max(1, int(round(panel_height * zoom)))
            bounds.append((x, y, x + width, y + height))
        min_x = min([0] + [item[0] for item in bounds]) - 24
        min_y = min([0] + [item[1] for item in bounds]) - 24
        max_x = max(
            [int(self.layout_width * zoom + 48)] + [item[2] + 24 for item in bounds]
        )
        max_y = max(
            [int(self.layout_height * zoom + 48)] + [item[3] + 24 for item in bounds]
        )
        return min_x, min_y, max_x, max_y

    def _update_scrollregion(self):
        self.canvas.configure(scrollregion=self._scrollregion_for_zoom(self.zoom))

    def _expand_scrollregion_for_zoom(self, zoom):
        """Grow the scrollable range when the animation target moves outward."""
        target = self._scrollregion_for_zoom(zoom)
        try:
            current = tuple(
                float(value) for value in self.canvas.cget("scrollregion").split()
            )
        except (tk.TclError, ValueError):
            current = target
        if len(current) == 4:
            target = (
                min(current[0], target[0]),
                min(current[1], target[1]),
                max(current[2], target[2]),
                max(current[3], target[3]),
            )
        self.canvas.configure(scrollregion=target)

    def _run_initial_fit(self):
        self._initial_fit_after_id = None
        try:
            if self.winfo_exists():
                self.fit_image()
        except tk.TclError:
            pass

    def fit_image(self):
        if self._initial_fit_after_id is not None:
            try:
                self.after_cancel(self._initial_fit_after_id)
            except tk.TclError:
                pass
            self._initial_fit_after_id = None
        # The fit command is an immediate, deliberate view reset; cancel any
        # temporary zoom proxy so it cannot overwrite the fitted view later.
        if self._zoom_animation_after_id is not None:
            try:
                self.after_cancel(self._zoom_animation_after_id)
            except tk.TclError:
                pass
            self._zoom_animation_after_id = None
        self._zoom_animation_generation += 1
        self._zoom_animating = False
        self._clear_zoom_proxy()
        self.update_idletasks()
        available_width = max(350, self.canvas.winfo_width() - 20)
        available_height = max(250, self.canvas.winfo_height() - 20)
        self.zoom = min(
            1.0,
            available_width / max(1, self.layout_width),
            available_height / max(1, self.layout_height),
        )
        self.zoom = max(0.025, min(self.zoom, self._max_zoom))
        self._update_scrollregion()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self._schedule_render(0)

    def _build_zoom_proxy(self):
        """Compose a low-resolution proxy from tiles already displayed on canvas."""
        left, top, right, bottom = self._current_render_bounds()
        logical_width = max(1, int(math.ceil(right - left)))
        logical_height = max(1, int(math.ceil(bottom - top)))
        proxy_scale = 0.35
        proxy = Image.new(
            "RGBA",
            (
                max(1, int(math.ceil(logical_width * proxy_scale))),
                max(1, int(math.ceil(logical_height * proxy_scale))),
            ),
            (244, 244, 244, 255),
        )

        copied_tiles = 0
        # These PhotoImages are the exact pixels currently on screen. Copying
        # them avoids reprocessing the original panel arrays just to animate.
        for index, panel_items in self._canvas_items.items():
            tile_items = panel_items.get("tiles", [])
            photos = self._panel_photo_refs.get(index, [])
            for (image_id, _tile_left, _tile_top), photo in zip(tile_items, photos):
                coords = self.canvas.coords(image_id)
                if len(coords) < 2:
                    continue
                tile_x, tile_y = float(coords[0]), float(coords[1])
                tile_right = tile_x + photo.width()
                tile_bottom = tile_y + photo.height()
                if (tile_right <= left or tile_x >= right
                        or tile_bottom <= top or tile_y >= bottom):
                    continue

                tile = ImageTk.getimage(photo).convert("RGBA")
                crop_left = max(0, int(math.floor(left - tile_x)))
                crop_top = max(0, int(math.floor(top - tile_y)))
                crop_right = min(tile.width, int(math.ceil(right - tile_x)))
                crop_bottom = min(tile.height, int(math.ceil(bottom - tile_y)))
                if crop_right <= crop_left or crop_bottom <= crop_top:
                    continue
                tile = tile.crop((crop_left, crop_top, crop_right, crop_bottom))
                target_size = (
                    max(1, int(round(tile.width * proxy_scale))),
                    max(1, int(round(tile.height * proxy_scale))),
                )
                if tile.size != target_size:
                    tile = tile.resize(target_size, Image.Resampling.BILINEAR)
                paste_x = int(round((tile_x + crop_left - left) * proxy_scale))
                paste_y = int(round((tile_y + crop_top - top) * proxy_scale))
                proxy.alpha_composite(tile, (paste_x, paste_y))
                copied_tiles += 1

        # A first render can still be pending when the user immediately zooms.
        # In that rare case, fall back to a source-derived proxy for this gesture.
        if copied_tiles == 0:
            for index, panel in enumerate(self._panel_arrays):
                x, y, panel_right, panel_bottom = self._panel_canvas_bounds(index)
                if (panel_right <= left or x >= right or panel_bottom <= top or y >= bottom):
                    continue
                panel_width, panel_height = self._panel_sizes[index]
                crop_left = max(0, int(math.floor((left - x) / self.zoom)))
                crop_top = max(0, int(math.floor((top - y) / self.zoom)))
                crop_right = min(panel_width, int(math.ceil((right - x) / self.zoom)))
                crop_bottom = min(panel_height, int(math.ceil((bottom - y) / self.zoom)))
                if crop_right <= crop_left or crop_bottom <= crop_top:
                    continue
                tile = self._prepare_visible_crop(
                    panel, (crop_left, crop_top, crop_right, crop_bottom)
                )
                target_size = (
                    max(1, int(round(tile.width * self.zoom * proxy_scale))),
                    max(1, int(round(tile.height * self.zoom * proxy_scale))),
                )
                tile = tile.resize(target_size, Image.Resampling.BILINEAR)
                paste_x = int(round((x + crop_left * self.zoom - left) * proxy_scale))
                paste_y = int(round((y + crop_top * self.zoom - top) * proxy_scale))
                proxy.alpha_composite(tile, (max(0, paste_x), max(0, paste_y)))

        return proxy, (logical_width, logical_height), (left, top)

    def _show_zoom_proxy(self, proxy, logical_size, origin, scale_ratio):
        """Update one persistent proxy PhotoImage instead of replacing it each frame."""
        width = max(1, int(round(logical_size[0] * scale_ratio)))
        height = max(1, int(round(logical_size[1] * scale_ratio)))
        frame = proxy.resize((width, height), Image.Resampling.BILINEAR)

        needs_new_photo = (
            self._zoom_proxy_buffer is None
            or width > self._zoom_proxy_buffer.width
            or height > self._zoom_proxy_buffer.height
        )
        if needs_new_photo:
            old_width = self._zoom_proxy_buffer.width if self._zoom_proxy_buffer else 0
            old_height = self._zoom_proxy_buffer.height if self._zoom_proxy_buffer else 0
            buffer_width = max(width, int(old_width * 1.25))
            buffer_height = max(height, int(old_height * 1.25))
            self._zoom_proxy_buffer = Image.new(
                "RGBA", (buffer_width, buffer_height), (0, 0, 0, 0)
            )
        else:
            self._zoom_proxy_buffer.paste(
                (0, 0, 0, 0),
                box=(0, 0, self._zoom_proxy_buffer.width, self._zoom_proxy_buffer.height),
            )

        # Composite every frame into the same reusable backing store.
        self._zoom_proxy_buffer.alpha_composite(frame)
        if needs_new_photo:
            self._zoom_proxy_photo = ImageTk.PhotoImage(
                self._zoom_proxy_buffer, master=self.canvas
            )
            if self._zoom_proxy_item is not None:
                self.canvas.itemconfigure(
                    self._zoom_proxy_item, image=self._zoom_proxy_photo
                )
        else:
            self._zoom_proxy_photo.paste(self._zoom_proxy_buffer)

        x = float(origin[0]) * scale_ratio
        y = float(origin[1]) * scale_ratio
        if self._zoom_proxy_item is None:
            self._zoom_proxy_item = self.canvas.create_image(
                x, y, anchor="nw", image=self._zoom_proxy_photo,
                tags=("zoom_proxy",),
            )
        else:
            self.canvas.coords(self._zoom_proxy_item, x, y)
            self.canvas.itemconfigure(
                self._zoom_proxy_item, image=self._zoom_proxy_photo
            )
        self.canvas.tag_raise("zoom_proxy")

    def _clear_zoom_proxy(self):
        self.canvas.delete("zoom_proxy")
        self._zoom_proxy_item = None
        self._zoom_proxy_photo = None
        self._zoom_proxy_buffer = None
        self._zoom_proxy_source = None
        self._zoom_proxy_logical_size = None
        self._zoom_proxy_origin = None
        self._zoom_proxy_base_zoom = None
        self._zoom_target_zoom = None
        self._zoom_anchor_screen = None
        self._zoom_anchor_base_canvas = None

    def _finish_zoom_animation(self):
        target = self._zoom_target_zoom
        if target is not None:
            self.zoom = target
        self._zoom_animating = False
        self._zoom_animation_after_id = None
        self._update_scrollregion()
        if self._zoom_anchor_screen is not None and self._zoom_anchor_base_canvas is not None:
            _restore_canvas_zoom_anchor(
                self.canvas,
                self._zoom_anchor_screen,
                self._zoom_anchor_base_canvas,
                self.zoom / max(self._zoom_proxy_base_zoom or self.zoom, 1e-9),
            )
        self._clear_zoom_proxy()
        # Full-resolution tiles are rendered once, after the continuous motion.
        self._render_visible_canvas()

    def _zoom_animation_tick(self, generation):
        if generation != self._zoom_animation_generation or not self._zoom_animating:
            return
        self._zoom_animation_after_id = None
        now = time.monotonic()
        dt = max(0.001, min(0.060, now - self._zoom_last_tick_time))
        self._zoom_last_tick_time = now
        target = self._zoom_target_zoom if self._zoom_target_zoom is not None else self.zoom
        difference = target - self.zoom
        alpha = 1.0 - math.exp(-dt / max(0.001, self._zoom_easing_seconds))
        self.zoom += difference * alpha

        anchor = self._zoom_anchor_screen or (
            max(1, self.canvas.winfo_width()) / 2.0,
            max(1, self.canvas.winfo_height()) / 2.0,
        )
        base_anchor = self._zoom_anchor_base_canvas or (0.0, 0.0)
        base_zoom = max(self._zoom_proxy_base_zoom or self.zoom, 1e-9)
        ratio = self.zoom / base_zoom
        _restore_canvas_zoom_anchor_fast(
            self.canvas, anchor, base_anchor, ratio
        )
        self.zoom_label.configure(text=f"Масштаб: {self.zoom:.2f}×")
        self._show_zoom_proxy(
            self._zoom_proxy_source,
            self._zoom_proxy_logical_size,
            self._zoom_proxy_origin,
            ratio,
        )

        settled = (
            now - self._zoom_last_input_time >= self._zoom_idle_settle_seconds
            and abs(target - self.zoom) <= max(0.0008, target * 0.0005)
        )
        if settled:
            self._finish_zoom_animation()
            return
        try:
            self._zoom_animation_after_id = self.after(
                self._zoom_frame_interval_ms,
                lambda: self._zoom_animation_tick(generation),
            )
        except tk.TclError:
            self._zoom_animation_after_id = None

    def change_zoom(self, factor, anchor=None):
        """Accumulate wheel impulses into one continuous, cursor-anchored animation."""
        if anchor is None:
            anchor = (
                max(1, self.canvas.winfo_width()) / 2.0,
                max(1, self.canvas.winfo_height()) / 2.0,
            )
        anchor_screen, anchor_canvas = _capture_canvas_zoom_anchor(self.canvas, anchor)

        if not self._zoom_animating:
            base_zoom = self.zoom
            target_zoom = min(
                self._max_zoom, max(0.025, base_zoom * float(factor))
            )
            if abs(target_zoom - base_zoom) < 1e-9:
                return
            if self._render_after_id is not None:
                try:
                    self.after_cancel(self._render_after_id)
                except tk.TclError:
                    pass
                self._render_after_id = None

            (
                self._zoom_proxy_source,
                self._zoom_proxy_logical_size,
                self._zoom_proxy_origin,
            ) = self._build_zoom_proxy()
            self._zoom_proxy_base_zoom = base_zoom
            self._zoom_target_zoom = target_zoom
            self.canvas.itemconfigure("rendered", state="hidden")
            self._zoom_animating = True
            self._zoom_animation_generation += 1
            self._zoom_last_tick_time = time.monotonic()
            generation = self._zoom_animation_generation
        else:
            current_target = (
                self._zoom_target_zoom
                if self._zoom_target_zoom is not None else self.zoom
            )
            self._zoom_target_zoom = min(
                self._max_zoom, max(0.025, current_target * float(factor))
            )
            generation = self._zoom_animation_generation

        base_zoom = max(self._zoom_proxy_base_zoom or self.zoom, 1e-9)
        # Re-anchor to the latest wheel cursor, expressed in the snapshot's
        # original coordinate system. The animation itself is not restarted.
        logical_anchor = (
            anchor_canvas[0] / max(self.zoom, 1e-9),
            anchor_canvas[1] / max(self.zoom, 1e-9),
        )
        self._zoom_anchor_screen = anchor_screen
        self._zoom_anchor_base_canvas = (
            logical_anchor[0] * base_zoom,
            logical_anchor[1] * base_zoom,
        )
        self._zoom_last_input_time = time.monotonic()
        self._expand_scrollregion_for_zoom(self._zoom_target_zoom)

        if self._zoom_animation_after_id is None:
            try:
                self._zoom_animation_after_id = self.after(
                    self._zoom_frame_interval_ms,
                    lambda: self._zoom_animation_tick(generation),
                )
            except tk.TclError:
                self._zoom_animation_after_id = None

    def _on_mouse_wheel(self, event):
        """Zoom in/out while keeping the image point below the cursor fixed."""
        delta = int(getattr(event, "delta", 0) or 0)
        if delta:
            anchor = (
                getattr(event, "x", max(1, self.canvas.winfo_width()) / 2.0),
                getattr(event, "y", max(1, self.canvas.winfo_height()) / 2.0),
            )
            self.change_zoom(
                1.15 if delta > 0 else (1.0 / 1.15),
                anchor=anchor,
            )
        return "break"

    def _on_mouse_wheel_step(self, event, direction):
        anchor = None
        if event is not None:
            anchor = (
                getattr(event, "x", max(1, self.canvas.winfo_width()) / 2.0),
                getattr(event, "y", max(1, self.canvas.winfo_height()) / 2.0),
            )
        self.change_zoom(
            1.15 if direction > 0 else (1.0 / 1.15),
            anchor=anchor,
        )
        return "break"

    def _toggle_fullscreen(self, _event=None):
        self._fullscreen = not self._fullscreen
        try:
            self.attributes("-fullscreen", self._fullscreen)
        except tk.TclError:
            # Fallback for window managers without Tk fullscreen support.
            try:
                self.state("zoomed" if self._fullscreen else "normal")
            except tk.TclError:
                self._fullscreen = False
        self.fullscreen_button.configure(
            text="Оконный режим" if self._fullscreen else "На весь экран"
        )
        return "break"

    def _on_escape(self, _event=None):
        if self._fullscreen:
            self._fullscreen = False
            try:
                self.attributes("-fullscreen", False)
            except tk.TclError:
                try:
                    self.state("normal")
                except tk.TclError:
                    pass
            self.fullscreen_button.configure(text="На весь экран")
            return "break"
        self.close()
        return "break"

    def _on_left_shift_press(self, _event=None):
        self._left_shift_pressed = True

    def _on_left_shift_release(self, _event=None):
        self._left_shift_pressed = False

    def _on_arrow_key(self, event):
        """Move the selected sheet 10 px, or 1 px while Shift is held."""
        shift_mask = int(getattr(event, "state", 0)) & 0x0001
        step = 1 if (self._left_shift_pressed or shift_mask) else 10
        directions = {
            "Left": (0, -step),
            "Right": (0, step),
            "Up": (1, step),
            "Down": (1, -step),
        }
        movement = directions.get(getattr(event, "keysym", ""))
        if movement is None:
            return None
        self._nudge(*movement)
        return "break"

    def _move_items(
        self, index, update_scrollregion=True,
        refresh_image=False, check_coverage=False,
    ):
        """Move existing Canvas objects immediately; do not rebuild their bitmaps."""
        x, y = self._display_xy(index)
        items = self._canvas_items.get(index)
        if items is not None:
            for image_id, tile_left, tile_top in items["tiles"]:
                self.canvas.coords(
                    image_id,
                    x + tile_left * self.zoom,
                    y + tile_top * self.zoom,
                )
            _left, _top, right, bottom = self._panel_canvas_bounds(index)
            self.canvas.coords(items["frame"], x, y, right, bottom)
            if items["label"] is not None:
                self.canvas.coords(items["label"], x + 7, y + 6)
        if update_scrollregion:
            self._update_scrollregion()
        if refresh_image or (
            check_coverage and self._panel_needs_refresh(index)
        ):
            self._rerender_panel(index)

    def _highlight_selection(self):
        for index, items in self._canvas_items.items():
            color = "#1769d2" if index == self.selected_index else "#777777"
            self.canvas.itemconfigure(
                items["frame"], outline=color,
                width=3 if index == self.selected_index else 1,
            )
            if items["label"] is not None:
                self.canvas.itemconfigure(items["label"], fill=color)

    def _select_index(self, index):
        if not 0 <= index < len(self.positions):
            return
        self.selected_index = index
        self._syncing_controls = True
        try:
            self.sheet_combo.current(index)
            self.dx_var.set(str(self.deltas[index][0]))
            self.dy_var.set(str(self.deltas[index][1]))
        finally:
            self._syncing_controls = False
        self._highlight_selection()

    def _sheet_changed(self, _event=None):
        self._select_index(self.sheet_combo.current())

    def _apply_controls(self, _event=None):
        if self._syncing_controls:
            return
        try:
            dx = int(self.dx_var.get())
            dy = int(self.dy_var.get())
        except (TypeError, ValueError):
            return
        self.deltas[self.selected_index] = [dx, dy]
        self._move_items(self.selected_index, check_coverage=True)

    def _nudge(self, axis, amount):
        self.deltas[self.selected_index][axis] += int(amount)
        self._syncing_controls = True
        try:
            self.dx_var.set(str(self.deltas[self.selected_index][0]))
            self.dy_var.set(str(self.deltas[self.selected_index][1]))
        finally:
            self._syncing_controls = False
        self._move_items(self.selected_index, check_coverage=True)

    def _reset_selected(self):
        self.deltas[self.selected_index] = [0, 0]
        self._refresh_controls()

    def _reset_all(self):
        self.deltas = [[0, 0] for _ in self.deltas]
        self._refresh_controls(update_canvas=False)
        for index in list(self._canvas_items):
            self._move_items(index, update_scrollregion=False)
        self._update_scrollregion()
        self._schedule_render(0)

    def _refresh_controls(self, update_canvas=True):
        self._syncing_controls = True
        try:
            self.dx_var.set(str(self.deltas[self.selected_index][0]))
            self.dy_var.set(str(self.deltas[self.selected_index][1]))
        finally:
            self._syncing_controls = False
        if update_canvas:
            self._move_items(self.selected_index, check_coverage=True)

    def _drag_start(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        overlapping = self.canvas.find_overlapping(x, y, x, y)
        if not overlapping:
            return
        sheet_tag = None
        for item_id in reversed(overlapping):
            tags = self.canvas.gettags(item_id)
            sheet_tag = next((tag for tag in tags if tag.startswith("sheet_")), None)
            if sheet_tag is not None:
                break
        if sheet_tag is None:
            return
        index = int(sheet_tag.split("_", 1)[1])
        self._select_index(index)
        self._drag_state = (
            index, x, y, self.deltas[index][0], self.deltas[index][1],
        )

    def _drag_motion(self, event):
        if self._drag_state is None:
            return
        index, start_x, start_y, start_dx, start_dy = self._drag_state
        current_x = self.canvas.canvasx(event.x)
        current_y = self.canvas.canvasy(event.y)
        display_scale = max(self.zoom * self.preview_scale, 1e-6)
        dx = start_dx + int(round((current_x - start_x) / display_scale))
        # Dragging upward increases ΔY; dragging downward decreases it.
        dy = start_dy - int(round((current_y - start_y) / display_scale))
        self.deltas[index] = [dx, dy]
        self._syncing_controls = True
        try:
            self.dx_var.set(str(dx))
            self.dy_var.set(str(dy))
        finally:
            self._syncing_controls = False
        # Reposition the already-rendered image and frame on this event.
        # No timer and no image resize/conversion occurs during dragging.
        self._move_items(index, update_scrollregion=False)

    def _drag_end(self, _event):
        if self._drag_state is not None:
            index = self._drag_state[0]
            self._drag_state = None
            self._update_scrollregion()
            # Refresh only the moved panel after the drag; its tile images are
            # usually already in the LRU cache.
            self._rerender_panel(index)

    def accept(self):
        final_positions = [
            (base[0] + delta[0], base[1] - delta[1])
            for base, delta in zip(self.positions, self.deltas)
        ]
        try:
            self.on_accept(final_positions)
        except Exception as exc:
            messagebox.showerror("Не удалось начать сборку", str(exc), parent=self)
            return
        self.close()

    def close(self):
        if self._render_after_id is not None:
            try:
                self.after_cancel(self._render_after_id)
            except tk.TclError:
                pass
        self._render_after_id = None
        if self._initial_fit_after_id is not None:
            try:
                self.after_cancel(self._initial_fit_after_id)
            except tk.TclError:
                pass
        self._initial_fit_after_id = None
        if self._zoom_animation_after_id is not None:
            try:
                self.after_cancel(self._zoom_animation_after_id)
            except tk.TclError:
                pass
        self._zoom_animation_after_id = None
        self._zoom_animation_generation += 1
        self._zoom_animating = False
        self._clear_zoom_proxy()
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()
        self._tile_photo_cache.clear()
        self._tile_photo_cache_bytes = 0
        self._panel_photo_refs.clear()
        self._photos.clear()


class PDFMapStitcherApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("920x760")
        self.minsize(820, 650)

        self.pdf_path = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.start_page = tk.StringVar(value="1")
        self.end_page = tk.StringVar(value="1")
        self.dpi = tk.StringVar(value="200")
        self.sheet_numbers = tk.StringVar(value="1,2")
        self.remove_minimap = tk.BooleanVar(value=False)
        self.remove_seam_lines = tk.BooleanVar(value=False)
        self.page_count = 0
        self.calibration_rect = None
        self.calibration_pdf = None
        self.calibration_start = None
        self.manual_cells = None
        self.minimap_method = None
        self.page_minimap_rects = None
        self.manual_cells_pdf = None
        self.manual_cells_start = None
        self.event_queue = queue.Queue()
        self.auto_event_queue = queue.Queue()
        self.auto_after_id = None
        self.auto_signature = None
        self.pending_auto_signature = None
        self.auto_running = False
        self.manual_section_visible = False
        self.assisted_minimap_rect = None
        self.last_output = None
        self.pending_build_options = None

        self._build_ui()
        self.start_page.trace_add("write", self._on_range_changed)
        self.end_page.trace_add("write", self._on_range_changed)
        self.dpi.trace_add("write", self._on_range_changed)
        self._on_range_changed()

    def _on_range_changed(self, *_args):
        """Refresh dependent values and invalidate calibration; never auto-run here."""
        if self.page_count <= 0 or not self.pdf_path.get():
            return

        valid = False
        try:
            start = int(self.start_page.get())
            end = int(self.end_page.get())
            dpi = int(self.dpi.get())
            valid = (1 <= start <= end <= self.page_count and 72 <= dpi <= 600)
        except (TypeError, ValueError):
            start = end = dpi = None

        if valid:
            self.sheet_numbers.set(",".join(map(str, scheme_sheet_numbers(start, end))))
            signature = (self.pdf_path.get(), start, end, dpi)
            if signature == self.auto_signature:
                return
        else:
            signature = None

        # A changed range or DPI invalidates all page-coordinate calibration.
        # Detection is intentionally explicit: the operator must first choose
        # the final page range and then press the recognition button.
        self.auto_signature = None
        self.calibration_rect = None
        self.calibration_pdf = None
        self.calibration_start = None
        self.manual_cells = None
        self.minimap_method = None
        self.page_minimap_rects = None
        self.manual_cells_pdf = None
        self.manual_cells_start = None
        self.assisted_minimap_rect = None
        self.assist_button.pack_forget()
        self.calibration_label.configure(text="Мини-схема не выбрана", foreground="#9a4b00")
        self.cells_label.configure(text="Номера листов не размечены", foreground="#9a4b00")
        self.build_button.configure(state="disabled")
        self.manual_frame.pack_forget()
        self.manual_section_visible = False
        self.manual_toggle_button.pack_forget()
        self.assist_button.pack_forget()
        self.assist_button.configure(state="disabled")

        if self.auto_running:
            # The running worker is allowed to finish, but its stale result will
            # be discarded by _poll_auto_queue because its signature changed.
            self.auto_status_label.configure(
                text="Параметры изменены. После завершения текущей операции нажмите «Распознать мини-схему» ещё раз.",
                foreground="#805500",
            )
        elif valid:
            self.auto_status_label.configure(
                text=(f"Выбран диапазон страниц {start}–{end} из {self.page_count}. "
                      "Проверьте диапазон и нажмите «Распознать мини-схему»."),
                foreground="#555555",
            )
        else:
            self.auto_status_label.configure(
                text=f"Укажите корректный диапазон страниц от 1 до {self.page_count} и DPI от 72 до 600.",
                foreground="#9a4b00",
            )

        self.auto_button.configure(
            state="normal" if valid and self.page_count >= 1 and not self.auto_running else "disabled",
            text="Распознать мини-схему",
        )
        if hasattr(self, "auto_after_id") and self.auto_after_id is not None:
            try:
                self.after_cancel(self.auto_after_id)
            except Exception:
                pass
            self.auto_after_id = None

    def _build_ui(self):
        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)

        ttk.Label(root, text=APP_TITLE, font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            root,
            text=("Выберите PDF и диапазон страниц. Сначала приложение распознает мини-схему автоматически; "
                  "при неудаче предложит выделить ее область на первой странице и повторит распознавание. "
                  "Полная ручная разметка листов потребуется только при второй неудаче."),
            wraplength=870, foreground="#444444",
        ).pack(anchor="w", pady=(4, 12))

        file_frame = ttk.LabelFrame(root, text="1. Исходный PDF", padding=10)
        file_frame.pack(fill="x", pady=(0, 8))
        ttk.Entry(file_frame, textvariable=self.pdf_path).pack(side="left", fill="x", expand=True)
        ttk.Button(file_frame, text="Обзор...", command=self.choose_pdf).pack(side="left", padx=(8, 0))
        self.page_info = ttk.Label(file_frame, text="PDF не выбран")
        self.page_info.pack(anchor="w", pady=(6, 0))

        params = ttk.LabelFrame(root, text="2. Параметры обработки", padding=10)
        params.pack(fill="x", pady=(0, 8))
        row = ttk.Frame(params)
        row.pack(fill="x")
        ttk.Label(row, text="Страницы с:").pack(side="left")
        ttk.Entry(row, textvariable=self.start_page, width=7).pack(side="left", padx=(6, 14))
        ttk.Label(row, text="по:").pack(side="left")
        ttk.Entry(row, textvariable=self.end_page, width=7).pack(side="left", padx=(6, 14))
        ttk.Label(row, text="DPI:").pack(side="left")
        ttk.Entry(row, textvariable=self.dpi, width=7).pack(side="left", padx=(6, 0))
        ttk.Checkbutton(
            params,
            text="Удалять мини-схему из итогового изображения",
            variable=self.remove_minimap,
        ).pack(anchor="w", pady=(7, 0))
        ttk.Checkbutton(
            params,
            text="Удалять линии стыковки",
            variable=self.remove_seam_lines,
        ).pack(anchor="w", pady=(4, 0))
        auto_frame = ttk.LabelFrame(root, text="3. Распознавание мини-схемы", padding=10)
        self.auto_frame = auto_frame
        auto_frame.pack(fill="x", pady=(0, 8))
        # Keep the primary status/button pair and secondary action button in
        # separate full-width rows. Mixing left/right/top pack sides in the
        # same parent can leave the lower row with only the remaining cavity.
        self.auto_main_row = ttk.Frame(auto_frame)
        self.auto_main_row.pack(side="top", fill="x")
        self.auto_status_label = ttk.Label(
            self.auto_main_row,
            text="Сначала выберите PDF и диапазон страниц, затем запустите распознавание кнопкой.",
            foreground="#555555", wraplength=650
        )
        self.auto_status_label.pack(side="left", fill="x", expand=True)
        self.auto_button = ttk.Button(
            self.auto_main_row, text="Распознать мини-схему", command=self._start_auto_detection, state="disabled"
        )
        self.auto_button.pack(side="right", padx=(10, 0))
        # Secondary actions live on their own full-width row. Keeping the
        # long assistance label out of the status row prevents clipping on
        # narrow windows and high-DPI Windows displays.
        self.auto_actions_row = ttk.Frame(auto_frame)
        self.auto_actions_row.pack(side="top", fill="x", pady=(6, 0))
        self.assist_button = ttk.Button(
            self.auto_actions_row,
            text="Выделить мини-схему",
            command=self._select_minimap_for_assisted_auto,
            state="disabled",
        )
        self.manual_toggle_button = ttk.Button(
            self.auto_actions_row, text="Отменить",
            command=self.toggle_manual_section, state="normal"
        )
        # The intermediate ROI-assistance button is shown only when the
        # location-independent automatic search cannot identify the mini-map.
        # Full manual sheet marking remains the final fallback.


        self.manual_frame = ttk.LabelFrame(
            root, text="Ручная настройка мини-схемы", padding=10
        )
        cal_row = ttk.Frame(self.manual_frame)
        cal_row.pack(fill="x")
        ttk.Button(
            cal_row, text="Выбрать мини-схему...", command=self.select_minimap
        ).pack(side="left")
        self.calibration_label = ttk.Label(cal_row, text="Мини-схема не выбрана", foreground="#9a4b00")
        self.calibration_label.pack(side="left", padx=10)
        ttk.Label(
            self.manual_frame,
            text="Выделите мини-схему на первой странице выбранного диапазона. Затем обведите прямоугольники листов на увеличенном изображении и укажите номера внутри ячеек.",
            foreground="#555555", wraplength=820,
        ).pack(anchor="w", pady=(6, 8))
        cells_row = ttk.Frame(self.manual_frame)
        cells_row.pack(fill="x")
        ttk.Button(
            cells_row, text="Разметить прямоугольники листов с увеличением...", command=self.select_sheet_boxes
        ).pack(side="left")
        self.cells_label = ttk.Label(cells_row, text="Номера листов не размечены", foreground="#9a4b00")
        self.cells_label.pack(side="left", padx=10)

        output_frame = ttk.LabelFrame(root, text="4. Результат", padding=10)
        self.output_frame = output_frame
        output_frame.pack(fill="x", pady=(0, 8))
        out_row = ttk.Frame(output_frame)
        out_row.pack(fill="x")
        ttk.Entry(out_row, textvariable=self.output_dir).pack(side="left", fill="x", expand=True)
        ttk.Button(out_row, text="Папка...", command=self.choose_output_dir).pack(side="left", padx=(8, 0))
        ttk.Label(
            output_frame,
            text="Будут созданы итоговый PNG, диагностическое изображение размещения и JSON-отчёт.",
            foreground="#555555"
        ).pack(anchor="w", pady=(6, 0))

        action_row = ttk.Frame(root)
        action_row.pack(fill="x", pady=(4, 8))
        self.build_button = ttk.Button(action_row, text="Предварительный просмотр", command=self.start_build, state="disabled")
        self.build_button.pack(side="left")
        self.open_button = ttk.Button(action_row, text="Открыть итоговое изображение", command=self.open_output, state="disabled")
        self.open_button.pack(side="left", padx=(8, 0))
        self.progress = ttk.Progressbar(action_row, mode="indeterminate")
        self.progress.pack(side="right", fill="x", expand=True, padx=(20, 0))

        log_frame = ttk.LabelFrame(root, text="Журнал обработки", padding=8)
        log_frame.pack(fill="both", expand=True)
        self.log = ScrolledText(log_frame, height=12, wrap="word", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)
        self.log.configure(state="disabled")
        self._append_log("Готово к работе. Выберите PDF.")

    def _append_log(self, message):
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def choose_pdf(self):
        path = filedialog.askopenfilename(
            title="Выберите PDF", filetypes=[("PDF-файлы", "*.pdf"), ("Все файлы", "*.*")]
        )
        if not path:
            return
        try:
            doc = fitz.open(path)
            count = len(doc)
            doc.close()
        except Exception as exc:
            messagebox.showerror("Ошибка PDF", f"Не удалось открыть PDF:\n{exc}")
            return

        self.pdf_path.set(path)
        self.output_dir.set(str(Path(path).parent))
        self.page_count = count
        self.auto_signature = None
        self.start_page.set("1")
        self.end_page.set(str(count))
        self.sheet_numbers.set(",".join(map(str, scheme_sheet_numbers(1, count))))
        self.page_info.configure(text=f"Страниц в документе: {count}")
        self.calibration_rect = None
        self.calibration_pdf = None
        self.calibration_start = None
        self.manual_cells = None
        self.minimap_method = None
        self.page_minimap_rects = None
        self.manual_cells_pdf = None
        self.manual_cells_start = None
        self.assisted_minimap_rect = None
        self.assist_button.pack_forget()
        self.calibration_label.configure(text="Мини-схема не выбрана", foreground="#9a4b00")
        self.cells_label.configure(text="Номера листов не размечены", foreground="#9a4b00")
        self.manual_frame.pack_forget()
        self.manual_section_visible = False
        self.manual_toggle_button.pack_forget()
        self.last_output = None
        self.open_button.configure(state="disabled")
        self._append_log(f"Выбран PDF: {path} ({count} стр.)")
        self._on_range_changed()
        if count == 1:
            self.auto_status_label.configure(
                text="Одностраничный PDF: можно проверить специальную мини-схему на 26 листов. Для полной сборки многолистовой схемы нужен исходный документ со всеми фрагментами.",
                foreground="#805500",
            )

    def _select_minimap_for_assisted_auto(self):
        """Let the user identify only the mini-map area before retrying automatic mapping."""
        try:
            start, _end, dpi = self._get_range()
            doc = fitz.open(self.pdf_path.get())
            try:
                image = load_page_image(doc[start - 1], dpi=dpi)
            finally:
                doc.close()
        except Exception as exc:
            messagebox.showerror("Невозможно открыть страницу", str(exc), parent=self)
            return

        def on_save(rect):
            self.assisted_minimap_rect = tuple(map(int, rect))
            self._append_log(
                "Указана область мини-схемы для повторного автоматического распознавания: "
                f"x={rect[0]}, y={rect[1]}, w={rect[2]}, h={rect[3]}."
            )
            self._start_auto_detection(manual_minimap_rect=self.assisted_minimap_rect)

        RegionSelector(
            self, image, start, on_save,
            window_title=f"Область мини-схемы — страница {start}",
            primary_instruction=(
                "Выделите прямоугольником ВСЮ мини-схему на первой странице выбранного диапазона. "
                "Не выделяйте основную карту и не обводите отдельные ячейки."
            ),
            secondary_instruction=(
                "После выделения программа сама найдёт ячейки, их расположение и активный лист на каждой странице."
            ),
        )

    def _start_auto_detection(self, manual_minimap_rect=None):
        """Run either full automatic detection or the user-guided ROI retry."""
        if not self.pdf_path.get():
            return
        if self.page_count < 1:
            self.auto_status_label.configure(
                text="В PDF нет страниц для распознавания.",
                foreground="#9a4b00",
            )
            self.build_button.configure(state="disabled")
            return
        try:
            start, end, dpi = self._get_range()
        except Exception:
            return
        signature = (self.pdf_path.get(), start, end, dpi)
        if signature == self.auto_signature or self.auto_running:
            return

        manual_roi = (
            tuple(map(int, manual_minimap_rect))
            if manual_minimap_rect is not None else None
        )
        self.auto_running = True
        self.auto_button.configure(state="disabled", text="Распознавание...")
        self.assist_button.configure(state="disabled")
        self.build_button.configure(state="disabled")
        self.manual_frame.pack_forget()
        self.manual_section_visible = False
        self.manual_toggle_button.pack_forget()
        self.auto_status_label.configure(
            text=(
                "Идёт повторное распознавание по указанной области мини-схемы..."
                if manual_roi is not None else
                "Идёт автоматический поиск мини-схемы и сопоставление страниц с ячейками..."
            ),
            foreground="#805500"
        )
        self.manual_toggle_button.configure(state="disabled")
        self.progress.start(12)
        if manual_roi is None:
            self._append_log(f"Автораспознавание: страницы {start}–{end}, DPI {dpi}...")
        else:
            self._append_log(
                f"Повторное распознавание по выделенной области: страницы {start}–{end}, DPI {dpi}..."
            )

        pdf_path = self.pdf_path.get()
        def worker():
            try:
                result = auto_detect_minimap_mapping(
                    pdf_path, start, end, dpi=dpi,
                    log=lambda msg: self.auto_event_queue.put(("log", msg)),
                    manual_minimap_rect=manual_roi,
                )
                self.auto_event_queue.put(("success", (signature, result, manual_roi)))
            except Exception as exc:
                self.auto_event_queue.put(("failure", (signature, str(exc), manual_roi)))

        threading.Thread(target=worker, daemon=True).start()
        self.after(120, self._poll_auto_queue)

    def _poll_auto_queue(self):
        try:
            while True:
                kind, payload = self.auto_event_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "success":
                    signature, result, manual_roi = payload
                    self.auto_running = False
                    try:
                        current_range = self._get_range()
                        current_signature = (self.pdf_path.get(), *current_range)
                    except Exception:
                        current_signature = None
                    if current_signature != signature:
                        self.pending_auto_signature = None
                        self.auto_signature = None
                        self.progress.stop()
                        self.auto_button.configure(
                            state="normal" if current_signature is not None and self.page_count >= 1 else "disabled",
                            text="Распознать мини-схему",
                        )
                        self.auto_status_label.configure(
                            text="Результат распознавания отброшен: диапазон или DPI изменились. Нажмите кнопку для нового запуска.",
                            foreground="#805500",
                        )
                        continue
                    self.auto_signature = signature
                    self.progress.stop()
                    self.auto_button.configure(
                        state="disabled",
                        text="Распознано по области" if manual_roi is not None else "Распознано автоматически",
                    )
                    self.assist_button.pack_forget()
                    self.assisted_minimap_rect = None
                    self.calibration_rect = tuple(result["mini_rect"])
                    self.calibration_pdf = self.pdf_path.get()
                    self.calibration_start = signature[1]
                    self.manual_cells = list(result["sheet_cells"])
                    self.minimap_method = result.get("method")
                    self.page_minimap_rects = result.get("page_minimap_rects")
                    self.manual_cells_pdf = self.pdf_path.get()
                    self.manual_cells_start = signature[1]
                    self.sheet_numbers.set(",".join(map(str, result["page_sheet_numbers"])))
                    self.calibration_label.configure(text="Мини-схема распознана автоматически", foreground="#176b2c")
                    if result.get("method") == "red_outline_staggered_grid":
                        self.cells_label.configure(
                            text=f"Ячеек на мини-схеме: {len(self.manual_cells)}",
                            foreground="#176b2c",
                        )
                    else:
                        self.cells_label.configure(
                            text=f"Автоматически определено листов: {len(self.manual_cells)}",
                            foreground="#176b2c",
                        )
                    if result.get("manual_roi_assisted"):
                        status_text = (
                            f"По выделенной области автоматически распознаны все {len(result['page_sheet_numbers'])} страниц "
                            f"и {result['minimap_cell_count']} ячеек мини-схемы. "
                            f"Минимальное совпадение шаблона: {result['confidence']['minimum_template_match']:.2f}; "
                            f"активная ячейка определена методом «{result.get('method')}»."
                        )
                    elif result.get("method") == "red_outline_staggered_grid":
                        status_text = (
                            f"Автоматически распознаны мини-схема и страницы диапазона "
                            f"({len(result['page_sheet_numbers'])}); найдены 13 ячеек, сетка совпала на "
                            f"{result['confidence']['grid_matched_cells']}/12; "
                            f"красная рамка определена на {result['confidence']['red_frames_detected']} страницах."
                        )
                    elif result.get("method") == "red_marked_rectangular_grid":
                        status_text = (
                            f"Автоматически распознана мини-схема: "
                            f"{result['minimap_cell_count']} ячеек, "
                            f"{result['confidence']['grid_row_count']} строк; "
                            f"красная отметка текущего листа обнаружена на "
                            f"{len(result['page_sheet_numbers'])} страницах. "
                            f"Позиции отметок в построчном списке ячеек: "
                            f"{[index + 1 for index in result['active_cell_indices']]}."
                        )
                    elif result.get("method") == "dark_hatched_staggered_grid":
                        status_text = (
                            f"Автоматически распознана мини-схема: "
                            f"{result['minimap_cell_count']} ячеек в "
                            f"{result['confidence']['grid_row_count']} строках; "
                            f"тёмная штриховка текущего листа уверенно определена "
                            f"на {len(result['page_sheet_numbers'])} страницах. "
                            f"Минимальная оценка отличия активной ячейки: "
                            f"{result['confidence']['minimum_active_cell_score']:.2f}; "
                            f"минимальный контраст со следующей ячейкой: "
                            f"{result['confidence']['minimum_active_cell_ratio']:.2f}×."
                        )
                    else:
                        status_text = (
                            f"Автоматически распознаны страницы диапазона "
                            f"({len(result['page_sheet_numbers'])}); на мини-схеме обнаружено ячеек: "
                            f"{result.get('minimap_cell_count', len(self.manual_cells))}.\n"
                            f"Минимальная уверенность: шаблон {result['confidence']['minimum_template_match']:.2f}, "
                            f"ячейка {result['confidence']['minimum_active_cell_score']:.2f}."
                        )
                    self.auto_status_label.configure(text=status_text, foreground="#176b2c")
                    self.manual_toggle_button.pack_forget()
                    self.build_button.configure(state="normal")
                    self._append_log("Автоматическое распознавание завершено успешно.")
                    self._append_log(f"Номера листов по страницам диапазона: {result['page_sheet_numbers']}")
                elif kind == "failure":
                    signature, error, manual_roi = payload
                    self.auto_running = False
                    try:
                        current_range = self._get_range()
                        current_signature = (self.pdf_path.get(), *current_range)
                    except Exception:
                        current_signature = None
                    if current_signature != signature:
                        self.pending_auto_signature = None
                        self.auto_signature = None
                        self.progress.stop()
                        self.auto_button.configure(
                            state="normal" if current_signature is not None and self.page_count >= 1 else "disabled",
                            text="Распознать мини-схему",
                        )
                        self.auto_status_label.configure(
                            text="Результат распознавания отброшен: диапазон или DPI изменились. Нажмите кнопку для нового запуска.",
                            foreground="#805500",
                        )
                        continue
                    self.auto_signature = None
                    self.minimap_method = None
                    self.page_minimap_rects = None
                    self.progress.stop()
                    self.auto_button.configure(state="normal", text="Повторить поиск автоматически")
                    self.build_button.configure(state="disabled")
                    if manual_roi is None:
                        # Stage 2: the user marks only the minimap ROI. Cell
                        # boundaries and page-to-cell assignments are still automatic.
                        self.manual_frame.pack_forget()
                        self.manual_section_visible = False
                        self.manual_toggle_button.pack_forget()
                        self.assist_button.configure(state="normal")
                        self.assist_button.pack(side="left", padx=(0, 8))
                        self.auto_status_label.configure(
                            text=(
                                "Автоматический поиск не нашёл мини-схему. "
                                "Выделите её целиком на первой странице — программа повторно "
                                "определит ячейки, номера и их положение автоматически."
                            ),
                            foreground="#9a4b00",
                        )
                    else:
                        # Stage 3: assisted mapping failed; retain the selected
                        # ROI so the operator only needs to mark individual sheets.
                        self.assisted_minimap_rect = tuple(manual_roi)
                        self.calibration_rect = tuple(manual_roi)
                        self.calibration_pdf = self.pdf_path.get()
                        self.calibration_start = signature[1]
                        self.calibration_label.configure(
                            text=f"Область мини-схемы выбрана: {manual_roi[2]} × {manual_roi[3]} px",
                            foreground="#176b2c",
                        )
                        self.assist_button.pack_forget()
                        self.manual_frame.pack(fill="x", pady=(0, 8), before=self.output_frame)
                        self.manual_section_visible = True
                        self.manual_toggle_button.configure(state="normal", text="Отменить")
                        self.manual_toggle_button.pack(side="right", padx=(0, 0))
                        self.auto_status_label.configure(
                            text=(
                                "Не удалось автоматически определить ячейки или активные листы даже в выделенной области. "
                                "Область мини-схемы сохранена; теперь разметьте листы вручную и укажите их номера."
                            ),
                            foreground="#9a4b00",
                        )
                    self._append_log("Автораспознавание не удалось: " + error)
        except queue.Empty:
            pass
        if self.auto_running:
            self.after(120, self._poll_auto_queue)

    def toggle_manual_section(self):
        if self.manual_section_visible:
            self.manual_frame.pack_forget()
            self.manual_section_visible = False
            self.manual_toggle_button.configure(text="Изменить вручную...")
        else:
            self.manual_frame.pack(fill="x", pady=(0, 8), before=self.output_frame)
            self.manual_section_visible = True
            self.manual_toggle_button.configure(text="Отменить")

    def choose_output_dir(self):
        initial = self.output_dir.get() or (str(Path(self.pdf_path.get()).parent) if self.pdf_path.get() else str(Path.home()))
        path = filedialog.askdirectory(title="Папка для результата", initialdir=initial)
        if path:
            self.output_dir.set(path)

    def _get_range(self):
        if not self.pdf_path.get():
            raise ValueError("Сначала выберите PDF.")
        try:
            start = int(self.start_page.get())
            end = int(self.end_page.get())
            dpi = int(self.dpi.get())
        except ValueError:
            raise ValueError("Номера страниц и DPI должны быть целыми числами.")
        if start < 1 or end < start or end > self.page_count:
            raise ValueError(f"Укажите диапазон от 1 до {self.page_count}.")
        if not 72 <= dpi <= 600:
            raise ValueError("DPI должен находиться в диапазоне 72–600.")
        return start, end, dpi

    def select_minimap(self):
        try:
            start, _, dpi = self._get_range()
            doc = fitz.open(self.pdf_path.get())
            image = load_page_image(doc[start - 1], dpi=dpi)
            doc.close()
        except Exception as exc:
            messagebox.showerror("Невозможно открыть страницу", str(exc))
            return

        def save_rect(rect):
            self.assisted_minimap_rect = None
            self.calibration_rect = rect
            self.calibration_pdf = self.pdf_path.get()
            self.calibration_start = start
            self.calibration_label.configure(text=f"Выбрана область {rect[2]} × {rect[3]} px", foreground="#176b2c")
            self.manual_cells = None
            self.minimap_method = None
            self.page_minimap_rects = None
            self.manual_cells_pdf = None
            self.manual_cells_start = None
            self.cells_label.configure(text="Номера листов не размечены", foreground="#9a4b00")
            self.build_button.configure(state="disabled")
            self.auto_status_label.configure(text="Мини-схема выбрана вручную. Теперь разметьте прямоугольники листов.", foreground="#805500")
            self._append_log(f"Область мини-схемы выбрана на странице {start}: x={rect[0]}, y={rect[1]}, w={rect[2]}, h={rect[3]}")

        RegionSelector(self, image, start, save_rect)

    def select_sheet_boxes(self):
        try:
            start, end, dpi = self._get_range()
            if self.calibration_rect is None or self.calibration_pdf != self.pdf_path.get() or self.calibration_start != start:
                raise ValueError("Сначала выделите мини-схему на первой странице диапазона.")
            doc = fitz.open(self.pdf_path.get())
            image = load_page_image(doc[start - 1], dpi=dpi)
            doc.close()
            x, y, w, h = self.calibration_rect
            crop = image[y:y + h, x:x + w].copy()
        except Exception as exc:
            messagebox.showerror("Невозможно открыть мини-схему", str(exc))
            return

        def save_cells(items):
            self.manual_cells = items
            self.minimap_method = None
            self.page_minimap_rects = None
            self.manual_cells_pdf = self.pdf_path.get()
            self.manual_cells_start = start
            ids = sorted(item[4] for item in items)
            self.cells_label.configure(text="Размечены листы: " + ", ".join(map(str, ids)), foreground="#176b2c")
            expected = end - start + 1
            if (self.calibration_rect is not None and len(items) == expected
                    and set(ids) == set(range(1, expected + 1))):
                self.build_button.configure(state="normal")
                self.auto_status_label.configure(text=f"Ручная разметка завершена: {expected} листов. Можно запускать сборку.", foreground="#176b2c")
            else:
                self.build_button.configure(state="disabled")
            self._append_log(f"Размечены прямоугольники листов с номерами: {ids}")

        MultiRectSelector(self, crop, start, save_cells, max_sheet_number=end - start + 1)

    def start_build(self):
        """Calculate the automatic layout and open the interactive review window."""
        try:
            start, end, dpi = self._get_range()
            if not self.output_dir.get():
                raise ValueError("Укажите папку для результата.")
            if self.auto_running:
                raise ValueError("Дождитесь завершения автоматического распознавания мини-схемы.")
            if self.calibration_rect is None or self.calibration_pdf != self.pdf_path.get() or self.calibration_start != start:
                raise ValueError("Не определена мини-схема. Выполните автоматическое распознавание или выберите мини-схему вручную.")
            if self.manual_cells is None or self.manual_cells_pdf != self.pdf_path.get() or self.manual_cells_start != start:
                raise ValueError("Не определены прямоугольники листов. Выполните автоматическое распознавание или разметьте ячейки вручную.")
            sheet_numbers = scheme_sheet_numbers(start, end)
            if len(self.manual_cells) < len(sheet_numbers):
                raise ValueError(
                    f"Распознано ячеек: {len(self.manual_cells)}, а страниц в диапазоне: {len(sheet_numbers)}. "
                    "На мини-схеме должно быть не меньше ячеек, чем страниц в выбранном диапазоне."
                )
        except Exception as exc:
            messagebox.showwarning("Не хватает параметров", str(exc))
            return

        self.build_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.progress.start(12)
        self._append_log("=" * 60)
        self._append_log("Рассчитывается предварительная раскладка. Итоговое изображение пока не создаётся.")

        self.pending_build_options = {
            "pdf_path": self.pdf_path.get(),
            "start_page": start,
            "end_page": end,
            "mini_rect": tuple(self.calibration_rect),
            "output_dir": self.output_dir.get(),
            "dpi": dpi,
            "remove_minimap": bool(self.remove_minimap.get()),
            "remove_seam_lines": bool(self.remove_seam_lines.get()),
            "sheet_cells": list(self.manual_cells),
            "page_sheet_numbers": [int(v) for v in sheet_numbers],
            "minimap_method": self.minimap_method,
            "page_minimap_rects": self.page_minimap_rects,
        }
        self._append_log(f"Используются ячейки мини-схемы: {len(self.manual_cells)}")
        self._append_log(f"Назначение страниц листам: {sheet_numbers}")

        preview_options = dict(self.pending_build_options)
        preview_options["preview_only"] = True

        def worker():
            try:
                result = assemble_pdf(
                    **preview_options,
                    log=lambda msg: self.event_queue.put(("log", msg)),
                )
                self.event_queue.put(("preview", result))
            except Exception as exc:
                self.event_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self.poll_queue)

    def start_final_build(self, position_overrides):
        """Run final cleanup and raster assembly with positions approved by the user."""
        if not self.pending_build_options:
            raise RuntimeError("Параметры предварительной сборки устарели. Запустите предварительный просмотр ещё раз.")
        options = dict(self.pending_build_options)
        options["position_overrides"] = [
            (int(value[0]), int(value[1])) for value in position_overrides
        ]

        self.build_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.progress.start(12)
        self._append_log("=" * 60)
        self._append_log("Начата финальная сборка с утверждёнными пользователем координатами.")
        for sheet_number, position in zip(options["page_sheet_numbers"], options["position_overrides"]):
            self._append_log(f"Лист {sheet_number}: координаты после предпросмотра ({position[0]}, {position[1]}) px.")

        def worker():
            try:
                result = assemble_pdf(
                    **options,
                    log=lambda msg: self.event_queue.put(("log", msg)),
                )
                self.event_queue.put(("done", result))
            except Exception as exc:
                self.event_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self.poll_queue)

    def poll_queue(self):
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "preview":
                    self.progress.stop()
                    self.build_button.configure(state="normal")
                    self._append_log("Предварительная раскладка готова. Проверьте и при необходимости скорректируйте положение листов.")
                    LayoutPreviewWindow(self, payload, self.start_final_build)
                elif kind == "done":
                    self.progress.stop()
                    self.build_button.configure(state="normal")
                    self.last_output = payload.output_path
                    self.open_button.configure(state="normal")
                    output_paths = list(getattr(payload, "output_paths", []) or [payload.output_path])
                    debug_paths = list(getattr(payload, "debug_paths", []) or [payload.debug_path])
                    output_groups = list(getattr(payload, "output_groups", []) or [])
                    if output_groups:
                        for group in output_groups:
                            sheets = ", ".join(map(str, group.get("sheet_numbers", [])))
                            size = group.get("size_px", [0, 0])
                            self._append_log(
                                f"Группа {group.get('group_index')}: листы {sheets}; "
                                f"{size[0]} × {size[1]} px; {group.get('output_image')}"
                            )
                    else:
                        self._append_log(f"Итоговый файл: {payload.output_path}")
                    self._append_log("Диагностические изображения: " + "; ".join(debug_paths))
                    self._append_log(f"Отчёт: {payload.report_path}")
                    self.pending_build_options = None
                    files_text = "\n\n".join(output_paths)
                    if len(output_groups) > 1:
                        summary = f"Создано отдельных изображений: {len(output_groups)}.\n"
                        summary += "Каждая связная группа листов сохранена отдельно.\n\n"
                    else:
                        summary = f"Изображение собрано.\nРазмер: {payload.width} × {payload.height} px\n\n"
                    messagebox.showinfo(
                        "Сборка завершена",
                        summary + f"Файлы:\n{files_text}\n\n"
                        + "Перед использованием проверьте соответствующие диагностические изображения.",
                    )
                elif kind == "error":
                    self.progress.stop()
                    self.build_button.configure(state="normal")
                    self._append_log("ОШИБКА: " + payload)
                    messagebox.showerror("Операция не выполнена", payload)
        except queue.Empty:
            pass
        if str(self.build_button["state"]) == "disabled":
            self.after(100, self.poll_queue)

    def open_output(self):
        if not self.last_output or not Path(self.last_output).exists():
            return
        try:
            if os.name == "nt":
                os.startfile(self.last_output)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", self.last_output])
            else:
                subprocess.Popen(["xdg-open", self.last_output])
        except Exception as exc:
            messagebox.showerror("Не удалось открыть файл", str(exc))


if __name__ == "__main__":
    import sys
    app = PDFMapStitcherApp()
    app.mainloop()
