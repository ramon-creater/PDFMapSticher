from __future__ import annotations

import os
import queue
import subprocess
import threading
import sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from tkinter.scrolledtext import ScrolledText

import fitz
from PIL import Image, ImageTk
import numpy as np

from stitcher_core import assemble_pdf, load_page_image, auto_detect_minimap_mapping


APP_TITLE = "Сборщик схем из PDF — 0.1.33 Alpha"


def scheme_sheet_numbers(start_page: int, end_page: int) -> list[int]:
    """Return range-relative mini-scheme IDs for selected PDF pages."""
    if start_page < 1 or end_page < start_page:
        raise ValueError("Неверный диапазон страниц для нумерации мини-схемы.")
    return list(range(1, end_page - start_page + 2))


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
        self.canvas.bind("<Control-Button-4>", lambda e: self.change_zoom(1.25))
        self.canvas.bind("<Control-Button-5>", lambda e: self.change_zoom(0.8))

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

    def change_zoom(self, factor):
        self.zoom = min(8.0, max(0.35, self.zoom * factor))
        self.render_image()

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
        self.change_zoom(1.2 if event.delta > 0 else 0.83)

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
        self.last_output = None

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
        self.calibration_label.configure(text="Мини-схема не выбрана", foreground="#9a4b00")
        self.cells_label.configure(text="Номера листов не размечены", foreground="#9a4b00")
        self.build_button.configure(state="disabled")
        self.manual_frame.pack_forget()
        self.manual_section_visible = False
        self.manual_toggle_button.pack_forget()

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
            text="Выберите PDF, задайте диапазон страниц и нажмите «Распознать мини-схему». Ручная разметка появится только в том случае, если автоматическое распознавание не удастся.",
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
        auto_frame.pack(fill="x", pady=(0, 8))
        self.auto_status_label = ttk.Label(
            auto_frame,
            text="Сначала выберите PDF и диапазон страниц, затем запустите распознавание кнопкой.",
            foreground="#555555", wraplength=650
        )
        self.auto_status_label.pack(side="left", fill="x", expand=True)
        self.auto_button = ttk.Button(
            auto_frame, text="Распознать мини-схему", command=self._start_auto_detection, state="disabled"
        )
        self.auto_button.pack(side="right", padx=(10, 0))
        self.manual_toggle_button = ttk.Button(
            auto_frame, text="Скрыть ручную настройку", command=self.toggle_manual_section, state="normal"
        )
        # Keep manual controls completely out of the default workflow. They are
        # shown only when automatic recognition needs operator input.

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
        self.build_button = ttk.Button(action_row, text="Собрать схему", command=self.start_build, state="disabled")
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

    def _start_auto_detection(self):
        """Run calibration only after the user explicitly requests it."""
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

        self.auto_running = True
        self.auto_button.configure(state="disabled", text="Распознавание...")
        self.build_button.configure(state="disabled")
        self.manual_frame.pack_forget()
        self.manual_section_visible = False
        self.manual_toggle_button.pack_forget()
        self.auto_status_label.configure(
            text="Идёт автоматический поиск мини-схемы и сопоставление страниц с ячейками...",
            foreground="#805500"
        )
        self.manual_toggle_button.configure(state="disabled")
        self.progress.start(12)
        self._append_log(f"Автораспознавание: страницы {start}–{end}, DPI {dpi}...")

        pdf_path = self.pdf_path.get()
        def worker():
            try:
                result = auto_detect_minimap_mapping(
                    pdf_path, start, end, dpi=dpi,
                    log=lambda msg: self.auto_event_queue.put(("log", msg)),
                )
                self.auto_event_queue.put(("success", (signature, result)))
            except Exception as exc:
                self.auto_event_queue.put(("failure", (signature, str(exc))))

        threading.Thread(target=worker, daemon=True).start()
        self.after(120, self._poll_auto_queue)

    def _poll_auto_queue(self):
        try:
            while True:
                kind, payload = self.auto_event_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "success":
                    signature, result = payload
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
                    self.auto_button.configure(state="disabled", text="Распознано автоматически")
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
                    if result.get("method") == "red_outline_staggered_grid":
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
                    signature, error = payload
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
                    self.auto_button.configure(state="normal", text="Повторить распознавание")
                    self.auto_status_label.configure(
                        text="Автоматическое распознавание не удалось. Заполните два поля ниже вручную: выберите мини-схему и разметьте ячейки.",
                        foreground="#9a4b00"
                    )
                    self.manual_frame.pack(fill="x", pady=(0, 8), before=self.output_frame)
                    self.manual_section_visible = True
                    self.manual_toggle_button.configure(state="normal", text="Скрыть ручную настройку")
                    self.manual_toggle_button.pack(side="right", padx=(8, 0))
                    self.build_button.configure(state="disabled")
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
            self.manual_toggle_button.configure(text="Скрыть ручную настройку")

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
        self._append_log("Начата сборка. Взаимное расположение листов определяется по мини-схеме, а точные смещения уточняются по совпадающим пикселям и геометрии стыков.")

        pdf_path = self.pdf_path.get()
        output_dir = self.output_dir.get()
        mini_rect = tuple(self.calibration_rect)
        remove_minimap = bool(self.remove_minimap.get())
        remove_seam_lines = bool(self.remove_seam_lines.get())
        sheet_cells = list(self.manual_cells)
        sheet_numbers = [int(v) for v in sheet_numbers]
        self._append_log(f"Используются ячейки мини-схемы: {len(sheet_cells)}")
        self._append_log(f"Назначение страниц листам: {sheet_numbers}")

        def worker():
            try:
                result = assemble_pdf(
                    pdf_path, start, end, mini_rect,
                    output_dir, dpi=dpi,
                    remove_minimap=remove_minimap,
                    remove_seam_lines=remove_seam_lines,
                    log=lambda msg: self.event_queue.put(("log", msg)),
                    crop_rect=None,
                    sheet_cells=sheet_cells,
                    page_sheet_numbers=sheet_numbers,
                    crop_reference_page=None,
                    minimap_method=self.minimap_method,
                    page_minimap_rects=self.page_minimap_rects,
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
                    messagebox.showerror("Сборка не выполнена", payload)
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
