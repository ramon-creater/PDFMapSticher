import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import tkinter as tk
    from app import LayoutPreviewWindow
    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False


@unittest.skipUnless(TK_AVAILABLE, "Tkinter is not available")
class LayoutPreviewWindowTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except tk.TclError as exc:
            self.skipTest(f"No graphical display available: {exc}")
        self.addCleanup(self.root.destroy)

    def make_preview(self):
        return SimpleNamespace(
            panels=[
                np.full((40, 60, 3), 255, dtype=np.uint8),
                np.full((45, 55, 3), 255, dtype=np.uint8),
            ],
            positions=[(100, 200), (180, 205)],
            page_numbers=[66, 67],
            sheet_numbers=[1, 2],
            components=[[0, 1]],
        )

    def wait_for_initial_fit(self):
        # The preview window schedules its first fit after 120 ms. Let that
        # settle before measuring deliberate zoom interactions without
        # stopping/restarting Tk's mainloop.
        done = tk.BooleanVar(master=self.root, value=False)
        self.root.after(150, lambda: done.set(True))
        self.root.wait_variable(done)

    def wait_for_zoom_animation(self, window, max_wait_ms=2000):
        done = tk.BooleanVar(master=self.root, value=False)
        polls = [0]

        def poll():
            if not window._zoom_animating and window._zoom_animation_after_id is None:
                done.set(True)
            elif polls[0] * 10 >= max_wait_ms:
                done.set(False)
            else:
                polls[0] += 1
                self.root.after(10, poll)

        self.root.after(10, poll)
        self.root.wait_variable(done)
        self.assertTrue(done.get(), "Zoom animation did not finish in time")

    def test_window_exposes_standard_minimize_and_maximize_controls(self):
        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.update_idletasks()
        self.assertEqual(tuple(bool(value) for value in window.resizable()), (True, True))
        self.assertEqual(window.transient(), "")

    def test_downscaled_preview_keeps_editing_coordinates_in_source_pixels(self):
        preview = self.make_preview()
        preview.render_scale = 0.5
        received = []
        window = LayoutPreviewWindow(self.root, preview, received.append)
        window.update_idletasks()

        start_x, start_y = window._display_xy(0)
        window._nudge(0, 10)
        window._nudge(1, 10)
        end_x, end_y = window._display_xy(0)
        self.assertEqual(end_x - start_x, 5)
        self.assertEqual(start_y - end_y, 5)

        window.accept()
        self.assertEqual(received, [[(110, 190), (180, 205)]])

    def test_dragging_uses_source_pixel_scale_for_downscaled_preview(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        preview = self.make_preview()
        preview.render_scale = 0.5
        received = []
        window = LayoutPreviewWindow(self.root, preview, received.append)
        window.update_idletasks()
        window._drag_state = (0, 0, 0, 0, 0)

        with patch.object(window.canvas, "canvasx", side_effect=lambda value: value), \
             patch.object(window.canvas, "canvasy", side_effect=lambda value: value):
            window._drag_motion(SimpleNamespace(x=5, y=-5))

        self.assertEqual(window.deltas[0], [10, 10])
        window.accept()
        self.assertEqual(received, [[(110, 190), (180, 205)]])

    def make_many_component_preview(self, count=30):
        return SimpleNamespace(
            panels=[
                np.full((32, 48, 3), 255, dtype=np.uint8)
                for _ in range(count)
            ],
            positions=[(0, index * 100) for index in range(count)],
            page_numbers=list(range(1, count + 1)),
            sheet_numbers=list(range(1, count + 1)),
            components=[[index] for index in range(count)],
        )

    def test_canvas_instantiates_only_visible_panels_and_updates_after_scroll(self):
        window = LayoutPreviewWindow(
            self.root, self.make_many_component_preview(), lambda _positions: None
        )
        window.update_idletasks()
        window.zoom = 1.0
        window._update_scrollregion()
        window.canvas.yview_moveto(0)
        window._render_visible_canvas()

        first_visible = set(window._canvas_items)
        self.assertGreater(len(first_visible), 0)
        self.assertLess(len(first_visible), len(window._panel_arrays))
        self.assertLess(len(window._photos), len(window._panel_arrays))

        window.canvas.yview_moveto(1.0)
        window._render_visible_canvas()
        last_visible = set(window._canvas_items)
        self.assertGreater(max(last_visible), max(first_visible))
        self.assertLess(len(last_visible), len(window._panel_arrays))

    def test_scrollregion_includes_panels_that_are_not_rendered(self):
        window = LayoutPreviewWindow(
            self.root, self.make_many_component_preview(), lambda _positions: None
        )
        window.update_idletasks()
        window.zoom = 1.0
        window._update_scrollregion()
        self.assertEqual(
            len(window._canvas_items) < len(window._panel_arrays), True
        )
        region = tuple(float(value) for value in window.canvas.cget("scrollregion").split())
        self.assertGreater(region[3], window.canvas.winfo_height() * 2)

    def test_close_cancels_pending_render_and_initial_fit_callbacks(self):
        from unittest.mock import patch

        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        pending_render_id = window._render_after_id
        pending_fit_id = window._initial_fit_after_id
        with patch.object(window, "after_cancel", wraps=window.after_cancel) as cancel:
            window.close()

        cancelled_ids = [call.args[0] for call in cancel.call_args_list]
        if pending_render_id is not None:
            self.assertIn(pending_render_id, cancelled_ids)
        if pending_fit_id is not None:
            self.assertIn(pending_fit_id, cancelled_ids)
        self.assertIsNone(window._render_after_id)
        self.assertIsNone(window._initial_fit_after_id)

    def test_render_requests_are_debounced(self):
        from unittest.mock import patch

        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        if window._render_after_id is not None:
            window.after_cancel(window._render_after_id)
            window._render_after_id = None
        with patch.object(window, "after", side_effect=["after#1", "after#2"]) as schedule, \
             patch.object(window, "after_cancel") as cancel:
            window._schedule_render(40)
            window._schedule_render(40)

        self.assertEqual(schedule.call_count, 2)
        cancel.assert_called_once_with("after#1")
        self.assertEqual(window._render_after_id, "after#2")

    def test_dragging_moves_existing_canvas_items_without_scheduling_redraw(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.canvas.configure(width=800, height=600)
        window.update_idletasks()
        window._update_scrollregion()
        window._render_visible_canvas()
        index = next(iter(window._canvas_items))
        frame_id = window._canvas_items[index]["frame"]
        before = tuple(window.canvas.coords(frame_id))
        window._drag_state = (index, 0, 0, 0, 0)

        with patch.object(window.canvas, "canvasx", side_effect=lambda value: value), \
             patch.object(window.canvas, "canvasy", side_effect=lambda value: value), \
             patch.object(window, "_schedule_render") as schedule:
            window._drag_motion(SimpleNamespace(x=12, y=-7))

        after = tuple(window.canvas.coords(frame_id))
        self.assertNotEqual(before, after)
        self.assertEqual(round(after[0] - before[0]), 12)
        self.assertEqual(round(after[1] - before[1]), -7)
        schedule.assert_not_called()

    def test_tile_cache_reuses_images_after_returning_to_previous_zoom(self):
        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.update_idletasks()
        window.zoom = 1.0
        window._update_scrollregion()
        window._render_visible_canvas()
        misses_at_base_zoom = window._tile_cache_misses

        window.zoom = 1.15
        window._update_scrollregion()
        window._render_visible_canvas()
        self.assertGreater(window._tile_cache_misses, misses_at_base_zoom)

        hits_before_return = window._tile_cache_hits
        window.zoom = 1.0
        window._update_scrollregion()
        window._render_visible_canvas()
        self.assertGreater(window._tile_cache_hits, hits_before_return)

    def test_numeric_axis_adjustments_are_returned_as_absolute_positions(self):
        received = []
        window = LayoutPreviewWindow(self.root, self.make_preview(), received.append)
        window.update_idletasks()

        window._select_index(1)
        window._nudge(0, 7)
        window._nudge(1, -12)
        self.assertEqual(window.dx_var.get(), "7")
        self.assertEqual(window.dy_var.get(), "-12")

        window.accept()
        self.assertEqual(received, [[(100, 200), (187, 217)]])

    def test_positive_y_moves_up_and_negative_y_moves_down(self):
        received = []
        window = LayoutPreviewWindow(self.root, self.make_preview(), received.append)
        window.update_idletasks()

        initial_x, initial_y = window._display_xy(0)
        window._nudge(1, 5)
        self.assertEqual(window._display_xy(0), (initial_x, initial_y - 5))
        window._nudge(1, -8)
        self.assertEqual(window._display_xy(0), (initial_x, initial_y + 3))

        window.accept()
        self.assertEqual(received, [[(100, 203), (180, 205)]])

    def test_arrow_keys_move_by_ten_or_one_pixel_with_shift(self):
        received = []
        window = LayoutPreviewWindow(self.root, self.make_preview(), received.append)
        window.update_idletasks()

        from types import SimpleNamespace
        window._on_arrow_key(SimpleNamespace(keysym="Right", state=0))
        window._on_arrow_key(SimpleNamespace(keysym="Up", state=0))
        self.assertEqual(window.deltas[0], [10, 10])

        window._on_arrow_key(SimpleNamespace(keysym="Left", state=1))
        window._on_arrow_key(SimpleNamespace(keysym="Down", state=1))
        self.assertEqual(window.deltas[0], [9, 9])

        window._left_shift_pressed = True
        window._on_arrow_key(SimpleNamespace(keysym="Right", state=0))
        self.assertEqual(window.deltas[0], [10, 9])

        window.accept()
        self.assertEqual(received, [[(110, 191), (180, 205)]])

    def test_mouse_wheel_changes_zoom_in_both_directions(self):
        from types import SimpleNamespace
        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.update_idletasks()
        self.wait_for_initial_fit()
        initial_zoom = window.zoom

        window._on_mouse_wheel(SimpleNamespace(delta=120))
        self.wait_for_zoom_animation(window)
        self.assertAlmostEqual(window.zoom, initial_zoom * 1.15)

        window._on_mouse_wheel_step(None, -1)
        self.wait_for_zoom_animation(window)
        self.assertAlmostEqual(window.zoom, initial_zoom)

    def test_zoom_uses_one_proxy_for_transition_and_one_final_quality_render(self):
        from unittest.mock import patch

        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.update_idletasks()
        self.wait_for_initial_fit()
        with patch.object(
            window, "_build_zoom_proxy", wraps=window._build_zoom_proxy
        ) as build_proxy, patch.object(
            window, "_show_zoom_proxy", wraps=window._show_zoom_proxy
        ) as proxy_frames, patch.object(
            window, "_render_visible_canvas", wraps=window._render_visible_canvas
        ) as final_render:
            window.change_zoom(1.15)
            self.wait_for_zoom_animation(window)

        build_proxy.assert_called_once()
        self.assertGreaterEqual(proxy_frames.call_count, 3)
        final_render.assert_called_once()
        self.assertAlmostEqual(window.zoom, 1.15)
        self.assertIsNone(window._zoom_animation_after_id)
        self.assertIsNone(window._zoom_proxy_item)


    def test_rapid_wheel_events_reuse_one_proxy_until_final_render(self):
        from unittest.mock import patch

        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.update_idletasks()
        self.wait_for_initial_fit()
        initial_zoom = window.zoom

        with patch.object(
            window, "_build_zoom_proxy", wraps=window._build_zoom_proxy
        ) as build_proxy, patch.object(
            window, "_render_visible_canvas", wraps=window._render_visible_canvas
        ) as final_render:
            window.change_zoom(1.15)
            scheduled_callback = window._zoom_animation_after_id
            window.change_zoom(1.15)
            # A second wheel impulse updates the live target; it must not
            # cancel/restart the animation timer or recreate the snapshot.
            self.assertEqual(window._zoom_animation_after_id, scheduled_callback)
            self.assertAlmostEqual(window._zoom_target_zoom, initial_zoom * 1.15 * 1.15)
            self.wait_for_zoom_animation(window)

        build_proxy.assert_called_once()
        final_render.assert_called_once()
        self.assertAlmostEqual(window.zoom, initial_zoom * 1.15 * 1.15)

    def test_mouse_wheel_zoom_keeps_the_point_under_the_cursor_fixed(self):
        from types import SimpleNamespace

        panels = [
            np.full((40, 60, 3), 255, dtype=np.uint8)
            for _ in range(35)
        ]
        positions = [
            ((index % 5) * 300, (index // 5) * 110)
            for index in range(len(panels))
        ]
        preview = SimpleNamespace(
            panels=panels,
            positions=positions,
            page_numbers=list(range(1, len(panels) + 1)),
            sheet_numbers=list(range(1, len(panels) + 1)),
            components=[list(range(len(panels)))],
        )
        window = LayoutPreviewWindow(self.root, preview, lambda _positions: None)
        window.canvas.configure(width=800, height=600)
        window.update_idletasks()
        window.zoom = 1.0
        window._update_scrollregion()
        window.canvas.xview_moveto(0.25)
        window.canvas.yview_moveto(0.30)
        window.update_idletasks()

        cursor_x, cursor_y = 315, 245
        before = (
            window.canvas.canvasx(cursor_x) / window.zoom,
            window.canvas.canvasy(cursor_y) / window.zoom,
        )
        window._on_mouse_wheel(SimpleNamespace(x=cursor_x, y=cursor_y, delta=120))
        after = (
            window.canvas.canvasx(cursor_x) / window.zoom,
            window.canvas.canvasy(cursor_y) / window.zoom,
        )

        self.assertAlmostEqual(after[0], before[0], delta=1.0)
        self.assertAlmostEqual(after[1], before[1], delta=1.0)

    def test_fullscreen_can_be_toggled_and_escape_restores_windowed_mode(self):
        from unittest.mock import patch

        window = LayoutPreviewWindow(self.root, self.make_preview(), lambda _positions: None)
        window.update_idletasks()

        with patch.object(window, "attributes") as attributes:
            window._toggle_fullscreen()
            self.assertTrue(window._fullscreen)
            attributes.assert_called_with("-fullscreen", True)
            self.assertEqual(window.fullscreen_button.cget("text"), "Оконный режим")

            window._on_escape()
            self.assertFalse(window._fullscreen)
            attributes.assert_called_with("-fullscreen", False)
            self.assertEqual(window.fullscreen_button.cget("text"), "На весь экран")

        self.assertTrue(bool(window.winfo_exists()))

    def test_reset_selected_and_all_sheets(self):
        received = []
        window = LayoutPreviewWindow(self.root, self.make_preview(), received.append)
        window.update_idletasks()

        window._nudge(0, 5)
        window._nudge(1, 8)
        window._select_index(1)
        window._nudge(0, -3)
        window._nudge(1, 4)
        window._reset_selected()
        self.assertEqual(window.deltas[1], [0, 0])
        self.assertEqual(window.deltas[0], [5, 8])

        window._reset_all()
        self.assertEqual(window.deltas, [[0, 0], [0, 0]])
        window.accept()
        self.assertEqual(received, [[(100, 200), (180, 205)]])


if __name__ == "__main__":
    unittest.main()
