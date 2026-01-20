from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import dearpygui.dearpygui as dpg
import sys
from image_repository import ImageRepository


@dataclass
class AppState:
    repo: ImageRepository
    texture_tag: str
    image_drawlist_tag: str
    image_draw_tag: str
    slider_tag: str
    filename_text_tag: str
    status_text_tag: str


def _update_status(app_state: AppState, message: str) -> None:
    dpg.set_value(app_state.status_text_tag, message)


def _update_filename_label(app_state: AppState) -> None:
    current_path = app_state.repo.get_current_path()
    if current_path is None:
        dpg.set_value(app_state.filename_text_tag, "No image selected")
        return
    dpg.set_value(app_state.filename_text_tag, f"{current_path.name}")


def _update_slider_range(app_state: AppState) -> None:
    count = app_state.repo.count()
    if count == 0:
        dpg.configure_item(app_state.slider_tag, min_value=0, max_value=0, default_value=0, enabled=False)
    else:
        current_index = app_state.repo.get_current_index()
        dpg.configure_item(
            app_state.slider_tag,
            min_value=0,
            max_value=count - 1,
            default_value=current_index,
            enabled=True,
        )


def _show_image_at_current_index(app_state: AppState) -> None:
    path = app_state.repo.get_current_path()
    if path is None:
        _update_status(app_state, "No images found in 'imgs' directory.")
        _update_filename_label(app_state)
        return


    width, height, _channels, pixel_data = dpg.load_image(str(path))

    # Update the dynamic texture and draw command
    dpg.configure_item(app_state.texture_tag, width=width, height=height)
    dpg.set_value(app_state.texture_tag, pixel_data)

    # Draw image from (0, 0) to (width, height) in the drawlist's space
    dpg.configure_item(app_state.image_draw_tag, pmin=(0, 0), pmax=(width, height))

    _update_status(app_state, f"Showing image {app_state.repo.get_current_index() + 1} of {app_state.repo.count()}")
    _update_filename_label(app_state)


def _build_ui(app_state: AppState) -> None:
    """Create Dear PyGui windows and widgets."""

    def on_slider_change(sender: int, app_data: int, user_data: AppState) -> None:  # type: ignore[override]
        user_data.repo.set_index(int(app_data))
        _show_image_at_current_index(user_data)

    def on_reload_clicked(sender: int, app_data: None, user_data: AppState) -> None:  # type: ignore[override]
        user_data.repo.rescan()
        _update_slider_range(user_data)
        _show_image_at_current_index(user_data)

    def on_mouse_click(sender: int, app_data: None) -> None:  # type: ignore[override]
        # This is a global mouse click handler. For now, we simply report
        # clicks when the image area is hovered. In the future this can be
        # extended to define and edit control areas/ROIs.
        if dpg.is_item_hovered(app_state.image_drawlist_tag):
            mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
            _update_status(app_state, f"Click at ({mouse_x:.1f}, {mouse_y:.1f}) on image area")

    with dpg.window(label="Image Viewer", tag="main_window", width=900, height=700):
        dpg.add_text("", tag=app_state.status_text_tag)

        with dpg.group(horizontal=True):
            # Left side: image area
            with dpg.group():
                dpg.add_text("Image")
                with dpg.drawlist(width=800, height=600, tag=app_state.image_drawlist_tag):
                    dpg.draw_image(
                        app_state.texture_tag,
                        pmin=(0, 0),
                        pmax=(1, 1),  # will be updated when an image loads
                        tag=app_state.image_draw_tag,
                    )

            # Right side: controls
            with dpg.group():
                dpg.add_button(label="Reload images", callback=on_reload_clicked, user_data=app_state)
                dpg.add_separator()
                dpg.add_text("Image index:")
                dpg.add_slider_int(
                    label="",
                    min_value=0,
                    max_value=max(0, app_state.repo.count() - 1),
                    default_value=app_state.repo.get_current_index(),
                    callback=on_slider_change,
                    tag=app_state.slider_tag,
                    user_data=app_state,
                )
                dpg.add_spacer(height=5)
                dpg.add_text("Filename:")
                dpg.add_text("", tag=app_state.filename_text_tag)

    # Configuration / future options window
    with dpg.window(label="Configuration", tag="config_window", pos=(920, 20), width=300, height=300):
        dpg.add_text("Configuration options (placeholders):")
        dpg.add_checkbox(label="Enable overlays (future)", enabled=False)
        dpg.add_checkbox(label="Enable zoom & pan (future)", enabled=False)
        dpg.add_text("More controls will be added here later.")

    # Global mouse handler for extensibility (control areas, etc.)
    with dpg.handler_registry():
        dpg.add_mouse_click_handler(callback=on_mouse_click)

    # Initialize slider state and first image
    _update_slider_range(app_state)
    _show_image_at_current_index(app_state)


def run() -> None:
    """Application entry point that sets up and runs the Dear PyGui app."""
    base_dir = Path(__file__).resolve().parent
    imgs_dir = base_dir / "imgs"

    repo = ImageRepository(imgs_dir)

    dpg.create_context()

    texture_tag = "image_texture"
    with dpg.texture_registry():
        path = repo.get_current_path()
        if path is None:
            print("No image found", file=sys.stderr)
            sys.exit(1)

        width, height, _channels, pixel_data = dpg.load_image(str(path))

        dpg.add_dynamic_texture(width, height, pixel_data, tag=texture_tag)

    app_state = AppState(
        repo=repo,
        texture_tag=texture_tag,
        image_drawlist_tag="image_drawlist",
        image_draw_tag="image_draw",
        slider_tag="image_slider",
        filename_text_tag="filename_text",
        status_text_tag="status_text",
    )

    _build_ui(app_state)

    dpg.create_viewport(title="P3 Camera Tecky - Image Viewer", width=1200, height=800)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_window", True)

    try:
        dpg.start_dearpygui()
    finally:
        dpg.destroy_context()


def main() -> None:
    run()


if __name__ == "__main__":
    main()
