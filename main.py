from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import dearpygui.dearpygui as dpg
import numpy as np
import sys
from image_repository import ImageRepository


@dataclass
class NamedArea:
    """A named rectangular area on the image for analysis."""

    name: str
    x: int  # top-left x in image coords
    y: int  # top-left y in image coords
    width: int
    height: int


@dataclass
class AppState:
    repo: ImageRepository
    texture_tag: str
    image_drawlist_tag: str
    image_draw_tag: str
    slider_tag: str
    filename_text_tag: str
    status_text_tag: str
    # Color picker state
    selected_color: Tuple[int, int, int] | None = None
    current_image_data: np.ndarray | None = None
    current_image_width: int = 0
    current_image_height: int = 0
    color_swatch_tag: str = "color_swatch"
    color_text_tag: str = "color_text"
    # Named areas state
    named_areas: List[NamedArea] = field(default_factory=list)
    interaction_mode: str = "view"  # "view" or "create_area"
    drag_start: Tuple[float, float] | None = None
    mode_button_tag: str = "mode_button"
    preview_rect_tag: str = "preview_rect"
    areas_list_tag: str = "areas_list"
    area_overlay_tags: List[str] = field(default_factory=list)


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
        dpg.configure_item(
            app_state.slider_tag,
            min_value=0,
            max_value=0,
            default_value=0,
            enabled=False,
        )
    else:
        current_index = app_state.repo.get_current_index()
        dpg.configure_item(
            app_state.slider_tag,
            min_value=0,
            max_value=count - 1,
            default_value=current_index,
            enabled=True,
        )


def _screen_to_image_coords(
    app_state: AppState, screen_x: float, screen_y: float
) -> Tuple[int, int]:
    """Convert screen coordinates to image pixel coordinates.

    Returns None if the coordinates are outside the image bounds.
    """
    # Get drawlist screen position
    dl_pos = dpg.get_item_rect_min(app_state.image_drawlist_tag)

    # Convert to local drawlist coords
    local_x = screen_x - dl_pos[0]
    local_y = screen_y - dl_pos[1]

    # Bounds check against current image dimensions
    if local_x < 0 or local_y < 0:
        return (0, 0)
    if (
        local_x >= app_state.current_image_width
        or local_y >= app_state.current_image_height
    ):
        return (app_state.current_image_width, app_state.current_image_height)

    return (int(local_x), int(local_y))


def _sample_color_at(
    app_state: AppState, img_x: int, img_y: int
) -> Tuple[int, int, int] | None:
    """Sample the RGB color at the given image coordinates."""
    if app_state.current_image_data is None:
        return None

    # Bounds check
    h, w = app_state.current_image_data.shape[:2]
    if img_x < 0 or img_x >= w or img_y < 0 or img_y >= h:
        return None

    # OpenCV loads images in BGR format
    bgr = app_state.current_image_data[img_y, img_x]
    # Convert to RGB
    return (int(bgr[2]), int(bgr[1]), int(bgr[0]))


def _update_color_display(app_state: AppState) -> None:
    """Update the color swatch and text display with the selected color."""
    if app_state.selected_color is None:
        dpg.set_value(app_state.color_text_tag, "No color selected")
        # Draw a gray swatch to indicate no selection
        dpg.configure_item(
            app_state.color_swatch_tag,
            fill=(128, 128, 128, 255),
        )
    else:
        r, g, b = app_state.selected_color
        dpg.set_value(app_state.color_text_tag, f"RGB({r}, {g}, {b})")
        # Update the swatch color
        dpg.configure_item(
            app_state.color_swatch_tag,
            fill=(r, g, b, 255),
        )


def _redraw_area_overlays(app_state: AppState) -> None:
    """Redraw all named area rectangles on the image drawlist."""
    # Remove existing overlay rectangles
    for tag in app_state.area_overlay_tags:
        if dpg.does_item_exist(tag):
            dpg.delete_item(tag)
    app_state.area_overlay_tags.clear()

    # Draw each named area
    colors = [
        (255, 0, 0, 200),  # Red
        (0, 0, 255, 200),  # Blue
        (255, 165, 0, 200),  # Orange
        (128, 0, 128, 200),  # Purple
        (0, 128, 128, 200),  # Teal
    ]

    for i, area in enumerate(app_state.named_areas):
        color = colors[i % len(colors)]
        fill_color = (color[0], color[1], color[2], 40)  # Semi-transparent fill

        # Draw rectangle
        rect_tag = f"area_rect_{i}"
        dpg.draw_rectangle(
            pmin=(area.x, area.y),
            pmax=(area.x + area.width, area.y + area.height),
            color=color,
            fill=fill_color,
            thickness=2,
            tag=rect_tag,
            parent=app_state.image_drawlist_tag,
        )
        app_state.area_overlay_tags.append(rect_tag)

        # Draw label
        label_tag = f"area_label_{i}"
        dpg.draw_text(
            pos=(area.x + 2, area.y + 2),
            text=area.name,
            color=(255, 255, 255, 255),
            size=14,
            tag=label_tag,
            parent=app_state.image_drawlist_tag,
        )
        app_state.area_overlay_tags.append(label_tag)


def _show_area_name_popup(
    app_state: AppState, bounds: Tuple[int, int, int, int]
) -> None:
    """Show a popup to enter the name for a new area."""
    x, y, width, height = bounds

    popup_tag = "area_name_popup"
    input_tag = "area_name_input"

    # Delete existing popup if any
    if dpg.does_item_exist(popup_tag):
        dpg.delete_item(popup_tag)

    def on_confirm(sender: int, app_data: None) -> None:
        name = dpg.get_value(input_tag).strip()
        if not name:
            name = f"Area {len(app_state.named_areas) + 1}"

        # Create the named area
        new_area = NamedArea(name=name, x=x, y=y, width=width, height=height)
        app_state.named_areas.append(new_area)

        # Redraw overlays and update UI
        _redraw_area_overlays(app_state)
        _update_areas_list(app_state)
        _update_status(
            app_state, f"Created area '{name}' at ({x}, {y}) size {width}x{height}"
        )

        # Switch back to view mode
        app_state.interaction_mode = "view"
        dpg.configure_item(app_state.mode_button_tag, label="Create Area")

        # Close popup
        dpg.delete_item(popup_tag)

    def on_cancel(sender: int, app_data: None) -> None:
        app_state.interaction_mode = "view"
        dpg.configure_item(app_state.mode_button_tag, label="Create Area")
        dpg.delete_item(popup_tag)
        _update_status(app_state, "Area creation cancelled")

    with dpg.window(
        label="Name Area",
        tag=popup_tag,
        modal=True,
        no_close=True,
        pos=(400, 300),
        width=300,
        height=120,
    ):
        dpg.add_text(f"Area: ({x}, {y}) size {width}x{height}")
        dpg.add_input_text(
            label="Name",
            tag=input_tag,
            default_value=f"Area {len(app_state.named_areas) + 1}",
            width=200,
        )
        with dpg.group(horizontal=True):
            dpg.add_button(label="Create", callback=on_confirm)
            dpg.add_button(label="Cancel", callback=on_cancel)


def _update_areas_list(app_state: AppState) -> None:
    """Update the areas list in the Configuration window."""
    if not dpg.does_item_exist(app_state.areas_list_tag):
        return

    # Clear existing children
    dpg.delete_item(app_state.areas_list_tag, children_only=True)

    if not app_state.named_areas:
        dpg.add_text("No areas defined", parent=app_state.areas_list_tag)
        return

    for i, area in enumerate(app_state.named_areas):
        with dpg.group(horizontal=True, parent=app_state.areas_list_tag):
            dpg.add_text(
                f"{area.name}: ({area.x}, {area.y}) {area.width}x{area.height}"
            )

            def make_delete_callback(index: int) -> None:
                def delete_area(sender: int, app_data: None) -> None:
                    if 0 <= index < len(app_state.named_areas):
                        deleted = app_state.named_areas.pop(index)
                        _redraw_area_overlays(app_state)
                        _update_areas_list(app_state)
                        _update_status(app_state, f"Deleted area '{deleted.name}'")

                return delete_area

            dpg.add_button(label="X", callback=make_delete_callback(i), width=25)


def _show_image_at_current_index(app_state: AppState) -> None:
    path = app_state.repo.get_current_path()
    if path is None:
        _update_status(app_state, "No images found in 'imgs' directory.")
        _update_filename_label(app_state)
        app_state.current_image_data = None
        app_state.current_image_width = 0
        app_state.current_image_height = 0
        return

    width, height, _channels, pixel_data = dpg.load_image(str(path))

    # Cache image data for color sampling (OpenCV loads as BGR)
    app_state.current_image_data = cv2.imread(str(path))
    app_state.current_image_width = width
    app_state.current_image_height = height

    # Update the dynamic texture and draw command
    dpg.configure_item(app_state.texture_tag, width=width, height=height)
    dpg.set_value(app_state.texture_tag, pixel_data)

    # Draw image from (0, 0) to (width, height) in the drawlist's space
    dpg.configure_item(app_state.image_draw_tag, pmin=(0, 0), pmax=(width, height))

    # Redraw area overlays on top of the new image
    _redraw_area_overlays(app_state)

    _update_status(
        app_state,
        f"Showing image {app_state.repo.get_current_index() + 1} of {app_state.repo.count()}",
    )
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

    def on_mode_button_clicked(
        sender: int, app_data: None, user_data: AppState
    ) -> None:  # type: ignore[override]
        """Toggle between view mode and create_area mode."""
        if user_data.interaction_mode == "view":
            user_data.interaction_mode = "create_area"
            dpg.configure_item(
                user_data.mode_button_tag, label="Creating... (click to cancel)"
            )
            _update_status(
                user_data, "Area creation mode: drag on image to create a new area"
            )
        else:
            user_data.interaction_mode = "view"
            user_data.drag_start = None
            dpg.configure_item(user_data.mode_button_tag, label="Create Area")
            _update_status(user_data, "View mode: click on image to pick a color")
            # Remove preview rectangle if exists
            if dpg.does_item_exist(user_data.preview_rect_tag):
                dpg.delete_item(user_data.preview_rect_tag)

    def on_mouse_click(sender: int, app_data: None) -> None:  # type: ignore[override]
        # Global mouse click handler for color picking and area creation
        if not dpg.is_item_hovered(app_state.image_drawlist_tag):
            return

        mouse_x, mouse_y = dpg.get_mouse_pos(local=False)

        if app_state.interaction_mode == "view":
            # Color picker mode - sample color at click position
            img_coords = _screen_to_image_coords(app_state, mouse_x, mouse_y)
            if img_coords is not None:
                color = _sample_color_at(app_state, img_coords[0], img_coords[1])
                if color is not None:
                    app_state.selected_color = color
                    _update_color_display(app_state)
                    _update_status(
                        app_state,
                        f"Selected color at ({img_coords[0]}, {img_coords[1]}): RGB{color}",
                    )

    def on_mouse_down(sender: int, app_data: None) -> None:  # type: ignore[override]
        """Handle mouse down for starting area creation drag."""
        if app_state.interaction_mode != "create_area":
            return
        if not dpg.is_item_hovered(app_state.image_drawlist_tag):
            return
        if app_state.drag_start is not None:
            return

        mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
        local_coords = _screen_to_image_coords(app_state, mouse_x, mouse_y)
        app_state.drag_start = local_coords
        _update_status(
            app_state, f"Drag started at ({local_coords[0]:.0f}, {local_coords[1]:.0f})"
        )

    def on_mouse_drag(sender: int, app_data: Tuple[float, float, float]) -> None:  # type: ignore[override]
        """Handle mouse drag for preview rectangle."""
        if app_state.interaction_mode != "create_area":
            return
        if app_state.drag_start is None:
            return

        mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
        local_coords = _screen_to_image_coords(app_state, mouse_x, mouse_y)

        # Calculate rectangle bounds
        x1, y1 = app_state.drag_start
        x2, y2 = local_coords

        # Ensure proper min/max for rectangle
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)

        # Update or create preview rectangle
        if dpg.does_item_exist(app_state.preview_rect_tag):
            dpg.configure_item(
                app_state.preview_rect_tag,
                pmin=(min_x, min_y),
                pmax=(max_x, max_y),
            )
        else:
            dpg.draw_rectangle(
                pmin=(min_x, min_y),
                pmax=(max_x, max_y),
                color=(0, 255, 0, 255),
                fill=(0, 255, 0, 50),
                thickness=2,
                tag=app_state.preview_rect_tag,
                parent=app_state.image_drawlist_tag,
            )

    def on_mouse_release(sender: int, app_data: None) -> None:  # type: ignore[override]
        """Handle mouse release for finalizing area creation."""
        if app_state.interaction_mode != "create_area":
            return
        if app_state.drag_start is None:
            return

        mouse_x, mouse_y = dpg.get_mouse_pos(local=False)
        local_coords = _screen_to_image_coords(app_state, mouse_x, mouse_y)

        # Calculate rectangle bounds
        x1, y1 = app_state.drag_start
        x2, y2 = local_coords

        # Ensure proper min/max for rectangle
        min_x, max_x = min(x1, x2), max(x1, x2)
        min_y, max_y = min(y1, y2), max(y1, y2)

        width = max_x - min_x
        height = max_y - min_y

        # Only create area if it has some size
        if width < 5 or height < 5:
            app_state.drag_start = None
            if dpg.does_item_exist(app_state.preview_rect_tag):
                dpg.delete_item(app_state.preview_rect_tag)
            _update_status(app_state, "Area too small, cancelled")
            return

        # Store the pending area bounds for the popup
        pending_area_bounds = (int(min_x), int(min_y), int(width), int(height))

        # Remove preview rectangle
        if dpg.does_item_exist(app_state.preview_rect_tag):
            dpg.delete_item(app_state.preview_rect_tag)

        # Show name input popup
        _show_area_name_popup(app_state, pending_area_bounds)

        app_state.drag_start = None

    with dpg.window(label="Image Viewer", tag="main_window", width=900, height=700):
        dpg.add_text("", tag=app_state.status_text_tag)

        with dpg.group(horizontal=True):
            # Left side: image area
            with dpg.group():
                dpg.add_text("Image")
                with dpg.drawlist(
                    width=800, height=600, tag=app_state.image_drawlist_tag
                ):
                    dpg.draw_image(
                        app_state.texture_tag,
                        pmin=(0, 0),
                        pmax=(1, 1),  # will be updated when an image loads
                        tag=app_state.image_draw_tag,
                    )

            # Right side: controls
            with dpg.group():
                dpg.add_button(
                    label="Reload images",
                    callback=on_reload_clicked,
                    user_data=app_state,
                )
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

                # Color picker display
                dpg.add_separator()
                dpg.add_text("Selected Color:")
                with dpg.drawlist(width=60, height=30, tag="color_swatch_drawlist"):
                    dpg.draw_rectangle(
                        pmin=(0, 0),
                        pmax=(60, 30),
                        fill=(128, 128, 128, 255),
                        color=(200, 200, 200, 255),
                        tag=app_state.color_swatch_tag,
                    )
                dpg.add_text("No color selected", tag=app_state.color_text_tag)

                # Named areas controls
                dpg.add_separator()
                dpg.add_text("Named Areas:")
                dpg.add_button(
                    label="Create Area",
                    callback=on_mode_button_clicked,
                    user_data=app_state,
                    tag=app_state.mode_button_tag,
                )

    # Configuration / Named Areas window
    with dpg.window(
        label="Named Areas", tag="config_window", pos=(920, 20), width=350, height=400
    ):
        dpg.add_text("Named Areas:")
        dpg.add_text("(Click 'Create Area' then drag on image)")
        dpg.add_separator()

        # Areas list container
        with dpg.child_window(tag=app_state.areas_list_tag, height=250, border=True):
            dpg.add_text("No areas defined")

        dpg.add_separator()
        dpg.add_text("Configuration:")
        dpg.add_checkbox(label="Enable zoom & pan (future)", enabled=False)

    # Global mouse handlers for color picking and area creation
    with dpg.handler_registry():
        dpg.add_mouse_click_handler(callback=on_mouse_click)
        dpg.add_mouse_down_handler(
            button=dpg.mvMouseButton_Left, callback=on_mouse_down
        )
        dpg.add_mouse_drag_handler(
            button=dpg.mvMouseButton_Left, callback=on_mouse_drag
        )
        dpg.add_mouse_release_handler(
            button=dpg.mvMouseButton_Left, callback=on_mouse_release
        )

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
