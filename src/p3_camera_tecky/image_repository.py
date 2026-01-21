from pathlib import Path

from collections.abc import Sequence

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")


class ImageRepository:
    """Abstraction over the image files in the imgs directory."""

    def __init__(self, image_dir: Path) -> None:
        self._image_dir = image_dir
        self._paths: list[Path] = []
        self._current_index: int = 0

        self.rescan()

    @property
    def image_dir(self) -> Path:
        return self._image_dir

    def rescan(self) -> None:
        """Rescan the image directory and reset the current index if needed."""
        if not self._image_dir.exists() or not self._image_dir.is_dir():
            self._paths = []
            self._current_index = 0
            return

        paths: list[Path] = []
        for entry in sorted(self._image_dir.iterdir()):
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                paths.append(entry)

        self._paths = paths
        if self._current_index >= len(self._paths):
            self._current_index = 0

    def count(self) -> int:
        return len(self._paths)

    def get_current_index(self) -> int:
        return self._current_index

    def set_index(self, index: int) -> None:
        if not self._paths:
            self._current_index = 0
            return
        self._current_index = max(0, min(index, len(self._paths) - 1))

    def get_current_path(self) -> Path | None:
        if not self._paths:
            return None
        return self._paths[self._current_index]

    def get_paths(self) -> Sequence[Path]:
        return tuple(self._paths)
