# P3 Camera Tecky

Small desktop app to review a sequence of images and detect marks in defined areas. It is built for working with frames extracted from a video.

## Requirements

- Windows 10/11
- `uv` (the tool used to install and run the app)

## Install `uv` (Windows PowerShell)

From [original documentation](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Where to place images and video

- Put extracted images in `imgs/` at the repo root (`.png`, `.jpg`, `.jpeg`, `.bmp`).
- Put the source video in the repo root with the name referenced in `split.ps1`.
- Optional: run `split.ps1` to create `imgs/` from the video.

## Setup and run

```powershell
uv sync
uv run p3-camera-tecky
```

## If you see “No images found”

- Check that `imgs/` exists and contains supported image files.