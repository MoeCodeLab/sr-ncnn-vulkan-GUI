# SR GUI

<p align="center">
  <a href="README.md">简体中文</a> |
  <strong>English</strong> |
  <a href="README.ja.md">日本語</a> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB.svg" alt="Python >= 3.10">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/UI-PySide6%20(Qt%206)-41CD52.svg" alt="PySide6">
</p>

Cross-platform (Windows / macOS / Linux) offline desktop application built with PySide6 (Qt 6) and [sr-vulkan](https://github.com/MoeCodeLab/sr-ncnn-vulkan) (ncnn + Vulkan) for batch image and video super-resolution, interactive before/after comparison, video playback, and model management.

## Features

- **Batch Image Super-Resolution**: Drag-and-drop files or folders with queue management (pause, resume, cancel, retry failed items), configurable concurrency and file-conflict policies, and broad format support including animated images (PNG, JPG/JPEG, WebP, AVIF, GIF, APNG, JPEG XL, TIFF, BMP, HEIC/HEIF, PSD, and more).
- **Video Super-Resolution**: Batch video upscaling powered by an FFmpeg pipeline with progress and ETA tracking, pause/resume support, VFR detection and confirmation, and audio/subtitle handling.
- **Before/After Comparison & Video Playback**: Interactive split-divider canvas with synchronized zoom/pan, quick single-image preview runs, and synchronized animated image playback; dedicated video player supporting dual-video comparison and hardware-accelerated single-video playback via `libmpv` (with automatic FFmpeg fallback).
- **Model Management & On-Demand Downloads**: Supports `waifu2x`, `realcugan`, `realsr`, and `realesrgan` engines; sync remote model manifests and download individual models in-app, as well as register, edit, and use custom `.param` / `.bin` ncnn models.
- **Polished Desktop Experience**: System / Light / Dark themes, 12 UI languages (with automatic system locale detection and RTL support for Arabic), built-in environment health diagnostics, and network proxy configuration.

## Quick Start

### Prebuilt Releases

Download the release package for your platform from [GitHub Releases](https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI/releases):

| Platform | Package Format |
| :--- | :--- |
| Windows (x64) | `.7z` portable archive |
| macOS (Apple Silicon + Intel) | Universal2 `.dmg` image |
| Linux (x64, glibc 2.39+) | `.AppImage` |
| Ubuntu (amd64) | `.deb` package |

### External Dependencies (Not Bundled)

To keep packages lightweight and comply with third-party licenses, this application does **not** bundle model weights, FFmpeg, or libmpv:

- **Model Weights**: Sync the manifest and download models on demand directly from the in-app **Models** page, or download manually from [MoeCodeLab/sr-ncnn-vulkan-models](https://github.com/MoeCodeLab/sr-ncnn-vulkan-models) and set `models_dir` in **Settings**.
- **FFmpeg / FFprobe (Optional)**: Required only for video super-resolution and FFmpeg-based video preview/comparison (image super-resolution and image comparison work without FFmpeg). Download from [ffmpeg.org](https://ffmpeg.org) and configure `ffmpeg_dir` in **Settings** or ensure `ffmpeg` and `ffprobe` are on your `PATH`.
- **libmpv (Optional)**: Enables hardware-accelerated single-video playback. Obtain from [mpv Releases](https://github.com/mpv-player/mpv/releases) or your system package manager and configure `libmpv_path` in **Settings** (falls back to FFmpeg automatically when unavailable).

## Development Setup

Requirements: **Python >= 3.10** and a Vulkan-capable GPU driver.

```bash
# Clone the repository
git clone https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI.git
cd sr-ncnn-vulkan-GUI

# Install the project with development dependencies
pip install -e ".[dev]"

# Launch the application
sr-gui
# or
python -m sr_gui
```

## Verification & Quality Checks

```bash
# Run test suite
pytest -v tests/

# Lint & formatting check
ruff check src tests scripts
ruff format --check src tests scripts

# Static type checking
mypy src/sr_gui
```

## Packaging

```bash
python scripts/build_package.py
```

The packaging script compiles Qt translations and creates a PyInstaller `--onedir --windowed` bundle while excluding model weights and FFmpeg binaries.

## License & Third-Party Notices

- Licensed under the **BSD 3-Clause License** — see [LICENSE](LICENSE).
- For notices and license texts of dynamically linked or bundled third-party open-source components (PySide6 / Qt 6, sr-vulkan-plugin-heif / libheif, sr-vulkan, etc.), see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
