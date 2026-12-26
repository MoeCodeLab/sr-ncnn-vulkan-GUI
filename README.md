# sr-ncnn-vulkan-GUI

Cross-platform (Windows / macOS / Linux) PySide6 desktop application for offline batch image and video super-resolution, before/after comparison, and custom model management powered by `sr-vulkan` (`>= 3.1.0`).

## External Dependencies (Not Bundled)

This application does **not** bundle model weights or FFmpeg binaries:

- **Models**: Download from [MoeCodeLab/sr-ncnn-vulkan-models](https://github.com/MoeCodeLab/sr-ncnn-vulkan-models) and configure `models_dir` in Settings.
- **FFmpeg / FFprobe**: Required only for video super-resolution (image super-resolution and comparison work without FFmpeg). Configure `ffmpeg_dir` in Settings or ensure `ffmpeg` / `ffprobe` are on `PATH`.

## Development Setup

```bash
# Install upstream sr-vulkan (>= 3.1.0)
pip install -e ../sr-vulkan --no-build-isolation

# Install this project with development dependencies
pip install -e ".[dev]"
```

> **Note**: If a pre-built `sr-vulkan >= 3.1.0` binary is already installed in your system Python, you can create the virtual environment with `--system-site-packages` and run `pip install -e ".[dev]"` to avoid recompiling the C++ extension.

## Verification & Quality Checks

```bash
# Run tests
pytest -v tests/test_architecture.py tests/test_repository_and_recovery.py tests/test_infra_adapters.py

# Lint & formatting
ruff check src tests
ruff format --check src tests

# Type checking
mypy src/sr_gui
```

## Packaging

```bash
python scripts/build_package.py
```

See [doc/designs/sr-ncnn-vulkan-gui.md](doc/designs/sr-ncnn-vulkan-gui.md) for full architecture and roadmap details.
