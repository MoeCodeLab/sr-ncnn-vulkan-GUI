# Third-Party Open Source Licenses

SR GUI is licensed under the **BSD 3-Clause License** (see `LICENSE`).
Binary distributions of SR GUI dynamically link against or bundle the following
third-party open-source components:

---

## Qt 6 / PySide6 (Qt for Python)

- **License**: GNU Lesser General Public License v3.0 (`LGPL-3.0-only`)
- **Copyright**: Copyright (C) The Qt Company Ltd. and other contributors
- **Website**: https://www.qt.io/
- **Source Code**:
  - Qt Open Source Downloads: https://www.qt.io/download-open-source
  - PySide6 (Qt for Python): https://code.qt.io/cgit/pyside/pyside-setup.git/

### LGPL v3 Compliance Notice

This application dynamically links to unmodified Qt 6 and PySide6 shared libraries
(`.dll` / `.dylib` / `.so`) under the terms of the GNU Lesser General Public
License version 3 (LGPL v3). Users are permitted to replace or relink the bundled
Qt / PySide6 shared libraries with compatible versions in the application bundle
directory.

The complete texts of the **GNU Lesser General Public License v3.0** and the
**GNU General Public License v3.0** are included alongside this notice in:
- `resources/licenses/LGPL-3.0.txt`
- `resources/licenses/GPL-3.0.txt`

---

## sr-vulkan-plugin-heif / libheif

- **License**: GNU Lesser General Public License v3.0 or later (`LGPL-3.0-or-later`)
- **Upstream Projects**:
  - libheif: https://github.com/strukturag/libheif
  - sr-vulkan: https://github.com/MoeCodeLab/sr-vulkan

This optional HEIF/HEIC image decoder plugin is loaded dynamically at runtime via
its shared library under the terms of the GNU LGPL v3+.

---

## sr-vulkan

- **License**: MIT License
- **Upstream Project**: https://github.com/MoeCodeLab/sr-vulkan

Provides the ncnn/Vulkan super-resolution inference engine and built-in image
codecs (JPEG, PNG, APNG, BMP, WebP, GIF, JPEG XL, AVIF, TIFF, JPEG 2000, ICO,
CUR, TGA, PNM, PSD).

---

## External Optional Tools (Not Bundled)

- **FFmpeg / FFprobe** (LGPL/GPL depending on user's build) — optional, provided
  by the user for video super-resolution and fallback video preview.
- **libmpv** (LGPL/GPL depending on user's build) — optional, provided by the
  user for hardware-accelerated single-video playback.
- **Super-Resolution Model Weights** — downloaded separately on demand from
  https://github.com/MoeCodeLab/sr-ncnn-vulkan-models.
