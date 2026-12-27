"""Cross-platform PyInstaller packaging script for SR GUI.

Compiles Qt translations via ``pyside6-lrelease`` / ``lrelease``, builds an
``--onedir --windowed`` bundle via PyInstaller (excluding model weights and
``ffmpeg`` per NG2), validates bundle contents, and verifies zero-Qt
``--smoke-test-model`` early dispatch on the built executable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

APP_BUNDLE_NAME = "SR-GUI"
TRANSLATION_NAMES: tuple[str, ...] = (
    "en_US",
    "zh_CN",
    "zh_TW",
    "ja_JP",
    "ko_KR",
    "ru_RU",
    "de_DE",
    "fr_FR",
    "es_ES",
    "pt_BR",
    "it_IT",
    "ar_SA",
)
THEME_ICON_NAMES: tuple[str, ...] = (
    "chevron_down.svg",
    "chevron_down_disabled.svg",
    "chevron_up.svg",
    "chevron_up_disabled.svg",
    "checkbox_unchecked.svg",
    "checkbox_checked.svg",
    "checkbox_disabled.svg",
)
LICENSE_FILE_NAMES: tuple[str, ...] = (
    "THIRD_PARTY_LICENSES.md",
    "LGPL-3.0.txt",
    "GPL-3.0.txt",
)
EXCLUDED_MODEL_PACKAGES: tuple[str, ...] = (
    "sr_vulkan_model_waifu2x",
    "sr_vulkan_model_realsr",
    "sr_vulkan_model_realcugan",
    "sr_vulkan_model_realesrgan",
)
EXCLUDED_QT_MODULES: tuple[str, ...] = (
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQml",
)
FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".param", ".bin"})
FORBIDDEN_FILENAMES: frozenset[str] = frozenset({"ffmpeg", "ffmpeg.exe", "ffprobe", "ffprobe.exe"})
FORBIDDEN_QT_FFMPEG_PREFIXES: tuple[str, ...] = (
    "avcodec",
    "libavcodec",
    "avformat",
    "libavformat",
    "avutil",
    "libavutil",
    "swresample",
    "libswresample",
    "swscale",
    "libswscale",
)
_CREATE_NO_WINDOW = 0x08000000


def _is_forbidden_qt_ffmpeg_binary(path: Path) -> bool:
    name_lower = path.name.lower()
    if "ffmpegmediaplugin" in name_lower:
        return True
    if any(name_lower.startswith(prefix) for prefix in FORBIDDEN_QT_FFMPEG_PREFIXES):
        if any(ext in name_lower for ext in (".dll", ".so", ".dylib")):
            return True
    return False


def strip_redundant_multimedia_binaries(dist_dir: Path) -> list[Path]:
    """Remove Qt's bundled FFmpeg multimedia plugin and av* libs (keep native QAudioSink)."""
    bundle_dir = dist_dir / APP_BUNDLE_NAME
    if sys.platform == "darwin" and (dist_dir / f"{APP_BUNDLE_NAME}.app").is_dir():
        bundle_dir = dist_dir / f"{APP_BUNDLE_NAME}.app"
    if not bundle_dir.is_dir():
        return []
    removed: list[Path] = []
    for path in list(bundle_dir.rglob("*")):
        if path.is_file() and _is_forbidden_qt_ffmpeg_binary(path):
            path.unlink()
            removed.append(path)
    return removed


def find_lrelease() -> Path:
    """Locate ``pyside6-lrelease`` (or fallback ``lrelease``) executable."""
    exe_dir = Path(sys.executable).resolve().parent
    candidates = [
        exe_dir / "pyside6-lrelease.exe",
        exe_dir / "pyside6-lrelease",
        exe_dir / "lrelease.exe",
        exe_dir / "lrelease",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    for tool_name in ("pyside6-lrelease", "lrelease"):
        found = shutil.which(tool_name)
        if found:
            return Path(found)

    raise RuntimeError("Could not locate pyside6-lrelease or lrelease on PATH")


def compile_translations(repo_root: Path) -> list[Path]:
    """Compile all supported ``.ts`` translation sources into ``.qm`` files."""
    lrelease = find_lrelease()
    i18n_dir = repo_root / "resources" / "i18n"
    compiled: list[Path] = []
    for name in TRANSLATION_NAMES:
        ts_path = i18n_dir / f"{name}.ts"
        qm_path = i18n_dir / f"{name}.qm"
        if not ts_path.is_file():
            raise FileNotFoundError(f"Missing translation source: {ts_path}")
        proc = subprocess.run(
            [str(lrelease), str(ts_path), "-qm", str(qm_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not qm_path.is_file():
            raise RuntimeError(
                f"lrelease failed for {ts_path} (rc={proc.returncode}): "
                f"{proc.stderr or proc.stdout}"
            )
        compiled.append(qm_path)
    return compiled


def _default_icon_path(repo_root: Path) -> Path | None:
    packaging_dir = repo_root / "resources" / "packaging"
    if sys.platform == "win32":
        candidate = packaging_dir / "app_icon.ico"
        return candidate if candidate.is_file() else None
    if sys.platform == "darwin":
        candidate = packaging_dir / "app_icon.icns"
        return candidate if candidate.is_file() else None
    return None


def _resolve_icon_path(repo_root: Path, icon_path: Path | None) -> Path | None:
    """Resolve an optional icon path to an absolute path for PyInstaller.

    PyInstaller evaluates relative ``icon`` paths inside the generated ``.spec``
    file relative to ``--specpath`` (here ``work_dir``), not ``cwd``. Resolving
    relative paths to absolute paths prevents ``BUNDLE`` / ``EXE`` from looking
    for icons inside ``build/pyinstaller/``.
    """
    if icon_path is None:
        default_icon = _default_icon_path(repo_root)
        return default_icon.resolve() if default_icon is not None else None
    if icon_path.is_absolute():
        candidate = icon_path
    elif icon_path.is_file():
        candidate = icon_path.resolve()
    else:
        candidate = (repo_root / icon_path).resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Icon file not found: {icon_path}")
    return candidate


def build_pyinstaller_command(
    repo_root: Path,
    qm_files: Sequence[Path],
    *,
    dist_dir: Path,
    work_dir: Path,
    target_architecture: str = "",
    strip: bool = False,
    icon_path: Path | None = None,
    add_binaries: Sequence[str] = (),
) -> list[str]:
    """Construct the cross-platform PyInstaller command line."""
    sep = os.pathsep
    repo_root = repo_root if repo_root.is_absolute() else repo_root.resolve()
    dist_dir = dist_dir if dist_dir.is_absolute() else dist_dir.resolve()
    work_dir = work_dir if work_dir.is_absolute() else work_dir.resolve()
    theme_src = repo_root / "resources" / "themes" / "app.qss.tmpl"
    theme_icons_dir = repo_root / "resources" / "themes" / "icons"
    licenses_dir = repo_root / "resources" / "licenses"
    app_icon_png = repo_root / "resources" / "packaging" / "app_icon.png"
    entry_script = repo_root / "src" / "sr_gui" / "__main__.py"

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        APP_BUNDLE_NAME,
        "--paths",
        str(repo_root / "src"),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--add-data",
        f"{theme_src}{sep}resources/themes",
        "--add-data",
        f"{theme_icons_dir}{sep}resources/themes/icons",
        "--add-data",
        f"{licenses_dir}{sep}resources/licenses",
        "--add-data",
        f"{app_icon_png}{sep}resources/packaging",
    ]
    if target_architecture:
        cmd.extend(["--target-architecture", target_architecture])
    if strip:
        cmd.append("--strip")
    resolved_icon = _resolve_icon_path(repo_root, icon_path)
    if resolved_icon is not None:
        cmd.extend(["--icon", str(resolved_icon)])
    for binary_spec in add_binaries:
        cmd.extend(["--add-binary", binary_spec])
    for qm_path in qm_files:
        abs_qm = qm_path if qm_path.is_absolute() else qm_path.resolve()
        cmd.extend(["--add-data", f"{abs_qm}{sep}resources/i18n"])

    cmd.extend(
        [
            "--collect-binaries",
            "sr_vulkan",
            "--hidden-import",
            "sr_vulkan.sr_vulkan",
            "--collect-binaries",
            "sr_vulkan_plugin_heif",
            "--collect-data",
            "sr_vulkan_plugin_heif",
            "--hidden-import",
            "sr_vulkan_plugin_heif",
        ]
    )

    # Override sr-vulkan's pyinstaller40 hook hidden imports so no models are bundled (NG2).
    for model_pkg in EXCLUDED_MODEL_PACKAGES:
        cmd.extend(["--exclude-module", model_pkg])
    for qt_mod in EXCLUDED_QT_MODULES:
        cmd.extend(["--exclude-module", qt_mod])

    cmd.append(str(entry_script))
    return cmd


def _locate_executable(dist_dir: Path) -> Path:
    if sys.platform == "win32":
        exe = dist_dir / APP_BUNDLE_NAME / f"{APP_BUNDLE_NAME}.exe"
    elif sys.platform == "darwin":
        app_bundle = dist_dir / f"{APP_BUNDLE_NAME}.app"
        exe = app_bundle / "Contents" / "MacOS" / APP_BUNDLE_NAME
        if not exe.is_file():
            exe = dist_dir / APP_BUNDLE_NAME / APP_BUNDLE_NAME
    else:
        exe = dist_dir / APP_BUNDLE_NAME / APP_BUNDLE_NAME
    if not exe.is_file():
        raise FileNotFoundError(f"Expected packaged executable not found: {exe}")
    return exe


def verify_bundle(dist_dir: Path) -> Path:
    """Validate required resources exist and no models or ffmpeg leaked into the bundle."""
    bundle_dir = dist_dir / APP_BUNDLE_NAME
    if sys.platform == "darwin" and (dist_dir / f"{APP_BUNDLE_NAME}.app").is_dir():
        bundle_dir = dist_dir / f"{APP_BUNDLE_NAME}.app"
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {bundle_dir}")

    exe_path = _locate_executable(dist_dir)

    required_rels = (
        Path("resources/themes/app.qss.tmpl"),
        *(
            Path(f"resources/themes/icons/{variant}/{icon_name}")
            for variant in ("light", "dark")
            for icon_name in THEME_ICON_NAMES
        ),
        *(Path(f"resources/licenses/{name}") for name in LICENSE_FILE_NAMES),
        Path("resources/packaging/app_icon.png"),
        *(Path(f"resources/i18n/{name}.qm") for name in TRANSLATION_NAMES),
    )
    all_files = [path for path in bundle_dir.rglob("*") if path.is_file()]
    rel_posix = {path.relative_to(bundle_dir).as_posix().lower() for path in all_files}
    for req in required_rels:
        req_str = req.as_posix().lower()
        if not any(rel.endswith(req_str) for rel in rel_posix):
            raise RuntimeError(f"Missing required resource in bundle: {req_str}")

    violations: list[str] = []
    for path in all_files:
        name_lower = path.name.lower()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(str(path.relative_to(bundle_dir)))
        elif name_lower in FORBIDDEN_FILENAMES:
            violations.append(str(path.relative_to(bundle_dir)))
        elif any(pkg in path.as_posix().lower() for pkg in EXCLUDED_MODEL_PACKAGES):
            violations.append(str(path.relative_to(bundle_dir)))
        elif _is_forbidden_qt_ffmpeg_binary(path):
            violations.append(str(path.relative_to(bundle_dir)))

    if violations:
        sample = "\n  - ".join(violations[:15])
        raise RuntimeError(f"Forbidden files found in bundle (NG2 violation):\n  - {sample}")

    return exe_path


def verify_frozen_smoke_dispatch(exe_path: Path, *, timeout_s: float = 30.0) -> None:
    """Verify the frozen executable handles ``--smoke-test-model`` without opening a GUI."""
    with tempfile.TemporaryDirectory(prefix="sr_gui_frozen_smoke_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        payload_path = tmp_root / "payload.json"
        result_path = tmp_root / "result.json"
        payload_path.write_text(
            json.dumps(
                {
                    "id": "pkg-smoke-check",
                    "model_dir": str(tmp_root),
                    "file_name": "nonexistent_model",
                    "engine": "realesrgan",
                    "scale": 2,
                    "prepadding": -1,
                    "noise": -1,
                }
            ),
            encoding="utf-8",
        )

        kwargs: dict[str, object] = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = _CREATE_NO_WINDOW

        proc = subprocess.run(
            [
                str(exe_path),
                "--smoke-test-model",
                str(payload_path),
                "--result-out",
                str(result_path),
            ],
            timeout=timeout_s,
            check=False,
            capture_output=True,
            text=True,
            **kwargs,  # type: ignore[arg-type]
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Frozen smoke-test dispatch failed (rc={proc.returncode}): "
                f"{proc.stderr or proc.stdout}"
            )
        if not result_path.is_file():
            raise RuntimeError("Frozen smoke-test dispatch did not produce result JSON")
        data = json.loads(result_path.read_text(encoding="utf-8"))
        for key in ("ok", "error_code", "error", "elapsed_ms"):
            if key not in data:
                raise RuntimeError(f"Frozen smoke-test result missing key {key!r}: {data}")
        if not isinstance(data["ok"], bool):
            raise RuntimeError(f"Frozen smoke-test result 'ok' is not bool: {data}")


def main(argv: Sequence[str] | None = None) -> int:
    """Compile translations, run PyInstaller, validate bundle, and smoke-test early dispatch."""
    parser = argparse.ArgumentParser(description="Build SR GUI standalone package.")
    parser.add_argument(
        "--skip-smoke-check",
        action="store_true",
        help="Skip invoking the packaged executable with --smoke-test-model.",
    )
    parser.add_argument(
        "--target-architecture",
        default="",
        help="Optional macOS target architecture passed to PyInstaller (e.g. universal2).",
    )
    parser.add_argument(
        "--strip",
        action="store_true",
        help="Pass --strip to PyInstaller (macOS/Linux).",
    )
    parser.add_argument(
        "--icon",
        type=Path,
        default=None,
        help="Optional path to platform application icon (.ico / .icns).",
    )
    parser.add_argument(
        "--add-binary",
        action="append",
        default=[],
        help="Additional PyInstaller --add-binary spec (repeatable).",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=None,
        help="Optional output dist directory (defaults to <repo>/dist).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Optional PyInstaller work directory (defaults to <repo>/build/pyinstaller).",
    )
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    repo_root = Path(__file__).resolve().parents[1]
    dist_dir = args.dist_dir if args.dist_dir is not None else repo_root / "dist"
    work_dir = args.work_dir if args.work_dir is not None else repo_root / "build" / "pyinstaller"

    print("[1/4] Compiling Qt translations...")
    qm_files = compile_translations(repo_root)
    print(f"      Compiled: {', '.join(p.name for p in qm_files)}")

    print("[2/4] Running PyInstaller...")
    cmd = build_pyinstaller_command(
        repo_root,
        qm_files,
        dist_dir=dist_dir,
        work_dir=work_dir,
        target_architecture=args.target_architecture,
        strip=args.strip,
        icon_path=args.icon,
        add_binaries=args.add_binary,
    )
    proc = subprocess.run(cmd, cwd=repo_root, check=False)
    if proc.returncode != 0:
        print(f"PyInstaller failed with exit code {proc.returncode}", file=sys.stderr)
        return proc.returncode

    stripped = strip_redundant_multimedia_binaries(dist_dir)
    if stripped:
        print(f"      Stripped {len(stripped)} redundant Qt FFmpeg multimedia binaries.")

    print("[3/4] Verifying bundle contents (NG2 & resources)...")
    exe_path = verify_bundle(dist_dir)
    print(f"      Verified executable: {exe_path}")

    if not args.skip_smoke_check:
        print("[4/4] Verifying frozen --smoke-test-model early dispatch...")
        verify_frozen_smoke_dispatch(exe_path)
        print("      Frozen early-dispatch smoke check PASSED.")
    else:
        print("[4/4] Skipped frozen smoke-test dispatch check.")

    print("Build completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
