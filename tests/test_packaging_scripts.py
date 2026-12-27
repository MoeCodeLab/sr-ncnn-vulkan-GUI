"""Unit tests for release metadata and cross-platform packaging helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, filename: str) -> Any:
    script_path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_metadata_tag_and_dev_builds() -> None:
    mod = _load_script_module("release_metadata", "release_metadata.py")

    tag_meta = mod.build_metadata(
        "push", "refs/tags/v1.2.3", "abcdef1234567890", app_version="0.1.0"
    )
    assert tag_meta == {
        "PACKAGE_PREFIX": "SR-GUI_v1.2.3",
        "TAG_NAME": "v1.2.3",
        "HEAD_SHA_SHORT": "abcdef1",
        "DEB_VERSION": "1.2.3",
    }

    dev_meta = mod.build_metadata(
        "workflow_dispatch", "refs/heads/main", "1234567890abcdef", app_version="0.2.0"
    )
    assert dev_meta == {
        "PACKAGE_PREFIX": "SR-GUI_dev_1234567",
        "TAG_NAME": "",
        "HEAD_SHA_SHORT": "1234567",
        "DEB_VERSION": "0.2.0~dev.1234567",
    }

    non_numeric_tag = mod.format_deb_version("nightly", "0.3.0", "deadbeef")
    assert non_numeric_tag == "0.3.0~dev.deadbeef"
    assert mod.read_app_version(REPO_ROOT)


def test_build_pyinstaller_command_supports_platform_flags(tmp_path: Path) -> None:
    mod = _load_script_module("build_package", "build_package.py")
    icon_file = tmp_path / "app.ico"
    icon_file.write_bytes(b"icon")
    qm_file = tmp_path / "en_US.qm"
    qm_file.write_bytes(b"qm")

    cmd = mod.build_pyinstaller_command(
        REPO_ROOT,
        [qm_file],
        dist_dir=tmp_path / "dist",
        work_dir=tmp_path / "work",
        target_architecture="universal2",
        strip=True,
        icon_path=icon_file,
        add_binaries=["msvcp140.dll;.", "vcomp140.dll;."],
    )
    assert "--target-architecture" in cmd
    assert "universal2" in cmd
    assert "--strip" in cmd
    assert "--icon" in cmd
    assert str(icon_file) in cmd
    assert cmd.count("--add-binary") == 2
    assert "msvcp140.dll;." in cmd
    assert "vcomp140.dll;." in cmd
    assert "sr_vulkan_plugin_heif" in cmd
    assert any("resources/licenses" in arg for arg in cmd)
    for excluded in mod.EXCLUDED_MODEL_PACKAGES:
        assert excluded in cmd


def test_build_pyinstaller_command_resolves_relative_icon_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module("build_package", "build_package.py")
    qm_file = tmp_path / "en_US.qm"
    qm_file.write_bytes(b"qm")
    monkeypatch.chdir(tmp_path)

    cmd = mod.build_pyinstaller_command(
        REPO_ROOT,
        [qm_file],
        dist_dir=tmp_path / "dist",
        work_dir=tmp_path / "build" / "pyinstaller",
        icon_path=Path("resources/packaging/app_icon.icns"),
    )
    icon_arg = Path(cmd[cmd.index("--icon") + 1])
    assert icon_arg.is_absolute()
    assert icon_arg == (REPO_ROOT / "resources" / "packaging" / "app_icon.icns").resolve()

    with pytest.raises(FileNotFoundError):
        mod.build_pyinstaller_command(
            REPO_ROOT,
            [qm_file],
            dist_dir=tmp_path / "dist",
            work_dir=tmp_path / "work",
            icon_path=Path("resources/packaging/does_not_exist.icns"),
        )


def test_packaging_assets_and_workflows_exist() -> None:
    required = (
        REPO_ROOT / ".github" / "workflows" / "CI.yml",
        REPO_ROOT / ".github" / "workflows" / "release.yml",
        REPO_ROOT / "THIRD_PARTY_LICENSES.md",
        REPO_ROOT / "resources" / "licenses" / "THIRD_PARTY_LICENSES.md",
        REPO_ROOT / "resources" / "licenses" / "LGPL-3.0.txt",
        REPO_ROOT / "resources" / "licenses" / "GPL-3.0.txt",
        REPO_ROOT / "resources" / "packaging" / "app_icon.png",
        REPO_ROOT / "resources" / "packaging" / "app_icon.ico",
        REPO_ROOT / "resources" / "packaging" / "app_icon.icns",
        REPO_ROOT / "resources" / "packaging" / "appimage" / "AppRun",
        REPO_ROOT / "resources" / "packaging" / "appimage" / "SR-GUI.desktop",
        REPO_ROOT / "resources" / "packaging" / "ubuntu" / "DEBIAN" / "control.in",
        REPO_ROOT / "resources" / "packaging" / "ubuntu" / "DEBIAN" / "postinst",
        REPO_ROOT / "resources" / "packaging" / "ubuntu" / "DEBIAN" / "postrm",
        REPO_ROOT / "resources" / "packaging" / "ubuntu" / "SR-GUI.desktop",
    )
    for path in required:
        assert path.is_file(), f"Missing packaging asset: {path}"

    ci_text = (REPO_ROOT / ".github" / "workflows" / "CI.yml").read_text(encoding="utf-8")
    rel_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "glibc2.28" not in ci_text
    assert "glibc2.28" not in rel_text
    assert "deepin" not in ci_text
    assert "deepin" not in rel_text
