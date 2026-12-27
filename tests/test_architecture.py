from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "sr_gui"

ALLOWED_SR_VULKAN_FILES = {
    (SRC_ROOT / "infra" / "sr_adapter.py").resolve(),
    (SRC_ROOT / "infra" / "media_gateway.py").resolve(),
    (SRC_ROOT / "infra" / "model_smoke_test.py").resolve(),
    (SRC_ROOT / "infra" / "video_pipeline.py").resolve(),
}

STDLIB_MODULES = sys.stdlib_module_names


def _extract_imported_roots(py_file: Path) -> set[tuple[str, int]]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: set[tuple[str, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add((alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                imports.add((node.module, node.lineno))
            elif node.level > 0:
                mod = f".{node.module}" if node.module else "."
                imports.add((mod, node.lineno))
    return imports


def _iter_py_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.rglob("*.py"))


def test_no_pyside6_in_non_ui_layers() -> None:
    targets = [
        *_iter_py_files(SRC_ROOT / "domain"),
        *_iter_py_files(SRC_ROOT / "core"),
        *_iter_py_files(SRC_ROOT / "infra"),
        SRC_ROOT / "__main__.py",
    ]
    violations: list[str] = []
    for path in targets:
        for module, lineno in _extract_imported_roots(path):
            if module == "PySide6" or module.startswith("PySide6."):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno} imports {module}")
    assert not violations, "Forbidden PySide6 imports:\n" + "\n".join(violations)


def test_sr_vulkan_imports_restricted_to_three_infra_files() -> None:
    violations: list[str] = []
    for path in _iter_py_files(SRC_ROOT):
        resolved = path.resolve()
        for module, lineno in _extract_imported_roots(path):
            if module == "sr_vulkan" or module.startswith("sr_vulkan."):
                if resolved not in ALLOWED_SR_VULKAN_FILES:
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno} imports {module}")
    assert not violations, "Forbidden sr_vulkan imports:\n" + "\n".join(violations)


def test_domain_imports_only_stdlib_and_domain() -> None:
    violations: list[str] = []
    for path in _iter_py_files(SRC_ROOT / "domain"):
        for module, lineno in _extract_imported_roots(path):
            if module.startswith("."):
                continue
            root = module.split(".", 1)[0]
            if module == "sr_gui.domain" or module.startswith("sr_gui.domain."):
                continue
            if root in STDLIB_MODULES:
                continue
            violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno} imports {module}")
    assert not violations, "Forbidden domain imports:\n" + "\n".join(violations)


def test_no_pillow_in_src() -> None:
    violations: list[str] = []
    for path in _iter_py_files(SRC_ROOT):
        for module, lineno in _extract_imported_roots(path):
            if module == "PIL" or module.startswith("PIL."):
                violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno} imports {module}")
    assert not violations, "Forbidden Pillow imports in runtime src:\n" + "\n".join(violations)
