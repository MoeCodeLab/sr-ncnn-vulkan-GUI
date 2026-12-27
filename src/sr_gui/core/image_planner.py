"""Pure-path batch image pre-flight scanner and conflict disambiguator."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sr_gui.domain.errors import DomainError
from sr_gui.domain.jobs import ConflictPolicy, ImageItemStatus

SUPPORTED_IMAGE_INPUT_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".avif",
    ".bmp",
    ".gif",
    ".apng",
    ".jxl",
    ".tif",
    ".tiff",
    ".jp2",
    ".j2k",
    ".ico",
    ".tga",
    ".heic",
    ".heif",
    ".cur",
    ".pnm",
    ".pbm",
    ".pgm",
    ".ppm",
    ".psd",
)

READ_ONLY_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".heic",
        ".heif",
        ".cur",
        ".pnm",
        ".pbm",
        ".pgm",
        ".ppm",
        ".psd",
    }
)

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(SUPPORTED_IMAGE_INPUT_EXTENSIONS)

SUPPORTED_IMAGE_OUTPUT_FORMATS: tuple[str, ...] = (
    "png",
    "jpg",
    "webp",
    "gif",
    "avif",
    "bmp",
    "jxl",
    "apng",
    "tiff",
    "jp2",
    "j2k",
    "ico",
    "tga",
)

STATIC_IMAGE_OUTPUT_FORMATS: frozenset[str] = frozenset(
    {
        "jpg",
        "jpeg",
        "png",
        "bmp",
        "tiff",
        "tif",
        "jp2",
        "j2k",
        "ico",
        "tga",
    }
)


def build_image_file_filter(*, include_all_files: bool = False) -> str:
    """Build a Qt file-dialog filter covering all supported image input extensions."""
    patterns = " ".join(f"*{ext}" for ext in SUPPORTED_IMAGE_INPUT_EXTENSIONS)
    base = f"Images ({patterns})"
    return f"{base};;All Files (*.*)" if include_all_files else base


@dataclass(frozen=True)
class PlannedImageItem:
    """Single planned source-to-destination mapping emitted by ``ImagePlanner``."""

    src_path: str
    dst_path: str
    status: ImageItemStatus


@dataclass(frozen=True)
class ImagePlanResult:
    """Complete pre-flight plan produced without opening image file contents."""

    output_root: str
    items: tuple[PlannedImageItem, ...]
    pending_count: int
    skipped_count: int


def _normalize_key(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _is_nested_inside(candidate: str, parent: str) -> bool:
    norm_cand = os.path.normcase(os.path.normpath(candidate))
    norm_parent = os.path.normcase(os.path.normpath(parent))
    if norm_cand == norm_parent:
        return True
    try:
        return os.path.commonpath([norm_cand, norm_parent]) == norm_parent
    except ValueError:
        return False


def _resolve_target_extension(
    src_path: Path,
    output_format: str,
    *,
    avif_encode_supported: bool = True,
) -> str:
    fmt = output_format.strip().lower()
    if not fmt or fmt == "auto":
        src_ext = src_path.suffix.lower()
        # Upstream sr-vulkan decodes read-only formats (HEIF/HEIC, CUR, PNM/PBM/PGM/PPM, PSD)
        # and encodes auto output as PNG.
        if src_ext in READ_ONLY_IMAGE_EXTENSIONS:
            return ".png"
        # Upstream sr-vulkan encodes AVIF as WebP when built without AVIF encode support.
        if src_ext == ".avif" and not avif_encode_supported:
            return ".webp"
        return src_ext
    return f".{fmt}"


def default_output_root_for_files(input_paths: Sequence[str | Path]) -> Path:
    """Compute default sibling ``<dir>_sr`` output directory for loose input files."""
    if not input_paths:
        raise ValueError("input_paths must not be empty")
    first = Path(input_paths[0]).resolve()
    parent = first.parent
    return parent.parent / f"{parent.name}_sr"


class ImagePlanner:
    """Zero-content-read directory scanner and conflict-resolving path planner."""

    def _scan_directory(
        self,
        input_root: Path,
        output_real: str,
        *,
        recursive: bool,
    ) -> list[tuple[Path, Path]]:
        """Yield ``(src_file, relative_path)`` using ``os.scandir`` with symlink-cycle guard."""
        root_real = os.path.realpath(str(input_root))
        visited_dirs: set[str] = set()
        results: list[tuple[Path, Path]] = []

        def _walk(current_dir: Path, rel_prefix: Path) -> None:
            real_dir = os.path.realpath(str(current_dir))
            if real_dir in visited_dirs:
                return
            visited_dirs.add(real_dir)

            try:
                entries = sorted(os.scandir(current_dir), key=lambda e: e.name.lower())
            except OSError:
                return

            for entry in entries:
                entry_path = Path(entry.path)
                try:
                    is_dir = entry.is_dir(follow_symlinks=True)
                    is_file = entry.is_file(follow_symlinks=True)
                except OSError:
                    continue

                if is_dir:
                    if not recursive:
                        continue
                    child_real = os.path.realpath(entry.path)
                    if _is_nested_inside(child_real, output_real):
                        continue
                    _walk(entry_path, rel_prefix / entry.name)
                elif is_file and entry_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    results.append((entry_path, rel_prefix / entry.name))

        _walk(input_root, Path())
        if not visited_dirs or root_real not in visited_dirs:
            return []
        return results

    def _disambiguate(
        self,
        candidate: Path,
        policy: ConflictPolicy,
        claimed: set[str],
    ) -> tuple[Path, ImageItemStatus]:
        key = _normalize_key(candidate)
        exists = key in claimed or candidate.exists()
        if not exists:
            claimed.add(key)
            return candidate, ImageItemStatus.PENDING

        if policy == ConflictPolicy.SKIP:
            claimed.add(key)
            return candidate, ImageItemStatus.SKIPPED

        if policy == ConflictPolicy.OVERWRITE:
            claimed.add(key)
            return candidate, ImageItemStatus.PENDING

        # ConflictPolicy.RENAME -> <stem>_1.<ext>, <stem>_2.<ext>, ...
        stem = candidate.stem
        suffix = candidate.suffix
        parent = candidate.parent
        counter = 1
        while True:
            renamed = parent / f"{stem}_{counter}{suffix}"
            renamed_key = _normalize_key(renamed)
            if renamed_key not in claimed and not renamed.exists():
                claimed.add(renamed_key)
                return renamed, ImageItemStatus.PENDING
            counter += 1

    def plan(
        self,
        *,
        input_root: str | Path | None,
        input_paths: Sequence[str | Path],
        output_root: str | Path | None,
        output_format: str = "auto",
        recursive: bool = True,
        conflict_policy: ConflictPolicy = ConflictPolicy.SKIP,
        avif_encode_supported: bool = True,
    ) -> ImagePlanResult:
        """Build a complete batch image plan with conflict resolution."""
        if input_root is not None:
            root_path = Path(input_root)
            if not root_path.is_dir():
                raise DomainError(
                    f"Input directory does not exist: {root_path}",
                    code="invalid_input_dir",
                )
            out_path = (
                Path(output_root) if output_root else root_path.parent / f"{root_path.name}_sr"
            )
            root_real = os.path.realpath(str(root_path))
            out_real = os.path.realpath(str(out_path))
            if os.path.normcase(root_real) == os.path.normcase(out_real):
                raise DomainError(
                    "Output directory must be different from input directory",
                    code="same_input_output_dir",
                )
            discovered = self._scan_directory(root_path, out_real, recursive=recursive)
        else:
            if not input_paths:
                return ImagePlanResult(
                    output_root=str(output_root or ""),
                    items=(),
                    pending_count=0,
                    skipped_count=0,
                )
            out_path = (
                Path(output_root) if output_root else default_output_root_for_files(input_paths)
            )
            discovered = []
            for raw in input_paths:
                p = Path(raw)
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    discovered.append((p, Path(p.name)))

        claimed: set[str] = set()
        planned: list[PlannedImageItem] = []
        pending_count = 0
        skipped_count = 0

        for src_path, rel_path in discovered:
            target_ext = _resolve_target_extension(
                src_path,
                output_format,
                avif_encode_supported=avif_encode_supported,
            )
            raw_dst = (out_path / rel_path).with_suffix(target_ext)
            final_dst, status = self._disambiguate(raw_dst, conflict_policy, claimed)
            planned.append(
                PlannedImageItem(
                    src_path=str(src_path),
                    dst_path=str(final_dst),
                    status=status,
                )
            )
            if status == ImageItemStatus.SKIPPED:
                skipped_count += 1
            else:
                pending_count += 1

        return ImagePlanResult(
            output_root=str(out_path),
            items=tuple(planned),
            pending_count=pending_count,
            skipped_count=skipped_count,
        )
