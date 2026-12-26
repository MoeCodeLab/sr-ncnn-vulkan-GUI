"""Fuse separate macOS x86_64 and arm64 wheels into a universal2 wheel."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from delocate import fuse
from wheel_filename import parse_wheel_filename

_AMD64_PLATFORMS: tuple[str, ...] = ("macosx_11_0_x86_64", "macosx_10_15_x86_64")
_ARM64_PLATFORMS: tuple[str, ...] = ("macosx_11_0_arm64",)


def _download_wheel(
    requirement: str,
    platforms: Sequence[str],
    dest_dir: Path,
) -> Path:
    before = set(dest_dir.glob("*.whl"))
    last_error: subprocess.CalledProcessError | None = None
    for platform in platforms:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "--no-deps",
            "--platform",
            platform,
            requirement,
            "-d",
            str(dest_dir),
        ]
        try:
            subprocess.check_call(cmd)
        except subprocess.CalledProcessError as exc:
            last_error = exc
            continue
        created = sorted(set(dest_dir.glob("*.whl")) - before)
        if created:
            return created[0]
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to download wheel for {requirement} on {platforms}")


def build_universal2_wheel(
    package: str,
    *,
    version: str = "",
    out_dir: Path = Path("."),
) -> Path:
    """Download x86_64 and arm64 wheels for ``package`` and fuse them into universal2."""
    requirement = f"{package}=={version}" if version else package
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sr_gui_u2_") as tmp_name:
        tmp_dir = Path(tmp_name)
        amd64_whl = _download_wheel(requirement, _AMD64_PLATFORMS, tmp_dir)
        arm64_whl = _download_wheel(requirement, _ARM64_PLATFORMS, tmp_dir)

        parsed = parse_wheel_filename(amd64_whl.name)
        u2_name = (
            f"{parsed.project}-{parsed.version}-"
            f"{parsed.python_tags[0]}-{parsed.abi_tags[0]}-macosx_11_0_universal2.whl"
        )
        u2_path = out_dir / u2_name
        fuse.fuse_wheels(str(amd64_whl), str(arm64_whl), str(u2_path))
        print(f"Successfully created universal2 wheel: {u2_path}")
        return u2_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building a universal2 wheel from PyPI binary wheels."""
    parser = argparse.ArgumentParser(description="Fuse macOS x86_64 and arm64 wheels.")
    parser.add_argument("package", help="PyPI package name (e.g. Pillow).")
    parser.add_argument("version", nargs="?", default="", help="Optional exact version.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="Output directory for the fused universal2 wheel.",
    )
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    build_universal2_wheel(args.package, version=args.version, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
