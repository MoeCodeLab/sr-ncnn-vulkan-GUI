"""Generate release naming and Debian version metadata for GitHub Actions."""

from __future__ import annotations

import os
import re
from pathlib import Path

_VERSION_RE = re.compile(r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE)


def read_app_version(repo_root: Path | None = None) -> str:
    """Read ``__version__`` from ``src/sr_gui/version.py`` without importing Qt."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    version_file = root / "src" / "sr_gui" / "version.py"
    text = version_file.read_text(encoding="utf-8")
    match = _VERSION_RE.search(text)
    return match.group(1).strip() if match else "0.1.0"


def format_deb_version(tag: str, fallback_version: str, short_sha: str) -> str:
    """Convert a Git tag or dev build into a Debian-policy compliant version string."""
    raw = tag.strip()
    if raw:
        cleaned = raw[1:] if raw[:1] in ("v", "V") else raw
        cleaned = re.sub(r"[^0-9A-Za-z.+~-]", ".", cleaned)
        if cleaned and cleaned[0].isdigit():
            return cleaned
    base = re.sub(r"[^0-9A-Za-z.+~-]", ".", fallback_version.strip() or "0.1.0")
    if not base or not base[0].isdigit():
        base = "0.1.0"
    suffix = re.sub(r"[^0-9A-Za-z]", "", short_sha) or "0"
    return f"{base}~dev.{suffix}"


def build_metadata(
    event_name: str,
    ref: str,
    sha: str,
    *,
    app_version: str | None = None,
) -> dict[str, str]:
    """Compute package naming and release tag outputs for GitHub Actions."""
    short_sha = sha.strip()[:7] or "0000000"
    tag = ref[len("refs/tags/") :] if event_name == "push" and ref.startswith("refs/tags/") else ""
    prefix = f"sr-ncnn-vulkan-GUI_{tag}" if tag else f"sr-ncnn-vulkan-GUI_dev_{short_sha}"
    fallback_ver = app_version if app_version is not None else read_app_version()
    deb_version = format_deb_version(tag, fallback_ver, short_sha)
    return {
        "PACKAGE_PREFIX": prefix,
        "TAG_NAME": tag,
        "HEAD_SHA_SHORT": short_sha,
        "DEB_VERSION": deb_version,
    }


def main() -> int:
    """Write computed metadata key-value pairs to ``GITHUB_OUTPUT``."""
    metadata = build_metadata(
        os.environ.get("GITHUB_EVENT_NAME", ""),
        os.environ.get("GITHUB_REF", ""),
        os.environ.get("GITHUB_SHA", ""),
    )
    output_path = os.environ.get("GITHUB_OUTPUT", "")
    if output_path:
        with Path(output_path).open("a", encoding="utf-8") as handle:
            for key, value in metadata.items():
                handle.write(f"{key}={value}\n")
    else:
        for key, value in metadata.items():
            print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
