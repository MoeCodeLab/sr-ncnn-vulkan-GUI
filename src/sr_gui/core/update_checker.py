"""GitHub latest-release update checker using an injected ``HttpTransport``."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from sr_gui.core.config_store import ConfigStore
from sr_gui.domain.models import HttpTransport, ReleaseInfo
from sr_gui.version import RELEASES_API_URL, REPO_URL, __version__

ALLOWED_RELEASE_URL_PREFIX = f"{REPO_URL}/"
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)")

UpdateStatus = Literal["update_available", "up_to_date", "error", "suppressed"]


def parse_semver(version_str: str) -> tuple[int, int, int] | None:
    """Parse ``vX.Y.Z`` or ``X.Y.Z`` into a 3-tuple of integers."""
    match = _SEMVER_RE.match(version_str.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if ``latest`` represents a strictly newer SemVer than ``current``."""
    latest_parsed = parse_semver(latest)
    current_parsed = parse_semver(current)
    if latest_parsed is None or current_parsed is None:
        return False
    return latest_parsed > current_parsed


def is_allowed_release_url(url: str) -> bool:
    """Return True if ``url`` points to the official repository release pages."""
    return url.startswith(ALLOWED_RELEASE_URL_PREFIX)


def _get_header_ci(headers: dict[str, str], name: str) -> str:
    lower = name.lower()
    for key, val in headers.items():
        if key.lower() == lower:
            return val
    return ""


@dataclass(frozen=True)
class UpdateCheckResult:
    """Outcome of checking the GitHub latest stable release endpoint."""

    status: UpdateStatus
    release: ReleaseInfo | None = None
    error: str = ""
    etag: str = ""


class UpdateChecker:
    """Checks GitHub Releases for a newer stable version with ETag caching."""

    def __init__(
        self,
        transport: HttpTransport,
        config_store: ConfigStore,
        *,
        current_version: str = __version__,
        api_url: str = RELEASES_API_URL,
    ) -> None:
        self._transport = transport
        self._config_store = config_store
        self._current_version = current_version
        self._api_url = api_url

    def check(self, *, manual: bool = False, timeout_s: float = 10.0) -> UpdateCheckResult:
        """Query the latest official release, suppressing errors on startup checks."""
        settings = self._config_store.get_settings()
        headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"sr-ncnn-vulkan-GUI/{self._current_version}",
        }
        if settings.update_etag:
            headers["If-None-Match"] = settings.update_etag

        try:
            response = self._transport.get(self._api_url, headers=headers, timeout_s=timeout_s)
        except Exception as exc:
            msg = f"Update check failed: {exc}"
            return UpdateCheckResult(
                status="error" if manual else "suppressed",
                error=msg,
            )

        if response.error or response.status_code == 0:
            msg = response.error or "Network error during update check"
            return UpdateCheckResult(
                status="error" if manual else "suppressed",
                error=msg,
            )

        if response.status_code in (304, 404):
            return UpdateCheckResult(status="up_to_date", etag=settings.update_etag)

        if response.status_code >= 400:
            msg = f"GitHub API returned HTTP {response.status_code}"
            return UpdateCheckResult(
                status="error" if manual else "suppressed",
                error=msg,
            )

        new_etag = _get_header_ci(response.headers, "ETag")
        if new_etag and new_etag != settings.update_etag:
            self._config_store.update_settings(update_etag=new_etag)

        try:
            payload = json.loads(response.body.decode("utf-8"))
        except Exception as exc:
            return UpdateCheckResult(
                status="error" if manual else "suppressed",
                error=f"Invalid JSON from GitHub API: {exc}",
            )

        if not isinstance(payload, dict):
            return UpdateCheckResult(
                status="error" if manual else "suppressed",
                error="Unexpected GitHub API response format",
            )

        if payload.get("draft") or payload.get("prerelease"):
            return UpdateCheckResult(status="up_to_date", etag=new_etag or settings.update_etag)

        tag_name = str(payload.get("tag_name", "") or "")
        html_url = str(payload.get("html_url", "") or "")
        if not is_allowed_release_url(html_url):
            return UpdateCheckResult(
                status="error" if manual else "suppressed",
                error="Blocked untrusted release URL",
            )

        normalized_ver = tag_name.lstrip("vV")
        release = ReleaseInfo(
            tag_name=tag_name,
            version=normalized_ver,
            html_url=html_url,
            body=str(payload.get("body", "") or ""),
            published_at=str(payload.get("published_at", "") or ""),
            etag=new_etag or settings.update_etag,
        )
        if is_newer_version(tag_name, self._current_version):
            return UpdateCheckResult(
                status="update_available",
                release=release,
                etag=release.etag,
            )
        return UpdateCheckResult(status="up_to_date", release=release, etag=release.etag)
