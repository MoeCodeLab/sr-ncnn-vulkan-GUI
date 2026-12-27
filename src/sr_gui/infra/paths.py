"""Cross-platform standard application directory resolution using stdlib only."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from sr_gui.version import APP_NAME, ORG_NAME


@dataclass(frozen=True)
class AppPaths:
    """Resolved OS-standard writable directories and read-only resource path."""

    config_dir: Path
    data_dir: Path
    video_work_dir: Path
    resources_dir: Path

    @property
    def settings_file(self) -> Path:
        """Path to ``settings.json``."""
        return self.config_dir / "settings.json"

    @property
    def custom_models_file(self) -> Path:
        """Path to ``custom_models.json``."""
        return self.config_dir / "custom_models.json"

    @property
    def db_file(self) -> Path:
        """Path to ``tasks.db``."""
        return self.data_dir / "tasks.db"

    @property
    def model_manifest_cache_file(self) -> Path:
        """Path to cached remote ``manifest.json`` payload and ETag metadata."""
        return self.data_dir / "model_manifest_cache.json"

    @property
    def model_checksum_state_file(self) -> Path:
        """Path to cached local model file checksum state."""
        return self.data_dir / "model_checksum_state.json"

    @property
    def lock_file(self) -> Path:
        """Path to single-instance lock file ``sr_gui.lock``."""
        return self.data_dir / "sr_gui.lock"

    @property
    def logs_dir(self) -> Path:
        """Directory containing rotating log files."""
        return self.data_dir / "logs"

    @property
    def log_file(self) -> Path:
        """Path to primary log file ``sr_gui.log``."""
        return self.logs_dir / "sr_gui.log"

    @property
    def theme_template_file(self) -> Path:
        """Path to the single QSS theme template."""
        return self.resources_dir / "themes" / "app.qss.tmpl"

    @property
    def i18n_dir(self) -> Path:
        """Directory containing Qt translation source/compiled files."""
        return self.resources_dir / "i18n"

    @property
    def licenses_dir(self) -> Path:
        """Directory containing bundled third-party license notices and full texts."""
        return self.resources_dir / "licenses"

    @property
    def app_icon_file(self) -> Path:
        """Path to the bundled application icon PNG."""
        return self.resources_dir / "packaging" / "app_icon.png"

    def ensure_dirs(self) -> None:
        """Create writable application directories if they do not exist."""
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.video_work_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def resolve(cls) -> AppPaths:
        """Resolve standard paths for the current OS and execution mode."""
        is_frozen = bool(getattr(sys, "frozen", False))
        meipass = getattr(sys, "_MEIPASS", None)
        return cls.for_platform(
            platform=sys.platform,
            env=os.environ,
            home=Path.home(),
            frozen=is_frozen,
            meipass=Path(meipass) if meipass else None,
        )

    @classmethod
    def for_platform(
        cls,
        *,
        platform: str,
        env: Mapping[str, str],
        home: Path,
        frozen: bool = False,
        meipass: Path | None = None,
        org_name: str = ORG_NAME,
        app_name: str = APP_NAME,
    ) -> AppPaths:
        """Resolve paths deterministically for a specified platform and environment."""
        if platform == "win32":
            appdata = env.get("APPDATA") or str(home / "AppData" / "Roaming")
            local_appdata = env.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
            config_dir = Path(appdata) / org_name / app_name
            data_dir = Path(local_appdata) / org_name / app_name
            video_work_dir = data_dir / "cache" / "video_work"
        elif platform == "darwin":
            support_dir = home / "Library" / "Application Support" / org_name / app_name
            config_dir = support_dir
            data_dir = support_dir
            video_work_dir = home / "Library" / "Caches" / org_name / app_name / "video_work"
        else:
            xdg_config = env.get("XDG_CONFIG_HOME")
            xdg_data = env.get("XDG_DATA_HOME")
            xdg_cache = env.get("XDG_CACHE_HOME")
            config_base = Path(xdg_config) if xdg_config else home / ".config"
            data_base = Path(xdg_data) if xdg_data else home / ".local" / "share"
            cache_base = Path(xdg_cache) if xdg_cache else home / ".cache"
            config_dir = config_base / org_name / app_name
            data_dir = data_base / org_name / app_name
            video_work_dir = cache_base / org_name / app_name / "video_work"

        if frozen and meipass is not None:
            resources_dir = meipass / "resources"
        else:
            # src/sr_gui/infra/paths.py -> repo root
            resources_dir = Path(__file__).resolve().parents[3] / "resources"

        return cls(
            config_dir=config_dir,
            data_dir=data_dir,
            video_work_dir=video_work_dir,
            resources_dir=resources_dir,
        )
