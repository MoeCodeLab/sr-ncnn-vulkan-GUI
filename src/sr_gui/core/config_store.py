"""Thread-safe typed configuration store for settings and custom models."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from sr_gui.domain.models import CustomModelSpec, EngineInitConfig
from sr_gui.infra.paths import AppPaths

logger = logging.getLogger("sr_gui.core.config_store")

CONFIG_VERSION = 1
CUSTOM_MODELS_SCHEMA_VERSION = 1

ThemeMode = Literal["system", "light", "dark"]
LocaleCode = Literal[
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
]
LanguageCode = Literal[
    "auto",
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
]
ProxyMode = Literal["system", "http", "socks5", "none"]
CloseBehavior = Literal["ask", "minimize", "exit"]

SUPPORTED_LOCALES: tuple[LocaleCode, ...] = (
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
DEFAULT_LANGUAGE: LanguageCode = "auto"
FALLBACK_LOCALE: LocaleCode = "en_US"
RTL_LOCALES: frozenset[str] = frozenset({"ar_SA"})

LANGUAGE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto", "跟随系统"),
    ("en_US", "English"),
    ("zh_CN", "简体中文"),
    ("zh_TW", "繁體中文"),
    ("ja_JP", "日本語"),
    ("ko_KR", "한국어"),
    ("ru_RU", "Русский"),
    ("de_DE", "Deutsch"),
    ("fr_FR", "Français"),
    ("es_ES", "Español"),
    ("pt_BR", "Português"),
    ("it_IT", "Italiano"),
    ("ar_SA", "العربية"),
)

_PRIMARY_LOCALE_MAP: dict[str, LocaleCode] = {
    "en": "en_US",
    "ja": "ja_JP",
    "ko": "ko_KR",
    "ru": "ru_RU",
    "de": "de_DE",
    "fr": "fr_FR",
    "es": "es_ES",
    "pt": "pt_BR",
    "it": "it_IT",
    "ar": "ar_SA",
}
_TRADITIONAL_ZH_TOKENS: frozenset[str] = frozenset({"tw", "hk", "mo", "hant"})

_VALID_THEMES: frozenset[str] = frozenset({"system", "light", "dark"})
_VALID_LANGUAGES: frozenset[str] = frozenset({"auto", *SUPPORTED_LOCALES})
_VALID_PROXY_MODES: frozenset[str] = frozenset({"system", "http", "socks5", "none"})
_VALID_CLOSE_BEHAVIORS: frozenset[str] = frozenset({"ask", "minimize", "exit"})


def resolve_system_locale(raw_locale: str | None) -> LocaleCode:
    """Map an OS locale string to a supported ``LocaleCode``, defaulting to ``en_US``."""
    if not raw_locale:
        return FALLBACK_LOCALE
    cleaned = raw_locale.strip().split(".", 1)[0].split("@", 1)[0]
    cleaned = cleaned.replace("-", "_").lower()
    if not cleaned or cleaned in ("c", "posix"):
        return FALLBACK_LOCALE
    tokens = [tok for tok in cleaned.split("_") if tok]
    if not tokens:
        return FALLBACK_LOCALE
    primary = tokens[0]
    if primary == "zh":
        if any(tok in _TRADITIONAL_ZH_TOKENS for tok in tokens[1:]):
            return "zh_TW"
        return "zh_CN"
    return _PRIMARY_LOCALE_MAP.get(primary, FALLBACK_LOCALE)


def _clamp_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _atomic_write_json(path: Path, payload: dict[str, Any], *, chmod_private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp_path.write_text(text, encoding="utf-8")
    if chmod_private and os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except OSError as exc:
            logger.warning("Failed to set 0600 permissions on %s: %s", tmp_path, exc)
    os.replace(tmp_path, path)
    if chmod_private and os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError as exc:
            logger.warning("Failed to set 0600 permissions on %s: %s", path, exc)


@dataclass(frozen=True)
class AppSettings:
    """Typed application settings persisted in ``settings.json``."""

    config_version: int = CONFIG_VERSION
    theme: ThemeMode = "system"
    language: LanguageCode = DEFAULT_LANGUAGE
    gpu_id: int = 0
    cpu_num: int = 0
    image_concurrency: int = 2
    webp_quality: int = 90
    avif_quality: int = 80
    avif_speed: int = 6
    jpeg_quality: int = 85
    jxl_quality: int = 90
    gif_quality: int = 90
    auto_transform: bool = True
    realcugan_syncgap: int = 3
    models_dir: str = ""
    ffmpeg_dir: str = ""
    libmpv_path: str = ""
    video_work_dir: str = ""
    proxy_mode: ProxyMode = "system"
    proxy_url: str = ""
    check_update_on_startup: bool = True
    update_etag: str = ""
    close_behavior: CloseBehavior = "ask"

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings into a JSON-compatible dictionary."""
        return {
            "config_version": int(self.config_version),
            "theme": self.theme,
            "language": self.language,
            "gpu_id": int(self.gpu_id),
            "cpu_num": int(self.cpu_num),
            "image_concurrency": int(self.image_concurrency),
            "webp_quality": int(self.webp_quality),
            "avif_quality": int(self.avif_quality),
            "avif_speed": int(self.avif_speed),
            "jpeg_quality": int(self.jpeg_quality),
            "jxl_quality": int(self.jxl_quality),
            "gif_quality": int(self.gif_quality),
            "auto_transform": bool(self.auto_transform),
            "realcugan_syncgap": int(self.realcugan_syncgap),
            "models_dir": str(self.models_dir),
            "ffmpeg_dir": str(self.ffmpeg_dir),
            "libmpv_path": str(self.libmpv_path),
            "video_work_dir": str(self.video_work_dir),
            "proxy_mode": self.proxy_mode,
            "proxy_url": str(self.proxy_url),
            "check_update_on_startup": bool(self.check_update_on_startup),
            "update_etag": str(self.update_etag),
            "close_behavior": self.close_behavior,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        """Deserialize settings, ignoring unknown keys and sanitizing invalid values."""
        theme_raw = str(data.get("theme", "system"))
        theme: ThemeMode = theme_raw if theme_raw in _VALID_THEMES else "system"  # type: ignore[assignment]

        lang_raw = str(data.get("language", DEFAULT_LANGUAGE))
        language: LanguageCode = lang_raw if lang_raw in _VALID_LANGUAGES else DEFAULT_LANGUAGE  # type: ignore[assignment]

        proxy_raw = str(data.get("proxy_mode", "system"))
        proxy_mode: ProxyMode = proxy_raw if proxy_raw in _VALID_PROXY_MODES else "system"  # type: ignore[assignment]

        close_raw = str(data.get("close_behavior", "ask"))
        close_behavior: CloseBehavior = (
            close_raw if close_raw in _VALID_CLOSE_BEHAVIORS else "ask"  # type: ignore[assignment]
        )

        try:
            gpu_id = max(-1, int(data.get("gpu_id", 0)))
        except (TypeError, ValueError):
            gpu_id = 0

        try:
            cpu_num = max(0, int(data.get("cpu_num", 0)))
        except (TypeError, ValueError):
            cpu_num = 0

        auto_raw = data.get("auto_transform", True)
        auto_transform = auto_raw if isinstance(auto_raw, bool) else bool(auto_raw)

        update_raw = data.get("check_update_on_startup", True)
        check_update = update_raw if isinstance(update_raw, bool) else bool(update_raw)

        return cls(
            config_version=CONFIG_VERSION,
            theme=theme,
            language=language,
            gpu_id=gpu_id,
            cpu_num=cpu_num,
            image_concurrency=_clamp_int(
                data.get("image_concurrency", 2), default=2, minimum=1, maximum=8
            ),
            webp_quality=_clamp_int(
                data.get("webp_quality", 90), default=90, minimum=1, maximum=100
            ),
            avif_quality=_clamp_int(
                data.get("avif_quality", 80), default=80, minimum=1, maximum=100
            ),
            avif_speed=_clamp_int(data.get("avif_speed", 6), default=6, minimum=0, maximum=10),
            jpeg_quality=_clamp_int(
                data.get("jpeg_quality", 85), default=85, minimum=1, maximum=100
            ),
            jxl_quality=_clamp_int(
                data.get("jxl_quality", 90), default=90, minimum=1, maximum=100
            ),
            gif_quality=_clamp_int(
                data.get("gif_quality", 90), default=90, minimum=1, maximum=100
            ),
            auto_transform=auto_transform,
            realcugan_syncgap=_clamp_int(
                data.get("realcugan_syncgap", 3), default=3, minimum=1, maximum=3
            ),
            models_dir=str(data.get("models_dir", "") or ""),
            ffmpeg_dir=str(data.get("ffmpeg_dir", "") or ""),
            libmpv_path=str(data.get("libmpv_path", "") or ""),
            video_work_dir=str(data.get("video_work_dir", "") or ""),
            proxy_mode=proxy_mode,
            proxy_url=str(data.get("proxy_url", "") or ""),
            check_update_on_startup=check_update,
            update_etag=str(data.get("update_etag", "") or ""),
            close_behavior=close_behavior,
        )

    def to_engine_init_config(self) -> EngineInitConfig:
        """Build the immutable ``EngineInitConfig`` derived from current settings."""
        return EngineInitConfig(
            gpu_id=self.gpu_id,
            cpu_num=self.cpu_num,
            models_dir=self.models_dir,
            webp_quality=self.webp_quality,
            avif_quality=self.avif_quality,
            avif_speed=self.avif_speed,
            jpeg_quality=self.jpeg_quality,
            jxl_quality=self.jxl_quality,
            gif_quality=self.gif_quality,
            auto_transform=self.auto_transform,
            realcugan_syncgap=self.realcugan_syncgap,
            model_cache_size=1,
        )


SettingsSubscriber = Callable[[AppSettings, frozenset[str]], None]


class ConfigStore:
    """Thread-safe persistence store for ``settings.json`` and ``custom_models.json``."""

    def __init__(self, paths: AppPaths) -> None:
        self._paths = paths
        self._lock = threading.RLock()
        self._subscribers: list[SettingsSubscriber] = []
        self._settings = self._load_settings()
        self._custom_models = self._load_custom_models()
        self._initial_gpu_id = self._settings.gpu_id
        self._initial_cpu_num = self._settings.cpu_num

    @property
    def paths(self) -> AppPaths:
        """Return the ``AppPaths`` instance backing this store."""
        return self._paths

    @property
    def restart_required(self) -> bool:
        """Return True if ``gpu_id`` or ``cpu_num`` changed since startup."""
        with self._lock:
            return (
                self._settings.gpu_id != self._initial_gpu_id
                or self._settings.cpu_num != self._initial_cpu_num
            )

    def _load_settings(self) -> AppSettings:
        settings_path = self._paths.settings_file
        if not settings_path.is_file():
            return AppSettings()
        try:
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read %s; using defaults: %s", settings_path, exc)
            return AppSettings()
        if not isinstance(raw, dict):
            return AppSettings()
        return AppSettings.from_dict(raw)

    def _load_custom_models(self) -> list[CustomModelSpec]:
        models_path = self._paths.custom_models_file
        if not models_path.is_file():
            return []
        try:
            raw = json.loads(models_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read %s; using empty list: %s", models_path, exc)
            return []
        if not isinstance(raw, dict):
            return []
        items = raw.get("models")
        if not isinstance(items, list):
            return []
        result: list[CustomModelSpec] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            try:
                result.append(CustomModelSpec.from_dict(entry))
            except Exception as exc:
                logger.warning("Skipping invalid custom model entry: %s", exc)
        return result

    def get_settings(self) -> AppSettings:
        """Return the current immutable settings snapshot."""
        with self._lock:
            return self._settings

    def update_settings(self, **changes: Any) -> AppSettings:
        """Update settings, atomically persist them, and notify subscribers."""
        if not changes:
            return self.get_settings()

        with self._lock:
            merged = self._settings.to_dict()
            merged.update(changes)
            updated = AppSettings.from_dict(merged)
            changed_keys = frozenset(
                key for key, val in updated.to_dict().items() if getattr(self._settings, key) != val
            )
            self._settings = updated
            _atomic_write_json(self._paths.settings_file, updated.to_dict(), chmod_private=True)
            subscribers = list(self._subscribers)

        if changed_keys:
            for callback in subscribers:
                try:
                    callback(updated, changed_keys)
                except Exception as exc:
                    logger.warning("ConfigStore subscriber error: %s", exc)
        return updated

    def subscribe(self, callback: SettingsSubscriber) -> Callable[[], None]:
        """Register a listener invoked on settings changes and return an unsubscribe handle."""
        with self._lock:
            self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return _unsubscribe

    def get_custom_models(self) -> list[CustomModelSpec]:
        """Return a copy of the persisted custom model registry."""
        with self._lock:
            return [replace(spec) for spec in self._custom_models]

    def save_custom_models(self, models: Sequence[CustomModelSpec]) -> None:
        """Atomically persist the authoritative custom model registry."""
        payload = {
            "schema_version": CUSTOM_MODELS_SCHEMA_VERSION,
            "models": [spec.to_dict() for spec in models],
        }
        with self._lock:
            self._custom_models = [replace(spec) for spec in models]
            _atomic_write_json(self._paths.custom_models_file, payload)

    def effective_video_work_dir(self) -> Path:
        """Return the configured video temp work dir, falling back to ``AppPaths``."""
        with self._lock:
            override = self._settings.video_work_dir.strip()
        if override:
            return Path(override)
        return self._paths.video_work_dir
