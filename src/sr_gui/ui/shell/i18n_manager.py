"""Qt translator manager supporting 12 locales, system auto-detect, and RTL."""

from __future__ import annotations

import locale
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QLocale, QObject, Qt, QTranslator, Signal
from PySide6.QtWidgets import QApplication

from sr_gui.core.config_store import (
    DEFAULT_LANGUAGE,
    FALLBACK_LOCALE,
    RTL_LOCALES,
    LanguageCode,
    LocaleCode,
    resolve_system_locale,
)

SystemLocaleProvider = Callable[[], str | None]


def _default_system_locale_provider() -> str | None:
    try:
        sys_locale = QLocale.system()
        bcp47 = sys_locale.bcp47Name().strip()
        if bcp47 and bcp47.lower() not in ("c", "posix"):
            return bcp47
        name = sys_locale.name().strip()
        if name and name.lower() not in ("c", "posix"):
            return name
    except Exception:
        pass
    try:
        py_loc = locale.getlocale()[0]
        if py_loc:
            return py_loc
    except Exception:
        pass
    return None


class I18nManager(QObject):
    """Loads compiled ``.qm`` files with system auto-detection and English fallback."""

    language_changed = Signal(str)

    def __init__(
        self,
        app: QApplication,
        i18n_dir: Path,
        parent: QObject | None = None,
        *,
        system_locale_provider: SystemLocaleProvider | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app
        self._i18n_dir = i18n_dir
        self._system_locale_provider = system_locale_provider or _default_system_locale_provider
        self._translator: QTranslator | None = None
        self._language: LanguageCode = DEFAULT_LANGUAGE
        self._effective_locale: LocaleCode = FALLBACK_LOCALE

    @property
    def language(self) -> LanguageCode:
        """Return the configured language setting (``auto`` or explicit locale)."""
        return self._language

    @property
    def effective_locale(self) -> LocaleCode:
        """Return the resolved active locale code."""
        return self._effective_locale

    def resolve_language(self, language: LanguageCode) -> LocaleCode:
        """Resolve ``auto`` via the system locale provider (falling back to ``en_US``)."""
        if language == "auto":
            try:
                raw = self._system_locale_provider()
            except Exception:
                return FALLBACK_LOCALE
            return resolve_system_locale(raw)
        return language

    def apply_language(self, language: LanguageCode) -> bool:
        """Install the translator for ``language``, adjust RTL direction, and emit signal."""
        if self._translator is not None:
            self._app.removeTranslator(self._translator)
            self._translator = None

        self._language = language
        effective = self.resolve_language(language)
        self._effective_locale = effective

        direction = (
            Qt.LayoutDirection.RightToLeft
            if effective in RTL_LOCALES
            else Qt.LayoutDirection.LeftToRight
        )
        self._app.setLayoutDirection(direction)

        qm_path = self._i18n_dir / f"{effective}.qm"
        loaded = False
        if qm_path.is_file():
            translator = QTranslator(self._app)
            if translator.load(str(qm_path)):
                self._app.installTranslator(translator)
                self._translator = translator
                loaded = True

        self.language_changed.emit(effective)
        return loaded
