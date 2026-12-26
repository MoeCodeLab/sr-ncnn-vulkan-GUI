"""Single-template QSS theme manager supporting system, light, and dark modes."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from string import Template

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

from sr_gui.core.config_store import ThemeMode
from sr_gui.ui.shell.ui_behavior import install_ui_behavior_filter

_RGBA_RE = re.compile(
    r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)",
    re.IGNORECASE,
)

LIGHT_PALETTE: dict[str, str] = {
    "bg_window": "#F8F9FB",
    "bg_nav": "#F1F3F6",
    "bg_nav_hover": "#E6E9EF",
    "bg_surface": "#FFFFFF",
    "bg_elevated": "#FFFFFF",
    "bg_surface_alt": "#F8FAFC",
    "bg_hover": "#EEF1F5",
    "bg_pressed": "#E2E8F0",
    "bg_selected": "rgba(37, 99, 235, 0.12)",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "border_focus": "#2563EB",
    "divider": "#E5E7EB",
    "text_primary": "#1E293B",
    "text_secondary": "#64748B",
    "text_disabled": "rgba(30, 41, 59, 0.44)",
    "link": "#2563EB",
    "accent": "#2563EB",
    "accent_hover": "#3B82F6",
    "accent_pressed": "#1D4ED8",
    "accent_soft": "rgba(37, 99, 235, 0.11)",
    "accent_soft_hover": "rgba(37, 99, 235, 0.19)",
    "accent_border_soft": "rgba(37, 99, 235, 0.38)",
    "accent_text": "#FFFFFF",
    "selection_bg": "rgba(37, 99, 235, 0.22)",
    "selection_text": "#1E293B",
    "status_ok": "#059669",
    "status_ok_soft": "rgba(5, 150, 105, 0.12)",
    "status_ok_border": "rgba(5, 150, 105, 0.32)",
    "status_warn": "#D97706",
    "status_warn_soft": "rgba(217, 119, 6, 0.12)",
    "status_warn_border": "rgba(217, 119, 6, 0.35)",
    "status_error": "#DC2626",
    "status_error_soft": "rgba(220, 38, 38, 0.12)",
    "status_error_border": "rgba(220, 38, 38, 0.35)",
    "badge_bg": "rgba(217, 119, 6, 0.14)",
    "badge_text": "#B45309",
    "scrollbar_handle": "rgba(100, 116, 139, 0.30)",
    "scrollbar_handle_hover": "rgba(37, 99, 235, 0.72)",
    "progress_bg": "#E2E8F0",
    "slider_groove": "#CBD5E1",
    "canvas_bg": "#E9EDF3",
    "canvas_card_bg": "#FFFFFF",
    "icon_dir": "",
}

DARK_PALETTE: dict[str, str] = {
    "bg_window": "#181A1F",
    "bg_nav": "#1E2128",
    "bg_nav_hover": "#282C36",
    "bg_surface": "#22252D",
    "bg_elevated": "#272B35",
    "bg_surface_alt": "#1D2026",
    "bg_hover": "#2F3440",
    "bg_pressed": "#1D2026",
    "bg_selected": "rgba(59, 130, 246, 0.18)",
    "border": "#2E333E",
    "border_strong": "#3D4452",
    "border_focus": "#3B82F6",
    "divider": "#2A2F3A",
    "text_primary": "#E8ECF2",
    "text_secondary": "#94A3B8",
    "text_disabled": "rgba(232, 236, 242, 0.48)",
    "link": "#60A5FA",
    "accent": "#3B82F6",
    "accent_hover": "#60A5FA",
    "accent_pressed": "#2563EB",
    "accent_soft": "rgba(59, 130, 246, 0.16)",
    "accent_soft_hover": "rgba(59, 130, 246, 0.25)",
    "accent_border_soft": "rgba(59, 130, 246, 0.45)",
    "accent_text": "#FFFFFF",
    "selection_bg": "rgba(59, 130, 246, 0.35)",
    "selection_text": "#FFFFFF",
    "status_ok": "#10B981",
    "status_ok_soft": "rgba(16, 185, 129, 0.16)",
    "status_ok_border": "rgba(16, 185, 129, 0.36)",
    "status_warn": "#F59E0B",
    "status_warn_soft": "rgba(245, 158, 11, 0.16)",
    "status_warn_border": "rgba(245, 158, 11, 0.38)",
    "status_error": "#EF4444",
    "status_error_soft": "rgba(239, 68, 68, 0.16)",
    "status_error_border": "rgba(239, 68, 68, 0.38)",
    "badge_bg": "rgba(245, 158, 11, 0.18)",
    "badge_text": "#FCD34D",
    "scrollbar_handle": "rgba(148, 163, 184, 0.32)",
    "scrollbar_handle_hover": "rgba(59, 130, 246, 0.78)",
    "progress_bg": "#2A2F3A",
    "slider_groove": "#2E333E",
    "canvas_bg": "#12141A",
    "canvas_card_bg": "#1E2128",
    "icon_dir": "",
}


def _parse_color(value: str) -> QColor:
    match = _RGBA_RE.fullmatch(value.strip())
    if match is not None:
        r, g, b = int(match.group(1)), int(match.group(2)), int(match.group(3))
        alpha_f = max(0.0, min(1.0, float(match.group(4))))
        return QColor(r, g, b, int(round(alpha_f * 255.0)))
    return QColor(value)


def build_qpalette(palette: Mapping[str, str]) -> QPalette:
    """Construct a synchronized ``QPalette`` so links, tooltips, and disabled text match QSS."""
    qp = QPalette()
    window = _parse_color(palette["bg_window"])
    surface = _parse_color(palette["bg_surface"])
    surface_alt = _parse_color(palette["bg_surface_alt"])
    elevated = _parse_color(palette["bg_elevated"])
    text_primary = _parse_color(palette["text_primary"])
    text_secondary = _parse_color(palette["text_secondary"])
    text_disabled = _parse_color(palette["text_disabled"])
    accent = _parse_color(palette["accent"])
    accent_text = _parse_color(palette["accent_text"])
    link = _parse_color(palette["link"])

    qp.setColor(QPalette.ColorRole.Window, window)
    qp.setColor(QPalette.ColorRole.WindowText, text_primary)
    qp.setColor(QPalette.ColorRole.Base, surface)
    qp.setColor(QPalette.ColorRole.AlternateBase, surface_alt)
    qp.setColor(QPalette.ColorRole.ToolTipBase, elevated)
    qp.setColor(QPalette.ColorRole.ToolTipText, text_primary)
    qp.setColor(QPalette.ColorRole.Text, text_primary)
    qp.setColor(QPalette.ColorRole.Button, elevated)
    qp.setColor(QPalette.ColorRole.ButtonText, text_primary)
    qp.setColor(QPalette.ColorRole.Highlight, accent)
    qp.setColor(QPalette.ColorRole.HighlightedText, accent_text)
    qp.setColor(QPalette.ColorRole.Link, link)
    qp.setColor(QPalette.ColorRole.LinkVisited, link)
    qp.setColor(QPalette.ColorRole.PlaceholderText, text_secondary)

    qp.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, text_disabled)
    qp.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, text_disabled)
    qp.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, text_disabled)
    return qp


def render_qss(template_text: str, palette: Mapping[str, str]) -> str:
    """Render a QSS template string by substituting template tokens."""
    return Template(template_text).safe_substitute(palette)


class ThemeManager(QObject):
    """Manages rendering and live switching of the single QSS theme template."""

    theme_changed = Signal(str)

    def __init__(
        self,
        app: QApplication,
        template_path: Path,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app
        self._template_path = template_path
        self._template_text = (
            template_path.read_text(encoding="utf-8") if template_path.is_file() else ""
        )
        self._mode: ThemeMode = "system"
        self._effective: str = "light"

        if "Fusion" in QStyleFactory.keys():
            self._app.setStyle("Fusion")
        install_ui_behavior_filter(self._app)

        hints = self._app.styleHints()
        if hasattr(hints, "colorSchemeChanged"):
            hints.colorSchemeChanged.connect(self._on_system_scheme_changed)

    @property
    def mode(self) -> ThemeMode:
        """Return the configured theme mode (``system``/``light``/``dark``)."""
        return self._mode

    @property
    def effective_theme(self) -> str:
        """Return the resolved active theme (``light`` or ``dark``)."""
        return self._effective

    def _resolve_mode(self, mode: ThemeMode) -> str:
        if mode in ("light", "dark"):
            return mode
        hints = self._app.styleHints()
        if hasattr(hints, "colorScheme") and hints.colorScheme() == Qt.ColorScheme.Dark:
            return "dark"
        return "light"

    def _on_system_scheme_changed(self, _scheme: object) -> None:
        if self._mode == "system":
            self.apply_theme("system")

    def apply_theme(self, mode: ThemeMode) -> str:
        """Render and apply the stylesheet and palette corresponding to ``mode``."""
        self._mode = mode
        resolved = self._resolve_mode(mode)
        self._effective = resolved
        base_palette = DARK_PALETTE if resolved == "dark" else LIGHT_PALETTE
        self._app.setPalette(build_qpalette(base_palette))
        icon_dir = (self._template_path.parent / "icons" / resolved).as_posix()
        palette = {**base_palette, "icon_dir": icon_dir}
        if self._template_text:
            self._app.setStyleSheet(render_qss(self._template_text, palette))
        self.theme_changed.emit(resolved)
        return resolved
