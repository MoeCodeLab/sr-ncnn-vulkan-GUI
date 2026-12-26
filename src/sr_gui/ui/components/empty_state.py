"""Reusable centered empty-state card with vector icon and optional actions."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from sr_gui.ui.shell.icons import build_empty_icon_pixmap
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE


class EmptyStateWidget(QFrame):
    """Consistent empty/blocking state view used across tables, canvas, and lists."""

    primary_clicked = Signal()
    secondary_clicked = Signal()

    def __init__(
        self,
        icon_kind: str,
        title: str,
        subtitle: str = "",
        *,
        primary_text: str = "",
        secondary_text: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("EmptyStateCard")
        self._icon_kind = icon_kind
        self._effective_theme = "light"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(8)
        outer.addStretch(1)

        self.icon_label = QLabel(self)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.icon_label)

        self.title_label = QLabel(title, self)
        self.title_label.setProperty("role", "sectionTitle")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setWordWrap(True)
        outer.addWidget(self.title_label)

        self.subtitle_label = QLabel(subtitle, self)
        self.subtitle_label.setProperty("role", "secondary")
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setVisible(bool(subtitle))
        outer.addWidget(self.subtitle_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self.primary_btn = QPushButton(primary_text, self)
        self.primary_btn.setProperty("role", "primary")
        self.primary_btn.setVisible(bool(primary_text))
        self.primary_btn.clicked.connect(self.primary_clicked.emit)
        btn_row.addWidget(self.primary_btn)

        self.secondary_btn = QPushButton(secondary_text, self)
        self.secondary_btn.setVisible(bool(secondary_text))
        self.secondary_btn.clicked.connect(self.secondary_clicked.emit)
        btn_row.addWidget(self.secondary_btn)

        btn_row.addStretch(1)
        outer.addSpacing(4)
        outer.addLayout(btn_row)
        outer.addStretch(1)

        self.set_theme("light")

    def set_theme(self, effective_theme: str) -> None:
        """Recolor the empty-state vector icon for ``light`` or ``dark`` mode."""
        self._effective_theme = "dark" if effective_theme == "dark" else "light"
        palette = DARK_PALETTE if self._effective_theme == "dark" else LIGHT_PALETTE
        color = (
            palette["status_warn"] if self._icon_kind == "warning" else palette["text_secondary"]
        )
        self.icon_label.setPixmap(build_empty_icon_pixmap(self._icon_kind, color, size=38))

    def set_content(
        self,
        *,
        icon_kind: str | None = None,
        title: str | None = None,
        subtitle: str | None = None,
        primary_text: str | None = None,
        secondary_text: str | None = None,
    ) -> None:
        """Update displayed icon, copy, and action buttons dynamically."""
        if icon_kind is not None:
            self._icon_kind = icon_kind
            self.set_theme(self._effective_theme)
        if title is not None:
            self.title_label.setText(title)
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)
            self.subtitle_label.setVisible(bool(subtitle))
        if primary_text is not None:
            self.primary_btn.setText(primary_text)
            self.primary_btn.setVisible(bool(primary_text))
        if secondary_text is not None:
            self.secondary_btn.setText(secondary_text)
            self.secondary_btn.setVisible(bool(secondary_text))
