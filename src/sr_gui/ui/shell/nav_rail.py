"""Left navigation rail widget for switching between the 7 top-level pages."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sr_gui.ui.shell.icons import build_app_logo_pixmap, build_nav_icon
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE
from sr_gui.version import APP_DISPLAY_NAME, __version__

PAGE_KEYS: tuple[str, ...] = (
    "图片超分",
    "视频超分",
    "图片对比",
    "视频播放",
    "模型管理",
    "设置",
    "关于",
)

PAGE_ICON_NAMES: tuple[str, ...] = (
    "image",
    "video",
    "compare",
    "play",
    "models",
    "settings",
    "about",
)

_PRIMARY_PAGE_COUNT = 5


class NavRail(QFrame):
    """Collapsible vertical navigation rail with grouped work/utility sections."""

    page_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("NavRail")
        self._collapsed = False
        self._effective_theme = "light"
        self.setFixedWidth(188)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(4)

        self._brand_row = QHBoxLayout()
        self._brand_row.setContentsMargins(4, 0, 4, 8)
        self._brand_row.setSpacing(8)
        self.brand_logo = QLabel(self)
        self.brand_logo.setFixedSize(26, 26)
        self.brand_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._brand_row.addWidget(self.brand_logo)

        self._brand_text_widget = QWidget(self)
        brand_text_layout = QVBoxLayout(self._brand_text_widget)
        brand_text_layout.setContentsMargins(0, 0, 0, 0)
        brand_text_layout.setSpacing(0)
        self.brand_title = QLabel(APP_DISPLAY_NAME, self._brand_text_widget)
        self.brand_title.setObjectName("NavBrandTitle")
        self.brand_version = QLabel(f"v{__version__}", self._brand_text_widget)
        self.brand_version.setObjectName("NavBrandVersion")
        brand_text_layout.addWidget(self.brand_title)
        brand_text_layout.addWidget(self.brand_version)
        self._brand_row.addWidget(self._brand_text_widget, 1)
        layout.addLayout(self._brand_row)

        top_divider = QFrame(self)
        top_divider.setObjectName("NavDivider")
        top_divider.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(top_divider)
        layout.addSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: list[QPushButton] = []

        for idx, label in enumerate(PAGE_KEYS):
            if idx == _PRIMARY_PAGE_COUNT:
                layout.addStretch(1)
                bottom_divider = QFrame(self)
                bottom_divider.setObjectName("NavDivider")
                bottom_divider.setFrameShape(QFrame.Shape.HLine)
                layout.addWidget(bottom_divider)
                layout.addSpacing(4)

            btn = QPushButton(self.tr(label), self)
            btn.setCheckable(True)
            btn.setMinimumHeight(38)
            btn.setIconSize(QSize(18, 18))
            btn.setToolTip(self.tr(label))
            self._group.addButton(btn, idx)
            layout.addWidget(btn)
            self._buttons.append(btn)

        if self._buttons:
            self._buttons[0].setChecked(True)
        self._group.idClicked.connect(self.page_selected.emit)
        self.refresh_icons("light")

    @property
    def is_collapsed(self) -> bool:
        """Return True when the rail is folded into icon-only mode."""
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        """Toggle between full-width labeled rail and compact icon-only rail."""
        target = bool(collapsed)
        if target == self._collapsed:
            return
        self._collapsed = target
        self.setFixedWidth(60 if target else 188)
        self.setProperty("collapsed", target)
        self._brand_text_widget.setVisible(not target)
        self._brand_row.setContentsMargins(5 if target else 4, 0, 5 if target else 4, 8)
        for btn, key in zip(self._buttons, PAGE_KEYS):
            translated = self.tr(key)
            btn.setText("" if target else translated)
            btn.setToolTip(translated)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self.style().unpolish(self)
        self.style().polish(self)

    def refresh_icons(self, effective_theme: str) -> None:
        """Render crisp nav icons and brand logo matching the active theme palette."""
        self._effective_theme = "dark" if effective_theme == "dark" else "light"
        palette = DARK_PALETTE if self._effective_theme == "dark" else LIGHT_PALETTE
        normal_color = palette["text_secondary"]
        active_color = palette["accent"]
        self.brand_logo.setPixmap(build_app_logo_pixmap(26, active_color))
        for btn, icon_name in zip(self._buttons, PAGE_ICON_NAMES):
            btn.setIcon(build_nav_icon(icon_name, normal_color, active_color, size=18))

    def set_current_index(self, index: int) -> None:
        """Select navigation button ``index`` without re-emitting ``page_selected``."""
        if 0 <= index < len(self._buttons):
            self._buttons[index].setChecked(True)

    def current_index(self) -> int:
        """Return the currently checked navigation button index."""
        return int(self._group.checkedId())

    def retranslate_ui(self) -> None:
        """Refresh button labels and tooltips after a language change event."""
        for btn, key in zip(self._buttons, PAGE_KEYS):
            translated = self.tr(key)
            btn.setToolTip(translated)
            if not self._collapsed:
                btn.setText(translated)
