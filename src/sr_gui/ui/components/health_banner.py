"""Context-aware environment health banner showing actionable dependency warnings."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from sr_gui.domain.models import DependencyCheckResult, EnvironmentHealthReport, HealthStatus
from sr_gui.ui.components.health_i18n import format_dependency_hint, format_dependency_summary

# Pages where the global health banner is allowed to appear (Image, Video, Compare, Player).
_WORK_PAGE_INDICES: frozenset[int] = frozenset({0, 1, 2, 3})
_PAGE_VIDEO = 1


def _status_prop(status: HealthStatus) -> str:
    if status == HealthStatus.OK:
        return "ok"
    if status == HealthStatus.WARN:
        return "warn"
    return "error"


def _apply_elided(label: QLabel, prefix: str, text: str, max_px: int) -> None:
    full = f"{prefix}{text}" if prefix else text
    label.setToolTip(full)
    metrics = label.fontMetrics()
    label.setText(metrics.elidedText(full, Qt.TextElideMode.ElideRight, max_px))


class HealthBannerWidget(QFrame):
    """Compact actionable banner shown only on working pages when issues exist."""

    open_settings_requested = Signal()
    open_models_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HealthBanner")
        self._last_report: EnvironmentHealthReport | None = None
        self._active_page = 0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        self.models_label = QLabel("", self)
        self.models_label.setProperty("role", "statusChip")
        self.ffmpeg_label = QLabel("", self)
        self.ffmpeg_label.setProperty("role", "statusChip")
        self.device_label = QLabel("", self)
        self.device_label.setProperty("role", "statusChip")

        self.hint_label = QLabel("", self)
        self.hint_label.setProperty("role", "secondary")
        self.hint_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.models_btn = QPushButton(self.tr("模型管理"), self)
        self.models_btn.setProperty("role", "ghost")
        self.models_btn.clicked.connect(self.open_models_requested.emit)
        self.settings_btn = QPushButton(self.tr("打开设置"), self)
        self.settings_btn.setProperty("role", "ghost")
        self.settings_btn.clicked.connect(self.open_settings_requested.emit)

        layout.addWidget(self.models_label)
        layout.addWidget(self.ffmpeg_label)
        layout.addWidget(self.device_label)
        layout.addWidget(self.hint_label, 1)
        layout.addWidget(self.models_btn)
        layout.addWidget(self.settings_btn)

        # Hidden until a report arrives containing actionable issues on a work page.
        self.setVisible(False)

    def set_active_page(self, index: int) -> None:
        """Update banner visibility and suppress redundant chips/buttons for ``index``."""
        self._active_page = index
        self._refresh_display()

    def apply_report(self, report: EnvironmentHealthReport) -> None:
        """Store and render an ``EnvironmentHealthReport`` snapshot."""
        self._last_report = report
        self._refresh_display()

    def _update_chip(
        self,
        label: QLabel,
        prefix: str,
        dep: DependencyCheckResult,
        *,
        visible: bool,
    ) -> None:
        label.setVisible(visible)
        if not visible:
            return
        summary = format_dependency_summary(dep)
        _apply_elided(label, prefix, summary, 220)
        label.setProperty("status", _status_prop(dep.status))
        label.style().unpolish(label)
        label.style().polish(label)

    def _refresh_display(self) -> None:
        report = self._last_report
        if report is None or self._active_page not in _WORK_PAGE_INDICES:
            self.setVisible(False)
            return

        show_models = report.models.status != HealthStatus.OK
        # Video page shows its own inline FFmpeg InfoBar; avoid duplicate warnings.
        show_ffmpeg = report.ffmpeg.status != HealthStatus.OK and self._active_page != _PAGE_VIDEO
        show_device = report.device.status != HealthStatus.OK

        if not (show_models or show_ffmpeg or show_device):
            self.setVisible(False)
            return

        self._update_chip(
            self.models_label,
            f"{self.tr('模型')}: ",
            report.models,
            visible=show_models,
        )
        self._update_chip(
            self.ffmpeg_label,
            "FFmpeg: ",
            report.ffmpeg,
            visible=show_ffmpeg,
        )
        self._update_chip(
            self.device_label,
            f"{self.tr('设备')}: ",
            report.device,
            visible=show_device,
        )

        shown_deps: list[DependencyCheckResult] = []
        if show_models:
            shown_deps.append(report.models)
        if show_ffmpeg:
            shown_deps.append(report.ffmpeg)
        if show_device:
            shown_deps.append(report.device)

        hints = [format_dependency_hint(dep) for dep in shown_deps]
        first_hint = next((h for h in hints if h), "")
        avail_w = max(120, self.width() - 480) if self.width() > 0 else 280
        _apply_elided(self.hint_label, "", first_hint, avail_w)

        self.models_btn.setVisible(show_models)
        self.settings_btn.setVisible(show_ffmpeg or show_device)
        self.setVisible(True)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Re-elide hint text when the banner resizes."""
        super().resizeEvent(event)
        if self._last_report is not None and self.isVisible():
            self._refresh_display()

    def retranslate_ui(self) -> None:
        """Refresh banner labels after a language change event."""
        self.models_btn.setText(self.tr("模型管理"))
        self.settings_btn.setText(self.tr("打开设置"))
        self._refresh_display()
