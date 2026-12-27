"""Inline queue status & action feedback banner for single-task serial execution."""

from __future__ import annotations

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from sr_gui.core.scheduler import ActiveKind, SchedulerStatus


class QueueStatusBanner(QFrame):
    """Inline banner showing serial queue execution status and immediate button feedback."""

    jump_to_active_requested = Signal()

    def __init__(self, page_kind: ActiveKind, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._page_kind: ActiveKind = page_kind
        self._last_status: SchedulerStatus | None = None
        self._transient: tuple[str, str, str, bool] | None = None

        self.setObjectName("QueueFeedbackBanner")
        self.setProperty("severity", "info")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        self.badge_label = QLabel("", self)
        self.badge_label.setProperty("role", "statusChip")
        self.badge_label.setProperty("status", "info")

        self.message_label = QLabel("", self)
        self.message_label.setWordWrap(True)

        self.jump_btn = QPushButton(self.tr("查看当前任务"), self)
        self.jump_btn.setProperty("role", "ghost")
        self.jump_btn.setVisible(False)
        self.jump_btn.clicked.connect(self.jump_to_active_requested.emit)

        layout.addWidget(self.badge_label)
        layout.addWidget(self.message_label, 1)
        layout.addWidget(self.jump_btn)

        self._clear_timer = QTimer(self)
        self._clear_timer.setSingleShot(True)
        self._clear_timer.timeout.connect(self._clear_transient)

        self.setVisible(False)

    def _apply_view(self, severity: str, badge: str, message: str, *, show_jump: bool) -> None:
        self.setProperty("severity", severity)
        self.badge_label.setProperty("status", severity)
        self.badge_label.setText(badge)
        self.message_label.setText(message)
        self.jump_btn.setVisible(show_jump)
        for widget in (self, self.badge_label):
            style = widget.style()
            if style is not None:
                style.unpolish(widget)
                style.polish(widget)
        self.setVisible(True)

    def show_feedback(
        self,
        severity: str,
        badge: str,
        message: str,
        *,
        auto_clear_ms: int = 5500,
        show_jump: bool = False,
    ) -> None:
        """Display immediate action feedback, reverting to live status after timeout."""
        self._transient = (severity, badge, message, show_jump)
        self._apply_view(severity, badge, message, show_jump=show_jump)
        self._clear_timer.stop()
        if auto_clear_ms > 0:
            self._clear_timer.start(auto_clear_ms)

    def _clear_transient(self) -> None:
        self._transient = None
        self._render_persistent()

    def apply_scheduler_status(self, status: SchedulerStatus) -> None:
        """Update persistent serial-queue indicator from a ``SchedulerStatus`` snapshot."""
        prev_active_id = self._last_status.active_task_id if self._last_status is not None else None
        self._last_status = status
        if self._transient is not None:
            if prev_active_id != status.active_task_id:
                self._clear_timer.stop()
                self._transient = None
                self._render_persistent()
            return
        self._render_persistent()

    def _render_persistent(self) -> None:
        status = self._last_status
        if status is None:
            self.setVisible(False)
            return

        if status.active_task_id is not None:
            name = status.active_task_name or status.active_task_id
            if status.active_kind == self._page_kind:
                if status.total_queued > 0:
                    msg = self.tr(
                        "正在执行「{0}」，另有 {1} 个排队任务将在完成后自动开始（单任务串行）"
                    ).format(name, status.total_queued)
                else:
                    msg = self.tr(
                        "正在执行「{0}」（每次仅执行 1 个任务，新任务将自动排队）"
                    ).format(name)
                self._apply_view("info", self.tr("执行中"), msg, show_jump=False)
                return

            kind_text = self.tr("图片") if status.active_kind == "image" else self.tr("视频")
            page_queued = (
                status.queued_image_count
                if self._page_kind == "image"
                else status.queued_video_count
            )
            if page_queued > 0:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」；每次仅执行 1 个任务，"
                    "本页 {2} 个排队任务将在其完成后自动开始"
                ).format(kind_text, name, page_queued)
            else:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」；每次仅同时执行 1 个任务，新任务将自动排队"
                ).format(kind_text, name)
            self._apply_view("warn", self.tr("引擎占用"), msg, show_jump=True)
            return

        if status.busy:
            self._apply_view(
                "warn",
                self.tr("引擎忙"),
                self.tr("超分引擎正被预览试跑或模型检测占用，完成后将自动释放"),
                show_jump=False,
            )
            return

        page_queued = (
            status.queued_image_count if self._page_kind == "image" else status.queued_video_count
        )
        if page_queued > 0 and not status.running:
            self._apply_view(
                "info",
                self.tr("待开始"),
                self.tr("已有 {0} 个任务待处理，点击「开始」启动队列（单任务串行执行）").format(
                    page_queued
                ),
                show_jump=False,
            )
            return

        self.setVisible(False)

    def retranslate_ui(self) -> None:
        """Refresh translated text after a language change."""
        self.jump_btn.setText(self.tr("查看当前任务"))
        if self._transient is None:
            self._render_persistent()
