"""Thread-safe Qt signal bridge marshaling core callbacks to the UI main thread."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from sr_gui.core.config_store import AppSettings
from sr_gui.core.scheduler import SchedulerStatus
from sr_gui.core.update_checker import UpdateCheckResult
from sr_gui.domain.jobs import (
    ImageTask,
    ImageTaskItem,
    VideoProgressReport,
    VideoTask,
)
from sr_gui.domain.models import (
    EnvironmentHealthReport,
    ManifestSyncResult,
    ModelDownloadProgress,
    ModelDownloadResult,
)


class QtEventBridge(QObject):
    """Cross-thread signal bus connecting pure-Python workers to Qt widgets."""

    image_task_updated = Signal(object)
    image_item_updated = Signal(object)
    video_task_updated = Signal(object)
    video_progress_updated = Signal(object)
    scheduler_status_changed = Signal(object)
    health_report_ready = Signal(object)
    update_check_finished = Signal(object)
    manifest_sync_finished = Signal(object)
    model_download_progress = Signal(object)
    model_download_finished = Signal(object)
    settings_changed = Signal(object, object)
    engine_ready = Signal()
    engine_error = Signal(str)

    def emit_image_task_updated(self, task: ImageTask) -> None:
        """Emit an ``ImageTask`` update across threads."""
        self.image_task_updated.emit(task)

    def emit_image_item_updated(self, item: ImageTaskItem) -> None:
        """Emit an ``ImageTaskItem`` update across threads."""
        self.image_item_updated.emit(item)

    def emit_video_task_updated(self, task: VideoTask) -> None:
        """Emit a ``VideoTask`` update across threads."""
        self.video_task_updated.emit(task)

    def emit_video_progress_updated(self, report: VideoProgressReport) -> None:
        """Emit a ``VideoProgressReport`` snapshot across threads."""
        self.video_progress_updated.emit(report)

    def emit_scheduler_status_changed(self, status: SchedulerStatus) -> None:
        """Emit a ``SchedulerStatus`` snapshot across threads."""
        self.scheduler_status_changed.emit(status)

    def emit_health_report_ready(self, report: EnvironmentHealthReport) -> None:
        """Emit a completed ``EnvironmentHealthReport`` across threads."""
        self.health_report_ready.emit(report)

    def emit_update_check_finished(self, result: UpdateCheckResult) -> None:
        """Emit an ``UpdateCheckResult`` across threads."""
        self.update_check_finished.emit(result)

    def emit_manifest_sync_finished(self, result: ManifestSyncResult) -> None:
        """Emit a ``ManifestSyncResult`` across threads."""
        self.manifest_sync_finished.emit(result)

    def emit_model_download_progress(self, progress: ModelDownloadProgress) -> None:
        """Emit a ``ModelDownloadProgress`` snapshot across threads."""
        self.model_download_progress.emit(progress)

    def emit_model_download_finished(self, result: ModelDownloadResult) -> None:
        """Emit a completed/cancelled/failed ``ModelDownloadResult`` across threads."""
        self.model_download_finished.emit(result)

    def emit_settings_changed(self, settings: AppSettings, changed_keys: frozenset[str]) -> None:
        """Emit updated settings across threads."""
        self.settings_changed.emit(settings, changed_keys)
