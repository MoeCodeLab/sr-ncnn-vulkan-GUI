"""In-memory Qt table models with 150 ms coalesced ``dataChanged`` notifications."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import (
    QAbstractTableModel,
    QCoreApplication,
    QEvent,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    QTimer,
)

from sr_gui.core.model_downloader import ModelRemoteSummary
from sr_gui.domain.jobs import (
    ImageItemStatus,
    ImageTask,
    ImageTaskItem,
    VideoFrameRateStatus,
    VideoTask,
)
from sr_gui.domain.models import ModelSpec
from sr_gui.ui.components.model_tags import MODEL_TAGS_ROLE, format_model_tags_compact

COALESCE_INTERVAL_MS = 150
_INVALID_INDEX = QModelIndex()


class _CoalescingTableModel(QAbstractTableModel):
    """Base model batching row updates over a 150 ms timer (zero DB reads in ``data()``)."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dirty_rows: set[int] = set()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(COALESCE_INTERVAL_MS)
        self._timer.timeout.connect(self.flush_pending_updates)

    def _mark_row_dirty(self, row: int) -> None:
        self._dirty_rows.add(row)
        if not self._timer.isActive():
            self._timer.start()

    def flush_pending_updates(self) -> None:
        """Emit a single coalesced ``dataChanged`` covering all dirty rows."""
        if not self._dirty_rows:
            return
        rows = sorted(self._dirty_rows)
        self._dirty_rows.clear()
        col_count = self.columnCount()
        if col_count <= 0:
            return
        top_left = self.index(rows[0], 0)
        bottom_right = self.index(rows[-1], col_count - 1)
        self.dataChanged.emit(top_left, bottom_right)

    @property
    def has_pending_updates(self) -> bool:
        """Return True when updates are buffered awaiting the 150 ms timer."""
        return bool(self._dirty_rows)


class ImageTaskTableModel(_CoalescingTableModel):
    """Memory projection model for the batch image task queue."""

    HEADERS = ("任务名称", "状态", "模型", "进度", "失败", "输出目录")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[ImageTask] = []

    def rowCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of projected table rows."""
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of table columns."""
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return horizontal header labels."""
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.tr(self.HEADERS[section])
        return None

    def refresh_headers(self) -> None:
        """Notify attached views that translated header labels changed."""
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.HEADERS) - 1)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return display data from the in-memory projection."""
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        task = self._rows[index.row()]
        col = index.column()
        if col == 0:
            return task.name
        if col == 1:
            return task.status.value
        if col == 2:
            return f"{task.model_key}{' (TTA)' if task.tta else ''}"
        if col == 3:
            done_total = task.done_count + task.skipped_count
            return f"{done_total}/{task.total_count}"
        if col == 4:
            return str(task.failed_count)
        if col == 5:
            return task.output_root
        return None

    def set_tasks(self, tasks: Sequence[ImageTask]) -> None:
        """Replace all projected rows."""
        self.beginResetModel()
        self._rows = list(tasks)
        self._dirty_rows.clear()
        self.endResetModel()

    def upsert_task(self, task: ImageTask) -> None:
        """Insert a new task row or coalesce an update to an existing row."""
        for idx, existing in enumerate(self._rows):
            if existing.id == task.id:
                self._rows[idx] = task
                self._mark_row_dirty(idx)
                return
        pos = len(self._rows)
        self.beginInsertRows(QModelIndex(), pos, pos)
        self._rows.append(task)
        self.endInsertRows()

    def task_at(self, row: int) -> ImageTask | None:
        """Return the projected ``ImageTask`` at ``row``."""
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None


class ImageItemTableModel(_CoalescingTableModel):
    """Memory projection model for per-image items of the selected task."""

    HEADERS = ("源文件", "状态", "输入尺寸", "输出尺寸", "耗时 (ms)", "错误")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[ImageTaskItem] = []

    def rowCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of projected table rows."""
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of table columns."""
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return horizontal header labels."""
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.tr(self.HEADERS[section])
        return None

    def refresh_headers(self) -> None:
        """Notify attached views that translated header labels changed."""
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.HEADERS) - 1)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return display data from the in-memory projection."""
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        item = self._rows[index.row()]
        col = index.column()
        if col == 0:
            return item.src_path
        if col == 1:
            return item.status.value
        if col == 2:
            return f"{item.in_w}x{item.in_h}" if item.in_w else ""
        if col == 3:
            return f"{item.out_w}x{item.out_h}" if item.out_w else ""
        if col == 4:
            return f"{item.tick_s * 1000.0:.1f}" if item.tick_s > 0 else ""
        if col == 5:
            return item.error_msg
        return None

    def set_items(self, items: Sequence[ImageTaskItem]) -> None:
        """Replace all projected item rows."""
        self.beginResetModel()
        self._rows = list(items)
        self._dirty_rows.clear()
        self.endResetModel()

    def upsert_item(self, item: ImageTaskItem) -> None:
        """Coalesce an update for an existing item row or append a new one."""
        for idx, existing in enumerate(self._rows):
            if existing.id is not None and existing.id == item.id:
                self._rows[idx] = item
                self._mark_row_dirty(idx)
                return
        pos = len(self._rows)
        self.beginInsertRows(QModelIndex(), pos, pos)
        self._rows.append(item)
        self.endInsertRows()

    def item_at(self, row: int) -> ImageTaskItem | None:
        """Return the projected ``ImageTaskItem`` at ``row``."""
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None

    def processing_count(self) -> int:
        """Return the number of items currently in ``PROCESSING`` state."""
        return sum(1 for item in self._rows if item.status == ImageItemStatus.PROCESSING)


class VideoTaskTableModel(_CoalescingTableModel):
    """Memory projection model for the segmented video task queue."""

    HEADERS = ("任务名称", "状态", "模型", "分段", "帧进度", "VFR", "说明")
    _VFR_COLUMN = 5

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[VideoTask] = []
        self._lang_refresh_timer = QTimer(self)
        self._lang_refresh_timer.setSingleShot(True)
        self._lang_refresh_timer.setInterval(0)
        self._lang_refresh_timer.timeout.connect(self.refresh_translations)
        app = QCoreApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Coalesce application-level ``LanguageChange`` events into one column refresh."""
        if event.type() == QEvent.Type.LanguageChange and watched is QCoreApplication.instance():
            self.schedule_translation_refresh()
        return super().eventFilter(watched, event)

    def schedule_translation_refresh(self) -> None:
        """Schedule a coalesced display refresh for translated cells on the next event tick."""
        if not self._lang_refresh_timer.isActive():
            self._lang_refresh_timer.start()

    def refresh_translations(self) -> None:
        """Emit a single display refresh signal for the translated VFR status column."""
        if self._lang_refresh_timer.isActive():
            self._lang_refresh_timer.stop()
        if self._rows:
            self.dataChanged.emit(
                self.index(0, self._VFR_COLUMN),
                self.index(len(self._rows) - 1, self._VFR_COLUMN),
                [Qt.ItemDataRole.DisplayRole],
            )

    def rowCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of projected table rows."""
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of table columns."""
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return horizontal header labels."""
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.tr(self.HEADERS[section])
        return None

    def refresh_headers(self) -> None:
        """Notify attached views that translated header labels changed."""
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.HEADERS) - 1)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return display data from the in-memory projection."""
        if not index.isValid():
            return None
        task = self._rows[index.row()]
        col = index.column()
        if role == Qt.ItemDataRole.ToolTipRole:
            return task.error_msg if col == 6 and task.error_msg else None
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if col == 0:
            return task.name
        if col == 1:
            return task.status.value
        if col == 2:
            return f"{task.model_key}{' (TTA)' if task.tta else ''}"
        if col == 3:
            return f"{task.done_segments}/{task.total_segments or '?'}"
        if col == 4:
            return f"{task.done_frames}/{task.total_frames or '?'}"
        if col == 5:
            if task.vfr_status == VideoFrameRateStatus.VFR or task.is_vfr:
                return "VFR"
            if task.vfr_status == VideoFrameRateStatus.CFR:
                return "CFR"
            if task.vfr_status == VideoFrameRateStatus.INCOMPLETE:
                return self.tr("未完成")
            return self.tr("未知")
        if col == 6:
            return task.error_msg
        return None

    def set_tasks(self, tasks: Sequence[VideoTask]) -> None:
        """Replace all projected video task rows."""
        self.beginResetModel()
        self._rows = list(tasks)
        self._dirty_rows.clear()
        self.endResetModel()

    def upsert_task(self, task: VideoTask) -> None:
        """Insert a video task or coalesce updates to an existing row."""
        for idx, existing in enumerate(self._rows):
            if existing.id == task.id:
                self._rows[idx] = task
                self._mark_row_dirty(idx)
                return
        pos = len(self._rows)
        self.beginInsertRows(QModelIndex(), pos, pos)
        self._rows.append(task)
        self.endInsertRows()

    def task_at(self, row: int) -> VideoTask | None:
        """Return the projected ``VideoTask`` at ``row``."""
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None


def _format_byte_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "-"
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


class ModelCatalogTableModel(QAbstractTableModel):
    """Memory projection model displaying built-in and custom models."""

    HEADERS = ("显示名称", "标签", "引擎", "倍率", "类型", "大小", "状态", "目录")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._rows: list[ModelSpec] = []
        self._remote_summaries: dict[str, ModelRemoteSummary] = {}
        self._active_download_key: str = ""
        self._active_download_pct: int = 0

    def rowCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of projected table rows."""
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(  # noqa: N802
        self, parent: QModelIndex | QPersistentModelIndex = _INVALID_INDEX
    ) -> int:
        """Return the number of table columns."""
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(  # noqa: N802
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return horizontal header labels."""
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.tr(self.HEADERS[section])
        return None

    def refresh_headers(self) -> None:
        """Notify attached views that translated header labels changed."""
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.HEADERS) - 1)

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        """Return display, tag-pill, and tooltip data from the in-memory projection."""
        if not index.isValid():
            return None
        spec = self._rows[index.row()]
        col = index.column()
        if role == MODEL_TAGS_ROLE and col == 1:
            return spec.tags
        if role == Qt.ItemDataRole.ToolTipRole:
            tag_text = format_model_tags_compact(spec.tags)
            if col == 0:
                return f"{spec.display_name}\n{spec.key}"
            if col == 1 and tag_text:
                return tag_text
            return None
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        key_str = str(spec.key)
        summary = self._remote_summaries.get(key_str)
        if col == 0:
            return spec.display_name
        if col == 1:
            return format_model_tags_compact(spec.tags)
        if col == 2:
            return spec.engine
        if col == 3:
            return f"{spec.scale}x"
        if col == 4:
            if spec.is_auto_route:
                return "AutoRoute"
            if spec.is_builtin:
                return "内置"
            if summary is not None and summary.needs_registration:
                return "远程扩展"
            return "自定义"
        if col == 5:
            return _format_byte_size(summary.total_size) if summary is not None else "-"
        if col == 6:
            if self._active_download_key and self._active_download_key == key_str:
                return f"DOWNLOADING {self._active_download_pct}%"
            if summary is not None and summary.state == "update_available":
                return "UPDATE"
            return spec.readiness.value.upper()
        if col == 7:
            return spec.model_dir
        return None

    def set_models(
        self,
        models: Sequence[ModelSpec],
        remote_summaries: dict[str, ModelRemoteSummary] | None = None,
    ) -> None:
        """Replace all projected model rows and optional remote manifest summaries."""
        self.beginResetModel()
        self._rows = list(models)
        if remote_summaries is not None:
            self._remote_summaries = dict(remote_summaries)
        self.endResetModel()

    def set_remote_summaries(self, remote_summaries: dict[str, ModelRemoteSummary]) -> None:
        """Update cached remote size/update summaries without resetting selection."""
        self._remote_summaries = dict(remote_summaries)
        if self._rows:
            self.dataChanged.emit(
                self.index(0, 5),
                self.index(len(self._rows) - 1, 6),
            )

    def set_active_download(self, model_key: str, percent: int = 0) -> None:
        """Update inline download percentage for the active model row."""
        prev_key = self._active_download_key
        self._active_download_key = model_key
        self._active_download_pct = max(0, min(100, int(percent)))
        for row_idx, spec in enumerate(self._rows):
            key_str = str(spec.key)
            if key_str in (prev_key, model_key):
                self.dataChanged.emit(self.index(row_idx, 6), self.index(row_idx, 6))

    def model_at(self, row: int) -> ModelSpec | None:
        """Return the ``ModelSpec`` at ``row``."""
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None
