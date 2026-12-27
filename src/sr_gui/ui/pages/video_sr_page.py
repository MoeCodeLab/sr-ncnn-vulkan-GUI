"""Segmented batch video super-resolution queue page."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.scheduler import SchedulerStatus, TaskScheduler
from sr_gui.core.video_runner import VideoBatchRunner
from sr_gui.domain.errors import DomainError
from sr_gui.domain.jobs import (
    SUPPORTED_VIDEO_INPUT_EXTENSIONS,
    VideoProgressReport,
    VideoTask,
    VideoTaskStatus,
)
from sr_gui.domain.models import EnvironmentHealthReport, HealthStatus
from sr_gui.infra.job_repository import JobRepository
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.health_i18n import format_dependency_hint, format_dependency_summary
from sr_gui.ui.components.path_drop_widget import PathDropWidget
from sr_gui.ui.components.queue_status_banner import QueueStatusBanner
from sr_gui.ui.components.sr_params_widget import SrParamsWidget
from sr_gui.ui.models.task_table_models import VideoTaskTableModel
from sr_gui.ui.shell.icons import style_table_view

_VIDEO_EXT_SET: frozenset[str] = frozenset(SUPPORTED_VIDEO_INPUT_EXTENSIONS)
_VIDEO_FILE_FILTER = (
    f"Videos ({' '.join(f'*{ext}' for ext in SUPPORTED_VIDEO_INPUT_EXTENSIONS)});;All Files (*.*)"
)
_STAGE_LABELS: dict[str, str] = {
    "probing": "探测中",
    "upscaling": "超分中",
    "committing_segment": "保存分段",
    "concatenating": "封装合并中",
    "paused": "已暂停",
    "cancelled": "已取消",
    "done": "已完成",
}


def _format_eta(seconds: float | None) -> str:
    """Format remaining seconds into compact ``ss`` / ``mm:ss`` / ``hh:mm:ss``."""
    if seconds is None or seconds < 0:
        return "--"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    mins, secs = divmod(total, 60)
    if mins < 60:
        return f"{mins:02d}:{secs:02d}"
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}"


def _expand_video_paths(raw_paths: Sequence[str]) -> list[Path]:
    """Expand files and directories into a deduplicated list of candidate video files."""
    seen: set[str] = set()
    resolved: list[Path] = []
    for raw in raw_paths:
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir():
            candidates = sorted(
                (f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in _VIDEO_EXT_SET),
                key=lambda item: str(item).lower(),
            )
            for item in candidates:
                key = os.path.normcase(os.path.normpath(str(item)))
                if key not in seen:
                    seen.add(key)
                    resolved.append(item)
        else:
            key = os.path.normcase(os.path.normpath(str(p)))
            if key not in seen:
                seen.add(key)
                resolved.append(p)
    return resolved


def _resolve_unique_output_path(
    out_dir: Path,
    stem: str,
    container: str,
    claimed: set[str],
) -> Path:
    """Choose a non-colliding ``<stem>_sr[_N].<container>`` output path."""
    ext = container.strip().lstrip(".").lower() or "mkv"
    candidate = out_dir / f"{stem}_sr.{ext}"
    key = os.path.normcase(os.path.normpath(str(candidate)))
    if key not in claimed and not candidate.exists():
        claimed.add(key)
        return candidate
    idx = 2
    while True:
        candidate = out_dir / f"{stem}_sr_{idx}.{ext}"
        key = os.path.normcase(os.path.normpath(str(candidate)))
        if key not in claimed and not candidate.exists():
            claimed.add(key)
            return candidate
        idx += 1


class VideoSrPage(QWidget):
    """Split-pane queue management page for resumable segmented video super-resolution."""

    open_settings_requested = Signal()
    open_models_requested = Signal()
    preview_video_requested = Signal(str, str)
    compare_video_task_requested = Signal(object, str)
    jump_to_active_requested = Signal()
    queue_changed = Signal()

    def __init__(
        self,
        repository: JobRepository,
        model_catalog: ModelCatalogService,
        health_service: EnvironmentHealthService,
        scheduler: TaskScheduler,
        video_runner: VideoBatchRunner,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repository = repository
        self._model_catalog = model_catalog
        self._health_service = health_service
        self._scheduler = scheduler
        self._video_runner = video_runner
        self._video_ready = False
        self._pending_paths: list[str] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setHandleWidth(10)

        # ---- Left scrollable parameter column ----
        left_scroll = QScrollArea(self.main_splitter)
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setMinimumWidth(296)
        left_scroll.setMaximumWidth(460)

        left_content = QWidget(left_scroll)
        left_content.setObjectName("ScrollContent")
        left_layout = QVBoxLayout(left_content)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(10)

        self.drop_widget = PathDropWidget(
            allow_dirs=True,
            file_filter=_VIDEO_FILE_FILTER,
            prompt_text="拖拽视频文件或文件夹以创建分段超分任务",
            default_status_text="未选择视频文件",
            parent=left_content,
        )
        self.drop_widget.paths_dropped.connect(self._on_paths_dropped)
        self.drop_widget.cleared.connect(self._on_paths_cleared)
        self.selected_label = self.drop_widget.selected_label
        left_layout.addWidget(self.drop_widget)

        self.params_widget = SrParamsWidget(mode="video", parent=left_content)
        self.params_widget.params_changed.connect(self._refresh_start_enabled)
        self.params_widget.open_models_requested.connect(self.open_models_requested.emit)
        left_layout.addWidget(self.params_widget)

        self.add_task_btn = QPushButton(self.tr("加入视频队列"), left_content)
        self.add_task_btn.setMinimumHeight(34)
        self.add_task_btn.clicked.connect(self._on_add_tasks)
        left_layout.addWidget(self.add_task_btn)
        left_layout.addStretch(1)

        left_scroll.setWidget(left_content)
        self.main_splitter.addWidget(left_scroll)

        # ---- Right FFmpeg gate, toolbar, progress & task table ----
        right_pane = QWidget(self.main_splitter)
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        self.ffmpeg_gate_banner = QFrame(right_pane)
        self.ffmpeg_gate_banner.setObjectName("InlineWarnBanner")
        gate_row = QHBoxLayout(self.ffmpeg_gate_banner)
        gate_row.setContentsMargins(12, 8, 12, 8)
        gate_row.setSpacing(10)
        self.ffmpeg_gate_label = QLabel("", self.ffmpeg_gate_banner)
        self.ffmpeg_gate_label.setProperty("status", "warn")
        self.ffmpeg_gate_label.setWordWrap(True)
        self.go_settings_btn = QPushButton(self.tr("配置 FFmpeg"), self.ffmpeg_gate_banner)
        self.go_settings_btn.clicked.connect(self.open_settings_requested.emit)
        gate_row.addWidget(self.ffmpeg_gate_label, 1)
        gate_row.addWidget(self.go_settings_btn)
        self.ffmpeg_gate_label.setVisible(False)
        self.go_settings_btn.setVisible(False)
        self.ffmpeg_gate_banner.setVisible(False)
        right_layout.addWidget(self.ffmpeg_gate_banner)

        action_card = QFrame(right_pane)
        action_card.setProperty("role", "card")
        actions = QHBoxLayout(action_card)
        actions.setContentsMargins(10, 8, 10, 8)
        actions.setSpacing(8)

        # Single solid primary button on this page
        self.start_btn = QPushButton(self.tr("开始"), action_card)
        self.start_btn.setProperty("role", "primary")
        self.start_btn.setEnabled(False)
        self.start_btn.setToolTip(
            self.tr("按顺序串行执行队列中的待处理任务（每次同时执行 1 个任务）")
        )
        self.start_btn.clicked.connect(self._on_start_clicked)

        self.pause_btn = QPushButton(self.tr("暂停"), action_card)
        self.pause_btn.setToolTip(self.tr("当前分段完成后暂停"))
        self.pause_btn.clicked.connect(self._on_pause_clicked)
        self.resume_btn = QPushButton(self.tr("继续"), action_card)
        self.resume_btn.clicked.connect(self._on_resume_selected)

        self.more_btn = QPushButton(self.tr("更多"), action_card)
        self._more_menu = QMenu(self.more_btn)
        self._open_dir_action = self._more_menu.addAction(self.tr("打开输出目录"))
        self._open_dir_action.triggered.connect(self._on_open_output_dir)
        self._more_menu.addSeparator()
        self._vfr_action = self._more_menu.addAction(self.tr("允许 VFR 转 CFR"))
        self._vfr_action.triggered.connect(self._on_confirm_vfr)
        self._skip_sub_action = self._more_menu.addAction(self.tr("跳过不兼容字幕"))
        self._skip_sub_action.triggered.connect(self._on_skip_incompatible_subs)
        self._more_menu.addSeparator()
        self._cleanup_action = self._more_menu.addAction(self.tr("清理临时分段"))
        self._cleanup_action.triggered.connect(self._on_cleanup_selected)
        self._delete_action = self._more_menu.addAction(self.tr("删除任务"))
        self._delete_action.triggered.connect(self._on_delete_selected)
        self.more_btn.setMenu(self._more_menu)

        for btn in (self.start_btn, self.pause_btn, self.resume_btn):
            actions.addWidget(btn)
        actions.addStretch(1)
        actions.addWidget(self.more_btn)
        right_layout.addWidget(action_card)

        self.queue_banner = QueueStatusBanner("video", right_pane)
        self.queue_banner.jump_to_active_requested.connect(self.jump_to_active_requested.emit)
        right_layout.addWidget(self.queue_banner)

        self.progress_card = QFrame(right_pane)
        self.progress_card.setProperty("role", "card")
        prog_layout = QVBoxLayout(self.progress_card)
        prog_layout.setContentsMargins(12, 10, 12, 10)
        prog_layout.setSpacing(6)
        self.progress_bar = QProgressBar(self.progress_card)
        self.progress_bar.setRange(0, 100)
        self.progress_label = QLabel(self.tr("空闲"), self.progress_card)
        self.progress_label.setProperty("role", "secondary")
        prog_layout.addWidget(self.progress_bar)
        prog_layout.addWidget(self.progress_label)
        self.progress_card.setVisible(False)
        right_layout.addWidget(self.progress_card)

        self.tasks_header = QLabel(self.tr("视频任务"), right_pane)
        self.tasks_header.setProperty("role", "sectionTitle")
        right_layout.addWidget(self.tasks_header)

        self.task_model = VideoTaskTableModel(self)
        self.task_table = QTableView(right_pane)
        self.task_table.setModel(self.task_model)
        self.task_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.task_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.task_table.horizontalHeader().setStretchLastSection(True)
        self.task_table.setMinimumHeight(180)
        self.task_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.task_table.customContextMenuRequested.connect(self._on_task_context_menu)
        self.task_table.doubleClicked.connect(self._on_task_double_clicked)
        style_table_view(self.task_table)
        selection_model = self.task_table.selectionModel()
        if selection_model is not None:
            selection_model.selectionChanged.connect(lambda *_: self._sync_error_detail())
            selection_model.currentRowChanged.connect(lambda *_: self._sync_error_detail())

        self.tasks_empty = EmptyStateWidget(
            "video",
            self.tr("暂无视频任务"),
            self.tr("在左侧拖入视频文件后加入队列"),
            parent=right_pane,
        )
        self.tasks_empty.primary_clicked.connect(self.open_settings_requested.emit)
        self.tasks_stack = QStackedWidget(right_pane)
        self.tasks_stack.addWidget(self.tasks_empty)
        self.tasks_stack.addWidget(self.task_table)
        right_layout.addWidget(self.tasks_stack, 1)

        self.error_detail_card = QFrame(right_pane)
        self.error_detail_card.setProperty("role", "card")
        err_layout = QVBoxLayout(self.error_detail_card)
        err_layout.setContentsMargins(12, 10, 12, 10)
        err_layout.setSpacing(6)

        err_header = QHBoxLayout()
        err_header.setContentsMargins(0, 0, 0, 0)
        err_header.setSpacing(8)
        self.error_detail_title = QLabel(self.tr("报错信息"), self.error_detail_card)
        self.error_detail_title.setProperty("status", "error")
        self.copy_error_btn = QPushButton(self.tr("复制报错信息"), self.error_detail_card)
        self.copy_error_btn.clicked.connect(self._on_copy_error_selected)
        err_header.addWidget(self.error_detail_title)
        err_header.addStretch(1)
        err_header.addWidget(self.copy_error_btn)
        err_layout.addLayout(err_header)

        self.error_detail_edit = QPlainTextEdit(self.error_detail_card)
        self.error_detail_edit.setReadOnly(True)
        self.error_detail_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.error_detail_edit.setMinimumHeight(96)
        self.error_detail_edit.setMaximumHeight(160)
        err_layout.addWidget(self.error_detail_edit)

        self.error_detail_card.setVisible(False)
        right_layout.addWidget(self.error_detail_card)

        self._copy_feedback_timer = QTimer(self)
        self._copy_feedback_timer.setSingleShot(True)
        self._copy_feedback_timer.timeout.connect(self._reset_copy_error_label)

        self.main_splitter.addWidget(right_pane)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([340, 680])
        root.addWidget(self.main_splitter)

        self.reload_tasks()
        self.refresh_models()

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to embedded drop zone, params, and empty state."""
        self.drop_widget.set_theme(effective_theme)
        self.params_widget.set_theme(effective_theme)
        self.tasks_empty.set_theme(effective_theme)

    def retranslate_ui(self) -> None:
        """Refresh all translated labels across the video super-resolution page."""
        self.drop_widget.retranslate_ui()
        self.params_widget.retranslate_ui()
        self.queue_banner.retranslate_ui()
        self.add_task_btn.setText(self.tr("加入视频队列"))
        self.go_settings_btn.setText(self.tr("配置 FFmpeg"))
        self.start_btn.setText(self.tr("开始"))
        self.pause_btn.setText(self.tr("暂停"))
        self.pause_btn.setToolTip(self.tr("当前分段完成后暂停"))
        self.resume_btn.setText(self.tr("继续"))
        self.more_btn.setText(self.tr("更多"))
        self._open_dir_action.setText(self.tr("打开输出目录"))
        self._vfr_action.setText(self.tr("允许 VFR 转 CFR"))
        self._skip_sub_action.setText(self.tr("跳过不兼容字幕"))
        self._cleanup_action.setText(self.tr("清理临时分段"))
        self._delete_action.setText(self.tr("删除任务"))
        self.tasks_header.setText(self.tr("视频任务"))
        self.error_detail_title.setText(self.tr("报错信息"))
        if not self.progress_card.isVisible():
            self.progress_label.setText(self.tr("空闲"))
        self.task_model.refresh_headers()
        self.apply_scheduler_status(self._scheduler.status_snapshot())
        if self._copy_feedback_timer.isActive():
            self.copy_error_btn.setText(self.tr("已复制"))
        else:
            self.copy_error_btn.setText(self.tr("复制报错信息"))
        self._sync_error_detail()

    def apply_scheduler_status(self, status: SchedulerStatus) -> None:
        """Reflect live serial scheduler state in the queue banner and Start tooltip."""
        self.queue_banner.apply_scheduler_status(status)
        if status.active_task_id is not None:
            name = status.active_task_name or status.active_task_id
            self.start_btn.setToolTip(
                self.tr("当前正在执行「{0}」（每次仅执行 1 个任务），新任务将在完成后自动开始").format(
                    name
                )
            )
        else:
            self.start_btn.setToolTip(
                self.tr("按顺序串行执行队列中的待处理任务（每次同时执行 1 个任务）")
            )

    def _sync_empty_state(self) -> None:
        self.tasks_stack.setCurrentWidget(
            self.task_table if self.task_model.rowCount() > 0 else self.tasks_empty
        )
        self._sync_error_detail()

    def _sync_error_detail(self) -> None:
        task = self._selected_task()
        msg = task.error_msg.strip() if task is not None else ""
        if not msg or task is None:
            self.error_detail_edit.clear()
            self.error_detail_card.setVisible(False)
            return
        is_failed = task.status == VideoTaskStatus.FAILED
        self.error_detail_title.setText(
            self.tr("报错信息") if is_failed else self.tr("任务说明")
        )
        status_prop = "error" if is_failed else "warn"
        if self.error_detail_title.property("status") != status_prop:
            self.error_detail_title.setProperty("status", status_prop)
            self.error_detail_title.style().unpolish(self.error_detail_title)
            self.error_detail_title.style().polish(self.error_detail_title)
        if self.error_detail_edit.toPlainText() != task.error_msg:
            self.error_detail_edit.setPlainText(task.error_msg)
        self.error_detail_card.setVisible(True)

    def _on_copy_error_selected(self) -> None:
        task = self._selected_task()
        if task is None or not task.error_msg.strip():
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(task.error_msg)
        self.copy_error_btn.setText(self.tr("已复制"))
        self._copy_feedback_timer.start(1800)

    def _reset_copy_error_label(self) -> None:
        self.copy_error_btn.setText(self.tr("复制报错信息"))

    def refresh_models(self) -> None:
        """Reload video-compatible models (excluding auto-route models)."""
        self.params_widget.set_models(self._model_catalog.group_models(for_video=True))

    def reload_tasks(self) -> None:
        """Reload video tasks from SQLite."""
        self.task_model.set_tasks(self._repository.list_video_tasks())
        self._sync_empty_state()

    def apply_health_report(self, report: EnvironmentHealthReport) -> None:
        """Gate the Start button and FFmpeg prompt from ``EnvironmentHealthReport``."""
        self._video_ready = report.video_sr_ready
        caps = self._health_service.last_ffmpeg_capabilities
        if caps is not None:
            self.params_widget.set_ffmpeg_capabilities(caps)
        missing_ff = report.ffmpeg.status != HealthStatus.OK
        self.ffmpeg_gate_banner.setVisible(missing_ff)
        self.ffmpeg_gate_label.setVisible(missing_ff)
        self.go_settings_btn.setVisible(missing_ff)
        if missing_ff:
            hint = format_dependency_hint(report.ffmpeg) or format_dependency_summary(report.ffmpeg)
            self.ffmpeg_gate_label.setText(hint)
            self.tasks_empty.set_content(
                icon_kind="warning",
                title=self.tr("需要配置 FFmpeg"),
                subtitle=hint,
                primary_text=self.tr("配置 FFmpeg"),
            )
        else:
            self.tasks_empty.set_content(
                icon_kind="video",
                title=self.tr("暂无视频任务"),
                subtitle=self.tr("在左侧拖入视频文件后加入队列"),
                primary_text="",
            )
        self._refresh_start_enabled()
        self._sync_empty_state()

    def _refresh_start_enabled(self) -> None:
        self.start_btn.setEnabled(self._video_ready and self.params_widget.is_valid())

    def on_task_updated(self, task: VideoTask) -> None:
        """Update the projected video task row via coalesced notification."""
        self.task_model.upsert_task(task)
        self._sync_empty_state()

    def on_progress_updated(self, report: VideoProgressReport) -> None:
        """Update live stage, percentage, FPS, segment index, and ETA."""
        self.progress_card.setVisible(True)
        self.progress_bar.setValue(int(max(0.0, min(100.0, report.percent))))
        stage_text = self.tr(_STAGE_LABELS.get(report.stage, report.stage))
        eta_text = _format_eta(report.eta)
        self.progress_label.setText(
            f"{stage_text} | 分段 {report.segment_index + 1}/{report.total_segments or '?'} | "
            f"{report.frames}/{report.total_frames or '?'} | {report.fps:.2f} fps | ETA {eta_text}"
        )

    def _on_paths_dropped(self, paths: list[str]) -> None:
        expanded = _expand_video_paths(paths)
        self._pending_paths = [str(p) for p in expanded]
        if not self._pending_paths:
            self.drop_widget.set_selected_summary(
                self.tr("所选目录中未找到支持的视频文件"),
                has_selection=False,
            )
            return
        text = (
            self._pending_paths[0]
            if len(self._pending_paths) == 1
            else self.tr("已选择 {0} 个视频").format(len(self._pending_paths))
        )
        self.drop_widget.set_selected_summary(text, has_selection=True)

    def _on_paths_cleared(self) -> None:
        self._pending_paths = []

    def _selected_task(self) -> VideoTask | None:
        indexes = self.task_table.selectionModel().selectedRows()
        if not indexes:
            return None
        return self.task_model.task_at(indexes[0].row())

    def _task_model_display_name(self, task: VideoTask) -> str:
        spec = self._model_catalog.get_model(task.model_key)
        name = spec.display_name if spec is not None else task.model_key
        return f"{name} (TTA)" if task.tta else name

    def _on_task_context_menu(self, pos: QPoint) -> None:
        task = self._selected_task()
        if task is None:
            return
        src_exists = Path(task.src_path).is_file()
        dst_exists = task.status == VideoTaskStatus.COMPLETED and Path(task.dst_path).is_file()
        can_compare = src_exists and dst_exists

        menu = QMenu(self.task_table)
        preview_src_act = menu.addAction(self.tr("预览原视频"), self._on_preview_src_selected)
        preview_src_act.setEnabled(src_exists)
        play_dst_act = menu.addAction(self.tr("播放结果视频"), self._on_play_dst_selected)
        play_dst_act.setEnabled(dst_exists)
        compare_act = menu.addAction(self.tr("对比原/结果视频"), self._on_compare_selected)
        compare_act.setEnabled(can_compare)
        menu.addSeparator()
        menu.addAction(self.tr("打开输出目录"), self._on_open_output_dir)
        copy_err_act = menu.addAction(self.tr("复制报错信息"), self._on_copy_error_selected)
        copy_err_act.setEnabled(bool(task.error_msg.strip()))
        menu.addSeparator()
        menu.addAction(self.tr("继续"), self._on_resume_selected)
        menu.addAction(self.tr("允许 VFR 转 CFR"), self._on_confirm_vfr)
        menu.addAction(self.tr("跳过不兼容字幕"), self._on_skip_incompatible_subs)
        menu.addSeparator()
        menu.addAction(self.tr("清理临时分段"), self._on_cleanup_selected)
        menu.addAction(self.tr("删除任务"), self._on_delete_selected)
        menu.exec(self.task_table.viewport().mapToGlobal(pos))

    def _on_task_double_clicked(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        if (
            task.status == VideoTaskStatus.COMPLETED
            and Path(task.src_path).is_file()
            and Path(task.dst_path).is_file()
        ):
            self.compare_video_task_requested.emit(task, self._task_model_display_name(task))

    def _on_preview_src_selected(self) -> None:
        task = self._selected_task()
        if task is not None and Path(task.src_path).is_file():
            self.preview_video_requested.emit(task.src_path, Path(task.src_path).name)

    def _on_play_dst_selected(self) -> None:
        task = self._selected_task()
        if (
            task is not None
            and task.status == VideoTaskStatus.COMPLETED
            and Path(task.dst_path).is_file()
        ):
            self.preview_video_requested.emit(task.dst_path, Path(task.dst_path).name)

    def _on_compare_selected(self) -> None:
        task = self._selected_task()
        if (
            task is not None
            and task.status == VideoTaskStatus.COMPLETED
            and Path(task.src_path).is_file()
            and Path(task.dst_path).is_file()
        ):
            self.compare_video_task_requested.emit(task, self._task_model_display_name(task))

    def _on_add_tasks(self) -> None:
        if not self._pending_paths:
            QMessageBox.information(self, self.tr("提示"), self.tr("请先选择视频文件"))
            return
        if not self.params_widget.is_valid():
            QMessageBox.warning(self, self.tr("参数不兼容"), self.params_widget.validation_error())
            return
        model_key = self.params_widget.selected_model_key()
        if not model_key:
            QMessageBox.warning(self, self.tr("提示"), self.tr("请选择有效的超分模型"))
            return

        params = self.params_widget.build_video_params()
        out_override = self.params_widget.output_dir()
        claimed = {
            os.path.normcase(os.path.normpath(t.dst_path))
            for t in self._repository.list_video_tasks()
        }
        added_count = len(self._pending_paths)
        for raw_src in self._pending_paths:
            src = Path(raw_src)
            out_dir = Path(out_override) if out_override else src.parent
            dst = _resolve_unique_output_path(out_dir, src.stem, params.container, claimed)
            created = self._video_runner.create_task(
                task_id=uuid.uuid4().hex[:12],
                name=src.name,
                src_path=src,
                dst_path=dst,
                model_key=model_key,
                tta=False,
                params=params,
            )
            self.task_model.upsert_task(created)
        self._pending_paths = []
        self.drop_widget.set_selected_summary(self.tr("未选择视频文件"), has_selection=False)
        self._sync_empty_state()
        self._scheduler.trigger()
        status = self._scheduler.status_snapshot()
        if status.active_task_id is not None:
            active_name = status.active_task_name or status.active_task_id
            active_kind_label = (
                self.tr("图片") if status.active_kind == "image" else self.tr("视频")
            )
            self.queue_banner.show_feedback(
                "info",
                self.tr("已排队"),
                self.tr(
                    "已加入 {0} 个视频任务；当前正在执行{1}任务「{2}」，将在其完成后自动开始"
                ).format(added_count, active_kind_label, active_name),
                show_jump=status.active_kind != "video",
            )
        elif status.running:
            self.queue_banner.show_feedback(
                "ok",
                self.tr("已加入"),
                self.tr("已加入 {0} 个视频任务，正在开始处理…").format(added_count),
            )
        else:
            self.queue_banner.show_feedback(
                "info",
                self.tr("已加入队列"),
                self.tr(
                    "已加入 {0} 个视频任务（当前共 {1} 个待处理），点击「开始」启动处理"
                ).format(added_count, status.queued_video_count),
            )
        self.queue_changed.emit()

    def _on_start_clicked(self) -> None:
        status = self._scheduler.status_snapshot()
        if status.active_task_id is not None:
            self._scheduler.start()
            active_name = status.active_task_name or status.active_task_id
            active_kind_label = (
                self.tr("图片") if status.active_kind == "image" else self.tr("视频")
            )
            show_jump = status.active_kind != "video"
            if status.queued_video_count > 0:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」，每次仅支持同时运行 1 个任务；"
                    "本页 {2} 个排队任务将在完成后自动开始"
                ).format(active_kind_label, active_name, status.queued_video_count)
            elif self._pending_paths:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」，每次仅支持同时运行 1 个任务；"
                    "请先点击左侧「加入视频队列」排队等待"
                ).format(active_kind_label, active_name)
            elif status.paused_video_count > 0:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」，每次仅支持同时运行 1 个任务；"
                    "如需随后执行已暂停任务，请选中后点击「继续」加入排队"
                ).format(active_kind_label, active_name)
            else:
                msg = self.tr("当前正在执行{0}任务「{1}」，每次仅支持同时运行 1 个任务").format(
                    active_kind_label, active_name
                )
            self.queue_banner.show_feedback(
                "warn", self.tr("单任务执行中"), msg, show_jump=show_jump
            )
            return

        if status.busy:
            self.queue_banner.show_feedback(
                "warn",
                self.tr("引擎忙"),
                self.tr("超分引擎正被预览试跑或模型检测占用，请稍候完成后再试"),
            )
            return

        if status.queued_video_count > 0:
            self._scheduler.start()
            self.queue_banner.show_feedback(
                "ok",
                self.tr("已开始"),
                self.tr("已启动队列，共 {0} 个视频任务将按顺序串行执行…").format(
                    status.queued_video_count
                ),
            )
            self.queue_changed.emit()
            return

        if self._pending_paths:
            self.queue_banner.show_feedback(
                "warn",
                self.tr("未加入队列"),
                self.tr("已选择视频文件，请先点击左侧「加入视频队列」后再开始"),
            )
            return

        if status.queued_image_count > 0:
            self._scheduler.start()
            self.queue_banner.show_feedback(
                "info",
                self.tr("已启动"),
                self.tr("本页没有排队任务，已启动队列处理图片页面的 {0} 个排队任务").format(
                    status.queued_image_count
                ),
                show_jump=True,
            )
            self.queue_changed.emit()
            return

        if status.paused_video_count > 0:
            self.queue_banner.show_feedback(
                "warn",
                self.tr("无排队任务"),
                self.tr(
                    "当前没有排队中的任务；列表中有 {0} 个已暂停任务，请选中后点击「继续」恢复"
                ).format(status.paused_video_count),
            )
            return

        self.queue_banner.show_feedback(
            "warn",
            self.tr("队列为空"),
            self.tr("队列中没有待处理任务，请先在左侧选择视频并点击「加入视频队列」"),
        )

    def _on_pause_clicked(self) -> None:
        if self._scheduler.pause_active():
            self.queue_banner.show_feedback(
                "info",
                self.tr("正在暂停"),
                self.tr("已请求暂停当前任务，当前分段完成后生效…"),
            )
        else:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("当前没有正在执行的任务")
            )

    def _on_open_output_dir(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        target_dir = Path(task.dst_path).parent
        if not target_dir.exists():
            QMessageBox.information(
                self,
                self.tr("提示"),
                self.tr("输出目录不存在：{0}").format(str(target_dir)),
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target_dir)))

    def _on_resume_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("请先在任务列表中选中要继续的任务")
            )
            return
        if task.status in (
            VideoTaskStatus.PROBING,
            VideoTaskStatus.RUNNING,
            VideoTaskStatus.MUXING,
        ):
            self.queue_banner.show_feedback(
                "info", self.tr("执行中"), self.tr("任务「{0}」正在执行中").format(task.name)
            )
            return
        if task.status == VideoTaskStatus.QUEUED:
            status = self._scheduler.status_snapshot()
            self._scheduler.start()
            if status.active_task_id is not None:
                active_name = status.active_task_name or status.active_task_id
                self.queue_banner.show_feedback(
                    "info",
                    self.tr("排队中"),
                    self.tr("任务「{0}」已在排队中，将在「{1}」完成后自动开始").format(
                        task.name, active_name
                    ),
                    show_jump=status.active_kind != "video",
                )
            else:
                self.queue_banner.show_feedback(
                    "ok",
                    self.tr("已开始"),
                    self.tr("任务「{0}」已在排队中，正在开始处理…").format(task.name),
                )
            self.queue_changed.emit()
            return
        if task.status != VideoTaskStatus.PAUSED:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("只有已暂停的任务可以继续")
            )
            return
        try:
            resumed = self._scheduler.resume_task(task.id)
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("无法继续任务"), str(exc))
            return
        if resumed:
            status = self._scheduler.status_snapshot()
            self._scheduler.start()
            self.reload_tasks()
            if status.active_task_id is not None:
                active_name = status.active_task_name or status.active_task_id
                self.queue_banner.show_feedback(
                    "info",
                    self.tr("已排队"),
                    self.tr("任务「{0}」已重新加入排队，将在「{1}」完成后自动开始").format(
                        task.name, active_name
                    ),
                    show_jump=status.active_kind != "video",
                )
            else:
                self.queue_banner.show_feedback(
                    "ok",
                    self.tr("已继续"),
                    self.tr("已恢复任务「{0}」，正在开始处理…").format(task.name),
                )
            self.queue_changed.emit()

    def _on_confirm_vfr(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        self._repository.update_video_task(task.id, allow_vfr_to_cfr=True)
        try:
            self._scheduler.resume_task(task.id)
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("无法继续任务"), str(exc))
            return
        self._scheduler.start()
        self.reload_tasks()
        self.queue_changed.emit()

    def _on_skip_incompatible_subs(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        new_params = replace(task.params, subtitle_policy="skip_incompatible")
        self._repository.update_video_task(task.id, params=new_params)
        try:
            self._scheduler.resume_task(task.id)
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("无法继续任务"), str(exc))
            return
        self._scheduler.start()
        self.reload_tasks()
        self.queue_changed.emit()

    def _on_cleanup_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        ans = QMessageBox.question(
            self,
            self.tr("确认清理"),
            self.tr("确定放弃进度并清理该任务的临时分段吗？"),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._video_runner.cleanup_task_work_dir(task.id)
        self._repository.update_video_task(task.id, done_frames=0, done_segments=0)
        self.reload_tasks()

    def _on_delete_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        ans = QMessageBox.question(
            self,
            self.tr("确认删除"),
            self.tr("确定删除选中的视频任务吗？"),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self._video_runner.cleanup_task_work_dir(task.id)
        self._repository.delete_video_task(task.id)
        self.reload_tasks()
        self.queue_changed.emit()
