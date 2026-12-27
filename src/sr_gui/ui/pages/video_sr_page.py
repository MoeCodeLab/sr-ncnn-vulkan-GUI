"""Segmented batch video super-resolution queue page."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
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
from sr_gui.core.scheduler import TaskScheduler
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
        self.start_btn.clicked.connect(self._scheduler.start)

        self.pause_btn = QPushButton(self.tr("暂停"), action_card)
        self.pause_btn.setToolTip(self.tr("当前分段完成后暂停"))
        self.pause_btn.clicked.connect(self._scheduler.pause_active)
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

        tasks_header = QLabel(self.tr("视频任务"), right_pane)
        tasks_header.setProperty("role", "sectionTitle")
        right_layout.addWidget(tasks_header)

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
        """Refresh translated labels on embedded parameter controls."""
        self.params_widget.retranslate_ui()

    def _sync_empty_state(self) -> None:
        self.tasks_stack.setCurrentWidget(
            self.task_table if self.task_model.rowCount() > 0 else self.tasks_empty
        )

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
                tta=self.params_widget.tta_enabled(),
                params=params,
            )
            self.task_model.upsert_task(created)
        self._pending_paths = []
        self.drop_widget.set_selected_summary(self.tr("未选择视频文件"), has_selection=False)
        self._sync_empty_state()
        self._scheduler.trigger()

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
            return
        try:
            self._scheduler.resume_task(task.id)
            self.reload_tasks()
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("无法继续任务"), str(exc))

    def _on_confirm_vfr(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        self._repository.update_video_task(task.id, allow_vfr_to_cfr=True)
        self._scheduler.resume_task(task.id)
        self.reload_tasks()

    def _on_skip_incompatible_subs(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        new_params = replace(task.params, subtitle_policy="skip_incompatible")
        self._repository.update_video_task(task.id, params=new_params)
        self._scheduler.resume_task(task.id)
        self.reload_tasks()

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
