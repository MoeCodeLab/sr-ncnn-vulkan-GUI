"""Batch image super-resolution queue and item detail page."""

from __future__ import annotations

import uuid
from pathlib import Path

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.image_planner import build_image_file_filter, default_output_root_for_files
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.scheduler import SchedulerStatus, TaskScheduler
from sr_gui.domain.errors import DomainError
from sr_gui.domain.jobs import ImageItemStatus, ImageTask, ImageTaskItem, ImageTaskStatus
from sr_gui.domain.models import EnvironmentHealthReport
from sr_gui.infra.job_repository import JobRepository
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.path_drop_widget import PathDropWidget
from sr_gui.ui.components.queue_status_banner import QueueStatusBanner
from sr_gui.ui.components.sr_params_widget import SrParamsWidget
from sr_gui.ui.models.task_table_models import ImageItemTableModel, ImageTaskTableModel
from sr_gui.ui.shell.icons import style_table_view


class ImageSrPage(QWidget):
    """Split-pane queue management page for multi-task batch image super-resolution."""

    compare_requested = Signal(object, str)
    open_settings_requested = Signal()
    open_models_requested = Signal()
    jump_to_active_requested = Signal()
    queue_changed = Signal()

    def __init__(
        self,
        repository: JobRepository,
        model_catalog: ModelCatalogService,
        scheduler: TaskScheduler,
        image_runner: ImageBatchRunner,
        parent: QWidget | None = None,
        *,
        config_store: ConfigStore | None = None,
    ) -> None:
        super().__init__(parent)
        self._repository = repository
        self._model_catalog = model_catalog
        self._scheduler = scheduler
        self._image_runner = image_runner
        self._config_store = config_store
        self._image_ready = False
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
            file_filter=build_image_file_filter(),
            prompt_text="拖拽图片或文件夹以创建批量超分任务",
            default_status_text="未选择输入路径",
            parent=left_content,
        )
        self.drop_widget.paths_dropped.connect(self._on_paths_dropped)
        self.drop_widget.cleared.connect(self._on_paths_cleared)
        self.selected_paths_label = self.drop_widget.selected_label
        left_layout.addWidget(self.drop_widget)

        self.params_widget = SrParamsWidget(mode="image", parent=left_content)
        self.params_widget.open_models_requested.connect(self.open_models_requested.emit)
        left_layout.addWidget(self.params_widget)

        self.add_task_btn = QPushButton(self.tr("加入队列"), left_content)
        self.add_task_btn.setMinimumHeight(34)
        self.add_task_btn.clicked.connect(self._on_add_task)
        left_layout.addWidget(self.add_task_btn)
        left_layout.addStretch(1)

        left_scroll.setWidget(left_content)
        self.main_splitter.addWidget(left_scroll)

        # ---- Right queue & detail tables ----
        right_pane = QWidget(self.main_splitter)
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        action_card = QFrame(right_pane)
        action_card.setProperty("role", "card")
        action_bar = QHBoxLayout(action_card)
        action_bar.setContentsMargins(10, 8, 10, 8)
        action_bar.setSpacing(8)

        # Single solid primary button on this page
        self.start_btn = QPushButton(self.tr("开始"), action_card)
        self.start_btn.setProperty("role", "primary")
        self.start_btn.setToolTip(
            self.tr("按顺序串行执行队列中的待处理任务（每次同时执行 1 个任务）")
        )
        self.start_btn.clicked.connect(self._on_start_clicked)

        self.pause_btn = QPushButton(self.tr("暂停"), action_card)
        self.pause_btn.clicked.connect(self._on_pause_clicked)
        self.resume_btn = QPushButton(self.tr("继续"), action_card)
        self.resume_btn.clicked.connect(self._on_resume_selected)
        self.compare_btn = QPushButton(self.tr("对比选中项"), action_card)
        self.compare_btn.clicked.connect(self._on_compare_selected_item)

        self.more_btn = QPushButton(self.tr("更多"), action_card)
        self._more_menu = QMenu(self.more_btn)
        self._cancel_action = self._more_menu.addAction(self.tr("取消"))
        self._cancel_action.triggered.connect(self._on_cancel_clicked)
        self._retry_action = self._more_menu.addAction(self.tr("仅重试失败项"))
        self._retry_action.triggered.connect(self._on_retry_failed)
        self._more_menu.addSeparator()
        self._delete_action = self._more_menu.addAction(self.tr("删除任务"))
        self._delete_action.triggered.connect(self._on_delete_selected)
        self.more_btn.setMenu(self._more_menu)

        for btn in (
            self.start_btn,
            self.pause_btn,
            self.resume_btn,
            self.compare_btn,
        ):
            action_bar.addWidget(btn)
        action_bar.addStretch(1)

        self.concurrency_label = QLabel(self.tr("单任务并发"), action_card)
        self.concurrency_label.setProperty("role", "secondary")
        self.concurrency_spin = QSpinBox(action_card)
        self.concurrency_spin.setRange(1, 8)
        self.concurrency_spin.setMaximumWidth(64)
        concurrency_tip = self.tr(
            "单个图片任务内同时超分的图片数（1–8）；显存不足会自动降并发，自动路由模型固定为 1"
        )
        self.concurrency_label.setToolTip(concurrency_tip)
        self.concurrency_spin.setToolTip(concurrency_tip)
        if self._config_store is not None:
            self.concurrency_spin.setValue(self._config_store.get_settings().image_concurrency)
            self.concurrency_spin.valueChanged.connect(self._on_concurrency_changed)
        else:
            self.concurrency_spin.setValue(2)
            self.concurrency_label.setVisible(False)
            self.concurrency_spin.setVisible(False)
        action_bar.addWidget(self.concurrency_label)
        action_bar.addWidget(self.concurrency_spin)
        action_bar.addWidget(self.more_btn)
        right_layout.addWidget(action_card)

        self.queue_banner = QueueStatusBanner("image", right_pane)
        self.queue_banner.jump_to_active_requested.connect(self.jump_to_active_requested.emit)
        right_layout.addWidget(self.queue_banner)

        self.table_splitter = QSplitter(Qt.Orientation.Vertical, right_pane)
        self.table_splitter.setHandleWidth(8)

        # Task table pane
        tasks_pane = QWidget(self.table_splitter)
        tasks_layout = QVBoxLayout(tasks_pane)
        tasks_layout.setContentsMargins(0, 0, 0, 0)
        tasks_layout.setSpacing(6)
        self.tasks_header = QLabel(self.tr("任务队列"), tasks_pane)
        self.tasks_header.setProperty("role", "sectionTitle")
        tasks_layout.addWidget(self.tasks_header)

        self.task_model = ImageTaskTableModel(self)
        self.task_table = QTableView(tasks_pane)
        self.task_table.setModel(self.task_model)
        self.task_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.task_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.task_table.horizontalHeader().setStretchLastSection(True)
        self.task_table.setMinimumHeight(140)
        self.task_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.task_table.customContextMenuRequested.connect(self._on_task_context_menu)
        style_table_view(self.task_table)
        self.task_table.selectionModel().selectionChanged.connect(self._on_task_selected)

        self.tasks_empty = EmptyStateWidget(
            "image",
            self.tr("暂无图片任务"),
            self.tr("在左侧选择或拖入图片文件夹后加入队列"),
            parent=tasks_pane,
        )
        self.tasks_stack = QStackedWidget(tasks_pane)
        self.tasks_stack.addWidget(self.tasks_empty)
        self.tasks_stack.addWidget(self.task_table)
        tasks_layout.addWidget(self.tasks_stack, 1)
        self.table_splitter.addWidget(tasks_pane)

        # Item detail pane
        items_pane = QWidget(self.table_splitter)
        items_layout = QVBoxLayout(items_pane)
        items_layout.setContentsMargins(0, 0, 0, 0)
        items_layout.setSpacing(6)
        self.items_header = QLabel(self.tr("文件明细"), items_pane)
        self.items_header.setProperty("role", "sectionTitle")
        items_layout.addWidget(self.items_header)

        self.item_model = ImageItemTableModel(self)
        self.item_table = QTableView(items_pane)
        self.item_table.setModel(self.item_model)
        self.item_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.item_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.item_table.horizontalHeader().setStretchLastSection(True)
        self.item_table.setMinimumHeight(140)
        self.item_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.item_table.customContextMenuRequested.connect(self._on_item_context_menu)
        style_table_view(self.item_table)

        self.items_empty = EmptyStateWidget(
            "image",
            self.tr("未选中任务"),
            self.tr("点击上方任务查看处理明细"),
            parent=items_pane,
        )
        self.items_stack = QStackedWidget(items_pane)
        self.items_stack.addWidget(self.items_empty)
        self.items_stack.addWidget(self.item_table)
        items_layout.addWidget(self.items_stack, 1)
        self.table_splitter.addWidget(items_pane)

        self.table_splitter.setSizes([240, 260])
        right_layout.addWidget(self.table_splitter, 1)

        self.main_splitter.addWidget(right_pane)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([340, 680])
        root.addWidget(self.main_splitter)

        self.reload_tasks()
        self.refresh_models()

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to embedded drop zone, params, and empty states."""
        self.drop_widget.set_theme(effective_theme)
        self.params_widget.set_theme(effective_theme)
        self.tasks_empty.set_theme(effective_theme)
        self.items_empty.set_theme(effective_theme)

    def retranslate_ui(self) -> None:
        """Refresh all translated labels across the image super-resolution page."""
        self.drop_widget.retranslate_ui()
        self.params_widget.retranslate_ui()
        self.queue_banner.retranslate_ui()
        self.add_task_btn.setText(self.tr("加入队列"))
        self.start_btn.setText(self.tr("开始"))
        self.pause_btn.setText(self.tr("暂停"))
        self.resume_btn.setText(self.tr("继续"))
        self.compare_btn.setText(self.tr("对比选中项"))
        self.more_btn.setText(self.tr("更多"))
        self._cancel_action.setText(self.tr("取消"))
        self._retry_action.setText(self.tr("仅重试失败项"))
        self._delete_action.setText(self.tr("删除任务"))
        self.tasks_header.setText(self.tr("任务队列"))
        self.tasks_empty.set_content(
            title=self.tr("暂无图片任务"),
            subtitle=self.tr("在左侧选择或拖入图片文件夹后加入队列"),
        )
        self.items_empty.set_content(
            title=self.tr("未选中任务"),
            subtitle=self.tr("点击上方任务查看处理明细"),
        )
        self.concurrency_label.setText(self.tr("单任务并发"))
        concurrency_tip = self.tr(
            "单个图片任务内同时超分的图片数（1–8）；显存不足会自动降并发，自动路由模型固定为 1"
        )
        self.concurrency_label.setToolTip(concurrency_tip)
        self.concurrency_spin.setToolTip(concurrency_tip)
        self.task_model.refresh_headers()
        self.item_model.refresh_headers()
        self._sync_items_header()
        self.apply_scheduler_status(self._scheduler.status_snapshot())

    def refresh_from_store(self) -> None:
        """Synchronize the inline image concurrency spinbox with ``ConfigStore``."""
        if self._config_store is None:
            return
        current = self._config_store.get_settings().image_concurrency
        if self.concurrency_spin.value() != current:
            self.concurrency_spin.blockSignals(True)
            self.concurrency_spin.setValue(current)
            self.concurrency_spin.blockSignals(False)

    def _on_concurrency_changed(self, value: int) -> None:
        if self._config_store is None:
            return
        self._config_store.update_settings(image_concurrency=int(value))
        status = self._scheduler.status_snapshot()
        if status.active_kind == "image" and status.active_task_id is not None:
            self.queue_banner.show_feedback(
                "info",
                self.tr("并发已更新"),
                self.tr("单任务图片并发已设为 {0}，将在下一个图片任务开始时生效").format(value),
            )
        else:
            self.queue_banner.show_feedback(
                "ok",
                self.tr("并发已更新"),
                self.tr("单任务图片并发已设为 {0}（单个任务内将同时处理最多 {0} 张图片）").format(
                    value
                ),
            )

    def _sync_items_header(self) -> None:
        active = self.item_model.processing_count()
        if active > 0:
            self.items_header.setText(self.tr("文件明细（当前并行处理 {0} 张）").format(active))
        else:
            self.items_header.setText(self.tr("文件明细"))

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

    def _sync_empty_states(self) -> None:
        self.tasks_stack.setCurrentWidget(
            self.task_table if self.task_model.rowCount() > 0 else self.tasks_empty
        )
        self.items_stack.setCurrentWidget(
            self.item_table if self.item_model.rowCount() > 0 else self.items_empty
        )
        self._sync_items_header()

    def refresh_models(self) -> None:
        """Reload grouped image model choices from ``ModelCatalogService``."""
        self.params_widget.set_models(self._model_catalog.group_models(for_video=False))

    def reload_tasks(self) -> None:
        """Reload the task list projection from SQLite."""
        self.task_model.set_tasks(self._repository.list_image_tasks())
        self._sync_empty_states()

    def apply_health_report(self, report: EnvironmentHealthReport) -> None:
        """Enable or disable queue start based on ``image_sr_ready``."""
        self._image_ready = report.image_sr_ready
        self.start_btn.setEnabled(self._image_ready)

    def on_task_updated(self, task: ImageTask) -> None:
        """Update the projected task row via the 150 ms coalescing timer."""
        self.task_model.upsert_task(task)
        selected = self._selected_task()
        if selected is None and task.status in (
            ImageTaskStatus.SCANNING,
            ImageTaskStatus.RUNNING,
        ):
            for row in range(self.task_model.rowCount()):
                row_task = self.task_model.task_at(row)
                if row_task is not None and row_task.id == task.id:
                    self.task_table.selectRow(row)
                    selected = task
                    break
        if (
            selected is not None
            and selected.id == task.id
            and task.total_count > 0
            and self.item_model.rowCount() == 0
        ):
            self.item_model.set_items(self._repository.list_image_items(task.id))
        self._sync_empty_states()

    def on_item_updated(self, item: ImageTaskItem) -> None:
        """Update the projected item row if its parent task is selected."""
        selected = self._selected_task()
        if selected is not None and selected.id == item.task_id:
            self.item_model.upsert_item(item)
            self._sync_empty_states()

    def _on_paths_dropped(self, paths: list[str]) -> None:
        self._pending_paths = [str(p) for p in paths if p]
        if len(self._pending_paths) == 1:
            text = self._pending_paths[0]
        else:
            text = self.tr("已选择 {0} 项输入").format(len(self._pending_paths))
        self.drop_widget.set_selected_summary(text, has_selection=bool(self._pending_paths))

    def _on_paths_cleared(self) -> None:
        self._pending_paths = []

    def _selected_task(self) -> ImageTask | None:
        indexes = self.task_table.selectionModel().selectedRows()
        if not indexes:
            return None
        return self.task_model.task_at(indexes[0].row())

    def _on_task_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            self.item_model.set_items(())
        else:
            self.item_model.set_items(self._repository.list_image_items(task.id))
        self._sync_empty_states()

    def _on_task_context_menu(self, pos: QPoint) -> None:
        if self._selected_task() is None:
            return
        menu = QMenu(self.task_table)
        menu.addAction(self.tr("继续"), self._on_resume_selected)
        menu.addAction(self.tr("取消"), self._on_cancel_clicked)
        menu.addAction(self.tr("仅重试失败项"), self._on_retry_failed)
        menu.addSeparator()
        menu.addAction(self.tr("删除任务"), self._on_delete_selected)
        menu.exec(self.task_table.viewport().mapToGlobal(pos))

    def _on_item_context_menu(self, pos: QPoint) -> None:
        if not self.item_table.selectionModel().selectedRows():
            return
        menu = QMenu(self.item_table)
        menu.addAction(self.tr("对比选中项"), self._on_compare_selected_item)
        menu.exec(self.item_table.viewport().mapToGlobal(pos))

    def _on_add_task(self) -> None:
        if not self._pending_paths:
            QMessageBox.information(self, self.tr("提示"), self.tr("请先选择输入文件或文件夹"))
            return
        model_key = self.params_widget.selected_model_key()
        if not model_key:
            QMessageBox.warning(self, self.tr("提示"), self.tr("请选择有效的超分模型"))
            return

        first_path = Path(self._pending_paths[0])
        input_root: str | None = (
            str(first_path) if len(self._pending_paths) == 1 and first_path.is_dir() else None
        )
        out_override = self.params_widget.output_dir()
        if out_override:
            output_root = out_override
        elif input_root is not None:
            output_root = str(Path(input_root).parent / f"{Path(input_root).name}_sr")
        else:
            output_root = str(default_output_root_for_files(self._pending_paths))

        task = ImageTask(
            id=uuid.uuid4().hex[:12],
            name=first_path.name,
            input_root=input_root,
            input_paths=tuple(self._pending_paths),
            output_root=output_root,
            recursive=self.params_widget.recursive_enabled(),
            conflict_policy=self.params_widget.conflict_policy(),
            model_key=model_key,
            tta=self.params_widget.tta_enabled(),
            params=self.params_widget.build_image_params(),
            status=ImageTaskStatus.QUEUED,
        )
        created = self._repository.create_image_task(task)
        self.task_model.upsert_task(created)
        self._pending_paths = []
        self.drop_widget.set_selected_summary(self.tr("未选择输入路径"), has_selection=False)
        self._sync_empty_states()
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
                    "任务「{0}」已加入队列；当前正在执行{1}任务「{2}」，将在其完成后自动开始"
                ).format(created.name, active_kind_label, active_name),
                show_jump=status.active_kind != "image",
            )
        elif status.running:
            self.queue_banner.show_feedback(
                "ok",
                self.tr("已加入"),
                self.tr("任务「{0}」已加入队列，正在开始处理…").format(created.name),
            )
        else:
            self.queue_banner.show_feedback(
                "info",
                self.tr("已加入队列"),
                self.tr(
                    "任务「{0}」已加入队列（当前共 {1} 个待处理），点击「开始」启动处理"
                ).format(created.name, status.queued_image_count),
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
            show_jump = status.active_kind != "image"
            if status.queued_image_count > 0:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」，每次仅支持同时运行 1 个任务；"
                    "本页 {2} 个排队任务将在完成后自动开始"
                ).format(active_kind_label, active_name, status.queued_image_count)
            elif self._pending_paths:
                msg = self.tr(
                    "当前正在执行{0}任务「{1}」，每次仅支持同时运行 1 个任务；"
                    "请先点击左侧「加入队列」排队等待"
                ).format(active_kind_label, active_name)
            elif status.paused_image_count > 0:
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

        if status.queued_image_count > 0:
            self._scheduler.start()
            self.queue_banner.show_feedback(
                "ok",
                self.tr("已开始"),
                self.tr("已启动队列，共 {0} 个图片任务将按顺序串行执行…").format(
                    status.queued_image_count
                ),
            )
            self.queue_changed.emit()
            return

        if self._pending_paths:
            self.queue_banner.show_feedback(
                "warn",
                self.tr("未加入队列"),
                self.tr("已选择输入路径，请先点击左侧「加入队列」后再开始"),
            )
            return

        if status.queued_video_count > 0:
            self._scheduler.start()
            self.queue_banner.show_feedback(
                "info",
                self.tr("已启动"),
                self.tr("本页没有排队任务，已启动队列处理视频页面的 {0} 个排队任务").format(
                    status.queued_video_count
                ),
                show_jump=True,
            )
            self.queue_changed.emit()
            return

        if status.paused_image_count > 0:
            self.queue_banner.show_feedback(
                "warn",
                self.tr("无排队任务"),
                self.tr(
                    "当前没有排队中的任务；列表中有 {0} 个已暂停任务，请选中后点击「继续」恢复"
                ).format(status.paused_image_count),
            )
            return

        self.queue_banner.show_feedback(
            "warn",
            self.tr("队列为空"),
            self.tr("队列中没有待处理任务，请先在左侧选择文件并点击「加入队列」"),
        )

    def _on_pause_clicked(self) -> None:
        if self._scheduler.pause_active():
            self.queue_banner.show_feedback(
                "info",
                self.tr("正在暂停"),
                self.tr("已请求暂停当前任务，当前步骤完成后生效…"),
            )
        else:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("当前没有正在执行的任务")
            )

    def _on_cancel_clicked(self) -> None:
        if self._scheduler.cancel_active():
            self.queue_banner.show_feedback(
                "warn", self.tr("正在取消"), self.tr("已请求取消当前任务…")
            )
        else:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("当前没有正在执行的任务")
            )

    def _on_resume_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("请先在任务列表中选中要继续的任务")
            )
            return
        if task.status == ImageTaskStatus.RUNNING:
            self.queue_banner.show_feedback(
                "info", self.tr("执行中"), self.tr("任务「{0}」正在执行中").format(task.name)
            )
            return
        if task.status == ImageTaskStatus.QUEUED:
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
                    show_jump=status.active_kind != "image",
                )
            else:
                self.queue_banner.show_feedback(
                    "ok",
                    self.tr("已开始"),
                    self.tr("任务「{0}」已在排队中，正在开始处理…").format(task.name),
                )
            self.queue_changed.emit()
            return
        if task.status != ImageTaskStatus.PAUSED:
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
                    show_jump=status.active_kind != "image",
                )
            else:
                self.queue_banner.show_feedback(
                    "ok",
                    self.tr("已继续"),
                    self.tr("已恢复任务「{0}」，正在开始处理…").format(task.name),
                )
            self.queue_changed.emit()

    def _on_retry_failed(self) -> None:
        task = self._selected_task()
        if task is None:
            self.queue_banner.show_feedback(
                "warn", self.tr("提示"), self.tr("请先在任务列表中选中要重试的任务")
            )
            return
        count = self._image_runner.prepare_retry_failed(task.id)
        if count > 0:
            self.reload_tasks()
            self._on_task_selected()
            self._scheduler.start()
            self.queue_banner.show_feedback(
                "ok",
                self.tr("已重试"),
                self.tr("已将 {0} 个失败项重新加入队列").format(count),
            )
            self.queue_changed.emit()
        else:
            self.queue_banner.show_feedback(
                "info", self.tr("提示"), self.tr("选中的任务没有失败项需要重试")
            )

    def _on_delete_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        self._repository.delete_image_task(task.id)
        self.reload_tasks()
        self.item_model.set_items(())
        self._sync_empty_states()
        self.queue_changed.emit()

    def _on_compare_selected_item(self) -> None:
        task = self._selected_task()
        indexes = self.item_table.selectionModel().selectedRows()
        if task is None or not indexes:
            return
        item = self.item_model.item_at(indexes[0].row())
        if item is None or item.status != ImageItemStatus.DONE:
            QMessageBox.information(self, self.tr("提示"), self.tr("请选择已完成的图片明细项"))
            return
        spec = self._model_catalog.get_model(task.model_key)
        model_name = spec.display_name if spec is not None else task.model_key
        if task.tta:
            model_name = f"{model_name} (TTA)"
        self.compare_requested.emit(item, model_name)
