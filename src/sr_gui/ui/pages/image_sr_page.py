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
    QSplitter,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.image_planner import default_output_root_for_files
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.scheduler import TaskScheduler
from sr_gui.domain.errors import DomainError
from sr_gui.domain.jobs import ImageItemStatus, ImageTask, ImageTaskItem, ImageTaskStatus
from sr_gui.domain.models import EnvironmentHealthReport
from sr_gui.infra.job_repository import JobRepository
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.path_drop_widget import PathDropWidget
from sr_gui.ui.components.sr_params_widget import SrParamsWidget
from sr_gui.ui.models.task_table_models import ImageItemTableModel, ImageTaskTableModel
from sr_gui.ui.shell.icons import style_table_view


class ImageSrPage(QWidget):
    """Split-pane queue management page for multi-task batch image super-resolution."""

    compare_requested = Signal(object, str)
    open_settings_requested = Signal()
    open_models_requested = Signal()

    def __init__(
        self,
        repository: JobRepository,
        model_catalog: ModelCatalogService,
        scheduler: TaskScheduler,
        image_runner: ImageBatchRunner,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._repository = repository
        self._model_catalog = model_catalog
        self._scheduler = scheduler
        self._image_runner = image_runner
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
            file_filter="Images (*.png *.jpg *.jpeg *.webp *.avif *.bmp *.gif *.apng *.jxl)",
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
        self.start_btn.clicked.connect(self._scheduler.start)

        self.pause_btn = QPushButton(self.tr("暂停"), action_card)
        self.pause_btn.clicked.connect(self._scheduler.pause_active)
        self.resume_btn = QPushButton(self.tr("继续"), action_card)
        self.resume_btn.clicked.connect(self._on_resume_selected)
        self.compare_btn = QPushButton(self.tr("对比选中项"), action_card)
        self.compare_btn.clicked.connect(self._on_compare_selected_item)

        self.more_btn = QPushButton(self.tr("更多"), action_card)
        self._more_menu = QMenu(self.more_btn)
        self._cancel_action = self._more_menu.addAction(self.tr("取消"))
        self._cancel_action.triggered.connect(self._scheduler.cancel_active)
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
        action_bar.addWidget(self.more_btn)
        right_layout.addWidget(action_card)

        self.table_splitter = QSplitter(Qt.Orientation.Vertical, right_pane)
        self.table_splitter.setHandleWidth(8)

        # Task table pane
        tasks_pane = QWidget(self.table_splitter)
        tasks_layout = QVBoxLayout(tasks_pane)
        tasks_layout.setContentsMargins(0, 0, 0, 0)
        tasks_layout.setSpacing(6)
        tasks_header = QLabel(self.tr("任务队列"), tasks_pane)
        tasks_header.setProperty("role", "sectionTitle")
        tasks_layout.addWidget(tasks_header)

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
        items_header = QLabel(self.tr("文件明细"), items_pane)
        items_header.setProperty("role", "sectionTitle")
        items_layout.addWidget(items_header)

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
        """Refresh translated labels on embedded parameter controls."""
        self.params_widget.retranslate_ui()

    def _sync_empty_states(self) -> None:
        self.tasks_stack.setCurrentWidget(
            self.task_table if self.task_model.rowCount() > 0 else self.tasks_empty
        )
        self.items_stack.setCurrentWidget(
            self.item_table if self.item_model.rowCount() > 0 else self.items_empty
        )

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
        menu.addAction(self.tr("取消"), self._scheduler.cancel_active)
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

    def _on_resume_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        try:
            self._scheduler.resume_task(task.id)
            self.reload_tasks()
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("无法继续任务"), str(exc))

    def _on_retry_failed(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        count = self._image_runner.prepare_retry_failed(task.id)
        if count > 0:
            self.reload_tasks()
            self._on_task_selected()
            self._scheduler.trigger()

    def _on_delete_selected(self) -> None:
        task = self._selected_task()
        if task is None:
            return
        self._repository.delete_image_task(task.id)
        self.reload_tasks()
        self.item_model.set_items(())
        self._sync_empty_states()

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
