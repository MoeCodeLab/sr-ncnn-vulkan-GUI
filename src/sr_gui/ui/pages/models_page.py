"""Model catalog browser, single-model downloader, and custom model management page."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.model_downloader import ModelDownloadService, ModelRemoteSummary
from sr_gui.domain.errors import DomainError
from sr_gui.domain.models import (
    VALID_ENGINES,
    VALID_MODEL_TAGS,
    HealthStatus,
    ManifestSyncResult,
    ModelDownloadProgress,
    ModelDownloadResult,
    ModelSpec,
)
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.model_tags import ModelTagDelegate, translate_model_tag
from sr_gui.ui.models.task_table_models import ModelCatalogTableModel
from sr_gui.ui.pages.custom_model_dialog import CustomModelDialog
from sr_gui.ui.shell.icons import style_table_view
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.version import MODELS_REPO_URL


def _format_mb(num_bytes: int) -> str:
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


class ModelsPage(QWidget):
    """Unified browser for built-in models, single-model downloads, and custom models."""

    catalog_changed = Signal()
    open_settings_requested = Signal()
    health_refresh_requested = Signal()

    def __init__(
        self,
        model_catalog: ModelCatalogService,
        config_store: ConfigStore,
        parent: QWidget | None = None,
        *,
        model_downloader: ModelDownloadService | None = None,
        bridge: QtEventBridge | None = None,
    ) -> None:
        super().__init__(parent)
        self._model_catalog = model_catalog
        self._config_store = config_store
        self._model_downloader = model_downloader
        self._bridge = bridge
        self._all_models: list[ModelSpec] = []
        self._remote_summaries: dict[str, ModelRemoteSummary] = {}
        self._auto_sync_attempted = False
        self._sync_in_progress = False
        self._manual_sync_pending = False
        self._downloading = False
        self._manifest_status_text = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        top_card = QFrame(self)
        top_card.setProperty("role", "card")
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(12, 12, 12, 12)
        top_layout.setSpacing(8)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.search_edit = QLineEdit(top_card)
        self.search_edit.setPlaceholderText(self.tr("搜索模型名称或标签..."))
        self.search_edit.textChanged.connect(self._apply_filter)
        self.engine_filter = QComboBox(top_card)
        self.engine_filter.addItem(self.tr("全部引擎"), "")
        for eng in VALID_ENGINES:
            self.engine_filter.addItem(eng, eng)
        self.engine_filter.currentIndexChanged.connect(self._apply_filter)

        self.tag_filter = QComboBox(top_card)
        self.tag_filter.addItem(self.tr("全部标签"), "")
        for tag in VALID_MODEL_TAGS:
            self.tag_filter.addItem(translate_model_tag(tag), tag)
        self.tag_filter.currentIndexChanged.connect(self._apply_filter)

        self.sync_manifest_btn = QPushButton(self.tr("同步清单"), top_card)
        self.sync_manifest_btn.setProperty("role", "ghost")
        self.sync_manifest_btn.setEnabled(self._model_downloader is not None)
        self.sync_manifest_btn.clicked.connect(self._on_sync_manifest_clicked)

        self.refresh_btn = QPushButton(self.tr("刷新目录"), top_card)
        self.refresh_btn.clicked.connect(self.refresh_catalog)

        self.download_btn = QPushButton(self.tr("下载模型包"), top_card)
        self.download_btn.setProperty("role", "ghost")
        self.download_btn.clicked.connect(self._on_open_models_repo)

        filter_row.addWidget(self.search_edit, 1)
        for widget in (
            self.engine_filter,
            self.tag_filter,
            self.sync_manifest_btn,
            self.refresh_btn,
            self.download_btn,
        ):
            filter_row.addWidget(widget)
        top_layout.addLayout(filter_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.download_model_btn = QPushButton(self.tr("下载选中模型"), top_card)
        self.download_model_btn.setProperty("role", "primary")
        self.download_model_btn.setEnabled(False)
        self.download_model_btn.clicked.connect(self._on_download_selected)

        self.cancel_download_btn = QPushButton(self.tr("取消下载"), top_card)
        self.cancel_download_btn.setProperty("role", "danger")
        self.cancel_download_btn.setVisible(False)
        self.cancel_download_btn.clicked.connect(self._on_cancel_download)

        self.register_btn = QPushButton(self.tr("注册自定义模型"), top_card)
        self.register_btn.clicked.connect(self._on_register_custom)
        self.edit_btn = QPushButton(self.tr("编辑选中"), top_card)
        self.edit_btn.setEnabled(False)
        self.edit_btn.clicked.connect(self._on_edit_custom)
        self.delete_btn = QPushButton(self.tr("删除选中"), top_card)
        self.delete_btn.setProperty("role", "danger")
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self._on_delete_custom)

        action_row.addWidget(self.download_model_btn)
        action_row.addWidget(self.cancel_download_btn)
        action_row.addStretch(1)
        action_row.addWidget(self.register_btn)
        action_row.addWidget(self.edit_btn)
        action_row.addWidget(self.delete_btn)
        top_layout.addLayout(action_row)

        self.progress_widget = QWidget(top_card)
        progress_row = QHBoxLayout(self.progress_widget)
        progress_row.setContentsMargins(0, 2, 0, 0)
        progress_row.setSpacing(8)
        self.download_progress_bar = QProgressBar(self.progress_widget)
        self.download_progress_bar.setRange(0, 100)
        self.download_progress_bar.setValue(0)
        self.download_progress_bar.setTextVisible(True)
        self.download_progress_label = QLabel("", self.progress_widget)
        self.download_progress_label.setProperty("role", "secondary")
        progress_row.addWidget(self.download_progress_bar, 1)
        progress_row.addWidget(self.download_progress_label, 2)
        self.progress_widget.setVisible(False)
        top_layout.addWidget(self.progress_widget)

        self.summary_label = QLabel("", top_card)
        self.summary_label.setProperty("role", "secondary")
        top_layout.addWidget(self.summary_label)
        layout.addWidget(top_card)

        self.table_model = ModelCatalogTableModel(self)
        self.table_view = QTableView(self)
        self.table_view.setModel(self.table_model)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table_view.horizontalHeader().setStretchLastSection(True)
        style_table_view(self.table_view)
        self.tag_delegate = ModelTagDelegate(self.table_view)
        self.table_view.setItemDelegateForColumn(1, self.tag_delegate)
        self.table_view.setColumnWidth(1, 175)
        self.table_view.selectionModel().selectionChanged.connect(self._update_selection_actions)

        self.empty_state = EmptyStateWidget(
            "models",
            self.tr("未发现模型"),
            self.tr("下载模型包或在设置中指定模型目录"),
            primary_text=self.tr("下载模型包"),
            secondary_text=self.tr("刷新目录"),
            parent=self,
        )
        self.empty_state.primary_clicked.connect(self._on_open_models_repo)
        self.empty_state.secondary_clicked.connect(self.refresh_catalog)

        self.table_stack = QStackedWidget(self)
        self.table_stack.addWidget(self.empty_state)
        self.table_stack.addWidget(self.table_view)
        layout.addWidget(self.table_stack, 1)

        if self._bridge is not None:
            self._bridge.manifest_sync_finished.connect(self.apply_manifest_sync_result)
            self._bridge.model_download_progress.connect(self.apply_download_progress)
            self._bridge.model_download_finished.connect(self.apply_download_result)

        self._apply_filter()

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to the empty state icon and tag pills."""
        self.empty_state.set_theme(effective_theme)
        self.tag_delegate.set_theme(effective_theme)
        self.table_view.viewport().update()

    def retranslate_ui(self) -> None:
        """Refresh translated UI strings after ``LanguageChange``."""
        self.search_edit.setPlaceholderText(self.tr("搜索模型名称或标签..."))
        self.engine_filter.setItemText(0, self.tr("全部引擎"))
        self.tag_filter.setItemText(0, self.tr("全部标签"))
        for idx, tag in enumerate(VALID_MODEL_TAGS, start=1):
            self.tag_filter.setItemText(idx, translate_model_tag(tag))
        self.sync_manifest_btn.setText(self.tr("同步清单"))
        self.refresh_btn.setText(self.tr("刷新目录"))
        self.download_btn.setText(self.tr("下载模型包"))
        self.cancel_download_btn.setText(self.tr("取消下载"))
        self.register_btn.setText(self.tr("注册自定义模型"))
        self.edit_btn.setText(self.tr("编辑选中"))
        self.delete_btn.setText(self.tr("删除选中"))
        self.empty_state.set_content(
            title=self.tr("未发现模型"),
            subtitle=self.tr("下载模型包或在设置中指定模型目录"),
            primary_text=self.tr("下载模型包"),
            secondary_text=self.tr("刷新目录"),
        )
        self.table_model.refresh_headers()
        self.table_view.viewport().update()
        self._update_summary_label()
        self._update_selection_actions()

    def on_page_activated(self) -> None:
        """Trigger a lazy background manifest sync the first time this page opens."""
        self.refresh_catalog()
        if (
            self._model_downloader is not None
            and self._bridge is not None
            and not self._auto_sync_attempted
            and not self._sync_in_progress
        ):
            self._auto_sync_attempted = True
            self._start_manifest_sync(manual=False)

    def _on_open_models_repo(self) -> None:
        QDesktopServices.openUrl(QUrl(MODELS_REPO_URL))

    def _compute_remote_summaries(self) -> dict[str, ModelRemoteSummary]:
        if self._model_downloader is None:
            return {}
        return {
            str(spec.key): self._model_downloader.get_model_summary(spec)
            for spec in self._all_models
        }

    def _update_summary_label(self) -> None:
        snap = self._model_catalog.snapshot
        parts = [
            f"{self.tr('内置就绪')} {snap.ready_builtin_count}/{snap.total_builtin_count}",
            f"{self.tr('自定义就绪')} {snap.ready_custom_count}",
        ]
        if self._model_downloader is not None and self._model_downloader.manifest is not None:
            ver = self._model_downloader.manifest.catalog_version
            if ver:
                parts.append(f"{self.tr('清单')} {ver}")
        if self._manifest_status_text:
            parts.append(self._manifest_status_text)
        if snap.nested_dir_hint:
            parts.append(snap.nested_dir_hint)
        self.summary_label.setText(" · ".join(parts))

    def _merge_catalog_and_extras(self, catalog_models: list[ModelSpec]) -> list[ModelSpec]:
        if self._model_downloader is None:
            return catalog_models
        return [*catalog_models, *self._model_downloader.list_extra_model_specs()]

    def refresh_catalog(self) -> None:
        """Refresh the model catalog from disk and runtime metadata."""
        snap = self._model_catalog.refresh()
        self._all_models = self._merge_catalog_and_extras(list(snap.models))
        self._remote_summaries = self._compute_remote_summaries()
        self._update_summary_label()
        self._apply_filter()
        self.catalog_changed.emit()

    def _apply_filter(self) -> None:
        query = self.search_edit.text().strip().lower()
        engine = str(self.engine_filter.currentData() or "")
        tag = str(self.tag_filter.currentData() or "")

        def _matches_query(spec: ModelSpec) -> bool:
            if not query:
                return True
            if query in spec.display_name.lower() or query in str(spec.key).lower():
                return True
            return any(
                query in slug or query in translate_model_tag(slug).lower() for slug in spec.tags
            )

        filtered = [
            spec
            for spec in self._all_models
            if (not engine or spec.engine == engine)
            and (not tag or tag in spec.tags)
            and _matches_query(spec)
        ]
        self.table_model.set_models(filtered, self._remote_summaries)
        self.table_stack.setCurrentWidget(self.table_view if filtered else self.empty_state)
        self._update_selection_actions()

    def _selected_spec(self) -> ModelSpec | None:
        rows = self.table_view.selectionModel().selectedRows()
        if not rows:
            return None
        return self.table_model.model_at(rows[0].row())

    def _update_selection_actions(self) -> None:
        selected = self._selected_spec()
        summary = self._remote_summaries.get(str(selected.key)) if selected is not None else None
        is_unregistered_extra = summary is not None and summary.needs_registration
        is_custom = selected is not None and not selected.is_builtin and not is_unregistered_extra
        self.edit_btn.setEnabled(is_custom)
        self.delete_btn.setEnabled(is_custom)

        can_download = False
        btn_label = self.tr("下载选中模型")
        if selected is not None and self._model_downloader is not None and not self._downloading:
            if summary is not None and summary.needs_registration:
                btn_label = self.tr("下载并注册")
                can_download = True
            elif summary is not None and summary.state == "update_available":
                btn_label = self.tr("更新选中模型")
                can_download = True
            elif summary is not None and summary.state == "not_downloaded":
                can_download = True
            elif selected.is_builtin and summary is None and selected.readiness != HealthStatus.OK:
                can_download = True
        self.download_model_btn.setText(btn_label)
        self.download_model_btn.setEnabled(can_download)

    def _on_sync_manifest_clicked(self) -> None:
        if self._model_downloader is None or self._sync_in_progress:
            return
        self._start_manifest_sync(manual=True)

    def _start_manifest_sync(self, *, manual: bool) -> None:
        if self._model_downloader is None:
            return
        self._sync_in_progress = True
        self._manual_sync_pending = manual
        self.sync_manifest_btn.setEnabled(False)
        if manual:
            self._manifest_status_text = self.tr("正在同步远端清单...")
            self._update_summary_label()

        downloader = self._model_downloader
        bridge = self._bridge

        def _worker() -> None:
            res = downloader.sync_manifest(force=manual)
            if bridge is not None:
                bridge.emit_manifest_sync_finished(res)

        threading.Thread(target=_worker, name="sr-manifest-sync", daemon=True).start()

    def apply_manifest_sync_result(self, result: ManifestSyncResult) -> None:
        """Apply a completed remote manifest sync result on the UI thread."""
        self._sync_in_progress = False
        manual = self._manual_sync_pending
        self._manual_sync_pending = False
        self.sync_manifest_btn.setEnabled(self._model_downloader is not None)

        if result.ok:
            self._manifest_status_text = ""
            self.refresh_catalog()
            return
        if manual:
            self._manifest_status_text = self.tr("清单同步失败")
            QMessageBox.warning(
                self,
                self.tr("同步清单失败"),
                result.error or self.tr("无法获取官方模型清单"),
            )
        else:
            self._manifest_status_text = ""

        self._all_models = self._merge_catalog_and_extras(list(self._model_catalog.snapshot.models))
        self._remote_summaries = self._compute_remote_summaries()
        self._update_summary_label()
        self._apply_filter()

    def _on_download_selected(self) -> None:
        selected = self._selected_spec()
        if selected is None or self._model_downloader is None:
            return
        summary = self._remote_summaries.get(str(selected.key))
        is_downloadable_extra = summary is not None and summary.is_remote_extra
        if not selected.is_builtin and not is_downloadable_extra:
            return
        if self._downloading:
            return

        models_dir_str = self._config_store.get_settings().models_dir.strip()
        if not models_dir_str or not Path(models_dir_str).is_dir():
            reply = QMessageBox.question(
                self,
                self.tr("未设置模型目录"),
                self.tr("请先在设置中配置有效的模型目录，然后再下载模型。是否立即前往设置？"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.open_settings_requested.emit()
            return

        self._downloading = True
        self.download_model_btn.setEnabled(False)
        self.cancel_download_btn.setVisible(True)
        self.cancel_download_btn.setEnabled(True)
        self.progress_widget.setVisible(True)
        self.download_progress_bar.setValue(0)
        self.download_progress_label.setText(
            self.tr("准备下载 {0}...").format(selected.display_name)
        )
        self.table_model.set_active_download(str(selected.key), 0)

        downloader = self._model_downloader
        bridge = self._bridge
        target_key = str(selected.key)

        def _on_progress(progress: ModelDownloadProgress) -> None:
            if bridge is not None:
                bridge.emit_model_download_progress(progress)

        def _worker() -> None:
            result = downloader.download_model(target_key, on_progress=_on_progress)
            if bridge is not None:
                bridge.emit_model_download_finished(result)

        threading.Thread(target=_worker, name="sr-model-download", daemon=True).start()

    def _on_cancel_download(self) -> None:
        if self._model_downloader is None or not self._downloading:
            return
        self.cancel_download_btn.setEnabled(False)
        self.download_progress_label.setText(self.tr("正在取消下载..."))
        self._model_downloader.cancel_active_download()

    def apply_download_progress(self, progress: ModelDownloadProgress) -> None:
        """Update inline progress bar and table row during an active download."""
        pct = (
            int(round(progress.bytes_received * 100.0 / progress.bytes_total))
            if progress.bytes_total > 0
            else 0
        )
        pct = max(0, min(100, pct))
        self.download_progress_bar.setValue(pct)
        self.download_progress_label.setText(
            f"{progress.display_name} ({progress.file_index}/{progress.file_count}) · "
            f"{_format_mb(progress.bytes_received)} / {_format_mb(progress.bytes_total)}"
        )
        self.table_model.set_active_download(progress.model_key, pct)

    def apply_download_result(self, result: ModelDownloadResult) -> None:
        """Finalize download UI state, refresh catalog, and report errors."""
        self._downloading = False
        self.cancel_download_btn.setVisible(False)
        self.progress_widget.setVisible(False)
        self.table_model.set_active_download("", 0)

        self.refresh_catalog()
        if result.status == "completed":
            self.health_refresh_requested.emit()
            return
        if result.status == "cancelled":
            self._manifest_status_text = self.tr("已取消下载")
            self._update_summary_label()
            return

        if result.error_code == "models_dir_not_set":
            reply = QMessageBox.question(
                self,
                self.tr("未设置模型目录"),
                self.tr("请先在设置中配置有效的模型目录，然后再下载模型。是否立即前往设置？"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.open_settings_requested.emit()
            return

        QMessageBox.warning(
            self,
            self.tr("模型下载失败"),
            result.error or self.tr("下载模型时发生未知错误"),
        )

    def _on_register_custom(self) -> None:
        dialog = CustomModelDialog(parent=self)
        if dialog.exec() != CustomModelDialog.DialogCode.Accepted:
            return
        spec = dialog.build_spec()
        try:
            _, smoke = self._model_catalog.register_custom_model(spec)
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("注册失败"), str(exc))
            return
        if not smoke.ok:
            QMessageBox.warning(
                self,
                self.tr("冒烟测试未通过"),
                f"{smoke.error_code}: {smoke.error}",
            )
            return
        self.refresh_catalog()

    def _on_edit_custom(self) -> None:
        selected = self._selected_spec()
        if selected is None or selected.is_builtin:
            QMessageBox.information(self, self.tr("提示"), self.tr("请选择一个自定义模型"))
            return
        existing = next(
            (m for m in self._config_store.get_custom_models() if m.id == selected.key.identifier),
            None,
        )
        if existing is None:
            return
        dialog = CustomModelDialog(existing=existing, parent=self)
        if dialog.exec() != CustomModelDialog.DialogCode.Accepted:
            return
        try:
            _, smoke = self._model_catalog.update_custom_model(dialog.build_spec())
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("更新失败"), str(exc))
            return
        if not smoke.ok:
            QMessageBox.warning(
                self,
                self.tr("冒烟测试未通过"),
                f"{smoke.error_code}: {smoke.error}",
            )
            return
        self.refresh_catalog()

    def _on_delete_custom(self) -> None:
        selected = self._selected_spec()
        if selected is None or selected.is_builtin:
            QMessageBox.information(self, self.tr("提示"), self.tr("请选择一个自定义模型"))
            return
        try:
            self._model_catalog.delete_custom_model(selected.key.identifier)
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("无法删除"), str(exc))
            return
        self.refresh_catalog()
