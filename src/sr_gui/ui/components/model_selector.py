"""Searchable, filterable model selector dialog and compact trigger button."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sr_gui.domain.model_metadata import (
    ModelDisplayInfo,
    describe_model,
    pick_default_model_key,
    series_group_sort_key,
)
from sr_gui.domain.models import VALID_MODEL_TAGS, HealthStatus, ModelSpec
from sr_gui.ui.components.model_tags import (
    MODEL_TAGS_ROLE,
    ModelTagDelegate,
    format_model_tags_compact,
    translate_model_tag,
)
from sr_gui.ui.shell.icons import style_table_view
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE

_DENOISE_SOURCE_LABELS: dict[str, str] = {
    "none": "Lv.0 无",
    "very_light": "Lv.1 极轻",
    "conservative": "Lv.1 保守",
    "light": "Lv.2 轻度",
    "medium": "Lv.3 中度",
    "strong": "Lv.4 强力",
    "very_strong": "Lv.5 极强",
}

_SPEED_SOURCE_LABELS: dict[str, str] = {
    "S": "S (极快)",
    "A": "A (很快)",
    "B": "B (较快)",
    "C": "C (中等)",
    "D": "D (较慢)",
}

_SERIES_GROUP_SOURCE_LABELS: dict[str, str] = {
    "OpenModelDB": "OpenModelDB / 其他",
    "Custom": "自定义",
}

_RECOMMENDED_FILTER_VALUE = "__recommended__"


def translate_denoise_code(code: str) -> str:
    """Translate a canonical denoise code using the ``ModelSelectDialog`` context."""
    source = _DENOISE_SOURCE_LABELS.get(code)
    if source is None:
        return "-"
    return QCoreApplication.translate("ModelSelectDialog", source)


def translate_speed_tier(tier: str) -> str:
    """Translate a canonical speed tier using the ``ModelSelectDialog`` context."""
    source = _SPEED_SOURCE_LABELS.get(tier)
    if source is None:
        return "-"
    return QCoreApplication.translate("ModelSelectDialog", source)


def translate_series_group(group: str) -> str:
    """Translate non-brand series group keys (such as ``Custom`` and ``OpenModelDB``)."""
    source = _SERIES_GROUP_SOURCE_LABELS.get(group)
    if source is None:
        return group
    return QCoreApplication.translate("ModelSelectDialog", source)


def format_model_summary_label(spec: ModelSpec, info: ModelDisplayInfo | None = None) -> str:
    """Format a concise button label combining friendly name, scale, and compact tags."""
    resolved = info if info is not None else describe_model(spec)
    name = resolved.friendly_name or spec.display_name or spec.name
    scale_token = f"{spec.scale}x"
    if scale_token.lower() in name.lower():
        base = name
    else:
        base = f"{name} ({scale_token})"
    tag_text = format_model_tags_compact(spec.tags)
    return f"{base} · {tag_text}" if tag_text else base


class _SortableItem(QTableWidgetItem):
    """Table item supporting explicit numeric or tuple sort keys."""

    def __init__(self, text: str, sort_key: Any) -> None:
        super().__init__(text)
        self._sort_key = sort_key

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _SortableItem):
            return bool(self._sort_key < other._sort_key)
        return super().__lt__(other)


class _DescWrapDelegate(QStyledItemDelegate):
    """Elides unselected description cells to one line and wraps the selected row."""

    def initStyleOption(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index: Any,
    ) -> None:
        super().initStyleOption(option, index)
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if is_selected:
            option.features |= QStyleOptionViewItem.ViewItemFeature.WrapText
            option.textElideMode = Qt.TextElideMode.ElideNone
        else:
            option.features &= ~QStyleOptionViewItem.ViewItemFeature.WrapText
            option.textElideMode = Qt.TextElideMode.ElideRight


class ModelSelectDialog(QDialog):
    """Modal table dialog for searching, filtering, sorting, and choosing a model."""

    ROLE_MODEL_KEY = int(Qt.ItemDataRole.UserRole)
    ROLE_SERIES_GROUP = int(Qt.ItemDataRole.UserRole) + 1
    ROLE_TAGS = int(Qt.ItemDataRole.UserRole) + 2
    ROLE_SCALE = int(Qt.ItemDataRole.UserRole) + 3
    ROLE_READY = int(Qt.ItemDataRole.UserRole) + 4
    ROLE_RECOMMENDED = int(Qt.ItemDataRole.UserRole) + 5
    ROLE_SEARCH_TEXT = int(Qt.ItemDataRole.UserRole) + 6

    COL_NAME = 0
    COL_TAGS = 1
    COL_SERIES = 2
    COL_SCALE = 3
    COL_DENOISE = 4
    COL_SPEED = 5
    COL_STATUS = 6
    COL_DESC = 7

    DEFAULT_ROW_HEIGHT = 34

    def __init__(
        self,
        models: Sequence[ModelSpec],
        *,
        current_key: str = "",
        for_video: bool = False,
        effective_theme: str = "light",
        on_open_models: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._models = list(models)
        self._current_key = current_key
        self._for_video = for_video
        self._effective_theme = effective_theme
        self._on_open_models = on_open_models
        self._selected_key = current_key
        self._ready_count = 0
        self._total_count = len(self._models)

        self.setWindowTitle(self.tr("选择超分模型"))
        self.setModal(True)

        target_w, target_h = 1040, 640
        if parent is not None:
            top = parent.window()
            if top is not None and top.width() > 0 and top.height() > 0:
                target_w = max(720, min(target_w, top.width() - 48))
                target_h = max(480, min(target_h, top.height() - 48))
        self.setMinimumSize(720, 460)
        self.resize(target_w, target_h)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # ---- Header ----
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)

        self.title_label = QLabel(self.tr("选择超分模型"), self)
        self.title_label.setProperty("role", "pageTitle")
        hint_text = (
            self.tr(
                "动画视频推荐 AnimeJaNai HD V3 / ModernSpanimation / Ani4K v2（已隐藏自动路由模型）"
            )
            if self._for_video
            else self.tr(
                "黑白/彩页混合漫画推荐 JaNai Auto；"
                "彩漫插画推荐 IllustrationJaNai V3；写实照片推荐 Nomos / ClearReality"
            )
        )
        self.subtitle_label = QLabel(hint_text, self)
        self.subtitle_label.setProperty("role", "secondary")
        self.subtitle_label.setWordWrap(True)
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)
        header_row.addLayout(title_col, 1)

        self.manage_models_btn = QPushButton(self.tr("管理 / 下载模型"), self)
        self.manage_models_btn.setProperty("role", "ghost")
        self.manage_models_btn.clicked.connect(self._on_manage_models)
        self.manage_models_btn.setVisible(self._on_open_models is not None)
        header_row.addWidget(self.manage_models_btn, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header_row)

        # ---- Filter card ----
        filter_card = QFrame(self)
        filter_card.setProperty("role", "card")
        filter_row = QHBoxLayout(filter_card)
        filter_row.setContentsMargins(12, 10, 12, 10)
        filter_row.setSpacing(8)

        self.search_edit = QLineEdit(filter_card)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText(self.tr("搜索模型名、系列、标签或适用说明..."))
        self.search_edit.textChanged.connect(self._apply_filters)

        self.series_filter = QComboBox(filter_card)
        self.series_filter.setMinimumWidth(136)
        self.series_filter.currentIndexChanged.connect(self._apply_filters)

        self.tag_filter = QComboBox(filter_card)
        self.tag_filter.setMinimumWidth(116)
        self.tag_filter.currentIndexChanged.connect(self._apply_filters)

        self.scale_filter = QComboBox(filter_card)
        self.scale_filter.setMinimumWidth(96)
        self.scale_filter.currentIndexChanged.connect(self._apply_filters)

        self.only_ready_check = QCheckBox(self.tr("仅本地就绪"), filter_card)
        self.only_ready_check.toggled.connect(self._apply_filters)

        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.series_filter)
        filter_row.addWidget(self.tag_filter)
        filter_row.addWidget(self.scale_filter)
        filter_row.addWidget(self.only_ready_check)
        root.addWidget(filter_card)

        # ---- Model table ----
        self.table = QTableWidget(0, 8, self)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("模型名称"),
                self.tr("标签"),
                self.tr("系列"),
                self.tr("倍率"),
                self.tr("降噪"),
                self.tr("速度"),
                self.tr("状态"),
                self.tr("适用说明"),
            ]
        )
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        style_table_view(self.table)

        self.tag_delegate = ModelTagDelegate(self.table, effective_theme=effective_theme)
        self.table.setItemDelegateForColumn(self.COL_TAGS, self.tag_delegate)
        self._desc_delegate = _DescWrapDelegate(self.table)
        self.table.setItemDelegateForColumn(self.COL_DESC, self._desc_delegate)

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        header.setMinimumSectionSize(56)
        header.sectionResized.connect(self._on_section_resized)
        header.sortIndicatorChanged.connect(self._on_sort_changed)
        self.table.setColumnWidth(self.COL_NAME, 210)
        self.table.setColumnWidth(self.COL_TAGS, 152)
        self.table.setColumnWidth(self.COL_SERIES, 126)
        self.table.setColumnWidth(self.COL_SCALE, 56)
        self.table.setColumnWidth(self.COL_DENOISE, 84)
        self.table.setColumnWidth(self.COL_SPEED, 84)
        self.table.setColumnWidth(self.COL_STATUS, 96)

        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self.table, 1)

        # ---- Footer ----
        footer_row = QHBoxLayout()
        footer_row.setSpacing(10)
        self.tip_label = QLabel("", self)
        self.tip_label.setProperty("role", "secondary")
        self.cancel_btn = QPushButton(self.tr("取消"), self)
        self.cancel_btn.setMinimumWidth(88)
        self.cancel_btn.clicked.connect(self.reject)
        self.confirm_btn = QPushButton(self.tr("确定"), self)
        self.confirm_btn.setProperty("role", "primary")
        self.confirm_btn.setMinimumWidth(88)
        self.confirm_btn.setDefault(True)
        self.confirm_btn.clicked.connect(self._confirm_selection)

        footer_row.addWidget(self.tip_label, 1)
        footer_row.addWidget(self.cancel_btn)
        footer_row.addWidget(self.confirm_btn)
        root.addLayout(footer_row)

        self._populate_filters()
        self._populate_table()

    def _populate_filters(self) -> None:
        series_groups = sorted(
            {describe_model(spec).series_group for spec in self._models},
            key=series_group_sort_key,
        )
        self.series_filter.blockSignals(True)
        self.series_filter.clear()
        self.series_filter.addItem(self.tr("全部系列"), "")
        for group in series_groups:
            self.series_filter.addItem(translate_series_group(group), group)
        self.series_filter.blockSignals(False)

        self.tag_filter.blockSignals(True)
        self.tag_filter.clear()
        self.tag_filter.addItem(self.tr("全部场景"), "")
        self.tag_filter.addItem(self.tr("推荐精选"), _RECOMMENDED_FILTER_VALUE)
        for tag in VALID_MODEL_TAGS:
            if self._for_video and tag == "auto":
                continue
            self.tag_filter.addItem(translate_model_tag(tag), tag)
        self.tag_filter.blockSignals(False)

        scales = sorted({spec.scale for spec in self._models}) or [1, 2, 3, 4]
        self.scale_filter.blockSignals(True)
        self.scale_filter.clear()
        self.scale_filter.addItem(self.tr("全部倍率"), 0)
        for scale in scales:
            self.scale_filter.addItem(f"{scale}x", scale)
        self.scale_filter.blockSignals(False)

    def _populate_table(self) -> None:
        palette = DARK_PALETTE if self._effective_theme == "dark" else LIGHT_PALETTE
        color_accent = QColor(palette["accent"])
        color_ok = QColor(palette["status_ok"])
        color_warn = QColor(palette["status_warn"])
        color_muted = QColor(palette["text_secondary"])

        recommended_text = self.tr("推荐")
        ready_text = self.tr("就绪")
        missing_text = self.tr("缺文件")

        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)

        ready_count = 0
        for idx, spec in enumerate(self._models):
            info = describe_model(spec)
            is_ready = spec.readiness == HealthStatus.OK
            if is_ready:
                ready_count += 1

            row = self.table.rowCount()
            self.table.insertRow(row)

            key_str = str(spec.key)
            display_label = info.friendly_name or spec.display_name or spec.name
            series_display = translate_series_group(info.series)
            denoise_label = translate_denoise_code(info.denoise_code)
            speed_label = translate_speed_tier(info.speed_tier)
            tag_text = format_model_tags_compact(spec.tags)

            path_hint = (
                self.tr("[自动路由]")
                if spec.is_auto_route
                else f"{spec.model_dir}/{spec.file_name}"
                if spec.model_dir and spec.file_name
                else spec.model_dir or spec.file_name or "-"
            )
            name_tooltip_lines = [
                display_label,
                f"{self.tr('标识')}: {spec.name} ({key_str})",
                f"{self.tr('系列')}: {series_display} · {self.tr('引擎')}: {spec.engine}",
                f"{self.tr('路径')}: {path_hint}",
            ]
            name_item = QTableWidgetItem(display_label)
            name_item.setToolTip("\n".join(name_tooltip_lines))
            name_item.setData(self.ROLE_MODEL_KEY, key_str)
            name_item.setData(self.ROLE_SERIES_GROUP, info.series_group)
            name_item.setData(self.ROLE_TAGS, spec.tags)
            name_item.setData(self.ROLE_SCALE, spec.scale)
            name_item.setData(self.ROLE_READY, is_ready)
            name_item.setData(self.ROLE_RECOMMENDED, info.recommended)

            translated_tags = " ".join(translate_model_tag(t) for t in spec.tags)
            search_haystack = " ".join(
                [
                    display_label,
                    spec.display_name,
                    spec.name,
                    key_str,
                    info.series,
                    series_display,
                    info.series_group,
                    translate_series_group(info.series_group),
                    spec.engine,
                    f"{spec.scale}x",
                    denoise_label,
                    speed_label,
                    " ".join(spec.tags),
                    translated_tags,
                    info.description,
                ]
            ).lower()
            name_item.setData(self.ROLE_SEARCH_TEXT, search_haystack)
            if not is_ready:
                name_item.setForeground(color_muted)

            tags_item = QTableWidgetItem(tag_text)
            tags_item.setData(MODEL_TAGS_ROLE, spec.tags)
            if tag_text:
                tags_item.setToolTip(tag_text)

            series_item = QTableWidgetItem(series_display)

            scale_item = _SortableItem(f"{spec.scale}x", spec.scale)
            scale_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            denoise_item = _SortableItem(denoise_label, info.denoise_rank)
            denoise_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            speed_item = _SortableItem(speed_label, info.speed_rank)
            speed_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            if is_ready and info.recommended:
                status_text = f"{recommended_text} · {ready_text}"
                status_color = color_accent
                status_group = 0
                status_tip = self.tr("推荐模型 · 本地权重已就绪")
            elif is_ready:
                status_text = ready_text
                status_color = color_ok
                status_group = 1
                status_tip = self.tr("本地权重已就绪")
            elif info.recommended:
                status_text = f"{recommended_text} · {missing_text}"
                status_color = color_warn
                status_group = 2
                status_tip = self.tr("未找到本地模型权重文件，可在「模型管理」下载")
            else:
                status_text = missing_text
                status_color = color_muted
                status_group = 3
                status_tip = self.tr("未找到本地模型权重文件，可在「模型管理」下载")

            status_item = _SortableItem(status_text, (status_group, idx))
            status_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            status_item.setForeground(status_color)
            status_item.setToolTip(status_tip)

            desc_text = info.description or (
                f"{spec.engine} · {path_hint}" if not spec.is_builtin else ""
            )
            desc_item = QTableWidgetItem(desc_text)
            if desc_text:
                desc_item.setToolTip(
                    f"{desc_text}\n{self.tr('标签')}: {tag_text}" if tag_text else desc_text
                )

            self.table.setItem(row, self.COL_NAME, name_item)
            self.table.setItem(row, self.COL_TAGS, tags_item)
            self.table.setItem(row, self.COL_SERIES, series_item)
            self.table.setItem(row, self.COL_SCALE, scale_item)
            self.table.setItem(row, self.COL_DENOISE, denoise_item)
            self.table.setItem(row, self.COL_SPEED, speed_item)
            self.table.setItem(row, self.COL_STATUS, status_item)
            self.table.setItem(row, self.COL_DESC, desc_item)

        self._ready_count = ready_count
        self._total_count = len(self._models)
        self.table.setSortingEnabled(True)
        self.table.sortItems(self.COL_STATUS, Qt.SortOrder.AscendingOrder)

        matched_row = -1
        if self._current_key:
            for row in range(self.table.rowCount()):
                item = self.table.item(row, self.COL_NAME)
                if item is not None and item.data(self.ROLE_MODEL_KEY) == self._current_key:
                    matched_row = row
                    break
        if matched_row >= 0:
            self.table.selectRow(matched_row)
            target_item = self.table.item(matched_row, self.COL_NAME)
            if target_item is not None:
                self.table.scrollToItem(target_item, QAbstractItemView.ScrollHint.PositionAtCenter)
        elif self.table.rowCount() > 0:
            self.table.selectRow(0)

        self._update_tip_label(self.table.rowCount())
        self._update_selected_row_height()
        self._update_confirm_enabled()

    def _apply_filters(self) -> None:
        keyword = self.search_edit.text().strip().lower()
        series_group = str(self.series_filter.currentData() or "")
        tag_filter = str(self.tag_filter.currentData() or "")
        scale_val = int(self.scale_filter.currentData() or 0)
        only_ready = self.only_ready_check.isChecked()

        visible_count = 0
        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, self.COL_NAME)
            if name_item is None:
                continue
            row_group = str(name_item.data(self.ROLE_SERIES_GROUP) or "")
            row_tags: tuple[str, ...] = name_item.data(self.ROLE_TAGS) or ()
            row_scale = int(name_item.data(self.ROLE_SCALE) or 0)
            row_ready = bool(name_item.data(self.ROLE_READY))
            row_rec = bool(name_item.data(self.ROLE_RECOMMENDED))
            row_search = str(name_item.data(self.ROLE_SEARCH_TEXT) or "")

            hidden = False
            if series_group and row_group != series_group:
                hidden = True
            elif tag_filter == _RECOMMENDED_FILTER_VALUE and not row_rec:
                hidden = True
            elif (
                tag_filter
                and tag_filter != _RECOMMENDED_FILTER_VALUE
                and tag_filter not in row_tags
            ):
                hidden = True
            elif scale_val > 0 and row_scale != scale_val:
                hidden = True
            elif only_ready and not row_ready:
                hidden = True
            elif keyword and keyword not in row_search:
                hidden = True

            self.table.setRowHidden(row, hidden)
            if not hidden:
                visible_count += 1

        self._update_tip_label(visible_count)
        self._update_selected_row_height()
        self._update_confirm_enabled()

    def _update_tip_label(self, visible_count: int) -> None:
        if self._ready_count == 0 and self._total_count > 0:
            self.tip_label.setText(
                self.tr(
                    "未检测到本地模型文件（请前往「模型管理」下载或配置目录）· 显示 {0}/{1}"
                ).format(
                    visible_count,
                    self._total_count,
                )
            )
        else:
            self.tip_label.setText(
                self.tr("本地就绪 {0}/{1} · 显示 {2} 项 · 双击行可直接确认").format(
                    self._ready_count,
                    self._total_count,
                    visible_count,
                )
            )

    def _selected_visible_row(self) -> int:
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            return -1
        row = selected[0].row()
        if row < 0 or self.table.isRowHidden(row):
            return -1
        return row

    def _update_confirm_enabled(self) -> None:
        self.confirm_btn.setEnabled(self._selected_visible_row() >= 0)

    def _on_selection_changed(self) -> None:
        self._update_selected_row_height()
        self._update_confirm_enabled()

    def _on_section_resized(self, _index: int, _old_size: int, _new_size: int) -> None:
        self._update_selected_row_height()

    def _on_sort_changed(self, _index: int, _order: Qt.SortOrder) -> None:
        self._update_selected_row_height()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Recompute selected description row height on dialog resize."""
        super().resizeEvent(event)
        self._update_selected_row_height()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Adjust selected description row height once laid out."""
        super().showEvent(event)
        self._update_selected_row_height()

    def _update_selected_row_height(self) -> None:
        selected_row = self._selected_visible_row()
        for row in range(self.table.rowCount()):
            if row == selected_row:
                continue
            if self.table.rowHeight(row) != self.DEFAULT_ROW_HEIGHT:
                self.table.setRowHeight(row, self.DEFAULT_ROW_HEIGHT)

        if selected_row < 0:
            return
        desc_item = self.table.item(selected_row, self.COL_DESC)
        if desc_item is None:
            return
        text = desc_item.text() or ""
        if not text:
            return
        col_w = self.table.columnWidth(self.COL_DESC)
        opt = QStyleOptionViewItem()
        self.table.initViewItemOption(opt)
        opt.state |= QStyle.StateFlag.State_Selected
        index = self.table.model().index(selected_row, self.COL_DESC)
        self._desc_delegate.initStyleOption(opt, index)
        text_w = max(80, col_w - 22)
        fm = QFontMetrics(opt.font)
        rect = fm.boundingRect(
            QRect(0, 0, text_w, 10000),
            int(Qt.TextFlag.TextWordWrap),
            text,
        )
        target_h = max(self.DEFAULT_ROW_HEIGHT, rect.height() + 18)
        if self.table.rowHeight(selected_row) != target_h:
            self.table.setRowHeight(selected_row, target_h)
        self.table.viewport().update()

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if row >= 0 and not self.table.isRowHidden(row):
            self.table.selectRow(row)
            self._confirm_selection()

    def _confirm_selection(self) -> None:
        row = self._selected_visible_row()
        if row < 0:
            return
        item = self.table.item(row, self.COL_NAME)
        if item is None:
            return
        self._selected_key = str(item.data(self.ROLE_MODEL_KEY) or "")
        self.accept()

    def _on_manage_models(self) -> None:
        cb = self._on_open_models
        self.reject()
        if cb is not None:
            cb()

    def selected_model_key(self) -> str:
        """Return the logical model key confirmed by the user."""
        return self._selected_key

    def visible_row_count(self) -> int:
        """Return the number of currently visible rows after active filters."""
        return sum(1 for row in range(self.table.rowCount()) if not self.table.isRowHidden(row))


class ModelSelectorButton(QPushButton):
    """Compact elided picker button opening ``ModelSelectDialog`` on click."""

    model_changed = Signal(str)
    open_models_requested = Signal()

    def __init__(
        self,
        *,
        for_video: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._for_video = for_video
        self._effective_theme = "light"
        self._models: list[ModelSpec] = []
        self._selected_key: str = ""
        self._full_text: str = ""

        self.setProperty("role", "modelPicker")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(32)
        self.clicked.connect(self._on_clicked)
        self._refresh_button_presentation()

    def set_theme(self, effective_theme: str) -> None:
        """Update active theme used for the chevron indicator and picker dialog."""
        self._effective_theme = effective_theme
        self.update()

    def set_models(self, models: Sequence[ModelSpec]) -> None:
        """Replace candidate models while preserving selection or picking a smart default."""
        filtered = [spec for spec in models if not (self._for_video and spec.is_auto_route)]
        self._models = filtered
        available_keys = {str(spec.key) for spec in filtered}
        prev_key = self._selected_key

        if not filtered:
            self._selected_key = ""
        elif prev_key in available_keys:
            self._selected_key = prev_key
        else:
            self._selected_key = pick_default_model_key(filtered)

        self._refresh_button_presentation()
        if self._selected_key != prev_key:
            self.model_changed.emit(self._selected_key)

    def set_grouped_models(self, grouped_models: Mapping[str, Sequence[ModelSpec]]) -> None:
        """Flatten grouped model mappings and update candidate models."""
        flattened: list[ModelSpec] = []
        seen: set[str] = set()
        for specs in grouped_models.values():
            for spec in specs:
                key_str = str(spec.key)
                if key_str not in seen:
                    seen.add(key_str)
                    flattened.append(spec)
        self.set_models(flattened)

    def models(self) -> list[ModelSpec]:
        """Return a shallow copy of the current candidate models."""
        return list(self._models)

    def model_count(self) -> int:
        """Return the number of selectable models currently loaded."""
        return len(self._models)

    def selected_model_key(self) -> str:
        """Return the currently selected logical model key string."""
        return self._selected_key

    def selected_spec(self) -> ModelSpec | None:
        """Return the ``ModelSpec`` for the current selection, if any."""
        for spec in self._models:
            if str(spec.key) == self._selected_key:
                return spec
        return None

    def set_selected_model_key(self, model_key: str) -> bool:
        """Programmatically select a model by logical key; returns True if found."""
        target = str(model_key or "")
        if not target:
            return False
        if not any(str(spec.key) == target for spec in self._models):
            return False
        changed = target != self._selected_key
        self._selected_key = target
        self._refresh_button_presentation()
        if changed:
            self.model_changed.emit(self._selected_key)
        return True

    def full_display_text(self) -> str:
        """Return the un-elided display text currently represented by this button."""
        return self._full_text

    def retranslate_ui(self) -> None:
        """Refresh translated display text and tooltip after a language change."""
        self._refresh_button_presentation()

    def _format_tooltip(self, spec: ModelSpec) -> str:
        info = describe_model(spec)
        display_name = info.friendly_name or spec.display_name or spec.name
        series_display = translate_series_group(info.series)
        status = (
            self.tr("本地权重已就绪")
            if spec.readiness == HealthStatus.OK
            else self.tr("未检测到本地权重文件")
        )
        meta_parts = [series_display, f"{spec.scale}x", spec.engine]
        if info.denoise_code:
            meta_parts.append(translate_denoise_code(info.denoise_code))
        if info.speed_tier:
            meta_parts.append(translate_speed_tier(info.speed_tier))
        lines = [
            f"{display_name} ({' · '.join(meta_parts)})",
            f"{self.tr('状态')}: {status}",
        ]
        tag_text = format_model_tags_compact(spec.tags)
        if tag_text:
            lines.append(f"{self.tr('标签')}: {tag_text}")
        if info.description:
            lines.append(info.description)
        lines.append(str(spec.key))
        return "\n".join(lines)

    def _refresh_button_presentation(self) -> None:
        spec = self.selected_spec()
        if spec is None:
            self._full_text = self.tr("无可用模型 — 前往模型管理")
            self.setToolTip(self.tr("点击前往模型管理下载或配置模型目录"))
        else:
            info = describe_model(spec)
            self._full_text = format_model_summary_label(spec, info)
            self.setToolTip(self._format_tooltip(spec))
        self._apply_elided_text()

    def _apply_elided_text(self) -> None:
        cur_w = self.width()
        max_w = self.maximumWidth()
        if cur_w > 60:
            target_w = cur_w
        elif 0 < max_w < 10000:
            target_w = max_w
        else:
            target_w = 220
        avail_w = max(60, target_w - 38)
        elided = self.fontMetrics().elidedText(
            self._full_text,
            Qt.TextElideMode.ElideRight,
            avail_w,
        )
        if self.text() != elided:
            self.setText(elided)

    def _on_clicked(self) -> None:
        if not self._models:
            self.open_models_requested.emit()
            return
        self.open_selector_dialog()

    def open_selector_dialog(self) -> bool:
        """Open ``ModelSelectDialog`` modally and apply the chosen model if accepted."""
        if not self._models:
            return False
        dialog = ModelSelectDialog(
            self._models,
            current_key=self._selected_key,
            for_video=self._for_video,
            effective_theme=self._effective_theme,
            on_open_models=self.open_models_requested.emit,
            parent=self,
        )
        if dialog.exec() == int(QDialog.DialogCode.Accepted):
            chosen = dialog.selected_model_key()
            if chosen:
                return self.set_selected_model_key(chosen)
        return False

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Re-elide button label when width changes."""
        super().resizeEvent(event)
        self._apply_elided_text()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        """Apply elided label once geometry is established."""
        super().showEvent(event)
        self._apply_elided_text()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        """Refresh elision on font or layout direction updates."""
        super().changeEvent(event)
        if event.type() in (
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.LayoutDirectionChange,
        ):
            self._apply_elided_text()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """Paint the standard picker button plus a crisp trailing chevron indicator."""
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        palette = DARK_PALETTE if self._effective_theme == "dark" else LIGHT_PALETTE
        if self.isEnabled():
            color = QColor(palette["text_secondary"])
        else:
            color = self.palette().color(
                QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText
            )
        if not color.isValid():
            color = self.palette().text().color()
        pen = QPen(
            color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
        )
        painter.setPen(pen)

        is_rtl = self.layoutDirection() == Qt.LayoutDirection.RightToLeft
        cx = 16.0 if is_rtl else float(self.width() - 16)
        cy = float(self.height()) / 2.0
        painter.drawLine(QPointF(cx - 4.0, cy - 2.0), QPointF(cx, cy + 2.2))
        painter.drawLine(QPointF(cx, cy + 2.2), QPointF(cx + 4.0, cy - 2.0))
        painter.end()
