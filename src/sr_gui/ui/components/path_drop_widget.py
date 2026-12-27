"""Drag-and-drop file/folder picker widget shared by batch and compare pages."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDragLeaveEvent, QDropEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sr_gui.ui.shell.icons import build_empty_icon_pixmap
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE


class PathDropWidget(QFrame):
    """Accepts dragged local files/folders and displays integrated selection status."""

    paths_dropped = Signal(list)
    cleared = Signal()

    def __init__(
        self,
        *,
        allow_dirs: bool = True,
        file_filter: str = "All Files (*.*)",
        prompt_text: str = "拖拽文件或文件夹到此处",
        default_status_text: str = "未选择输入路径",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._allow_dirs = allow_dirs
        self._file_filter = file_filter
        self._prompt_text = prompt_text
        self._default_status_text = default_status_text
        self._has_selection = False
        self._effective_theme = "light"
        self.setObjectName("PathDropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(92)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self.icon_label = QLabel(self)
        self.icon_label.setFixedSize(28, 28)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top_row.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        self.label = QLabel(self.tr(prompt_text), self)
        self.label.setProperty("role", "sectionTitle")
        self.label.setWordWrap(True)
        text_col.addWidget(self.label)

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.selected_label = QLabel(self.tr(default_status_text), self)
        self.selected_label.setProperty("role", "secondary")
        self.selected_label.setWordWrap(True)
        status_row.addWidget(self.selected_label, 1)

        self.clear_btn = QPushButton(self.tr("清除"), self)
        self.clear_btn.setProperty("role", "ghost")
        self.clear_btn.setVisible(False)
        self.clear_btn.clicked.connect(self._on_clear_clicked)
        status_row.addWidget(self.clear_btn)
        text_col.addLayout(status_row)
        top_row.addLayout(text_col, 1)
        root.addLayout(top_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.pick_files_btn = QPushButton(self.tr("选择文件"), self)
        self.pick_files_btn.clicked.connect(self._browse_files)
        btn_row.addWidget(self.pick_files_btn)

        self.pick_dir_btn: QPushButton | None = None
        if allow_dirs:
            self.pick_dir_btn = QPushButton(self.tr("选择目录"), self)
            self.pick_dir_btn.clicked.connect(self._browse_dir)
            btn_row.addWidget(self.pick_dir_btn)
        btn_row.addStretch(1)
        root.addLayout(btn_row)

        self.set_theme("light")

    def set_theme(self, effective_theme: str) -> None:
        """Recolor the upload icon for ``light`` or ``dark`` mode."""
        self._effective_theme = "dark" if effective_theme == "dark" else "light"
        palette = DARK_PALETTE if self._effective_theme == "dark" else LIGHT_PALETTE
        self.icon_label.setPixmap(
            build_empty_icon_pixmap("upload", palette["text_secondary"], size=24)
        )

    def set_selected_summary(self, text: str, *, has_selection: bool) -> None:
        """Update the integrated selection summary line and clear button."""
        self._has_selection = has_selection
        self.selected_label.setText(text)
        self.clear_btn.setVisible(has_selection)

    def retranslate_ui(self) -> None:
        """Refresh translated labels after a language change."""
        self.label.setText(self.tr(self._prompt_text))
        self.clear_btn.setText(self.tr("清除"))
        self.pick_files_btn.setText(self.tr("选择文件"))
        if self.pick_dir_btn is not None:
            self.pick_dir_btn.setText(self.tr("选择目录"))
        if not self._has_selection:
            self.selected_label.setText(self.tr(self._default_status_text))

    def _on_clear_clicked(self) -> None:
        self.set_selected_summary(self.tr(self._default_status_text), has_selection=False)
        self.cleared.emit()

    def _set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)
        self.label.style().unpolish(self.label)
        self.label.style().polish(self.label)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        """Accept local file URL drops and highlight the drop zone."""
        if event.mimeData().hasUrls():
            self._set_drag_active(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:  # noqa: N802
        """Clear active drag highlight when pointer leaves the drop zone."""
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        """Emit dropped local file/directory paths and clear drag highlight."""
        self._set_drag_active(False)
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.isLocalFile() and u.toLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()

    def _browse_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.tr("选择文件"),
            "",
            self._file_filter,
        )
        if files:
            self.paths_dropped.emit(files)

    def _browse_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, self.tr("选择目录"))
        if directory:
            self.paths_dropped.emit([directory])
