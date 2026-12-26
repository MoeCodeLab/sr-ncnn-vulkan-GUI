"""About page with version metadata, diagnostics copy, and GitHub update checking."""

from __future__ import annotations

import importlib.metadata
import platform
import threading
from pathlib import Path

from PySide6 import __version__ as pyside_version
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.update_checker import UpdateChecker, UpdateCheckResult, is_allowed_release_url
from sr_gui.infra.paths import AppPaths
from sr_gui.ui.shell.icons import build_app_logo_pixmap
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE
from sr_gui.version import APP_NAME, REPO_URL, __version__


def _get_sr_vulkan_version() -> str:
    try:
        return importlib.metadata.version("sr-vulkan")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class AboutPage(QWidget):
    """Displays version/path diagnostics and manual GitHub Release update checking."""

    def __init__(
        self,
        paths: AppPaths,
        update_checker: UpdateChecker | None,
        bridge: QtEventBridge,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._paths = paths
        self._update_checker = update_checker
        self._bridge = bridge
        self._release_url = ""
        self._sr_vulkan_version = _get_sr_vulkan_version()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # ---- App identity & diagnostics card ----
        info_box = QGroupBox(self.tr("应用信息"), self)
        info_layout = QVBoxLayout(info_box)
        info_layout.setSpacing(10)

        hero_row = QHBoxLayout()
        hero_row.setSpacing(14)
        self.logo_label = QLabel(info_box)
        self.logo_label.setFixedSize(48, 48)
        hero_row.addWidget(self.logo_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_label = QLabel(f"{APP_NAME}  v{__version__}", info_box)
        title_label.setProperty("role", "pageTitle")
        title_col.addWidget(title_label)
        repo_link = QLabel(f'<a href="{REPO_URL}">{REPO_URL}</a>', info_box)
        repo_link.setOpenExternalLinks(True)
        title_col.addWidget(repo_link)
        hero_row.addLayout(title_col, 1)

        self.copy_diag_btn = QPushButton(self.tr("复制诊断信息"), info_box)
        self.copy_diag_btn.clicked.connect(self._on_copy_diagnostics)
        hero_row.addWidget(self.copy_diag_btn, 0, Qt.AlignmentFlag.AlignTop)
        info_layout.addLayout(hero_row)

        env_summary = QLabel(
            f"sr-vulkan {self._sr_vulkan_version} · PySide6 {pyside_version} · "
            f"Python {platform.python_version()} · {platform.system()}",
            info_box,
        )
        env_summary.setProperty("role", "secondary")
        info_layout.addWidget(env_summary)

        # Paths with monospace style + open/copy buttons
        self.open_logs_btn: QPushButton | None = None
        for label_key, path_obj in (
            ("配置目录", paths.config_dir),
            ("数据目录", paths.data_dir),
            ("日志目录", paths.logs_dir),
        ):
            row = QHBoxLayout()
            row.setSpacing(8)
            k_lbl = QLabel(self.tr(label_key), info_box)
            k_lbl.setMinimumWidth(84)
            v_lbl = QLabel(str(path_obj), info_box)
            v_lbl.setProperty("role", "mono")
            v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            open_btn = QPushButton(self.tr("打开"), info_box)
            open_btn.setProperty("role", "ghost")
            open_btn.clicked.connect(lambda _c=False, p=path_obj: self._open_dir(p))
            copy_btn = QPushButton(self.tr("复制"), info_box)
            copy_btn.setProperty("role", "ghost")
            copy_btn.clicked.connect(lambda _c=False, p=path_obj: self._copy_text(str(p)))
            row.addWidget(k_lbl)
            row.addWidget(v_lbl, 1)
            row.addWidget(open_btn)
            row.addWidget(copy_btn)
            info_layout.addLayout(row)
            if label_key == "日志目录":
                self.open_logs_btn = open_btn

        layout.addWidget(info_box)

        # ---- Update checker card ----
        update_box = QGroupBox(self.tr("更新检查"), self)
        upd_layout = QVBoxLayout(update_box)
        upd_layout.setSpacing(10)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.check_btn = QPushButton(self.tr("检查更新"), update_box)
        self.check_btn.setProperty("role", "primary")
        self.check_btn.clicked.connect(self._on_check_updates)
        self.open_release_btn = QPushButton(self.tr("打开下载页面"), update_box)
        self.open_release_btn.setEnabled(False)
        self.open_release_btn.clicked.connect(self._on_open_release)
        self.status_label = QLabel(self.tr("尚未检查更新"), update_box)
        self.status_label.setProperty("role", "secondary")
        btn_row.addWidget(self.check_btn)
        btn_row.addWidget(self.open_release_btn)
        btn_row.addWidget(self.status_label, 1)
        upd_layout.addLayout(btn_row)

        self.notes_edit = QPlainTextEdit(update_box)
        self.notes_edit.setReadOnly(True)
        self.notes_edit.setVisible(False)
        upd_layout.addWidget(self.notes_edit, 1)
        layout.addWidget(update_box)
        layout.addStretch(1)

        self._bridge.update_check_finished.connect(self.apply_update_result)
        self.set_theme("light")

    def set_theme(self, effective_theme: str) -> None:
        """Recolor the brand mark for ``light`` or ``dark`` mode."""
        palette = DARK_PALETTE if effective_theme == "dark" else LIGHT_PALETTE
        self.logo_label.setPixmap(build_app_logo_pixmap(48, palette["accent"]))

    def _open_dir(self, path_obj: Path) -> None:
        path_obj.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path_obj)))

    def _copy_text(self, text: str) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def _on_copy_diagnostics(self) -> None:
        lines = [
            f"{APP_NAME} v{__version__}",
            f"sr-vulkan: {self._sr_vulkan_version}",
            f"PySide6: {pyside_version}",
            f"Python: {platform.python_version()}",
            f"OS: {platform.platform()}",
            f"Config: {self._paths.config_dir}",
            f"Data: {self._paths.data_dir}",
            f"Logs: {self._paths.logs_dir}",
        ]
        self._copy_text("\n".join(lines))

    def _on_check_updates(self) -> None:
        if self._update_checker is None:
            self.status_label.setText(self.tr("更新检查服务未配置"))
            return
        self.check_btn.setEnabled(False)
        self.status_label.setText(self.tr("正在检查更新..."))
        checker = self._update_checker

        def _worker() -> None:
            res = checker.check(manual=True)
            self._bridge.emit_update_check_finished(res)

        threading.Thread(target=_worker, name="sr-update-check", daemon=True).start()

    def apply_update_result(self, result: UpdateCheckResult) -> None:
        """Display the outcome of an update check."""
        self.check_btn.setEnabled(True)
        if result.status == "suppressed":
            return
        if result.status == "error":
            self.status_label.setText(self.tr("检查更新失败: {0}").format(result.error))
            self.open_release_btn.setEnabled(False)
            self.notes_edit.setVisible(False)
            return
        if result.status == "up_to_date":
            self.status_label.setText(self.tr("当前已是最新版本"))
            self.open_release_btn.setEnabled(False)
            self.notes_edit.setVisible(False)
            return
        if result.release is not None:
            self._release_url = result.release.html_url
            self.status_label.setText(self.tr("发现新正式版: {0}").format(result.release.tag_name))
            self.notes_edit.setPlainText(result.release.body)
            self.notes_edit.setVisible(bool(result.release.body.strip()))
            self.open_release_btn.setEnabled(is_allowed_release_url(self._release_url))

    def _on_open_release(self) -> None:
        if self._release_url and is_allowed_release_url(self._release_url):
            QDesktopServices.openUrl(QUrl(self._release_url))
