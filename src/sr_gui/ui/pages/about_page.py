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
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.update_checker import UpdateChecker, UpdateCheckResult, is_allowed_release_url
from sr_gui.infra.paths import AppPaths
from sr_gui.ui.shell.icons import build_app_logo_pixmap
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE
from sr_gui.version import APP_DISPLAY_NAME, REPO_URL, __version__


def _get_sr_vulkan_version() -> str:
    try:
        return importlib.metadata.version("sr-vulkan")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _get_heif_plugin_version() -> str:
    try:
        return importlib.metadata.version("sr-vulkan-plugin-heif")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _read_license_text(licenses_dir: Path, filename: str, fallback: str) -> str:
    candidate = licenses_dir / filename
    try:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    except OSError:
        pass
    return fallback


class OpenSourceLicensesDialog(QDialog):
    """Modal dialog presenting third-party notices and full LGPL/GPL v3 texts."""

    def __init__(self, licenses_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("开源许可"))
        self.resize(740, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.tabs = QTabWidget(self)
        tab_specs = (
            (
                self.tr("第三方声明"),
                "THIRD_PARTY_LICENSES.md",
                "Qt 6 / PySide6: GNU LGPL v3.0 (https://www.qt.io/download-open-source)\n"
                "sr-vulkan-plugin-heif / libheif: GNU LGPL v3.0+\n"
                "sr-vulkan: MIT License\n",
            ),
            (
                "GNU LGPL v3",
                "LGPL-3.0.txt",
                "GNU Lesser General Public License v3.0 (https://www.gnu.org/licenses/lgpl-3.0.html)",
            ),
            (
                "GNU GPL v3",
                "GPL-3.0.txt",
                "GNU General Public License v3.0 (https://www.gnu.org/licenses/gpl-3.0.html)",
            ),
        )
        self.editors: list[QPlainTextEdit] = []
        for tab_title, filename, fallback in tab_specs:
            editor = QPlainTextEdit(self.tabs)
            editor.setReadOnly(True)
            editor.setProperty("role", "mono")
            editor.setPlainText(_read_license_text(licenses_dir, filename, fallback))
            self.tabs.addTab(editor, tab_title)
            self.editors.append(editor)
        layout.addWidget(self.tabs, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_btn is not None:
            close_btn.setText(self.tr("关闭"))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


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
        self._heif_plugin_version = _get_heif_plugin_version()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # ---- App identity & diagnostics card ----
        self._info_box = QGroupBox(self.tr("应用信息"), self)
        info_layout = QVBoxLayout(self._info_box)
        info_layout.setSpacing(10)

        hero_row = QHBoxLayout()
        hero_row.setSpacing(14)
        self.logo_label = QLabel(self._info_box)
        self.logo_label.setFixedSize(48, 48)
        hero_row.addWidget(self.logo_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_label = QLabel(f"{APP_DISPLAY_NAME}  v{__version__}", self._info_box)
        title_label.setProperty("role", "pageTitle")
        title_col.addWidget(title_label)
        repo_link = QLabel(f'<a href="{REPO_URL}">{REPO_URL}</a>', self._info_box)
        repo_link.setOpenExternalLinks(True)
        title_col.addWidget(repo_link)
        hero_row.addLayout(title_col, 1)

        self.copy_diag_btn = QPushButton(self.tr("复制诊断信息"), self._info_box)
        self.copy_diag_btn.clicked.connect(self._on_copy_diagnostics)
        hero_row.addWidget(self.copy_diag_btn, 0, Qt.AlignmentFlag.AlignTop)
        info_layout.addLayout(hero_row)

        env_summary = QLabel(
            f"sr-vulkan {self._sr_vulkan_version} · PySide6 {pyside_version} · "
            f"Python {platform.python_version()} · {platform.system()}",
            self._info_box,
        )
        env_summary.setProperty("role", "secondary")
        info_layout.addWidget(env_summary)

        # Paths with monospace style + open/copy buttons
        self.open_logs_btn: QPushButton | None = None
        self._path_labels: list[tuple[QLabel, str]] = []
        self._open_buttons: list[QPushButton] = []
        self._copy_buttons: list[QPushButton] = []
        for label_key, path_obj in (
            ("配置目录", paths.config_dir),
            ("数据目录", paths.data_dir),
            ("日志目录", paths.logs_dir),
        ):
            row = QHBoxLayout()
            row.setSpacing(8)
            k_lbl = QLabel(self.tr(label_key), self._info_box)
            k_lbl.setMinimumWidth(84)
            self._path_labels.append((k_lbl, label_key))
            v_lbl = QLabel(str(path_obj), self._info_box)
            v_lbl.setProperty("role", "mono")
            v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            open_btn = QPushButton(self.tr("打开"), self._info_box)
            open_btn.setProperty("role", "ghost")
            open_btn.clicked.connect(lambda _c=False, p=path_obj: self._open_dir(p))
            self._open_buttons.append(open_btn)
            copy_btn = QPushButton(self.tr("复制"), self._info_box)
            copy_btn.setProperty("role", "ghost")
            copy_btn.clicked.connect(lambda _c=False, p=path_obj: self._copy_text(str(p)))
            self._copy_buttons.append(copy_btn)
            row.addWidget(k_lbl)
            row.addWidget(v_lbl, 1)
            row.addWidget(open_btn)
            row.addWidget(copy_btn)
            info_layout.addLayout(row)
            if label_key == "日志目录":
                self.open_logs_btn = open_btn

        layout.addWidget(self._info_box)

        # ---- Open-source licenses & Qt LGPL v3 notice card ----
        self._license_box = QGroupBox(self.tr("开源许可"), self)
        lic_layout = QVBoxLayout(self._license_box)
        lic_layout.setSpacing(10)
        self.license_summary_label = QLabel(
            self.tr(
                "本软件基于 BSD 3-Clause 协议开源。"
                "界面基于遵循 GNU LGPL v3 协议动态链接的 Qt / PySide6，"
                "HEIF 解码基于遵循 GNU LGPL v3 协议动态加载的 libheif。"
            ),
            self._license_box,
        )
        self.license_summary_label.setProperty("role", "secondary")
        self.license_summary_label.setWordWrap(True)
        lic_layout.addWidget(self.license_summary_label)

        lic_btn_row = QHBoxLayout()
        lic_btn_row.setSpacing(10)
        self.licenses_btn = QPushButton(self.tr("查看开源许可"), self._license_box)
        self.licenses_btn.clicked.connect(self._on_open_licenses)
        self.about_qt_btn = QPushButton(self.tr("关于 Qt"), self._license_box)
        self.about_qt_btn.setProperty("role", "ghost")
        self.about_qt_btn.clicked.connect(self._on_about_qt)
        lic_btn_row.addWidget(self.licenses_btn)
        lic_btn_row.addWidget(self.about_qt_btn)
        lic_btn_row.addStretch(1)
        lic_layout.addLayout(lic_btn_row)
        layout.addWidget(self._license_box)

        # ---- Update checker card ----
        self._update_box = QGroupBox(self.tr("更新检查"), self)
        upd_layout = QVBoxLayout(self._update_box)
        upd_layout.setSpacing(10)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.check_btn = QPushButton(self.tr("检查更新"), self._update_box)
        self.check_btn.setProperty("role", "primary")
        self.check_btn.clicked.connect(self._on_check_updates)
        self.open_release_btn = QPushButton(self.tr("打开下载页面"), self._update_box)
        self.open_release_btn.setEnabled(False)
        self.open_release_btn.clicked.connect(self._on_open_release)
        self.status_label = QLabel(self.tr("尚未检查更新"), self._update_box)
        self.status_label.setProperty("role", "secondary")
        self._last_update_result: UpdateCheckResult | None = None
        btn_row.addWidget(self.check_btn)
        btn_row.addWidget(self.open_release_btn)
        btn_row.addWidget(self.status_label, 1)
        upd_layout.addLayout(btn_row)

        self.notes_edit = QPlainTextEdit(self._update_box)
        self.notes_edit.setReadOnly(True)
        self.notes_edit.setVisible(False)
        upd_layout.addWidget(self.notes_edit, 1)
        layout.addWidget(self._update_box)
        layout.addStretch(1)

        self._bridge.update_check_finished.connect(self.apply_update_result)
        self.set_theme("light")

    def set_theme(self, effective_theme: str) -> None:
        """Recolor the brand mark for ``light`` or ``dark`` mode."""
        palette = DARK_PALETTE if effective_theme == "dark" else LIGHT_PALETTE
        self.logo_label.setPixmap(build_app_logo_pixmap(48, palette["accent"]))

    def retranslate_ui(self) -> None:
        """Refresh all translated labels on the About page."""
        self._info_box.setTitle(self.tr("应用信息"))
        self.copy_diag_btn.setText(self.tr("复制诊断信息"))
        for lbl, key in self._path_labels:
            lbl.setText(self.tr(key))
        for btn in self._open_buttons:
            btn.setText(self.tr("打开"))
        for btn in self._copy_buttons:
            btn.setText(self.tr("复制"))
        self._license_box.setTitle(self.tr("开源许可"))
        self.license_summary_label.setText(
            self.tr(
                "本软件基于 BSD 3-Clause 协议开源。"
                "界面基于遵循 GNU LGPL v3 协议动态链接的 Qt / PySide6，"
                "HEIF 解码基于遵循 GNU LGPL v3 协议动态加载的 libheif。"
            )
        )
        self.licenses_btn.setText(self.tr("查看开源许可"))
        self.about_qt_btn.setText(self.tr("关于 Qt"))
        self._update_box.setTitle(self.tr("更新检查"))
        self.check_btn.setText(self.tr("检查更新"))
        self.open_release_btn.setText(self.tr("打开下载页面"))
        if self._last_update_result is not None:
            self.apply_update_result(self._last_update_result)
        else:
            self.status_label.setText(self.tr("尚未检查更新"))

    def create_licenses_dialog(self) -> OpenSourceLicensesDialog:
        """Instantiate the open-source licenses dialog backed by bundled license files."""
        return OpenSourceLicensesDialog(self._paths.licenses_dir, self)

    def _on_open_licenses(self) -> None:
        dlg = self.create_licenses_dialog()
        dlg.exec()

    def _on_about_qt(self) -> None:
        QMessageBox.aboutQt(self, self.tr("关于 Qt"))

    def _open_dir(self, path_obj: Path) -> None:
        path_obj.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path_obj)))

    def _copy_text(self, text: str) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)

    def _on_copy_diagnostics(self) -> None:
        lines = [
            f"{APP_DISPLAY_NAME} v{__version__}",
            f"sr-vulkan: {self._sr_vulkan_version}",
            f"sr-vulkan-plugin-heif: {self._heif_plugin_version}",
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
        self._last_update_result = result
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
