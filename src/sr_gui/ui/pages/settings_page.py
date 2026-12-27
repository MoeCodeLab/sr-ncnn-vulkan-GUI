"""Application settings page backed by ``SettingBinding`` and ``ConfigStore``."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.config_store import LANGUAGE_OPTIONS, ConfigStore, ThemeMode
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.scheduler import TaskScheduler
from sr_gui.core.video_runner import VideoBatchRunner
from sr_gui.domain.errors import EngineBusyError
from sr_gui.domain.models import DependencyCheckResult, EnvironmentHealthReport, HealthStatus
from sr_gui.ui.components.health_i18n import format_dependency_summary
from sr_gui.ui.components.setting_binding import SettingBinding
from sr_gui.version import FFMPEG_DOWNLOAD_URL, LIBMPV_DOWNLOAD_URL

_LABEL_COL_WIDTH = 168
_THEME_OPTIONS: tuple[tuple[ThemeMode, str], ...] = (
    ("system", "跟随系统"),
    ("light", "浅色"),
    ("dark", "深色"),
)


class SettingsPage(QWidget):
    """Grouped settings page with aligned labels, theme cards, and save feedback."""

    theme_change_requested = Signal(str)
    language_change_requested = Signal(str)
    restart_required_changed = Signal(bool)
    health_refresh_requested = Signal()

    def __init__(
        self,
        config_store: ConfigStore,
        scheduler: TaskScheduler,
        video_runner: VideoBatchRunner,
        parent: QWidget | None = None,
        *,
        health_service: EnvironmentHealthService | None = None,
    ) -> None:
        super().__init__(parent)
        self._config_store = config_store
        self._scheduler = scheduler
        self._video_runner = video_runner
        self._health_service = health_service
        self._available_gpus: tuple[str, ...] = ()
        self._gpu_probed = False
        self._last_report: EnvironmentHealthReport | None = None
        self._bindings: list[SettingBinding] = []
        self._tr_labels: list[tuple[QLabel, str]] = []
        self._browse_buttons: list[QPushButton] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        # Transient save confirmation row
        status_row = QHBoxLayout()
        status_row.addStretch(1)
        self.saved_badge = QLabel(self.tr("已保存"), self)
        self.saved_badge.setProperty("role", "statusChip")
        self.saved_badge.setProperty("status", "ok")
        self.saved_badge.setVisible(False)
        status_row.addWidget(self.saved_badge)
        outer.addLayout(status_row)

        self._saved_timer = QTimer(self)
        self._saved_timer.setSingleShot(True)
        self._saved_timer.timeout.connect(lambda: self.saved_badge.setVisible(False))

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget(scroll)
        content.setObjectName("ScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(12)

        # ---- Appearance & Language ----
        self._appearance_box = QGroupBox(self.tr("外观与语言"), content)
        app_form = QFormLayout(self._appearance_box)
        app_form.setHorizontalSpacing(16)
        app_form.setVerticalSpacing(12)

        theme_row = QHBoxLayout()
        theme_row.setSpacing(8)
        self._theme_group = QButtonGroup(self)
        self._theme_group.setExclusive(True)
        self._theme_buttons: dict[ThemeMode, QPushButton] = {}
        current_theme = config_store.get_settings().theme
        for mode, label_key in _THEME_OPTIONS:
            btn = QPushButton(self.tr(label_key), self._appearance_box)
            btn.setCheckable(True)
            btn.setProperty("role", "themeCard")
            btn.setChecked(mode == current_theme)
            btn.clicked.connect(lambda _checked=False, m=mode: self._on_theme_card_clicked(m))
            self._theme_group.addButton(btn)
            self._theme_buttons[mode] = btn
            theme_row.addWidget(btn)
        theme_row.addStretch(1)
        self._add_aligned_row(app_form, "主题", theme_row)

        self.language_combo = QComboBox(self._appearance_box)
        for code, label in LANGUAGE_OPTIONS:
            display = self.tr("跟随系统") if code == "auto" else label
            self.language_combo.addItem(display, code)
        self._bindings.append(
            SettingBinding(
                config_store,
                "language",
                on_changed=self._wrap_saved(
                    lambda val: self.language_change_requested.emit(str(val))
                ),
            ).bind_combobox(self.language_combo)
        )
        self._add_aligned_row(app_form, "语言", self.language_combo)

        self.close_behavior_combo = QComboBox(self._appearance_box)
        self.close_behavior_combo.addItem(self.tr("每次询问"), "ask")
        self.close_behavior_combo.addItem(self.tr("最小化到托盘"), "minimize")
        self.close_behavior_combo.addItem(self.tr("直接退出"), "exit")
        self._bindings.append(
            SettingBinding(
                config_store,
                "close_behavior",
                on_changed=self._wrap_saved(None),
            ).bind_combobox(self.close_behavior_combo)
        )
        self._close_behavior_label = self._add_aligned_row(
            app_form, "关闭主窗口时", self.close_behavior_combo
        )
        layout.addWidget(self._appearance_box)

        # ---- Compute Device (Restart Required) ----
        self._device_box = QGroupBox(self.tr("计算设备（修改后重启生效）"), content)
        dev_form = QFormLayout(self._device_box)
        dev_form.setHorizontalSpacing(16)
        dev_form.setVerticalSpacing(12)

        self.gpu_id_combo = QComboBox(self._device_box)
        initial_gpus = health_service.available_gpus if health_service is not None else ()
        initial_probed = bool(initial_gpus) or (
            health_service is not None and health_service.last_report is not None
        )
        self.refresh_gpu_devices(initial_gpus, probed=initial_probed)
        self._bindings.append(
            SettingBinding(
                config_store,
                "gpu_id",
                on_changed=self._wrap_saved(self._on_device_setting_changed),
            ).bind_combobox(self.gpu_id_combo)
        )
        self._gpu_device_label = self._add_aligned_row(
            dev_form, "GPU 设备", self.gpu_id_combo
        )

        self.cpu_num_spin = QSpinBox(self._device_box)
        self.cpu_num_spin.setRange(0, 128)
        self.cpu_num_spin.setSpecialValueText(self.tr("自动"))
        self._bindings.append(
            SettingBinding(
                config_store,
                "cpu_num",
                on_changed=self._wrap_saved(self._on_device_setting_changed),
            ).bind_spinbox(self.cpu_num_spin)
        )
        self._add_aligned_row(dev_form, "CPU 线程数", self.cpu_num_spin)

        self.device_restart_badge = QLabel(self.tr("需重启生效"), self._device_box)
        self.device_restart_badge.setProperty("role", "badge")
        self.device_restart_badge.setVisible(config_store.restart_required)
        self._add_aligned_row(dev_form, "", self.device_restart_badge)
        layout.addWidget(self._device_box)

        # ---- Concurrency & Engine Parameters ----
        self._engine_box = QGroupBox(self.tr("并发与引擎参数"), content)
        eng_form = QFormLayout(self._engine_box)
        eng_form.setHorizontalSpacing(16)
        eng_form.setVerticalSpacing(12)

        self.concurrency_spin = QSpinBox(self._engine_box)
        self.concurrency_spin.setRange(1, 8)
        self._bindings.append(
            SettingBinding(
                config_store, "image_concurrency", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.concurrency_spin)
        )
        self._add_aligned_row(eng_form, "单任务图片并发", self.concurrency_spin)

        self.webp_quality_spin = QSpinBox(self._engine_box)
        self.webp_quality_spin.setRange(1, 100)
        self._bindings.append(
            SettingBinding(
                config_store, "webp_quality", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.webp_quality_spin)
        )
        self._add_aligned_row(eng_form, "默认 WebP 质量", self.webp_quality_spin)

        self.avif_quality_spin = QSpinBox(self._engine_box)
        self.avif_quality_spin.setRange(1, 100)
        self._bindings.append(
            SettingBinding(
                config_store, "avif_quality", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.avif_quality_spin)
        )
        self._add_aligned_row(eng_form, "默认 AVIF 质量", self.avif_quality_spin)

        self.avif_speed_spin = QSpinBox(self._engine_box)
        self.avif_speed_spin.setRange(0, 10)
        self._bindings.append(
            SettingBinding(
                config_store, "avif_speed", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.avif_speed_spin)
        )
        self._add_aligned_row(eng_form, "默认 AVIF 编码速度", self.avif_speed_spin)

        self.jpeg_quality_spin = QSpinBox(self._engine_box)
        self.jpeg_quality_spin.setRange(1, 100)
        self._bindings.append(
            SettingBinding(
                config_store, "jpeg_quality", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.jpeg_quality_spin)
        )
        self._add_aligned_row(eng_form, "默认 JPEG 质量", self.jpeg_quality_spin)

        self.jxl_quality_spin = QSpinBox(self._engine_box)
        self.jxl_quality_spin.setRange(1, 100)
        self._bindings.append(
            SettingBinding(
                config_store, "jxl_quality", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.jxl_quality_spin)
        )
        self._add_aligned_row(eng_form, "默认 JXL 质量", self.jxl_quality_spin)

        self.gif_quality_spin = QSpinBox(self._engine_box)
        self.gif_quality_spin.setRange(1, 100)
        self._bindings.append(
            SettingBinding(
                config_store, "gif_quality", on_changed=self._wrap_saved(None)
            ).bind_spinbox(self.gif_quality_spin)
        )
        self._add_aligned_row(eng_form, "默认 GIF 质量", self.gif_quality_spin)

        self.auto_transform_check = QCheckBox(
            self.tr("解码时按 EXIF 自动旋转"), self._engine_box
        )
        self._bindings.append(
            SettingBinding(
                config_store, "auto_transform", on_changed=self._wrap_saved(None)
            ).bind_checkbox(self.auto_transform_check)
        )
        self._add_aligned_row(eng_form, "方向修正", self.auto_transform_check)

        self.syncgap_spin = QSpinBox(self._engine_box)
        self.syncgap_spin.setRange(1, 3)
        self._bindings.append(
            SettingBinding(
                config_store,
                "realcugan_syncgap",
                on_changed=self._wrap_saved(self._on_syncgap_changed),
            ).bind_spinbox(self.syncgap_spin)
        )
        self._add_aligned_row(eng_form, "Real-CUGAN syncgap", self.syncgap_spin, translate=False)
        layout.addWidget(self._engine_box)

        # ---- Paths ----
        self._paths_box = QGroupBox(self.tr("外部路径与临时目录"), content)
        paths_outer = QVBoxLayout(self._paths_box)
        paths_outer.setSpacing(12)
        paths_form = QFormLayout()
        paths_form.setHorizontalSpacing(16)
        paths_form.setVerticalSpacing(12)

        self.models_dir_edit = QLineEdit(self._paths_box)
        self._bindings.append(
            SettingBinding(
                config_store,
                "models_dir",
                on_changed=self._wrap_saved(self._on_models_dir_changed),
            ).bind_line_edit(self.models_dir_edit)
        )
        self._add_aligned_row(
            paths_form,
            "模型目录 (models_dir)",
            self._with_dir_browse(self.models_dir_edit, self._on_models_dir_picked),
        )

        self.ffmpeg_dir_edit = QLineEdit(self._paths_box)
        self._bindings.append(
            SettingBinding(
                config_store,
                "ffmpeg_dir",
                on_changed=self._wrap_saved(lambda _v: self.health_refresh_requested.emit()),
            ).bind_line_edit(self.ffmpeg_dir_edit)
        )
        ffmpeg_row = self._with_dir_browse(
            self.ffmpeg_dir_edit,
            lambda _p: self.health_refresh_requested.emit(),
        )
        self.ffmpeg_download_btn = self._create_download_button(FFMPEG_DOWNLOAD_URL)
        ffmpeg_row.addWidget(self.ffmpeg_download_btn)
        self._add_aligned_row(
            paths_form,
            "FFmpeg 目录",
            ffmpeg_row,
        )
        self.ffmpeg_status_label = QLabel("", self._paths_box)
        self.ffmpeg_status_label.setProperty("role", "secondary")
        self.ffmpeg_status_label.setWordWrap(True)
        self.ffmpeg_status_label.setVisible(False)
        paths_form.addRow("", self.ffmpeg_status_label)

        self.libmpv_path_edit = QLineEdit(self._paths_box)
        self.libmpv_path_edit.setPlaceholderText(
            self.tr("可选：留空自动探测，配置后开启单视频 4K120 硬件播放")
        )
        self._bindings.append(
            SettingBinding(
                config_store,
                "libmpv_path",
                on_changed=self._wrap_saved(lambda _v: self.health_refresh_requested.emit()),
            ).bind_line_edit(self.libmpv_path_edit)
        )
        libmpv_row = self._with_file_browse(
            self.libmpv_path_edit,
            self._libmpv_file_filter(),
            lambda _p: self.health_refresh_requested.emit(),
        )
        self.libmpv_download_btn = self._create_download_button(LIBMPV_DOWNLOAD_URL)
        libmpv_row.addWidget(self.libmpv_download_btn)
        self._libmpv_label = self._add_aligned_row(
            paths_form,
            "libmpv 库路径（可选）",
            libmpv_row,
        )
        self.libmpv_status_label = QLabel("", self._paths_box)
        self.libmpv_status_label.setProperty("role", "secondary")
        self.libmpv_status_label.setWordWrap(True)
        self.libmpv_status_label.setVisible(False)
        paths_form.addRow("", self.libmpv_status_label)

        self.video_work_dir_edit = QLineEdit(self._paths_box)
        self._bindings.append(
            SettingBinding(
                config_store, "video_work_dir", on_changed=self._wrap_saved(None)
            ).bind_line_edit(self.video_work_dir_edit)
        )
        self._add_aligned_row(
            paths_form,
            "视频临时目录",
            self._with_dir_browse(self.video_work_dir_edit, lambda _p: None),
        )
        paths_outer.addLayout(paths_form)

        cleanup_row = QHBoxLayout()
        cleanup_row.addStretch(1)
        self.clean_orphans_btn = QPushButton(self.tr("清理残留视频临时目录"), self._paths_box)
        self.clean_orphans_btn.setProperty("role", "danger")
        self.clean_orphans_btn.clicked.connect(self._on_clean_orphans)
        cleanup_row.addWidget(self.clean_orphans_btn)
        paths_outer.addLayout(cleanup_row)
        layout.addWidget(self._paths_box)

        # ---- Proxy & Updates ----
        self._net_box = QGroupBox(self.tr("网络代理与更新"), content)
        net_form = QFormLayout(self._net_box)
        net_form.setHorizontalSpacing(16)
        net_form.setVerticalSpacing(12)
        self.proxy_mode_combo = QComboBox(self._net_box)
        self.proxy_mode_combo.addItem(self.tr("跟随系统"), "system")
        self.proxy_mode_combo.addItem("HTTP / HTTPS", "http")
        self.proxy_mode_combo.addItem("SOCKS5", "socks5")
        self.proxy_mode_combo.addItem(self.tr("禁用代理"), "none")
        self._bindings.append(
            SettingBinding(
                config_store, "proxy_mode", on_changed=self._wrap_saved(None)
            ).bind_combobox(self.proxy_mode_combo)
        )
        self._add_aligned_row(net_form, "代理模式", self.proxy_mode_combo)

        self.proxy_url_edit = QLineEdit(self._net_box)
        self.proxy_url_edit.setPlaceholderText("http://127.0.0.1:7890")
        self._bindings.append(
            SettingBinding(
                config_store, "proxy_url", on_changed=self._wrap_saved(None)
            ).bind_line_edit(self.proxy_url_edit)
        )
        self._add_aligned_row(net_form, "代理地址", self.proxy_url_edit)

        self.check_update_check = QCheckBox(
            self.tr("启动时自动检查正式版更新"), self._net_box
        )
        self._bindings.append(
            SettingBinding(
                config_store, "check_update_on_startup", on_changed=self._wrap_saved(None)
            ).bind_checkbox(self.check_update_check)
        )
        self._add_aligned_row(net_form, "更新检查", self.check_update_check)
        layout.addWidget(self._net_box)

        layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _add_aligned_row(
        self,
        form: QFormLayout,
        label_text: str,
        field: QWidget | QHBoxLayout,
        *,
        translate: bool = True,
    ) -> QLabel:
        shown = self.tr(label_text) if (translate and label_text) else label_text
        lbl = QLabel(shown, self)
        lbl.setMinimumWidth(_LABEL_COL_WIDTH)
        lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.addRow(lbl, field)
        if translate and label_text:
            self._tr_labels.append((lbl, label_text))
        return lbl

    def refresh_gpu_devices(
        self,
        gpus: Sequence[str],
        *,
        probed: bool = True,
    ) -> None:
        """Populate the GPU selector from ``sr_vulkan.getGpuInfo()`` device names."""
        self._available_gpus = tuple(str(name) for name in gpus)
        self._gpu_probed = probed
        configured = self._config_store.get_settings().gpu_id

        blocker = QSignalBlocker(self.gpu_id_combo)
        self.gpu_id_combo.clear()
        for idx, name in enumerate(self._available_gpus):
            clean = name.strip()
            label = f"{idx}: {clean}" if clean else f"GPU {idx}"
            self.gpu_id_combo.addItem(label, idx)
        self.gpu_id_combo.addItem(self.tr("CPU (-1)"), -1)

        if self.gpu_id_combo.findData(configured) < 0:
            if not self._gpu_probed:
                fallback = self.tr("GPU {0}（检测中）").format(configured)
            else:
                fallback = self.tr("GPU {0}（未检测到）").format(configured)
            self.gpu_id_combo.insertItem(0, fallback, configured)

        target_idx = self.gpu_id_combo.findData(configured)
        if target_idx >= 0:
            self.gpu_id_combo.setCurrentIndex(target_idx)
        del blocker

    def _wrap_saved(self, callback: Callable[[Any], None] | None) -> Callable[[Any], None]:
        def _handler(val: Any) -> None:
            self._flash_saved()
            if callback is not None:
                callback(val)

        return _handler

    def _flash_saved(self) -> None:
        self.saved_badge.setVisible(True)
        self._saved_timer.start(2200)

    def _on_theme_card_clicked(self, mode: ThemeMode) -> None:
        self._config_store.update_settings(theme=mode)
        self._flash_saved()
        self.theme_change_requested.emit(mode)

    def _on_device_setting_changed(self, _value: object) -> None:
        req = self._config_store.restart_required
        self.device_restart_badge.setVisible(req)
        self.restart_required_changed.emit(req)

    def _with_dir_browse(
        self,
        edit: QLineEdit,
        after_pick: object,
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        btn = QPushButton(self.tr("浏览..."), self)
        self._browse_buttons.append(btn)

        def _browse() -> None:
            selected = QFileDialog.getExistingDirectory(self, self.tr("选择目录"))
            if selected:
                edit.setText(selected)
                edit.editingFinished.emit()
                if callable(after_pick):
                    after_pick(selected)

        btn.clicked.connect(_browse)
        row.addWidget(edit, 1)
        row.addWidget(btn)
        return row

    @staticmethod
    def _libmpv_file_filter() -> str:
        if sys.platform == "win32":
            return "libmpv (*.dll);;All Files (*.*)"
        if sys.platform == "darwin":
            return "libmpv (*.dylib);;All Files (*)"
        return "libmpv (libmpv*.so*);;All Files (*)"

    def _with_file_browse(
        self,
        edit: QLineEdit,
        file_filter: str,
        after_pick: object,
    ) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        btn = QPushButton(self.tr("浏览..."), self)
        self._browse_buttons.append(btn)

        def _browse() -> None:
            selected, _ = QFileDialog.getOpenFileName(self, self.tr("选择库文件"), "", file_filter)
            if selected:
                edit.setText(selected)
                edit.editingFinished.emit()
                if callable(after_pick):
                    after_pick(selected)

        btn.clicked.connect(_browse)
        row.addWidget(edit, 1)
        row.addWidget(btn)
        return row

    def _create_download_button(self, url: str) -> QPushButton:
        btn = QPushButton(self.tr("前往下载"), self)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(url)
        btn.clicked.connect(
            lambda _checked=False, target_url=url: self._open_external_url(target_url)
        )
        return btn

    @staticmethod
    def _open_external_url(url: str) -> None:
        QDesktopServices.openUrl(QUrl(url))

    @staticmethod
    def _apply_dep_status_label(
        label: QLabel,
        dep: DependencyCheckResult | None,
        *,
        ready_prefix: str = "",
    ) -> None:
        if dep is None:
            label.setVisible(False)
            return
        summary = format_dependency_summary(dep)
        if dep.status == HealthStatus.OK and ready_prefix:
            text = f"{ready_prefix} · {summary}"
        else:
            text = summary
        label.setText(text)
        status_prop = (
            "ok"
            if dep.status == HealthStatus.OK
            else (
                "warn"
                if dep.status == HealthStatus.WARN
                else ("error" if dep.status == HealthStatus.MISSING else "")
            )
        )
        label.setProperty("status", status_prop)
        label.style().unpolish(label)
        label.style().polish(label)
        label.setVisible(True)

    def refresh_from_store(self) -> None:
        """Refresh all bound widgets from the current ``ConfigStore`` snapshot."""
        settings = self._config_store.get_settings()
        for binding in self._bindings:
            binding.refresh(settings)

    def apply_health_report(self, report: EnvironmentHealthReport) -> None:
        """Update inline FFmpeg and optional ``libmpv`` diagnostic statuses in Settings."""
        self._last_report = report
        self._apply_dep_status_label(
            self.ffmpeg_status_label,
            report.ffmpeg,
            ready_prefix=self.tr("已就绪"),
        )
        self._apply_dep_status_label(self.libmpv_status_label, report.libmpv)

    def retranslate_ui(self) -> None:
        """Refresh all translated labels, controls, and options after language change."""
        self._appearance_box.setTitle(self.tr("外观与语言"))
        self._device_box.setTitle(self.tr("计算设备（修改后重启生效）"))
        self._engine_box.setTitle(self.tr("并发与引擎参数"))
        self._paths_box.setTitle(self.tr("外部路径与临时目录"))
        self._net_box.setTitle(self.tr("网络代理与更新"))
        for lbl, key in self._tr_labels:
            lbl.setText(self.tr(key))
        for btn in self._browse_buttons:
            btn.setText(self.tr("浏览..."))
        for code, label_key in (
            ("ask", "每次询问"),
            ("minimize", "最小化到托盘"),
            ("exit", "直接退出"),
        ):
            idx = self.close_behavior_combo.findData(code)
            if idx >= 0:
                self.close_behavior_combo.setItemText(idx, self.tr(label_key))
        self.cpu_num_spin.setSpecialValueText(self.tr("自动"))
        self.device_restart_badge.setText(self.tr("需重启生效"))
        self.auto_transform_check.setText(self.tr("解码时按 EXIF 自动旋转"))
        self.libmpv_path_edit.setPlaceholderText(
            self.tr("可选：留空自动探测，配置后开启单视频 4K120 硬件播放")
        )
        self.ffmpeg_download_btn.setText(self.tr("前往下载"))
        self.libmpv_download_btn.setText(self.tr("前往下载"))
        self.clean_orphans_btn.setText(self.tr("清理残留视频临时目录"))
        for code, label_key in (("system", "跟随系统"), ("none", "禁用代理")):
            p_idx = self.proxy_mode_combo.findData(code)
            if p_idx >= 0:
                self.proxy_mode_combo.setItemText(p_idx, self.tr(label_key))
        self.check_update_check.setText(self.tr("启动时自动检查正式版更新"))
        self.saved_badge.setText(self.tr("已保存"))
        auto_idx = self.language_combo.findData("auto")
        if auto_idx >= 0:
            self.language_combo.setItemText(auto_idx, self.tr("跟随系统"))
        for mode, label_key in _THEME_OPTIONS:
            self._theme_buttons[mode].setText(self.tr(label_key))
        self.refresh_gpu_devices(self._available_gpus, probed=self._gpu_probed)
        if self._last_report is not None:
            self.apply_health_report(self._last_report)

    def set_busy(self, busy: bool) -> None:
        """Disable live engine-refresh fields while a task holds the engine lease."""
        self.models_dir_edit.setEnabled(not busy)
        self.syncgap_spin.setEnabled(not busy)
        tip = self.tr("请先暂停当前任务") if busy else ""
        self.models_dir_edit.setToolTip(tip)
        self.syncgap_spin.setToolTip(tip)

    def _on_models_dir_picked(self, path: str) -> None:
        self._on_models_dir_changed(path)

    def _on_models_dir_changed(self, path: object) -> None:
        try:
            self._scheduler.apply_models_dir(str(path))
        except EngineBusyError:
            QMessageBox.warning(self, self.tr("引擎忙"), self.tr("请先暂停当前任务"))
        except Exception:
            pass
        self.health_refresh_requested.emit()

    def _on_syncgap_changed(self, value: object) -> None:
        try:
            self._scheduler.apply_realcugan_syncgap(int(str(value)))
        except EngineBusyError:
            QMessageBox.warning(self, self.tr("引擎忙"), self.tr("请先暂停当前任务"))
        except Exception:
            pass

    def _on_clean_orphans(self) -> None:
        removed = self._video_runner.cleanup_orphan_work_dirs()
        QMessageBox.information(
            self,
            self.tr("清理完成"),
            self.tr("已清理 {0} 个孤儿视频临时目录").format(len(removed)),
        )
