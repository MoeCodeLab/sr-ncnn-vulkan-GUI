"""Native ``QMainWindow`` shell uniting navigation rail, banners, and 6 stacked pages."""

from __future__ import annotations

from PySide6.QtCore import QEvent
from PySide6.QtGui import QCloseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.compare_service import CompareService
from sr_gui.core.config_store import ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.model_downloader import ModelDownloadService
from sr_gui.core.scheduler import TaskScheduler
from sr_gui.core.update_checker import UpdateChecker
from sr_gui.core.video_runner import VideoBatchRunner
from sr_gui.domain.jobs import ImageTaskItem, VideoTask
from sr_gui.domain.models import EnvironmentHealthReport
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.paths import AppPaths
from sr_gui.ui.components.health_banner import HealthBannerWidget
from sr_gui.ui.components.health_i18n import format_dependency_summary
from sr_gui.ui.pages.about_page import AboutPage
from sr_gui.ui.pages.compare_page import ComparePage
from sr_gui.ui.pages.image_sr_page import ImageSrPage
from sr_gui.ui.pages.models_page import ModelsPage
from sr_gui.ui.pages.settings_page import SettingsPage
from sr_gui.ui.pages.video_sr_page import VideoSrPage
from sr_gui.ui.shell.i18n_manager import I18nManager
from sr_gui.ui.shell.nav_rail import PAGE_KEYS, NavRail
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.ui.shell.theme_manager import ThemeManager
from sr_gui.version import APP_NAME

PAGE_IMAGE = 0
PAGE_VIDEO = 1
PAGE_COMPARE = 2
PAGE_MODELS = 3
PAGE_SETTINGS = 4
PAGE_ABOUT = 5


class MainWindow(QMainWindow):
    """Primary native desktop window with 6-page navigation and health/restart banners."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        config_store: ConfigStore,
        repository: JobRepository,
        model_catalog: ModelCatalogService,
        health_service: EnvironmentHealthService,
        scheduler: TaskScheduler,
        image_runner: ImageBatchRunner,
        video_runner: VideoBatchRunner,
        compare_service: CompareService,
        update_checker: UpdateChecker | None,
        bridge: QtEventBridge,
        theme_manager: ThemeManager,
        i18n_manager: I18nManager,
        model_downloader: ModelDownloadService | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._bridge = bridge
        self._theme_manager = theme_manager
        self._i18n_manager = i18n_manager
        self._health_service = health_service
        self._last_report: EnvironmentHealthReport | None = None

        self.setWindowTitle(APP_NAME)
        self.resize(1240, 800)
        self.setMinimumSize(960, 640)

        central = QWidget(self)
        central.setObjectName("CentralRoot")
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.nav_rail = NavRail(central)
        self.nav_rail.page_selected.connect(self.switch_page)
        root_layout.addWidget(self.nav_rail)

        right_pane = QWidget(central)
        right_pane.setObjectName("RightPane")
        right_layout = QVBoxLayout(right_pane)
        right_layout.setContentsMargins(16, 12, 16, 10)
        right_layout.setSpacing(10)

        # Compact page header bar
        self.page_header_bar = QFrame(right_pane)
        self.page_header_bar.setObjectName("PageHeaderBar")
        header_layout = QHBoxLayout(self.page_header_bar)
        header_layout.setContentsMargins(2, 0, 2, 6)
        self.page_title_label = QLabel(self.nav_rail.tr(PAGE_KEYS[0]), self.page_header_bar)
        self.page_title_label.setProperty("role", "pageTitle")
        header_layout.addWidget(self.page_title_label)
        header_layout.addStretch(1)
        right_layout.addWidget(self.page_header_bar)

        # Persistent restart-required banner (shown when gpu_id/cpu_num changes)
        self.restart_banner = QFrame(right_pane)
        self.restart_banner.setObjectName("RestartBanner")
        rb_layout = QHBoxLayout(self.restart_banner)
        rb_layout.setContentsMargins(12, 6, 12, 6)
        self.restart_label = QLabel(self.tr("计算设备已更改，重启应用后生效"), self.restart_banner)
        rb_layout.addWidget(self.restart_label)
        self.restart_banner.setVisible(config_store.restart_required)
        right_layout.addWidget(self.restart_banner)

        # Context-aware environment health banner (work pages + issues only)
        self.health_banner = HealthBannerWidget(right_pane)
        self.health_banner.open_models_requested.connect(lambda: self.switch_page(PAGE_MODELS))
        self.health_banner.open_settings_requested.connect(lambda: self.switch_page(PAGE_SETTINGS))
        right_layout.addWidget(self.health_banner)

        # 6 stacked pages
        self.stack = QStackedWidget(right_pane)
        self.image_page = ImageSrPage(repository, model_catalog, scheduler, image_runner, self)
        self.video_page = VideoSrPage(
            repository, model_catalog, health_service, scheduler, video_runner, self
        )
        self.compare_page = ComparePage(compare_service, model_catalog, self)
        self.models_page = ModelsPage(
            model_catalog,
            config_store,
            model_downloader=model_downloader,
            bridge=bridge,
            parent=self,
        )
        self.settings_page = SettingsPage(
            config_store,
            scheduler,
            video_runner,
            self,
            health_service=health_service,
        )
        self.about_page = AboutPage(paths, update_checker, bridge, self)

        for page in (
            self.image_page,
            self.video_page,
            self.compare_page,
            self.models_page,
            self.settings_page,
            self.about_page,
        ):
            self.stack.addWidget(page)
        right_layout.addWidget(self.stack, 1)
        root_layout.addWidget(right_pane, 1)
        self.setCentralWidget(central)

        # Bottom status bar with aligned horizontal padding
        status_bar = QStatusBar(self)
        status_bar.setContentsMargins(14, 2, 14, 2)
        status_bar.setSizeGripEnabled(False)
        self.backend_status_label = QLabel(self.tr("后端: 初始化中"), self)
        self.ready_status_label = QLabel("", self)
        self.ready_status_label.setProperty("status", "ok")
        self.ready_status_label.setVisible(False)
        self.queue_status_label = QLabel(self.tr("队列: 空闲"), self)
        status_bar.addWidget(self.backend_status_label)
        status_bar.addWidget(self.ready_status_label)
        status_bar.addPermanentWidget(self.queue_status_label)
        self.setStatusBar(status_bar)

        # Cross-page signals
        self.image_page.compare_requested.connect(self._on_compare_requested)
        self.image_page.open_settings_requested.connect(lambda: self.switch_page(PAGE_SETTINGS))
        self.image_page.open_models_requested.connect(lambda: self.switch_page(PAGE_MODELS))
        self.video_page.open_settings_requested.connect(lambda: self.switch_page(PAGE_SETTINGS))
        self.video_page.open_models_requested.connect(lambda: self.switch_page(PAGE_MODELS))
        self.video_page.preview_video_requested.connect(self._on_video_preview_requested)
        self.video_page.compare_video_task_requested.connect(self._on_video_compare_requested)
        self.compare_page.open_models_requested.connect(lambda: self.switch_page(PAGE_MODELS))
        self.models_page.catalog_changed.connect(self._on_catalog_changed)
        self.models_page.open_settings_requested.connect(lambda: self.switch_page(PAGE_SETTINGS))
        self.models_page.health_refresh_requested.connect(
            lambda: self._health_service.check_async(self._bridge.emit_health_report_ready)
        )
        self.settings_page.theme_change_requested.connect(self._on_theme_requested)
        self.settings_page.language_change_requested.connect(self._on_language_requested)
        self.settings_page.restart_required_changed.connect(self.set_restart_banner_visible)
        self.settings_page.health_refresh_requested.connect(
            lambda: self._health_service.check_async(self._bridge.emit_health_report_ready)
        )

        # QtEventBridge signals
        self._bridge.image_task_updated.connect(self.image_page.on_task_updated)
        self._bridge.image_item_updated.connect(self.image_page.on_item_updated)
        self._bridge.video_task_updated.connect(self.video_page.on_task_updated)
        self._bridge.video_progress_updated.connect(self.video_page.on_progress_updated)
        self._bridge.health_report_ready.connect(self.apply_health_report)

        self._theme_manager.theme_changed.connect(self._on_theme_applied)
        self._on_theme_applied(self._theme_manager.effective_theme)

    def switch_page(self, index: int) -> None:
        """Switch the active stacked page directly by index."""
        if 0 <= index < self.stack.count():
            if self.stack.currentIndex() == PAGE_COMPARE and index != PAGE_COMPARE:
                self.compare_page.pause_playback()
            self.stack.setCurrentIndex(index)
            self.nav_rail.set_current_index(index)
            self.health_banner.set_active_page(index)
            if 0 <= index < len(PAGE_KEYS):
                self.page_title_label.setText(self.nav_rail.tr(PAGE_KEYS[index]))
            if index == PAGE_MODELS:
                self.models_page.on_page_activated()

    def set_restart_banner_visible(self, visible: bool) -> None:
        """Show or hide the persistent restart-required banner."""
        self.restart_banner.setVisible(bool(visible))

    def apply_health_report(self, report: EnvironmentHealthReport) -> None:
        """Propagate an ``EnvironmentHealthReport`` to banners, pages, and status bar."""
        self._last_report = report
        self.health_banner.apply_report(report)
        self.image_page.apply_health_report(report)
        self.video_page.apply_health_report(report)
        self.settings_page.apply_health_report(report)
        self.settings_page.refresh_gpu_devices(self._health_service.available_gpus, probed=True)
        device_text = format_dependency_summary(report.device)
        self.backend_status_label.setText(f"{self.tr('后端')}: {device_text}")
        all_ready = report.image_sr_ready and report.video_sr_ready
        self.ready_status_label.setText(f"● {self.tr('环境就绪')}" if all_ready else "")
        self.ready_status_label.setVisible(all_ready)
        self._on_catalog_changed()

    def _on_catalog_changed(self) -> None:
        self.image_page.refresh_models()
        self.video_page.refresh_models()
        self.compare_page.refresh_models()

    def _on_compare_requested(self, item: ImageTaskItem, model_name: str) -> None:
        self.compare_page.open_batch_item(item, model_name=model_name)
        self.switch_page(PAGE_COMPARE)

    def _on_video_preview_requested(self, path: str, title: str) -> None:
        self.compare_page.open_single_video(path, title=title)
        self.switch_page(PAGE_COMPARE)

    def _on_video_compare_requested(self, task: VideoTask, model_name: str) -> None:
        self.compare_page.open_video_task(task, model_name=model_name)
        self.switch_page(PAGE_COMPARE)

    def shutdown_media(self) -> None:
        """Idempotently stop and destroy active video playback/libmpv resources."""
        self.compare_page.shutdown()

    def _on_theme_requested(self, mode: str) -> None:
        self._theme_manager.apply_theme(mode)  # type: ignore[arg-type]

    def _on_theme_applied(self, effective_theme: str) -> None:
        self.nav_rail.refresh_icons(effective_theme)
        self.image_page.set_theme(effective_theme)
        self.video_page.set_theme(effective_theme)
        self.compare_page.set_theme(effective_theme)
        self.models_page.set_theme(effective_theme)
        self.about_page.set_theme(effective_theme)

    def _on_language_requested(self, lang: str) -> None:
        self._i18n_manager.apply_language(lang)  # type: ignore[arg-type]

    def retranslate_ui(self) -> None:
        """Refresh top-level translated text after ``LanguageChange``."""
        self.nav_rail.retranslate_ui()
        current_idx = self.stack.currentIndex()
        if 0 <= current_idx < len(PAGE_KEYS):
            self.page_title_label.setText(self.nav_rail.tr(PAGE_KEYS[current_idx]))
        self.health_banner.retranslate_ui()
        self.image_page.retranslate_ui()
        self.video_page.retranslate_ui()
        self.video_page.task_model.schedule_translation_refresh()
        self.compare_page.retranslate_ui()
        self.models_page.retranslate_ui()
        self.settings_page.retranslate_ui()
        self.restart_label.setText(self.tr("计算设备已更改，重启应用后生效"))
        if self._last_report is not None:
            self.apply_health_report(self._last_report)
        else:
            self.backend_status_label.setText(self.tr("后端: 初始化中"))
        self.queue_status_label.setText(self.tr("队列: 空闲"))

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        """Collapse the left nav rail on narrow viewports to preserve content space."""
        super().resizeEvent(event)
        self.nav_rail.set_collapsed(event.size().width() < 1060)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802
        """Respond to Qt ``LanguageChange`` and window minimize events."""
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate_ui()
        elif event.type() == QEvent.Type.WindowStateChange and self.isMinimized():
            self.compare_page.pause_playback()
        super().changeEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Tear down embedded libmpv/audio handles while native window handles remain valid."""
        self.shutdown_media()
        super().closeEvent(event)
