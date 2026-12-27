"""Native ``QMainWindow`` shell uniting navigation rail, banners, and 7 stacked pages."""

from __future__ import annotations

from PySide6.QtCore import QEvent
from PySide6.QtGui import QAction, QCloseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.compare_service import CompareService
from sr_gui.core.config_store import CloseBehavior, ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.model_downloader import ModelDownloadService
from sr_gui.core.scheduler import SchedulerStatus, TaskScheduler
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
from sr_gui.ui.pages.video_player_page import VideoPlayerPage
from sr_gui.ui.pages.video_sr_page import VideoSrPage
from sr_gui.ui.shell.i18n_manager import I18nManager
from sr_gui.ui.shell.icons import build_app_icon
from sr_gui.ui.shell.nav_rail import PAGE_KEYS, NavRail
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE, ThemeManager
from sr_gui.version import APP_DISPLAY_NAME

PAGE_IMAGE = 0
PAGE_VIDEO = 1
PAGE_COMPARE = 2
PAGE_VIDEO_PLAYER = 3
PAGE_MODELS = 4
PAGE_SETTINGS = 5
PAGE_ABOUT = 6


class MainWindow(QMainWindow):
    """Primary native desktop window with 7-page navigation and health/restart banners."""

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
        self._config_store = config_store
        self._scheduler = scheduler
        self._bridge = bridge
        self._theme_manager = theme_manager
        self._i18n_manager = i18n_manager
        self._health_service = health_service
        self._last_report: EnvironmentHealthReport | None = None
        self._force_quit = False
        self._tray_icon: QSystemTrayIcon | None = None
        self._tray_menu: QMenu | None = None
        self._tray_show_action: QAction | None = None
        self._tray_quit_action: QAction | None = None

        self.setWindowTitle(APP_DISPLAY_NAME)
        self._app_icon_path = config_store.paths.app_icon_file
        self._refresh_window_and_tray_icon(self._theme_manager.effective_theme)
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

        # 7 stacked pages
        self.stack = QStackedWidget(right_pane)
        self.image_page = ImageSrPage(
            repository,
            model_catalog,
            scheduler,
            image_runner,
            self,
            config_store=config_store,
        )
        self.video_page = VideoSrPage(
            repository, model_catalog, health_service, scheduler, video_runner, self
        )
        self.compare_page = ComparePage(compare_service, model_catalog, self)
        self.video_player_page = VideoPlayerPage(compare_service, self)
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
            self.video_player_page,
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
        self.image_page.jump_to_active_requested.connect(self._on_jump_to_active_task)
        self.image_page.queue_changed.connect(self._refresh_queue_status)
        self.video_page.open_settings_requested.connect(lambda: self.switch_page(PAGE_SETTINGS))
        self.video_page.open_models_requested.connect(lambda: self.switch_page(PAGE_MODELS))
        self.video_page.jump_to_active_requested.connect(self._on_jump_to_active_task)
        self.video_page.queue_changed.connect(self._refresh_queue_status)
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
        self._bridge.image_task_updated.connect(lambda _t: self._refresh_queue_status())
        self._bridge.image_item_updated.connect(self.image_page.on_item_updated)
        self._bridge.video_task_updated.connect(self.video_page.on_task_updated)
        self._bridge.video_task_updated.connect(lambda _t: self._refresh_queue_status())
        self._bridge.video_progress_updated.connect(self.video_page.on_progress_updated)
        self._bridge.scheduler_status_changed.connect(self._on_scheduler_status_changed)
        self._bridge.health_report_ready.connect(self.apply_health_report)

        self._theme_manager.theme_changed.connect(self._on_theme_applied)
        self._i18n_manager.language_changed.connect(lambda _loc: self.retranslate_ui())
        self._on_theme_applied(self._theme_manager.effective_theme)
        self._refresh_queue_status()

    def switch_page(self, index: int) -> None:
        """Switch the active stacked page directly by index."""
        if 0 <= index < self.stack.count():
            current = self.stack.currentIndex()
            if current == PAGE_COMPARE and index != PAGE_COMPARE:
                self.compare_page.pause_playback()
            elif current == PAGE_VIDEO_PLAYER and index != PAGE_VIDEO_PLAYER:
                self.video_player_page.pause_playback()
            self.stack.setCurrentIndex(index)
            self.nav_rail.set_current_index(index)
            self.health_banner.set_active_page(index)
            if 0 <= index < len(PAGE_KEYS):
                self.page_title_label.setText(self.nav_rail.tr(PAGE_KEYS[index]))
            if index == PAGE_IMAGE:
                self.image_page.refresh_from_store()
            elif index == PAGE_MODELS:
                self.models_page.on_page_activated()
            elif index == PAGE_SETTINGS:
                self.settings_page.refresh_from_store()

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

    def _refresh_queue_status(self) -> None:
        self._on_scheduler_status_changed(self._scheduler.status_snapshot())

    def _on_scheduler_status_changed(self, status: SchedulerStatus) -> None:
        self.image_page.apply_scheduler_status(status)
        self.video_page.apply_scheduler_status(status)
        self.compare_page.set_busy(status.busy)
        self.settings_page.set_busy(status.busy)

        if status.active_task_id is not None:
            kind_text = self.tr("图片") if status.active_kind == "image" else self.tr("视频")
            name = status.active_task_name or status.active_task_id
            if status.total_queued > 0:
                text = self.tr("队列: 执行中（{0}：{1}） · {2} 个排队（单任务串行）").format(
                    kind_text, name, status.total_queued
                )
            else:
                text = self.tr("队列: 执行中（{0}：{1}）").format(kind_text, name)
            self.queue_status_label.setText(text)
            self.queue_status_label.setToolTip(
                self.tr(
                    "当前正在执行「{0}」。每次仅同时执行 1 个任务，排队任务将按顺序自动开始。"
                ).format(name)
            )
            return

        if status.busy:
            self.queue_status_label.setText(self.tr("队列: 引擎忙（预览试跑中）"))
            self.queue_status_label.setToolTip(
                self.tr("超分引擎正被预览试跑或模型检测占用，完成后将自动释放。")
            )
            return

        if status.total_queued > 0:
            self.queue_status_label.setText(
                self.tr("队列: {0} 个任务待开始").format(status.total_queued)
            )
            self.queue_status_label.setToolTip(
                self.tr("点击「开始」按顺序串行执行队列中的任务（每次同时执行 1 个任务）。")
            )
            return

        self.queue_status_label.setText(self.tr("队列: 空闲"))
        self.queue_status_label.setToolTip("")

    def _on_jump_to_active_task(self) -> None:
        status = self._scheduler.status_snapshot()
        if status.active_kind == "image":
            self.switch_page(PAGE_IMAGE)
        elif status.active_kind == "video":
            self.switch_page(PAGE_VIDEO)
        elif status.queued_image_count > 0:
            self.switch_page(PAGE_IMAGE)
        elif status.queued_video_count > 0:
            self.switch_page(PAGE_VIDEO)

    def _on_compare_requested(self, item: ImageTaskItem, model_name: str) -> None:
        self.compare_page.open_batch_item(item, model_name=model_name)
        self.switch_page(PAGE_COMPARE)

    def _on_video_preview_requested(self, path: str, title: str) -> None:
        self.video_player_page.open_single_video(path, title=title)
        self.switch_page(PAGE_VIDEO_PLAYER)

    def _on_video_compare_requested(self, task: VideoTask, model_name: str) -> None:
        self.video_player_page.open_video_task(task, model_name=model_name)
        self.switch_page(PAGE_VIDEO_PLAYER)

    def shutdown_media(self) -> None:
        """Idempotently stop and destroy active video playback/libmpv resources."""
        self.compare_page.shutdown()
        self.video_player_page.shutdown()

    def _on_theme_requested(self, mode: str) -> None:
        self._theme_manager.apply_theme(mode)  # type: ignore[arg-type]

    def _refresh_window_and_tray_icon(self, effective_theme: str) -> None:
        palette = DARK_PALETTE if effective_theme == "dark" else LIGHT_PALETTE
        icon = build_app_icon(palette["accent"], icon_path=self._app_icon_path)
        self.setWindowIcon(icon)
        if self._tray_icon is not None:
            self._tray_icon.setIcon(icon)

    def _on_theme_applied(self, effective_theme: str) -> None:
        self.nav_rail.refresh_icons(effective_theme)
        self.image_page.set_theme(effective_theme)
        self.video_page.set_theme(effective_theme)
        self.compare_page.set_theme(effective_theme)
        self.video_player_page.set_theme(effective_theme)
        self.models_page.set_theme(effective_theme)
        self.about_page.set_theme(effective_theme)
        self._refresh_window_and_tray_icon(effective_theme)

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
        self.video_player_page.retranslate_ui()
        self.models_page.retranslate_ui()
        self.settings_page.retranslate_ui()
        self.about_page.retranslate_ui()
        self.restart_label.setText(self.tr("计算设备已更改，重启应用后生效"))
        if self._last_report is not None:
            self.apply_health_report(self._last_report)
        else:
            self.backend_status_label.setText(self.tr("后端: 初始化中"))
        self._refresh_queue_status()
        if self._tray_show_action is not None:
            self._tray_show_action.setText(self.tr("显示主窗口"))
        if self._tray_quit_action is not None:
            self._tray_quit_action.setText(self.tr("退出"))

    def _ensure_tray_icon(self) -> QSystemTrayIcon | None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None
        if self._tray_icon is not None:
            return self._tray_icon
        palette = DARK_PALETTE if self._theme_manager.effective_theme == "dark" else LIGHT_PALETTE
        tray = QSystemTrayIcon(
            build_app_icon(palette["accent"], icon_path=self._app_icon_path), self
        )
        tray.setToolTip(APP_DISPLAY_NAME)
        menu = QMenu(self)
        show_act = menu.addAction(self.tr("显示主窗口"), self.restore_from_tray)
        menu.addSeparator()
        quit_act = menu.addAction(self.tr("退出"), self.quit_application)
        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        self._tray_icon = tray
        self._tray_menu = menu
        self._tray_show_action = show_act
        self._tray_quit_action = quit_act
        return tray

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.restore_from_tray()

    def restore_from_tray(self) -> None:
        """Restore and focus the main window from the system tray."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.setQuitOnLastWindowClosed(True)
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _minimize_on_close(self) -> None:
        self.compare_page.pause_playback()
        self.video_player_page.pause_playback()
        tray = self._ensure_tray_icon()
        if tray is not None:
            app = QApplication.instance()
            if isinstance(app, QApplication):
                app.setQuitOnLastWindowClosed(False)
            tray.show()
            self.hide()
            return
        self.showMinimized()

    def quit_application(self) -> None:
        """Force-close the main window and terminate the Qt event loop cleanly."""
        self._force_quit = True
        if self._tray_icon is not None:
            self._tray_icon.hide()
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.setQuitOnLastWindowClosed(True)
        self.shutdown_media()
        self.close()
        if isinstance(app, QApplication):
            app.quit()

    def _prompt_close_action(self) -> tuple[CloseBehavior | None, bool]:
        dlg = QDialog(self)
        dlg.setWindowTitle(self.tr("关闭主窗口"))
        dlg.setModal(True)
        dlg.setMinimumWidth(340)

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        prompt_lbl = QLabel(self.tr("关闭窗口时希望如何操作？"), dlg)
        prompt_lbl.setWordWrap(True)
        layout.addWidget(prompt_lbl)

        remember_check = QCheckBox(self.tr("不再弹出选择（可在设置中修改）"), dlg)
        layout.addWidget(remember_check)

        choice: list[CloseBehavior | None] = [None]
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        cancel_btn = QPushButton(self.tr("取消"), dlg)
        cancel_btn.clicked.connect(dlg.reject)

        def _choose_exit() -> None:
            choice[0] = "exit"
            dlg.accept()

        def _choose_minimize() -> None:
            choice[0] = "minimize"
            dlg.accept()

        exit_btn = QPushButton(self.tr("退出程序"), dlg)
        exit_btn.clicked.connect(_choose_exit)

        minimize_btn = QPushButton(self.tr("最小化到托盘"), dlg)
        minimize_btn.setProperty("role", "primary")
        minimize_btn.setDefault(True)
        minimize_btn.clicked.connect(_choose_minimize)

        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(exit_btn)
        btn_row.addWidget(minimize_btn)
        layout.addLayout(btn_row)

        if dlg.exec() != int(QDialog.DialogCode.Accepted):
            return None, False
        return choice[0], bool(remember_check.isChecked())

    def handle_user_close_event(self, event: QCloseEvent) -> None:
        """Apply configured or prompted close behavior (minimize to tray vs exit)."""
        behavior = self._config_store.get_settings().close_behavior
        if behavior == "ask":
            chosen, remember = self._prompt_close_action()
            if chosen is None:
                event.ignore()
                return
            if remember:
                self._config_store.update_settings(close_behavior=chosen)
                self.settings_page.refresh_from_store()
            behavior = chosen

        if behavior == "minimize":
            event.ignore()
            self._minimize_on_close()
            return

        self._force_quit = True
        if self._tray_icon is not None:
            self._tray_icon.hide()
        self.shutdown_media()
        super().closeEvent(event)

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
            self.video_player_page.pause_playback()
        super().changeEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Handle user close prompt/minimize or tear down media handles on exit."""
        if not self._force_quit and event.spontaneous():
            self.handle_user_close_event(event)
            return
        if self._tray_icon is not None:
            self._tray_icon.hide()
        self.shutdown_media()
        super().closeEvent(event)
