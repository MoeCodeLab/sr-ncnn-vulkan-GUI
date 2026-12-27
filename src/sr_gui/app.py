"""GUI application composition root (Phase 2 infrastructure wiring)."""

from __future__ import annotations

import locale
import logging
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sr_gui.core.compare_service import CompareService
from sr_gui.core.config_store import ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_planner import ImagePlanner
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.model_downloader import ModelDownloadService
from sr_gui.core.scheduler import TaskScheduler
from sr_gui.core.update_checker import UpdateChecker
from sr_gui.core.video_runner import VideoBatchRunner
from sr_gui.infra.image_decode_proxy import ImageDecodeProxy
from sr_gui.infra.job_repository import JobRepository, RecoveryReport
from sr_gui.infra.logging_setup import setup_logging
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.model_smoke_test import CustomModelSmokeTester
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.process_guard import ProcessGuard
from sr_gui.infra.sr_adapter import SrEngineAdapter
from sr_gui.version import APP_DISPLAY_NAME, APP_NAME, ORG_NAME

logger = logging.getLogger("sr_gui.app")


@dataclass
class AppContext:
    """Dependency container aggregating infrastructure, core services, and UI adapters."""

    paths: AppPaths
    process_guard: ProcessGuard
    repository: JobRepository
    engine_adapter: SrEngineAdapter
    media_gateway: MediaCodecGateway
    image_decode_proxy: ImageDecodeProxy
    smoke_tester: CustomModelSmokeTester
    recovery_report: RecoveryReport | None = None
    config_store: ConfigStore | None = None
    model_catalog: ModelCatalogService | None = None
    health_service: EnvironmentHealthService | None = None
    scheduler: TaskScheduler | None = None
    image_runner: ImageBatchRunner | None = None
    video_runner: VideoBatchRunner | None = None
    compare_service: CompareService | None = None
    # Reserved slots populated in Phase 4.
    update_checker: Any = None
    model_downloader: ModelDownloadService | None = None
    http_transport: Any = None
    _closed: bool = False

    def shutdown(self) -> None:
        """Execute ordered teardown: tasks -> health -> compare -> repo -> engine."""
        if self._closed:
            return
        self._closed = True

        if self.scheduler is not None:
            try:
                self.scheduler.shutdown()
            except Exception as exc:
                logger.warning("Scheduler shutdown error: %s", exc)

        if self.model_downloader is not None:
            try:
                self.model_downloader.shutdown()
            except Exception as exc:
                logger.warning("Model downloader shutdown error: %s", exc)

        if self.health_service is not None:
            try:
                self.health_service.shutdown()
            except Exception as exc:
                logger.warning("Health service shutdown error: %s", exc)

        if self.compare_service is not None:
            try:
                self.compare_service.close_active()
            except Exception as exc:
                logger.warning("Compare service close error: %s", exc)

        try:
            self.repository.close()
        except Exception as exc:
            logger.warning("Repository close error: %s", exc)

        try:
            self.engine_adapter.stop(wait=True)
        except Exception as exc:
            logger.warning("Engine adapter stop error: %s", exc)


def create_app_context(paths: AppPaths | None = None) -> AppContext:
    """Construct and wire infrastructure and core services."""
    resolved = paths or AppPaths.resolve()
    resolved.ensure_dirs()
    setup_logging(resolved.logs_dir)

    guard = ProcessGuard()
    guard.install()

    config_store = ConfigStore(resolved)
    repository = JobRepository(resolved.db_file)
    recovery_report = repository.recover_interrupted_tasks()

    media_gateway = MediaCodecGateway()
    engine_adapter = SrEngineAdapter()
    image_decode_proxy = ImageDecodeProxy(media_gateway=media_gateway)
    smoke_tester = CustomModelSmokeTester()

    model_catalog = ModelCatalogService(
        config_store=config_store,
        engine_adapter=engine_adapter,
        repository=repository,
        smoke_tester=smoke_tester,
    )
    health_service = EnvironmentHealthService(
        config_store=config_store,
        model_catalog=model_catalog,
        media_gateway=media_gateway,
        engine_adapter=engine_adapter,
    )
    image_planner = ImagePlanner()
    image_runner = ImageBatchRunner(
        repository=repository,
        engine_adapter=engine_adapter,
        planner=image_planner,
    )
    video_runner = VideoBatchRunner(
        repository=repository,
        engine_adapter=engine_adapter,
        media_gateway=media_gateway,
        config_store=config_store,
    )
    scheduler = TaskScheduler(
        repository=repository,
        engine_adapter=engine_adapter,
        model_catalog=model_catalog,
        health_service=health_service,
        config_store=config_store,
        image_runner=image_runner,
        video_runner=video_runner,
    )
    compare_service = CompareService(
        decode_proxy=image_decode_proxy,
        engine_adapter=engine_adapter,
        model_catalog=model_catalog,
        config_store=config_store,
        media_gateway=media_gateway,
    )

    return AppContext(
        paths=resolved,
        process_guard=guard,
        repository=repository,
        engine_adapter=engine_adapter,
        media_gateway=media_gateway,
        image_decode_proxy=image_decode_proxy,
        smoke_tester=smoke_tester,
        recovery_report=recovery_report,
        config_store=config_store,
        model_catalog=model_catalog,
        health_service=health_service,
        scheduler=scheduler,
        image_runner=image_runner,
        video_runner=video_runner,
        compare_service=compare_service,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Start the PySide6 desktop application with single-instance locking."""
    from PySide6.QtCore import QLockFile
    from PySide6.QtGui import QImageReader
    from PySide6.QtWidgets import QApplication

    from sr_gui.ui.shell.i18n_manager import I18nManager
    from sr_gui.ui.shell.icons import build_app_icon
    from sr_gui.ui.shell.main_window import MainWindow
    from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
    from sr_gui.ui.shell.qt_http_transport import QtHttpTransport
    from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE, ThemeManager

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MoeCodeLab.SRGUI")
        except Exception:
            pass

    app_args = [sys.argv[0], *(argv if argv is not None else sys.argv[1:])]
    app = QApplication(app_args)
    app.setOrganizationName(ORG_NAME)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_DISPLAY_NAME)

    # Pin C LC_NUMERIC once on the main thread before spawning worker threads so
    # libmpv initialization never encounters comma-decimal locales or POSIX setlocale UB.
    try:
        locale.setlocale(locale.LC_NUMERIC, "C")
    except locale.Error:
        pass

    # Disable Qt's default allocation cap before any image plugin is invoked.
    QImageReader.setAllocationLimit(0)

    paths = AppPaths.resolve()
    paths.ensure_dirs()

    lock = QLockFile(str(paths.lock_file))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        logger.warning("Another instance already holds %s; exiting", paths.lock_file)
        return 1

    ctx = create_app_context(paths)
    assert ctx.config_store is not None
    assert ctx.model_catalog is not None
    assert ctx.health_service is not None
    assert ctx.scheduler is not None
    assert ctx.image_runner is not None
    assert ctx.video_runner is not None
    assert ctx.compare_service is not None

    bridge = QtEventBridge()
    ctx.scheduler._on_image_task_updated = bridge.emit_image_task_updated
    ctx.scheduler._on_image_item_updated = bridge.emit_image_item_updated
    ctx.scheduler._on_video_task_updated = bridge.emit_video_task_updated
    ctx.scheduler._on_video_progress = bridge.emit_video_progress_updated
    ctx.scheduler._on_state_changed = bridge.emit_scheduler_status_changed

    theme_manager = ThemeManager(app, paths.theme_template_file)
    i18n_manager = I18nManager(app, paths.i18n_dir)
    settings = ctx.config_store.get_settings()
    theme_manager.apply_theme(settings.theme)
    i18n_manager.apply_language(settings.language)

    palette = DARK_PALETTE if theme_manager.effective_theme == "dark" else LIGHT_PALETTE
    app.setWindowIcon(build_app_icon(palette["accent"], icon_path=paths.app_icon_file))

    transport = QtHttpTransport(ctx.config_store)
    update_checker = UpdateChecker(transport, ctx.config_store)
    model_downloader = ModelDownloadService(
        paths=paths,
        config_store=ctx.config_store,
        model_catalog=ctx.model_catalog,
        engine_adapter=ctx.engine_adapter,
        transport=transport,
    )
    ctx.http_transport = transport
    ctx.update_checker = update_checker
    ctx.model_downloader = model_downloader

    window = MainWindow(
        paths=paths,
        config_store=ctx.config_store,
        repository=ctx.repository,
        model_catalog=ctx.model_catalog,
        health_service=ctx.health_service,
        scheduler=ctx.scheduler,
        image_runner=ctx.image_runner,
        video_runner=ctx.video_runner,
        compare_service=ctx.compare_service,
        update_checker=update_checker,
        model_downloader=model_downloader,
        bridge=bridge,
        theme_manager=theme_manager,
        i18n_manager=i18n_manager,
    )
    app.aboutToQuit.connect(window.shutdown_media)
    app.aboutToQuit.connect(ctx.shutdown)
    window.show()

    def _startup_init() -> None:
        assert ctx.config_store is not None
        assert ctx.health_service is not None
        try:
            current = ctx.config_store.get_settings()
            ctx.engine_adapter.initialize(
                current.to_engine_init_config(),
                ctx.config_store.get_custom_models(),
            )
        except Exception as exc:
            logger.warning("Engine startup initialization failed: %s", exc)
            bridge.engine_error.emit(str(exc))
        try:
            model_downloader.cleanup_temp_files()
        except Exception as exc:
            logger.warning("Failed to clean up model download temp files: %s", exc)
        report = ctx.health_service.check()
        bridge.emit_health_report_ready(report)
        if ctx.config_store.get_settings().check_update_on_startup:
            res = update_checker.check(manual=False)
            bridge.emit_update_check_finished(res)

    threading.Thread(target=_startup_init, name="sr-startup", daemon=True).start()

    try:
        return int(app.exec())
    finally:
        window.shutdown_media()
        ctx.shutdown()
        lock.unlock()
