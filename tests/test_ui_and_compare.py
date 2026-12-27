from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QImage,
    QPainter,
    QPalette,
    QWheelEvent,
)
from PySide6.QtNetwork import QNetworkProxy
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QMenu,
    QSpinBox,
    QStyledItemDelegate,
)

from conftest import FakeSrModule, FakeVideoModule
from sr_gui.core.compare_service import CompareService
from sr_gui.core.config_store import SUPPORTED_LOCALES, ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_planner import ImagePlanner
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.scheduler import SchedulerStatus, TaskScheduler
from sr_gui.core.video_runner import VideoBatchRunner
from sr_gui.domain.compare import (
    AnimationTimeline,
    CompareEntryKind,
    CompareMetrics,
    CompareSession,
    CompareSource,
    DecodedFrame,
)
from sr_gui.domain.jobs import (
    ConflictPolicy,
    FfmpegCapabilities,
    ImageItemStatus,
    ImageTask,
    ImageTaskItem,
    ImageTaskParams,
    ImageTaskStatus,
)
from sr_gui.domain.models import (
    DependencyCheckResult,
    EnvironmentHealthReport,
    HealthStatus,
    LogicalModelKey,
    ModelSpec,
    SmokeTestResult,
)
from sr_gui.infra.image_decode_proxy import ImageDecodeProxy
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.sr_adapter import SrEngineAdapter
from sr_gui.ui.components.path_drop_widget import PathDropWidget
from sr_gui.ui.components.sr_params_widget import SrParamsWidget, validate_video_codec_combo
from sr_gui.ui.models.task_table_models import ImageTaskTableModel
from sr_gui.ui.pages.compare_canvas import CompareCanvas, MasterFrameClock, decoded_frame_to_qimage
from sr_gui.ui.shell.i18n_manager import I18nManager
from sr_gui.ui.shell.main_window import (
    PAGE_ABOUT,
    PAGE_COMPARE,
    PAGE_IMAGE,
    PAGE_MODELS,
    PAGE_SETTINGS,
    PAGE_VIDEO,
    PAGE_VIDEO_PLAYER,
    MainWindow,
)
from sr_gui.ui.shell.qt_event_bridge import QtEventBridge
from sr_gui.ui.shell.qt_http_transport import build_qt_proxy
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE, ThemeManager, render_qss


class _DummySmoke:
    def run(self, spec: Any, *, timeout_s: float = 30.0) -> SmokeTestResult:
        return SmokeTestResult(ok=True, error_code="ok")


def _make_report(*, image_ready: bool, video_ready: bool) -> EnvironmentHealthReport:
    return EnvironmentHealthReport(
        models=DependencyCheckResult(
            name="models",
            status=HealthStatus.OK if image_ready else HealthStatus.MISSING,
            summary="1/1 built-in" if image_ready else "No models",
        ),
        ffmpeg=DependencyCheckResult(
            name="ffmpeg",
            status=HealthStatus.OK if video_ready else HealthStatus.MISSING,
            summary="7.0" if video_ready else "Missing",
            hint="Configure ffmpeg_dir" if not video_ready else "",
        ),
        device=DependencyCheckResult(
            name="device",
            status=HealthStatus.OK,
            summary="RTX 4090",
        ),
        image_sr_ready=image_ready,
        video_sr_ready=video_ready,
    )


def _sample_frame(w: int, h: int, channels: int = 3) -> DecodedFrame:
    return DecodedFrame(
        data=bytes([120] * (w * h * channels)),
        width=w,
        height=h,
        channels=channels,
        orig_width=w,
        orig_height=h,
        bit_depth=8,
        format_name="png",
    )


# ---------------------------------------------------------------------------
# ThemeManager & QtHttpTransport proxy
# ---------------------------------------------------------------------------


def test_theme_manager_renders_without_unresolved_tokens(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    del qtbot
    template_path = tmp_app_paths.theme_template_file
    text = template_path.read_text(encoding="utf-8")
    expected_icons = (
        "chevron_down.svg",
        "chevron_down_disabled.svg",
        "chevron_up.svg",
        "chevron_up_disabled.svg",
        "checkbox_unchecked.svg",
        "checkbox_checked.svg",
        "checkbox_disabled.svg",
    )
    for variant, palette in (("light", LIGHT_PALETTE), ("dark", DARK_PALETTE)):
        icon_dir = template_path.parent / "icons" / variant
        for icon_name in expected_icons:
            assert (icon_dir / icon_name).is_file()
        rendered = render_qss(text, {**palette, "icon_dir": icon_dir.as_posix()})
        assert "${" not in rendered
        for icon_name in expected_icons:
            assert f"{icon_dir.as_posix()}/{icon_name}" in rendered

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    manager = ThemeManager(app, template_path)
    assert manager.apply_theme("dark") == "dark"
    assert manager.effective_theme == "dark"
    assert "${" not in app.styleSheet()
    assert app.palette().color(QPalette.ColorRole.Link) == QColor(DARK_PALETTE["link"])
    assert manager.apply_theme("light") == "light"
    assert manager.effective_theme == "light"
    assert "${" not in app.styleSheet()
    assert app.palette().color(QPalette.ColorRole.Link) == QColor(LIGHT_PALETTE["link"])


def test_path_drop_widget_drag_highlight_state(qtbot: Any, tmp_path: Path) -> None:
    widget = PathDropWidget(allow_dirs=True)
    qtbot.addWidget(widget)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(tmp_path))])
    enter = QDragEnterEvent(
        QPointF(10.0, 10.0).toPoint(),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.dragEnterEvent(enter)
    assert enter.isAccepted() is True
    assert widget.property("dragActive") is True

    leave = QDragLeaveEvent()
    widget.dragLeaveEvent(leave)
    assert widget.property("dragActive") is False


def test_qt_proxy_builder_all_modes() -> None:
    assert build_qt_proxy("none", "").type() == QNetworkProxy.ProxyType.NoProxy
    assert build_qt_proxy("system", "").type() == QNetworkProxy.ProxyType.DefaultProxy

    http_p = build_qt_proxy("http", "http://alice:secret@127.0.0.1:7890")
    assert http_p.type() == QNetworkProxy.ProxyType.HttpProxy
    assert http_p.hostName() == "127.0.0.1"
    assert http_p.port() == 7890
    assert http_p.user() == "alice"
    assert http_p.password() == "secret"

    https_p = build_qt_proxy("http", "https://proxy.example:8443")
    assert https_p.type() == QNetworkProxy.ProxyType.HttpProxy
    assert https_p.port() == 8443

    socks_p = build_qt_proxy("socks5", "socks5://127.0.0.1:1080")
    assert socks_p.type() == QNetworkProxy.ProxyType.Socks5Proxy
    assert socks_p.port() == 1080


# ---------------------------------------------------------------------------
# SrParamsWidget
# ---------------------------------------------------------------------------


def test_sr_params_widget_override_badge_reset_and_codec_validation(qtbot: Any) -> None:
    assert validate_video_codec_combo("h264_nvenc", "10", None) != ""
    assert validate_video_codec_combo("libx264", "10", "p010le") != ""
    assert validate_video_codec_combo("libx265", "10", "yuv420p") != ""
    assert validate_video_codec_combo("libx265", "8", "yuv420p10le") != ""
    assert validate_video_codec_combo("hevc_nvenc", "10", "p010le") == ""
    assert validate_video_codec_combo("libx265", "8", None, container="flv") != ""
    assert validate_video_codec_combo("hevc_nvenc", "8", None, container="flv") != ""
    assert validate_video_codec_combo("libx264", "10", None, container="flv") != ""
    assert validate_video_codec_combo("libx264", "8", "yuv420p", container="flv") == ""
    assert validate_video_codec_combo("libx264", "8", None, container="webm") != ""
    assert validate_video_codec_combo("libvpx-vp9", "8", None, container="webm") == ""
    assert validate_video_codec_combo("libsvtav1", "10", "yuv420p10le", container="webm") == ""

    widget = SrParamsWidget(mode="video")
    qtbot.addWidget(widget)
    containers = [widget.container_combo.itemData(i) for i in range(widget.container_combo.count())]
    assert containers == ["mkv", "mp4", "mov", "m4v", "webm", "ts", "avi", "flv"]

    # Switching container to WebM with auto vcodec stays valid (resolves to libvpx-vp9).
    widget.container_combo.setCurrentIndex(widget.container_combo.findData("webm"))
    assert widget.is_valid() is True
    widget.container_combo.setCurrentIndex(widget.container_combo.findData("mkv"))

    auto_spec = ModelSpec(
        key=LogicalModelKey.builtin("MANGAJANAI_AUTO_UP2X"),
        name="MANGAJANAI_AUTO_UP2X",
        display_name="AUTO",
        engine="realesrgan",
        model_dir="realesrgan",
        file_name="",
        scale=2,
        is_auto_route=True,
    )
    std_spec = ModelSpec(
        key=LogicalModelKey.builtin("WAIFU2X_CUNET_UP2X"),
        name="WAIFU2X_CUNET_UP2X",
        display_name="CUNet",
        engine="waifu2x",
        model_dir="waifu2x",
        file_name="scale2.0x_model",
        scale=2,
    )
    widget.set_models({"g": [auto_spec, std_spec]})
    assert widget.model_selector.model_count() == 1
    assert widget.selected_model_key() == "builtin:WAIFU2X_CUNET_UP2X"

    widget.set_ffmpeg_capabilities(
        FfmpegCapabilities(
            available=True,
            ffmpeg_path="ffmpeg",
            ffprobe_path="ffprobe",
            version="7.0",
            sw_encoders=("libx264", "libx265", "libvpx-vp9"),
            hw_encoders=("h264_nvenc", "hevc_nvenc"),
            has_zscale=False,
        )
    )
    codec_items = [widget.vcodec_combo.itemData(i) for i in range(widget.vcodec_combo.count())]
    assert codec_items == ["", "libx264", "libx265", "libvpx-vp9", "h264_nvenc", "hevc_nvenc"]

    widget.set_advanced_expanded(True)
    widget.vcodec_combo.setCurrentIndex(widget.vcodec_combo.findData("h264_nvenc"))
    widget.bit_depth_combo.setCurrentIndex(widget.bit_depth_combo.findData("10"))
    assert widget.is_valid() is False
    assert widget.validation_error() != ""

    widget.set_advanced_expanded(False)
    assert widget.has_advanced_overrides() is True
    assert not widget.override_badge.isHidden()

    widget.reset_advanced()
    assert widget.has_advanced_overrides() is False
    assert widget.is_valid() is True
    assert widget.override_badge.isHidden()

    # SDR mode without zscale is blocked upfront.
    widget.set_advanced_expanded(True)
    widget.hdr_mode_combo.setCurrentIndex(widget.hdr_mode_combo.findData("sdr"))
    assert widget.is_valid() is False

    # Image mode includes AVIF output format and AVIF quality/speed controls.
    img_widget = SrParamsWidget(mode="image")
    qtbot.addWidget(img_widget)
    formats = [
        img_widget.output_format_combo.itemData(i)
        for i in range(img_widget.output_format_combo.count())
    ]
    assert "avif" in formats
    for new_fmt in ("tiff", "jp2", "j2k", "ico", "tga"):
        assert new_fmt in formats
        img_widget.output_format_combo.setCurrentIndex(
            img_widget.output_format_combo.findData(new_fmt)
        )
        assert not img_widget.static_format_hint.isHidden()

    img_widget.output_format_combo.setCurrentIndex(img_widget.output_format_combo.findData("avif"))
    assert img_widget.static_format_hint.isHidden()

    img_widget.set_advanced_expanded(True)
    assert img_widget.quality_spin.value() == 0
    assert img_widget.build_image_params().quality is None
    assert img_widget.has_advanced_overrides() is False

    img_widget.quality_spin.setValue(72)
    params = img_widget.build_image_params()
    assert params.output_format == "avif"
    assert params.quality == 72
    assert img_widget.has_advanced_overrides() is True

    img_widget.reset_advanced()
    assert img_widget.has_advanced_overrides() is False
    reset_params = img_widget.build_image_params()
    assert reset_params.quality is None


# ---------------------------------------------------------------------------
# CompareCanvas & MasterFrameClock
# ---------------------------------------------------------------------------


def test_compare_canvas_normalized_alignment_hotkeys_and_hud(qtbot: Any) -> None:
    canvas = CompareCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(800, 600)

    before_1x = _sample_frame(100, 100, channels=3)
    after_4x = _sample_frame(400, 400, channels=4)
    assert decoded_frame_to_qimage(before_1x).width() == 100
    assert decoded_frame_to_qimage(after_4x).width() == 400

    batch_session = CompareSession(
        entry_kind=CompareEntryKind.BATCH_ITEM,
        before=CompareSource(label="in.png", width=100, height=100, file_size_bytes=500),
        after=CompareSource(label="out.png", width=400, height=400, file_size_bytes=4000),
        metrics=CompareMetrics(
            model_name="CUNet",
            tick_s=0.12,
            decode_tick_s=0.01,
            proc_tick_s=0.1,
            encode_tick_s=0.01,
        ),
        before_downsampled=True,
    )
    canvas.set_session(batch_session, before_1x, after_4x)
    rect_1x = canvas.normalized_image_rect()
    canvas.set_zoom(4.0)
    rect_4x = canvas.normalized_image_rect()
    assert rect_4x.width() == rect_1x.width() * 4.0
    assert rect_4x.height() == rect_1x.height() * 4.0

    # HUD shows model & timings for Entry A and hides them for Entry C.
    batch_hud = "\n".join(canvas.hud_lines())
    assert "Model: CUNet" in batch_hud
    assert "proc 100.0 ms" in batch_hud
    assert "已降采样" in batch_hud

    manual_session = CompareSession(
        entry_kind=CompareEntryKind.MANUAL_PAIR,
        before=CompareSource(label="a.png", width=100, height=100),
        after=CompareSource(label="b.png", width=400, height=400),
        metrics=CompareMetrics(model_name="HIDDEN", proc_tick_s=0.5),
    )
    canvas.set_session(manual_session, before_1x, after_4x)
    manual_hud = "\n".join(canvas.hud_lines())
    assert "HIDDEN" not in manual_hud
    assert "proc" not in manual_hud

    # Keyboard shortcuts: T flips split 0.0 <-> 1.0, Space emits toggle_play_requested.
    canvas.set_split_ratio(0.5)
    qtbot.keyClick(canvas, Qt.Key.Key_T)
    assert canvas.split_ratio == 0.0
    qtbot.keyClick(canvas, Qt.Key.Key_T)
    assert canvas.split_ratio == 1.0

    with qtbot.waitSignal(canvas.toggle_play_requested, timeout=500):
        qtbot.keyClick(canvas, Qt.Key.Key_Space)


def test_master_frame_clock_lockstep_and_mismatch(qtbot: Any) -> None:
    clock = MasterFrameClock()
    timeline = AnimationTimeline(before_delays_ms=(20, 20, 20, 20), after_delays_ms=(20, 20))
    clock.set_timeline(timeline)
    assert clock.frame_index == 0
    assert clock.step_next() == 1
    assert clock.step_next() == 0  # clamped to min(4, 2) = 2
    assert clock.step_prev() == 1
    assert clock.seek(99) == 1

    seen: list[int] = []
    clock.frame_changed.connect(seen.append)
    clock.play()
    assert clock.is_playing is True
    qtbot.waitUntil(lambda: len(seen) >= 1, timeout=1000)
    clock.pause()
    assert clock.is_playing is False


# ---------------------------------------------------------------------------
# MainWindow, health gating, restart banner, and 150 ms coalesced table model
# ---------------------------------------------------------------------------


def test_main_window_navigation_health_gate_and_restart_banner(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    config = ConfigStore(tmp_app_paths)
    repo = JobRepository(tmp_app_paths.db_file)
    adapter = SrEngineAdapter(sr_module=FakeSrModule(), video_module=FakeVideoModule())
    gateway = MediaCodecGateway(sr_module=FakeSrModule(), video_module=FakeVideoModule())
    catalog = ModelCatalogService(config, adapter, repo, _DummySmoke())  # type: ignore[arg-type]
    health = EnvironmentHealthService(config, catalog, gateway, adapter)
    img_runner = ImageBatchRunner(repo, adapter, ImagePlanner())
    vid_runner = VideoBatchRunner(repo, adapter, gateway, config)
    scheduler = TaskScheduler(repo, adapter, catalog, health, config, img_runner, vid_runner)
    compare = CompareService(ImageDecodeProxy(gateway), adapter, catalog, config)
    bridge = QtEventBridge()
    theme = ThemeManager(app, tmp_app_paths.theme_template_file)
    i18n = I18nManager(app, Path(tmp_app_paths.i18n_dir))

    window = MainWindow(
        paths=tmp_app_paths,
        config_store=config,
        repository=repo,
        model_catalog=catalog,
        health_service=health,
        scheduler=scheduler,
        image_runner=img_runner,
        video_runner=vid_runner,
        compare_service=compare,
        update_checker=None,
        bridge=bridge,
        theme_manager=theme,
        i18n_manager=i18n,
    )
    qtbot.addWidget(window)
    try:
        # 7-page navigation & header title sync
        for idx in (
            PAGE_VIDEO,
            PAGE_COMPARE,
            PAGE_VIDEO_PLAYER,
            PAGE_MODELS,
            PAGE_SETTINGS,
            PAGE_ABOUT,
        ):
            window.switch_page(idx)
            assert window.stack.currentIndex() == idx
            assert window.nav_rail.current_index() == idx
            assert window.page_title_label.text() != ""
        window.switch_page(PAGE_SETTINGS)
        assert i18n.apply_language("en_US") is True
        window.retranslate_ui()
        assert window.page_title_label.text() == "Settings"
        assert i18n.apply_language("zh_CN") is True
        window.retranslate_ui()
        assert window.page_title_label.text() == "设置"

        # Image ready + FFmpeg missing -> Image start enabled, Video start disabled
        window.apply_health_report(_make_report(image_ready=True, video_ready=False))
        assert window.image_page.start_btn.isEnabled() is True
        assert window.video_page.start_btn.isEnabled() is False
        assert not window.video_page.go_settings_btn.isHidden()

        # Health banner hidden on Models / Settings / About pages and when all OK
        window.switch_page(PAGE_MODELS)
        assert window.health_banner.isHidden()
        window.switch_page(PAGE_SETTINGS)
        assert window.health_banner.isHidden()
        window.switch_page(PAGE_ABOUT)
        assert window.health_banner.isHidden()
        window.switch_page(PAGE_VIDEO)
        window.apply_health_report(_make_report(image_ready=True, video_ready=True))
        assert window.health_banner.isHidden()

        # Compare & VideoPlayer pages empty state & button gating; Models edit/delete disabled
        assert window.compare_page.canvas_stack.currentWidget() is window.compare_page.empty_state
        assert window.compare_page.play_btn.isHidden()
        assert window.compare_page.flip_btn.isEnabled() is False
        assert (
            window.video_player_page.canvas_stack.currentWidget()
            is window.video_player_page.empty_state
        )
        assert window.video_player_page.play_btn.isHidden()
        assert window.video_player_page.flip_btn.isEnabled() is False
        assert window.models_page.edit_btn.isEnabled() is False
        assert window.models_page.delete_btn.isEnabled() is False

        # Minimum viewport keeps nav rail collapsed and splitters healthy
        window.show()
        window.resize(960, 640)
        qtbot.waitUntil(lambda: window.nav_rail.is_collapsed is True, timeout=1000)

        # FFmpeg ready status label shown in Settings alongside libmpv
        assert not window.settings_page.ffmpeg_status_label.isHidden()
        assert window.settings_page.ffmpeg_status_label.property("status") == "ok"

        # Close behavior defaults to ask, persists via Settings & remember-checkbox flow
        assert config.get_settings().close_behavior == "ask"
        assert window.settings_page.close_behavior_combo.currentData() == "ask"

        from PySide6.QtGui import QCloseEvent

        orig_prompt = window._prompt_close_action
        window._prompt_close_action = lambda: ("minimize", True)  # type: ignore[method-assign]
        try:
            ev = QCloseEvent()
            window.handle_user_close_event(ev)
            assert ev.isAccepted() is False
            assert config.get_settings().close_behavior == "minimize"
            assert window.settings_page.close_behavior_combo.currentData() == "minimize"
            window.restore_from_tray()
        finally:
            window._prompt_close_action = orig_prompt  # type: ignore[method-assign]

        exit_idx = window.settings_page.close_behavior_combo.findData("exit")
        assert exit_idx >= 0
        window.settings_page.close_behavior_combo.setCurrentIndex(exit_idx)
        assert config.get_settings().close_behavior == "exit"

        # Changing GPU device triggers persistent restart banner & contextual badge
        assert window.restart_banner.isHidden()
        cpu_idx = window.settings_page.gpu_id_combo.findData(-1)
        assert cpu_idx >= 0
        window.settings_page.gpu_id_combo.setCurrentIndex(cpu_idx)
        assert not window.restart_banner.isHidden()
        assert not window.settings_page.device_restart_badge.isHidden()
        assert config.restart_required is True
        assert config.get_settings().gpu_id == -1
    finally:
        scheduler.shutdown()
        health.shutdown()
        compare.close_active()
        repo.close()
        adapter.stop(wait=True)


def test_task_table_model_coalesces_updates_over_150ms(qtbot: Any) -> None:
    model = ImageTaskTableModel()
    task = ImageTask(
        id="t1",
        name="Batch 1",
        input_root="/in",
        input_paths=("/in",),
        output_root="/out",
        recursive=True,
        conflict_policy=ConflictPolicy.SKIP,
        model_key="builtin:WAIFU2X_CUNET_UP2X",
        tta=False,
        params=ImageTaskParams(),
        status=ImageTaskStatus.RUNNING,
        total_count=10,
        done_count=1,
    )
    model.set_tasks([task])

    emissions: list[tuple[int, int]] = []
    model.dataChanged.connect(lambda tl, br, _roles=(): emissions.append((tl.row(), br.row())))

    for done in (2, 3, 4):
        model.upsert_task(
            ImageTask(
                id="t1",
                name="Batch 1",
                input_root="/in",
                input_paths=("/in",),
                output_root="/out",
                recursive=True,
                conflict_policy=ConflictPolicy.SKIP,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.RUNNING,
                total_count=10,
                done_count=done,
            )
        )
    assert model.has_pending_updates is True
    assert emissions == []
    qtbot.waitUntil(lambda: len(emissions) == 1, timeout=1000)
    assert model.data(model.index(0, 3)) == "4/10"


def test_i18n_manager_auto_detection_all_12_locales_and_rtl(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    del qtbot
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    # Auto mode follows readable system locale.
    mgr_ja = I18nManager(app, tmp_app_paths.i18n_dir, system_locale_provider=lambda: "ja-JP")
    assert mgr_ja.apply_language("auto") is True
    assert mgr_ja.effective_locale == "ja_JP"
    assert QApplication.translate("NavRail", "设置") == "設定"
    assert app.layoutDirection() == Qt.LayoutDirection.LeftToRight

    # Unreadable/unsupported system locale falls back to English.
    mgr_fallback = I18nManager(app, tmp_app_paths.i18n_dir, system_locale_provider=lambda: None)
    assert mgr_fallback.apply_language("auto") is True
    assert mgr_fallback.effective_locale == "en_US"
    assert QApplication.translate("NavRail", "设置") == "Settings"

    # Explicit Arabic enables RTL layout and translates strings.
    mgr_ar = I18nManager(app, tmp_app_paths.i18n_dir)
    assert mgr_ar.apply_language("ar_SA") is True
    assert mgr_ar.effective_locale == "ar_SA"
    assert app.layoutDirection() == Qt.LayoutDirection.RightToLeft
    assert QApplication.translate("NavRail", "设置") == "الإعدادات"

    # All 12 compiled .qm files load cleanly, ending in LTR.
    for loc in SUPPORTED_LOCALES:
        assert mgr_ar.apply_language(loc) is True
        expected_dir = (
            Qt.LayoutDirection.RightToLeft if loc == "ar_SA" else Qt.LayoutDirection.LeftToRight
        )
        assert app.layoutDirection() == expected_dir
    mgr_ar.apply_language("en_US")


def test_settings_page_language_combo_lists_auto_plus_12_locales(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    config = ConfigStore(tmp_app_paths)
    repo = JobRepository(tmp_app_paths.db_file)
    adapter = SrEngineAdapter(sr_module=FakeSrModule(), video_module=FakeVideoModule())
    gateway = MediaCodecGateway(sr_module=FakeSrModule(), video_module=FakeVideoModule())
    catalog = ModelCatalogService(config, adapter, repo, _DummySmoke())  # type: ignore[arg-type]
    health = EnvironmentHealthService(config, catalog, gateway, adapter)
    img_runner = ImageBatchRunner(repo, adapter, ImagePlanner())
    vid_runner = VideoBatchRunner(repo, adapter, gateway, config)
    scheduler = TaskScheduler(repo, adapter, catalog, health, config, img_runner, vid_runner)
    compare = CompareService(ImageDecodeProxy(gateway), adapter, catalog, config)
    bridge = QtEventBridge()
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    theme = ThemeManager(app, tmp_app_paths.theme_template_file)
    i18n = I18nManager(app, tmp_app_paths.i18n_dir)
    window = MainWindow(
        paths=tmp_app_paths,
        config_store=config,
        repository=repo,
        model_catalog=catalog,
        health_service=health,
        scheduler=scheduler,
        image_runner=img_runner,
        video_runner=vid_runner,
        compare_service=compare,
        update_checker=None,
        bridge=bridge,
        theme_manager=theme,
        i18n_manager=i18n,
    )
    qtbot.addWidget(window)
    try:
        combo = window.settings_page.language_combo
        codes = [combo.itemData(i) for i in range(combo.count())]
        assert codes == ["auto", *SUPPORTED_LOCALES]
        assert combo.currentData() == "auto"
    finally:
        scheduler.shutdown()
        health.shutdown()
        compare.close_active()
        repo.close()
        adapter.stop(wait=True)


def test_video_sr_page_helpers(tmp_path: Path) -> None:
    from sr_gui.ui.pages.video_sr_page import (
        _expand_video_paths,
        _format_eta,
        _resolve_unique_output_path,
    )

    assert _format_eta(None) == "--"
    assert _format_eta(45.2) == "45s"
    assert _format_eta(125.0) == "02:05"
    assert _format_eta(3725.0) == "01:02:05"

    sub = tmp_path / "clips"
    sub.mkdir()
    v1 = sub / "a.mp4"
    v2 = sub / "b.rmvb"
    txt = sub / "readme.txt"
    for p in (v1, v2, txt):
        p.write_bytes(b"0")
    expanded = _expand_video_paths([str(sub), str(v1)])
    assert expanded == [v1, v2]

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "demo_sr.mkv").write_bytes(b"existing")
    claimed: set[str] = set()
    p1 = _resolve_unique_output_path(out_dir, "demo", "mkv", claimed)
    p2 = _resolve_unique_output_path(out_dir, "demo", "mkv", claimed)
    assert p1.name == "demo_sr_2.mkv"
    assert p2.name == "demo_sr_3.mkv"


def test_combobox_popup_transparent_corners_and_wheel_guard(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    theme = ThemeManager(app, tmp_app_paths.theme_template_file)
    theme.apply_theme("light")

    combo = QComboBox()
    combo.addItems(["MKV", "MP4", "MOV", "WEBM"])
    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(10)
    dspin = QDoubleSpinBox()
    dspin.setRange(1.0, 8.0)
    dspin.setValue(2.0)
    menu = QMenu()
    menu.addAction("Action 1")
    for widget in (combo, spin, dspin):
        qtbot.addWidget(widget)
        widget.show()
    qtbot.addWidget(menu)
    menu.ensurePolished()
    app.processEvents()

    # Popup container must be frameless and translucent with transparent rounded corners
    assert isinstance(combo.itemDelegate(), QStyledItemDelegate)
    combo.showPopup()
    app.processEvents()
    container = combo.view().parentWidget()
    assert isinstance(container, QFrame)
    assert container.objectName() == "ComboPopupContainer"
    assert container.frameShape() == QFrame.Shape.NoFrame
    assert container.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    img = QImage(container.size(), QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    container.render(painter, QPoint(0, 0))
    painter.end()
    assert img.pixelColor(0, 0).alpha() == 0
    combo.hidePopup()
    assert menu.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    # Wheel events must not alter combo/spin values and remain unaccepted for parent scroll areas
    def _send_wheel(target: Any) -> QWheelEvent:
        ev = QWheelEvent(
            QPointF(5, 5),
            QPointF(target.mapToGlobal(QPoint(5, 5))),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        app.sendEvent(target, ev)
        return ev

    assert combo.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert spin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert dspin.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert _send_wheel(combo).isAccepted() is False
    assert combo.currentIndex() == 0
    assert _send_wheel(spin).isAccepted() is False
    assert spin.value() == 10
    assert _send_wheel(dspin).isAccepted() is False
    assert dspin.value() == 2.0


def test_video_page_hides_ffmpeg_prompt_when_ffmpeg_ok_but_models_missing(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    config = ConfigStore(tmp_app_paths)
    repo = JobRepository(tmp_app_paths.db_file)
    fake_sr = FakeSrModule()
    fake_sr.gpus = ["NVIDIA GeForce RTX 4090", "Intel UHD Graphics 770"]
    adapter = SrEngineAdapter(sr_module=fake_sr, video_module=FakeVideoModule())
    adapter.initialize(config.get_settings().to_engine_init_config())
    gateway = MediaCodecGateway(sr_module=fake_sr, video_module=FakeVideoModule())
    catalog = ModelCatalogService(config, adapter, repo, _DummySmoke())  # type: ignore[arg-type]
    health = EnvironmentHealthService(config, catalog, gateway, adapter)
    img_runner = ImageBatchRunner(repo, adapter, ImagePlanner())
    vid_runner = VideoBatchRunner(repo, adapter, gateway, config)
    scheduler = TaskScheduler(repo, adapter, catalog, health, config, img_runner, vid_runner)
    compare = CompareService(ImageDecodeProxy(gateway), adapter, catalog, config)
    bridge = QtEventBridge()
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    theme = ThemeManager(app, tmp_app_paths.theme_template_file)
    i18n = I18nManager(app, tmp_app_paths.i18n_dir)
    window = MainWindow(
        paths=tmp_app_paths,
        config_store=config,
        repository=repo,
        model_catalog=catalog,
        health_service=health,
        scheduler=scheduler,
        image_runner=img_runner,
        video_runner=vid_runner,
        compare_service=compare,
        update_checker=None,
        bridge=bridge,
        theme_manager=theme,
        i18n_manager=i18n,
    )
    qtbot.addWidget(window)
    try:
        # FFmpeg is OK, but models are missing -> video_sr_ready is False
        report = EnvironmentHealthReport(
            models=DependencyCheckResult(
                name="models",
                status=HealthStatus.MISSING,
                summary="No valid models found",
                code="models_missing",
            ),
            ffmpeg=DependencyCheckResult(
                name="ffmpeg",
                status=HealthStatus.OK,
                summary="FFmpeg 9.1 (h264_nvenc)",
                code="ffmpeg_ready",
                params=("9.1", "h264_nvenc"),
            ),
            device=DependencyCheckResult(
                name="device",
                status=HealthStatus.OK,
                summary="NVIDIA GeForce RTX 4090",
                code="device_gpu",
                params=("NVIDIA GeForce RTX 4090",),
            ),
            image_sr_ready=False,
            video_sr_ready=False,
        )
        window.apply_health_report(report)
        assert window.video_page.start_btn.isEnabled() is False
        assert window.video_page.ffmpeg_gate_banner.isHidden() is True
        assert window.video_page.go_settings_btn.isHidden() is True
        assert "FFmpeg" not in window.video_page.tasks_empty.title_label.text()

        # Settings GPU dropdown displays real names from sr_vulkan.getGpuInfo()
        gpu_combo = window.settings_page.gpu_id_combo
        labels = [gpu_combo.itemText(i) for i in range(gpu_combo.count())]
        values = [gpu_combo.itemData(i) for i in range(gpu_combo.count())]
        assert labels == [
            "0: NVIDIA GeForce RTX 4090",
            "1: Intel UHD Graphics 770",
            "CPU (-1)",
        ]
        assert values == [0, 1, -1]
        assert gpu_combo.currentData() == 0
        assert config.restart_required is False

        # Selecting second GPU persists gpu_id=1 and marks restart required
        gpu_combo.setCurrentIndex(1)
        assert config.get_settings().gpu_id == 1
        assert config.restart_required is True
    finally:
        scheduler.shutdown()
        health.shutdown()
        compare.close_active()
        repo.close()
        adapter.stop(wait=True)


def test_video_table_model_vfr_status_i18n_language_switch(qtbot: Any) -> None:
    """V11-02: VideoTaskTableModel VFR status strings follow active locale & emit dataChanged."""
    from sr_gui.domain.jobs import VideoFrameRateStatus, VideoTask, VideoTaskParams, VideoTaskStatus
    from sr_gui.ui.models.task_table_models import VideoTaskTableModel

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    i18n_dir = Path(__file__).resolve().parents[1] / "resources" / "i18n"
    i18n = I18nManager(app, i18n_dir)

    tasks = [
        VideoTask(
            id="t-unk",
            name="unk.mkv",
            src_path="unk.mkv",
            dst_path="out_unk.mkv",
            work_dir="w_unk",
            model_key="builtin:M",
            tta=False,
            params=VideoTaskParams(),
            status=VideoTaskStatus.QUEUED,
            vfr_status=VideoFrameRateStatus.UNKNOWN,
        ),
        VideoTask(
            id="t-inc",
            name="inc.mkv",
            src_path="inc.mkv",
            dst_path="out_inc.mkv",
            work_dir="w_inc",
            model_key="builtin:M",
            tta=False,
            params=VideoTaskParams(),
            status=VideoTaskStatus.PAUSED,
            vfr_status=VideoFrameRateStatus.INCOMPLETE,
        ),
        VideoTask(
            id="t-cfr",
            name="cfr.mkv",
            src_path="cfr.mkv",
            dst_path="out_cfr.mkv",
            work_dir="w_cfr",
            model_key="builtin:M",
            tta=False,
            params=VideoTaskParams(),
            status=VideoTaskStatus.COMPLETED,
            vfr_status=VideoFrameRateStatus.CFR,
        ),
        VideoTask(
            id="t-vfr",
            name="vfr.mkv",
            src_path="vfr.mkv",
            dst_path="out_vfr.mkv",
            work_dir="w_vfr",
            model_key="builtin:M",
            tta=False,
            params=VideoTaskParams(),
            status=VideoTaskStatus.PAUSED,
            is_vfr=True,
            vfr_status=VideoFrameRateStatus.VFR,
        ),
    ]

    model = VideoTaskTableModel()
    model.set_tasks(tasks)
    refreshes: list[int] = []
    model.dataChanged.connect(lambda *_args: refreshes.append(1))

    def _col5() -> list[str]:
        return [
            str(model.data(model.index(r, 5), Qt.ItemDataRole.DisplayRole))
            for r in range(model.rowCount())
        ]

    try:
        assert i18n.apply_language("en_US") is True
        qtbot.wait(20)
        assert _col5() == ["Unknown", "Incomplete", "CFR", "VFR"]
        assert len(refreshes) >= 1

        assert i18n.apply_language("ar_SA") is True
        qtbot.wait(20)
        assert _col5() == ["غير معروف", "غير مكتمل", "CFR", "VFR"]

        assert i18n.apply_language("zh_CN") is True
        qtbot.wait(20)
        assert _col5() == ["未知", "未完成", "CFR", "VFR"]

        # Underlying persisted enum values remain unchanged across language switches
        assert [t.vfr_status for t in tasks] == [
            VideoFrameRateStatus.UNKNOWN,
            VideoFrameRateStatus.INCOMPLETE,
            VideoFrameRateStatus.CFR,
            VideoFrameRateStatus.VFR,
        ]
    finally:
        i18n.apply_language("zh_CN")


def test_v12_video_table_model_language_switch_signal_stability(qtbot: Any) -> None:
    """V12-02: Language switches emit one coalesced col-5 dataChanged regardless of widget count."""
    from PySide6.QtWidgets import QLabel, QWidget

    from sr_gui.domain.jobs import VideoFrameRateStatus, VideoTask, VideoTaskParams, VideoTaskStatus
    from sr_gui.ui.models.task_table_models import VideoTaskTableModel

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    i18n_dir = Path(__file__).resolve().parents[1] / "resources" / "i18n"
    i18n = I18nManager(app, i18n_dir)

    tasks = [
        VideoTask(
            id=f"t-{idx}",
            name=f"v{idx}.mkv",
            src_path=f"v{idx}.mkv",
            dst_path=f"out{idx}.mkv",
            work_dir=f"w{idx}",
            model_key="builtin:M",
            tta=False,
            params=VideoTaskParams(),
            status=VideoTaskStatus.QUEUED,
            is_vfr=(status == VideoFrameRateStatus.VFR),
            vfr_status=status,
        )
        for idx, status in enumerate(
            (
                VideoFrameRateStatus.UNKNOWN,
                VideoFrameRateStatus.INCOMPLETE,
                VideoFrameRateStatus.CFR,
                VideoFrameRateStatus.VFR,
            )
        )
    ]

    model = VideoTaskTableModel()
    model.set_tasks(tasks)
    data_events: list[tuple[int, int, int, int]] = []
    header_events: list[tuple[int, int]] = []
    model.dataChanged.connect(
        lambda tl, br, *_r: data_events.append((tl.row(), tl.column(), br.row(), br.column()))
    )
    model.headerDataChanged.connect(lambda _ori, first, last: header_events.append((first, last)))

    def _col5() -> list[str]:
        return [
            str(model.data(model.index(r, 5), Qt.ItemDataRole.DisplayRole))
            for r in range(model.rowCount())
        ]

    try:
        assert i18n.apply_language("en_US") is True
        app.processEvents()

        for widget_count in (0, 20, 200):
            host = QWidget()
            qtbot.addWidget(host)
            _labels = [QLabel(f"lbl-{i}", host) for i in range(widget_count)]

            data_events.clear()
            header_events.clear()
            assert i18n.apply_language("ar_SA") is True
            app.processEvents()
            assert data_events == [(0, 5, 3, 5)]
            assert header_events == []
            assert _col5() == ["غير معروف", "غير مكتمل", "CFR", "VFR"]

            data_events.clear()
            header_events.clear()
            assert i18n.apply_language("en_US") is True
            app.processEvents()
            assert data_events == [(0, 5, 3, 5)]
            assert header_events == []
            assert _col5() == ["Unknown", "Incomplete", "CFR", "VFR"]
    finally:
        i18n.apply_language("zh_CN")
        app.processEvents()


def test_model_select_dialog_filters_sorts_and_selects(qtbot: Any) -> None:
    from sr_gui.ui.components.model_selector import ModelSelectDialog, ModelSelectorButton

    ready_rec = ModelSpec(
        key=LogicalModelKey.builtin("ILLUSTRATIONJANAI_V3DETAIL_SPAN_S_UP2X"),
        name="ILLUSTRATIONJANAI_V3DETAIL_SPAN_S_UP2X",
        display_name="ILLUSTRATIONJANAI_V3DETAIL_SPAN_S_UP2X",
        engine="realesrgan",
        model_dir="janai/Illustration",
        file_name="2x_IllustrationJaNai_V3detail_SPAN_S_40k_fp16",
        scale=2,
        readiness=HealthStatus.OK,
        tags=("illustration", "fast"),
    )
    missing_auto = ModelSpec(
        key=LogicalModelKey.builtin("JANAI_AUTO_ESRGAN_UP4X"),
        name="JANAI_AUTO_ESRGAN_UP4X",
        display_name="JANAI_AUTO_ESRGAN_UP4X",
        engine="realesrgan",
        model_dir="janai",
        file_name="",
        scale=4,
        is_auto_route=True,
        readiness=HealthStatus.MISSING,
        tags=("manga", "illustration", "auto"),
    )
    ready_custom = ModelSpec(
        key=LogicalModelKey.custom("u-1"),
        name="custom_u-1",
        display_name="Custom Photo 4x",
        engine="realesrgan",
        model_dir="/models/custom",
        file_name="photo4x",
        scale=4,
        is_builtin=False,
        readiness=HealthStatus.OK,
        tags=("photo",),
    )

    opened_models: list[bool] = []
    dialog = ModelSelectDialog(
        [missing_auto, ready_custom, ready_rec],
        current_key=str(ready_custom.key),
        for_video=False,
        effective_theme="dark",
        on_open_models=lambda: opened_models.append(True),
    )
    qtbot.addWidget(dialog)

    # Sorted by status priority: Ready+Rec (0), Ready (1), Missing+Rec (2).
    ordered_keys = [
        dialog.table.item(r, dialog.COL_NAME).data(dialog.ROLE_MODEL_KEY)
        for r in range(dialog.table.rowCount())
    ]
    assert ordered_keys == [str(ready_rec.key), str(ready_custom.key), str(missing_auto.key)]

    # Pre-selects current_key.
    assert dialog.selected_model_key() == str(ready_custom.key)

    # Filter by "仅本地就绪".
    dialog.only_ready_check.setChecked(True)
    assert dialog.visible_row_count() == 2
    dialog.only_ready_check.setChecked(False)
    assert dialog.visible_row_count() == 3

    # Filter by series group "Custom".
    custom_idx = dialog.series_filter.findData("Custom")
    assert custom_idx > 0
    dialog.series_filter.setCurrentIndex(custom_idx)
    assert dialog.visible_row_count() == 1
    dialog.series_filter.setCurrentIndex(0)

    # Filter by recommended.
    rec_idx = dialog.tag_filter.findData("__recommended__")
    assert rec_idx > 0
    dialog.tag_filter.setCurrentIndex(rec_idx)
    assert dialog.visible_row_count() == 2

    # Filter by scale 4x combined with recommended -> only missing_auto.
    scale4_idx = dialog.scale_filter.findData(4)
    assert scale4_idx > 0
    dialog.scale_filter.setCurrentIndex(scale4_idx)
    assert dialog.visible_row_count() == 1

    # Reset filters and search by Chinese tag text "写实".
    dialog.tag_filter.setCurrentIndex(0)
    dialog.scale_filter.setCurrentIndex(0)
    dialog.search_edit.setText("写实")
    assert dialog.visible_row_count() == 1

    # Clear search and double-click row 0 (ready_rec) to confirm.
    dialog.search_edit.setText("")
    dialog._on_row_double_clicked(0, 0)
    assert dialog.result() == int(dialog.DialogCode.Accepted)
    assert dialog.selected_model_key() == str(ready_rec.key)

    # Clicking "管理 / 下载模型" rejects and triggers callback.
    dialog._on_manage_models()
    assert opened_models == [True]

    # ModelSelectorButton filters auto-route in video mode, preserves selection, and paints cleanly.
    btn = ModelSelectorButton(for_video=True)
    qtbot.addWidget(btn)
    btn.set_theme("dark")
    btn.set_models([missing_auto, ready_custom, ready_rec])
    assert btn.model_count() == 2
    assert btn.selected_model_key() == str(ready_rec.key)
    assert "IllustrationJaNai V3 Detail 2x" in btn.full_display_text()
    assert btn.set_selected_model_key(str(ready_custom.key)) is True
    assert btn.selected_model_key() == str(ready_custom.key)
    btn.resize(160, 32)
    btn.show()
    qtbot.wait(10)
    assert btn.text().endswith("…") or len(btn.text()) <= len(btn.full_display_text())


def test_start_button_feedback_and_single_task_status_hints(
    qtbot: Any, tmp_app_paths: AppPaths
) -> None:
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    config = ConfigStore(tmp_app_paths)
    repo = JobRepository(tmp_app_paths.db_file)
    adapter = SrEngineAdapter(sr_module=FakeSrModule(), video_module=FakeVideoModule())
    gateway = MediaCodecGateway(sr_module=FakeSrModule(), video_module=FakeVideoModule())
    catalog = ModelCatalogService(config, adapter, repo, _DummySmoke())  # type: ignore[arg-type]
    health = EnvironmentHealthService(config, catalog, gateway, adapter)
    img_runner = ImageBatchRunner(repo, adapter, ImagePlanner())
    vid_runner = VideoBatchRunner(repo, adapter, gateway, config)
    scheduler = TaskScheduler(repo, adapter, catalog, health, config, img_runner, vid_runner)
    compare = CompareService(ImageDecodeProxy(gateway), adapter, catalog, config)
    bridge = QtEventBridge()
    theme = ThemeManager(app, tmp_app_paths.theme_template_file)
    i18n = I18nManager(app, Path(tmp_app_paths.i18n_dir))

    window = MainWindow(
        paths=tmp_app_paths,
        config_store=config,
        repository=repo,
        model_catalog=catalog,
        health_service=health,
        scheduler=scheduler,
        image_runner=img_runner,
        video_runner=vid_runner,
        compare_service=compare,
        update_checker=None,
        bridge=bridge,
        theme_manager=theme,
        i18n_manager=i18n,
    )
    qtbot.addWidget(window)
    try:
        window.apply_health_report(_make_report(image_ready=True, video_ready=True))

        # Clicking Start on an empty queue gives immediate feedback instead of silence.
        window.image_page.start_btn.click()
        assert not window.image_page.queue_banner.isHidden()
        assert "加入队列" in window.image_page.queue_banner.message_label.text()

        # Clicking Pause when idle also gives clear feedback.
        window.image_page.pause_btn.click()
        assert "没有正在执行" in window.image_page.queue_banner.message_label.text()

        # Simulate an active video task running while user is on the Image page.
        with scheduler._lock:
            scheduler._active_task_id = "vid-1"
            scheduler._active_kind = "video"
            scheduler._active_task_name = "demo.mp4"
        busy_status = SchedulerStatus(
            running=True,
            busy=True,
            active_kind="video",
            active_task_id="vid-1",
            active_task_name="demo.mp4",
            queued_image_count=2,
            queued_video_count=0,
            paused_image_count=0,
            paused_video_count=0,
        )
        window._on_scheduler_status_changed(busy_status)
        assert "demo.mp4" in window.queue_status_label.text()
        assert "2" in window.queue_status_label.text()
        assert not window.image_page.queue_banner.isHidden()
        assert not window.image_page.queue_banner.jump_btn.isHidden()
        assert window.compare_page.quick_run_btn.isEnabled() is False
        assert window.settings_page.models_dir_edit.isEnabled() is False

        # Clicking Start on Image page while video task runs explains single-task serial queue.
        window.image_page.start_btn.click()
        assert "demo.mp4" in window.image_page.queue_banner.message_label.text()
        assert "1 个任务" in window.image_page.queue_banner.message_label.text()

        # Clicking "查看当前任务" jumps straight to the Video page.
        window.switch_page(PAGE_IMAGE)
        window.image_page.queue_banner.jump_btn.click()
        assert window.stack.currentIndex() == PAGE_VIDEO

        with scheduler._lock:
            scheduler._active_task_id = None
            scheduler._active_kind = None
            scheduler._active_task_name = ""
        window._refresh_queue_status()
        assert window.compare_page.quick_run_btn.isEnabled() is True
        assert window.settings_page.models_dir_edit.isEnabled() is True

        # Inline image concurrency syncs with ConfigStore & SettingsPage, and live PROCESSING count
        # updates the item header.
        assert window.image_page.concurrency_spin.value() == 2
        window.image_page.concurrency_spin.setValue(4)
        assert config.get_settings().image_concurrency == 4
        window.switch_page(PAGE_SETTINGS)
        assert window.settings_page.concurrency_spin.value() == 4
        window.settings_page.concurrency_spin.setValue(3)
        window.switch_page(PAGE_IMAGE)
        assert window.image_page.concurrency_spin.value() == 3

        window.image_page.item_model.set_items(
            [
                ImageTaskItem(
                    id=1,
                    task_id="t1",
                    src_path="a.png",
                    dst_path="a_out.png",
                    status=ImageItemStatus.PROCESSING,
                ),
                ImageTaskItem(
                    id=2,
                    task_id="t1",
                    src_path="b.png",
                    dst_path="b_out.png",
                    status=ImageItemStatus.PROCESSING,
                ),
            ]
        )
        window.image_page._sync_empty_states()
        assert "2" in window.image_page.items_header.text()

        # Live language switching updates Settings, Image, Video, About, and table headers
        # immediately without requiring a restart.
        en_idx = window.settings_page.language_combo.findData("en_US")
        assert en_idx >= 0
        window.settings_page.language_combo.setCurrentIndex(en_idx)
        assert window.settings_page._engine_box.title() == "Concurrency & Engine"
        assert window.image_page.start_btn.text() == "Start"
        assert window.video_page.add_task_btn.text() == "Add Video Job"
        assert window.about_page._license_box.title() == "Open Source Licenses"
        assert window.about_page.about_qt_btn.text() == "About Qt"
        assert window.about_page._update_box.title() == "Updates"
        lic_dlg = window.about_page.create_licenses_dialog()
        qtbot.addWidget(lic_dlg)
        assert lic_dlg.tabs.count() == 3
        assert "LGPL" in lic_dlg.editors[0].toPlainText()
        assert "GNU LESSER GENERAL PUBLIC LICENSE" in lic_dlg.editors[1].toPlainText()
        assert "GNU GENERAL PUBLIC LICENSE" in lic_dlg.editors[2].toPlainText()
        assert window.image_page.task_model.headerData(0, Qt.Orientation.Horizontal) == "Task Name"

        zh_idx = window.settings_page.language_combo.findData("zh_CN")
        assert zh_idx >= 0
        window.settings_page.language_combo.setCurrentIndex(zh_idx)
        assert window.settings_page._engine_box.title() == "并发与引擎参数"
        assert window.image_page.start_btn.text() == "开始"
    finally:
        scheduler.shutdown()
        repo.close()


def test_custom_model_dialog_defaults_to_realesrgan(qtbot: Any) -> None:
    from sr_gui.domain.models import CustomModelSpec
    from sr_gui.ui.pages.custom_model_dialog import CustomModelDialog

    new_dlg = CustomModelDialog()
    qtbot.addWidget(new_dlg)
    assert new_dlg.engine_combo.currentData() == "realesrgan"

    edit_spec = CustomModelSpec(
        id="c1",
        display_name="MyCugan",
        model_dir="/tmp",
        file_name="m",
        engine="realcugan",
        scale=2,
    )
    edit_dlg = CustomModelDialog(existing=edit_spec)
    qtbot.addWidget(edit_dlg)
    assert edit_dlg.engine_combo.currentData() == "realcugan"
