"""Comparison & video playback page integrating images, animations, dual videos, and libmpv."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Literal

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.compare_service import CompareLoadedPair, CompareService
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.video_playback_controller import VideoTickResult
from sr_gui.domain.compare import PlaybackState, SingleVideoEngineKind
from sr_gui.domain.errors import DomainError, EngineBusyError
from sr_gui.domain.jobs import (
    SUPPORTED_VIDEO_INPUT_EXTENSIONS,
    ImageTaskItem,
    VideoTask,
)
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.model_selector import ModelSelectorButton
from sr_gui.ui.components.mpv_player_widget import MpvPlayerWidget
from sr_gui.ui.components.qt_audio_sink import QtAudioSinkAdapter
from sr_gui.ui.pages.compare_canvas import CompareCanvas, MasterFrameClock

_PlaybackBackend = Literal["none", "image_static", "image_anim", "video_pipe", "video_mpv"]
_IMAGE_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".avif", ".bmp", ".gif", ".apng", ".jxl"}
)
_VIDEO_EXTS: frozenset[str] = frozenset(SUPPORTED_VIDEO_INPUT_EXTENSIONS)
_IMAGE_FILE_FILTER = (
    "Images (*.png *.jpg *.jpeg *.webp *.avif *.bmp *.gif *.apng *.jxl);;All Files (*.*)"
)
_VIDEO_FILE_FILTER = (
    f"Videos ({' '.join(f'*{ext}' for ext in SUPPORTED_VIDEO_INPUT_EXTENSIONS)});;All Files (*.*)"
)
_SLIDER_RESOLUTION = 1000


def _format_timecode(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class ComparePage(QWidget):
    """Before/after image & video comparison page with single-video 4K120 playback."""

    open_models_requested = Signal()
    _async_open_finished = Signal(int, object, str)
    _async_seek_finished = Signal(object)
    _async_fullres_finished = Signal(object)

    def __init__(
        self,
        compare_service: CompareService,
        model_catalog: ModelCatalogService,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

        self._compare_service = compare_service
        self._model_catalog = model_catalog
        self._active_pair: CompareLoadedPair | None = None
        self._backend: _PlaybackBackend = "none"
        self._open_revision = 0
        self._audio_sink = QtAudioSinkAdapter(self)
        self._mpv_widget: MpvPlayerWidget | None = None
        self._mpv_duration_s = 0.0
        self._mpv_meta: tuple[int, int, float] = (0, 0, 0.0)
        self._dragging_slider = False
        self._muted = False
        self._volume = 1.0

        self._video_timer = QTimer(self)
        self._video_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._video_timer.setInterval(8)
        self._video_timer.timeout.connect(self._on_video_tick)

        self._fullres_debounce = QTimer(self)
        self._fullres_debounce.setSingleShot(True)
        self._fullres_debounce.setInterval(120)
        self._fullres_debounce.timeout.connect(self._trigger_fullres_upgrade)

        self._async_open_finished.connect(
            self._on_async_open_finished, Qt.ConnectionType.QueuedConnection
        )
        self._async_seek_finished.connect(
            self._on_async_seek_finished, Qt.ConnectionType.QueuedConnection
        )
        self._async_fullres_finished.connect(
            self._on_async_fullres_finished, Qt.ConnectionType.QueuedConnection
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ---- Top toolbar ----
        toolbar_card = QFrame(self)
        toolbar_card.setProperty("role", "card")
        toolbar = QHBoxLayout(toolbar_card)
        toolbar.setContentsMargins(12, 8, 12, 8)
        toolbar.setSpacing(8)
        self._model_label = QLabel(self.tr("模型"), toolbar_card)
        self.model_selector = ModelSelectorButton(for_video=False, parent=toolbar_card)
        self.model_selector.setMinimumWidth(180)
        self.model_selector.setMaximumWidth(340)
        self.model_selector.open_models_requested.connect(self.open_models_requested.emit)
        self._scale_label = QLabel(self.tr("倍率"), toolbar_card)
        self.scale_spin = QDoubleSpinBox(toolbar_card)
        self.scale_spin.setRange(0.5, 8.0)
        self.scale_spin.setSingleStep(0.5)
        self.scale_spin.setValue(2.0)
        self.scale_spin.setMaximumWidth(86)
        self.tta_check = QCheckBox("TTA", toolbar_card)

        self.open_video_btn = QPushButton(self.tr("打开视频"), toolbar_card)
        self._video_menu = QMenu(self.open_video_btn)
        self._open_single_video_action = self._video_menu.addAction(self.tr("播放单视频"))
        self._open_single_video_action.triggered.connect(self._on_open_single_video_dialog)
        self._open_video_pair_action = self._video_menu.addAction(self.tr("双视频对比"))
        self._open_video_pair_action.triggered.connect(self._on_open_video_pair_dialog)
        self.open_video_btn.setMenu(self._video_menu)

        self.manual_pair_btn = QPushButton(self.tr("手动对图"), toolbar_card)
        self.manual_pair_btn.clicked.connect(self._on_manual_pair)
        self.save_as_btn = QPushButton(self.tr("另存为"), toolbar_card)
        self.save_as_btn.setEnabled(False)
        self.save_as_btn.clicked.connect(self._on_save_as)
        self.quick_run_btn = QPushButton(self.tr("快速试跑"), toolbar_card)
        self.quick_run_btn.setProperty("role", "primary")
        self.quick_run_btn.clicked.connect(self._on_quick_run)

        toolbar.addWidget(self._model_label)
        toolbar.addWidget(self.model_selector, 1)
        toolbar.addWidget(self._scale_label)
        toolbar.addWidget(self.scale_spin)
        toolbar.addWidget(self.tta_check)
        toolbar.addStretch(1)
        toolbar.addWidget(self.open_video_btn)
        toolbar.addWidget(self.manual_pair_btn)
        toolbar.addWidget(self.save_as_btn)
        toolbar.addWidget(self.quick_run_btn)
        layout.addWidget(toolbar_card)

        # ---- Main canvas / player stack ----
        self.canvas = CompareCanvas(self)
        self.clock = MasterFrameClock(self)
        self.canvas.toggle_play_requested.connect(self._on_toggle_play)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.clock.frame_changed.connect(self._on_clock_frame)
        self.clock.playing_changed.connect(self._on_playing_changed)

        self.empty_state = EmptyStateWidget(
            "compare",
            self.tr("拖拽图片或视频进行对比与播放"),
            self.tr("支持单图快速试跑、双图/双视频同步分屏对比与单视频播放"),
            primary_text=self.tr("快速试跑"),
            secondary_text=self.tr("手动对图"),
            parent=self,
        )
        self.empty_state.primary_clicked.connect(self._on_quick_run)
        self.empty_state.secondary_clicked.connect(self._on_manual_pair)

        self.canvas_stack = QStackedWidget(self)
        self.canvas_stack.addWidget(self.empty_state)
        self.canvas_stack.addWidget(self.canvas)
        layout.addWidget(self.canvas_stack, 1)

        # ---- Bottom unified playback & view control bar ----
        ctrl_card = QFrame(self)
        ctrl_card.setProperty("role", "card")
        ctrl_outer = QVBoxLayout(ctrl_card)
        ctrl_outer.setContentsMargins(12, 8, 12, 8)
        ctrl_outer.setSpacing(6)

        # Media seek row (strictly LTR even under ar_SA RTL locale)
        self.transport_row = QWidget(ctrl_card)
        self.transport_row.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        seek_layout = QHBoxLayout(self.transport_row)
        seek_layout.setContentsMargins(0, 0, 0, 0)
        seek_layout.setSpacing(8)
        self.time_label = QLabel("00:00 / 00:00", self.transport_row)
        self.time_label.setProperty("role", "tag")
        self.seek_slider = QSlider(Qt.Orientation.Horizontal, self.transport_row)
        self.seek_slider.setRange(0, _SLIDER_RESOLUTION)
        self.seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self.seek_slider.sliderMoved.connect(self._on_seek_moved)
        self.seek_slider.sliderReleased.connect(self._on_seek_released)
        self.mute_btn = QPushButton(self.tr("静音"), self.transport_row)
        self.mute_btn.setCheckable(True)
        self.mute_btn.toggled.connect(self._on_mute_toggled)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal, self.transport_row)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(100)
        self.volume_slider.setFixedWidth(86)
        self.volume_slider.valueChanged.connect(self._on_volume_changed)
        seek_layout.addWidget(self.time_label)
        seek_layout.addWidget(self.seek_slider, 1)
        seek_layout.addWidget(self.mute_btn)
        seek_layout.addWidget(self.volume_slider)
        ctrl_outer.addWidget(self.transport_row)

        # Button & status row
        ctrl_bar = QHBoxLayout()
        ctrl_bar.setSpacing(8)
        self.transport_buttons = QWidget(ctrl_card)
        self.transport_buttons.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        tb_layout = QHBoxLayout(self.transport_buttons)
        tb_layout.setContentsMargins(0, 0, 0, 0)
        tb_layout.setSpacing(8)
        self.play_btn = QPushButton(self.tr("播放"), self.transport_buttons)
        self.play_btn.clicked.connect(self._on_toggle_play)
        self.prev_btn = QPushButton(self.tr("上一帧"), self.transport_buttons)
        self.prev_btn.clicked.connect(self._on_step_prev)
        self.next_btn = QPushButton(self.tr("下一帧"), self.transport_buttons)
        self.next_btn.clicked.connect(self._on_step_next)
        tb_layout.addWidget(self.play_btn)
        tb_layout.addWidget(self.prev_btn)
        tb_layout.addWidget(self.next_btn)

        self.flip_btn = QPushButton(self.tr("切换原图/结果 (T)"), ctrl_card)
        self.flip_btn.clicked.connect(self.canvas.toggle_before_after)
        self.reset_view_btn = QPushButton(self.tr("重置缩放"), ctrl_card)
        self.reset_view_btn.clicked.connect(self.canvas.reset_view)
        self.frame_label = QLabel("0/0", ctrl_card)
        self.frame_label.setProperty("role", "tag")
        self.engine_badge = QLabel("", ctrl_card)
        self.engine_badge.setProperty("role", "tag")
        self.engine_badge.setVisible(False)
        self.mismatch_label = QLabel(self.tr("双侧帧数不等，已钳制到较短序列"), ctrl_card)
        self.mismatch_label.setProperty("status", "warn")
        self.mismatch_label.setVisible(False)
        self.loading_label = QLabel("", ctrl_card)
        self.loading_label.setProperty("role", "secondary")
        self.loading_label.setVisible(False)
        self.info_label = QLabel("", ctrl_card)
        self.info_label.setProperty("role", "secondary")

        ctrl_bar.addWidget(self.transport_buttons)
        for widget in (
            self.flip_btn,
            self.reset_view_btn,
            self.frame_label,
            self.engine_badge,
            self.mismatch_label,
            self.loading_label,
        ):
            ctrl_bar.addWidget(widget)
        ctrl_bar.addStretch(1)
        ctrl_bar.addWidget(self.info_label)
        ctrl_outer.addLayout(ctrl_bar)
        layout.addWidget(ctrl_card)

        # Window-level shortcuts so native libmpv wid cannot steal Space/Left/Right/T.
        self._shortcut_play = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._shortcut_play.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_play.activated.connect(self._on_toggle_play)

        self._shortcut_prev = QShortcut(QKeySequence(Qt.Key.Key_Left), self)
        self._shortcut_prev.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_prev.activated.connect(self._on_step_prev)

        self._shortcut_next = QShortcut(QKeySequence(Qt.Key.Key_Right), self)
        self._shortcut_next.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_next.activated.connect(self._on_step_next)

        self._shortcut_flip = QShortcut(QKeySequence(Qt.Key.Key_T), self)
        self._shortcut_flip.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._shortcut_flip.activated.connect(self._on_flip_shortcut)

        self._sync_controls()
        self.refresh_models()

    @property
    def active_backend(self) -> _PlaybackBackend:
        """Return the currently active compare/playback backend identifier."""
        return self._backend

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to empty state, canvas, and model selector."""
        self.empty_state.set_theme(effective_theme)
        self.canvas.set_theme(effective_theme)
        self.model_selector.set_theme(effective_theme)

    def retranslate_ui(self) -> None:
        """Refresh all translated labels across the comparison page."""
        self.model_selector.retranslate_ui()
        self._model_label.setText(self.tr("模型"))
        self._scale_label.setText(self.tr("倍率"))
        self.open_video_btn.setText(self.tr("打开视频"))
        self._open_single_video_action.setText(self.tr("播放单视频"))
        self._open_video_pair_action.setText(self.tr("双视频对比"))
        self.manual_pair_btn.setText(self.tr("手动对图"))
        self.save_as_btn.setText(self.tr("另存为"))
        self.quick_run_btn.setText(self.tr("快速试跑"))
        self.empty_state.set_content(
            title=self.tr("拖拽图片或视频进行对比与播放"),
            subtitle=self.tr("支持单图快速试跑、双图/双视频同步分屏对比与单视频播放"),
            primary_text=self.tr("快速试跑"),
            secondary_text=self.tr("手动对图"),
        )
        playing = self._is_currently_playing()
        self.play_btn.setText(self.tr("暂停") if playing else self.tr("播放"))
        self.prev_btn.setText(self.tr("上一帧"))
        self.next_btn.setText(self.tr("下一帧"))
        self.mute_btn.setText(self.tr("取消静音") if self._muted else self.tr("静音"))
        self.flip_btn.setText(self.tr("切换原图/结果 (T)"))
        self.reset_view_btn.setText(self.tr("重置缩放"))
        self._refresh_mismatch_and_badge()

    def _is_currently_playing(self) -> bool:
        if self._backend == "image_anim":
            return self.clock.is_playing
        if self._backend == "video_pipe":
            ctrl = self._active_pair.video_controller if self._active_pair is not None else None
            return bool(ctrl is not None and ctrl.is_playing)
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            return self._mpv_widget.is_playing
        return False

    def _stop_active_playback(self) -> None:
        self._video_timer.stop()
        self._fullres_debounce.stop()
        self.clock.pause()
        if self._mpv_widget is not None:
            self._mpv_widget.stop()
        if self._active_pair is not None and self._active_pair.video_controller is not None:
            self._active_pair.video_controller.close()

    def pause_playback(self) -> None:
        """Pause any active animation, FFmpeg pipe, or libmpv playback cleanly."""
        self._fullres_debounce.stop()
        if self._backend == "image_anim":
            self.clock.pause()
        elif self._backend == "video_pipe":
            self._video_timer.stop()
            ctrl = self._active_pair.video_controller if self._active_pair is not None else None
            if ctrl is not None:
                ctrl.pause()
            self._on_playing_changed(False)
        elif self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.pause()
            self._on_playing_changed(False)

    def shutdown(self) -> None:
        """Release libmpv handle, audio sink, and active compare buffers before exit."""
        self._open_revision += 1
        self._video_timer.stop()
        self._fullres_debounce.stop()
        self.clock.pause()
        if self._mpv_widget is not None:
            self._mpv_widget.shutdown()
            self._mpv_widget = None
        self._audio_sink.stop()
        self._compare_service.close_active()
        self._active_pair = None
        self._backend = "none"

    def _refresh_mismatch_and_badge(self) -> None:
        if self._active_pair is None:
            self.mismatch_label.setVisible(False)
            self.engine_badge.setVisible(False)
            return
        s = self._active_pair.session
        if s.timeline is not None:
            self.mismatch_label.setText(self.tr("双侧帧数不等，已钳制到较短序列"))
            self.mismatch_label.setVisible(s.timeline.frame_count_mismatch)
            self.engine_badge.setVisible(False)
        elif s.video_timeline is not None:
            vt = s.video_timeline
            if vt.duration_mismatch:
                self.mismatch_label.setText(self.tr("双侧时长不等，已按较短视频截齐"))
                self.mismatch_label.setVisible(True)
            elif vt.fps_mismatch:
                self.mismatch_label.setText(self.tr("双侧帧率不等，已按统一帧率对齐"))
                self.mismatch_label.setVisible(True)
            else:
                self.mismatch_label.setVisible(False)

            if self._backend == "video_mpv":
                self.engine_badge.setText(self.tr("4K120 硬件直出 (libmpv)"))
                self.engine_badge.setProperty("status", "ok")
                self.engine_badge.setVisible(True)
            elif s.is_single_view:
                self.engine_badge.setText(self.tr("FFmpeg 预览模式"))
                self.engine_badge.setProperty("status", "")
                self.engine_badge.setVisible(True)
            else:
                self.engine_badge.setVisible(False)
        else:
            self.mismatch_label.setVisible(False)
            self.engine_badge.setVisible(False)

    def _sync_controls(self) -> None:
        has_pair = self._backend != "none"
        is_anim = self._backend == "image_anim"
        is_video = self._backend in ("video_pipe", "video_mpv")
        is_single = bool(self._active_pair is not None and self._active_pair.session.is_single_view)

        if not has_pair:
            self.canvas_stack.setCurrentWidget(self.empty_state)
        elif self._backend == "video_mpv" and self._mpv_widget is not None:
            self.canvas_stack.setCurrentWidget(self._mpv_widget)
        else:
            self.canvas_stack.setCurrentWidget(self.canvas)

        self.transport_row.setVisible(is_video)
        show_transport = is_anim or is_video
        self.transport_buttons.setVisible(show_transport)
        for btn in (self.play_btn, self.prev_btn, self.next_btn):
            btn.setVisible(show_transport)
            btn.setEnabled(show_transport)
        self.frame_label.setVisible(is_anim or self._backend == "video_pipe")
        self.flip_btn.setVisible(has_pair and not is_single)
        self.flip_btn.setEnabled(has_pair and not is_single)
        self.reset_view_btn.setVisible(has_pair and self._backend != "video_mpv")
        self.reset_view_btn.setEnabled(has_pair and self._backend != "video_mpv")

        has_audio = self._backend == "video_mpv" or bool(
            self._active_pair is not None
            and self._active_pair.video_controller is not None
            and self._active_pair.video_controller.has_audio
        )
        self.mute_btn.setEnabled(has_audio)
        self.volume_slider.setEnabled(has_audio)

        self._refresh_mismatch_and_badge()
        self._update_info_label(self.canvas.zoom)

    def _update_info_label(self, zoom: float) -> None:
        if self._active_pair is None:
            self.info_label.setText("")
            return
        s = self._active_pair.session
        pct = int(round(zoom * 100.0))
        if s.is_single_view:
            w = (
                self._mpv_meta[0]
                if self._backend == "video_mpv" and self._mpv_meta[0] > 0
                else s.before.width
            )
            h = (
                self._mpv_meta[1]
                if self._backend == "video_mpv" and self._mpv_meta[1] > 0
                else s.before.height
            )
            fps = (
                self._mpv_meta[2]
                if self._backend == "video_mpv" and self._mpv_meta[2] > 0
                else (s.video_timeline.before.fps if s.video_timeline is not None else 0.0)
            )
            dims = f"{w}×{h}" if w > 0 and h > 0 else s.before.label
            fps_part = f" · {fps:.2f} fps" if fps > 0 else ""
            zoom_part = "" if self._backend == "video_mpv" else f" · {pct}%"
            self.info_label.setText(f"{dims}{fps_part}{zoom_part}")
            return
        self.info_label.setText(
            f"{s.before.width}×{s.before.height} → {s.after.width}×{s.after.height} · {pct}%"
        )

    def _on_zoom_changed(self, zoom: float) -> None:
        self._update_info_label(zoom)

    def refresh_models(self) -> None:
        """Populate model selector for single-image quick runs."""
        self.model_selector.set_models(self._model_catalog.list_models(for_video=False))

    def set_busy(self, busy: bool) -> None:
        """Disable single-image quick-run while a batch queue job holds the engine lease."""
        self.quick_run_btn.setEnabled(not busy)
        self.empty_state.primary_btn.setEnabled(not busy)
        tip = self.tr("请先暂停当前任务") if busy else ""
        self.quick_run_btn.setToolTip(tip)

    def _ensure_mpv_widget(self, library_path: str) -> MpvPlayerWidget:
        if self._mpv_widget is not None:
            return self._mpv_widget
        widget = MpvPlayerWidget(library_path, self)
        widget.file_loaded.connect(self._on_mpv_file_loaded)
        widget.position_changed.connect(self._on_mpv_position_changed)
        widget.duration_changed.connect(self._on_mpv_duration_changed)
        widget.playing_changed.connect(self._on_playing_changed)
        widget.eof_reached.connect(self._on_mpv_eof)
        widget.backend_failed.connect(self._on_mpv_backend_failed)
        self.canvas_stack.addWidget(widget)
        self._mpv_widget = widget
        return widget

    def load_pair(self, pair: CompareLoadedPair) -> None:
        """Attach a decoded image, animation, or video session to the active viewer."""
        self._stop_active_playback()
        self._active_pair = pair
        self._mpv_meta = (0, 0, 0.0)
        self._mpv_duration_s = 0.0
        self.save_as_btn.setEnabled(pair.after_bytes is not None)
        self.loading_label.setVisible(False)

        s = pair.session
        if s.video_timeline is not None and s.single_engine == SingleVideoEngineKind.LIBMPV:
            self._backend = "video_mpv"
            self.clock.set_timeline(None)
            self._mpv_duration_s = s.video_timeline.duration_s
            mpv = self._ensure_mpv_widget(pair.libmpv_library_path)
            mpv.set_volume(self._volume)
            mpv.set_muted(self._muted)
            mpv.load_file(s.video_timeline.before.path, autoplay=False)
            self._update_video_time_ui(0.0, self._mpv_duration_s)
            self._on_playing_changed(False)
            self._sync_controls()
            return

        if s.video_timeline is not None and pair.video_controller is not None:
            self._backend = "video_pipe"
            self.clock.set_timeline(None)
            ctrl = pair.video_controller
            ctrl.set_volume(self._volume)
            ctrl.set_muted(self._muted)
            self.canvas.set_session(s, pair.before_frame, pair.after_frame)
            self._update_video_time_ui(ctrl.current_time_s, s.video_timeline.duration_s)
            self._update_video_frame_label(ctrl.current_frame_index, s.video_timeline.total_frames)
            self._on_playing_changed(False)
            self._sync_controls()
            self._fullres_debounce.start()
            return

        # Static or animated image pair
        self.canvas.set_session(s, pair.before_frame, pair.after_frame)
        timeline = s.timeline
        self.clock.set_timeline(timeline)
        is_anim = timeline is not None and timeline.effective_frame_count > 1
        self._backend = "image_anim" if is_anim else "image_static"
        self._on_playing_changed(False)
        self._update_frame_label(0)
        self._sync_controls()

    def _run_async_open(self, opener: Any) -> None:
        self._open_revision += 1
        rev = self._open_revision
        self.pause_playback()
        self.loading_label.setText(self.tr("正在加载视频..."))
        self.loading_label.setVisible(True)

        def _worker() -> None:
            try:
                pair = opener()
                self._async_open_finished.emit(rev, pair, "")
            except Exception as exc:
                self._async_open_finished.emit(rev, None, str(exc))

        threading.Thread(target=_worker, name=f"sr-cmp-open-{rev}", daemon=True).start()

    def _on_async_open_finished(self, rev: int, pair: object, error: str) -> None:
        if rev != self._open_revision:
            if isinstance(pair, CompareLoadedPair):
                pair.close()
            return
        self.loading_label.setVisible(False)
        if error or not isinstance(pair, CompareLoadedPair):
            QMessageBox.warning(self, self.tr("打开视频失败"), error or self.tr("未知错误"))
            return
        self.load_pair(pair)

    def open_batch_item(self, item: ImageTaskItem, model_name: str = "") -> None:
        """Load Entry A from a completed batch image item."""
        try:
            pair = self._compare_service.open_batch_item(item, model_name=model_name)
        except Exception as exc:
            QMessageBox.warning(self, self.tr("解码失败"), str(exc))
            return
        self.load_pair(pair)

    def open_video_task(self, task: VideoTask, model_name: str = "") -> None:
        """Asynchronously load a completed ``VideoTask`` for dual-video comparison."""
        self._run_async_open(
            lambda: self._compare_service.open_video_task(
                task,
                model_name=model_name,
                audio_sink=self._audio_sink,
            )
        )

    def open_video_pair(self, before_path: str | Path, after_path: str | Path) -> None:
        """Asynchronously load two local videos for synchronized comparison."""
        self._run_async_open(
            lambda: self._compare_service.open_video_pair(
                before_path,
                after_path,
                audio_sink=self._audio_sink,
            )
        )

    def open_single_video(
        self,
        video_path: str | Path,
        title: str = "",
        *,
        prefer_libmpv: bool = True,
    ) -> None:
        """Asynchronously open a single video using libmpv (4K120) or FFmpeg fallback."""
        self._run_async_open(
            lambda: self._compare_service.open_single_video(
                video_path,
                title=title,
                audio_sink=self._audio_sink,
                prefer_libmpv=prefer_libmpv,
            )
        )

    def _on_mpv_backend_failed(self, error: str) -> None:
        pair = self._active_pair
        if pair is None or pair.session.video_timeline is None:
            return
        video_path = pair.session.video_timeline.before.path
        title = pair.session.before.label
        if self._mpv_widget is not None:
            self.canvas_stack.removeWidget(self._mpv_widget)
            self._mpv_widget.deleteLater()
            self._mpv_widget = None
        self._backend = "none"
        self.loading_label.setText(self.tr("libmpv 回退至 FFmpeg 预览..."))
        self.loading_label.setVisible(True)
        # Gracefully fall back to external FFmpeg pipe single-video playback.
        self.open_single_video(video_path, title=title, prefer_libmpv=False)

    def _on_mpv_file_loaded(self, width: int, height: int, fps: float, duration_s: float) -> None:
        self._mpv_meta = (width, height, fps)
        if duration_s > 0.0:
            self._mpv_duration_s = duration_s
        self._update_video_time_ui(0.0, self._mpv_duration_s)
        self._update_info_label(1.0)

    def _on_mpv_position_changed(self, pos_s: float) -> None:
        if not self._dragging_slider:
            self._update_video_time_ui(pos_s, self._mpv_duration_s)

    def _on_mpv_duration_changed(self, dur_s: float) -> None:
        self._mpv_duration_s = dur_s
        pos = self._mpv_widget.position_s if self._mpv_widget is not None else 0.0
        if not self._dragging_slider:
            self._update_video_time_ui(pos, dur_s)

    def _on_mpv_eof(self) -> None:
        self._on_playing_changed(False)

    def _on_toggle_play(self) -> None:
        if self._backend == "image_anim":
            self.clock.toggle_play()
            return
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.toggle_play()
            return
        if self._backend == "video_pipe":
            ctrl = self._active_pair.video_controller if self._active_pair is not None else None
            if ctrl is None:
                return
            if ctrl.is_playing:
                ctrl.pause()
                self._video_timer.stop()
                self._on_playing_changed(False)
                self._fullres_debounce.start()
            else:
                self._fullres_debounce.stop()
                if ctrl.state == PlaybackState.ENDED:
                    self._request_pipe_seek(0, autoplay=True)
                    return
                ctrl.play()
                self._video_timer.start()
                self._on_playing_changed(True)

    def _on_flip_shortcut(self) -> None:
        if self._backend in ("image_static", "image_anim", "video_pipe"):
            self.canvas.toggle_before_after()

    def _on_step_next(self) -> None:
        if self._backend == "image_anim":
            self.clock.step_next()
            return
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.step_next()
            return
        if self._backend == "video_pipe":
            ctrl = self._active_pair.video_controller if self._active_pair is not None else None
            if ctrl is None:
                return
            self._video_timer.stop()
            self._fullres_debounce.stop()
            res = ctrl.step_next()
            self._on_playing_changed(False)
            if res is not None and res.before_frame is not None:
                self.canvas.update_frames(
                    res.before_frame, res.after_frame, is_full_res=res.is_full_res
                )
                self._update_video_time_ui(res.pts_s, ctrl.timeline.duration_s)
                self._update_video_frame_label(res.frame_index, ctrl.timeline.total_frames)
                self._fullres_debounce.start()

    def _on_step_prev(self) -> None:
        if self._backend == "image_anim":
            self.clock.step_prev()
            return
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.step_prev()
            return
        if self._backend == "video_pipe":
            ctrl = self._active_pair.video_controller if self._active_pair is not None else None
            if ctrl is None:
                return
            self._video_timer.stop()
            self._fullres_debounce.stop()
            self._on_playing_changed(False)
            res = ctrl.request_step_prev(on_complete=lambda r: self._async_seek_finished.emit(r))
            if res is not None and res.before_frame is not None:
                self.canvas.update_frames(
                    res.before_frame, res.after_frame, is_full_res=res.is_full_res
                )
                self._update_video_time_ui(res.pts_s, ctrl.timeline.duration_s)
                self._update_video_frame_label(res.frame_index, ctrl.timeline.total_frames)
                self._fullres_debounce.start()

    def _on_video_tick(self) -> None:
        if self._backend != "video_pipe" or self._active_pair is None:
            self._video_timer.stop()
            return
        ctrl = self._active_pair.video_controller
        if ctrl is None:
            self._video_timer.stop()
            return
        res = ctrl.tick()
        if res is None:
            return
        if res.before_frame is not None:
            self.canvas.update_frames(
                res.before_frame, res.after_frame, is_full_res=res.is_full_res
            )
            if not self._dragging_slider:
                self._update_video_time_ui(res.pts_s, ctrl.timeline.duration_s)
            self._update_video_frame_label(res.frame_index, ctrl.timeline.total_frames)
        if res.state in (PlaybackState.ENDED, PlaybackState.ERROR):
            self._video_timer.stop()
            self._on_playing_changed(False)
            if res.error:
                QMessageBox.warning(self, self.tr("播放中断"), res.error)

    def _request_pipe_seek(self, target_frame: int, *, autoplay: bool = False) -> None:
        ctrl = self._active_pair.video_controller if self._active_pair is not None else None
        if ctrl is None:
            return
        self._fullres_debounce.stop()
        if autoplay:
            ctrl._resume_after_seek = True
        ctrl.request_seek(
            target_frame,
            on_complete=lambda r: self._async_seek_finished.emit(r),
        )

    def _on_async_seek_finished(self, result: object) -> None:
        if not isinstance(result, VideoTickResult) or self._backend != "video_pipe":
            return
        ctrl = self._active_pair.video_controller if self._active_pair is not None else None
        if ctrl is None or not ctrl.apply_seek_result(result):
            return
        if result.before_frame is not None:
            self.canvas.update_frames(
                result.before_frame, result.after_frame, is_full_res=result.is_full_res
            )
        self._update_video_time_ui(result.pts_s, ctrl.timeline.duration_s)
        self._update_video_frame_label(result.frame_index, ctrl.timeline.total_frames)
        if ctrl.is_playing:
            self._video_timer.start()
            self._on_playing_changed(True)
        else:
            self._video_timer.stop()
            self._on_playing_changed(False)
            if result.before_frame is not None:
                self._fullres_debounce.start()

    def _trigger_fullres_upgrade(self) -> None:
        if self._backend != "video_pipe" or self._active_pair is None:
            return
        ctrl = self._active_pair.video_controller
        if ctrl is None or ctrl.state != PlaybackState.PAUSED:
            return
        ctrl.request_fullres_upgrade(on_ready=lambda r: self._async_fullres_finished.emit(r))

    def _on_async_fullres_finished(self, result: object) -> None:
        if not isinstance(result, VideoTickResult) or self._backend != "video_pipe":
            return
        ctrl = self._active_pair.video_controller if self._active_pair is not None else None
        if ctrl is None or not ctrl.is_upgrade_current(result.revision):
            return
        if result.before_frame is not None:
            self.canvas.update_frames(result.before_frame, result.after_frame, is_full_res=True)

    def _active_video_duration(self) -> float:
        if self._backend == "video_mpv":
            return self._mpv_duration_s
        if self._backend == "video_pipe" and self._active_pair is not None:
            vt = self._active_pair.session.video_timeline
            return vt.duration_s if vt is not None else 0.0
        return 0.0

    def _on_seek_pressed(self) -> None:
        self._dragging_slider = True

    def _on_seek_moved(self, value: int) -> None:
        dur = self._active_video_duration()
        preview_s = (float(value) / float(_SLIDER_RESOLUTION)) * dur if dur > 0.0 else 0.0
        self.time_label.setText(f"{_format_timecode(preview_s)} / {_format_timecode(dur)}")

    def _on_seek_released(self) -> None:
        self._dragging_slider = False
        dur = self._active_video_duration()
        target_s = (
            (float(self.seek_slider.value()) / float(_SLIDER_RESOLUTION)) * dur
            if dur > 0.0
            else 0.0
        )
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.seek(target_s)
        elif self._backend == "video_pipe" and self._active_pair is not None:
            vt = self._active_pair.session.video_timeline
            if vt is not None:
                self._request_pipe_seek(vt.seconds_to_frame(target_s))

    def _on_mute_toggled(self, muted: bool) -> None:
        self._muted = bool(muted)
        self.mute_btn.setText(self.tr("取消静音") if self._muted else self.tr("静音"))
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.set_muted(self._muted)
        elif self._backend == "video_pipe" and self._active_pair is not None:
            if self._active_pair.video_controller is not None:
                self._active_pair.video_controller.set_muted(self._muted)

    def _on_volume_changed(self, value: int) -> None:
        self._volume = max(0.0, min(1.0, float(value) / 100.0))
        if self._backend == "video_mpv" and self._mpv_widget is not None:
            self._mpv_widget.set_volume(self._volume)
        elif self._backend == "video_pipe" and self._active_pair is not None:
            if self._active_pair.video_controller is not None:
                self._active_pair.video_controller.set_volume(self._volume)

    def _update_video_time_ui(self, pos_s: float, dur_s: float) -> None:
        self.time_label.setText(f"{_format_timecode(pos_s)} / {_format_timecode(dur_s)}")
        if not self._dragging_slider:
            ratio = (pos_s / dur_s) if dur_s > 0.0 else 0.0
            val = max(0, min(_SLIDER_RESOLUTION, int(round(ratio * _SLIDER_RESOLUTION))))
            self.seek_slider.blockSignals(True)
            self.seek_slider.setValue(val)
            self.seek_slider.blockSignals(False)

    def _update_video_frame_label(self, index: int, total: int) -> None:
        self.frame_label.setText(f"{index + 1 if total else 0}/{total}")

    def _on_quick_run(self) -> None:
        model_key = self.model_selector.selected_model_key()
        if not model_key:
            QMessageBox.warning(self, self.tr("提示"), self.tr("请先选择模型"))
            return
        src, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("选择试跑样图"),
            "",
            _IMAGE_FILE_FILTER,
        )
        if not src:
            return
        try:
            pair = self._compare_service.run_quick_compare(
                src,
                model_key=str(model_key),
                tta=self.tta_check.isChecked(),
                scale=float(self.scale_spin.value()),
            )
        except EngineBusyError:
            QMessageBox.warning(self, self.tr("引擎忙"), self.tr("请先暂停当前任务"))
            return
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("试跑失败"), str(exc))
            return
        self.load_pair(pair)

    def _on_save_as(self) -> None:
        if self._active_pair is None or self._active_pair.after_bytes is None:
            return
        fmt = self._active_pair.after_format or "png"
        dst, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("另存为"),
            f"preview.{fmt}",
            f"Image (*.{fmt});;All Files (*.*)",
        )
        if not dst:
            return
        try:
            self._compare_service.save_quick_result(dst)
        except DomainError as exc:
            QMessageBox.warning(self, self.tr("保存失败"), str(exc))

    def _on_manual_pair(self) -> None:
        before, _ = QFileDialog.getOpenFileName(self, self.tr("选择原图"), "", _IMAGE_FILE_FILTER)
        if not before:
            return
        after, _ = QFileDialog.getOpenFileName(self, self.tr("选择对比图"), "", _IMAGE_FILE_FILTER)
        if not after:
            return
        try:
            pair = self._compare_service.open_manual_pair(before, after)
        except Exception as exc:
            QMessageBox.warning(self, self.tr("解码失败"), str(exc))
            return
        self.load_pair(pair)

    def _on_open_single_video_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.tr("选择视频文件"), "", _VIDEO_FILE_FILTER)
        if path:
            self.open_single_video(path)

    def _on_open_video_pair_dialog(self) -> None:
        before, _ = QFileDialog.getOpenFileName(self, self.tr("选择原视频"), "", _VIDEO_FILE_FILTER)
        if not before:
            return
        after, _ = QFileDialog.getOpenFileName(
            self, self.tr("选择对比视频"), "", _VIDEO_FILE_FILTER
        )
        if not after:
            return
        self.open_video_pair(before, after)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        """Accept local image or video file drops."""
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            if any(p.is_file() and p.suffix.lower() in (_IMAGE_EXTS | _VIDEO_EXTS) for p in paths):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        """Route dropped images or videos (1/2 videos or 2 images; reject mixed drops)."""
        files = [
            Path(u.toLocalFile())
            for u in event.mimeData().urls()
            if u.isLocalFile() and Path(u.toLocalFile()).is_file()
        ]
        images = [p for p in files if p.suffix.lower() in _IMAGE_EXTS]
        videos = [p for p in files if p.suffix.lower() in _VIDEO_EXTS]
        if images and videos:
            QMessageBox.warning(
                self,
                self.tr("不支持混合对比"),
                self.tr("请勿同时拖入图片和视频文件"),
            )
            event.acceptProposedAction()
            return
        if videos:
            if len(videos) == 1:
                self.open_single_video(videos[0])
            else:
                self.open_video_pair(videos[0], videos[1])
            event.acceptProposedAction()
            return
        if len(images) >= 2:
            try:
                pair = self._compare_service.open_manual_pair(images[0], images[1])
                self.load_pair(pair)
            except Exception as exc:
                QMessageBox.warning(self, self.tr("解码失败"), str(exc))
            event.acceptProposedAction()
            return
        if len(images) == 1:
            QMessageBox.information(
                self,
                self.tr("提示"),
                self.tr("请拖入 2 张图片进行对比，或点击“快速试跑”测试单图"),
            )
            event.acceptProposedAction()
            return
        event.ignore()

    def _on_clock_frame(self, index: int) -> None:
        if self._backend != "image_anim":
            return
        self._update_frame_label(index)
        if self._active_pair is None:
            return
        before_frame = (
            self._active_pair.before_sequence.get_frame(index)
            if self._active_pair.before_sequence is not None
            else self._active_pair.before_frame
        )
        after_frame = (
            self._active_pair.after_sequence.get_frame(index)
            if self._active_pair.after_sequence is not None
            else self._active_pair.after_frame
        )
        self.canvas.update_frames(before_frame, after_frame)

    def _on_playing_changed(self, playing: bool) -> None:
        self.play_btn.setText(self.tr("暂停") if playing else self.tr("播放"))

    def _update_frame_label(self, index: int) -> None:
        timeline = self.clock.timeline
        total = timeline.effective_frame_count if timeline is not None else 0
        self.frame_label.setText(f"{index + 1 if total else 0}/{total}")
