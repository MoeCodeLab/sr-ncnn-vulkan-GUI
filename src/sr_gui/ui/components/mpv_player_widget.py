"""Cross-platform embedded ``libmpv`` widget for single-video 4K@120fps hardware playback."""

from __future__ import annotations

import logging
import sys
import time
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QOpenGLContext
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QVBoxLayout, QWidget

from sr_gui.infra.mpv_loader import (
    MPV_EVENT_END_FILE,
    MPV_EVENT_FILE_LOADED,
    MPV_EVENT_PLAYBACK_RESTART,
    MPV_EVENT_PROPERTY_CHANGE,
    MPV_EVENT_SHUTDOWN,
    MPV_FORMAT_DOUBLE,
    MPV_FORMAT_FLAG,
    MpvClient,
)

logger = logging.getLogger("sr_gui.ui.mpv_player_widget")


def use_opengl_render_backend() -> bool:
    """Return True on platforms where ``mpv_render_context`` must be used instead of ``wid``.

    - Windows & Linux X11 (``xcb``): native ``wid`` + ``vo=gpu-next,gpu``.
    - macOS & Linux Wayland: ``QOpenGLWidget`` + ``mpv_render_context`` (``vo=libmpv``),
      avoiding Qt 6 ``QNSView``/Metal layer clashes and Wayland lack of foreign ``wid``.
    """
    if sys.platform == "darwin":
        return True
    platform_name = (QGuiApplication.platformName() or "").strip().lower()
    return "wayland" in platform_name


class _MpvGlViewport(QOpenGLWidget):
    """OpenGL viewport hosting ``mpv_render_context`` on macOS and Wayland."""

    render_ready = Signal()
    render_failed = Signal(str)
    _gl_update_signal = Signal()

    def __init__(self, client: MpvClient, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._client = client
        self._initialized = False
        self._gl_update_signal.connect(self._on_gl_update, Qt.ConnectionType.QueuedConnection)

    def _on_gl_update(self) -> None:
        if not self._client.is_closed:
            self.update()

    def initializeGL(self) -> None:  # noqa: N802
        """Bind ``mpv_render_context`` to the active Qt OpenGL context."""
        if self._initialized or self._client.is_closed:
            return
        ctx = QOpenGLContext.currentContext()
        if ctx is None:
            self.render_failed.emit("No active OpenGL context for libmpv")
            return

        def _get_proc_addr(name: bytes) -> int:
            current = QOpenGLContext.currentContext()
            if current is None:
                return 0
            addr = current.getProcAddress(name)
            return int(addr) if addr else 0

        try:
            self._client.create_opengl_render_context(
                _get_proc_addr,
                lambda: self._gl_update_signal.emit(),
            )
        except Exception as exc:
            self.render_failed.emit(str(exc))
            return
        self._initialized = True
        self.render_ready.emit()

    def paintGL(self) -> None:  # noqa: N802
        """Render the current video frame into Qt's default framebuffer."""
        if not self._initialized or self._client.is_closed:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        self._client.render_opengl(int(self.defaultFramebufferObject()), w, h)

    def cleanup_gl(self) -> None:
        """Free ``mpv_render_context`` while the OpenGL context is current."""
        if not self._initialized:
            return
        self._initialized = False
        try:
            self.makeCurrent()
            self._client.free_render_context()
            self.doneCurrent()
        except Exception:
            self._client.free_render_context()


class MpvPlayerWidget(QWidget):
    """Embedded ``libmpv`` v2 single-video 4K@120fps player widget."""

    file_loaded = Signal(int, int, float, float)  # width, height, fps, duration_s
    position_changed = Signal(float)
    duration_changed = Signal(float)
    playing_changed = Signal(bool)
    eof_reached = Signal()
    backend_failed = Signal(str)
    _wakeup_signal = Signal()

    def __init__(self, library_path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._library_path = library_path
        self._client: MpvClient | None = None
        self._gl_viewport: _MpvGlViewport | None = None
        self._native_surface: QWidget | None = None
        self._pending_file: str | None = None
        self._is_playing = False
        self._duration_s = 0.0
        self._position_s = 0.0
        self._last_pos_emit_mono = 0.0
        self._step_prev_pending = False
        self._step_prev_guard = QTimer(self)
        self._step_prev_guard.setSingleShot(True)
        self._step_prev_guard.timeout.connect(self._clear_step_prev_guard)
        self._shutdown_done = False

        self.setMinimumSize(320, 240)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self._wakeup_signal.connect(self._drain_events, Qt.ConnectionType.QueuedConnection)
        self._init_client()

    @property
    def is_playing(self) -> bool:
        """Return True when libmpv is actively playing."""
        return self._is_playing

    @property
    def position_s(self) -> float:
        """Return the last observed playback position in seconds."""
        return self._position_s

    @property
    def duration_s(self) -> float:
        """Return the last observed media duration in seconds."""
        return self._duration_s

    def _init_client(self) -> None:
        try:
            client = MpvClient(self._library_path)
            client.set_option_string("hwdec", "auto")
            client.set_option_string("keep-open", "yes")
            client.set_option_string("osc", "no")
            client.set_option_string("osd-level", "0")
            client.set_option_string("input-default-bindings", "no")
            client.set_option_string("input-vo-keyboard", "no")
            client.set_option_string("input-cursor", "no", ignore_error=True)
            client.set_option_string("input-cursor-passthrough", "yes", ignore_error=True)
            client.set_option_string("demuxer-max-back-bytes", "64MiB", ignore_error=True)
            client.set_option_string("hr-seek-framedrop", "no", ignore_error=True)
            client.set_option_string("pause", "yes")

            if use_opengl_render_backend():
                client.set_option_string("vo", "libmpv")
                client.initialize()
                gl_view = _MpvGlViewport(client, self)
                gl_view.render_ready.connect(self._on_gl_ready)
                gl_view.render_failed.connect(self._on_backend_error)
                self._layout.addWidget(gl_view)
                self._gl_viewport = gl_view
            else:
                surface = QWidget(self)
                surface.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)
                surface.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
                self._layout.addWidget(surface)
                self._native_surface = surface
                client.set_option_string("vo", "gpu-next,gpu")
                client.set_wid(int(surface.winId()))
                client.initialize()

            client.observe_property("time-pos", MPV_FORMAT_DOUBLE)
            client.observe_property("duration", MPV_FORMAT_DOUBLE)
            client.observe_property("pause", MPV_FORMAT_FLAG)
            client.observe_property("eof-reached", MPV_FORMAT_FLAG)
            client.set_wakeup_callback(lambda: self._wakeup_signal.emit())
            self._client = client
        except Exception as exc:
            logger.warning("Failed to initialize libmpv widget: %s", exc)
            self._on_backend_error(str(exc))

    def _on_gl_ready(self) -> None:
        if self._pending_file:
            pending = self._pending_file
            self._pending_file = None
            self.load_file(pending)

    def _on_backend_error(self, message: str) -> None:
        self.shutdown()
        self.backend_failed.emit(message)

    def _clear_step_prev_guard(self) -> None:
        self._step_prev_pending = False

    def load_file(self, path: str, *, autoplay: bool = False) -> None:
        """Load a local video file into the active libmpv instance."""
        if self._client is None or self._client.is_closed:
            return
        if self._gl_viewport is not None and not self._gl_viewport._initialized:
            self._pending_file = path
            return
        self._position_s = 0.0
        self._duration_s = 0.0
        self._step_prev_pending = False
        self._client.set_property_flag("pause", not autoplay)
        rc = self._client.command("loadfile", str(path), "replace")
        if rc < 0:
            self.backend_failed.emit(f"libmpv loadfile failed (rc={rc})")

    def play(self) -> None:
        """Start or resume playback (restarting from 0 if currently at EOF)."""
        if self._client is None or self._client.is_closed:
            return
        if self._client.get_property_flag("eof-reached", False):
            self._client.command("seek", "0", "absolute")
        self._client.set_property_flag("pause", False)

    def pause(self) -> None:
        """Pause playback."""
        if self._client is None or self._client.is_closed:
            return
        self._client.set_property_flag("pause", True)

    def toggle_play(self) -> bool:
        """Toggle play/pause and return the requested playing state."""
        if self._is_playing:
            self.pause()
            return False
        self.play()
        return True

    def seek(self, seconds: float) -> None:
        """Seek accurately to ``seconds``."""
        if self._client is None or self._client.is_closed:
            return
        target = max(0.0, float(seconds))
        self._position_s = target
        self._client.command("seek", f"{target:.6f}", "absolute", "exact")

    def step_next(self) -> None:
        """Pause and advance by one video frame."""
        if self._client is None or self._client.is_closed:
            return
        self._client.command("frame-step")

    def step_prev(self) -> None:
        """Pause and step back one frame with re-entrancy throttling for long GOPs."""
        if self._client is None or self._client.is_closed or self._step_prev_pending:
            return
        self._step_prev_pending = True
        self._step_prev_guard.start(350)
        self._client.command("frame-back-step")

    def set_volume(self, volume: float) -> None:
        """Set volume in ``[0.0, 1.0]`` (mapped to mpv ``0..100``)."""
        if self._client is None or self._client.is_closed:
            return
        pct = max(0.0, min(100.0, float(volume) * 100.0))
        self._client.set_property_double("volume", pct)

    def set_muted(self, muted: bool) -> None:
        """Mute or unmute libmpv audio."""
        if self._client is None or self._client.is_closed:
            return
        self._client.set_property_flag("mute", bool(muted))

    def stop(self) -> None:
        """Stop playback and clear the active file without destroying the widget."""
        if self._client is None or self._client.is_closed:
            return
        self._is_playing = False
        self._step_prev_pending = False
        self._client.command("stop")

    def _drain_events(self) -> None:
        if self._client is None or self._client.is_closed:
            return
        events = self._client.drain_events(max_events=64)
        now = time.monotonic()
        latest_pos: float | None = None
        for ev in events:
            if ev.event_id == MPV_EVENT_FILE_LOADED:
                w = self._client.get_property_int("dwidth", 0) or self._client.get_property_int(
                    "width", 0
                )
                h = self._client.get_property_int("dheight", 0) or self._client.get_property_int(
                    "height", 0
                )
                fps = self._client.get_property_double("container-fps", 0.0)
                dur = self._client.get_property_double("duration", 0.0)
                if dur > 0.0:
                    self._duration_s = dur
                    self.duration_changed.emit(dur)
                self.file_loaded.emit(w, h, fps, dur)
            elif ev.event_id == MPV_EVENT_PLAYBACK_RESTART:
                self._step_prev_pending = False
            elif ev.event_id == MPV_EVENT_END_FILE and ev.error < 0:
                self.backend_failed.emit(f"libmpv playback error (code={ev.error})")
            elif ev.event_id == MPV_EVENT_SHUTDOWN:
                self._is_playing = False
            elif ev.event_id == MPV_EVENT_PROPERTY_CHANGE:
                if ev.property_name == "time-pos" and isinstance(ev.property_value, float):
                    self._position_s = max(0.0, ev.property_value)
                    latest_pos = self._position_s
                elif ev.property_name == "duration" and isinstance(ev.property_value, float):
                    if ev.property_value > 0.0:
                        self._duration_s = ev.property_value
                        self.duration_changed.emit(self._duration_s)
                elif ev.property_name == "pause" and isinstance(ev.property_value, bool):
                    playing = not ev.property_value
                    if playing != self._is_playing:
                        self._is_playing = playing
                        self.playing_changed.emit(playing)
                elif ev.property_name == "eof-reached" and ev.property_value is True:
                    if self._is_playing:
                        self._is_playing = False
                        self.playing_changed.emit(False)
                    self.eof_reached.emit()

        # Throttle UI time-slider updates to ~30 Hz during 120fps playback.
        if latest_pos is not None and (now - self._last_pos_emit_mono) >= 0.033:
            self._last_pos_emit_mono = now
            self.position_changed.emit(latest_pos)

    def shutdown(self) -> None:
        """Idempotently free OpenGL render context and destroy the mpv handle."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._step_prev_guard.stop()
        self._is_playing = False
        if self._gl_viewport is not None:
            self._gl_viewport.cleanup_gl()
        if self._client is not None:
            self._client.close()
            self._client = None

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        """Ensure mpv resources are released before native handles vanish."""
        self.shutdown()
        super().closeEvent(event)
