"""Normalized single-canvas comparison widget and master-clock animation controller."""

from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from sr_gui.domain.compare import AnimationTimeline, CompareSession, DecodedFrame
from sr_gui.ui.shell.theme_manager import DARK_PALETTE, LIGHT_PALETTE


def decoded_frame_to_qimage(frame: DecodedFrame) -> QImage:
    """Wrap an 8-bit RGB/RGBA ``DecodedFrame`` into an owning ``QImage`` via ``copy()``."""
    if not frame.data or frame.width <= 0 or frame.height <= 0:
        return QImage()
    if frame.channels == 4:
        fmt = QImage.Format.Format_RGBA8888
        bytes_per_line = frame.width * 4
    else:
        fmt = QImage.Format.Format_RGB888
        bytes_per_line = frame.width * 3
    img = QImage(frame.data, frame.width, frame.height, bytes_per_line, fmt)
    return img.copy()


class MasterFrameClock(QObject):
    """Single master timer driving synchronized before/after animation playback."""

    frame_changed = Signal(int)
    playing_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._timeline: AnimationTimeline | None = None
        self._frame_index = 0
        self._playing = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_tick)

    @property
    def frame_index(self) -> int:
        """Return the current synchronized frame index."""
        return self._frame_index

    @property
    def is_playing(self) -> bool:
        """Return True when automatic playback is active."""
        return self._playing

    @property
    def timeline(self) -> AnimationTimeline | None:
        """Return the attached ``AnimationTimeline``, if any."""
        return self._timeline

    def set_timeline(self, timeline: AnimationTimeline | None) -> None:
        """Attach a new timeline and reset playback to frame ``0``."""
        self.pause()
        self._timeline = timeline
        self._frame_index = 0
        self.frame_changed.emit(0)

    def play(self) -> None:
        """Start synchronized playback if the timeline has at least 2 frames."""
        if self._timeline is None or self._timeline.effective_frame_count <= 1:
            return
        if self._playing:
            return
        self._playing = True
        self.playing_changed.emit(True)
        self._schedule_next()

    def pause(self) -> None:
        """Stop automatic playback."""
        self._timer.stop()
        if self._playing:
            self._playing = False
            self.playing_changed.emit(False)

    def toggle_play(self) -> bool:
        """Toggle play/pause and return the resulting playing state."""
        if self._playing:
            self.pause()
        else:
            self.play()
        return self._playing

    def step_next(self) -> int:
        """Advance both sides by one synchronized frame."""
        if self._timeline is None or self._timeline.effective_frame_count == 0:
            return 0
        self._frame_index = self._timeline.next_frame(self._frame_index, loop=True)
        self.frame_changed.emit(self._frame_index)
        return self._frame_index

    def step_prev(self) -> int:
        """Step both sides back by one synchronized frame."""
        if self._timeline is None or self._timeline.effective_frame_count == 0:
            return 0
        self._frame_index = self._timeline.prev_frame(self._frame_index, loop=True)
        self.frame_changed.emit(self._frame_index)
        return self._frame_index

    def seek(self, index: int) -> int:
        """Seek both sides to a clamped synchronized frame index."""
        if self._timeline is None:
            self._frame_index = 0
            return 0
        self._frame_index = self._timeline.clamp_frame(index)
        self.frame_changed.emit(self._frame_index)
        return self._frame_index

    def _schedule_next(self) -> None:
        if not self._playing or self._timeline is None:
            return
        delay = self._timeline.delay_for_frame(self._frame_index)
        self._timer.start(delay)

    def _on_tick(self) -> None:
        if not self._playing or self._timeline is None:
            return
        self.step_next()
        self._schedule_next()


class CompareCanvas(QWidget):
    """Raster single-canvas viewer aligning 1x and 4x pairs in normalized ``[0, 1]`` space."""

    split_changed = Signal(float)
    zoom_changed = Signal(float)
    toggle_play_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)

        self._before_img = QImage()
        self._after_img = QImage()
        self._session: CompareSession | None = None
        self._is_full_res_frame = False
        self._split_ratio = 0.5
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._dragging_pan = False
        self._dragging_split = False
        self._last_pos = QPointF(0.0, 0.0)
        self._effective_theme = "dark"

    def set_theme(self, effective_theme: str) -> None:
        """Update canvas backdrop and border palette for ``light`` or ``dark`` mode."""
        self._effective_theme = "dark" if effective_theme == "dark" else "light"
        self.update()

    @property
    def split_ratio(self) -> float:
        """Return normalized split divider position in ``[0.0, 1.0]``."""
        return self._split_ratio

    @property
    def zoom(self) -> float:
        """Return current zoom multiplier (``1.0`` = fit widget)."""
        return self._zoom

    @property
    def pan(self) -> QPointF:
        """Return current pan offset in widget pixels."""
        return self._pan

    def set_split_ratio(self, ratio: float) -> None:
        """Set normalized split divider position clamped to ``[0.0, 1.0]``."""
        clamped = max(0.0, min(1.0, float(ratio)))
        if clamped != self._split_ratio:
            self._split_ratio = clamped
            self.split_changed.emit(clamped)
            self.update()

    @property
    def is_single_view(self) -> bool:
        """Return True when the active session displays a single media source."""
        return bool(self._session is not None and self._session.is_single_view)

    def toggle_before_after(self) -> float:
        """Flip split divider between ``0.0`` (all after) and ``1.0`` (all before)."""
        if self.is_single_view:
            return self._split_ratio
        target = 0.0 if self._split_ratio >= 0.5 else 1.0
        self.set_split_ratio(target)
        return target

    def set_zoom(self, zoom: float) -> None:
        """Set zoom multiplier clamped to ``[0.25, 16.0]``."""
        clamped = max(0.25, min(16.0, float(zoom)))
        if clamped != self._zoom:
            self._zoom = clamped
            self.zoom_changed.emit(clamped)
            self.update()

    def reset_view(self) -> None:
        """Reset zoom to ``1.0`` and center pan offset."""
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoom_changed.emit(1.0)
        self.update()

    def set_session(
        self,
        session: CompareSession | None,
        before_frame: DecodedFrame | None = None,
        after_frame: DecodedFrame | None = None,
    ) -> None:
        """Replace active session metadata and both rendered images."""
        self._session = session
        self._before_img = (
            decoded_frame_to_qimage(before_frame) if before_frame is not None else QImage()
        )
        self._after_img = (
            decoded_frame_to_qimage(after_frame) if after_frame is not None else QImage()
        )
        self._is_full_res_frame = bool(
            before_frame is not None
            and not before_frame.downsampled
            and (after_frame is None or not after_frame.downsampled)
        )
        self.update()

    def update_frames(
        self,
        before_frame: DecodedFrame,
        after_frame: DecodedFrame | None = None,
        *,
        is_full_res: bool | None = None,
    ) -> None:
        """Atomically swap animation or video frames on the canvas."""
        self._before_img = decoded_frame_to_qimage(before_frame)
        if after_frame is not None:
            self._after_img = decoded_frame_to_qimage(after_frame)
        elif self.is_single_view:
            self._after_img = QImage()
        if is_full_res is not None:
            self._is_full_res_frame = bool(is_full_res)
        self.update()

    def normalized_image_rect(self) -> QRectF:
        """Compute the shared widget rect where both 1x and 4x media align."""
        ref_w = 0.0
        ref_h = 0.0
        if self._session is not None and self._session.video_timeline is not None:
            vt = self._session.video_timeline
            ref_spec = vt.after if vt.after is not None else vt.before
            if ref_spec.orig_width > 0 and ref_spec.orig_height > 0:
                ref_w = float(ref_spec.orig_width)
                ref_h = float(ref_spec.orig_height)
        if ref_w <= 0.0 or ref_h <= 0.0:
            ref = self._after_img if not self._after_img.isNull() else self._before_img
            if ref.isNull() or ref.width() <= 0 or ref.height() <= 0:
                return QRectF()
            ref_w = float(ref.width())
            ref_h = float(ref.height())
        if self._before_img.isNull() and self._after_img.isNull():
            return QRectF()
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        fit_scale = min(w / ref_w, h / ref_h)
        draw_w = ref_w * fit_scale * self._zoom
        draw_h = ref_h * fit_scale * self._zoom
        x = (w - draw_w) * 0.5 + self._pan.x()
        y = (h - draw_h) * 0.5 + self._pan.y()
        return QRectF(x, y, draw_w, draw_h)

    def split_pixel_x(self) -> float:
        """Return widget X pixel coordinate corresponding to ``split_ratio``."""
        rect = self.normalized_image_rect()
        if rect.isNull():
            return float(self.width()) * self._split_ratio
        return rect.left() + rect.width() * self._split_ratio

    def hud_lines(self) -> list[str]:
        """Build the textual HUD overlay lines respecting single-view and redaction rules."""
        if self._session is None:
            return []
        s = self._session
        if s.video_timeline is not None:
            vt = s.video_timeline
            if s.is_single_view:
                fps_txt = f" · {vt.before.fps:.2f} fps" if vt.before.fps > 0 else ""
                hdr_txt = " · HDR" if vt.before.is_hdr else ""
                lines = [f"Video: {s.before.width}x{s.before.height}{fps_txt}{hdr_txt}"]
            else:
                lines = [
                    f"Before: {s.before.width}x{s.before.height} ({vt.before.fps:.2f} fps)",
                    f"After:  {s.after.width}x{s.after.height} ({vt.after.fps:.2f} fps)"
                    if vt.after is not None
                    else f"After:  {s.after.width}x{s.after.height}",
                ]
            if self._is_full_res_frame:
                lines.append("原分辨率静帧预览")
            elif s.before_downsampled or s.after_downsampled:
                lines.append("预览降采样 (<=1080p@60)")
            if s.hdr_tonemap_missing:
                lines.append("缺少 zscale，HDR 未做色调映射")
            if s.show_model_and_timings and s.metrics is not None and s.metrics.model_name:
                lines.append(f"Model: {s.metrics.model_name}")
            return lines

        lines = [
            f"Before: {s.before.width}x{s.before.height} ({s.before.file_size_bytes} B)",
            f"After:  {s.after.width}x{s.after.height} ({s.after.file_size_bytes} B)",
        ]
        if s.before_downsampled or s.after_downsampled:
            lines.append("已降采样预览 (<=8192px)")
        if s.show_model_and_timings and s.metrics is not None:
            if s.metrics.model_name:
                lines.append(f"Model: {s.metrics.model_name}")
            if s.metrics.has_timings:
                lines.append(
                    f"decode {s.metrics.decode_tick_s * 1000.0:.1f} ms | "
                    f"proc {s.metrics.proc_tick_s * 1000.0:.1f} ms | "
                    f"encode {s.metrics.encode_tick_s * 1000.0:.1f} ms"
                )
        return lines

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """Render aligned before/after images clipped by the split divider plus HUD."""
        del event
        painter = QPainter(self)
        palette = DARK_PALETTE if self._effective_theme == "dark" else LIGHT_PALETTE
        bg_color = QColor(palette["canvas_bg"])
        card_bg = QColor(palette["canvas_card_bg"])
        border_color = QColor(palette["border"])
        accent_color = QColor(palette["accent"])
        muted_text = QColor(palette["text_secondary"])

        canvas_rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(bg_color)
        painter.setPen(QPen(border_color, 1.0))
        painter.drawRoundedRect(canvas_rect, 10.0, 10.0)

        target_rect = self.normalized_image_rect()
        if target_rect.isNull():
            card_w = min(320.0, max(200.0, float(self.width()) - 48.0))
            card_h = 84.0
            card_rect = QRectF(
                (float(self.width()) - card_w) * 0.5,
                (float(self.height()) - card_h) * 0.5,
                card_w,
                card_h,
            )
            painter.setBrush(card_bg)
            painter.setPen(QPen(border_color, 1.0, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(card_rect, 10.0, 10.0)
            painter.setPen(muted_text)
            painter.drawText(card_rect, Qt.AlignmentFlag.AlignCenter, "拖拽图片或选择对图进行对比")
            painter.end()
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if self.is_single_view:
            if not self._before_img.isNull():
                painter.drawImage(target_rect, self._before_img)
        else:
            split_x = self.split_pixel_x()
            if not self._after_img.isNull():
                painter.save()
                painter.setClipRect(
                    QRectF(split_x, 0.0, float(self.width()) - split_x, float(self.height()))
                )
                painter.drawImage(target_rect, self._after_img)
                painter.restore()

            if not self._before_img.isNull():
                painter.save()
                painter.setClipRect(QRectF(0.0, 0.0, split_x, float(self.height())))
                painter.drawImage(target_rect, self._before_img)
                painter.restore()

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            # Split divider shadow + hairline + centered grab handle (30px diameter)
            painter.setPen(QPen(QColor(0, 0, 0, 110), 4.0))
            painter.drawLine(
                QPointF(split_x, target_rect.top()), QPointF(split_x, target_rect.bottom())
            )
            painter.setPen(QPen(QColor("#FFFFFF"), 2.0))
            painter.drawLine(
                QPointF(split_x, target_rect.top()), QPointF(split_x, target_rect.bottom())
            )
            handle_cy = max(
                target_rect.top() + 20.0,
                min(target_rect.bottom() - 20.0, target_rect.center().y()),
            )
            handle_r = 15.0
            painter.setBrush(QColor(24, 26, 31, 218))
            painter.setPen(QPen(accent_color if self._dragging_split else QColor("#FFFFFF"), 1.6))
            painter.drawEllipse(QPointF(split_x, handle_cy), handle_r, handle_r)
            painter.setPen(
                QPen(
                    QColor("#FFFFFF"),
                    1.6,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawLine(
                QPointF(split_x - 3.5, handle_cy - 4.0), QPointF(split_x - 7.5, handle_cy)
            )
            painter.drawLine(
                QPointF(split_x - 7.5, handle_cy), QPointF(split_x - 3.5, handle_cy + 4.0)
            )
            painter.drawLine(
                QPointF(split_x + 3.5, handle_cy - 4.0), QPointF(split_x + 7.5, handle_cy)
            )
            painter.drawLine(
                QPointF(split_x + 7.5, handle_cy), QPointF(split_x + 3.5, handle_cy + 4.0)
            )

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        lines = self.hud_lines()
        if lines:
            padding = 10
            line_h = painter.fontMetrics().height() + 3
            box_h = line_h * len(lines) + padding * 2 - 3
            box_w = (
                max(painter.fontMetrics().horizontalAdvance(line) for line in lines) + padding * 2
            )
            hud_rect = QRectF(12.0, 12.0, float(box_w), float(box_h))
            painter.setBrush(QColor(15, 23, 42, 185))
            painter.setPen(QPen(QColor(255, 255, 255, 40), 1.0))
            painter.drawRoundedRect(hud_rect, 8.0, 8.0)
            painter.setPen(QColor("#F8FAFC"))
            for idx, line in enumerate(lines):
                painter.drawText(12 + padding, 12 + padding + (idx + 1) * line_h - 5, line)

        painter.end()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Handle ``T`` (before/after flip) and ``Space`` (play/pause) shortcuts."""
        key = event.key()
        if key == Qt.Key.Key_T:
            if not self.is_single_view:
                self.toggle_before_after()
            event.accept()
            return
        if key == Qt.Key.Key_Space:
            self.toggle_play_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Zoom around the canvas center using the mouse wheel."""
        delta = event.angleDelta().y()
        if delta > 0:
            self.set_zoom(self._zoom * 1.2)
        elif delta < 0:
            self.set_zoom(self._zoom / 1.2)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Start dragging either the split divider or pan offset."""
        pos = event.position()
        self._last_pos = pos
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.is_single_view and abs(pos.x() - self.split_pixel_x()) <= 10.0:
                self._dragging_split = True
            else:
                self._dragging_pan = True
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Update split divider or pan offset while dragging."""
        pos = event.position()
        if self._dragging_split:
            rect = self.normalized_image_rect()
            if rect.width() > 0:
                self.set_split_ratio((pos.x() - rect.left()) / rect.width())
        elif self._dragging_pan:
            self._pan += pos - self._last_pos
            self.update()
        self._last_pos = pos
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Finish active drag interaction."""
        del event
        self._dragging_split = False
        self._dragging_pan = False
