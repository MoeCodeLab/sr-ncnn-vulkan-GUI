"""Image & animation before/after comparison page with single-image quick-run."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from sr_gui.core.compare_service import CompareLoadedPair, CompareService
from sr_gui.core.image_planner import SUPPORTED_IMAGE_EXTENSIONS, build_image_file_filter
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.domain.errors import DomainError, EngineBusyError
from sr_gui.domain.jobs import ImageTaskItem
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.model_selector import ModelSelectorButton
from sr_gui.ui.pages.compare_canvas import CompareCanvas, MasterFrameClock

_ImageCompareBackend = Literal["none", "image_static", "image_anim"]
_IMAGE_EXTS: frozenset[str] = SUPPORTED_IMAGE_EXTENSIONS
_IMAGE_FILE_FILTER = build_image_file_filter(include_all_files=True)


class ComparePage(QWidget):
    """Before/after static and animated image comparison page with quick-run preview."""

    open_models_requested = Signal()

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
        self._backend: _ImageCompareBackend = "none"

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
        toolbar.addWidget(self.manual_pair_btn)
        toolbar.addWidget(self.save_as_btn)
        toolbar.addWidget(self.quick_run_btn)
        layout.addWidget(toolbar_card)

        # ---- Main canvas stack ----
        self.canvas = CompareCanvas(self)
        self.clock = MasterFrameClock(self)
        self.canvas.toggle_play_requested.connect(self._on_toggle_play)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.clock.frame_changed.connect(self._on_clock_frame)
        self.clock.playing_changed.connect(self._on_playing_changed)

        self.empty_state = EmptyStateWidget(
            "compare",
            self.tr("拖拽图片进行对比"),
            self.tr("支持单图快速试跑、双图与动图同步分屏对比"),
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

        # ---- Bottom animation & view control bar ----
        ctrl_card = QFrame(self)
        ctrl_card.setProperty("role", "card")
        ctrl_bar = QHBoxLayout(ctrl_card)
        ctrl_bar.setContentsMargins(12, 8, 12, 8)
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
        self.mismatch_label = QLabel(self.tr("双侧帧数不等，已钳制到较短序列"), ctrl_card)
        self.mismatch_label.setProperty("status", "warn")
        self.mismatch_label.setVisible(False)
        self.info_label = QLabel("", ctrl_card)
        self.info_label.setProperty("role", "secondary")

        ctrl_bar.addWidget(self.transport_buttons)
        for widget in (
            self.flip_btn,
            self.reset_view_btn,
            self.frame_label,
            self.mismatch_label,
        ):
            ctrl_bar.addWidget(widget)
        ctrl_bar.addStretch(1)
        ctrl_bar.addWidget(self.info_label)
        layout.addWidget(ctrl_card)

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
    def active_backend(self) -> _ImageCompareBackend:
        """Return the currently active image comparison backend identifier."""
        return self._backend

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to empty state, canvas, and model selector."""
        self.empty_state.set_theme(effective_theme)
        self.canvas.set_theme(effective_theme)
        self.model_selector.set_theme(effective_theme)

    def retranslate_ui(self) -> None:
        """Refresh all translated labels across the image comparison page."""
        self.model_selector.retranslate_ui()
        self._model_label.setText(self.tr("模型"))
        self._scale_label.setText(self.tr("倍率"))
        self.manual_pair_btn.setText(self.tr("手动对图"))
        self.save_as_btn.setText(self.tr("另存为"))
        self.quick_run_btn.setText(self.tr("快速试跑"))
        self.empty_state.set_content(
            title=self.tr("拖拽图片进行对比"),
            subtitle=self.tr("支持单图快速试跑、双图与动图同步分屏对比"),
            primary_text=self.tr("快速试跑"),
            secondary_text=self.tr("手动对图"),
        )
        playing = self._backend == "image_anim" and self.clock.is_playing
        self.play_btn.setText(self.tr("暂停") if playing else self.tr("播放"))
        self.prev_btn.setText(self.tr("上一帧"))
        self.next_btn.setText(self.tr("下一帧"))
        self.flip_btn.setText(self.tr("切换原图/结果 (T)"))
        self.reset_view_btn.setText(self.tr("重置缩放"))
        self._refresh_mismatch_label()

    def pause_playback(self) -> None:
        """Pause any active animated-image playback cleanly."""
        if self._backend == "image_anim":
            self.clock.pause()

    def shutdown(self) -> None:
        """Release active image comparison buffers before exit."""
        self.clock.pause()
        self._compare_service.close_active_image()
        self._active_pair = None
        self._backend = "none"

    def _refresh_mismatch_label(self) -> None:
        if self._active_pair is None or self._active_pair.session.timeline is None:
            self.mismatch_label.setVisible(False)
            return
        self.mismatch_label.setText(self.tr("双侧帧数不等，已钳制到较短序列"))
        self.mismatch_label.setVisible(self._active_pair.session.timeline.frame_count_mismatch)

    def _sync_controls(self) -> None:
        has_pair = self._backend != "none"
        is_anim = self._backend == "image_anim"

        self.canvas_stack.setCurrentWidget(self.canvas if has_pair else self.empty_state)
        self.transport_buttons.setVisible(is_anim)
        for btn in (self.play_btn, self.prev_btn, self.next_btn):
            btn.setVisible(is_anim)
            btn.setEnabled(is_anim)
        self.frame_label.setVisible(is_anim)
        self.flip_btn.setVisible(has_pair)
        self.flip_btn.setEnabled(has_pair)
        self.reset_view_btn.setVisible(has_pair)
        self.reset_view_btn.setEnabled(has_pair)

        self._refresh_mismatch_label()
        self._update_info_label(self.canvas.zoom)

    def _update_info_label(self, zoom: float) -> None:
        if self._active_pair is None:
            self.info_label.setText("")
            return
        s = self._active_pair.session
        pct = int(round(zoom * 100.0))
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

    def load_pair(self, pair: CompareLoadedPair) -> None:
        """Attach a decoded static or animated image comparison pair."""
        self.clock.pause()
        self._active_pair = pair
        self.save_as_btn.setEnabled(pair.after_bytes is not None)

        s = pair.session
        self.canvas.set_session(s, pair.before_frame, pair.after_frame)
        timeline = s.timeline
        self.clock.set_timeline(timeline)
        is_anim = timeline is not None and timeline.effective_frame_count > 1
        self._backend = "image_anim" if is_anim else "image_static"
        self._on_playing_changed(False)
        self._update_frame_label(0)
        self._sync_controls()

    def open_batch_item(self, item: ImageTaskItem, model_name: str = "") -> None:
        """Load Entry A from a completed batch image item."""
        try:
            pair = self._compare_service.open_batch_item(item, model_name=model_name)
        except Exception as exc:
            QMessageBox.warning(self, self.tr("解码失败"), str(exc))
            return
        self.load_pair(pair)

    def _on_toggle_play(self) -> None:
        if self._backend == "image_anim":
            self.clock.toggle_play()

    def _on_flip_shortcut(self) -> None:
        if self._backend in ("image_static", "image_anim"):
            self.canvas.toggle_before_after()

    def _on_step_next(self) -> None:
        if self._backend == "image_anim":
            self.clock.step_next()

    def _on_step_prev(self) -> None:
        if self._backend == "image_anim":
            self.clock.step_prev()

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

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        """Accept local image drops."""
        if event.mimeData().hasUrls():
            paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
            if any(p.is_file() and p.suffix.lower() in _IMAGE_EXTS for p in paths):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        """Route dropped images (2 images to compare; 1 image prompts quick-run)."""
        files = [
            Path(u.toLocalFile())
            for u in event.mimeData().urls()
            if u.isLocalFile() and Path(u.toLocalFile()).is_file()
        ]
        images = [p for p in files if p.suffix.lower() in _IMAGE_EXTS]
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
