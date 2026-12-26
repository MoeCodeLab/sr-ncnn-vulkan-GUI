"""Comparison viewer page integrating Entry B quick-run, Entry C manual pair, and clock."""

from __future__ import annotations

from PySide6.QtCore import Signal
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
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.domain.errors import DomainError, EngineBusyError
from sr_gui.domain.jobs import ImageTaskItem
from sr_gui.ui.components.empty_state import EmptyStateWidget
from sr_gui.ui.components.model_selector import ModelSelectorButton
from sr_gui.ui.pages.compare_canvas import CompareCanvas, MasterFrameClock


class ComparePage(QWidget):
    """Before/after image comparison page with quick-run preview and animation controls."""

    open_models_requested = Signal()

    def __init__(
        self,
        compare_service: CompareService,
        model_catalog: ModelCatalogService,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._compare_service = compare_service
        self._model_catalog = model_catalog
        self._active_pair: CompareLoadedPair | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Entry B quick-run toolbar
        toolbar_card = QFrame(self)
        toolbar_card.setProperty("role", "card")
        toolbar = QHBoxLayout(toolbar_card)
        toolbar.setContentsMargins(12, 8, 12, 8)
        toolbar.setSpacing(8)
        self.model_selector = ModelSelectorButton(for_video=False, parent=toolbar_card)
        self.model_selector.setMinimumWidth(180)
        self.model_selector.setMaximumWidth(340)
        self.model_selector.open_models_requested.connect(self.open_models_requested.emit)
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

        toolbar.addWidget(QLabel(self.tr("模型"), toolbar_card))
        toolbar.addWidget(self.model_selector, 1)
        toolbar.addWidget(QLabel(self.tr("倍率"), toolbar_card))
        toolbar.addWidget(self.scale_spin)
        toolbar.addWidget(self.tta_check)
        toolbar.addStretch(1)
        toolbar.addWidget(self.manual_pair_btn)
        toolbar.addWidget(self.save_as_btn)
        toolbar.addWidget(self.quick_run_btn)
        layout.addWidget(toolbar_card)

        self.canvas = CompareCanvas(self)
        self.clock = MasterFrameClock(self)
        self.canvas.toggle_play_requested.connect(self.clock.toggle_play)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        self.clock.frame_changed.connect(self._on_clock_frame)
        self.clock.playing_changed.connect(self._on_playing_changed)

        self.empty_state = EmptyStateWidget(
            "compare",
            self.tr("拖拽图片或选择对图进行对比"),
            self.tr("支持快速试跑样图，或手动打开原图与结果图"),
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

        # Playback & view control bar
        ctrl_card = QFrame(self)
        ctrl_card.setProperty("role", "card")
        ctrl_bar = QHBoxLayout(ctrl_card)
        ctrl_bar.setContentsMargins(12, 8, 12, 8)
        ctrl_bar.setSpacing(8)
        self.play_btn = QPushButton(self.tr("播放"), ctrl_card)
        self.play_btn.clicked.connect(self.clock.toggle_play)
        self.prev_btn = QPushButton(self.tr("上一帧"), ctrl_card)
        self.prev_btn.clicked.connect(self.clock.step_prev)
        self.next_btn = QPushButton(self.tr("下一帧"), ctrl_card)
        self.next_btn.clicked.connect(self.clock.step_next)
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

        for widget in (
            self.play_btn,
            self.prev_btn,
            self.next_btn,
            self.flip_btn,
            self.reset_view_btn,
            self.frame_label,
            self.mismatch_label,
        ):
            ctrl_bar.addWidget(widget)
        ctrl_bar.addStretch(1)
        ctrl_bar.addWidget(self.info_label)
        layout.addWidget(ctrl_card)

        self._sync_controls(has_pair=False, is_anim=False)
        self.refresh_models()

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to empty state, canvas, and model selector."""
        self.empty_state.set_theme(effective_theme)
        self.canvas.set_theme(effective_theme)
        self.model_selector.set_theme(effective_theme)

    def retranslate_ui(self) -> None:
        """Refresh translated labels on the model selector."""
        self.model_selector.retranslate_ui()

    def _sync_controls(self, *, has_pair: bool, is_anim: bool) -> None:
        self.canvas_stack.setCurrentWidget(self.canvas if has_pair else self.empty_state)
        self.flip_btn.setEnabled(has_pair)
        self.reset_view_btn.setEnabled(has_pair)
        for w in (self.play_btn, self.prev_btn, self.next_btn, self.frame_label):
            w.setVisible(is_anim)
            w.setEnabled(is_anim)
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
        """Disable quick-run while a batch queue job holds the engine lease."""
        self.quick_run_btn.setEnabled(not busy)
        self.empty_state.primary_btn.setEnabled(not busy)
        if busy:
            self.quick_run_btn.setToolTip(self.tr("请先暂停当前任务"))
        else:
            self.quick_run_btn.setToolTip("")

    def load_pair(self, pair: CompareLoadedPair) -> None:
        """Attach a decoded comparison pair to the canvas and master clock."""
        self._active_pair = pair
        self.canvas.set_session(pair.session, pair.before_frame, pair.after_frame)
        self.save_as_btn.setEnabled(pair.after_bytes is not None)
        timeline = pair.session.timeline
        self.clock.set_timeline(timeline)
        is_anim = timeline is not None and timeline.effective_frame_count > 1
        self.mismatch_label.setVisible(bool(timeline and timeline.frame_count_mismatch))
        self._sync_controls(has_pair=True, is_anim=is_anim)
        self._update_frame_label(0)

    def open_batch_item(self, item: ImageTaskItem, model_name: str = "") -> None:
        """Load Entry A from a completed batch image item."""
        try:
            pair = self._compare_service.open_batch_item(item, model_name=model_name)
        except Exception as exc:
            QMessageBox.warning(self, self.tr("解码失败"), str(exc))
            return
        self.load_pair(pair)

    def _on_quick_run(self) -> None:
        model_key = self.model_selector.selected_model_key()
        if not model_key:
            QMessageBox.warning(self, self.tr("提示"), self.tr("请先选择模型"))
            return
        src, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("选择试跑样图"),
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.avif *.bmp *.gif *.apng *.jxl)",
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
        before, _ = QFileDialog.getOpenFileName(self, self.tr("选择原图"))
        if not before:
            return
        after, _ = QFileDialog.getOpenFileName(self, self.tr("选择对比图"))
        if not after:
            return
        try:
            pair = self._compare_service.open_manual_pair(before, after)
        except Exception as exc:
            QMessageBox.warning(self, self.tr("解码失败"), str(exc))
            return
        self.load_pair(pair)

    def _on_clock_frame(self, index: int) -> None:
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
