"""Unified simple/advanced super-resolution parameter form widget."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sr_gui.domain.jobs import (
    SUPPORTED_VIDEO_OUTPUT_CONTAINERS,
    ConflictPolicy,
    FfmpegCapabilities,
    ImageTaskParams,
    QualityPreset,
    VideoTaskParams,
    default_video_encoder_for_container,
)
from sr_gui.domain.models import ModelSpec
from sr_gui.ui.components.model_selector import ModelSelectorButton

_SW_ENCODERS: tuple[str, ...] = ("libx264", "libx265", "libvpx-vp9", "libsvtav1")
_H264_HW_ENCODERS: frozenset[str] = frozenset(
    {"h264_nvenc", "h264_qsv", "h264_amf", "h264_vaapi", "h264_mf", "h264_videotoolbox"}
)
_WEBM_ENCODERS: frozenset[str] = frozenset(
    {
        "libvpx",
        "libvpx-vp9",
        "libaom-av1",
        "libsvtav1",
        "vp9_qsv",
        "vp9_vaapi",
        "av1_nvenc",
        "av1_qsv",
        "av1_amf",
        "av1_vaapi",
        "av1_mf",
    }
)
_PIX_FMT_8BIT: frozenset[str] = frozenset({"yuv420p", "nv12", "yuv444p"})
_PIX_FMT_10BIT: frozenset[str] = frozenset({"yuv420p10le", "p010le", "yuv444p10le"})
_STATIC_IMAGE_FORMATS: frozenset[str] = frozenset({"jpg", "png", "bmp"})


def validate_video_codec_combo(
    vcodec: str,
    bit_depth: str,
    pix_fmt: str | None,
    container: str = "mkv",
) -> str:
    """Validate ``(vcodec, bit_depth, pix_fmt, container)`` compatibility before queuing.

    Returns:
        Empty string if valid, otherwise a human-readable error message.
    """
    codec = vcodec.strip().lower()
    depth = bit_depth.strip().lower()
    fmt = (pix_fmt or "").strip().lower()
    cont = container.strip().lower()

    if cont == "webm" and codec and codec not in _WEBM_ENCODERS:
        return f"WebM 容器仅支持 VP9/AV1 编码器，不支持 {codec}，请改用自动、libvpx-vp9 或 AV1"
    if cont == "flv":
        if codec not in ("", "libx264") and codec not in _H264_HW_ENCODERS:
            return f"FLV 容器仅支持 H.264 编码器，不支持 {codec}，请改用 H.264 或 MKV/MP4 容器"
        if depth == "10" or fmt in _PIX_FMT_10BIT:
            return "FLV 容器不支持 10-bit 输出，请改用 8-bit 或 MKV/MP4 容器"
    if codec in _H264_HW_ENCODERS and (depth == "10" or fmt in _PIX_FMT_10BIT):
        return f"编码器 {codec} 不支持 10-bit 输出"
    if codec == "hevc_videotoolbox" and fmt == "yuv420p10le":
        return "hevc_videotoolbox 不支持 yuv420p10le，请改用 p010le 或 auto"
    if codec == "libx264" and fmt == "p010le":
        return "libx264 不支持 p010le 像素格式，请改用 yuv420p10le 或 auto"
    if depth == "10" and fmt in _PIX_FMT_8BIT:
        return f"10-bit 模式与 8-bit 像素格式 {fmt} 冲突"
    if depth == "8" and fmt in _PIX_FMT_10BIT:
        return f"8-bit 模式与 10-bit 像素格式 {fmt} 冲突"
    return ""


class SrParamsWidget(QWidget):
    """Unified parameter widget supporting simple mode and collapsible advanced mode."""

    params_changed = Signal()
    open_models_requested = Signal()

    def __init__(
        self,
        mode: Literal["image", "video"],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._has_zscale = True
        self._advanced_expanded = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # ---- Simple section ----
        simple_box = QGroupBox(self.tr("基础参数"), self)
        simple_form = QFormLayout(simple_box)
        simple_form.setHorizontalSpacing(16)
        simple_form.setVerticalSpacing(10)

        self.model_selector = ModelSelectorButton(for_video=(mode == "video"), parent=self)
        self.model_selector.open_models_requested.connect(self.open_models_requested.emit)
        simple_form.addRow(self.tr("超分模型"), self.model_selector)

        scale_row = QHBoxLayout()
        scale_row.setSpacing(6)
        self.scale_spin = QDoubleSpinBox(self)
        self.scale_spin.setRange(0.5, 8.0)
        self.scale_spin.setSingleStep(0.5)
        self.scale_spin.setValue(2.0)
        self.scale_spin.setMaximumWidth(96)
        scale_row.addWidget(self.scale_spin)
        scale_row.addStretch(1)
        simple_form.addRow(self.tr("倍率"), scale_row)

        dims_row = QHBoxLayout()
        dims_row.setSpacing(6)
        self.width_spin = QSpinBox(self)
        self.width_spin.setRange(0, 16384)
        self.width_spin.setSpecialValueText(self.tr("自动"))
        self.width_spin.setMaximumWidth(92)
        self.height_spin = QSpinBox(self)
        self.height_spin.setRange(0, 16384)
        self.height_spin.setSpecialValueText(self.tr("自动"))
        self.height_spin.setMaximumWidth(92)
        dims_row.addWidget(QLabel(self.tr("宽"), self))
        dims_row.addWidget(self.width_spin)
        dims_row.addWidget(QLabel(self.tr("高"), self))
        dims_row.addWidget(self.height_spin)
        dims_row.addStretch(1)
        simple_form.addRow(self.tr("输出尺寸"), dims_row)

        if mode == "image":
            self.output_format_combo = QComboBox(self)
            for label, val in (
                ("自动（GIF 转 WebP）", "auto"),
                ("PNG", "png"),
                ("JPG", "jpg"),
                ("WebP", "webp"),
                ("AVIF", "avif"),
                ("BMP", "bmp"),
                ("JXL", "jxl"),
                ("APNG", "apng"),
            ):
                self.output_format_combo.addItem(self.tr(label), val)
            simple_form.addRow(self.tr("输出格式"), self.output_format_combo)

            self.static_format_hint = QLabel(
                self.tr("若含多帧动图将仅保留首帧"),
                self,
            )
            self.static_format_hint.setProperty("status", "warn")
            self.static_format_hint.setVisible(False)
            simple_form.addRow("", self.static_format_hint)
        else:
            self.container_combo = QComboBox(self)
            for val in SUPPORTED_VIDEO_OUTPUT_CONTAINERS:
                self.container_combo.addItem(val.upper(), val)
            simple_form.addRow(self.tr("输出容器"), self.container_combo)

            self.quality_preset_combo = QComboBox(self)
            self.quality_preset_combo.addItem(self.tr("高画质"), QualityPreset.HIGH.value)
            self.quality_preset_combo.addItem(self.tr("均衡"), QualityPreset.BALANCED.value)
            self.quality_preset_combo.addItem(self.tr("小体积"), QualityPreset.SMALL.value)
            self.quality_preset_combo.setCurrentIndex(1)
            simple_form.addRow(self.tr("画质档位"), self.quality_preset_combo)

        out_row = QHBoxLayout()
        out_row.setSpacing(8)
        self.output_dir_edit = QLineEdit(self)
        self.output_dir_edit.setPlaceholderText(self.tr("留空则使用默认输出目录"))
        self.browse_output_btn = QPushButton(self.tr("浏览..."), self)
        self.browse_output_btn.clicked.connect(self._browse_output_dir)
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(self.browse_output_btn)
        simple_form.addRow(self.tr("输出目录"), out_row)
        root.addWidget(simple_box)

        # ---- Advanced toggle bar + override badge ----
        toggle_row = QHBoxLayout()
        toggle_row.setSpacing(8)
        self.toggle_advanced_btn = QPushButton(f"▸ {self.tr('展开详细参数')}", self)
        self.toggle_advanced_btn.setProperty("role", "ghost")
        self.toggle_advanced_btn.setCheckable(True)
        self.toggle_advanced_btn.toggled.connect(self.set_advanced_expanded)
        self.override_badge = QLabel(self.tr("已启用自定义详细参数"), self)
        self.override_badge.setProperty("role", "badge")
        self.override_badge.setVisible(False)
        self.reset_advanced_btn = QPushButton(self.tr("重置详细参数"), self)
        self.reset_advanced_btn.setProperty("role", "ghost")
        self.reset_advanced_btn.setVisible(False)
        self.reset_advanced_btn.clicked.connect(self.reset_advanced)
        toggle_row.addWidget(self.toggle_advanced_btn)
        toggle_row.addWidget(self.override_badge)
        toggle_row.addWidget(self.reset_advanced_btn)
        toggle_row.addStretch(1)
        root.addLayout(toggle_row)

        # ---- Collapsible advanced section ----
        self.advanced_box = QGroupBox(self.tr("详细参数"), self)
        adv_form = QFormLayout(self.advanced_box)
        adv_form.setHorizontalSpacing(16)
        adv_form.setVerticalSpacing(10)

        self.tta_check = QCheckBox(self.tr("启用 TTA（8 路增强，更慢）"), self)
        adv_form.addRow(self.tr("增强"), self.tta_check)

        self.tile_size_spin = QSpinBox(self)
        self.tile_size_spin.setRange(0, 2048)
        self.tile_size_spin.setSingleStep(32)
        self.tile_size_spin.setSpecialValueText(self.tr("自动"))
        adv_form.addRow(self.tr("分块大小 (tile_size)"), self.tile_size_spin)

        if mode == "image":
            self.recursive_check = QCheckBox(self.tr("递归扫描子目录"), self)
            self.recursive_check.setChecked(True)
            adv_form.addRow(self.tr("目录扫描"), self.recursive_check)

            self.conflict_combo = QComboBox(self)
            self.conflict_combo.addItem(self.tr("跳过"), ConflictPolicy.SKIP.value)
            self.conflict_combo.addItem(self.tr("覆盖"), ConflictPolicy.OVERWRITE.value)
            self.conflict_combo.addItem(self.tr("重命名"), ConflictPolicy.RENAME.value)
            adv_form.addRow(self.tr("冲突策略"), self.conflict_combo)

            self.webp_quality_spin = QSpinBox(self)
            self.webp_quality_spin.setRange(1, 100)
            self.webp_quality_spin.setValue(90)
            adv_form.addRow(self.tr("WebP 质量"), self.webp_quality_spin)

            self.avif_quality_spin = QSpinBox(self)
            self.avif_quality_spin.setRange(1, 100)
            self.avif_quality_spin.setValue(80)
            adv_form.addRow(self.tr("AVIF 质量"), self.avif_quality_spin)

            self.avif_speed_spin = QSpinBox(self)
            self.avif_speed_spin.setRange(0, 10)
            self.avif_speed_spin.setValue(6)
            adv_form.addRow(self.tr("AVIF 编码速度"), self.avif_speed_spin)

            self.auto_transform_check = QCheckBox(self.tr("按 EXIF 自动旋转"), self)
            self.auto_transform_check.setChecked(True)
            adv_form.addRow(self.tr("方向修正"), self.auto_transform_check)
        else:
            self.vcodec_combo = QComboBox(self)
            self.vcodec_combo.addItem(self.tr("自动 (按容器默认)"), "")
            for enc in _SW_ENCODERS:
                self.vcodec_combo.addItem(enc, enc)
            adv_form.addRow(self.tr("视频编码器"), self.vcodec_combo)

            self.quality_value_spin = QSpinBox(self)
            self.quality_value_spin.setRange(0, 100)
            self.quality_value_spin.setSpecialValueText(self.tr("按档位默认"))
            adv_form.addRow(self.tr("质量参数 (CRF/CQ/QP)"), self.quality_value_spin)

            self.preset_edit = QLineEdit(self)
            self.preset_edit.setPlaceholderText(self.tr("留空使用默认 preset"))
            adv_form.addRow(self.tr("编码预设 (preset)"), self.preset_edit)

            self.bit_depth_combo = QComboBox(self)
            self.bit_depth_combo.addItem(self.tr("自动"), "auto")
            self.bit_depth_combo.addItem("8-bit", "8")
            self.bit_depth_combo.addItem("10-bit", "10")
            adv_form.addRow(self.tr("位深"), self.bit_depth_combo)

            self.pix_fmt_combo = QComboBox(self)
            for label, val in (
                ("自动", ""),
                ("yuv420p", "yuv420p"),
                ("nv12", "nv12"),
                ("yuv420p10le", "yuv420p10le"),
                ("p010le", "p010le"),
            ):
                self.pix_fmt_combo.addItem(self.tr(label), val)
            adv_form.addRow(self.tr("像素格式"), self.pix_fmt_combo)

            self.hdr_mode_combo = QComboBox(self)
            self.hdr_mode_combo.addItem(self.tr("自动"), "auto")
            self.hdr_mode_combo.addItem(self.tr("保留 HDR"), "preserve")
            self.hdr_mode_combo.addItem(self.tr("转 SDR (zscale)"), "sdr")
            adv_form.addRow(self.tr("HDR 模式"), self.hdr_mode_combo)

            self.even_dims_check = QCheckBox(self.tr("强制偶数分辨率"), self)
            self.even_dims_check.setChecked(True)
            adv_form.addRow("", self.even_dims_check)

            self.copy_audio_check = QCheckBox(self.tr("保留音轨"), self)
            self.copy_audio_check.setChecked(True)
            adv_form.addRow(self.tr("音频"), self.copy_audio_check)

            self.audio_codec_combo = QComboBox(self)
            self.audio_codec_combo.addItem("copy", "copy")
            self.audio_codec_combo.addItem("aac", "aac")
            self.audio_codec_combo.addItem("libopus", "libopus")
            self.audio_codec_combo.addItem("libvorbis", "libvorbis")
            adv_form.addRow(self.tr("音频编码"), self.audio_codec_combo)

            self.copy_subs_check = QCheckBox(self.tr("保留字幕"), self)
            self.copy_subs_check.setChecked(True)
            adv_form.addRow(self.tr("字幕"), self.copy_subs_check)

            self.subtitle_policy_combo = QComboBox(self)
            self.subtitle_policy_combo.addItem(self.tr("严格校验"), "strict")
            self.subtitle_policy_combo.addItem(self.tr("跳过不兼容字幕"), "skip_incompatible")
            adv_form.addRow(self.tr("字幕策略"), self.subtitle_policy_combo)

            self.segment_seconds_spin = QDoubleSpinBox(self)
            self.segment_seconds_spin.setRange(5.0, 300.0)
            self.segment_seconds_spin.setSingleStep(5.0)
            self.segment_seconds_spin.setValue(30.0)
            adv_form.addRow(self.tr("分段时长 (秒)"), self.segment_seconds_spin)

        self.syncgap_spin = QSpinBox(self)
        self.syncgap_spin.setRange(1, 3)
        self.syncgap_spin.setValue(3)
        adv_form.addRow(self.tr("Real-CUGAN syncgap"), self.syncgap_spin)

        self.validation_label = QLabel("", self)
        self.validation_label.setProperty("status", "error")
        self.validation_label.setVisible(False)
        adv_form.addRow("", self.validation_label)

        self.advanced_box.setVisible(False)
        root.addWidget(self.advanced_box)

        self._connect_change_signals()

    def _connect_change_signals(self) -> None:
        self.tta_check.toggled.connect(self._on_any_change)
        self.tile_size_spin.valueChanged.connect(self._on_any_change)
        self.syncgap_spin.valueChanged.connect(self._on_any_change)
        self.scale_spin.valueChanged.connect(self._on_any_change)
        self.width_spin.valueChanged.connect(self._on_any_change)
        self.height_spin.valueChanged.connect(self._on_any_change)
        self.model_selector.model_changed.connect(self._on_any_change)
        if self._mode == "image":
            self.output_format_combo.currentIndexChanged.connect(self._on_any_change)
            self.recursive_check.toggled.connect(self._on_any_change)
            self.conflict_combo.currentIndexChanged.connect(self._on_any_change)
            self.webp_quality_spin.valueChanged.connect(self._on_any_change)
            self.avif_quality_spin.valueChanged.connect(self._on_any_change)
            self.avif_speed_spin.valueChanged.connect(self._on_any_change)
            self.auto_transform_check.toggled.connect(self._on_any_change)
        else:
            self.container_combo.currentIndexChanged.connect(self._on_any_change)
            self.quality_preset_combo.currentIndexChanged.connect(self._on_any_change)
            self.vcodec_combo.currentIndexChanged.connect(self._on_any_change)
            self.quality_value_spin.valueChanged.connect(self._on_any_change)
            self.preset_edit.textChanged.connect(self._on_any_change)
            self.bit_depth_combo.currentIndexChanged.connect(self._on_any_change)
            self.pix_fmt_combo.currentIndexChanged.connect(self._on_any_change)
            self.hdr_mode_combo.currentIndexChanged.connect(self._on_any_change)
            self.even_dims_check.toggled.connect(self._on_any_change)
            self.copy_audio_check.toggled.connect(self._on_any_change)
            self.audio_codec_combo.currentIndexChanged.connect(self._on_any_change)
            self.copy_subs_check.toggled.connect(self._on_any_change)
            self.subtitle_policy_combo.currentIndexChanged.connect(self._on_any_change)
            self.segment_seconds_spin.valueChanged.connect(self._on_any_change)

    def _browse_output_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, self.tr("选择输出目录"))
        if selected:
            self.output_dir_edit.setText(selected)

    @property
    def is_advanced_expanded(self) -> bool:
        """Return True if the collapsible advanced parameter section is visible."""
        return self._advanced_expanded

    def set_advanced_expanded(self, expanded: bool) -> None:
        """Expand or collapse the advanced parameter section."""
        self._advanced_expanded = bool(expanded)
        self.advanced_box.setVisible(self._advanced_expanded)
        self.toggle_advanced_btn.setChecked(self._advanced_expanded)
        self.toggle_advanced_btn.setText(
            f"▾ {self.tr('收起详细参数')}"
            if self._advanced_expanded
            else f"▸ {self.tr('展开详细参数')}"
        )
        self._update_badges_and_validation()

    def set_theme(self, effective_theme: str) -> None:
        """Propagate active theme to the embedded model selector."""
        self.model_selector.set_theme(effective_theme)

    def retranslate_ui(self) -> None:
        """Refresh translated labels on the embedded model selector."""
        self.model_selector.retranslate_ui()

    def set_models(self, grouped_models: Mapping[str, Sequence[ModelSpec]]) -> None:
        """Populate the model selector while preserving selection when possible."""
        self.model_selector.set_grouped_models(grouped_models)

    def set_ffmpeg_capabilities(self, caps: FfmpegCapabilities) -> None:
        """Update available video encoders and ``zscale`` support."""
        if self._mode != "video":
            return
        self._has_zscale = caps.has_zscale
        prev = self.vcodec_combo.currentData()
        self.vcodec_combo.clear()
        self.vcodec_combo.addItem(self.tr("自动 (按容器默认)"), "")
        sw_list = caps.sw_encoders if caps.sw_encoders else _SW_ENCODERS
        seen: set[str] = set()
        for enc in sw_list:
            if enc not in seen:
                self.vcodec_combo.addItem(enc, enc)
                seen.add(enc)
        for enc in caps.hw_encoders:
            if enc not in seen:
                self.vcodec_combo.addItem(f"{enc} (HW)", enc)
                seen.add(enc)
        if prev:
            idx = self.vcodec_combo.findData(prev)
            if idx >= 0:
                self.vcodec_combo.setCurrentIndex(idx)
        self._update_badges_and_validation()

    def selected_model_key(self) -> str:
        """Return the currently selected logical model key string."""
        return self.model_selector.selected_model_key()

    def tta_enabled(self) -> bool:
        """Return whether TTA is enabled."""
        return bool(self.tta_check.isChecked())

    def output_dir(self) -> str:
        """Return the configured output directory override string."""
        return self.output_dir_edit.text().strip()

    def recursive_enabled(self) -> bool:
        """Return recursive directory scan flag (image mode only)."""
        return bool(self.recursive_check.isChecked()) if self._mode == "image" else False

    def conflict_policy(self) -> ConflictPolicy:
        """Return selected conflict policy (image mode only)."""
        if self._mode != "image":
            return ConflictPolicy.SKIP
        return ConflictPolicy(str(self.conflict_combo.currentData() or ConflictPolicy.SKIP.value))

    def has_advanced_overrides(self) -> bool:
        """Return True if any advanced parameter differs from defaults."""
        if self.tta_check.isChecked() or self.tile_size_spin.value() != 0:
            return True
        if self.syncgap_spin.value() != 3:
            return True
        if self._mode == "image":
            return (
                not self.recursive_check.isChecked()
                or self.conflict_policy() != ConflictPolicy.SKIP
                or self.webp_quality_spin.value() != 90
                or self.avif_quality_spin.value() != 80
                or self.avif_speed_spin.value() != 6
                or not self.auto_transform_check.isChecked()
            )
        return self.build_video_params().has_advanced_overrides()

    def reset_advanced(self) -> None:
        """Reset all advanced fields back to their default values."""
        self.tta_check.setChecked(False)
        self.tile_size_spin.setValue(0)
        self.syncgap_spin.setValue(3)
        if self._mode == "image":
            self.recursive_check.setChecked(True)
            self.conflict_combo.setCurrentIndex(0)
            self.webp_quality_spin.setValue(90)
            self.avif_quality_spin.setValue(80)
            self.avif_speed_spin.setValue(6)
            self.auto_transform_check.setChecked(True)
        else:
            self.vcodec_combo.setCurrentIndex(0)
            self.quality_value_spin.setValue(0)
            self.preset_edit.clear()
            self.bit_depth_combo.setCurrentIndex(0)
            self.pix_fmt_combo.setCurrentIndex(0)
            self.hdr_mode_combo.setCurrentIndex(0)
            self.even_dims_check.setChecked(True)
            self.copy_audio_check.setChecked(True)
            self.audio_codec_combo.setCurrentIndex(0)
            self.copy_subs_check.setChecked(True)
            self.subtitle_policy_combo.setCurrentIndex(0)
            self.segment_seconds_spin.setValue(30.0)
        self._update_badges_and_validation()

    def validation_error(self) -> str:
        """Return a validation error message for incompatible video settings, if any."""
        if self._mode != "video":
            return ""
        container = str(self.container_combo.currentData() or "mkv")
        bit_depth = str(self.bit_depth_combo.currentData() or "auto")
        pix_fmt = str(self.pix_fmt_combo.currentData() or "") or None
        vcodec = str(
            self.vcodec_combo.currentData()
            or default_video_encoder_for_container(
                container, high_bit_depth=(bit_depth in ("10", "16"))
            )
        )
        err = validate_video_codec_combo(vcodec, bit_depth, pix_fmt, container=container)
        if err:
            return err
        hdr_mode = str(self.hdr_mode_combo.currentData() or "auto")
        if hdr_mode == "sdr" and not self._has_zscale:
            return self.tr("当前 FFmpeg 缺少 zscale 滤镜，无法转换为 SDR")
        return ""

    def is_valid(self) -> bool:
        """Return True when the current parameter combination is valid."""
        return self.validation_error() == ""

    def _on_any_change(self, *_args: object) -> None:
        self._update_badges_and_validation()
        self.params_changed.emit()

    def _update_badges_and_validation(self) -> None:
        has_override = self.has_advanced_overrides()
        show_badge = has_override and not self._advanced_expanded
        self.override_badge.setVisible(show_badge)
        self.reset_advanced_btn.setVisible(show_badge)

        if self._mode == "image":
            fmt = str(self.output_format_combo.currentData() or "auto")
            self.static_format_hint.setVisible(fmt in _STATIC_IMAGE_FORMATS)
            self.validation_label.setVisible(False)
        else:
            err = self.validation_error()
            self.validation_label.setText(err)
            self.validation_label.setVisible(bool(err))

    def build_image_params(self) -> ImageTaskParams:
        """Construct an immutable ``ImageTaskParams`` snapshot from current inputs."""
        return ImageTaskParams(
            scale=float(self.scale_spin.value()),
            width=int(self.width_spin.value()),
            height=int(self.height_spin.value()),
            output_format=str(self.output_format_combo.currentData() or "auto"),
            tile_size=int(self.tile_size_spin.value()),
            webp_quality=int(self.webp_quality_spin.value()),
            avif_quality=int(self.avif_quality_spin.value()),
            avif_speed=int(self.avif_speed_spin.value()),
            auto_transform=bool(self.auto_transform_check.isChecked()),
            realcugan_syncgap=int(self.syncgap_spin.value()),
        )

    def build_video_params(self) -> VideoTaskParams:
        """Construct an immutable ``VideoTaskParams`` snapshot from current inputs."""
        vcodec_raw = str(self.vcodec_combo.currentData() or "")
        pix_raw = str(self.pix_fmt_combo.currentData() or "")
        preset_raw = self.preset_edit.text().strip()
        q_val = self.quality_value_spin.value()
        return VideoTaskParams(
            scale=float(self.scale_spin.value()),
            width=int(self.width_spin.value()),
            height=int(self.height_spin.value()),
            container=str(self.container_combo.currentData() or "mkv"),
            quality_preset=QualityPreset(
                str(self.quality_preset_combo.currentData() or QualityPreset.BALANCED.value)
            ),
            tile_size=int(self.tile_size_spin.value()),
            vcodec=vcodec_raw or None,
            quality_value=int(q_val) if q_val > 0 else None,
            preset=preset_raw or None,
            bit_depth=str(self.bit_depth_combo.currentData() or "auto"),
            pix_fmt=pix_raw or None,
            hdr_mode=str(self.hdr_mode_combo.currentData() or "auto"),
            even_dimensions=bool(self.even_dims_check.isChecked()),
            copy_audio=bool(self.copy_audio_check.isChecked()),
            audio_codec=str(self.audio_codec_combo.currentData() or "copy"),
            copy_subtitles=bool(self.copy_subs_check.isChecked()),
            subtitle_policy=str(self.subtitle_policy_combo.currentData() or "strict"),
            segment_seconds=float(self.segment_seconds_spin.value()),
            realcugan_syncgap=int(self.syncgap_spin.value()),
        )
