"""Pure domain models, enums, and codec presets for image and video jobs."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class ImageTaskStatus(str, Enum):
    """Lifecycle states for a batch image super-resolution task."""

    QUEUED = "QUEUED"
    SCANNING = "SCANNING"
    RUNNING = "RUNNING"
    PAUSING = "PAUSING"
    PAUSED = "PAUSED"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    COMPLETED_WITH_ERRORS = "COMPLETED_WITH_ERRORS"
    FAILED = "FAILED"


class ImageItemStatus(str, Enum):
    """Processing states for an individual image within a batch task."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    DONE = "DONE"
    SKIPPED = "SKIPPED"
    FAILED = "FAILED"


class ConflictPolicy(str, Enum):
    """Policy used when a planned output file already exists or collides."""

    SKIP = "skip"
    OVERWRITE = "overwrite"
    RENAME = "rename"


class VideoTaskStatus(str, Enum):
    """Lifecycle states for a segmented video super-resolution task."""

    QUEUED = "QUEUED"
    PROBING = "PROBING"
    RUNNING = "RUNNING"
    PAUSING = "PAUSING"
    PAUSED = "PAUSED"
    CONCATENATING = "CONCATENATING"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class VideoFrameRateStatus(str, Enum):
    """Certainty of frame-rate cadence detection for a video task."""

    UNKNOWN = "unknown"
    INCOMPLETE = "incomplete"
    CFR = "cfr"
    VFR = "vfr"


class QualityPreset(str, Enum):
    """Simplified video quality presets mapped per encoder."""

    HIGH = "high"
    BALANCED = "balanced"
    SMALL = "small"


SUPPORTED_VIDEO_INPUT_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm",
    ".m4v",
    ".flv",
    ".ts",
    ".m2ts",
    ".mts",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".vob",
    ".ogv",
    ".3gp",
    ".3g2",
    ".rmvb",
    ".rm",
    ".asf",
    ".f4v",
    ".mxf",
)

SUPPORTED_VIDEO_OUTPUT_CONTAINERS: tuple[str, ...] = (
    "mkv",
    "mp4",
    "mov",
    "m4v",
    "webm",
    "ts",
    "avi",
    "flv",
)


def default_video_encoder_for_container(
    container: str,
    *,
    high_bit_depth: bool = False,
) -> str:
    """Return the default video encoder for ``container`` and target bit depth."""
    cont = container.strip().lower()
    if cont == "webm":
        return "libvpx-vp9"
    if cont == "flv":
        return "libx264"
    return "libx265" if high_bit_depth else "libx264"


@dataclass(frozen=True)
class EncoderPresetSpec:
    """Default quality and preset values for one encoder and quality tier."""

    quality_value: int
    preset: str | None = None


VIDEO_ENCODER_PRESETS: dict[str, dict[QualityPreset, EncoderPresetSpec]] = {
    "libx264": {
        QualityPreset.HIGH: EncoderPresetSpec(16, "slow"),
        QualityPreset.BALANCED: EncoderPresetSpec(20, "medium"),
        QualityPreset.SMALL: EncoderPresetSpec(24, "medium"),
    },
    "libx265": {
        QualityPreset.HIGH: EncoderPresetSpec(18, "slow"),
        QualityPreset.BALANCED: EncoderPresetSpec(22, "medium"),
        QualityPreset.SMALL: EncoderPresetSpec(26, "medium"),
    },
    "libvpx-vp9": {
        QualityPreset.HIGH: EncoderPresetSpec(24, "2"),
        QualityPreset.BALANCED: EncoderPresetSpec(30, "4"),
        QualityPreset.SMALL: EncoderPresetSpec(36, "5"),
    },
    "libsvtav1": {
        QualityPreset.HIGH: EncoderPresetSpec(26, "5"),
        QualityPreset.BALANCED: EncoderPresetSpec(32, "7"),
        QualityPreset.SMALL: EncoderPresetSpec(38, "9"),
    },
    "libaom-av1": {
        QualityPreset.HIGH: EncoderPresetSpec(24, "4"),
        QualityPreset.BALANCED: EncoderPresetSpec(30, "6"),
        QualityPreset.SMALL: EncoderPresetSpec(36, "8"),
    },
    "av1_nvenc": {
        QualityPreset.HIGH: EncoderPresetSpec(20, "p5"),
        QualityPreset.BALANCED: EncoderPresetSpec(25, "p4"),
        QualityPreset.SMALL: EncoderPresetSpec(30, "p3"),
    },
    "av1_qsv": {
        QualityPreset.HIGH: EncoderPresetSpec(20),
        QualityPreset.BALANCED: EncoderPresetSpec(25),
        QualityPreset.SMALL: EncoderPresetSpec(30),
    },
    "av1_amf": {
        QualityPreset.HIGH: EncoderPresetSpec(20),
        QualityPreset.BALANCED: EncoderPresetSpec(25),
        QualityPreset.SMALL: EncoderPresetSpec(30),
    },
    "av1_vaapi": {
        QualityPreset.HIGH: EncoderPresetSpec(20),
        QualityPreset.BALANCED: EncoderPresetSpec(25),
        QualityPreset.SMALL: EncoderPresetSpec(30),
    },
    "av1_mf": {
        QualityPreset.HIGH: EncoderPresetSpec(85),
        QualityPreset.BALANCED: EncoderPresetSpec(70),
        QualityPreset.SMALL: EncoderPresetSpec(55),
    },
    "vp9_qsv": {
        QualityPreset.HIGH: EncoderPresetSpec(22),
        QualityPreset.BALANCED: EncoderPresetSpec(28),
        QualityPreset.SMALL: EncoderPresetSpec(34),
    },
    "vp9_vaapi": {
        QualityPreset.HIGH: EncoderPresetSpec(22),
        QualityPreset.BALANCED: EncoderPresetSpec(28),
        QualityPreset.SMALL: EncoderPresetSpec(34),
    },
    "h264_nvenc": {
        QualityPreset.HIGH: EncoderPresetSpec(18, "p5"),
        QualityPreset.BALANCED: EncoderPresetSpec(22, "p4"),
        QualityPreset.SMALL: EncoderPresetSpec(27, "p3"),
    },
    "hevc_nvenc": {
        QualityPreset.HIGH: EncoderPresetSpec(18, "p5"),
        QualityPreset.BALANCED: EncoderPresetSpec(22, "p4"),
        QualityPreset.SMALL: EncoderPresetSpec(27, "p3"),
    },
    "h264_qsv": {
        QualityPreset.HIGH: EncoderPresetSpec(18),
        QualityPreset.BALANCED: EncoderPresetSpec(22),
        QualityPreset.SMALL: EncoderPresetSpec(27),
    },
    "hevc_qsv": {
        QualityPreset.HIGH: EncoderPresetSpec(18),
        QualityPreset.BALANCED: EncoderPresetSpec(22),
        QualityPreset.SMALL: EncoderPresetSpec(27),
    },
    "h264_amf": {
        QualityPreset.HIGH: EncoderPresetSpec(18),
        QualityPreset.BALANCED: EncoderPresetSpec(22),
        QualityPreset.SMALL: EncoderPresetSpec(27),
    },
    "hevc_amf": {
        QualityPreset.HIGH: EncoderPresetSpec(18),
        QualityPreset.BALANCED: EncoderPresetSpec(22),
        QualityPreset.SMALL: EncoderPresetSpec(27),
    },
    "h264_vaapi": {
        QualityPreset.HIGH: EncoderPresetSpec(18),
        QualityPreset.BALANCED: EncoderPresetSpec(22),
        QualityPreset.SMALL: EncoderPresetSpec(27),
    },
    "hevc_vaapi": {
        QualityPreset.HIGH: EncoderPresetSpec(18),
        QualityPreset.BALANCED: EncoderPresetSpec(22),
        QualityPreset.SMALL: EncoderPresetSpec(27),
    },
    "h264_mf": {
        QualityPreset.HIGH: EncoderPresetSpec(85),
        QualityPreset.BALANCED: EncoderPresetSpec(70),
        QualityPreset.SMALL: EncoderPresetSpec(55),
    },
    "hevc_mf": {
        QualityPreset.HIGH: EncoderPresetSpec(85),
        QualityPreset.BALANCED: EncoderPresetSpec(70),
        QualityPreset.SMALL: EncoderPresetSpec(55),
    },
    "h264_videotoolbox": {
        QualityPreset.HIGH: EncoderPresetSpec(75),
        QualityPreset.BALANCED: EncoderPresetSpec(60),
        QualityPreset.SMALL: EncoderPresetSpec(45),
    },
    "hevc_videotoolbox": {
        QualityPreset.HIGH: EncoderPresetSpec(75),
        QualityPreset.BALANCED: EncoderPresetSpec(60),
        QualityPreset.SMALL: EncoderPresetSpec(45),
    },
}

CODEC_BPP_FACTORS: dict[str, dict[QualityPreset, float]] = {
    "libx264": {QualityPreset.HIGH: 0.22, QualityPreset.BALANCED: 0.14, QualityPreset.SMALL: 0.08},
    "libx265": {QualityPreset.HIGH: 0.15, QualityPreset.BALANCED: 0.09, QualityPreset.SMALL: 0.05},
    "libvpx-vp9": {
        QualityPreset.HIGH: 0.14,
        QualityPreset.BALANCED: 0.08,
        QualityPreset.SMALL: 0.05,
    },
    "libsvtav1": {
        QualityPreset.HIGH: 0.12,
        QualityPreset.BALANCED: 0.07,
        QualityPreset.SMALL: 0.04,
    },
    "libaom-av1": {
        QualityPreset.HIGH: 0.12,
        QualityPreset.BALANCED: 0.07,
        QualityPreset.SMALL: 0.04,
    },
    "av1_nvenc": {
        QualityPreset.HIGH: 0.14,
        QualityPreset.BALANCED: 0.08,
        QualityPreset.SMALL: 0.05,
    },
    "av1_qsv": {QualityPreset.HIGH: 0.14, QualityPreset.BALANCED: 0.08, QualityPreset.SMALL: 0.05},
    "av1_amf": {QualityPreset.HIGH: 0.15, QualityPreset.BALANCED: 0.09, QualityPreset.SMALL: 0.05},
    "av1_vaapi": {
        QualityPreset.HIGH: 0.15,
        QualityPreset.BALANCED: 0.09,
        QualityPreset.SMALL: 0.05,
    },
    "av1_mf": {QualityPreset.HIGH: 0.15, QualityPreset.BALANCED: 0.09, QualityPreset.SMALL: 0.05},
    "vp9_qsv": {QualityPreset.HIGH: 0.16, QualityPreset.BALANCED: 0.10, QualityPreset.SMALL: 0.06},
    "vp9_vaapi": {
        QualityPreset.HIGH: 0.16,
        QualityPreset.BALANCED: 0.10,
        QualityPreset.SMALL: 0.06,
    },
    "h264_nvenc": {
        QualityPreset.HIGH: 0.20,
        QualityPreset.BALANCED: 0.12,
        QualityPreset.SMALL: 0.07,
    },
    "hevc_nvenc": {
        QualityPreset.HIGH: 0.20,
        QualityPreset.BALANCED: 0.12,
        QualityPreset.SMALL: 0.07,
    },
    "h264_qsv": {QualityPreset.HIGH: 0.20, QualityPreset.BALANCED: 0.12, QualityPreset.SMALL: 0.07},
    "hevc_qsv": {QualityPreset.HIGH: 0.20, QualityPreset.BALANCED: 0.12, QualityPreset.SMALL: 0.07},
    "h264_amf": {QualityPreset.HIGH: 0.22, QualityPreset.BALANCED: 0.14, QualityPreset.SMALL: 0.08},
    "hevc_amf": {QualityPreset.HIGH: 0.22, QualityPreset.BALANCED: 0.14, QualityPreset.SMALL: 0.08},
    "h264_vaapi": {
        QualityPreset.HIGH: 0.22,
        QualityPreset.BALANCED: 0.14,
        QualityPreset.SMALL: 0.08,
    },
    "hevc_vaapi": {
        QualityPreset.HIGH: 0.22,
        QualityPreset.BALANCED: 0.14,
        QualityPreset.SMALL: 0.08,
    },
    "h264_mf": {QualityPreset.HIGH: 0.22, QualityPreset.BALANCED: 0.14, QualityPreset.SMALL: 0.08},
    "hevc_mf": {QualityPreset.HIGH: 0.22, QualityPreset.BALANCED: 0.14, QualityPreset.SMALL: 0.08},
    "h264_videotoolbox": {
        QualityPreset.HIGH: 0.20,
        QualityPreset.BALANCED: 0.12,
        QualityPreset.SMALL: 0.07,
    },
    "hevc_videotoolbox": {
        QualityPreset.HIGH: 0.20,
        QualityPreset.BALANCED: 0.12,
        QualityPreset.SMALL: 0.07,
    },
}


def resolve_video_quality_defaults(
    vcodec: str,
    quality_preset: QualityPreset = QualityPreset.BALANCED,
) -> EncoderPresetSpec:
    """Resolve default quality value and encoder preset for ``vcodec``."""
    encoder_map = VIDEO_ENCODER_PRESETS.get(vcodec) or VIDEO_ENCODER_PRESETS["libx264"]
    return encoder_map[quality_preset]


def get_codec_bpp_factor(
    vcodec: str,
    quality_preset: QualityPreset = QualityPreset.BALANCED,
) -> float:
    """Return the disk-space estimation bpp factor for ``vcodec`` and quality tier."""
    encoder_map = CODEC_BPP_FACTORS.get(vcodec) or CODEC_BPP_FACTORS["libx264"]
    return encoder_map[quality_preset]


@dataclass(frozen=True)
class ImageTaskParams:
    """Snapshot of per-task image super-resolution parameters."""

    scale: float = 2.0
    width: int = 0
    height: int = 0
    output_format: str = "auto"
    tile_size: int = 0
    webp_quality: int = 90
    avif_quality: int = 80
    avif_speed: int = 6
    auto_transform: bool = True
    realcugan_syncgap: int = 3

    def has_advanced_overrides(self) -> bool:
        """Return True if any advanced parameter differs from its default."""
        return (
            self.tile_size != 0
            or self.webp_quality != 90
            or self.avif_quality != 80
            or self.avif_speed != 6
            or self.auto_transform is not True
            or self.realcugan_syncgap != 3
        )

    def reset_advanced_to_defaults(self) -> ImageTaskParams:
        """Return a copy with advanced parameters reset to defaults."""
        return ImageTaskParams(
            scale=self.scale,
            width=self.width,
            height=self.height,
            output_format=self.output_format,
            tile_size=0,
            webp_quality=90,
            avif_quality=80,
            avif_speed=6,
            auto_transform=True,
            realcugan_syncgap=3,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters for ``image_tasks.params_json``."""
        return {
            "scale": float(self.scale),
            "width": int(self.width),
            "height": int(self.height),
            "output_format": self.output_format,
            "tile_size": int(self.tile_size),
            "webp_quality": int(self.webp_quality),
            "avif_quality": int(self.avif_quality),
            "avif_speed": int(self.avif_speed),
            "auto_transform": bool(self.auto_transform),
            "realcugan_syncgap": int(self.realcugan_syncgap),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImageTaskParams:
        """Deserialize parameters from ``image_tasks.params_json``."""
        return cls(
            scale=float(data.get("scale", 2.0)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            output_format=str(data.get("output_format", "auto")),
            tile_size=int(data.get("tile_size", 0)),
            webp_quality=int(data.get("webp_quality", 90)),
            avif_quality=int(data.get("avif_quality", 80)),
            avif_speed=int(data.get("avif_speed", 6)),
            auto_transform=bool(data.get("auto_transform", True)),
            realcugan_syncgap=int(data.get("realcugan_syncgap", 3)),
        )


@dataclass(frozen=True)
class ImageTask:
    """Persisted batch image super-resolution task record."""

    id: str
    name: str
    input_root: str | None
    input_paths: tuple[str, ...]
    output_root: str
    recursive: bool
    conflict_policy: ConflictPolicy
    model_key: str
    tta: bool
    params: ImageTaskParams
    status: ImageTaskStatus
    total_count: int = 0
    done_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass(frozen=True)
class ImageTaskItem:
    """Persisted per-image record belonging to an ``ImageTask``."""

    id: int | None
    task_id: str
    src_path: str
    dst_path: str
    status: ImageItemStatus
    in_w: int = 0
    in_h: int = 0
    out_w: int = 0
    out_h: int = 0
    in_fmt: str = ""
    out_fmt: str = ""
    bit_depth: int = 8
    is_animated: bool = False
    tick_s: float = 0.0
    decode_tick_s: float = 0.0
    proc_tick_s: float = 0.0
    encode_tick_s: float = 0.0
    error_msg: str = ""


@dataclass(frozen=True)
class VideoTaskParams:
    """Snapshot of per-task video super-resolution and encoding parameters."""

    scale: float = 2.0
    width: int = 0
    height: int = 0
    container: str = "mkv"
    quality_preset: QualityPreset = QualityPreset.BALANCED
    tile_size: int = 0
    vcodec: str | None = None
    quality_value: int | None = None
    preset: str | None = None
    bit_depth: str = "auto"
    pix_fmt: str | None = None
    hdr_mode: str = "auto"
    even_dimensions: bool = True
    copy_audio: bool = True
    audio_codec: str = "copy"
    copy_subtitles: bool = True
    subtitle_policy: str = "strict"
    segment_seconds: float = 30.0
    realcugan_syncgap: int = 3

    def has_advanced_overrides(self) -> bool:
        """Return True if any advanced video option differs from its default."""
        return (
            self.tile_size != 0
            or self.vcodec is not None
            or self.quality_value is not None
            or self.preset is not None
            or self.bit_depth != "auto"
            or self.pix_fmt is not None
            or self.hdr_mode != "auto"
            or self.even_dimensions is not True
            or self.copy_audio is not True
            or self.audio_codec != "copy"
            or self.copy_subtitles is not True
            or self.subtitle_policy != "strict"
            or self.segment_seconds != 30.0
            or self.realcugan_syncgap != 3
        )

    def reset_advanced_to_defaults(self) -> VideoTaskParams:
        """Return a copy with advanced video parameters reset to defaults."""
        return VideoTaskParams(
            scale=self.scale,
            width=self.width,
            height=self.height,
            container=self.container,
            quality_preset=self.quality_preset,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters for ``video_tasks.params_json``."""
        return {
            "scale": float(self.scale),
            "width": int(self.width),
            "height": int(self.height),
            "container": self.container,
            "quality_preset": self.quality_preset.value,
            "tile_size": int(self.tile_size),
            "vcodec": self.vcodec,
            "quality_value": self.quality_value,
            "preset": self.preset,
            "bit_depth": self.bit_depth,
            "pix_fmt": self.pix_fmt,
            "hdr_mode": self.hdr_mode,
            "even_dimensions": bool(self.even_dimensions),
            "copy_audio": bool(self.copy_audio),
            "audio_codec": self.audio_codec,
            "copy_subtitles": bool(self.copy_subtitles),
            "subtitle_policy": self.subtitle_policy,
            "segment_seconds": float(self.segment_seconds),
            "realcugan_syncgap": int(self.realcugan_syncgap),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoTaskParams:
        """Deserialize parameters from ``video_tasks.params_json``."""
        preset_raw = str(data.get("quality_preset", QualityPreset.BALANCED.value))
        try:
            q_preset = QualityPreset(preset_raw)
        except ValueError:
            q_preset = QualityPreset.BALANCED
        q_val = data.get("quality_value")
        return cls(
            scale=float(data.get("scale", 2.0)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            container=str(data.get("container", "mkv")),
            quality_preset=q_preset,
            tile_size=int(data.get("tile_size", 0)),
            vcodec=str(data["vcodec"]) if data.get("vcodec") is not None else None,
            quality_value=int(q_val) if q_val is not None else None,
            preset=str(data["preset"]) if data.get("preset") is not None else None,
            bit_depth=str(data.get("bit_depth", "auto")),
            pix_fmt=str(data["pix_fmt"]) if data.get("pix_fmt") is not None else None,
            hdr_mode=str(data.get("hdr_mode", "auto")),
            even_dimensions=bool(data.get("even_dimensions", True)),
            copy_audio=bool(data.get("copy_audio", True)),
            audio_codec=str(data.get("audio_codec", "copy")),
            copy_subtitles=bool(data.get("copy_subtitles", True)),
            subtitle_policy=str(data.get("subtitle_policy", "strict")),
            segment_seconds=float(data.get("segment_seconds", 30.0)),
            realcugan_syncgap=int(data.get("realcugan_syncgap", 3)),
        )


@dataclass(frozen=True)
class VideoTask:
    """Persisted segmented video super-resolution task record."""

    id: str
    name: str
    src_path: str
    dst_path: str
    work_dir: str
    model_key: str
    tta: bool
    params: VideoTaskParams
    status: VideoTaskStatus
    is_vfr: bool = False
    vfr_status: VideoFrameRateStatus = VideoFrameRateStatus.UNKNOWN
    allow_vfr_to_cfr: bool = False
    total_frames: int = 0
    done_frames: int = 0
    total_segments: int = 0
    done_segments: int = 0
    elapsed_s: float = 0.0
    error_msg: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0


class VideoControlHandle(Protocol):
    """Protocol abstracting video task cancellation and graceful segment-seal pause."""

    @property
    def is_cancelled(self) -> bool:
        """Return True if immediate cancellation has been requested."""

    @property
    def is_graceful_stop(self) -> bool:
        """Return True if graceful segment-seal pause has been requested."""

    def cancel(self) -> None:
        """Request immediate abort of the active video operation."""

    def request_graceful_stop(self) -> None:
        """Request sealing the current segment cleanly before stopping."""


@dataclass(frozen=True)
class FfmpegCapabilities:
    """Availability and feature summary for FFmpeg/FFprobe binaries."""

    available: bool
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    version: str = ""
    hw_encoders: tuple[str, ...] = ()
    sw_encoders: tuple[str, ...] = ()
    has_zscale: bool = False
    error: str = ""


@dataclass(frozen=True)
class VideoProbeInfo:
    """Domain representation of probed video stream metadata."""

    width: int
    height: int
    fps: float
    fps_str: str
    r_fps_str: str
    start_time_str: str
    total_frames: int
    duration: float
    pix_fmt: str
    bit_depth: int
    format_start_time_str: str = "0/1"
    mux_start_time_str: str = ""
    sar_str: str = "1:1"
    color_primaries: str = ""
    color_trc: str = ""
    color_space: str = ""
    color_range: str = ""
    is_hdr: bool = False
    hdr_master_display: str = ""
    hdr_max_cll: str = ""
    is_vfr: bool = False
    vfr_scan_incomplete: bool = False
    has_audio: bool = False
    audio_codecs: tuple[str, ...] = ()
    audio_channels: tuple[int, ...] = ()
    has_subtitles: bool = False
    subtitle_streams: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    rotation: int = 0
    used_ffprobe: bool = False
    video_stream_index: int = 0
    video_stream_count: int = 1
    stream_nb_frames: int = 0
    stream_duration: float = 0.0


@dataclass(frozen=True)
class ProcessImageResult:
    """Domain representation of an image inference or conversion result."""

    data: bytes | None
    format: str = ""
    in_format: str = ""
    in_width: int = 0
    in_height: int = 0
    out_width: int = 0
    out_height: int = 0
    bit_depth: int = 8
    model_index: int = -1
    is_animated: bool = False
    tick_s: float = 0.0
    decode_tick_s: float = 0.0
    proc_tick_s: float = 0.0
    encode_tick_s: float = 0.0
    error: str = ""
    error_code: str = "ok"


@dataclass(frozen=True)
class VideoSegmentReport:
    """Metadata emitted when a video segment is verified and committed."""

    index: int
    start_frame: int
    actual_frames: int
    file_path: str
    bytes: int
    is_final: bool
    elapsed: float


@dataclass(frozen=True)
class VideoProgressReport:
    """Progress snapshot emitted during segmented video super-resolution."""

    stage: str
    frames: int
    total_frames: int
    percent: float
    fps: float
    avg_fps: float
    elapsed: float
    paused_time: float
    eta: float | None
    paused: bool
    proc_tick: float
    segment_index: int
    total_segments: int


@dataclass(frozen=True)
class VideoRunResult:
    """Completion summary returned by segmented video super-resolution."""

    output_path: str
    frames: int
    total_frames: int
    in_width: int
    in_height: int
    out_width: int
    out_height: int
    in_bit_depth: int
    proc_bit_depth: int
    out_pix_fmt: str
    vcodec: str
    fps: float
    tick: float
    paused_time: float
    proc_tick: float
    avg_fps: float
    cancelled: bool = False
    paused: bool = False
