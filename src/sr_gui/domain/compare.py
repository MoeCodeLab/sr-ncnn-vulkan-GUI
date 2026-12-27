"""Pure domain models and protocols for image/video comparison and playback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Literal, Protocol


class CompareEntryKind(str, Enum):
    """Source entry mode that opened the active comparison session."""

    BATCH_ITEM = "batch_item"
    QUICK_RUN = "quick_run"
    MANUAL_PAIR = "manual_pair"
    VIDEO_TASK = "video_task"
    VIDEO_MANUAL_PAIR = "video_pair"
    VIDEO_SINGLE = "video_single"


class PlaybackState(str, Enum):
    """Lifecycle states of a video playback controller."""

    STOPPED = "stopped"
    PLAYING = "playing"
    PAUSED = "paused"
    BUFFERING = "buffering"
    ENDED = "ended"
    ERROR = "error"


class SingleVideoEngineKind(str, Enum):
    """Active playback backend for single-video preview sessions."""

    LIBMPV = "libmpv"
    FFMPEG_PIPE = "ffmpeg_pipe"


@dataclass(frozen=True)
class DecodedFrame:
    """Contiguous 8-bit RGB or RGBA pixel buffer decoded off the UI thread."""

    data: bytes
    width: int
    height: int
    channels: int
    orig_width: int
    orig_height: int
    bit_depth: int = 8
    format_name: str = ""
    downsampled: bool = False
    frame_index: int = 0
    delay_ms: int = 0
    error: str = ""


@dataclass(frozen=True)
class CompareSource:
    """Metadata describing one side (before or after) of a comparison pair."""

    label: str
    path: str | None = None
    file_size_bytes: int = 0
    width: int = 0
    height: int = 0
    format_name: str = ""
    bit_depth: int = 8
    is_animated: bool = False

    @classmethod
    def empty(cls) -> CompareSource:
        """Return an empty sentinel source for single-view playback sessions."""
        return cls(label="")


@dataclass(frozen=True)
class CompareMetrics:
    """Optional model and timing metrics displayed in the comparison HUD."""

    model_name: str = ""
    tick_s: float = 0.0
    decode_tick_s: float = 0.0
    proc_tick_s: float = 0.0
    encode_tick_s: float = 0.0

    @property
    def has_timings(self) -> bool:
        """Return True if any non-zero processing timing is present."""
        return (
            self.tick_s > 0.0
            or self.decode_tick_s > 0.0
            or self.proc_tick_s > 0.0
            or self.encode_tick_s > 0.0
        )


@dataclass(frozen=True)
class AnimationTimeline:
    """Master-clock timeline locking before and after animation frame indices."""

    before_delays_ms: tuple[int, ...]
    after_delays_ms: tuple[int, ...]
    default_delay_ms: int = 100

    @property
    def effective_frame_count(self) -> int:
        """Return the synchronized frame count clamped to the shorter sequence."""
        if not self.before_delays_ms and not self.after_delays_ms:
            return 0
        if not self.before_delays_ms:
            return len(self.after_delays_ms)
        if not self.after_delays_ms:
            return len(self.before_delays_ms)
        return min(len(self.before_delays_ms), len(self.after_delays_ms))

    @property
    def frame_count_mismatch(self) -> bool:
        """Return True when both sides exist and have different frame counts."""
        return (
            bool(self.before_delays_ms)
            and bool(self.after_delays_ms)
            and len(self.before_delays_ms) != len(self.after_delays_ms)
        )

    def delay_for_frame(self, index: int) -> int:
        """Return the positive frame delay (ms) for ``index``."""
        count = self.effective_frame_count
        if count == 0:
            return self.default_delay_ms
        safe_idx = index % count
        source = self.before_delays_ms or self.after_delays_ms
        delay = source[safe_idx] if safe_idx < len(source) else self.default_delay_ms
        return max(10, int(delay))

    def clamp_frame(self, index: int) -> int:
        """Clamp ``index`` into ``[0, effective_frame_count - 1]``."""
        count = self.effective_frame_count
        if count == 0:
            return 0
        return max(0, min(index, count - 1))

    def next_frame(self, current: int, *, loop: bool = True) -> int:
        """Advance to the next synchronized frame index."""
        count = self.effective_frame_count
        if count == 0:
            return 0
        if loop:
            return (current + 1) % count
        return min(count - 1, current + 1)

    def prev_frame(self, current: int, *, loop: bool = True) -> int:
        """Step backward to the previous synchronized frame index."""
        count = self.effective_frame_count
        if count == 0:
            return 0
        if loop:
            return (current - 1) % count
        return max(0, current - 1)


def parse_rational_str(value: str, default: Fraction = Fraction(0, 1)) -> Fraction:
    """Parse an integer, decimal, or ``num/den`` string into an exact ``Fraction``."""
    raw = str(value or "").strip()
    if not raw or raw.lower() in {"n/a", "nan", "inf", "unknown"}:
        return default
    try:
        if "/" in raw:
            num_s, den_s = raw.split("/", 1)
            den = int(den_s)
            if den == 0:
                return default
            return Fraction(int(num_s), den)
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return default


@dataclass(frozen=True)
class AudioStreamFormat:
    """Normalized PCM format produced by the audio decode pipe."""

    sample_rate: int = 48000
    channels: int = 2
    sample_width_bytes: int = 2

    @property
    def bytes_per_second(self) -> int:
        """Return PCM byte rate per second."""
        return self.sample_rate * self.channels * self.sample_width_bytes


@dataclass(frozen=True)
class VideoPlaybackSpec:
    """Probed video stream metadata with exact rational timing and geometry."""

    path: str
    orig_width: int
    orig_height: int
    preview_width: int
    preview_height: int
    fps: float
    fps_str: str = "24/1"
    start_time_str: str = "0/1"
    format_start_time_str: str = "0/1"
    sar_str: str = "1:1"
    rotation: int = 0
    duration_s: float = 0.0
    total_frames: int = 0
    video_stream_index: int = 0
    pix_fmt: str = ""
    bit_depth: int = 8
    color_space: str = ""
    color_primaries: str = ""
    color_trc: str = ""
    color_range: str = ""
    has_audio: bool = False
    is_hdr: bool = False
    is_vfr: bool = False
    downsampled: bool = False


@dataclass(frozen=True)
class VideoTimeline:
    """Exact-rational master timeline shared across single or paired video streams."""

    before: VideoPlaybackSpec
    after: VideoPlaybackSpec | None = None
    sync_fps_str: str = "24/1"
    sync_fps: float = 24.0
    duration_s: float = 0.0
    total_frames: int = 0
    duration_mismatch: bool = False
    fps_mismatch: bool = False
    audio_side: Literal["before", "after", "none"] = "none"

    @property
    def is_single(self) -> bool:
        """Return True when only a single video source is attached."""
        return self.after is None

    @property
    def sync_fps_fraction(self) -> Fraction:
        """Return positive exact rational sync frame rate."""
        frac = parse_rational_str(self.sync_fps_str, Fraction(24, 1))
        if frac <= 0:
            if self.sync_fps > 0:
                return Fraction(self.sync_fps).limit_denominator(1001)
            return Fraction(24, 1)
        return frac

    def clamp_frame(self, frame_index: int) -> int:
        """Clamp ``frame_index`` into the valid synchronized frame range."""
        if self.total_frames <= 0:
            return max(0, int(frame_index))
        return max(0, min(int(frame_index), self.total_frames - 1))

    def frame_to_fraction(self, frame_index: int) -> Fraction:
        """Convert integer ``frame_index`` into an exact relative timestamp."""
        fps = self.sync_fps_fraction
        safe = max(0, int(frame_index))
        return Fraction(safe * fps.denominator, fps.numerator)

    def frame_to_seconds(self, frame_index: int) -> float:
        """Convert integer ``frame_index`` into relative seconds."""
        return float(self.frame_to_fraction(frame_index))

    def seconds_to_frame(self, time_s: float) -> int:
        """Convert relative seconds into the nearest clamped integer frame index."""
        clamped_t = max(0.0, float(time_s))
        if self.duration_s > 0.0:
            clamped_t = min(clamped_t, self.duration_s)
        fps = self.sync_fps_fraction
        idx = int(round(clamped_t * float(fps)))
        return self.clamp_frame(idx)


@dataclass(frozen=True)
class TimestampedFrame:
    """Single decoded video frame tagged with its exact synchronized index and PTS."""

    pts_s: float
    frame_index: int
    frame: DecodedFrame
    is_full_res: bool = False


class VideoFrameStreamProtocol(Protocol):
    """Abstract video frame decoder stream used by ``VideoPlaybackController``."""

    def start_at_frame(self, frame_index: int) -> TimestampedFrame | None:
        """Restart decoding at ``frame_index`` and return its first frame if available."""

    def peek_next(self) -> TimestampedFrame | None:
        """Return the next queued frame without consuming it."""

    def pop_next(self) -> TimestampedFrame | None:
        """Consume and return the next queued frame, recording it in the history ring."""

    def get_history_frame(self, frame_index: int) -> TimestampedFrame | None:
        """Return a cached frame from the bounded reverse-step history ring if present."""

    def extract_fullres_frame(
        self,
        frame_index: int,
        *,
        max_edge: int = 4096,
        cancel_check: Callable[[], bool] | None = None,
    ) -> DecodedFrame | None:
        """Decode a single full-resolution still frame aligned to ``frame_index``."""

    def is_eof(self) -> bool:
        """Return True when the underlying stream reached EOF and no frames remain."""

    def last_error(self) -> str:
        """Return the most recent non-empty decoder error string, if any."""

    def close(self) -> None:
        """Terminate background reader threads and subprocesses immediately."""


class AudioPcmStreamProtocol(Protocol):
    """Abstract PCM audio decoder stream supplying ``AudioSinkProtocol``."""

    def start_at_time(self, target_s: float) -> None:
        """Restart audio decoding from ``target_s`` seconds."""

    def read_pcm(self, max_bytes: int) -> tuple[bytes, int]:
        """Read up to ``max_bytes`` of PCM and return ``(pcm_bytes, silence_bytes)``."""

    def is_eof(self) -> bool:
        """Return True when the audio decoder reached EOF and its buffer is drained."""

    def close(self) -> None:
        """Terminate the audio decoder subprocess and background thread."""


class AudioSinkProtocol(Protocol):
    """UI-provided audio output sink keeping ``core/`` strictly Qt-free."""

    def is_available(self) -> bool:
        """Return True if an audio output device can be opened."""

    def start(
        self,
        fmt: AudioStreamFormat,
        read_pcm: Callable[[int], tuple[bytes, int]],
    ) -> bool:
        """Begin pulling PCM chunks from ``read_pcm`` on the audio backend."""

    def suspend(self) -> None:
        """Pause hardware playback while retaining buffer state."""

    def resume(self) -> None:
        """Resume suspended hardware playback."""

    def stop(self) -> None:
        """Stop hardware playback and detach the pull callback."""

    def set_volume(self, volume: float) -> None:
        """Set linear volume in ``[0.0, 1.0]``."""

    def set_muted(self, muted: bool) -> None:
        """Enable or disable audio mute."""

    def media_played_seconds(self) -> float:
        """Return elapsed real media seconds played since ``start()`` (excluding silence)."""


@dataclass(frozen=True)
class CompareSession:
    """In-memory active comparison session state."""

    entry_kind: CompareEntryKind
    before: CompareSource
    after: CompareSource
    metrics: CompareMetrics | None = None
    timeline: AnimationTimeline | None = None
    before_downsampled: bool = False
    after_downsampled: bool = False
    video_timeline: VideoTimeline | None = None
    is_single_view: bool = False
    single_engine: SingleVideoEngineKind | None = None
    hdr_tonemap_missing: bool = False

    @property
    def show_model_and_timings(self) -> bool:
        """Show model/timing HUD fields only for SR-produced comparisons."""
        return (
            self.entry_kind
            in (
                CompareEntryKind.BATCH_ITEM,
                CompareEntryKind.QUICK_RUN,
                CompareEntryKind.VIDEO_TASK,
            )
            and self.metrics is not None
        )
