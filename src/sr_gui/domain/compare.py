"""Pure domain models for the before/after comparison viewer."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CompareEntryKind(str, Enum):
    """Source entry mode that opened the active comparison session."""

    BATCH_ITEM = "batch_item"
    QUICK_RUN = "quick_run"
    MANUAL_PAIR = "manual_pair"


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

    @property
    def show_model_and_timings(self) -> bool:
        """Hide model and timing HUD fields for manual local pairs."""
        return self.entry_kind != CompareEntryKind.MANUAL_PAIR and self.metrics is not None
