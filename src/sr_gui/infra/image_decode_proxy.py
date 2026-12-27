"""Off-thread image and animated frame proxy powered by ``sr_vulkan`` (zero Pillow/PySide6)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Protocol

from sr_gui.domain.compare import DecodedFrame
from sr_gui.infra.media_gateway import MediaCodecGateway

STATIC_MAX_EDGE = 8192
ANIMATION_MAX_EDGE = 1920
ANIMATION_MAX_FRAMES = 32
ANIMATION_MAX_BYTES = 64 * 1024 * 1024


class RawDecodeGateway(Protocol):
    """Protocol satisfied by ``MediaCodecGateway`` for stateless image/animation decoding."""

    def decode_raw(
        self,
        data: bytes,
        *,
        max_edge: int = 0,
        auto_transform: bool | None = None,
    ) -> DecodedFrame:
        """Decode image bytes into contiguous 8-bit RGB/RGBA pixels."""

    def probe_image(
        self,
        data: bytes,
        *,
        auto_transform: bool | None = None,
    ) -> dict[str, Any]:
        """Probe image header metadata without full pixel decode."""

    def open_anim_decoder(
        self,
        data: bytes,
        *,
        max_edge: int = 0,
        auto_transform: bool | None = None,
        pixel_format: str = "auto",
    ) -> Any:
        """Open a streaming frame-by-frame animated image decoder."""


def _load_source_bytes(source: str | Path | bytes) -> tuple[bytes, Path | None]:
    if isinstance(source, bytes):
        return source, None
    path = Path(source)
    return path.read_bytes(), path


class AnimatedFrameSequence:
    """Streaming ``sr_vulkan.AnimDecoder`` animation sequence with a bounded LRU ring."""

    def __init__(
        self,
        data: bytes,
        *,
        media_gateway: RawDecodeGateway | None = None,
        max_edge: int = ANIMATION_MAX_EDGE,
        max_frames: int = ANIMATION_MAX_FRAMES,
        max_bytes: int = ANIMATION_MAX_BYTES,
        auto_transform: bool | None = None,
    ) -> None:
        self._max_edge = int(max_edge)
        self._max_frames = max(1, int(max_frames))
        self._max_bytes = max(1, int(max_bytes))
        gateway = media_gateway if media_gateway is not None else MediaCodecGateway()
        self._decoder: Any = gateway.open_anim_decoder(
            data,
            max_edge=self._max_edge,
            auto_transform=auto_transform,
            pixel_format="rgba",
        )
        if not bool(getattr(self._decoder, "isValid", False)):
            err = str(getattr(self._decoder, "error", "") or "Failed to open animation")
            self._decoder.close()
            self._decoder = None
            raise RuntimeError(err)

        self._format_name = str(getattr(self._decoder, "format", "") or "").lower()
        self._orig_width = int(
            getattr(self._decoder, "origWidth", 0) or getattr(self._decoder, "width", 0) or 0
        )
        self._orig_height = int(
            getattr(self._decoder, "origHeight", 0) or getattr(self._decoder, "height", 0) or 0
        )

        self._cache: OrderedDict[int, DecodedFrame] = OrderedDict()
        self._cache_bytes = 0
        self._cursor_index = -1
        self._delays_ms: tuple[int, ...] = self._index_delays()

    def _raw_to_frame(
        self,
        raw: dict[str, Any],
        *,
        frame_index: int,
        delay_ms: int,
    ) -> DecodedFrame:
        pixels = raw.get("data")
        err = str(raw.get("error", "") or "")
        if pixels is None or err:
            raise RuntimeError(err or f"Failed to decode animation frame {frame_index}")
        width = int(raw.get("width", 0) or 0)
        height = int(raw.get("height", 0) or 0)
        channels = int(raw.get("channels", 4) or 4)
        orig_w = self._orig_width or width
        orig_h = self._orig_height or height
        downsampled = (width < orig_w) or (height < orig_h)
        return DecodedFrame(
            data=bytes(pixels),
            width=width,
            height=height,
            channels=channels,
            orig_width=orig_w,
            orig_height=orig_h,
            bit_depth=8,
            format_name=self._format_name,
            downsampled=downsampled,
            frame_index=frame_index,
            delay_ms=delay_ms,
        )

    def _index_delays(self) -> tuple[int, ...]:
        assert self._decoder is not None
        delays: list[int] = []
        idx = 0
        while True:
            raw = self._decoder.nextFrame()
            if raw is None:
                break
            raw_dur = raw.get("durationMs", 100)
            try:
                dur = int(round(float(raw_dur)))
            except (TypeError, ValueError):
                dur = 100
            normalized_dur = max(10, dur if dur > 0 else 100)
            delays.append(normalized_dur)
            if idx == 0:
                frame0 = self._raw_to_frame(raw, frame_index=0, delay_ms=normalized_dur)
                self._store_frame(frame0)
            idx += 1

        if not delays:
            self.close()
            raise RuntimeError("Animation contains no decodable frames")

        self._decoder.reset()
        self._cursor_index = -1
        return tuple(delays)

    @property
    def frame_count(self) -> int:
        """Return total number of frames in the sequence."""
        return len(self._delays_ms)

    @property
    def delays_ms(self) -> tuple[int, ...]:
        """Return per-frame durations in milliseconds."""
        return self._delays_ms

    @property
    def format_name(self) -> str:
        """Return detected container format name."""
        return self._format_name

    @property
    def cached_frame_count(self) -> int:
        """Return the number of frames currently held in the LRU ring."""
        return len(self._cache)

    @property
    def cached_bytes(self) -> int:
        """Return total pixel byte size currently held in the LRU ring."""
        return self._cache_bytes

    def _evict_if_needed(self) -> None:
        while self._cache and (
            len(self._cache) > self._max_frames or self._cache_bytes > self._max_bytes
        ):
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted.data)

    def _store_frame(self, frame: DecodedFrame) -> None:
        idx = frame.frame_index
        if idx in self._cache:
            old = self._cache.pop(idx)
            self._cache_bytes -= len(old.data)
        self._cache[idx] = frame
        self._cache_bytes += len(frame.data)
        self._cache.move_to_end(idx)
        self._evict_if_needed()

    def _advance_to(self, target_index: int) -> DecodedFrame:
        if self._decoder is None:
            raise RuntimeError("AnimatedFrameSequence is closed")

        if target_index <= self._cursor_index:
            if not bool(self._decoder.reset()):
                raise RuntimeError("Failed to reset animation decoder")
            self._cursor_index = -1

        latest_frame: DecodedFrame | None = None
        for idx in range(self._cursor_index + 1, target_index + 1):
            raw = self._decoder.nextFrame()
            if raw is None:
                raise RuntimeError(f"Animation ended unexpectedly before frame {idx}")
            self._cursor_index = idx
            if idx == target_index or (target_index - idx) < self._max_frames:
                decoded = self._raw_to_frame(
                    raw,
                    frame_index=idx,
                    delay_ms=self._delays_ms[idx],
                )
                self._store_frame(decoded)
                latest_frame = decoded

        assert latest_frame is not None
        return latest_frame

    def get_frame(self, index: int) -> DecodedFrame:
        """Return decoded frame ``index``, streaming sequentially if uncached."""
        if self._decoder is None:
            raise RuntimeError("AnimatedFrameSequence is closed")
        clamped = max(0, min(int(index), len(self._delays_ms) - 1))
        cached = self._cache.get(clamped)
        if cached is not None:
            self._cache.move_to_end(clamped)
            return cached
        return self._advance_to(clamped)

    def clear(self) -> None:
        """Release all cached decoded frames."""
        self._cache.clear()
        self._cache_bytes = 0
        self._cursor_index = -1

    def close(self) -> None:
        """Clear cached buffers and close the underlying ``sr_vulkan`` decoder."""
        self.clear()
        if self._decoder is not None:
            try:
                self._decoder.close()
            finally:
                self._decoder = None


class ImageDecodeProxy:
    """Off-thread image and animation decoder backed entirely by ``sr_vulkan``."""

    def __init__(self, media_gateway: RawDecodeGateway | None = None) -> None:
        self._media_gateway = media_gateway

    def _get_gateway(self) -> RawDecodeGateway:
        if self._media_gateway is None:
            self._media_gateway = MediaCodecGateway()
        return self._media_gateway

    def decode_static(
        self,
        source: str | Path | bytes,
        *,
        max_edge: int = STATIC_MAX_EDGE,
        auto_transform: bool = True,
    ) -> DecodedFrame:
        """Decode a static image into contiguous 8-bit RGB/RGBA pixels via ``decode_raw``."""
        data, _ = _load_source_bytes(source)
        frame = self._get_gateway().decode_raw(
            data,
            max_edge=max_edge,
            auto_transform=auto_transform,
        )
        if frame.error or not frame.data:
            raise RuntimeError(frame.error or "Failed to decode image")
        return frame

    def is_animated(self, source: str | Path | bytes) -> bool:
        """Return True if ``source`` is an animated image (GIF/WebP/APNG/JXL/AVIF)."""
        data, _ = _load_source_bytes(source)
        try:
            info = self._get_gateway().probe_image(data)
            return bool(info.get("isAnimated", False))
        except Exception:
            return False

    def open_animation(
        self,
        source: str | Path | bytes,
        *,
        max_edge: int = ANIMATION_MAX_EDGE,
        max_frames: int = ANIMATION_MAX_FRAMES,
        max_bytes: int = ANIMATION_MAX_BYTES,
    ) -> AnimatedFrameSequence:
        """Open a streaming animated frame sequence with bounded LRU memory."""
        data, _ = _load_source_bytes(source)
        return AnimatedFrameSequence(
            data,
            media_gateway=self._get_gateway(),
            max_edge=max_edge,
            max_frames=max_frames,
            max_bytes=max_bytes,
        )
