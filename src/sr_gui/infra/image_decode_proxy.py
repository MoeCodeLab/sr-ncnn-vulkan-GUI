"""Off-thread pure-Python image and animated frame proxy (zero PySide6/FFmpeg)."""

from __future__ import annotations

import io
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps

from sr_gui.domain.compare import DecodedFrame

STATIC_MAX_EDGE = 8192
ANIMATION_MAX_EDGE = 1920
ANIMATION_MAX_FRAMES = 32
ANIMATION_MAX_BYTES = 64 * 1024 * 1024

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JXL_CODESTREAM_MAGIC = b"\xff\x0a"
_JXL_CONTAINER_MAGIC = b"\x00\x00\x00\x0cJXL "
_AVIF_STRICT_BRANDS: frozenset[bytes] = frozenset({b"avif", b"avis"})
_AVIF_FALLBACK_BRANDS: frozenset[bytes] = frozenset({b"mif1", b"miaf"})
_NON_AVIF_ISOBMFF_MAJORS: frozenset[bytes] = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"msf1", b"mp41", b"mp42", b"isom"}
)


class RawDecodeGateway(Protocol):
    """Protocol satisfied by ``MediaCodecGateway`` for stateless raw decoding."""

    def decode_raw(
        self,
        data: bytes,
        *,
        max_edge: int = 0,
        auto_transform: bool | None = None,
    ) -> DecodedFrame:
        """Decode image bytes into contiguous 8-bit RGB/RGBA pixels."""


def _is_jxl_bytes(data: bytes, source_path: Path | None = None) -> bool:
    if source_path is not None and source_path.suffix.lower() == ".jxl":
        return True
    return data.startswith(_JXL_CODESTREAM_MAGIC) or data.startswith(_JXL_CONTAINER_MAGIC)


def _is_avif_bytes(data: bytes, source_path: Path | None = None) -> bool:
    if source_path is not None and source_path.suffix.lower() == ".avif":
        return True
    if len(data) < 12 or data[4:8] != b"ftyp":
        return False
    raw_box_size = struct.unpack(">I", data[0:4])[0]
    if raw_box_size == 0:
        box_size = min(len(data), 64)
    elif raw_box_size < 12:
        return False
    else:
        box_size = min(raw_box_size, len(data), 64)

    major = data[8:12]
    if major in _AVIF_STRICT_BRANDS:
        return True

    compat_brands = [data[off : off + 4] for off in range(16, box_size - 3, 4)]
    if any(brand in _AVIF_STRICT_BRANDS for brand in compat_brands):
        return True

    if major in _NON_AVIF_ISOBMFF_MAJORS:
        return False
    return major in _AVIF_FALLBACK_BRANDS or any(
        brand in _AVIF_FALLBACK_BRANDS for brand in compat_brands
    )


def _is_16bit_png_bytes(data: bytes) -> bool:
    if len(data) < 26 or not data.startswith(_PNG_SIGNATURE):
        return False
    chunk_type = data[12:16]
    if chunk_type != b"IHDR":
        return False
    bit_depth = struct.unpack(">B", data[24:25])[0]
    return bool(bit_depth == 16)


def _load_source_bytes(source: str | Path | bytes) -> tuple[bytes, Path | None]:
    if isinstance(source, bytes):
        return source, None
    path = Path(source)
    return path.read_bytes(), path


def _pil_to_decoded_frame(
    img: Image.Image,
    *,
    orig_width: int,
    orig_height: int,
    max_edge: int,
    format_name: str,
    frame_index: int = 0,
    delay_ms: int = 0,
) -> DecodedFrame:
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    normalized = img.convert("RGBA" if has_alpha else "RGB")
    downsampled = False
    if max_edge > 0 and max(normalized.width, normalized.height) > max_edge:
        scale = max_edge / float(max(normalized.width, normalized.height))
        new_w = max(1, int(round(normalized.width * scale)))
        new_h = max(1, int(round(normalized.height * scale)))
        normalized = normalized.resize((new_w, new_h), Image.Resampling.LANCZOS)
        downsampled = True
    elif normalized.width < orig_width or normalized.height < orig_height:
        downsampled = True

    channels = 4 if normalized.mode == "RGBA" else 3
    return DecodedFrame(
        data=normalized.tobytes(),
        width=normalized.width,
        height=normalized.height,
        channels=channels,
        orig_width=orig_width,
        orig_height=orig_height,
        bit_depth=8,
        format_name=format_name,
        downsampled=downsampled,
        frame_index=frame_index,
        delay_ms=delay_ms,
    )


class AnimatedFrameSequence:
    """Disposal-aware sequential animation decoder with a bounded LRU ring."""

    def __init__(
        self,
        data: bytes,
        *,
        max_edge: int = ANIMATION_MAX_EDGE,
        max_frames: int = ANIMATION_MAX_FRAMES,
        max_bytes: int = ANIMATION_MAX_BYTES,
    ) -> None:
        self._max_edge = int(max_edge)
        self._max_frames = max(1, int(max_frames))
        self._max_bytes = max(1, int(max_bytes))
        self._img: Image.Image | None = Image.open(io.BytesIO(data))
        self._format_name = (self._img.format or "").lower()
        self._orig_width = int(self._img.width)
        self._orig_height = int(self._img.height)
        self._delays_ms: tuple[int, ...] = self._index_delays(self._img)

        self._cache: OrderedDict[int, DecodedFrame] = OrderedDict()
        self._cache_bytes = 0
        self._cursor_index = -1
        self._canvas: Image.Image | None = None
        self._prev_canvas: Image.Image | None = None

    @staticmethod
    def _index_delays(img: Image.Image) -> tuple[int, ...]:
        n_frames = max(1, int(getattr(img, "n_frames", 1)))
        delays: list[int] = []
        for idx in range(n_frames):
            img.seek(idx)
            raw_dur = img.info.get("duration", 100)
            try:
                dur = int(round(float(raw_dur)))
            except (TypeError, ValueError):
                dur = 100
            delays.append(max(10, dur if dur > 0 else 100))
        img.seek(0)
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

    def _reset_compositor(self) -> None:
        self._cursor_index = -1
        self._canvas = Image.new("RGBA", (self._orig_width, self._orig_height), (0, 0, 0, 0))
        self._prev_canvas = None

    def _advance_to(self, target_index: int) -> DecodedFrame:
        if self._img is None:
            raise RuntimeError("AnimatedFrameSequence is closed")

        if self._canvas is None or target_index <= self._cursor_index:
            self._reset_compositor()
        assert self._canvas is not None

        latest_frame: DecodedFrame | None = None
        for idx in range(self._cursor_index + 1, target_index + 1):
            self._img.seek(idx)
            disposal = int(getattr(self._img, "disposal_method", 0) or 0)
            if disposal == 3:
                self._prev_canvas = self._canvas.copy()
            else:
                self._prev_canvas = None

            rgba = self._img.convert("RGBA")
            frame_copy = self._canvas.copy()
            frame_copy.alpha_composite(rgba)
            composed = frame_copy

            if idx == target_index or (target_index - idx) < self._max_frames:
                decoded = _pil_to_decoded_frame(
                    composed,
                    orig_width=self._orig_width,
                    orig_height=self._orig_height,
                    max_edge=self._max_edge,
                    format_name=self._format_name,
                    frame_index=idx,
                    delay_ms=self._delays_ms[idx],
                )
                self._store_frame(decoded)
                latest_frame = decoded

            # Apply disposal method for the next frame.
            if disposal == 2:
                self._canvas = Image.new(
                    "RGBA", (self._orig_width, self._orig_height), (0, 0, 0, 0)
                )
            elif disposal == 3 and self._prev_canvas is not None:
                self._canvas = self._prev_canvas
            else:
                self._canvas = composed
            self._cursor_index = idx

        assert latest_frame is not None
        return latest_frame

    def get_frame(self, index: int) -> DecodedFrame:
        """Return decoded frame ``index``, compositing sequentially if uncached."""
        if self._img is None:
            raise RuntimeError("AnimatedFrameSequence is closed")
        clamped = max(0, min(int(index), len(self._delays_ms) - 1))
        cached = self._cache.get(clamped)
        if cached is not None:
            self._cache.move_to_end(clamped)
            return cached
        return self._advance_to(clamped)

    def clear(self) -> None:
        """Release all cached decoded frames and compositor buffers."""
        self._cache.clear()
        self._cache_bytes = 0
        self._cursor_index = -1
        self._canvas = None
        self._prev_canvas = None

    def close(self) -> None:
        """Clear cached buffers and close the underlying Pillow handle."""
        self.clear()
        if self._img is not None:
            self._img.close()
            self._img = None


class ImageDecodeProxy:
    """Pure-Python off-thread decoder routing JXL/AVIF/16-bit PNG via ``decode_raw``."""

    def __init__(self, media_gateway: RawDecodeGateway | None = None) -> None:
        self._media_gateway = media_gateway

    def decode_static(
        self,
        source: str | Path | bytes,
        *,
        max_edge: int = STATIC_MAX_EDGE,
        auto_transform: bool = True,
    ) -> DecodedFrame:
        """Decode a static image into contiguous 8-bit RGB/RGBA pixels."""
        data, path = _load_source_bytes(source)

        if _is_jxl_bytes(data, path) or _is_avif_bytes(data, path) or _is_16bit_png_bytes(data):
            if self._media_gateway is None:
                raise RuntimeError(
                    "MediaCodecGateway is required to decode JXL, AVIF, or 16-bit PNG"
                )
            return self._media_gateway.decode_raw(
                data,
                max_edge=max_edge,
                auto_transform=auto_transform,
            )

        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").lower()
            oriented = ImageOps.exif_transpose(img) if auto_transform else img
            if oriented is None:
                oriented = img
            orig_w = int(oriented.width)
            orig_h = int(oriented.height)
            return _pil_to_decoded_frame(
                oriented,
                orig_width=orig_w,
                orig_height=orig_h,
                max_edge=max_edge,
                format_name=fmt,
            )

    def is_animated(self, source: str | Path | bytes) -> bool:
        """Return True if ``source`` contains more than one animation frame."""
        data, path = _load_source_bytes(source)
        if _is_jxl_bytes(data, path):
            return False
        try:
            with Image.open(io.BytesIO(data)) as img:
                return int(getattr(img, "n_frames", 1)) > 1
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
        """Open a disposal-aware animated frame sequence with bounded LRU memory."""
        data, _ = _load_source_bytes(source)
        return AnimatedFrameSequence(
            data,
            max_edge=max_edge,
            max_frames=max_frames,
            max_bytes=max_bytes,
        )
