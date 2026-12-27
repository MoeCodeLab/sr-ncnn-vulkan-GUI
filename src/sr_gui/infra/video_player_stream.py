"""External FFmpeg raw-frame and PCM audio streaming decoders for video playback."""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from sr_gui.domain.compare import (
    AudioStreamFormat,
    DecodedFrame,
    TimestampedFrame,
    VideoPlaybackSpec,
    parse_rational_str,
)
from sr_gui.infra.subprocess_utils import kill_process_now, subprocess_kwargs

logger = logging.getLogger("sr_gui.infra.video_player_stream")

VIDEO_PREVIEW_MAX_EDGE = 1920
VIDEO_FULLRES_MAX_EDGE = 4096
VIDEO_COMPARE_MAX_FPS = Fraction(60, 1)

_PREFETCH_MAX_FRAMES = 6
_HISTORY_MAX_FRAMES = 6
_STREAM_MAX_QUEUE_BYTES = 72 * 1024 * 1024  # 72 MiB per stream (<= 144 MiB paired)
_AUDIO_CHUNK_BYTES = 4096
_AUDIO_RING_MAX_BYTES = 96 * 1024  # ~0.5 s of 48kHz stereo s16le
_SEEK_BACKTRACK_S = 2.0
_STDERR_RING_LIMIT = 4096
_UNKNOWN_COLOR_VALUES = frozenset({"", "unknown", "unspecified", "reserved"})
_SWSCALE_MATRIX_MAP: dict[str, str] = {
    "bt709": "bt709",
    "bt470bg": "bt601",
    "smpte170m": "bt601",
    "smpte240m": "smpte240m",
    "fcc": "fcc",
    "bt2020nc": "bt2020",
    "bt2020c": "bt2020",
}
_HDR_TRANSFER_VALUES = frozenset({"smpte2084", "arib-std-b67"})


def _ensure_even(value: int) -> int:
    return max(2, (int(value) // 2) * 2)


def parse_sar_fraction(sar_str: str) -> Fraction:
    """Parse FFmpeg ``sample_aspect_ratio`` (``num:den`` or ``num/den``) safely."""
    raw = str(sar_str or "").strip()
    if not raw or raw in {"0:1", "0/1", "N/A", "unknown"}:
        return Fraction(1, 1)
    sep = ":" if ":" in raw else ("/" if "/" in raw else "")
    if not sep:
        return Fraction(1, 1)
    try:
        num_s, den_s = raw.split(sep, 1)
        num, den = int(num_s), int(den_s)
        if num <= 0 or den <= 0:
            return Fraction(1, 1)
        return Fraction(num, den)
    except ValueError:
        return Fraction(1, 1)


def compute_display_dimensions(
    width: int,
    height: int,
    *,
    rotation: int = 0,
    sar_str: str = "1:1",
) -> tuple[int, int]:
    """Compute post-rotation, SAR-corrected logical display dimensions."""
    w = max(2, int(width))
    h = max(2, int(height))
    rot = abs(int(rotation)) % 360
    if rot in (90, 270):
        w, h = h, w
    sar = parse_sar_fraction(sar_str)
    if sar != 1:
        if sar > 1:
            w = max(2, int(round(w * float(sar))))
        else:
            h = max(2, int(round(h / float(sar))))
    return w, h


def compute_even_target_size(
    display_w: int,
    display_h: int,
    max_edge: int,
) -> tuple[int, int, bool]:
    """Compute deterministic even ``(width, height, downsampled)`` bounded by ``max_edge``."""
    w = max(2, int(display_w))
    h = max(2, int(display_h))
    longest = max(w, h)
    if max_edge > 0 and longest > max_edge:
        scale = float(max_edge) / float(longest)
        return _ensure_even(int(round(w * scale))), _ensure_even(int(round(h * scale))), True
    return _ensure_even(w), _ensure_even(h), False


def resolve_input_color_args(spec: VideoPlaybackSpec) -> tuple[str, str]:
    """Return explicit ``(in_color_matrix, in_range)`` matching ``video_pipeline`` semantics."""
    raw_space = str(spec.color_space or "").strip().lower()
    matrix = _SWSCALE_MATRIX_MAP.get(raw_space)
    if not matrix:
        if spec.is_hdr:
            matrix = "bt2020"
        elif max(spec.orig_width, spec.orig_height) >= 720:
            matrix = "bt709"
        else:
            matrix = "bt601"

    raw_range = str(spec.color_range or "").strip().lower()
    if raw_range in ("pc", "jpeg", "full"):
        in_range = "pc"
    elif raw_range in _UNKNOWN_COLOR_VALUES and str(spec.pix_fmt or "").lower().startswith("yuvj"):
        in_range = "pc"
    else:
        in_range = "tv"
    return matrix, in_range


def clamp_compare_sync_fps(fps_str: str, fallback_fps: float = 24.0) -> tuple[str, float]:
    """Normalize a source rational frame rate and cap real-time pipe sync at 60 fps."""
    frac = parse_rational_str(fps_str, Fraction(0, 1))
    if frac <= 0:
        if fallback_fps > 0:
            frac = Fraction(fallback_fps).limit_denominator(1001)
        else:
            frac = Fraction(24, 1)
    if frac > VIDEO_COMPARE_MAX_FPS:
        # Preserve NTSC 1001 denominator when capping 119.88 -> 59.94.
        if frac.denominator == 1001 and frac.numerator > 60000:
            frac = Fraction(60000, 1001)
        else:
            frac = VIDEO_COMPARE_MAX_FPS
    return f"{frac.numerator}/{frac.denominator}", float(frac)


def build_video_decode_cmd(
    ffmpeg_path: str | Path,
    spec: VideoPlaybackSpec,
    *,
    sync_fps_str: str,
    frame_index: int,
    target_w: int,
    target_h: int,
    has_zscale: bool,
    single_frame: bool = False,
) -> list[str]:
    """Build exact-rational FFmpeg decode command shared by live stream and full-res extract.

    Both continuous streaming and paused full-res extraction use the exact same
    ``-copyts`` + ``-map 0:{idx}`` + ``setpts`` + ``fps`` timeline grid so frame ``k``
    always resolves to the identical source packet without floating-point drift.
    """
    fps_frac = parse_rational_str(sync_fps_str, Fraction(24, 1))
    if fps_frac <= 0:
        fps_frac = Fraction(24, 1)
    start_frac = parse_rational_str(spec.start_time_str, Fraction(0, 1))
    fmt_start_frac = parse_rational_str(spec.format_start_time_str, Fraction(0, 1))
    k = max(0, int(frame_index))
    rel_t = Fraction(k * fps_frac.denominator, fps_frac.numerator)
    abs_t = start_frac + rel_t

    cmd: list[str] = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if k > 0:
        # Input-level -ss adds ic->start_time internally; seek relative to format_start_time.
        # Omit redundant '-ss 0' near the start to avoid AVI/MKV zero-seek empty streams.
        rel_seek = float(abs_t - fmt_start_frac) - _SEEK_BACKTRACK_S
        if rel_seek > 0.05:
            cmd.extend(["-ss", f"{rel_seek:.6f}"])
    cmd.append("-copyts")
    cmd.extend(["-i", str(spec.path)])
    cmd.extend(["-map", f"0:{int(spec.video_stream_index)}", "-an", "-sn", "-dn"])

    vf_parts: list[str] = []
    if start_frac != 0:
        vf_parts.append(f"setpts=PTS-(({start_frac.numerator}/{start_frac.denominator})/TB)")
    vf_parts.append(
        f"fps={fps_frac.numerator}/{fps_frac.denominator}:"
        f"start_time={rel_t.numerator}/{rel_t.denominator}"
    )
    vf_parts.append("setpts=PTS-STARTPTS")

    fixed_w = _ensure_even(target_w)
    fixed_h = _ensure_even(target_h)
    if spec.is_hdr and has_zscale:
        vf_parts.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=pc,"
            f"scale={fixed_w}:{fixed_h}:flags=bilinear,setsar=1:1,format=rgb24"
        )
    else:
        in_matrix, in_range = resolve_input_color_args(spec)
        vf_parts.append(
            f"scale={fixed_w}:{fixed_h}:in_color_matrix={in_matrix}:"
            f"in_range={in_range}:out_range=pc:flags=bilinear,setsar=1:1,format=rgb24"
        )

    cmd.extend(["-vf", ",".join(vf_parts)])
    if single_frame:
        cmd.extend(["-frames:v", "1"])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    return cmd


def build_audio_decode_cmd(
    ffmpeg_path: str | Path,
    video_path: str | Path,
    *,
    target_s: float,
    fmt: AudioStreamFormat,
) -> list[str]:
    """Build external FFmpeg command streaming normalized PCM audio to stdout."""
    t = max(0.0, float(target_s))
    cmd: list[str] = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error", "-nostdin"]
    if t > _SEEK_BACKTRACK_S + 0.05:
        pre = t - _SEEK_BACKTRACK_S
        post = _SEEK_BACKTRACK_S
        cmd.extend(["-ss", f"{pre:.6f}", "-i", str(video_path), "-ss", f"{post:.6f}"])
    elif t > 0.001:
        cmd.extend(["-i", str(video_path), "-ss", f"{t:.6f}"])
    else:
        cmd.extend(["-i", str(video_path)])

    cmd.extend(
        [
            "-vn",
            "-sn",
            "-dn",
            "-ac",
            str(fmt.channels),
            "-ar",
            str(fmt.sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    return cmd


def _read_exact(stream: Any, size: int) -> bytes:
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    if remaining != 0:
        return b""
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _drain_stderr_ring(stream: Any, out_buf: bytearray, lock: threading.Lock) -> None:
    try:
        while True:
            chunk = stream.read(1024)
            if not chunk:
                break
            with lock:
                out_buf.extend(chunk)
                if len(out_buf) > _STDERR_RING_LIMIT:
                    del out_buf[: len(out_buf) - _STDERR_RING_LIMIT]
    except Exception:
        pass


class FfmpegVideoStream:
    """Bounded external-FFmpeg rawvideo reader with history ring and full-res extract."""

    def __init__(
        self,
        ffmpeg_path: str | Path,
        spec: VideoPlaybackSpec,
        *,
        sync_fps_str: str,
        has_zscale: bool = False,
        max_prefetch_frames: int = _PREFETCH_MAX_FRAMES,
        max_history_frames: int = _HISTORY_MAX_FRAMES,
        max_queue_bytes: int = _STREAM_MAX_QUEUE_BYTES,
    ) -> None:
        self._ffmpeg_path = str(ffmpeg_path)
        self._spec = spec
        self._sync_fps_str = sync_fps_str
        self._sync_fps_frac = parse_rational_str(sync_fps_str, Fraction(24, 1))
        if self._sync_fps_frac <= 0:
            self._sync_fps_frac = Fraction(24, 1)
        self._has_zscale = bool(has_zscale)

        self._preview_w = _ensure_even(spec.preview_width)
        self._preview_h = _ensure_even(spec.preview_height)
        self._frame_bytes = self._preview_w * self._preview_h * 3

        max_by_bytes = max(2, int(max_queue_bytes // max(1, self._frame_bytes)))
        self._prefetch_cap = max(2, min(int(max_prefetch_frames), max_by_bytes))
        self._history_cap = max(2, min(int(max_history_frames), max_by_bytes))

        self._lock = threading.Lock()
        self._generation = 0
        self._closed = False
        self._eof = True
        self._last_error = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._queue: queue.Queue[TimestampedFrame | None] = queue.Queue(maxsize=self._prefetch_cap)
        self._peeked: TimestampedFrame | None = None
        self._history: deque[TimestampedFrame] = deque(maxlen=self._history_cap)

    @property
    def spec(self) -> VideoPlaybackSpec:
        """Return the ``VideoPlaybackSpec`` bound to this stream."""
        return self._spec

    def _stop_current_session(self) -> None:
        with self._lock:
            self._generation += 1
            proc = self._proc
            reader = self._reader_thread
            stderr_t = self._stderr_thread
            stop_ev = self._stop_event
            q = self._queue
            self._proc = None
            self._reader_thread = None
            self._stderr_thread = None
            self._peeked = None

        # Safe teardown order (prevents pipe-full deadlock & BufferedReader re-entry):
        # 1) signal stop + drain queue to unblock producer thread
        stop_ev.set()
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

        # 2) kill read-only child immediately to release pipe write end
        if proc is not None:
            kill_process_now(proc, wait_timeout=0.5)

        # 3) join worker threads before closing pipe handles
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.0)
        if stderr_t is not None and stderr_t.is_alive():
            stderr_t.join(timeout=0.5)

        if proc is not None:
            for handle in (proc.stdout, proc.stderr, proc.stdin):
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass

    def start_at_frame(self, frame_index: int) -> TimestampedFrame | None:
        """Restart decoding at ``frame_index`` and return its first decoded frame."""
        if self._closed:
            return None
        self._stop_current_session()

        start_idx = max(0, int(frame_index))
        cmd = build_video_decode_cmd(
            self._ffmpeg_path,
            self._spec,
            sync_fps_str=self._sync_fps_str,
            frame_index=start_idx,
            target_w=self._preview_w,
            target_h=self._preview_h,
            has_zscale=self._has_zscale,
            single_frame=False,
        )

        stop_ev = threading.Event()
        q: queue.Queue[TimestampedFrame | None] = queue.Queue(maxsize=self._prefetch_cap)
        stderr_buf = bytearray()
        stderr_lock = threading.Lock()

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self._frame_bytes,
                **subprocess_kwargs(cancellable=True),
            )
        except Exception as exc:
            with self._lock:
                self._eof = True
                self._last_error = f"Failed to start ffmpeg video decoder: {exc}"
            return None

        with self._lock:
            gen = self._generation
            self._proc = proc
            self._stop_event = stop_ev
            self._queue = q
            self._peeked = None
            self._eof = False
            self._last_error = ""

        stderr_t = threading.Thread(
            target=_drain_stderr_ring,
            args=(proc.stderr, stderr_buf, stderr_lock),
            name=f"sr-vid-err-{gen}",
            daemon=True,
        )
        reader_t = threading.Thread(
            target=self._reader_loop,
            args=(gen, proc, q, stop_ev, start_idx, stderr_buf, stderr_lock),
            name=f"sr-vid-dec-{gen}",
            daemon=True,
        )
        with self._lock:
            self._stderr_thread = stderr_t
            self._reader_thread = reader_t
        stderr_t.start()
        reader_t.start()

        # Block until the first frame or EOF arrives for deterministic seek completion.
        first = self._wait_first_frame(gen, q, stop_ev, timeout_s=8.0)
        if first is not None:
            with self._lock:
                if gen == self._generation:
                    self._record_history_locked(first)
        return first

    def _wait_first_frame(
        self,
        gen: int,
        q: queue.Queue[TimestampedFrame | None],
        stop_ev: threading.Event,
        *,
        timeout_s: float,
    ) -> TimestampedFrame | None:
        try:
            item = q.get(timeout=timeout_s)
        except queue.Empty:
            return None
        if stop_ev.is_set() or gen != self._generation:
            return None
        if item is None:
            with self._lock:
                if gen == self._generation:
                    self._eof = True
            return None
        return item

    def _reader_loop(
        self,
        gen: int,
        proc: subprocess.Popen[bytes],
        q: queue.Queue[TimestampedFrame | None],
        stop_ev: threading.Event,
        start_idx: int,
        stderr_buf: bytearray,
        stderr_lock: threading.Lock,
    ) -> None:
        idx = start_idx
        fps = self._sync_fps_frac
        stdout = proc.stdout
        try:
            if stdout is not None:
                while not stop_ev.is_set():
                    raw = _read_exact(stdout, self._frame_bytes)
                    if not raw:
                        break
                    pts_s = float(Fraction(idx * fps.denominator, fps.numerator))
                    frame = DecodedFrame(
                        data=raw,
                        width=self._preview_w,
                        height=self._preview_h,
                        channels=3,
                        orig_width=self._spec.orig_width,
                        orig_height=self._spec.orig_height,
                        bit_depth=self._spec.bit_depth,
                        format_name="video",
                        downsampled=self._spec.downsampled,
                        frame_index=idx,
                    )
                    ts_frame = TimestampedFrame(
                        pts_s=pts_s,
                        frame_index=idx,
                        frame=frame,
                        is_full_res=not self._spec.downsampled,
                    )
                    idx += 1
                    while not stop_ev.is_set():
                        try:
                            q.put(ts_frame, timeout=0.05)
                            break
                        except queue.Full:
                            continue
        except Exception as exc:
            with self._lock:
                if gen == self._generation and not stop_ev.is_set():
                    self._last_error = str(exc)
        finally:
            if not stop_ev.is_set():
                try:
                    rc = proc.wait(timeout=1.0)
                except Exception:
                    rc = 0
                if rc not in (0, None):
                    with stderr_lock:
                        err_txt = stderr_buf.decode("utf-8", errors="replace").strip()
                    if err_txt:
                        with self._lock:
                            if gen == self._generation:
                                self._last_error = err_txt
            while not stop_ev.is_set():
                try:
                    q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass

    def _record_history_locked(self, frame: TimestampedFrame) -> None:
        if self._history and self._history[-1].frame_index == frame.frame_index:
            self._history[-1] = frame
            return
        self._history.append(frame)

    def peek_next(self) -> TimestampedFrame | None:
        """Return the next buffered frame without consuming it."""
        with self._lock:
            if self._peeked is not None:
                return self._peeked
            q = self._queue
        try:
            item = q.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            if item is None:
                self._eof = True
                return None
            self._peeked = item
            return item

    def pop_next(self) -> TimestampedFrame | None:
        """Consume and return the next buffered frame, saving it to the history ring."""
        frame = self.peek_next()
        if frame is None:
            return None
        with self._lock:
            self._peeked = None
            self._record_history_locked(frame)
        return frame

    def get_history_frame(self, frame_index: int) -> TimestampedFrame | None:
        """Return a cached frame from the reverse-step history ring if available."""
        target = int(frame_index)
        with self._lock:
            for item in reversed(self._history):
                if item.frame_index == target:
                    return item
        return None

    def extract_fullres_frame(
        self,
        frame_index: int,
        *,
        max_edge: int = VIDEO_FULLRES_MAX_EDGE,
        cancel_check: Callable[[], bool] | None = None,
    ) -> DecodedFrame | None:
        """Decode one full-resolution frame aligned strictly to ``frame_index``."""
        if cancel_check is not None and cancel_check():
            return None

        target_w, target_h, downsampled = compute_even_target_size(
            self._spec.orig_width,
            self._spec.orig_height,
            max_edge=max_edge,
        )
        frame_bytes = target_w * target_h * 3
        cmd = build_video_decode_cmd(
            self._ffmpeg_path,
            self._spec,
            sync_fps_str=self._sync_fps_str,
            frame_index=frame_index,
            target_w=target_w,
            target_h=target_h,
            has_zscale=self._has_zscale,
            single_frame=True,
        )

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **subprocess_kwargs(cancellable=True),
            )
        except Exception as exc:
            logger.warning("Full-res frame extraction failed to start: %s", exc)
            return None

        stderr_buf = bytearray()
        stderr_lock = threading.Lock()
        err_t = threading.Thread(
            target=_drain_stderr_ring,
            args=(proc.stderr, stderr_buf, stderr_lock),
            name="sr-vid-still-err",
            daemon=True,
        )
        err_t.start()

        out_chunks: list[bytes] = []
        read_done = threading.Event()

        def _read_worker() -> None:
            try:
                if proc.stdout is not None:
                    data = _read_exact(proc.stdout, frame_bytes)
                    if data:
                        out_chunks.append(data)
            finally:
                read_done.set()

        read_t = threading.Thread(target=_read_worker, name="sr-vid-still-read", daemon=True)
        read_t.start()

        cancelled = False
        while not read_done.wait(timeout=0.03):
            if cancel_check is not None and cancel_check():
                cancelled = True
                kill_process_now(proc, wait_timeout=0.5)
                break

        read_t.join(timeout=0.5)
        if not cancelled:
            try:
                proc.wait(timeout=2.0)
            except Exception:
                kill_process_now(proc, wait_timeout=0.5)
        err_t.join(timeout=0.3)
        for handle in (proc.stdout, proc.stderr, proc.stdin):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

        if cancelled or (cancel_check is not None and cancel_check()) or not out_chunks:
            return None

        return DecodedFrame(
            data=out_chunks[0],
            width=target_w,
            height=target_h,
            channels=3,
            orig_width=self._spec.orig_width,
            orig_height=self._spec.orig_height,
            bit_depth=self._spec.bit_depth,
            format_name="video",
            downsampled=downsampled,
            frame_index=max(0, int(frame_index)),
        )

    def is_eof(self) -> bool:
        """Return True when decoding hit EOF and no buffered frames remain."""
        with self._lock:
            return self._eof and self._peeked is None and self._queue.empty()

    def last_error(self) -> str:
        """Return the last recorded decoder error string."""
        with self._lock:
            return self._last_error

    def close(self) -> None:
        """Close the stream and immediately terminate its FFmpeg subprocess."""
        self._closed = True
        self._stop_current_session()
        with self._lock:
            self._history.clear()
            self._eof = True


class FfmpegAudioStream:
    """Bounded external-FFmpeg s16le PCM ring buffer with silence accounting."""

    def __init__(
        self,
        ffmpeg_path: str | Path,
        video_path: str | Path,
        *,
        fmt: AudioStreamFormat | None = None,
        max_buffer_bytes: int = _AUDIO_RING_MAX_BYTES,
    ) -> None:
        self._ffmpeg_path = str(ffmpeg_path)
        self._video_path = str(video_path)
        self._fmt = fmt or AudioStreamFormat()
        self._max_buffer_bytes = max(_AUDIO_CHUNK_BYTES * 4, int(max_buffer_bytes))

        self._lock = threading.Lock()
        self._space_cond = threading.Condition(self._lock)
        self._generation = 0
        self._closed = False
        self._eof = True
        self._buf = bytearray()
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    @property
    def format(self) -> AudioStreamFormat:
        """Return the normalized PCM format produced by this stream."""
        return self._fmt

    def _stop_current(self) -> None:
        with self._lock:
            self._generation += 1
            proc = self._proc
            reader = self._reader_thread
            stop_ev = self._stop_event
            self._proc = None
            self._reader_thread = None
            self._buf.clear()
            self._eof = True
            self._space_cond.notify_all()

        stop_ev.set()
        if proc is not None:
            kill_process_now(proc, wait_timeout=0.5)
        if reader is not None and reader.is_alive():
            reader.join(timeout=1.0)
        if proc is not None:
            for handle in (proc.stdout, proc.stderr, proc.stdin):
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass

    def start_at_time(self, target_s: float) -> None:
        """Restart PCM audio decoding at ``target_s`` seconds."""
        if self._closed:
            return
        self._stop_current()

        cmd = build_audio_decode_cmd(
            self._ffmpeg_path,
            self._video_path,
            target_s=target_s,
            fmt=self._fmt,
        )
        stop_ev = threading.Event()
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=_AUDIO_CHUNK_BYTES * 2,
                **subprocess_kwargs(cancellable=True),
            )
        except Exception as exc:
            logger.warning("Failed to start ffmpeg audio decoder: %s", exc)
            return

        with self._lock:
            gen = self._generation
            self._proc = proc
            self._stop_event = stop_ev
            self._eof = False
            self._buf.clear()

        reader = threading.Thread(
            target=self._reader_loop,
            args=(gen, proc, stop_ev),
            name=f"sr-aud-dec-{gen}",
            daemon=True,
        )
        with self._lock:
            self._reader_thread = reader
        reader.start()

    def _reader_loop(
        self,
        gen: int,
        proc: subprocess.Popen[bytes],
        stop_ev: threading.Event,
    ) -> None:
        stdout = proc.stdout
        try:
            if stdout is not None:
                while not stop_ev.is_set():
                    chunk = stdout.read(_AUDIO_CHUNK_BYTES)
                    if not chunk:
                        break
                    with self._lock:
                        while (
                            len(self._buf) >= self._max_buffer_bytes
                            and not stop_ev.is_set()
                            and gen == self._generation
                        ):
                            self._space_cond.wait(timeout=0.05)
                        if stop_ev.is_set() or gen != self._generation:
                            break
                        self._buf.extend(chunk)
        finally:
            with self._lock:
                if gen == self._generation:
                    self._eof = True
                    self._space_cond.notify_all()

    def read_pcm(self, max_bytes: int) -> tuple[bytes, int]:
        """Non-blockingly read PCM bytes, reporting any silence padding injected."""
        frame_align = self._fmt.channels * self._fmt.sample_width_bytes
        want = max(0, (int(max_bytes) // frame_align) * frame_align)
        if want == 0:
            return b"", 0

        with self._lock:
            avail = len(self._buf)
            if avail > 0:
                take = min(want, (avail // frame_align) * frame_align)
                if take > 0:
                    data = bytes(self._buf[:take])
                    del self._buf[:take]
                    self._space_cond.notify_all()
                    return data, 0
            if self._eof:
                return b"", 0

        # Temporary underrun while decoder is still alive: pad bounded silence to avoid pops
        # and report its exact byte count so the Audio Master clock excludes it.
        pad = min(want, _AUDIO_CHUNK_BYTES)
        return bytes(pad), pad

    def is_eof(self) -> bool:
        """Return True when the audio decoder finished and the buffer is empty."""
        with self._lock:
            return self._eof and len(self._buf) == 0

    def close(self) -> None:
        """Stop decoding and release subprocess resources."""
        self._closed = True
        self._stop_current()
