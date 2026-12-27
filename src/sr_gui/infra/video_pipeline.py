"""Segmented FFmpeg-piped video super-resolution pipeline for ``sr-ncnn-vulkan-GUI``."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import heapq
import json
import logging
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO, TypedDict

logger = logging.getLogger("sr_gui.infra.video_pipeline")

_UNSET: Any = object()
_PIPELINE_QUEUE_SIZE = 2
_PIPELINE_QUEUE_MEM_BUDGET_BYTES = 128 * 1024 * 1024  # 128 MiB cap per async pipe queue
_GRACEFUL_SEAL_TIMEOUT_S = 30.0
_SEGMENT_SEAL_DEFAULT_TIMEOUT_S = 120.0
_DECODER_EXIT_TIMEOUT_S = 15.0
_FFMPEG_SHORT_TIMEOUT_S = 10.0
_FFPROBE_TIMEOUT_S = 30.0
_FFPROBE_VERIFY_TIMEOUT_S = 180.0
_RESUME_SEEK_BACKTRACK_S = 25.0
_SEGMENT_FILENAME_RE = re.compile(r"^seg_\d{4,}\.(?:mkv|mp4)$")
_MUX_TMP_FILENAME_RE = re.compile(r"^\..+\.sr_mux_[A-Za-z0-9_-]+\.tmp(?:\.[A-Za-z0-9]+)?$")
_HASH_CHUNK_BYTES = 1024 * 1024
_FFMPEG_FPS_MODE_CACHE: dict[str, tuple[str, str]] = {}
_FFMPEG_FPS_MODE_LOCK = threading.Lock()
_OOM_TILE_LADDER: tuple[int, ...] = (200, 100, 64)
_SWS_CHROMA_FLAGS = "spline+accurate_rnd+full_chroma_int+full_chroma_inp"
_DEFAULT_VAAPI_DEVICE = "/dev/dri/renderD128"
_STANDARD_FRAME_RATES: tuple[Fraction, ...] = (
    Fraction(24000, 1001),
    Fraction(24, 1),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
)


class FfprobeNotFoundError(RuntimeError):
    """Raised when ``ffprobe`` is required but cannot be located."""


class VfrConfirmationRequiredError(RuntimeError):
    """Raised when a variable-frame-rate input requires explicit CFR conversion approval."""


class IncompatibleSubtitleError(RuntimeError):
    """Raised when an output container cannot mux subtitle streams under ``strict`` policy."""


class ManifestMismatchError(RuntimeError):
    """Raised when an existing segmented work manifest does not match source or parameters."""


class OutputPathExistsError(FileExistsError):
    """Raised when the target output path already exists and overwrite is not authorized."""


class AtomicPublishUnsupportedError(RuntimeError):
    """Raised when the target filesystem lacks any atomic non-overwriting publish primitive."""


class VulkanDeviceLostError(RuntimeError):
    """Raised when Vulkan reports ``device_lost`` (GPU TDR/reset) during frame inference."""


class _PipelineAbortError(Exception):
    """Internal signal raised when a blocking queue wait is interrupted by cancel/pause."""


class FfmpegCapabilities(TypedDict):
    """Probed FFmpeg/FFprobe availability and encoder/filter capabilities."""

    available: bool
    ffmpegPath: str
    ffprobePath: str
    version: str
    swEncoders: list[str]
    hwEncoders: list[str]
    hasZscale: bool
    error: str


class _VideoInfoOptional(TypedDict, total=False):
    """Optional extended metadata fields on ``VideoInfo``."""

    hdrMasterDisplay: str
    hdrMaxCll: str
    videoStreamIndex: int
    videoStreamCount: int
    streamNbFrames: int
    streamDuration: float
    vfrScanIncomplete: bool
    muxStartTimeStr: str


class VideoInfo(_VideoInfoOptional):
    """Probed video stream metadata (dimensions and SAR are post-autorotation)."""

    width: int
    height: int
    fps: float
    fpsStr: str
    rFpsStr: str
    startTimeStr: str
    formatStartTimeStr: str
    sarStr: str
    totalFrames: int
    duration: float
    pixFmt: str
    bitDepth: int
    colorPrimaries: str
    colorTrc: str
    colorSpace: str
    colorRange: str
    isHdr: bool
    isVfr: bool
    hasAudio: bool
    audioCodecs: list[str]
    audioChannels: list[int]
    hasSubtitles: bool
    subtitleStreams: list[dict[str, Any]]
    rotation: int
    usedFfprobe: bool


class VideoSegmentInfo(TypedDict):
    """Committed segment metadata reported via ``on_segment_committed``."""

    index: int
    startFrame: int
    actualFrames: int
    filePath: str
    bytes: int
    isFinal: bool
    elapsed: float


class VideoProgress(TypedDict):
    """Structured progress report passed to ``status_callback``."""

    stage: str
    frames: int
    totalFrames: int
    percent: float
    fps: float
    avgFps: float
    elapsed: float
    pausedTime: float
    eta: float | None
    paused: bool
    procTick: float
    segmentIndex: int
    totalSegments: int


class VideoUpscaleResult(TypedDict):
    """Result summary returned by ``upscale_video_segmented()``."""

    outputPath: str
    frames: int
    totalFrames: int
    inWidth: int
    inHeight: int
    outWidth: int
    outHeight: int
    inBitDepth: int
    procBitDepth: int
    outPixFmt: str
    vcodec: str
    fps: float
    tick: float
    pausedTime: float
    procTick: float
    avgFps: float
    cancelled: bool
    paused: bool


@dataclass(frozen=True)
class VideoEncodeConfig:
    """Video upscaling and encoding configuration for segmented runs."""

    scale: float = 0.0
    width: int = 0
    height: int = 0
    tile_size: int = 0
    bit_depth: int | str = "auto"
    vcodec: str | None = None
    crf: Any = _UNSET
    preset: Any = _UNSET
    pix_fmt: str | None = None
    copy_audio: bool = True
    audio_codec: str = "copy"
    copy_subtitles: bool = True
    subtitle_policy: str = "strict"
    hdr_mode: str = "auto"
    even_dimensions: bool = True
    extra_input_args: Sequence[str] | None = None
    extra_output_args: Sequence[str] | None = None


@dataclass(frozen=True)
class SegmentConfig:
    """Segment boundary and resume configuration for ``upscale_video_segmented()``."""

    segment_seconds: float = 30.0
    max_segment_frames: int = 600
    max_segment_wall_s: float = 120.0
    allow_vfr_to_cfr: bool = False
    allow_overwrite: bool = False
    resume: bool = True
    model_identity: str | None = None


class VideoTaskController:
    """Thread-safe cancellation and graceful segment-seal pause controller."""

    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        self._graceful_stop_event = threading.Event()

    @property
    def is_cancelled(self) -> bool:
        """Return True if immediate cancellation has been requested."""
        return self._cancel_event.is_set()

    @property
    def is_graceful_stop(self) -> bool:
        """Return True if graceful segment-seal pause has been requested."""
        return self._graceful_stop_event.is_set()

    def request_graceful_stop(self) -> None:
        """Request sealing the current segment cleanly before returning."""
        self._graceful_stop_event.set()

    def cancel(self) -> None:
        """Request immediate cancellation."""
        self._cancel_event.set()


_HIGH_BIT_PIX_FMTS = (
    "10le",
    "10be",
    "12le",
    "12be",
    "14le",
    "14be",
    "16le",
    "16be",
    "p010",
    "p012",
    "p016",
    "p210",
    "p212",
    "p216",
    "p410",
    "p412",
    "p416",
    "rgb48",
    "bgr48",
    "rgba64",
    "bgra64",
    "gray10",
    "gray12",
    "gray14",
    "gray16",
    "gbrp10",
    "gbrp12",
    "gbrp14",
    "gbrp16",
    "xyz12",
)
_HDR_TRCS = ("smpte2084", "arib-std-b67")
_HW_10BIT_P010_ENCODERS = ("nvenc", "qsv", "vaapi", "amf", "mf", "videotoolbox")
_H264_HW_ENCODERS = frozenset(
    {
        "h264_nvenc",
        "h264_qsv",
        "h264_amf",
        "h264_vaapi",
        "h264_mf",
        "h264_videotoolbox",
    }
)
_TEN_BIT_PIX_FMTS = frozenset({"yuv420p10le", "p010le", "yuv444p10le"})
_MP4_SEGMENT_COMPAT_ENCODERS = frozenset(
    {
        "libx264",
        "libx265",
        "libsvtav1",
        "libaom-av1",
        "h264_nvenc",
        "hevc_nvenc",
        "av1_nvenc",
        "h264_qsv",
        "hevc_qsv",
        "av1_qsv",
        "h264_amf",
        "hevc_amf",
        "av1_amf",
        "h264_vaapi",
        "hevc_vaapi",
        "av1_vaapi",
        "h264_mf",
        "hevc_mf",
        "av1_mf",
        "h264_videotoolbox",
        "hevc_videotoolbox",
    }
)
_HW_ENCODER_SUFFIXES = ("_nvenc", "_qsv", "_amf", "_vaapi", "_mf", "_videotoolbox")
_SWSCALE_TO_VUI_MATRIX: dict[str, str] = {
    "bt709": "bt709",
    "bt2020": "bt2020nc",
    "bt601": "smpte170m",
    "fcc": "fcc",
    "smpte240m": "smpte240m",
}
_KNOWN_SW_ENCODERS = (
    "libx264",
    "libx265",
    "libvpx-vp9",
    "libsvtav1",
    "libaom-av1",
)
_KNOWN_HW_ENCODERS = (
    "h264_nvenc",
    "hevc_nvenc",
    "av1_nvenc",
    "h264_qsv",
    "hevc_qsv",
    "av1_qsv",
    "vp9_qsv",
    "h264_amf",
    "hevc_amf",
    "av1_amf",
    "h264_vaapi",
    "hevc_vaapi",
    "av1_vaapi",
    "vp9_vaapi",
    "h264_mf",
    "hevc_mf",
    "av1_mf",
    "h264_videotoolbox",
    "hevc_videotoolbox",
)
_UNKNOWN_COLOR_VALUES = ("", "unknown", "unspecified", "reserved")
_SWSCALE_MATRIX_MAP: dict[str, str] = {
    "bt709": "bt709",
    "bt2020nc": "bt2020",
    "bt2020_ncl": "bt2020",
    "bt2020c": "bt2020",
    "bt2020_cl": "bt2020",
    "bt2020": "bt2020",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
    "bt601": "bt601",
    "fcc": "fcc",
    "smpte240m": "smpte240m",
}
_BITMAP_SUBTITLE_CODECS = frozenset(
    {
        "hdmv_pgs_subtitle",
        "dvd_subtitle",
        "dvb_subtitle",
        "xsub",
        "dvb_teletext",
    }
)
_MP4_LIKE_EXTENSIONS = frozenset({".mp4", ".m4v", ".mov"})
_WEBM_EXTENSIONS = frozenset({".webm"})
_NO_SUBTITLE_EXTENSIONS = frozenset({".avi", ".flv"})
_VALID_AUDIO_CODECS = frozenset({"copy", "aac", "libopus", "libvorbis"})

_CONTAINER_COPY_AUDIO_ALLOWLIST: dict[str, frozenset[str]] = {
    ".mp4": frozenset({"aac", "mp3", "ac3", "eac3", "alac", "mp2"}),
    ".m4v": frozenset({"aac", "mp3", "ac3", "eac3", "alac", "mp2"}),
    ".mov": frozenset({"aac", "mp3", "ac3", "eac3", "alac", "mp2", "pcm_s16le", "pcm_s24le"}),
    ".webm": frozenset({"opus", "vorbis"}),
    ".flv": frozenset({"aac", "mp3", "nellymoser", "pcm_mulaw", "pcm_alaw", "speex"}),
    ".ts": frozenset({"aac", "mp2", "mp3", "ac3", "eac3", "dts"}),
    ".avi": frozenset({"mp3", "ac3", "mp2", "aac", "pcm_s16le", "pcm_u8", "wmav2"}),
}


def _resolve_proc_bit_depth(
    bit_depth: int | str,
    in_bit_depth: int,
    norm_hdr_mode: str,
) -> int:
    """Resolve internal processing bit depth (8 or 16) from GUI/user bit-depth setting."""
    if bit_depth == "auto":
        return 16 if (in_bit_depth > 8 and norm_hdr_mode != "sdr") else 8
    if bit_depth in (8, "8"):
        return 8
    if bit_depth in (10, 16, "10", "16"):
        return 16
    raise ValueError(f"bit_depth must be 'auto', 8, 10, or 16; got {bit_depth!r}")


def _default_vcodec_for_output(output_str: str, proc_bit_depth: int) -> str:
    """Choose a container- and bit-depth-compatible default video encoder."""
    ext = Path(output_str).suffix.lower()
    if ext in _WEBM_EXTENSIONS:
        return "libvpx-vp9"
    if ext == ".flv":
        return "libx264"
    return "libx265" if proc_bit_depth == 16 else "libx264"


def _resolve_audio_codec(
    output_str: str,
    audio_codec: str,
    audio_codecs: Sequence[str] = (),
) -> str:
    """Resolve a single FFmpeg ``-c:a`` codec with automatic container compatibility fallback."""
    if audio_codec not in _VALID_AUDIO_CODECS:
        raise ValueError(
            f"Unsupported audio_codec: {audio_codec!r}; "
            "expected 'copy', 'aac', 'libopus', or 'libvorbis'"
        )
    ext = Path(output_str).suffix.lower()
    if ext in _WEBM_EXTENSIONS:
        if audio_codec in ("libopus", "libvorbis"):
            return audio_codec
        if audio_codec == "copy" and audio_codecs:
            allowed = _CONTAINER_COPY_AUDIO_ALLOWLIST[".webm"]
            if all(c.lower() in allowed for c in audio_codecs):
                return "copy"
        if audio_codec == "copy":
            logger.info(
                "Auto-transcoding audio %s to libopus for WebM container", list(audio_codecs)
            )
        return "libopus"

    if audio_codec != "copy":
        return audio_codec

    allowed_copy = _CONTAINER_COPY_AUDIO_ALLOWLIST.get(ext)
    if allowed_copy is not None and audio_codecs:
        incompatible = [c for c in audio_codecs if c.lower() not in allowed_copy]
        if incompatible:
            logger.info(
                "Source audio codec(s) %s incompatible with container '%s'; falling back to aac",
                incompatible,
                ext,
            )
            return "aac"
    return "copy"


def _resolve_audio_args(
    output_str: str,
    audio_codec: str,
    audio_codecs: Sequence[str] = (),
    audio_channels: Sequence[int] = (),
) -> list[str]:
    """Build FFmpeg audio mapping and per-stream codec arguments for the target container."""
    if audio_codec not in _VALID_AUDIO_CODECS:
        raise ValueError(
            f"Unsupported audio_codec: {audio_codec!r}; "
            "expected 'copy', 'aac', 'libopus', or 'libvorbis'"
        )
    ext = Path(output_str).suffix.lower()
    allowed_copy = _CONTAINER_COPY_AUDIO_ALLOWLIST.get(ext)
    fallback_codec = "libopus" if ext in _WEBM_EXTENSIONS else "aac"

    if audio_codec == "copy" and allowed_copy is not None and len(audio_codecs) > 1:
        per_stream = ["copy" if c.lower() in allowed_copy else fallback_codec for c in audio_codecs]
        if len(set(per_stream)) > 1:
            args: list[str] = ["-map", "1:a?"]
            for idx, codec in enumerate(per_stream):
                args.extend([f"-c:a:{idx}", codec])
                ch = audio_channels[idx] if idx < len(audio_channels) else 0
                if codec == "libopus" and ch > 2:
                    args.extend([f"-mapping_family:a:{idx}", "1"])
            return args

    acodec = _resolve_audio_codec(output_str, audio_codec, audio_codecs)
    args = ["-map", "1:a?", "-c:a", acodec]
    if acodec == "libopus" and any(ch > 2 for ch in audio_channels):
        args.extend(["-mapping_family", "1"])
    return args


def _subprocess_kwargs(long_running: bool = False) -> dict[str, Any]:
    """Return cross-platform subprocess isolation kwargs."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    if long_running:
        return {"start_new_session": True}
    return {}


def _terminate_process_tree(proc: Any, kill: bool = False) -> None:
    """Terminate or kill a subprocess and its full process tree."""
    if proc is None:
        return
    pid = getattr(proc, "pid", None)
    if sys.platform != "win32":
        if isinstance(pid, int) and pid > 0:
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL if kill else signal.SIGTERM)
                return
            except Exception:
                pass
    elif kill and isinstance(pid, int) and pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                **_subprocess_kwargs(long_running=False),
            )
            return
        except Exception:
            pass
    try:
        if kill:
            proc.kill()
        else:
            proc.terminate()
    except Exception:
        pass


def _stop_processes(procs: Sequence[Any], timeout: float = 5.0) -> None:
    """Gracefully terminate processes, escalating to tree kill on timeout."""
    for proc in procs:
        if proc is not None and proc.poll() is None:
            _terminate_process_tree(proc, kill=False)
    for proc in procs:
        if proc is not None:
            try:
                proc.wait(timeout=timeout)
            except Exception:
                _terminate_process_tree(proc, kill=True)
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass


def _is_hw_encoder(vcodec: str) -> bool:
    codec_l = (vcodec or "").lower()
    return any(codec_l.endswith(sfx) for sfx in _HW_ENCODER_SUFFIXES)


def _is_hevc_encoder(vcodec: str) -> bool:
    codec_l = (vcodec or "").lower()
    return codec_l == "libx265" or codec_l.startswith("hevc_")


def _infer_bit_depth(pix_fmt: str, bits_per_raw_sample: Any = None) -> int:
    if bits_per_raw_sample is not None:
        try:
            bits = int(bits_per_raw_sample)
            if bits > 0:
                return bits
        except (TypeError, ValueError):
            pass
    fmt = (pix_fmt or "").lower()
    for bits in (16, 14, 12, 10):
        if (
            f"{bits}le" in fmt
            or f"{bits}be" in fmt
            or f"p0{bits}" in fmt
            or f"p2{bits}" in fmt
            or f"p4{bits}" in fmt
        ):
            return bits
    if fmt.startswith(("rgb48", "bgr48", "rgba64", "bgra64")):
        return 16
    if any(token in fmt for token in _HIGH_BIT_PIX_FMTS):
        return 10
    return 8


def _parse_fps(rate_str: str | None) -> tuple[float, str]:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0, ""
    try:
        frac = Fraction(rate_str)
        if frac > 0:
            return float(frac), f"{frac.numerator}/{frac.denominator}"
    except (ValueError, ZeroDivisionError):
        pass
    try:
        val = float(rate_str)
        if val > 0:
            frac = Fraction(val).limit_denominator(100000)
            return val, f"{frac.numerator}/{frac.denominator}"
    except ValueError:
        pass
    return 0.0, ""


def _parse_rational_str(val: Any, default: str = "0/1") -> str:
    if val is None:
        return default
    raw = str(val).strip()
    if not raw or raw in ("N/A", "0/0"):
        return default
    try:
        frac = Fraction(raw).limit_denominator(1000000)
        return f"{frac.numerator}/{frac.denominator}"
    except (ValueError, ZeroDivisionError):
        return default


def _parse_sar_fraction(sar_str: str | None) -> tuple[int, int] | None:
    """Parse ``N:D`` or ``N/D`` SAR string; return ``(num, den)`` if valid and non-square."""
    if not sar_str:
        return None
    raw = sar_str.strip()
    if not raw or raw in ("N/A", "0:1", "0/1", "1:1", "1/1"):
        return None
    sep = ":" if ":" in raw else ("/" if "/" in raw else "")
    if not sep:
        return None
    parts = raw.split(sep, 1)
    try:
        num = int(parts[0])
        den = int(parts[1])
    except ValueError:
        return None
    if num <= 0 or den <= 0 or num == den:
        return None
    return num, den


def _parse_time_base(tb_str: Any) -> float:
    if not tb_str:
        return 0.0
    try:
        frac = Fraction(str(tb_str))
        if frac > 0:
            return float(frac)
    except (ValueError, ZeroDivisionError):
        pass
    return 0.0


def _derive_ffprobe_candidates(ffmpeg_name: str) -> list[str]:
    """Derive case-preserving and lowercase ``ffprobe`` sibling executable names."""
    m = re.search(r"ffmpeg", ffmpeg_name, flags=re.IGNORECASE)
    if m is None:
        return []
    prefix = ffmpeg_name[: m.start()]
    matched = m.group(0)
    suffix = ffmpeg_name[m.end() :]
    # Preserve prefix case (e.g., FFmpeg -> FFprobe, FFMPEG -> FFPROBE) + lowercase fallback.
    if matched.isupper():
        preserved = "FFPROBE"
    elif matched[:2].isupper():
        preserved = "FFprobe"
    elif matched[:1].isupper():
        preserved = "Ffprobe"
    else:
        preserved = "ffprobe"
    candidates = [f"{prefix}{preserved}{suffix}"]
    lower_cand = f"{prefix}ffprobe{suffix}"
    if lower_cand not in candidates:
        candidates.append(lower_cand)
    return candidates


def _resolve_ffmpeg_and_ffprobe(
    ffmpeg_dir_or_path: str | Path | None = None,
) -> tuple[str | None, str | None]:
    exe_ext = ".exe" if os.name == "nt" else ""
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None

    if ffmpeg_dir_or_path:
        p = Path(ffmpeg_dir_or_path)
        if p.is_file():
            ffmpeg_bin = str(p)
            for probe_name in _derive_ffprobe_candidates(p.name):
                cand = p.with_name(probe_name)
                if cand.is_file():
                    ffprobe_bin = str(cand)
                    break
        elif p.is_dir():
            for base in (p, p / "bin"):
                cand_ff = base / f"ffmpeg{exe_ext}"
                if cand_ff.is_file():
                    ffmpeg_bin = str(cand_ff)
                    cand_fp = base / f"ffprobe{exe_ext}"
                    if cand_fp.is_file():
                        ffprobe_bin = str(cand_fp)
                    break
        else:
            found = shutil.which(str(ffmpeg_dir_or_path))
            if found:
                ffmpeg_bin = found
    else:
        ffmpeg_bin = shutil.which("ffmpeg")

    if ffmpeg_bin and not ffprobe_bin:
        ffprobe_bin = _resolve_ffprobe(ffmpeg_bin, None)
    return ffmpeg_bin, ffprobe_bin


def _resolve_ffprobe(ffmpeg_path: str, ffprobe_path: str | Path | None = None) -> str | None:
    if ffprobe_path:
        explicit = Path(ffprobe_path)
        if explicit.is_file():
            return str(explicit)
        found_explicit = shutil.which(str(ffprobe_path))
        return found_explicit
    p = Path(ffmpeg_path)
    if p.name:
        for probe_name in _derive_ffprobe_candidates(p.name):
            candidate = p.with_name(probe_name)
            if candidate.is_file():
                return str(candidate)
            if not p.parent or str(p.parent) == ".":
                found = shutil.which(probe_name)
                if found:
                    return found
    return shutil.which("ffprobe")


def probe_ffmpeg_capabilities(
    ffmpeg_dir_or_path: str | Path | None = None,
) -> FfmpegCapabilities:
    """Locate ``ffmpeg``/``ffprobe`` and probe version, sw/hw encoders, and ``zscale`` support."""
    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_and_ffprobe(ffmpeg_dir_or_path)
    if not ffmpeg_bin:
        return FfmpegCapabilities(
            available=False,
            ffmpegPath="",
            ffprobePath=ffprobe_bin or "",
            version="",
            swEncoders=[],
            hwEncoders=[],
            hasZscale=False,
            error="ffmpeg executable not found",
        )

    kw = _subprocess_kwargs(long_running=False)
    try:
        ver_proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFMPEG_SHORT_TIMEOUT_S,
            **kw,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return FfmpegCapabilities(
            available=False,
            ffmpegPath=ffmpeg_bin,
            ffprobePath=ffprobe_bin or "",
            version="",
            swEncoders=[],
            hwEncoders=[],
            hasZscale=False,
            error=str(exc),
        )

    if ver_proc.returncode != 0:
        err = ver_proc.stderr.decode("utf-8", errors="replace").strip()
        return FfmpegCapabilities(
            available=False,
            ffmpegPath=ffmpeg_bin,
            ffprobePath=ffprobe_bin or "",
            version="",
            swEncoders=[],
            hwEncoders=[],
            hasZscale=False,
            error=err or f"ffmpeg -version exited with code {ver_proc.returncode}",
        )

    ver_out = ver_proc.stdout.decode("utf-8", errors="replace")
    version = ""
    if ver_out:
        first_line = ver_out.splitlines()[0].strip()
        m = re.search(r"ffmpeg\s+version\s+(\S+)", first_line, re.IGNORECASE)
        version = m.group(1) if m else first_line

    sw_encoders: list[str] = []
    hw_encoders: list[str] = []
    try:
        enc_proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFMPEG_SHORT_TIMEOUT_S,
            **kw,
        )
        if enc_proc.returncode == 0:
            enc_text = enc_proc.stdout.decode("utf-8", errors="replace")
            for enc in _KNOWN_SW_ENCODERS:
                if re.search(rf"\b{re.escape(enc)}\b", enc_text):
                    sw_encoders.append(enc)
            for enc in _KNOWN_HW_ENCODERS:
                if re.search(rf"\b{re.escape(enc)}\b", enc_text):
                    hw_encoders.append(enc)
    except (OSError, subprocess.TimeoutExpired):
        pass

    has_zscale = False
    try:
        flt_proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFMPEG_SHORT_TIMEOUT_S,
            **kw,
        )
        if flt_proc.returncode == 0:
            flt_text = flt_proc.stdout.decode("utf-8", errors="replace")
            has_zscale = bool(re.search(r"\bzscale\b", flt_text))
    except (OSError, subprocess.TimeoutExpired):
        pass

    try:
        _resolve_passthrough_fps_args(ffmpeg_bin)
    except RuntimeError as exc:
        return FfmpegCapabilities(
            available=False,
            ffmpegPath=ffmpeg_bin,
            ffprobePath=ffprobe_bin or "",
            version=version,
            swEncoders=sw_encoders,
            hwEncoders=hw_encoders,
            hasZscale=has_zscale,
            error=str(exc),
        )

    return FfmpegCapabilities(
        available=True,
        ffmpegPath=ffmpeg_bin,
        ffprobePath=ffprobe_bin or "",
        version=version,
        swEncoders=sw_encoders,
        hwEncoders=hw_encoders,
        hasZscale=has_zscale,
        error="",
    )


def _resolve_passthrough_fps_args(ffmpeg_bin: str) -> tuple[str, str]:
    """Detect and cache whether FFmpeg uses ``-fps_mode passthrough`` (5.1+) or ``-vsync 0``."""
    resolved = ffmpeg_bin
    if not Path(resolved).is_file():
        which_bin = shutil.which(resolved)
        if which_bin:
            resolved = which_bin
        else:
            # Non-existent placeholder binary (e.g. unit tests): default to modern FFmpeg syntax.
            return ("-fps_mode", "passthrough")

    cache_key = os.path.normcase(os.path.abspath(resolved))
    with _FFMPEG_FPS_MODE_LOCK:
        cached = _FFMPEG_FPS_MODE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        proc = subprocess.run(
            [resolved, "-hide_banner", "-h", "long"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFMPEG_SHORT_TIMEOUT_S,
            **_subprocess_kwargs(long_running=False),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ("-fps_mode", "passthrough")

    help_text = (
        proc.stdout.decode("utf-8", errors="replace")
        + "\n"
        + proc.stderr.decode("utf-8", errors="replace")
    )
    if re.search(r"(?m)^\s*-fps_mode\b", help_text):
        result: tuple[str, str] = ("-fps_mode", "passthrough")
    elif re.search(r"(?m)^\s*-vsync\b", help_text):
        result = ("-vsync", "0")
    else:
        raise RuntimeError(
            f"FFmpeg binary {resolved!r} supports neither '-fps_mode' nor '-vsync'; "
            "please install FFmpeg 5.1+ (or a standard build supporting frame passthrough)"
        )

    with _FFMPEG_FPS_MODE_LOCK:
        _FFMPEG_FPS_MODE_CACHE[cache_key] = result
    return result


def _check_zscale_filter(ffmpeg_bin: str) -> None:
    """Verify ``zscale`` filter exists when running against a real FFmpeg binary."""
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFMPEG_SHORT_TIMEOUT_S,
            **_subprocess_kwargs(long_running=False),
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if proc.returncode == 0:
        out = proc.stdout.decode("utf-8", errors="replace")
        if out and not re.search(r"\bzscale\b", out):
            raise RuntimeError(
                "FFmpeg build does not include the 'zscale' filter required for HDR-to-SDR"
            )


def _extract_rotation(stream: dict[str, Any]) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            pass
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    return 0


def _select_primary_video_stream(streams: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the primary video stream, skipping embedded ``attached_pic`` cover art."""
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        return None
    non_pic = [
        s
        for s in video_streams
        if int((s.get("disposition") or {}).get("attached_pic", 0) or 0) == 0
    ]
    candidates = non_pic if non_pic else video_streams
    for stream in candidates:
        if int((stream.get("disposition") or {}).get("default", 0) or 0) == 1:
            return stream
    return candidates[0]


def _has_significant_single_jump(
    deltas: list[float],
    *,
    ref_dt: float,
    time_base: float,
    include_tail_edges: bool = False,
) -> bool:
    """Detect a single large timeline gap/hold while ignoring quantization noise."""
    min_len = 2 if include_tail_edges else 10
    if len(deltas) < min_len or ref_dt <= 1e-9:
        return False
    tb_floor = 2.0 * max(0.0, time_base)
    jump_threshold = max(2.5 * ref_dt, ref_dt + 4.0 * tb_floor, 0.05)
    sample = deltas if include_tail_edges else deltas[:-2]
    return any(d > jump_threshold for d in sample)


def _analyze_pts_jitter(
    pts_values: list[float],
    *,
    fps: float,
    time_base: float,
    trimmed_for_cap: bool,
) -> tuple[bool | None, int, int]:
    """Return ``(is_vfr, abnormal_count, delta_count)`` for a sorted PTS sample."""
    if len(pts_values) < 3:
        return None, 0, 0

    ordered = sorted(pts_values)
    if trimmed_for_cap and len(ordered) > 24:
        ordered = ordered[2:-16]
    elif len(ordered) > 10:
        ordered = ordered[1:]

    deltas = [b - a for a, b in zip(ordered, ordered[1:]) if (b - a) > 1e-9]
    if len(deltas) < 2:
        return None, 0, 0

    expected_dt = (1.0 / fps) if fps > 0 else sorted(deltas)[len(deltas) // 2]
    tol = max(0.002, 2.0 * max(0.0, time_base), 0.05 * expected_dt)
    abnormal = sum(1 for d in deltas if abs(d - expected_dt) > tol)
    if _has_significant_single_jump(deltas, ref_dt=expected_dt, time_base=time_base):
        return True, max(abnormal, 1), len(deltas)
    return (abnormal / float(len(deltas))) > 0.05, abnormal, len(deltas)


def _run_ffprobe_json(
    cmd: list[str],
    *,
    timeout: float,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[int, bytes, bytes]:
    """Run an ``ffprobe`` JSON command with responsive cancel/pause polling when requested."""
    if should_abort is None:
        proc_sync = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            **_subprocess_kwargs(long_running=False),
        )
        return proc_sync.returncode, proc_sync.stdout, proc_sync.stderr
    if should_abort():
        raise _PipelineAbortError()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_subprocess_kwargs(long_running=False),
    )
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    def _read_all(stream: Any, target: list[bytes]) -> None:
        try:
            if stream is not None:
                target.append(stream.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_read_all, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_read_all, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + max(0.01, float(timeout))
    aborted = False
    timed_out = False
    rc: int | None = None
    try:
        while True:
            if should_abort is not None and should_abort():
                aborted = True
                break
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                timed_out = True
                break
            try:
                rc = proc.wait(timeout=min(0.05, rem))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if aborted or timed_out or rc is None:
            _stop_processes((proc,), timeout=2.0)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    if aborted:
        raise _PipelineAbortError()
    if timed_out or rc is None:
        raise subprocess.TimeoutExpired(cmd, timeout)
    return rc, b"".join(out_chunks), b"".join(err_chunks)


def _stream_subprocess_lines(
    cmd: list[str],
    *,
    timeout: float,
    should_abort: Callable[[], bool] | None = None,
    on_line: Callable[[str], bool],
) -> tuple[bool, int | None, str]:
    """Stream stdout lines with a background reader thread so cancel/timeout work even when silent.

    ``on_line(line)`` returns ``True`` to keep reading or ``False`` to stop early.

    Returns:
        ``(stopped_early, returncode_or_none_on_timeout, stderr_text)``.
    """
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **_subprocess_kwargs(long_running=False),
    )
    line_q: queue.Queue[str | None] = queue.Queue(maxsize=256)
    stop_reader = threading.Event()
    stderr_lines: deque[str] = deque(maxlen=50)

    def _read_stdout() -> None:
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if stop_reader.is_set():
                    break
                text = raw_line.decode("utf-8", errors="replace").strip()
                while not stop_reader.is_set():
                    try:
                        line_q.put(text, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except Exception:
            pass
        finally:
            while not stop_reader.is_set():
                try:
                    line_q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, args=(proc.stderr, stderr_lines), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + max(0.01, float(timeout))
    stopped_early = False
    timed_out = False
    aborted = False
    rc: int | None = None

    try:
        while True:
            if should_abort is not None and should_abort():
                aborted = True
                break
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                timed_out = True
                break
            try:
                item = line_q.get(timeout=min(0.05, rem))
            except queue.Empty:
                continue
            if item is None:
                break
            if not on_line(item):
                stopped_early = True
                break

        if not aborted and not timed_out and not stopped_early:
            while True:
                if should_abort is not None and should_abort():
                    aborted = True
                    break
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    timed_out = True
                    break
                try:
                    rc = proc.wait(timeout=min(0.05, rem))
                    break
                except subprocess.TimeoutExpired:
                    continue
    finally:
        stop_reader.set()
        while True:
            try:
                line_q.get_nowait()
            except queue.Empty:
                break
        if aborted or timed_out or stopped_early or proc.poll() is None:
            _stop_processes((proc,), timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    if aborted:
        raise _PipelineAbortError()
    stderr_text = " | ".join(stderr_lines).strip()
    if timed_out:
        return False, None, stderr_text
    if stopped_early:
        return True, 0, stderr_text
    return False, rc, stderr_text


def _sample_vfr_window_streaming(
    probe_bin: str,
    input_str: str,
    fps: float,
    time_base: float,
    *,
    stream_spec: str,
    start_s: float,
    target_packets: int = 80,
    abs_end_s: float | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[bool | None, int, float]:
    """Stream packet PTS up to absolute end so long-GOP seeks cover target and actual tail."""
    clamped_start = max(0.0, float(start_s))
    eff_fps = max(fps, 1.0)
    if abs_end_s is not None and abs_end_s > clamped_start:
        end_s = max(clamped_start + 1.0, float(abs_end_s))
    else:
        window_span_s = max(3.5, (target_packets + 24) / eff_fps)
        end_s = clamped_start + window_span_s
    cmd = [
        probe_bin,
        "-v",
        "error",
        "-select_streams",
        stream_spec,
        "-show_entries",
        "packet=pts_time",
        "-read_intervals",
        f"{clamped_start:.3f}%{end_s:.3f}",
        "-of",
        "csv=p=0",
        input_str,
    ]

    pts_in_window: list[float] = []
    max_pts = 0.0
    lines_read = 0
    span_packets = int(math.ceil((end_s - clamped_start) * eff_fps))
    max_collect = max(target_packets + 40, span_packets + 40)
    max_lines = max(8000, max_collect * 4)
    hit_cap = False

    def _consume(raw_text: str) -> bool:
        nonlocal max_pts, lines_read, hit_cap
        lines_read += 1
        if lines_read > max_lines:
            hit_cap = True
            return False
        text = raw_text.rstrip(",")
        if not text or text == "N/A":
            return True
        try:
            pts = float(text)
        except ValueError:
            return True
        if pts > max_pts:
            max_pts = pts
        if pts >= max(0.0, clamped_start - 0.1):
            pts_in_window.append(pts)
            if len(pts_in_window) >= max_collect:
                hit_cap = True
                return False
        return True

    try:
        _stream_subprocess_lines(
            cmd, timeout=_FFPROBE_TIMEOUT_S, should_abort=should_abort, on_line=_consume
        )
    except OSError:
        return None, 0, 0.0

    if len(pts_in_window) < 10:
        return None, 0, max_pts
    is_vfr, abnormal, _ = _analyze_pts_jitter(
        pts_in_window, fps=fps, time_base=time_base, trimmed_for_cap=hit_cap
    )
    return is_vfr, abnormal, max_pts


def _sample_vfr_interval(
    probe_bin: str,
    input_str: str,
    fps: float,
    time_base: float,
    *,
    stream_spec: str,
    interval_spec: str,
    packet_cap: int,
    min_target_pts: float = 0.0,
    abs_end_s: float | None = None,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[bool | None, int, float]:
    """Sample packet PTS jitter in one ``ffprobe -read_intervals`` window.

    Returns:
        ``(is_vfr_or_none, abnormal_delta_count, max_pts_seen)``.
    """
    try:
        rc, stdout_bytes, _ = _run_ffprobe_json(
            [
                probe_bin,
                "-v",
                "error",
                "-select_streams",
                stream_spec,
                "-show_entries",
                "packet=pts_time",
                "-read_intervals",
                interval_spec,
                "-of",
                "json",
                input_str,
            ],
            timeout=_FFPROBE_TIMEOUT_S,
            should_abort=should_abort,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None, 0, 0.0
    if rc != 0:
        return None, 0, 0.0
    try:
        payload = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
    except (ValueError, TypeError):
        return None, 0, 0.0
    packets = payload.get("packets")
    if not isinstance(packets, list) or len(packets) < 3:
        return None, 0, 0.0

    pts_values: list[float] = []
    for pkt in packets:
        if not isinstance(pkt, dict):
            continue
        raw_pts = pkt.get("pts_time")
        if raw_pts is None or raw_pts == "N/A":
            continue
        try:
            pts_values.append(float(raw_pts))
        except (TypeError, ValueError):
            continue

    if len(pts_values) < 3:
        return None, 0, 0.0

    max_pts = max(pts_values)
    filtered = (
        [p for p in pts_values if p >= min_target_pts - 0.1] if min_target_pts > 0.0 else pts_values
    )
    # If long-GOP seek fell back to an earlier keyframe and starved the target window, stream it.
    if min_target_pts > 0.0 and (
        max_pts < min_target_pts + 0.5
        or (len(packets) >= packet_cap and len(filtered) < min(40, packet_cap // 2))
    ):
        return _sample_vfr_window_streaming(
            probe_bin,
            input_str,
            fps,
            time_base,
            stream_spec=stream_spec,
            start_s=min_target_pts,
            target_packets=packet_cap,
            abs_end_s=abs_end_s,
            should_abort=should_abort,
        )

    is_vfr, abnormal, _ = _analyze_pts_jitter(
        filtered,
        fps=fps,
        time_base=time_base,
        trimmed_for_cap=(len(packets) >= packet_cap),
    )
    return is_vfr, abnormal, max_pts


def _find_last_video_pts(
    probe_bin: str,
    input_str: str,
    *,
    stream_spec: str,
    start_s: float,
    upper_s: float,
    observed_max_pts: float = 0.0,
    should_abort: Callable[[], bool] | None = None,
) -> float:
    """Locate the actual last video packet PTS when container duration exceeds the video stream."""
    lo = max(0.0, float(start_s), float(observed_max_pts))
    hi = max(lo, float(upper_s))
    best_pts = max(0.0, float(observed_max_pts))
    if hi - lo <= 0.35:
        return best_pts

    for _ in range(6):
        if should_abort is not None and should_abort():
            raise _PipelineAbortError()
        if hi - lo <= 0.35:
            break
        mid = (lo + hi) * 0.5
        probe_end = mid + 0.5
        cmd = [
            probe_bin,
            "-v",
            "error",
            "-select_streams",
            stream_spec,
            "-show_entries",
            "packet=pts_time",
            "-read_intervals",
            f"{mid:.3f}%{probe_end:.3f}",
            "-of",
            "csv=p=0",
            input_str,
        ]
        found_at_or_after_mid = False
        local_max = 0.0
        lines_read = 0

        def _consume(raw_text: str) -> bool:
            nonlocal found_at_or_after_mid, local_max, lines_read
            lines_read += 1
            if lines_read > 16000:
                return False
            text = raw_text.rstrip(",")
            if not text or text == "N/A":
                return True
            try:
                pts = float(text)
            except ValueError:
                return True
            if pts > local_max:
                local_max = pts
            if pts >= max(0.0, mid - 0.1):
                found_at_or_after_mid = True
                return False
            return True

        try:
            stopped_early, rc, _ = _stream_subprocess_lines(
                cmd, timeout=_FFPROBE_TIMEOUT_S, should_abort=should_abort, on_line=_consume
            )
        except OSError:
            break

        if local_max > best_pts:
            best_pts = local_max
        if found_at_or_after_mid:
            lo = max(mid, local_max)
            continue
        # Reached real stream EOF before mid while observing actual packets: local_max is final.
        if not stopped_early and rc == 0 and local_max > 0.0 and local_max < mid - 0.1:
            return best_pts
        hi = mid

    return max(best_pts, lo)


def _stream_scan_vfr_packets(
    probe_bin: str,
    input_str: str,
    fps: float,
    time_base: float,
    *,
    stream_spec: str = "v:0",
    timeout: float = _FFPROBE_TIMEOUT_S,
    should_abort: Callable[[], bool] | None = None,
    expected_stream_nb_frames: int = 0,
) -> tuple[bool | None, bool]:
    """Stream-scan all packet PTS on the selected video track in O(1) memory.

    Uses a bounded min-heap (depth 32) to handle B-frame reordering, evaluates overlapping
    90-delta sliding windows for local jitter, tracks cross-window median rate drift, checks
    first/tail edge jumps on untruncated streams, and terminates ``ffprobe`` early on VFR.

    Returns:
        ``(is_vfr_or_none, completed_full_track)``.
    """
    cmd = [
        probe_bin,
        "-v",
        "error",
        "-select_streams",
        stream_spec,
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        input_str,
    ]

    reorder_depth = 32
    window_size = 90
    window_step = 60
    heap: list[float] = []
    prev_pts: float | None = None
    first_delta: float | None = None
    first_delta_checked = False
    valid_pts_packets = 0
    total_deltas = 0
    window_deltas: list[float] = []
    detected_vfr = False
    min_win_med: float | None = None
    max_win_med: float | None = None
    tb_floor = 2.0 * max(0.0, time_base)

    def _is_large_edge_jump(delta_val: float, ref_dt: float) -> bool:
        if ref_dt <= 1e-9:
            return False
        threshold = max(2.5 * ref_dt, ref_dt + 4.0 * tb_floor, 0.05)
        return delta_val > threshold

    def _eval_window(deltas: list[float]) -> bool:
        nonlocal min_win_med, max_win_med, first_delta_checked
        if len(deltas) < 2:
            return False
        s_deltas = sorted(deltas)
        win_med = s_deltas[len(s_deltas) // 2]
        if win_med <= 1e-9:
            return False
        if not first_delta_checked and first_delta is not None and len(deltas) >= 10:
            first_delta_checked = True
            if _is_large_edge_jump(first_delta, win_med):
                return True
        tol_local = max(0.002, tb_floor, 0.05 * win_med)
        abn_local = sum(1 for d in deltas if abs(d - win_med) > tol_local)
        if abn_local >= 2 and (abn_local / float(len(deltas))) > 0.05:
            return True
        if _has_significant_single_jump(deltas, ref_dt=win_med, time_base=time_base):
            return True
        # Track stable-window median frame intervals to catch smooth/stepped rate changes.
        if len(deltas) >= 12:
            if min_win_med is None or win_med < min_win_med:
                min_win_med = win_med
            if max_win_med is None or win_med > max_win_med:
                max_win_med = win_med
            if min_win_med is not None and max_win_med is not None:
                drift_tol = max(0.002, tb_floor, 0.08 * min_win_med)
                if (max_win_med - min_win_med) > drift_tol:
                    return True
        return False

    def _push_ordered(pts: float) -> bool:
        nonlocal prev_pts, first_delta, total_deltas, detected_vfr
        if prev_pts is None:
            prev_pts = pts
            return True
        dt = pts - prev_pts
        prev_pts = pts
        if dt <= 1e-9:
            return True
        total_deltas += 1
        if total_deltas == 1:
            # Hold the very first delta aside for dedicated edge-jump check against stable median.
            first_delta = dt
            return True
        window_deltas.append(dt)
        if len(window_deltas) >= window_size:
            if _eval_window(window_deltas):
                detected_vfr = True
                return False
            del window_deltas[:window_step]
        return True

    def _consume(raw_text: str) -> bool:
        nonlocal valid_pts_packets
        text = raw_text.rstrip(",")
        if not text or text == "N/A":
            return True
        try:
            pts = float(text)
        except ValueError:
            return True
        valid_pts_packets += 1
        heapq.heappush(heap, pts)
        if len(heap) > reorder_depth:
            return _push_ordered(heapq.heappop(heap))
        return True

    try:
        stopped_early, rc, stderr_text = _stream_subprocess_lines(
            cmd,
            timeout=timeout,
            should_abort=should_abort,
            on_line=_consume,
        )
    except OSError:
        return None, False

    if detected_vfr:
        return True, False

    if rc is None or rc != 0 or stopped_early:
        return None, False

    # Drain remaining B-frame reorder buffer at EOF.
    while heap:
        if not _push_ordered(heapq.heappop(heap)):
            return True, True

    tail_deltas = list(window_deltas)
    if total_deltas <= 10 and first_delta is not None:
        tail_deltas.insert(0, first_delta)

    stream_untruncated = (not stderr_text) and (
        expected_stream_nb_frames <= 0 or valid_pts_packets >= max(1, expected_stream_nb_frames - 2)
    )

    if total_deltas <= 10:
        if len(tail_deltas) < 2:
            return None, True
        if _eval_window(tail_deltas):
            return True, True
        ref_short = (1.0 / fps) if fps > 0.0 else sorted(tail_deltas)[len(tail_deltas) // 2]
        if stream_untruncated and _has_significant_single_jump(
            tail_deltas, ref_dt=ref_short, time_base=time_base, include_tail_edges=True
        ):
            return True, True
        if fps > 0.0:
            exp_dt = 1.0 / fps
            tol = max(0.002, tb_floor, 0.05 * exp_dt)
            abn = sum(1 for d in tail_deltas if abs(d - exp_dt) > tol)
            if abn >= 2 and (abn / float(len(tail_deltas))) > 0.05:
                return True, True
        return False, True

    if len(tail_deltas) >= 10 and _eval_window(tail_deltas):
        return True, True

    ref_edge = (
        min_win_med
        if min_win_med is not None
        else (
            sorted(tail_deltas)[len(tail_deltas) // 2]
            if tail_deltas
            else ((1.0 / fps) if fps > 0.0 else 0.0)
        )
    )
    if (
        not first_delta_checked
        and first_delta is not None
        and _is_large_edge_jump(first_delta, ref_edge)
    ):
        return True, True
    if (
        stream_untruncated
        and tail_deltas
        and _has_significant_single_jump(
            tail_deltas, ref_dt=ref_edge, time_base=time_base, include_tail_edges=True
        )
    ):
        return True, True
    return False, True


def _detect_vfr_from_packets(
    probe_bin: str,
    input_str: str,
    fps: float,
    time_base: float,
    *,
    stream_spec: str = "v:0",
    duration: float = 0.0,
    start_time_s: float = 0.0,
    avg_fps: float = 0.0,
    r_fps: float = 0.0,
    has_stream_duration: bool = True,
    should_abort: Callable[[], bool] | None = None,
    expected_stream_nb_frames: int = 0,
) -> tuple[bool | None, bool]:
    """Detect VFR via O(1)-memory full-track PTS scan with incomplete-scan tracking.

    Returns:
        ``(is_vfr_or_none, scan_incomplete)`` where ``scan_incomplete=True`` indicates the
        full-track scan did not complete (e.g. timeout or ffprobe error) and sparse sampling
        could not prove CFR across uncovered regions.
    """
    scan_res, scan_completed = _stream_scan_vfr_packets(
        probe_bin,
        input_str,
        fps,
        time_base,
        stream_spec=stream_spec,
        should_abort=should_abort,
        expected_stream_nb_frames=expected_stream_nb_frames,
    )
    if scan_res is True:
        return True, False
    if scan_completed:
        return scan_res, False

    # Full-track scan did not finish cleanly: run sparse sampling to detect VFR if present,
    # but never mark uncovered regions as confirmed CFR.
    head, total_abnormal, head_max_pts = _sample_vfr_interval(
        probe_bin,
        input_str,
        fps,
        time_base,
        stream_spec=stream_spec,
        interval_spec="%+#120",
        packet_cap=120,
        should_abort=should_abort,
    )
    if head is True:
        return True, False

    eff_fps = fps if fps > 0 else 30.0
    base_s = float(start_time_s)
    end_s = max(0.0, base_s + duration) if duration > 0.0 else 0.0
    rate_diff = abs(avg_fps - r_fps) / max(avg_fps, r_fps) if (avg_fps > 0 and r_fps > 0) else 0.0
    head_span_s = 120.0 / eff_fps
    tail_cap = 120
    tail_window_s = (
        min(duration * 0.25, max(1.5, (tail_cap - 15) / eff_fps)) if duration > 0.0 else 0.0
    )

    # (offset_s, packet_cap, is_tail_window)
    extra_windows: list[tuple[float, int, bool]] = []
    if duration > max(2.5, head_span_s * 1.15):
        tail_start = max(0.0, end_s - tail_window_s)
        if duration > max(5.0, head_span_s * 1.5):
            mid_start = max(0.0, base_s + duration * 0.5)
            extra_windows.append((mid_start, 80, False))
            tail_start = max(tail_start, mid_start + 0.5)
        extra_windows.append((tail_start, tail_cap, True))
    elif rate_diff > 0.015 and duration > 2.0:
        extra_windows.append((max(0.0, base_s + duration * 0.5), 80, False))

    covered_distinct = False
    observed_max_pts = head_max_pts
    tail_max_pts = 0.0
    tail_res: bool | None = None
    tail_offset_used = 0.0
    probed_tail = False
    for offset_s, cap, is_tail in extra_windows:
        res, abn, max_pts = _sample_vfr_interval(
            probe_bin,
            input_str,
            fps,
            time_base,
            stream_spec=stream_spec,
            interval_spec=f"{offset_s:.3f}%+#{cap}",
            packet_cap=cap,
            min_target_pts=offset_s,
            abs_end_s=(end_s + 2.0) if (is_tail and end_s > 0.0) else None,
            should_abort=should_abort,
        )
        total_abnormal += abn
        if max_pts > observed_max_pts:
            observed_max_pts = max_pts
        if res is not None and max_pts > head_max_pts + 0.5:
            covered_distinct = True
        if is_tail:
            probed_tail = True
            tail_offset_used = offset_s
            tail_res = res
            tail_max_pts = max(tail_max_pts, max_pts)
        if res is True:
            return True, False

    resolved_audio_overhang = False
    if (
        probed_tail
        and end_s > 0.0
        and not has_stream_duration
        and (tail_res is None or tail_max_pts < tail_offset_used - 0.25)
    ):
        actual_video_end = _find_last_video_pts(
            probe_bin,
            input_str,
            stream_spec=stream_spec,
            start_s=max(0.0, base_s, observed_max_pts),
            upper_s=end_s,
            observed_max_pts=observed_max_pts,
            should_abort=should_abort,
        )
        if actual_video_end > head_max_pts + 0.5:
            resolved_audio_overhang = True
            real_tail_span = max(1.5, (tail_cap - 15) / eff_fps)
            real_tail_start = max(0.0, max(base_s, actual_video_end - real_tail_span))
            t_res, t_abn, t_max_pts = _sample_vfr_window_streaming(
                probe_bin,
                input_str,
                fps,
                time_base,
                stream_spec=stream_spec,
                start_s=real_tail_start,
                target_packets=max(tail_cap, int(math.ceil(eff_fps * 2.5))),
                abs_end_s=actual_video_end + 1.0,
                should_abort=should_abort,
            )
            total_abnormal += t_abn
            if t_res is not None and t_max_pts > head_max_pts + 0.5:
                covered_distinct = True
            if t_max_pts > tail_max_pts:
                tail_max_pts = t_max_pts
            if t_res is True:
                return True, False

    tail_end_margin_s = max(0.35, 6.0 / eff_fps)
    if (
        probed_tail
        and not resolved_audio_overhang
        and tail_res is not None
        and end_s > 0.0
        and tail_max_pts < end_s - tail_end_margin_s
        and (end_s - tail_max_pts) <= max(6.0, duration * 0.5)
    ):
        followup_start = max(
            0.0,
            max(tail_max_pts - 0.25, end_s - max(1.5, 90.0 / eff_fps)),
        )
        f_res, f_abn, f_max_pts = _sample_vfr_window_streaming(
            probe_bin,
            input_str,
            fps,
            time_base,
            stream_spec=stream_spec,
            start_s=followup_start,
            target_packets=max(120, int(math.ceil(eff_fps * 2.5))),
            abs_end_s=end_s + 2.0,
            should_abort=should_abort,
        )
        total_abnormal += f_abn
        if f_res is not None and f_max_pts > head_max_pts + 0.5:
            covered_distinct = True
        if f_res is True:
            return True, False

    if rate_diff > 0.015:
        if total_abnormal >= 2:
            return True, False
        if duration > 8.0:
            for frac in (0.25, 0.75):
                target_s = max(0.0, base_s + duration * frac)
                res, abn, max_pts = _sample_vfr_interval(
                    probe_bin,
                    input_str,
                    fps,
                    time_base,
                    stream_spec=stream_spec,
                    interval_spec=f"{target_s:.3f}%+#80",
                    packet_cap=80,
                    min_target_pts=target_s,
                    should_abort=should_abort,
                )
                total_abnormal += abn
                if res is not None and max_pts > head_max_pts + 0.5:
                    covered_distinct = True
                if res is True or total_abnormal >= 2:
                    return True, False
        if rate_diff > 0.025 and (
            not covered_distinct or duration <= 0.0 or (fps > 0 and duration * fps > 140.0)
        ):
            return True, False
        if extra_windows and not covered_distinct:
            return True, False

    return None, True


def _parse_side_data_number(val: Any) -> float | None:
    if val is None:
        return None
    raw = str(val).strip()
    if not raw or raw in ("N/A", "0/0"):
        return None
    try:
        return float(Fraction(raw))
    except (ValueError, ZeroDivisionError):
        try:
            return float(raw)
        except ValueError:
            return None


def _parse_hdr10_side_data(side_data_list: Sequence[Any]) -> tuple[str, str]:
    """Extract canonical x265-format ``(master_display, max_cll)`` from ffprobe side data."""
    master_display = ""
    max_cll = ""
    for sd in side_data_list:
        if not isinstance(sd, dict):
            continue
        sd_type = str(sd.get("side_data_type") or "").lower()
        if not master_display and "mastering display" in sd_type:
            gx = _parse_side_data_number(sd.get("green_x"))
            gy = _parse_side_data_number(sd.get("green_y"))
            bx = _parse_side_data_number(sd.get("blue_x"))
            by = _parse_side_data_number(sd.get("blue_y"))
            rx = _parse_side_data_number(sd.get("red_x"))
            ry = _parse_side_data_number(sd.get("red_y"))
            wpx = _parse_side_data_number(sd.get("white_point_x"))
            wpy = _parse_side_data_number(sd.get("white_point_y"))
            max_l = _parse_side_data_number(sd.get("max_luminance"))
            min_l = _parse_side_data_number(sd.get("min_luminance"))
            vals = (gx, gy, bx, by, rx, ry, wpx, wpy, max_l, min_l)
            if all(v is not None for v in vals):
                assert (
                    gx is not None
                    and gy is not None
                    and bx is not None
                    and by is not None
                    and rx is not None
                    and ry is not None
                    and wpx is not None
                    and wpy is not None
                    and max_l is not None
                    and min_l is not None
                )
                master_display = (
                    f"G({round(gx * 50000)},{round(gy * 50000)})"
                    f"B({round(bx * 50000)},{round(by * 50000)})"
                    f"R({round(rx * 50000)},{round(ry * 50000)})"
                    f"WP({round(wpx * 50000)},{round(wpy * 50000)})"
                    f"L({round(max_l * 10000)},{round(min_l * 10000)})"
                )
        elif not max_cll and "content light level" in sd_type:
            max_c = _parse_side_data_number(sd.get("max_content"))
            max_a = _parse_side_data_number(sd.get("max_average"))
            if max_c is not None and max_a is not None and (max_c > 0 or max_a > 0):
                max_cll = f"{int(round(max_c))},{int(round(max_a))}"
    return master_display, max_cll


def _extract_hdr10_metadata(
    video_stream: dict[str, Any],
    probe_bin: str,
    input_str: str,
    *,
    stream_spec: str = "v:0",
) -> tuple[str, str]:
    """Extract HDR10 static metadata from stream side data, falling back to first frame."""
    master_display, max_cll = _parse_hdr10_side_data(video_stream.get("side_data_list") or ())
    if master_display and max_cll:
        return master_display, max_cll

    try:
        proc = subprocess.run(
            [
                probe_bin,
                "-v",
                "error",
                "-select_streams",
                stream_spec,
                "-show_entries",
                "frame_side_data_list",
                "-read_intervals",
                "%+#1",
                "-of",
                "json",
                input_str,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFPROBE_TIMEOUT_S,
            **_subprocess_kwargs(long_running=False),
        )
    except (OSError, subprocess.TimeoutExpired):
        return master_display, max_cll

    if proc.returncode != 0:
        return master_display, max_cll
    try:
        payload = json.loads(proc.stdout.decode("utf-8", errors="replace"))
    except (ValueError, TypeError):
        return master_display, max_cll
    frames = payload.get("frames") or []
    if not frames or not isinstance(frames[0], dict):
        return master_display, max_cll
    f_md, f_cll = _parse_hdr10_side_data(frames[0].get("side_data_list") or ())
    return master_display or f_md, max_cll or f_cll


def _format_svtav1_master_display(x265_md: str) -> str:
    """Convert x265 integer ``master-display`` string into SVT-AV1 floating-point syntax."""
    m = re.fullmatch(
        r"G\((\d+),(\d+)\)B\((\d+),(\d+)\)R\((\d+),(\d+)\)"
        r"WP\((\d+),(\d+)\)L\((\d+),(\d+)\)",
        x265_md.strip(),
    )
    if m is None:
        return ""
    nums = [int(g) for g in m.groups()]
    gx, gy, bx, by, rx, ry, wpx, wpy, max_l, min_l = nums
    return (
        f"G({gx / 50000:.6g},{gy / 50000:.6g})"
        f"B({bx / 50000:.6g},{by / 50000:.6g})"
        f"R({rx / 50000:.6g},{ry / 50000:.6g})"
        f"WP({wpx / 50000:.6g},{wpy / 50000:.6g})"
        f"L({max_l / 10000:.6g},{min_l / 10000:.6g})"
    )


def _extract_frame_timestamp(fr: Any, tb_frac: Fraction | None) -> Fraction | None:
    """Extract an exact timestamp ``Fraction`` from a single ffprobe decoded frame record."""
    if not isinstance(fr, dict):
        return None
    raw_ts = fr.get("best_effort_timestamp")
    if raw_ts is None or str(raw_ts) in ("", "N/A"):
        raw_ts = fr.get("pts")
    if raw_ts is not None and str(raw_ts) not in ("", "N/A") and tb_frac is not None:
        try:
            return Fraction(int(raw_ts)) * tb_frac
        except (TypeError, ValueError):
            pass
    raw_t = fr.get("best_effort_timestamp_time")
    if raw_t is None or str(raw_t) in ("", "N/A"):
        raw_t = fr.get("pts_time")
    if raw_t is not None and str(raw_t) not in ("", "N/A"):
        try:
            return Fraction(str(raw_t)).limit_denominator(1000000)
        except (ValueError, ZeroDivisionError):
            pass
    return None


def _probe_initial_decoded_frames(
    probe_bin: str,
    input_str: str,
    *,
    stream_spec: str,
    frame_read_count: int,
    has_b_frames: int,
    should_abort: Callable[[], bool] | None = None,
) -> list[Any] | None:
    """Run ffprobe to inspect initial decoded frames for missing-PTS start-time alignment."""
    try:
        rc_fr, out_fr, err_fr = _run_ffprobe_json(
            [
                probe_bin,
                "-v",
                "error",
                "-select_streams",
                stream_spec,
                "-show_entries",
                "frame=best_effort_timestamp,best_effort_timestamp_time,pts,pts_time",
                "-read_intervals",
                f"%+#{frame_read_count}",
                "-of",
                "json",
                input_str,
            ],
            timeout=_FFPROBE_TIMEOUT_S,
            should_abort=should_abort,
        )
    except subprocess.TimeoutExpired as exc:
        if has_b_frames > 0:
            raise RuntimeError(
                "Timed out probing first decoded frame timestamp on a B-frame stream lacking "
                "packet PTS; cannot determine accurate decode start_time"
            ) from exc
        return None
    except OSError as exc:
        if has_b_frames > 0:
            raise RuntimeError(
                f"Failed to probe first decoded frame timestamp on a B-frame stream lacking "
                f"packet PTS: {exc}"
            ) from exc
        return None
    if rc_fr != 0:
        if has_b_frames > 0:
            err_msg = err_fr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffprobe failed to inspect first decoded frame on a B-frame stream lacking "
                f"packet PTS (exit {rc_fr}): {err_msg}"
            )
        return None
    try:
        fr_payload = json.loads(out_fr.decode("utf-8", errors="replace"))
    except (ValueError, TypeError) as exc:
        if has_b_frames > 0:
            raise RuntimeError(
                "Invalid JSON while probing first decoded frame timestamp on a B-frame stream "
                "lacking packet PTS; cannot determine accurate decode start_time"
            ) from exc
        return None
    raw_frames = fr_payload.get("frames") if isinstance(fr_payload, dict) else None
    if not isinstance(raw_frames, list):
        if has_b_frames > 0:
            raise RuntimeError(
                "Malformed frame probe output on a B-frame stream lacking packet PTS; "
                "cannot determine accurate decode start_time"
            )
        return None
    if not raw_frames:
        if has_b_frames > 0:
            raise RuntimeError(
                "First-frame probe returned no frames on a B-frame stream lacking packet PTS; "
                "cannot determine accurate decode start_time"
            )
        return None
    return raw_frames


def _probe_missing_pts_decode_start(
    probe_bin: str,
    input_str: str,
    *,
    stream_spec: str,
    time_base_str: str,
    container_start_frac: Fraction,
    fps: float,
    has_b_frames: int,
    should_abort: Callable[[], bool] | None = None,
) -> Fraction | None:
    """Detect decoder B-frame reorder delay on streams with missing initial packet PTS."""
    try:
        rc_pkt, out_pkt, err_pkt = _run_ffprobe_json(
            [
                probe_bin,
                "-v",
                "error",
                "-select_streams",
                stream_spec,
                "-show_entries",
                "packet=pts_time",
                "-read_intervals",
                "%+#5",
                "-of",
                "json",
                input_str,
            ],
            timeout=_FFPROBE_TIMEOUT_S,
            should_abort=should_abort,
        )
    except subprocess.TimeoutExpired as exc:
        if has_b_frames > 0:
            raise RuntimeError(
                "Timed out probing initial video packets on a B-frame stream; "
                "cannot verify packet PTS availability or decode start_time"
            ) from exc
        return None
    except OSError as exc:
        if has_b_frames > 0:
            raise RuntimeError(
                f"Failed to probe initial video packets on a B-frame stream: {exc}"
            ) from exc
        return None
    if rc_pkt != 0:
        if has_b_frames > 0:
            err_msg = err_pkt.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffprobe failed to inspect initial video packets on a B-frame stream "
                f"(exit {rc_pkt}): {err_msg}"
            )
        return None
    try:
        pkt_payload = json.loads(out_pkt.decode("utf-8", errors="replace"))
    except (ValueError, TypeError) as exc:
        if has_b_frames > 0:
            raise RuntimeError(
                "Invalid JSON while probing initial video packets on a B-frame stream; "
                "cannot verify packet PTS availability or decode start_time"
            ) from exc
        return None
    if not isinstance(pkt_payload, dict) or not isinstance(pkt_payload.get("packets"), list):
        if has_b_frames > 0:
            raise RuntimeError(
                "Malformed packet probe output on a B-frame stream; "
                "cannot verify packet PTS availability or decode start_time"
            )
        return None
    pkts = pkt_payload["packets"]
    if not pkts:
        if has_b_frames > 0:
            raise RuntimeError(
                "Initial packet probe returned no packets on a B-frame stream; "
                "cannot verify packet PTS availability or decode start_time"
            )
        return None
    # Only adjust when initial packets lack PTS (e.g. H.264 AVI with no packet PTS, or
    # MPEG-4 Part 2 AVI where leading I/P packets lack PTS while B packets carry PTS).
    # When all initial packets carry explicit PTS, preserve real container A/V start offsets.
    if all(isinstance(p, dict) and p.get("pts_time") not in (None, "", "N/A") for p in pkts):
        return None

    frame_read_count = max(5, int(has_b_frames) + 3)
    frames = _probe_initial_decoded_frames(
        probe_bin,
        input_str,
        stream_spec=stream_spec,
        frame_read_count=frame_read_count,
        has_b_frames=has_b_frames,
        should_abort=should_abort,
    )
    if frames is None:
        return None

    tb_frac: Fraction | None = None
    try:
        parsed_tb = Fraction(str(time_base_str).strip())
        if parsed_tb > 0:
            tb_frac = parsed_tb
    except (ValueError, ZeroDivisionError):
        tb_frac = None

    indexed_ts: list[tuple[int, Fraction]] = []
    for frame_idx, fr in enumerate(frames):
        ts = _extract_frame_timestamp(fr, tb_frac)
        if ts is not None:
            indexed_ts.append((frame_idx, ts))

    first_pts: Fraction | None = (
        indexed_ts[0][1] if (indexed_ts and indexed_ts[0][0] == 0) else None
    )
    if first_pts is None:
        # Never substitute a later frame's timestamp (index >= 1) as frame 0's decode start;
        # re-verify once with a wider initial decode window before failing closed.
        recheck_frames = _probe_initial_decoded_frames(
            probe_bin,
            input_str,
            stream_spec=stream_spec,
            frame_read_count=max(frame_read_count * 2, 10),
            has_b_frames=has_b_frames,
            should_abort=should_abort,
        )
        if recheck_frames is not None:
            recheck_ts: list[tuple[int, Fraction]] = []
            for frame_idx, fr in enumerate(recheck_frames):
                ts = _extract_frame_timestamp(fr, tb_frac)
                if ts is not None:
                    recheck_ts.append((frame_idx, ts))
            if recheck_ts and recheck_ts[0][0] == 0:
                first_pts = recheck_ts[0][1]
            elif recheck_ts and not indexed_ts:
                indexed_ts = recheck_ts

    if first_pts is None:
        if has_b_frames > 0:
            detail = (
                f" (first valid timestamp appeared at decoded frame index {indexed_ts[0][0]}: "
                f"{indexed_ts[0][1].numerator}/{indexed_ts[0][1].denominator}s, not frame 0)"
                if indexed_ts
                else ""
            )
            raise RuntimeError(
                f"First decoded frame (index 0) lacked a valid timestamp on a B-frame stream "
                f"with missing initial packet PTS{detail}; cannot determine accurate decode "
                "start_time without risking dropped leading frames"
            )
        return None
    delay = first_pts - container_start_frac
    eff_fps = Fraction(fps).limit_denominator(10000) if fps > 0 else Fraction(30, 1)
    max_reorder_delay = Fraction(max(int(has_b_frames) + 2, 16), 1) / eff_fps
    if 0 < delay <= max_reorder_delay:
        return first_pts
    return None


def _snap_standard_fps(frac: Fraction, rel_tol: float = 2e-4) -> Fraction:
    """Snap near-standard CFR rational rates to exact NTSC/PAL broadcast fractions."""
    if frac <= 0:
        return Fraction(30, 1)
    fps_val = float(frac)
    for std in _STANDARD_FRAME_RATES:
        std_val = float(std)
        if abs(fps_val - std_val) / std_val <= rel_tol:
            return std
    return frac.limit_denominator(100000)


def probe_video(
    ffmpeg_path: str | Path,
    input_path: str | Path,
    ffprobe_path: str | Path | None = None,
    *,
    should_abort: Callable[[], bool] | None = None,
) -> VideoInfo:
    """Inspect video dimensions, frame rate, VFR status, audio/subtitle codecs, and color."""
    ffmpeg_str = str(ffmpeg_path)
    input_str = str(input_path)
    probe_bin = _resolve_ffprobe(ffmpeg_str, ffprobe_path)
    if not probe_bin:
        raise FfprobeNotFoundError(
            "ffprobe executable not found; required for accurate video probing"
        )

    if should_abort is not None and should_abort():
        raise _PipelineAbortError()

    try:
        rc, stdout_bytes, stderr_bytes = _run_ffprobe_json(
            [
                probe_bin,
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                input_str,
            ],
            timeout=_FFPROBE_TIMEOUT_S,
            should_abort=should_abort,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe timed out after {_FFPROBE_TIMEOUT_S:.0f}s: {input_str}") from (
            exc
        )
    if rc != 0:
        err = stderr_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffprobe failed (exit {rc}): {err}")

    payload = json.loads(stdout_bytes.decode("utf-8", errors="replace"))
    streams = payload.get("streams") or []
    fmt_info = payload.get("format") or {}

    video_stream = _select_primary_video_stream(streams)
    non_pic_video_count = sum(
        1
        for s in streams
        if s.get("codec_type") == "video"
        and int((s.get("disposition") or {}).get("attached_pic", 0) or 0) == 0
    )
    if non_pic_video_count == 0 and video_stream is not None:
        non_pic_video_count = 1
    has_audio = False
    audio_codecs: list[str] = []
    audio_channels: list[int] = []
    has_subtitles = False
    subtitle_streams: list[dict[str, Any]] = []
    sub_ordinal = 0
    for stream in streams:
        ctype = stream.get("codec_type")
        if ctype == "audio":
            has_audio = True
            cname = str(stream.get("codec_name") or "").lower()
            audio_codecs.append(cname)
            try:
                ch = int(stream.get("channels") or 0)
            except (TypeError, ValueError):
                ch = 0
            audio_channels.append(ch)
        elif ctype == "subtitle":
            has_subtitles = True
            tags = stream.get("tags") or {}
            subtitle_streams.append(
                {
                    "index": int(stream.get("index", sub_ordinal)),
                    "subIndex": sub_ordinal,
                    "codecName": str(stream.get("codec_name") or "").lower(),
                    "language": str(tags.get("language") or ""),
                }
            )
            sub_ordinal += 1

    if video_stream is None:
        raise RuntimeError(f"No video stream found in: {input_str}")

    video_stream_index = int(video_stream.get("index", 0) or 0)
    video_stream_spec = str(video_stream_index)
    width = int(video_stream["width"])
    height = int(video_stream["height"])
    rotation = _extract_rotation(video_stream)
    sar_str = str(video_stream.get("sample_aspect_ratio") or "1:1")
    if abs(rotation) % 180 == 90:
        width, height = height, width
        parsed_sar = _parse_sar_fraction(sar_str)
        if parsed_sar is not None:
            sar_str = f"{parsed_sar[1]}:{parsed_sar[0]}"

    avg_fps, avg_fps_str = _parse_fps(video_stream.get("avg_frame_rate"))
    r_fps, r_fps_str = _parse_fps(video_stream.get("r_frame_rate"))
    if avg_fps > 0:
        fps, fps_str = avg_fps, avg_fps_str
    elif r_fps > 0:
        fps, fps_str = r_fps, r_fps_str
    else:
        fps, fps_str = 30.0, "30/1"
    if not r_fps_str:
        r_fps_str = fps_str

    format_start_time_str = _parse_rational_str(fmt_info.get("start_time"), default="0/1")
    raw_start = video_stream.get("start_time")
    if raw_start is None or str(raw_start).strip() in ("", "N/A"):
        start_time_str = format_start_time_str
    else:
        start_time_str = _parse_rational_str(raw_start, default=format_start_time_str)

    stream_duration = 0.0
    if video_stream.get("duration") is not None:
        try:
            s_val = float(video_stream["duration"])
            if s_val > 0:
                stream_duration = s_val
        except (TypeError, ValueError):
            pass

    duration = stream_duration
    if duration <= 0.0 and fmt_info.get("duration") is not None:
        try:
            f_val = float(fmt_info["duration"])
            if f_val > 0:
                duration = f_val
        except (TypeError, ValueError):
            pass

    pix_fmt = str(video_stream.get("pix_fmt") or "yuv420p")
    bit_depth = _infer_bit_depth(pix_fmt, video_stream.get("bits_per_raw_sample"))
    color_primaries = str(video_stream.get("color_primaries") or "")
    color_trc = str(video_stream.get("color_transfer") or "")
    color_space = str(video_stream.get("color_space") or "")
    color_range = str(video_stream.get("color_range") or "")
    is_hdr = color_trc.lower() in _HDR_TRCS

    stream_nb_frames = 0
    if video_stream.get("nb_frames") is not None:
        try:
            parsed_nb = int(video_stream["nb_frames"])
            if parsed_nb > 0:
                stream_nb_frames = parsed_nb
        except (TypeError, ValueError):
            stream_nb_frames = 0

    time_base = _parse_time_base(video_stream.get("time_base"))
    start_time_s = float(Fraction(start_time_str))
    pkt_vfr, vfr_scan_incomplete = _detect_vfr_from_packets(
        probe_bin,
        input_str,
        fps,
        time_base,
        stream_spec=video_stream_spec,
        duration=duration,
        start_time_s=start_time_s,
        avg_fps=avg_fps,
        r_fps=r_fps,
        has_stream_duration=(stream_duration > 0.0),
        should_abort=should_abort,
        expected_stream_nb_frames=stream_nb_frames,
    )
    if pkt_vfr is not None:
        is_vfr = pkt_vfr
        vfr_scan_incomplete = False
    else:
        is_vfr = bool(
            avg_fps > 0 and r_fps > 0 and abs(avg_fps - r_fps) / max(avg_fps, r_fps) > 0.02
        )
        if is_vfr:
            vfr_scan_incomplete = False

    # For CFR streams, prefer exact r_frame_rate when within 0.5% of avg_frame_rate, and snap.
    if not is_vfr:
        chosen_str = fps_str
        if avg_fps > 0 and r_fps > 0 and abs(r_fps - avg_fps) / max(r_fps, avg_fps) < 0.005:
            chosen_str = r_fps_str
        try:
            snapped = _snap_standard_fps(Fraction(chosen_str))
            fps = float(snapped)
            fps_str = f"{snapped.numerator}/{snapped.denominator}"
        except (ValueError, ZeroDivisionError):
            pass

    mux_start_time_str = start_time_str
    # Check decoded start independently of VFR detection: B-frame streams whose initial packets
    # lack PTS (e.g. H.264 AVI or MPEG-4 Part 2 AVI with partial packet PTS) expose a reorder
    # delay on frame 0 that must not shift container mux start_time.
    has_b = int(video_stream.get("has_b_frames") or 0)
    if has_b > 0 or pkt_vfr is None:
        decoded_start = _probe_missing_pts_decode_start(
            probe_bin,
            input_str,
            stream_spec=video_stream_spec,
            time_base_str=str(video_stream.get("time_base") or ""),
            container_start_frac=Fraction(start_time_str),
            fps=fps,
            has_b_frames=has_b,
            should_abort=should_abort,
        )
        if decoded_start is not None:
            start_time_str = f"{decoded_start.numerator}/{decoded_start.denominator}"

    total_frames = 0
    if is_vfr and duration > 0:
        total_frames = max(1, int(round((stream_duration or duration) * fps)))
    else:
        total_frames = stream_nb_frames
        if total_frames <= 0 and duration > 0:
            total_frames = int(round((stream_duration or duration) * fps))

    hdr_master_display = ""
    hdr_max_cll = ""
    if is_hdr:
        hdr_master_display, hdr_max_cll = _extract_hdr10_metadata(
            video_stream, probe_bin, input_str, stream_spec=video_stream_spec
        )

    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        fpsStr=fps_str,
        rFpsStr=r_fps_str,
        startTimeStr=start_time_str,
        formatStartTimeStr=format_start_time_str,
        muxStartTimeStr=mux_start_time_str,
        sarStr=sar_str,
        totalFrames=total_frames,
        duration=duration,
        pixFmt=pix_fmt,
        bitDepth=bit_depth,
        colorPrimaries=color_primaries,
        colorTrc=color_trc,
        colorSpace=color_space,
        colorRange=color_range,
        isHdr=is_hdr,
        isVfr=is_vfr,
        hasAudio=has_audio,
        audioCodecs=audio_codecs,
        audioChannels=audio_channels,
        hasSubtitles=has_subtitles,
        subtitleStreams=subtitle_streams,
        rotation=rotation,
        usedFfprobe=True,
        hdrMasterDisplay=hdr_master_display,
        hdrMaxCll=hdr_max_cll,
        videoStreamIndex=video_stream_index,
        videoStreamCount=non_pic_video_count,
        streamNbFrames=stream_nb_frames,
        streamDuration=stream_duration,
        vfrScanIncomplete=vfr_scan_incomplete,
    )


def _probe_segment_frame_count(
    probe_bin: str,
    seg_path: str,
    *,
    timeout: float = _FFPROBE_TIMEOUT_S,
    should_abort: Callable[[], bool] | None = None,
) -> int:
    """Verify a sealed segment or output file with ``ffprobe`` and return video packet count."""
    cmd = [
        probe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=nb_read_packets,nb_frames",
        "-of",
        "json",
        seg_path,
    ]
    if should_abort is None:
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                **_subprocess_kwargs(long_running=False),
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"ffprobe segment verification timed out for {seg_path}") from exc
        rc = proc.returncode
        out_bytes = proc.stdout
        err_bytes = proc.stderr
    else:
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **_subprocess_kwargs(long_running=False),
        )
        deadline = time.monotonic() + timeout
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []

        def _read_all(stream: Any, bucket: list[bytes]) -> None:
            try:
                if stream is not None:
                    bucket.append(stream.read())
            except Exception:
                pass

        t_out = threading.Thread(target=_read_all, args=(p.stdout, out_chunks), daemon=True)
        t_err = threading.Thread(target=_read_all, args=(p.stderr, err_chunks), daemon=True)
        t_out.start()
        t_err.start()
        try:
            while True:
                if should_abort():
                    _stop_processes((p,), timeout=3.0)
                    raise _PipelineAbortError()
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    _stop_processes((p,), timeout=3.0)
                    raise RuntimeError(f"ffprobe segment verification timed out for {seg_path}")
                try:
                    rc = p.wait(timeout=min(0.1, rem))
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            for s in (p.stdout, p.stderr):
                if s is not None:
                    try:
                        s.close()
                    except Exception:
                        pass
        out_bytes = b"".join(out_chunks)
        err_bytes = b"".join(err_chunks)

    if rc != 0:
        err = err_bytes.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffprobe segment verification failed for {seg_path}: {err}")
    payload = json.loads(out_bytes.decode("utf-8", errors="replace"))
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"Segment contains no video stream: {seg_path}")
    st = streams[0]
    for key in ("nb_read_packets", "nb_frames"):
        raw = st.get(key)
        if raw is not None and str(raw) not in ("", "N/A"):
            try:
                val = int(raw)
                if val >= 0:
                    return val
            except (TypeError, ValueError):
                pass
    raise RuntimeError(f"Could not determine frame count for segment: {seg_path}")


def _verify_muxed_output(
    probe_bin: str,
    out_path: str,
    *,
    expected_frames: int = 0,
    should_abort: Callable[[], bool] | None = None,
) -> None:
    """Verify final muxed container has a valid video stream matching expected frame count."""
    try:
        proc = subprocess.run(
            [
                probe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames",
                "-of",
                "json",
                out_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_FFPROBE_TIMEOUT_S,
            **_subprocess_kwargs(long_running=False),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe output verification timed out for {out_path}") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffprobe output verification failed for {out_path}: {err}")
    payload = json.loads(proc.stdout.decode("utf-8", errors="replace"))
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"Final output contains no video stream: {out_path}")
    st = streams[0]
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Final output has invalid dimensions ({w}x{h}): {out_path}")

    if expected_frames > 0:
        header_frames = 0
        raw_nb = st.get("nb_frames")
        if raw_nb is not None and str(raw_nb) not in ("", "N/A"):
            try:
                header_frames = int(raw_nb)
            except (TypeError, ValueError):
                header_frames = 0

        if header_frames == expected_frames:
            return

        actual_packets = _probe_segment_frame_count(
            probe_bin,
            out_path,
            timeout=_FFPROBE_VERIFY_TIMEOUT_S,
            should_abort=should_abort,
        )
        if actual_packets != expected_frames:
            raise RuntimeError(
                f"Final muxed output frame count mismatch for {out_path}: "
                f"expected {expected_frames}, probed {actual_packets}"
            )


def _probe_video_stream_packet_span(
    probe_bin: str,
    input_str: str,
    *,
    stream_spec: str,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[int, float] | None:
    """Stream-count readable packets and PTS span in O(1) memory with non-blocking cancel."""
    cmd = [
        probe_bin,
        "-v",
        "error",
        "-select_streams",
        stream_spec,
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        input_str,
    ]
    pkt_count = 0
    min_pts: float | None = None
    max_pts: float | None = None

    def _consume(raw_text: str) -> bool:
        nonlocal pkt_count, min_pts, max_pts
        text = raw_text.rstrip(",")
        if not text:
            return True
        pkt_count += 1
        if text != "N/A":
            try:
                pts = float(text)
                if min_pts is None or pts < min_pts:
                    min_pts = pts
                if max_pts is None or pts > max_pts:
                    max_pts = pts
            except ValueError:
                pass
        return True

    try:
        _, rc, stderr_text = _stream_subprocess_lines(
            cmd,
            timeout=_FFPROBE_VERIFY_TIMEOUT_S,
            should_abort=should_abort,
            on_line=_consume,
        )
    except OSError:
        return None

    if rc != 0 or pkt_count <= 0 or stderr_text:
        return None
    span = (max_pts - min_pts) if (min_pts is not None and max_pts is not None) else 0.0
    return pkt_count, max(0.0, span)


def _read_exact(stream: Any, size: int) -> bytearray:
    """Read ``size`` bytes directly into a ``bytearray`` (zero secondary copy on full frame)."""
    buf = bytearray(size)
    view = memoryview(buf)
    received = 0
    readinto = getattr(stream, "readinto", None)
    if callable(readinto):
        while received < size:
            n = readinto(view[received:])
            if not n:
                break
            received += int(n)
    else:
        while received < size:
            chunk = stream.read(size - received)
            if not chunk:
                break
            end = received + len(chunk)
            view[received:end] = chunk
            received = end
    view.release()
    return buf if received == size else buf[:received]


def _drain_stderr(stream: Any, lines: deque[str]) -> None:
    try:
        while True:
            line = stream.readline()
            if not line:
                break
            lines.append(line.decode("utf-8", errors="replace").rstrip())
    except Exception:
        pass


def _resolve_model_native_scale(sr_mod: Any, model_index: int) -> float:
    if model_index < 0:
        return 1.0
    if hasattr(sr_mod, "getModelList"):
        try:
            for item in sr_mod.getModelList():
                if item.get("index") == model_index or item.get("ttaIndex") == model_index:
                    s = int(item.get("scale", 2))
                    if s > 0:
                        return float(s)
        except Exception:
            pass
    return 2.0


def _ensure_even(val: int) -> int:
    val = max(2, int(val))
    return val if (val % 2 == 0) else (val + 1)


def _default_out_pix_fmt(vcodec: str, proc_bit_depth: int) -> str:
    codec_l = vcodec.lower()
    if codec_l in _H264_HW_ENCODERS:
        return "nv12" if codec_l.endswith("_vaapi") else "yuv420p"
    if proc_bit_depth == 16:
        if any(hw in codec_l for hw in _HW_10BIT_P010_ENCODERS):
            return "p010le"
        return "yuv420p10le"
    if codec_l.endswith("_vaapi"):
        return "nv12"
    return "yuv420p"


def _normalize_hdr_mode(hdr_mode: str) -> str:
    if hdr_mode == "preserve":
        return "passthrough"
    if hdr_mode not in ("auto", "passthrough", "sdr"):
        raise ValueError(f"Unsupported hdr_mode: {hdr_mode!r}")
    return hdr_mode


def _resolve_color_range(info: VideoInfo) -> str:
    raw_range = str(info.get("colorRange") or "").strip().lower()
    if raw_range in ("pc", "jpeg", "full"):
        return "pc"
    if raw_range in _UNKNOWN_COLOR_VALUES:
        pix_fmt = str(info.get("pixFmt") or "").strip().lower()
        if pix_fmt.startswith("yuvj"):
            return "pc"
    return "tv"


def _resolve_input_color_args(info: VideoInfo) -> tuple[str, str]:
    """Return ``(in_color_matrix, in_range)`` for decoder YUV->RGB using source geometry only."""
    raw_space = str(info.get("colorSpace") or "").strip().lower()
    matrix = _SWSCALE_MATRIX_MAP.get(raw_space)
    if not matrix:
        if info.get("isHdr"):
            matrix = "bt2020"
        elif max(int(info.get("width", 0)), int(info.get("height", 0))) >= 720:
            matrix = "bt709"
        else:
            matrix = "bt601"
    return matrix, _resolve_color_range(info)


def _resolve_swscale_color_args(
    info: VideoInfo,
    hdr_mode: str,
    out_w: int,
    out_h: int,
) -> tuple[str, str]:
    """Return ``(out_color_matrix, out_range)`` for RGB->YUV conversion in ``scale`` filter."""
    if hdr_mode == "sdr" and info["isHdr"]:
        return "bt709", "tv"

    raw_space = str(info.get("colorSpace") or "").strip().lower()
    matrix = _SWSCALE_MATRIX_MAP.get(raw_space)
    if not matrix:
        if info["isHdr"]:
            matrix = "bt2020"
        elif max(info["width"], info["height"], out_w, out_h) >= 720:
            matrix = "bt709"
        else:
            matrix = "bt601"

    return matrix, _resolve_color_range(info)


def _append_color_tags(
    cmd: list[str],
    info: VideoInfo,
    hdr_mode: str,
    *,
    out_w: int = 0,
    out_h: int = 0,
) -> None:
    if hdr_mode == "sdr" and info["isHdr"]:
        cmd.extend(
            [
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-color_range",
                "tv",
            ]
        )
        return

    matrix, color_range = _resolve_swscale_color_args(
        info,
        hdr_mode,
        out_w or int(info.get("width", 0)),
        out_h or int(info.get("height", 0)),
    )
    inferred_cs = _SWSCALE_TO_VUI_MATRIX.get(matrix, "bt709")
    inferred_primaries = (
        "bt2020" if matrix == "bt2020" else ("bt709" if matrix == "bt709" else "smpte170m")
    )
    inferred_trc = (
        "smpte2084" if info.get("isHdr") else ("bt709" if matrix == "bt709" else "smpte170m")
    )

    primaries = str(info.get("colorPrimaries") or "")
    trc = str(info.get("colorTrc") or "")
    space = str(info.get("colorSpace") or "")
    c_range = str(info.get("colorRange") or "")

    cmd.extend(
        [
            "-color_primaries",
            inferred_primaries if primaries.lower() in _UNKNOWN_COLOR_VALUES else primaries,
            "-color_trc",
            inferred_trc if trc.lower() in _UNKNOWN_COLOR_VALUES else trc,
            "-colorspace",
            inferred_cs if space.lower() in _UNKNOWN_COLOR_VALUES else space,
            "-color_range",
            color_range if c_range.lower() in _UNKNOWN_COLOR_VALUES else c_range,
        ]
    )


def _merge_codec_params(
    flag: str,
    default_entries: Sequence[str],
    extra_args: list[str],
) -> list[str]:
    """Merge colon-separated encoder params (e.g. ``-x265-params``) without duplicating flags."""
    user_entries: list[str] = []
    remaining: list[str] = []
    idx = 0
    while idx < len(extra_args):
        token = extra_args[idx]
        if token == flag and idx + 1 < len(extra_args):
            raw_val = extra_args[idx + 1]
            user_entries.extend(part for part in raw_val.split(":") if part)
            idx += 2
            continue
        remaining.append(token)
        idx += 1

    if not default_entries and not user_entries:
        return remaining

    ordered_keys: list[str] = []
    merged_map: dict[str, str] = {}
    for entry in (*default_entries, *user_entries):
        key = entry.split("=", 1)[0].strip()
        if key not in merged_map:
            ordered_keys.append(key)
        merged_map[key] = entry
    merged_str = ":".join(merged_map[k] for k in ordered_keys)
    remaining.extend([flag, merged_str])
    return remaining


def _compute_mp4_timescale(fps_frac: Fraction) -> int:
    """Compute an exact integer MP4 timescale divisible by ``fps_frac.numerator``."""
    num = max(1, int(fps_frac.numerator))
    if num >= 10000:
        return num
    mult = int(math.ceil(10000.0 / float(num)))
    return num * mult


def _choose_segment_container(output_str: str, vcodec: str) -> str:
    """Select exact-timescale ``mp4`` segments for MP4-like outputs when codec allows."""
    ext = Path(output_str).suffix.lower()
    if ext in _MP4_LIKE_EXTENSIONS and vcodec.lower() in _MP4_SEGMENT_COMPAT_ENCODERS:
        return "mp4"
    return "mkv"


def _default_hw_quality(codec_l: str) -> str:
    if codec_l.endswith("_mf"):
        return "70"
    if codec_l.endswith("_videotoolbox"):
        return "60"
    return "22"


def _append_encoder_quality_and_gop(
    cmd: list[str],
    vcodec: str,
    crf: Any,
    preset: Any,
    closed_gop_frames: int | None = None,
) -> None:
    """Append codec-specific quality, preset, threading, and GOP flags (preserving scenecut)."""
    codec_l = vcodec.lower()
    is_hw = _is_hw_encoder(codec_l)

    if codec_l in ("libvpx-vp9", "libvpx"):
        cpu_used = "4" if (preset is _UNSET or preset is None or str(preset) == "") else str(preset)
        q = "30" if (crf is _UNSET or crf is None) else str(crf)
        cmd.extend(["-deadline", "good", "-cpu-used", cpu_used, "-b:v", "0", "-crf", q])
        if codec_l == "libvpx-vp9":
            cmd.extend(["-row-mt", "1"])
        if closed_gop_frames is not None and closed_gop_frames > 0:
            cmd.extend(["-g", str(int(closed_gop_frames))])
        return

    if codec_l == "libaom-av1":
        cpu_used = "6" if (preset is _UNSET or preset is None or str(preset) == "") else str(preset)
        q = "30" if (crf is _UNSET or crf is None) else str(crf)
        cmd.extend(["-cpu-used", cpu_used, "-row-mt", "1", "-b:v", "0", "-crf", q])
        if closed_gop_frames is not None and closed_gop_frames > 0:
            cmd.extend(["-g", str(int(closed_gop_frames))])
        return

    if codec_l == "libsvtav1":
        svt_preset = (
            "7" if (preset is _UNSET or preset is None or str(preset) == "") else str(preset)
        )
        q = "32" if (crf is _UNSET or crf is None) else str(crf)
        cmd.extend(["-preset", svt_preset, "-crf", q])
        if closed_gop_frames is not None and closed_gop_frames > 0:
            cmd.extend(["-g", str(int(closed_gop_frames))])
        return

    if preset is _UNSET:
        if not is_hw:
            cmd.extend(["-preset", "medium"])
    elif preset is not None and str(preset) != "":
        if not is_hw or codec_l.endswith(("_nvenc", "_qsv")):
            cmd.extend(["-preset", str(preset)])

    q_val: str | None
    if crf is _UNSET:
        q_val = _default_hw_quality(codec_l) if is_hw else "18"
    elif crf is not None:
        q_val = str(crf)
    else:
        q_val = None

    if q_val is not None:
        if codec_l.endswith("_nvenc"):
            cmd.extend(["-rc", "vbr", "-cq", q_val])
        elif codec_l.endswith("_qsv"):
            cmd.extend(["-global_quality", q_val])
        elif codec_l.endswith("_amf"):
            cmd.extend(["-rc", "cqp", "-qp_i", q_val, "-qp_p", q_val, "-qp_b", q_val])
        elif codec_l.endswith("_vaapi"):
            cmd.extend(["-qp", q_val])
        elif codec_l.endswith("_mf"):
            cmd.extend(["-rate_control", "quality", "-quality", q_val])
        elif codec_l.endswith("_videotoolbox"):
            cmd.extend(["-q:v", q_val])
        else:
            cmd.extend(["-crf", q_val])

    if closed_gop_frames is not None and closed_gop_frames > 0:
        k = str(int(closed_gop_frames))
        if codec_l == "libx264":
            cmd.extend(["-g", k, "-flags", "+cgop"])
        else:
            cmd.extend(["-g", k])


def _resolve_subtitle_args(
    output_str: str,
    info: VideoInfo,
    copy_subtitles: bool,
    subtitle_policy: str = "strict",
) -> list[str]:
    """Compute FFmpeg subtitle mapping/transcoding arguments for the target container."""
    if not copy_subtitles or not info["hasSubtitles"]:
        return []
    if subtitle_policy not in ("strict", "skip_incompatible"):
        raise ValueError(f"Unsupported subtitle_policy: {subtitle_policy!r}")

    ext = Path(output_str).suffix.lower()
    if ext in _NO_SUBTITLE_EXTENSIONS:
        if subtitle_policy == "strict":
            raise IncompatibleSubtitleError(
                f"Container '{ext}' does not support embedded subtitle streams. "
                "Use '.mkv' or set subtitle_policy='skip_incompatible'."
            )
        return []

    if ext in _MP4_LIKE_EXTENSIONS:
        target_sub_codec = "mov_text"
    elif ext in _WEBM_EXTENSIONS:
        target_sub_codec = "webvtt"
    else:
        return ["-map", "1:s?", "-c:s", "copy"]

    sub_streams = info.get("subtitleStreams") or []
    if not sub_streams:
        return ["-map", "1:s?", "-c:s", target_sub_codec]

    incompatible = [s for s in sub_streams if s.get("codecName", "") in _BITMAP_SUBTITLE_CODECS]
    if not incompatible:
        return ["-map", "1:s?", "-c:s", target_sub_codec]

    if subtitle_policy == "strict":
        bad_codecs = sorted({s.get("codecName", "unknown") for s in incompatible})
        raise IncompatibleSubtitleError(
            f"Container '{ext}' does not support bitmap subtitle codec(s): "
            f"{', '.join(bad_codecs)}. Use '.mkv' or set subtitle_policy='skip_incompatible'."
        )

    compatible = [s for s in sub_streams if s.get("codecName", "") not in _BITMAP_SUBTITLE_CODECS]
    if not compatible:
        return []
    args: list[str] = []
    for s in compatible:
        args.extend(["-map", f"1:s:{int(s['subIndex'])}"])
    args.extend(["-c:s", target_sub_codec])
    return args


def _build_decoder_cmd(
    ffmpeg_str: str,
    input_str: str,
    info: VideoInfo,
    pipe_pix_fmt: str,
    hdr_mode: str,
    *,
    extra_input_args: Sequence[str] | None = None,
    fps_frac: Fraction,
    start_time_frac: Fraction,
    format_start_time_frac: Fraction = Fraction(0, 1),
    resume_frame: int = 0,
    fps_mode_args: Sequence[str] | None = None,
) -> list[str]:
    """Build exact-rational FFmpeg decoder command with normalized timeline and explicit map."""
    cmd: list[str] = [ffmpeg_str, "-hide_banner", "-v", "error", "-xerror"]
    k_anchor = max(0, int(resume_frame) - 4) if resume_frame > 0 else 0
    skip_frames = int(resume_frame) - k_anchor
    abs_anchor_t = start_time_frac + Fraction(k_anchor * fps_frac.denominator, fps_frac.numerator)
    if resume_frame > 0:
        # Input-level -ss adds ic->start_time internally, so seek relative to format_start_time.
        # Omit redundant '-ss 0' (AVI demuxers can return 0 frames on '-ss 0 -copyts').
        rel_anchor = float(abs_anchor_t - format_start_time_frac)
        seek_sec = max(0.0, rel_anchor - _RESUME_SEEK_BACKTRACK_S)
        if seek_sec > 0.0:
            cmd.extend(["-ss", f"{seek_sec:.6f}"])
    cmd.append("-copyts")

    if extra_input_args:
        cmd.extend(str(a) for a in extra_input_args)
    cmd.extend(["-i", input_str])

    stream_idx = info.get("videoStreamIndex")
    map_spec = f"0:{int(stream_idx)}" if stream_idx is not None else "0:v:0"
    cmd.extend(["-map", map_spec])

    tonemap_chain = (
        f"zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
        f"tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format={pipe_pix_fmt}"
    )

    # Subtract source stream start_time so relative fps start_time lands on an exact integer frame.
    vf_parts: list[str] = []
    if start_time_frac != 0:
        vf_parts.append(
            f"setpts=PTS-(({start_time_frac.numerator}/{start_time_frac.denominator})/TB)"
        )
    rel_anchor_t = Fraction(k_anchor * fps_frac.denominator, fps_frac.numerator)
    vf_parts.append(
        f"fps={fps_frac.numerator}/{fps_frac.denominator}:"
        f"start_time={rel_anchor_t.numerator}/{rel_anchor_t.denominator}"
    )
    if skip_frames > 0:
        vf_parts.append(f"trim=start_frame={skip_frames}")
    vf_parts.append("setpts=PTS-STARTPTS")
    if hdr_mode == "sdr" and info["isHdr"]:
        vf_parts.append(tonemap_chain)
    else:
        in_matrix, in_range = _resolve_input_color_args(info)
        vf_parts.append(
            f"scale=in_color_matrix={in_matrix}:in_range={in_range}:flags={_SWS_CHROMA_FLAGS}"
        )

    passthrough_args = (
        list(fps_mode_args)
        if fps_mode_args is not None
        else list(_resolve_passthrough_fps_args(ffmpeg_str))
    )
    cmd.extend(
        [
            "-vf",
            ",".join(vf_parts),
            *passthrough_args,
            "-f",
            "rawvideo",
            "-pix_fmt",
            pipe_pix_fmt,
            "pipe:1",
        ]
    )
    return cmd


def _build_segment_encoder_cmd(
    ffmpeg_str: str,
    output_str: str,
    info: VideoInfo,
    *,
    pipe_pix_fmt: str,
    out_w: int,
    out_h: int,
    fps_str: str,
    out_vcodec: str,
    out_pix_fmt: str,
    crf: Any,
    preset: Any,
    hdr_mode: str,
    closed_gop_frames: int | None = None,
    preserve_sar: bool = True,
    extra_output_args: Sequence[str] | None = None,
    segment_container: str | None = None,
    video_track_timescale: int | None = None,
) -> list[str]:
    """Build FFmpeg segment encoder command with explicit color, HDR10, VAAPI & SAR handling."""
    codec_l = out_vcodec.lower()
    is_vaapi = codec_l.endswith("_vaapi")
    extra_list = [str(a) for a in extra_output_args] if extra_output_args else []

    matrix, color_range = _resolve_swscale_color_args(info, hdr_mode, out_w, out_h)
    vf_parts = [
        f"scale=out_color_matrix={matrix}:out_range={color_range}:flags={_SWS_CHROMA_FLAGS}"
    ]
    if preserve_sar:
        sar = _parse_sar_fraction(info.get("sarStr"))
        if sar is not None:
            vf_parts.append(f"setsar={sar[0]}/{sar[1]}")
    if is_vaapi:
        vaapi_sw_fmt = "p010" if out_pix_fmt.lower() in _TEN_BIT_PIX_FMTS else "nv12"
        vf_parts.extend([f"format={vaapi_sw_fmt}", "hwupload"])

    cmd: list[str] = [ffmpeg_str, "-hide_banner", "-v", "error", "-y"]
    if is_vaapi and not any(a in ("-vaapi_device", "-init_hw_device") for a in extra_list):
        cmd.extend(["-vaapi_device", _DEFAULT_VAAPI_DEVICE])
    cmd.extend(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            pipe_pix_fmt,
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            fps_str,
            "-i",
            "pipe:0",
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            ",".join(vf_parts),
            "-c:v",
            out_vcodec,
        ]
    )
    if not is_vaapi:
        cmd.extend(["-pix_fmt", out_pix_fmt])

    _append_encoder_quality_and_gop(
        cmd, out_vcodec, crf, preset, closed_gop_frames=closed_gop_frames
    )
    _append_color_tags(cmd, info, hdr_mode, out_w=out_w, out_h=out_h)

    preserve_hdr = hdr_mode != "sdr" and bool(info.get("isHdr"))
    hdr_md = str(info.get("hdrMasterDisplay") or "")
    hdr_cll = str(info.get("hdrMaxCll") or "")
    if codec_l == "libx264":
        extra_list = _merge_codec_params("-x264-params", ("repeat-headers=1",), extra_list)
    elif codec_l == "libx265":
        x265_defaults: list[str] = ["repeat-headers=1"]
        if preserve_hdr:
            if str(info.get("colorTrc") or "").lower() == "smpte2084":
                x265_defaults.append("hdr10=1")
            if hdr_md:
                x265_defaults.append(f"master-display={hdr_md}")
            if hdr_cll:
                x265_defaults.append(f"max-cll={hdr_cll}")
        extra_list = _merge_codec_params("-x265-params", x265_defaults, extra_list)
    elif codec_l == "libsvtav1" and preserve_hdr:
        svt_defaults: list[str] = []
        if hdr_md:
            svt_md = _format_svtav1_master_display(hdr_md)
            if svt_md:
                svt_defaults.append(f"mastering-display={svt_md}")
        if hdr_cll:
            svt_defaults.append(f"content-light={hdr_cll}")
        if svt_defaults:
            extra_list = _merge_codec_params("-svtav1-params", svt_defaults, extra_list)

    if extra_list:
        cmd.extend(extra_list)

    seg_fmt = segment_container
    if seg_fmt is None:
        seg_fmt = "mp4" if Path(output_str).suffix.lower() in _MP4_LIKE_EXTENSIONS else "mkv"
    if seg_fmt == "mp4":
        if video_track_timescale is not None and video_track_timescale > 0:
            cmd.extend(["-video_track_timescale", str(int(video_track_timescale))])
        cmd.extend(["-f", "mp4", output_str])
    else:
        cmd.extend(["-f", "matroska", output_str])
    return cmd


def _build_mux_cmd(
    ffmpeg_str: str,
    concat_file: str,
    input_str: str,
    output_str: str,
    info: VideoInfo,
    *,
    copy_audio: bool,
    audio_codec: str,
    copy_subtitles: bool,
    subtitle_policy: str,
    out_vcodec: str = "",
    input_offset_s: float = 0.0,
    video_track_timescale: int | None = None,
) -> list[str]:
    """Build final container-aware concat/mux command with audio, subtitle & font handling."""
    ext = Path(output_str).suffix.lower()

    cmd: list[str] = [
        ffmpeg_str,
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        concat_file,
    ]
    if abs(input_offset_s) > 1e-4:
        cmd.extend(["-itsoffset", f"{input_offset_s:.6f}"])
    cmd.extend(["-i", input_str, "-map", "0:v:0"])
    if copy_audio and info["hasAudio"]:
        cmd.extend(
            _resolve_audio_args(
                output_str,
                audio_codec,
                info.get("audioCodecs") or (),
                info.get("audioChannels") or (),
            )
        )
    cmd.extend(_resolve_subtitle_args(output_str, info, copy_subtitles, subtitle_policy))
    if ext == ".mkv" and copy_subtitles:
        cmd.extend(["-map", "1:t?", "-c:t", "copy"])
    cmd.extend(["-map_metadata", "1", "-map_chapters", "1", "-c:v", "copy"])
    if info.get("rotation", 0) != 0:
        cmd.extend(["-metadata:s:v:0", "rotate=0"])
    if ext in _MP4_LIKE_EXTENSIONS:
        if video_track_timescale is not None and video_track_timescale > 0:
            cmd.extend(["-video_track_timescale", str(int(video_track_timescale))])
        if _is_hevc_encoder(out_vcodec):
            cmd.extend(["-tag:v", "hvc1"])
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(output_str)
    return cmd


def _fingerprint_from_file_obj(fh: BinaryIO) -> tuple[dict[str, Any], tuple[int, int]]:
    st = os.fstat(fh.fileno())
    fh.seek(0)
    hasher = hashlib.sha256()
    hasher.update(fh.read(1024 * 1024))
    fp = {
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "head_sha256_1mb": hasher.hexdigest(),
    }
    return fp, (int(st.st_dev), int(st.st_ino))


def _compute_source_fingerprint(input_path: Path) -> dict[str, Any]:
    with input_path.open("rb") as fh:
        fp, _ = _fingerprint_from_file_obj(fh)
    return fp


def _compute_file_sha256(
    path: Path,
    *,
    should_abort: Callable[[], bool] | None = None,
    chunk_size: int = _HASH_CHUNK_BYTES,
) -> str:
    """Compute SHA-256 of ``path`` in chunks with responsive cancel checks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            if should_abort is not None and should_abort():
                raise _PipelineAbortError()
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _verify_segment_strict_decode(
    ffmpeg_bin: str,
    seg_path: str,
    *,
    timeout: float = _FFPROBE_VERIFY_TIMEOUT_S,
    should_abort: Callable[[], bool] | None = None,
) -> None:
    """Strictly decode a legacy segment with ``-xerror`` to detect equal-length corruption."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-i",
        seg_path,
        "-f",
        "null",
        "-",
    ]
    _, rc, stderr_text = _stream_subprocess_lines(
        cmd,
        timeout=timeout,
        on_line=lambda _line: True,
        should_abort=should_abort,
    )
    if rc is None:
        raise RuntimeError(f"Strict decode check timed out for {seg_path}")
    if rc != 0 or stderr_text:
        raise RuntimeError(
            f"Strict decode check failed for {seg_path} (exit {rc}): "
            f"{stderr_text or 'decode error'}"
        )


def _create_exclusive_mux_tmp(output_p: Path) -> Path:
    """Atomically create a unique task-owned mux temp file preserving container suffix."""
    out_parent = output_p.parent
    if out_parent and str(out_parent) not in ("", "."):
        out_parent.mkdir(parents=True, exist_ok=True)
    safe_stem = (output_p.stem[:48] or "video").replace(os.sep, "_")
    if os.altsep:
        safe_stem = safe_stem.replace(os.altsep, "_")
    fd, tmp_str = tempfile.mkstemp(
        prefix=f".{safe_stem}.sr_mux_",
        suffix=f".tmp{output_p.suffix}",
        dir=str(out_parent if str(out_parent) not in ("", ".") else Path.cwd()),
    )
    os.close(fd)
    return Path(tmp_str)


def _resolve_owned_mux_tmp(record: Any, expected_parent: Path | None = None) -> Path | None:
    """Validate an owned ``pending_mux_tmp`` manifest record before cleanup."""
    if not isinstance(record, dict):
        return None
    raw_path = str(record.get("path") or "").strip()
    raw_name = str(record.get("name") or "").strip()
    raw_dir = str(record.get("output_dir") or "").strip()
    if not raw_path or not raw_name or not raw_dir:
        return None
    if not _MUX_TMP_FILENAME_RE.fullmatch(raw_name):
        return None
    try:
        tmp_resolved = Path(raw_path).resolve()
        dir_resolved = Path(raw_dir).resolve()
    except OSError:
        return None
    if tmp_resolved.name != raw_name or tmp_resolved.parent != dir_resolved:
        return None
    if expected_parent is not None:
        try:
            if tmp_resolved.parent != expected_parent.resolve():
                return None
        except OSError:
            return None
    return tmp_resolved


def _posix_atomic_rename_noreplace(tmp_path: Path, dst_path: Path) -> bool:
    """Attempt OS-native atomic non-overwriting rename on Linux/macOS.

    Returns:
        ``True`` if atomically renamed, ``False`` if unsupported on this platform/filesystem.

    Raises:
        FileExistsError: If the destination already exists (atomic rejection).
    """
    src_b = os.fsencode(tmp_path)
    dst_b = os.fsencode(dst_path)
    unsupported = {
        errno.ENOSYS,
        errno.EINVAL,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
    }

    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return False

    if sys.platform.startswith("linux"):
        fn = getattr(libc, "renameat2", None)
        if fn is None:
            return False
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = fn(-100, src_b, -100, dst_b, 1)  # AT_FDCWD=-100, RENAME_NOREPLACE=1
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(
                errno.EEXIST, f"Output path already exists: {dst_path}", str(dst_path)
            )
        if err in unsupported:
            return False
        raise OSError(err, os.strerror(err), str(tmp_path), None, str(dst_path))

    if sys.platform == "darwin":
        fn = getattr(libc, "renamex_np", None)
        if fn is None:
            return False
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = fn(src_b, dst_b, 0x00000004)  # RENAME_EXCL
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(
                errno.EEXIST, f"Output path already exists: {dst_path}", str(dst_path)
            )
        if err in unsupported:
            return False
        raise OSError(err, os.strerror(err), str(tmp_path), None, str(dst_path))

    return False


def _atomic_publish_no_overwrite(tmp_path: Path, dst_path: Path) -> None:
    """Atomically publish ``tmp_path`` to ``dst_path`` without overwriting any existing file."""
    try:
        os.link(tmp_path, dst_path)
    except FileExistsError:
        raise
    except OSError:
        # Fallback for filesystems that do not support hard links (e.g., FAT32 / exFAT).
        if sys.platform == "win32" and os.name == "nt":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.MoveFileExW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
            kernel32.MoveFileExW.restype = ctypes.c_int
            ok = kernel32.MoveFileExW(str(tmp_path), str(dst_path), 0)
            if not ok:
                win_err = ctypes.get_last_error()
                if win_err in (80, 183):  # ERROR_FILE_EXISTS / ERROR_ALREADY_EXISTS
                    raise FileExistsError(
                        errno.EEXIST, f"Output path already exists: {dst_path}", str(dst_path)
                    ) from None
                raise ctypes.WinError(win_err)
            return

        if _posix_atomic_rename_noreplace(tmp_path, dst_path):
            return
        if dst_path.exists():
            raise FileExistsError(
                errno.EEXIST, f"Output path already exists: {dst_path}", str(dst_path)
            ) from None
        raise AtomicPublishUnsupportedError(
            f"Output filesystem for {dst_path} does not support atomic non-overwriting publish "
            "(neither hard links nor RENAME_NOREPLACE/RENAME_EXCL); keeping segments intact"
        ) from None

    try:
        tmp_path.unlink()
    except OSError as exc:
        logger.warning("Failed to unlink temporary mux hard link %s: %s", tmp_path, exc)


def _estimate_preprobed_total_frames(info: VideoInfo | None) -> int:
    """Estimate total frame count from ``preprobed_info`` when aborting before full planning."""
    if info is None:
        return 0
    try:
        fps = float(info.get("fps") or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    try:
        stream_dur = float(info.get("streamDuration") or 0.0)
    except (TypeError, ValueError):
        stream_dur = 0.0
    try:
        dur = float(info.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    try:
        total = int(info.get("totalFrames") or 0)
    except (TypeError, ValueError):
        total = 0
    try:
        stream_nb = int(info.get("streamNbFrames") or 0)
    except (TypeError, ValueError):
        stream_nb = 0

    if info.get("isVfr"):
        eff_dur = stream_dur or dur
        if eff_dur > 0.0 and fps > 0.0:
            return max(1, int(round(eff_dur * fps)))
        return max(0, total)
    if stream_nb > 0:
        return stream_nb
    if total > 0:
        return total
    eff_dur = stream_dur or dur
    if eff_dur > 0.0 and fps > 0.0:
        return max(1, int(round(eff_dur * fps)))
    return 0


def _peek_committed_progress(work_dir: Path) -> tuple[int, int, bool]:
    """Read committed ``(frames, segment_count, last_is_final)`` from ``manifest.json``."""
    manifest_path = work_dir / "manifest.json"
    if not manifest_path.is_file():
        return 0, 0, False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return 0, 0, False
    if not isinstance(data, dict) or data.get("manifest_version") != 1:
        return 0, 0, False
    raw_segments = [
        entry
        for entry in (data.get("segments") or [])
        if isinstance(entry, dict) and entry.get("status") == "done"
    ]
    if not raw_segments:
        return 0, 0, False
    try:
        raw_segments.sort(key=lambda s: int(s["index"]))
        frames = sum(max(0, int(s.get("actual_frames", 0) or 0)) for s in raw_segments)
        last_final = bool(raw_segments[-1].get("is_final") is True)
    except (KeyError, TypeError, ValueError):
        return 0, 0, False
    return frames, len(raw_segments), last_final


def _compute_params_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    raw = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    with tmp_path.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass
    os.replace(tmp_path, path)


def _normalize_target_fps(info: VideoInfo) -> Fraction:
    try:
        avg_frac = Fraction(info["fpsStr"])
    except (ValueError, ZeroDivisionError):
        avg_frac = Fraction(30, 1)
    if avg_frac <= 0:
        avg_frac = Fraction(30, 1)

    if info.get("isVfr"):
        fps_val = float(avg_frac)
        if fps_val < 1.0 or fps_val > 240.0:
            return Fraction(60, 1) if fps_val > 45.0 else Fraction(30, 1)
        return avg_frac.limit_denominator(100000)

    chosen = avg_frac
    raw_r = str(info.get("rFpsStr") or "").strip()
    if raw_r:
        try:
            r_frac = Fraction(raw_r)
            if r_frac > 0:
                r_val = float(r_frac)
                a_val = float(avg_frac)
                if abs(r_val - a_val) / max(r_val, a_val) < 0.005:
                    chosen = r_frac
        except (ValueError, ZeroDivisionError):
            pass
    return _snap_standard_fps(chosen)


def _compute_pipeline_queue_size(frame_bytes: int) -> int:
    """Bound async pipe queue slots by frame memory budget (128 MiB per queue)."""
    if frame_bytes <= 0:
        return _PIPELINE_QUEUE_SIZE
    return max(1, min(_PIPELINE_QUEUE_SIZE, _PIPELINE_QUEUE_MEM_BUDGET_BYTES // int(frame_bytes)))


class _AsyncFrameReader:
    """Background frame pre-reader overlapping FFmpeg decode with GPU inference."""

    def __init__(self, stream: Any, frame_bytes: int, maxsize: int = _PIPELINE_QUEUE_SIZE) -> None:
        self._stream = stream
        self._frame_bytes = frame_bytes
        self._queue: queue.Queue[bytearray | None] = queue.Queue(maxsize=maxsize)
        self._stop_event = threading.Event()
        self.error: BaseException | None = None
        self.read_ms: float = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _put_with_stop(self, item: bytearray | None) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                raw = _read_exact(self._stream, self._frame_bytes)
                self.read_ms += (time.monotonic() - t0) * 1000.0
                if not raw:
                    self._put_with_stop(None)
                    return
                if len(raw) < self._frame_bytes:
                    if not self._stop_event.is_set():
                        msg = (
                            f"Incomplete frame from decoder pipe: received {len(raw)} bytes, "
                            f"expected {self._frame_bytes}"
                        )
                        logger.warning(msg)
                        self.error = RuntimeError(msg)
                    self._put_with_stop(None)
                    return
                if not self._put_with_stop(raw):
                    return
        except BaseException as exc:
            if not self._stop_event.is_set():
                self.error = exc
            self._put_with_stop(None)

    def next_frame(
        self,
        should_abort: Callable[[], bool] | None = None,
    ) -> bytearray | None:
        """Return the next decoded raw frame ``bytearray``, or None on EOF."""
        while True:
            if should_abort is not None and should_abort():
                raise _PipelineAbortError()
            try:
                item = self._queue.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        if item is None and self.error is not None:
            raise RuntimeError(f"Decoder pipe read failed: {self.error}") from self.error
        return item

    def request_stop(self) -> None:
        """Non-blocking signal to exit loop and unblock any ``queue.put`` waiter."""
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def join(self, timeout: float = 2.0) -> None:
        """Wait for the reader thread to exit (call after terminating decoder process)."""
        self._thread.join(timeout=timeout)

    def stop(self) -> None:
        """Convenience stop+join for standalone callers whose stream already reaches EOF."""
        self.request_stop()
        self.join(timeout=1.0)


class _AsyncSegmentWriter:
    """Background encoder pipe writer overlapping FFmpeg encoding with GPU inference."""

    def __init__(self, stdin_stream: Any, maxsize: int = _PIPELINE_QUEUE_SIZE) -> None:
        self._stdin = stdin_stream
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=maxsize)
        self._abort_event = threading.Event()
        self.error: BaseException | None = None
        self.write_ms: float = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _write_full(self, data: bytes) -> None:
        n = self._stdin.write(data)
        if n is None or n <= 0:
            raise BrokenPipeError("Segment encoder pipe returned 0 bytes written")
        written = int(n)
        total = len(data)
        if written >= total:
            return
        view = memoryview(data)
        try:
            while written < total:
                if self._abort_event.is_set():
                    return
                k = self._stdin.write(view[written:])
                if k is None or k <= 0:
                    raise BrokenPipeError("Segment encoder pipe returned 0 bytes written")
                written += int(k)
        finally:
            view.release()

    def _run(self) -> None:
        try:
            while not self._abort_event.is_set():
                item = self._queue.get()
                if item is None:
                    break
                t0 = time.monotonic()
                self._write_full(item)
                self.write_ms += (time.monotonic() - t0) * 1000.0
        except OSError as exc:
            if not self._abort_event.is_set():
                if isinstance(exc, BrokenPipeError) or exc.errno in (errno.EPIPE, errno.EINVAL):
                    err = RuntimeError("FFmpeg segment encoder pipe closed unexpectedly")
                    err.__cause__ = exc
                    self.error = err
                else:
                    self.error = exc
        except BaseException as exc:
            if not self._abort_event.is_set():
                self.error = exc
        finally:
            try:
                self._stdin.close()
            except Exception:
                pass

    def enqueue(
        self,
        data: bytes,
        should_abort: Callable[[], bool] | None = None,
    ) -> None:
        """Queue one upscaled frame for writing, surfacing any prior write error."""
        while True:
            if self.error is not None:
                raise self.error
            if should_abort is not None and should_abort():
                raise _PipelineAbortError()
            try:
                self._queue.put(data, timeout=0.05)
                return
            except queue.Full:
                continue

    def finish(
        self,
        timeout: float | None = None,
        *,
        should_abort: Callable[[], bool] | None = None,
    ) -> bool:
        """Flush queued frames and close encoder stdin; return False on timeout or raise abort."""
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        if self.error is None:
            while not self._abort_event.is_set():
                if self.error is not None:
                    break
                if should_abort is not None and should_abort():
                    self.abort()
                    raise _PipelineAbortError()
                if deadline is not None and time.monotonic() >= deadline:
                    self.abort()
                    return False
                try:
                    self._queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue
        while self._thread.is_alive():
            if should_abort is not None and should_abort():
                self.abort()
                raise _PipelineAbortError()
            if deadline is not None and time.monotonic() >= deadline:
                self.abort()
                return False
            wait_step = 0.05
            if deadline is not None:
                wait_step = min(wait_step, max(0.01, deadline - time.monotonic()))
            self._thread.join(timeout=wait_step)
        if self.error is not None:
            raise self.error
        return True

    def abort(self) -> None:
        """Immediately abort writing, unblock queues, and close stdin."""
        self._abort_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._stdin.close()
        except Exception:
            pass
        self._thread.join(timeout=1.0)


def _next_oom_tile(current_tile: int) -> int | None:
    """Return the next strictly smaller tile size from the OOM backoff ladder."""
    for candidate in _OOM_TILE_LADDER:
        if current_tile <= 0 or candidate < current_tile:
            return candidate
    return None


def _infer_frame_with_oom_backoff(
    sr_module: Any,
    raw_in: bytearray | bytes,
    *,
    in_w: int,
    in_h: int,
    model_index: int,
    out_w: int,
    out_h: int,
    proc_bit_depth: int,
    base_tile: int,
    sticky_tile_cap: int | None,
) -> tuple[dict[str, Any] | None, str, str, int | None, float]:
    """Run ``processRaw`` with structured ``errorCode`` routing (OOM tile ladder, no getLastError).

    Returns:
        ``(result_dict_or_none, error_code, error_msg, updated_sticky_tile_cap, elapsed_ms)``.
    """
    if sticky_tile_cap is not None:
        tile = sticky_tile_cap if base_tile <= 0 else min(base_tile, sticky_tile_cap)
    else:
        tile = base_tile

    total_ms = 0.0
    updated_cap = sticky_tile_cap
    saw_oom = False

    while True:
        t0 = time.monotonic()
        res = sr_module.processRaw(
            raw_in,
            in_w,
            in_h,
            3,
            int(model_index),
            outWidth=out_w,
            outHeight=out_h,
            bitDepth=proc_bit_depth,
            tileSize=int(tile),
        )
        total_ms += (time.monotonic() - t0) * 1000.0

        if isinstance(res, dict) and res.get("data"):
            if saw_oom and tile > 0:
                updated_cap = tile if updated_cap is None else min(updated_cap, tile)
            return res, "ok", "", updated_cap, total_ms

        if isinstance(res, dict):
            err_code = str(res.get("errorCode") or "").strip().lower()
            err_msg = str(res.get("error") or "").strip()
            if not err_code:
                err_code = "model_error"
        else:
            err_code = "invalid_arg"
            err_msg = "processRaw returned None"

        if err_code == "oom":
            saw_oom = True
            next_tile = _next_oom_tile(tile)
            if next_tile is not None:
                logger.warning(
                    "Video frame OOM at tileSize=%d; retrying with tileSize=%d",
                    tile,
                    next_tile,
                )
                tile = next_tile
                continue
        return None, err_code, err_msg, updated_cap, total_ms


class _ManifestStore:
    """Persistent atomic ledger for segmented video work directory and resume validation."""

    def __init__(
        self,
        work_dir: Path,
        *,
        source_fingerprint: dict[str, Any],
        params_hash: str,
        fps_frac: Fraction,
        start_time_frac: Fraction,
        seg_frames_k: int,
        resume: bool,
        probe_bin: str | None = None,
        ffmpeg_bin: str | None = None,
        legacy_params_hash: str | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> None:
        self.work_dir = work_dir
        self._work_dir_resolved = work_dir.resolve()
        self.manifest_path = work_dir / "manifest.json"
        self.concat_path = work_dir / "concat.txt"
        self.fps_frac = fps_frac
        self.start_time_frac = start_time_frac
        self.seg_frames_k = seg_frames_k
        self.done_segments: list[dict[str, Any]] = []
        self._manifest: dict[str, Any] = {}
        self._verified_segment_stats: dict[str, tuple[int, int]] = {}

        work_dir.mkdir(parents=True, exist_ok=True)
        for leftover in work_dir.glob("*.tmp*"):
            try:
                if leftover.is_file():
                    leftover.unlink()
            except OSError:
                pass

        if resume and self.manifest_path.is_file():
            self._load_and_validate(
                source_fingerprint,
                params_hash,
                probe_bin=probe_bin,
                ffmpeg_bin=ffmpeg_bin,
                legacy_params_hash=legacy_params_hash,
                should_abort=should_abort,
            )
        else:
            self._cleanup_existing_manifest_mux_tmp()
            self._reset_fresh(source_fingerprint, params_hash)

    def _cleanup_existing_manifest_mux_tmp(self) -> None:
        if not self.manifest_path.is_file():
            return
        try:
            old_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(old_manifest, dict):
            return
        tmp_p = _resolve_owned_mux_tmp(old_manifest.get("pending_mux_tmp"))
        if tmp_p is not None and tmp_p.is_file():
            try:
                tmp_p.unlink()
            except OSError:
                pass

    @staticmethod
    def _parse_manifest_positive_fps(manifest: dict[str, Any]) -> Fraction:
        raw_num = manifest.get("fps_num")
        raw_den = manifest.get("fps_den")
        if (
            raw_num is None
            or raw_den is None
            or isinstance(raw_num, (bool, float))
            or isinstance(raw_den, (bool, float))
        ):
            raise ManifestMismatchError(
                f"Missing or invalid frame rate fields in manifest: "
                f"fps_num={raw_num!r}, fps_den={raw_den!r}"
            )
        try:
            fps_num = int(raw_num)
            fps_den = int(raw_den)
        except (TypeError, ValueError) as exc:
            raise ManifestMismatchError(
                f"Invalid frame rate fields in manifest: fps_num={raw_num!r}, fps_den={raw_den!r}"
            ) from exc
        if fps_num <= 0 or fps_den <= 0:
            raise ManifestMismatchError(
                f"Non-positive frame rate in manifest: fps_num={fps_num}, fps_den={fps_den}"
            )
        return Fraction(fps_num, fps_den)

    def _validate_segment_filename(
        self,
        raw_name: Any,
        *,
        expected_index: int | None = None,
    ) -> Path:
        name = str(raw_name or "")
        if not _SEGMENT_FILENAME_RE.fullmatch(name):
            raise ManifestMismatchError(f"Unsafe or invalid segment filename in manifest: {name!r}")
        if expected_index is not None:
            ext = Path(name).suffix.lstrip(".")
            expected_name = f"seg_{int(expected_index):04d}.{ext}"
            if name != expected_name:
                raise ManifestMismatchError(
                    f"Segment filename mismatch at index {expected_index}: "
                    f"expected {expected_name!r}, got {name!r}"
                )
        seg_path = self.work_dir / name
        try:
            resolved = seg_path.resolve()
        except OSError as exc:
            raise ManifestMismatchError(f"Invalid segment path in manifest: {name!r}") from exc
        if resolved.parent != self._work_dir_resolved:
            raise ManifestMismatchError(
                f"Segment path escapes work directory in manifest: {name!r}"
            )
        return seg_path

    def _load_and_validate(
        self,
        source_fingerprint: dict[str, Any],
        params_hash: str,
        *,
        probe_bin: str | None = None,
        ffmpeg_bin: str | None = None,
        legacy_params_hash: str | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> None:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ManifestMismatchError(f"Corrupted manifest.json: {exc}") from exc
        if manifest.get("manifest_version") != 1:
            raise ManifestMismatchError(
                f"Unsupported manifest_version: {manifest.get('manifest_version')!r}"
            )
        if manifest.get("source_fingerprint") != source_fingerprint:
            raise ManifestMismatchError(
                "Source video file changed since previous run (fingerprint mismatch)"
            )
        stored_hash = manifest.get("params_hash")
        migrated_manifest = False
        if stored_hash == params_hash:
            pass
        elif legacy_params_hash is not None and stored_hash == legacy_params_hash:
            migrated_manifest = True
            manifest["params_hash"] = params_hash
        else:
            raise ManifestMismatchError(
                "Encoding or model parameters changed since previous run (params_hash mismatch)"
            )

        # Clean up any owned leftover mux temp file recorded in this manifest.
        stale_tmp = _resolve_owned_mux_tmp(manifest.get("pending_mux_tmp"))
        if stale_tmp is not None:
            try:
                if stale_tmp.is_file():
                    stale_tmp.unlink()
            except OSError:
                pass
            manifest.pop("pending_mux_tmp", None)
            migrated_manifest = True
        elif "pending_mux_tmp" in manifest:
            manifest.pop("pending_mux_tmp", None)
            migrated_manifest = True

        stored_fps = self._parse_manifest_positive_fps(manifest)
        try:
            raw_start_time = manifest["start_time"]
            if raw_start_time is None or isinstance(raw_start_time, bool):
                raise ValueError("invalid start_time type")
            stored_start_time = Fraction(str(raw_start_time))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise ManifestMismatchError(
                f"Invalid or missing start_time in manifest: {exc}"
            ) from exc
        raw_seg_k = manifest.get("segment_frames_k")
        if isinstance(raw_seg_k, bool) or isinstance(raw_seg_k, float) or raw_seg_k is None:
            raise ManifestMismatchError(f"Invalid or missing segment_frames_k: {raw_seg_k!r}")
        try:
            stored_seg_k = int(raw_seg_k)
        except (TypeError, ValueError) as exc:
            raise ManifestMismatchError(f"Invalid segment_frames_k in manifest: {exc}") from exc
        if stored_seg_k <= 0:
            raise ManifestMismatchError(
                f"Invalid non-positive segment_frames_k in manifest: {stored_seg_k}"
            )
        raw_segments = [
            dict(entry)
            for entry in (manifest.get("segments") or [])
            if isinstance(entry, dict) and entry.get("status") == "done"
        ]
        if raw_segments and stored_fps != self.fps_frac:
            raise ManifestMismatchError(
                f"Target frame rate mismatch between manifest and run plan: manifest has "
                f"{stored_fps.numerator}/{stored_fps.denominator}, current plan resolved "
                f"{self.fps_frac.numerator}/{self.fps_frac.denominator}; "
                "existing segments cannot be reused safely (recompute required from segment 0)"
            )
        if raw_segments and stored_start_time != self.start_time_frac:
            raise ManifestMismatchError(
                f"Decoded timeline start_time changed between runs: manifest has "
                f"{stored_start_time.numerator}/{stored_start_time.denominator}, "
                f"current probe resolved "
                f"{self.start_time_frac.numerator}/{self.start_time_frac.denominator}; "
                "existing segments may contain shifted or duplicated frames and cannot be "
                "reused safely (recompute required from segment 0)"
            )
        if not raw_segments and stored_fps != self.fps_frac:
            manifest["fps_num"] = self.fps_frac.numerator
            manifest["fps_den"] = self.fps_frac.denominator
            migrated_manifest = True
        else:
            self.fps_frac = stored_fps
        if not raw_segments and stored_start_time != self.start_time_frac:
            manifest["start_time"] = (
                f"{self.start_time_frac.numerator}/{self.start_time_frac.denominator}"
            )
            migrated_manifest = True
        else:
            self.start_time_frac = stored_start_time
        self.seg_frames_k = stored_seg_k
        try:
            raw_segments.sort(key=lambda s: int(s["index"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ManifestMismatchError(f"Invalid segment index in manifest: {exc}") from exc

        expected_idx = 0
        expected_start_frame = 0
        last_pos = len(raw_segments) - 1
        for pos, seg_entry in enumerate(raw_segments):
            if should_abort is not None and should_abort():
                raise _PipelineAbortError()
            seg_idx = int(seg_entry["index"])
            if seg_idx != expected_idx:
                raise ManifestMismatchError(
                    f"Non-contiguous segment index in manifest: expected {expected_idx}, "
                    f"got {seg_idx} (valid prefix: {expected_idx} segments / "
                    f"{expected_start_frame} frames; recompute required from segment "
                    f"{expected_idx})"
                )
            try:
                actual_frames = int(seg_entry["actual_frames"])
                start_frame = int(seg_entry["start_frame"])
                expected_bytes = int(seg_entry.get("bytes", -1))
            except (KeyError, TypeError, ValueError) as exc:
                raise ManifestMismatchError(
                    f"Malformed segment record at index {seg_idx}: {exc}"
                ) from exc

            if actual_frames <= 0:
                raise ManifestMismatchError(
                    f"Invalid actual_frames={actual_frames} for segment {seg_idx}"
                )
            if start_frame != expected_start_frame:
                raise ManifestMismatchError(
                    f"Non-contiguous start_frame for segment {seg_idx}: "
                    f"expected {expected_start_frame}, got {start_frame}"
                )
            if seg_entry.get("is_final") is True and pos != last_pos:
                raise ManifestMismatchError(
                    f"Non-terminal segment {seg_idx} is marked is_final=True"
                )

            seg_file = self._validate_segment_filename(
                seg_entry.get("file"), expected_index=seg_idx
            )
            if not seg_file.is_file():
                raise ManifestMismatchError(
                    f"Missing committed segment file {seg_file.name} at index {seg_idx} "
                    f"(valid prefix: {expected_idx} segments / {expected_start_frame} frames; "
                    f"recompute required from segment {seg_idx})"
                )

            seg_stat = seg_file.stat()
            disk_bytes = int(seg_stat.st_size)
            if expected_bytes <= 0 or disk_bytes != expected_bytes:
                probed_detail = ""
                if probe_bin:
                    try:
                        probed = _probe_segment_frame_count(
                            probe_bin, str(seg_file), should_abort=should_abort
                        )
                        probed_detail = f", ffprobe packets={probed}/{actual_frames}"
                    except _PipelineAbortError:
                        raise
                    except Exception as probe_exc:
                        probed_detail = f", ffprobe error={probe_exc}"
                raise ManifestMismatchError(
                    f"Corrupted committed segment {seg_file.name} at index {seg_idx}: "
                    f"size {disk_bytes} != expected {expected_bytes}{probed_detail} "
                    f"(valid prefix: {expected_idx} segments / {expected_start_frame} frames; "
                    f"recompute required from segment {seg_idx})"
                )

            expected_sha256 = str(seg_entry.get("sha256") or "").strip().lower()
            if expected_sha256:
                actual_sha256 = _compute_file_sha256(seg_file, should_abort=should_abort)
                if actual_sha256 != expected_sha256:
                    raise ManifestMismatchError(
                        f"Corrupted committed segment {seg_file.name} at index {seg_idx}: "
                        f"sha256 mismatch (valid prefix: {expected_idx} segments / "
                        f"{expected_start_frame} frames; recompute required from segment "
                        f"{seg_idx})"
                    )
            elif ffmpeg_bin:
                try:
                    _verify_segment_strict_decode(
                        ffmpeg_bin, str(seg_file), should_abort=should_abort
                    )
                except _PipelineAbortError:
                    raise
                except Exception as dec_exc:
                    raise ManifestMismatchError(
                        f"Corrupted legacy segment {seg_file.name} at index {seg_idx}: "
                        f"{dec_exc} (valid prefix: {expected_idx} segments / "
                        f"{expected_start_frame} frames; recompute required from segment "
                        f"{seg_idx})"
                    ) from dec_exc
                seg_entry["sha256"] = _compute_file_sha256(seg_file, should_abort=should_abort)
                migrated_manifest = True

            self._verified_segment_stats[seg_file.name] = (disk_bytes, int(seg_stat.st_mtime_ns))
            self.done_segments.append(seg_entry)
            expected_idx += 1
            expected_start_frame += actual_frames

        if migrated_manifest:
            logger.info(
                "Updated manifest metadata/checksums in %s during resume validation",
                self.manifest_path,
            )
            manifest["segments"] = list(self.done_segments)
            _atomic_write_json(self.manifest_path, manifest)

        self._manifest = manifest

    def _reset_fresh(self, source_fingerprint: dict[str, Any], params_hash: str) -> None:
        for pattern in ("seg_*.mkv", "seg_*.mp4"):
            for old_seg in self.work_dir.glob(pattern):
                try:
                    old_seg.unlink()
                except OSError:
                    pass
        self._manifest = {
            "manifest_version": 1,
            "source_fingerprint": source_fingerprint,
            "params_hash": params_hash,
            "start_time": f"{self.start_time_frac.numerator}/{self.start_time_frac.denominator}",
            "fps_num": self.fps_frac.numerator,
            "fps_den": self.fps_frac.denominator,
            "segment_frames_k": self.seg_frames_k,
            "segments": [],
        }
        _atomic_write_json(self.manifest_path, self._manifest)

    @property
    def committed_frames(self) -> int:
        """Total frames recorded across all committed segments."""
        return sum(int(s["actual_frames"]) for s in self.done_segments)

    @property
    def all_segments_finished(self) -> bool:
        """Return True if the last committed segment is marked final."""
        return bool(self.done_segments and self.done_segments[-1].get("is_final") is True)

    @property
    def next_seg_index(self) -> int:
        """Next segment ordinal index."""
        return (int(self.done_segments[-1]["index"]) + 1) if self.done_segments else 0

    def commit_segment(self, record: dict[str, Any]) -> None:
        """Append one committed segment record after verifying strict prefix continuity."""
        expected_idx = len(self.done_segments)
        expected_start = self.committed_frames
        seg_idx = int(record.get("index", -1))
        start_frame = int(record.get("start_frame", -1))
        actual_frames = int(record.get("actual_frames", 0))
        if seg_idx != expected_idx:
            raise RuntimeError(
                f"Cannot commit non-contiguous segment index {seg_idx} (expected {expected_idx}); "
                f"preserving valid prefix of {expected_start} frames"
            )
        if start_frame != expected_start:
            raise RuntimeError(
                f"Cannot commit segment {seg_idx} with start_frame={start_frame} "
                f"(expected {expected_start}); preserving valid prefix"
            )
        if actual_frames <= 0:
            raise RuntimeError(
                f"Cannot commit segment {seg_idx} with actual_frames={actual_frames}"
            )
        seg_file = self._validate_segment_filename(record.get("file"), expected_index=seg_idx)
        if seg_file.is_file():
            st = seg_file.stat()
            self._verified_segment_stats[seg_file.name] = (int(st.st_size), int(st.st_mtime_ns))
        self.done_segments.append(record)
        self._manifest["segments"] = list(self.done_segments)
        _atomic_write_json(self.manifest_path, self._manifest)

    def record_pending_mux_tmp(self, tmp_path: Path) -> None:
        """Persist ownership metadata for the task's exclusive mux temporary file."""
        resolved = tmp_path.resolve()
        self._manifest["pending_mux_tmp"] = {
            "path": str(resolved),
            "name": resolved.name,
            "output_dir": str(resolved.parent),
        }
        _atomic_write_json(self.manifest_path, self._manifest)

    def clear_pending_mux_tmp(self) -> None:
        """Remove owned mux temp metadata from ``manifest.json``."""
        if "pending_mux_tmp" in self._manifest:
            self._manifest.pop("pending_mux_tmp", None)
            _atomic_write_json(self.manifest_path, self._manifest)

    def verify_segments_integrity(
        self,
        *,
        ffmpeg_bin: str | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> None:
        """Verify committed segments before mux when disk metadata changed since last check."""
        expected_start_frame = 0
        for expected_idx, seg_entry in enumerate(self.done_segments):
            if should_abort is not None and should_abort():
                raise _PipelineAbortError()
            seg_file = self._validate_segment_filename(
                seg_entry.get("file"), expected_index=expected_idx
            )
            if not seg_file.is_file():
                raise ManifestMismatchError(
                    f"Missing committed segment file {seg_file.name} at index {expected_idx} "
                    f"before mux (valid prefix: {expected_idx} segments / "
                    f"{expected_start_frame} frames; recompute required from segment "
                    f"{expected_idx})"
                )
            st = seg_file.stat()
            sig = (int(st.st_size), int(st.st_mtime_ns))
            expected_bytes = int(seg_entry.get("bytes", -1))
            if expected_bytes <= 0 or sig[0] != expected_bytes:
                raise ManifestMismatchError(
                    f"Corrupted committed segment {seg_file.name} at index {expected_idx} "
                    f"before mux: size {sig[0]} != expected {expected_bytes} "
                    f"(valid prefix: {expected_idx} segments / {expected_start_frame} frames; "
                    f"recompute required from segment {expected_idx})"
                )
            if self._verified_segment_stats.get(seg_file.name) != sig:
                expected_sha256 = str(seg_entry.get("sha256") or "").strip().lower()
                if expected_sha256:
                    actual_sha256 = _compute_file_sha256(seg_file, should_abort=should_abort)
                    if actual_sha256 != expected_sha256:
                        raise ManifestMismatchError(
                            f"Corrupted committed segment {seg_file.name} at index "
                            f"{expected_idx} before mux: sha256 mismatch "
                            f"(valid prefix: {expected_idx} segments / {expected_start_frame} "
                            f"frames; recompute required from segment {expected_idx})"
                        )
                elif ffmpeg_bin:
                    try:
                        _verify_segment_strict_decode(
                            ffmpeg_bin, str(seg_file), should_abort=should_abort
                        )
                    except _PipelineAbortError:
                        raise
                    except Exception as dec_exc:
                        raise ManifestMismatchError(
                            f"Corrupted legacy segment {seg_file.name} at index "
                            f"{expected_idx} before mux: {dec_exc} "
                            f"(valid prefix: {expected_idx} segments / {expected_start_frame} "
                            f"frames; recompute required from segment {expected_idx})"
                        ) from dec_exc
                self._verified_segment_stats[seg_file.name] = sig
            expected_start_frame += int(seg_entry["actual_frames"])

    def mark_last_final(self) -> None:
        """Mark the most recent committed segment as final and persist ``manifest.json``."""
        if self.done_segments and not self.done_segments[-1].get("is_final"):
            self.done_segments[-1]["is_final"] = True
            self._manifest["segments"] = list(self.done_segments)
            _atomic_write_json(self.manifest_path, self._manifest)

    def write_concat_file(self) -> Path:
        """Write FFmpeg ``concat.txt`` with exact rational durations for all committed segments."""
        lines = ["ffconcat version 1.0"]
        for seg_entry in self.done_segments:
            seg_path = self._validate_segment_filename(seg_entry.get("file"))
            rel_name = seg_path.name.replace("'", "'\\''")
            dur_frac = Fraction(
                int(seg_entry["actual_frames"]) * self.fps_frac.denominator,
                self.fps_frac.numerator,
            )
            lines.append(f"file '{rel_name}'")
            lines.append(f"duration {float(dur_frac):.9f}")
        self.concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.concat_path

    def cleanup_all(self) -> None:
        """Remove validated committed segment files, manifest, concat list, and empty work dir."""
        for seg_entry in self.done_segments:
            try:
                seg_path = self._validate_segment_filename(seg_entry.get("file"))
            except ManifestMismatchError:
                logger.warning(
                    "Skipping cleanup of unvalidated manifest entry: %r", seg_entry.get("file")
                )
                continue
            try:
                if seg_path.is_file():
                    seg_path.unlink()
            except OSError:
                pass
        for aux in (self.concat_path, self.manifest_path):
            try:
                if aux.is_file():
                    aux.unlink()
            except OSError:
                pass
        try:
            self.work_dir.rmdir()
        except OSError:
            pass


@dataclass
class _ActiveSegment:
    """In-flight FFmpeg segment encoder process and asynchronous pipe writer."""

    index: int
    start_frame: int
    start_wall: float
    tmp_path: Path
    final_path: Path
    proc: Any
    writer: _AsyncSegmentWriter | None
    stderr_lines: deque[str]
    err_thread: threading.Thread | None
    frames: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _aborted: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def is_aborted(self) -> bool:
        """Return True if this segment has been aborted."""
        return self._aborted.is_set()

    def abort(self, remove_tmp: bool = True) -> None:
        """Thread-safely terminate encoder process, drain stderr, and optionally remove temp."""
        self._aborted.set()
        with self._lock:
            writer = self.writer
            self.writer = None
            proc = self.proc
            self.proc = None
            err_thread = self.err_thread
            self.err_thread = None

        if writer is not None:
            writer.abort()
        if proc is not None:
            _stop_processes((proc,), timeout=3.0)
            for stream in (proc.stdin, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        if err_thread is not None:
            err_thread.join(timeout=1.0)
        if remove_tmp:
            with self._lock:
                try:
                    if self.tmp_path.is_file():
                        self.tmp_path.unlink()
                except OSError:
                    pass


class _SegmentEncoderSession:
    """Manages segment encoder opening, writing, verification, and optional async SW sealing."""

    def __init__(
        self,
        *,
        ffmpeg_str: str,
        probe_bin: str,
        work_dir: Path,
        info: VideoInfo,
        manifest_store: _ManifestStore,
        pipe_pix_fmt: str,
        out_w: int,
        out_h: int,
        out_frame_bytes: int,
        target_fps_str: str,
        out_vcodec: str,
        out_pix_fmt: str,
        encode: VideoEncodeConfig,
        norm_hdr_mode: str,
        max_gop_frames: int,
        preserve_sar: bool,
        segment_container: str,
        mp4_timescale: int | None,
        popen_kw: dict[str, Any],
        on_segment_committed: Callable[[VideoSegmentInfo], Any] | None,
        emit_status: Callable[[str, bool], bool],
    ) -> None:
        self._ffmpeg_str = ffmpeg_str
        self._probe_bin = probe_bin
        self._work_dir = work_dir
        self._info = info
        self._manifest = manifest_store
        self._pipe_pix_fmt = pipe_pix_fmt
        self._out_w = out_w
        self._out_h = out_h
        self._writer_queue_size = _compute_pipeline_queue_size(out_frame_bytes)
        self._target_fps_str = target_fps_str
        self._out_vcodec = out_vcodec
        self._out_pix_fmt = out_pix_fmt
        self._encode = encode
        self._norm_hdr_mode = norm_hdr_mode
        self._max_gop_frames = max_gop_frames
        self._preserve_sar = preserve_sar
        self._segment_container = segment_container
        self._mp4_timescale = mp4_timescale
        self._popen_kw = popen_kw
        self._on_segment_committed = on_segment_committed
        self._emit_status = emit_status

        self._active: _ActiveSegment | None = None
        self._next_open_index = manifest_store.next_seg_index
        self.current_seg_index = self._next_open_index
        self.total_write_ms = 0.0
        self.total_commit_ms = 0.0

        # Background sealing overlaps SW encoder flush + ffprobe with GPU inference (max 1 slot).
        self._allow_async_seal = not _is_hw_encoder(out_vcodec)
        self._seal_executor: ThreadPoolExecutor | None = None
        self._bg_seg: _ActiveSegment | None = None
        self._bg_future: (
            Future[tuple[dict[str, Any], VideoSegmentInfo, float, float] | None] | None
        ) = None

    @property
    def active_frames(self) -> int:
        """Number of frames written into the currently open segment."""
        return self._active.frames if self._active is not None else 0

    @property
    def active_start_wall(self) -> float:
        """Monotonic start timestamp of the currently open segment."""
        return self._active.start_wall if self._active is not None else time.monotonic()

    def _open_segment(self, start_frame: int) -> _ActiveSegment:
        seg_idx = self._next_open_index
        self._next_open_index += 1
        self.current_seg_index = seg_idx
        ext = self._segment_container
        final_path = self._work_dir / f"seg_{seg_idx:04d}.{ext}"
        tmp_path = self._work_dir / f"seg_{seg_idx:04d}.tmp.{ext}"
        enc_cmd = _build_segment_encoder_cmd(
            self._ffmpeg_str,
            str(tmp_path),
            self._info,
            pipe_pix_fmt=self._pipe_pix_fmt,
            out_w=self._out_w,
            out_h=self._out_h,
            fps_str=self._target_fps_str,
            out_vcodec=self._out_vcodec,
            out_pix_fmt=self._out_pix_fmt,
            crf=self._encode.crf,
            preset=self._encode.preset,
            hdr_mode=self._norm_hdr_mode,
            closed_gop_frames=self._max_gop_frames,
            preserve_sar=self._preserve_sar,
            extra_output_args=self._encode.extra_output_args,
            segment_container=self._segment_container,
            video_track_timescale=self._mp4_timescale,
        )
        stderr_lines: deque[str] = deque(maxlen=200)
        proc = subprocess.Popen(
            enc_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
            **self._popen_kw,
        )
        err_thread = threading.Thread(
            target=_drain_stderr, args=(proc.stderr, stderr_lines), daemon=True
        )
        err_thread.start()
        assert proc.stdin is not None
        writer = _AsyncSegmentWriter(proc.stdin, maxsize=self._writer_queue_size)
        seg = _ActiveSegment(
            index=seg_idx,
            start_frame=start_frame,
            start_wall=time.monotonic(),
            tmp_path=tmp_path,
            final_path=final_path,
            proc=proc,
            writer=writer,
            stderr_lines=stderr_lines,
            err_thread=err_thread,
        )
        self._active = seg
        return seg

    def enqueue_frame(
        self,
        data: bytes,
        *,
        frame_index: int,
        should_abort: Callable[[], bool] | None = None,
    ) -> None:
        """Open a segment encoder if needed and enqueue one frame, enriching pipe errors."""
        seg = self._active or self._open_segment(frame_index)
        assert seg.writer is not None
        try:
            seg.writer.enqueue(data, should_abort=should_abort)
        except _PipelineAbortError:
            raise
        except Exception as exc:
            if seg.err_thread is not None:
                seg.err_thread.join(timeout=0.5)
            stderr_tail = " | ".join(list(seg.stderr_lines)[-10:]).strip()
            if stderr_tail:
                raise RuntimeError(f"{exc}: {stderr_tail}") from exc
            raise
        seg.frames += 1

    def _seal_segment_io(
        self,
        seg: _ActiveSegment,
        *,
        is_final: bool,
        seal_timeout: float | None,
        should_abort: Callable[[], bool] | None = None,
        raise_on_timeout: bool = True,
    ) -> tuple[dict[str, Any], VideoSegmentInfo, float, float] | None:
        effective_timeout = (
            _SEGMENT_SEAL_DEFAULT_TIMEOUT_S if seal_timeout is None else float(seal_timeout)
        )
        deadline = time.monotonic() + effective_timeout

        def _user_cancelled() -> bool:
            return should_abort is not None and should_abort()

        def _is_aborted() -> bool:
            return seg.is_aborted or _user_cancelled()

        def _handle_abort() -> None:
            user_aborted = _user_cancelled()
            seg.abort(remove_tmp=True)
            if user_aborted:
                raise _PipelineAbortError()

        def _handle_timeout(phase: str) -> None:
            seg.abort(remove_tmp=True)
            if raise_on_timeout:
                raise TimeoutError(
                    f"Segment {seg.index} sealing timed out during {phase} "
                    f"after {effective_timeout:.1f}s"
                )

        if _user_cancelled():
            _handle_abort()

        with seg._lock:
            proc = seg.proc
            writer = seg.writer
            seg.writer = None

        if proc is None or seg.frames <= 0 or _is_aborted():
            _handle_abort()
            return None

        t_c0 = time.monotonic()
        write_ms = 0.0
        if writer is not None:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                flushed = writer.finish(timeout=remaining, should_abort=_is_aborted)
            except _PipelineAbortError:
                _handle_abort()
                return None
            write_ms = writer.write_ms
            if not flushed:
                if _user_cancelled():
                    _handle_abort()
                _handle_timeout("pipe flush")
                return None
        else:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass

        enc_rc: int | None = None
        while True:
            if _is_aborted():
                _handle_abort()
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _handle_timeout("encoder exit")
                return None
            try:
                enc_rc = proc.wait(timeout=min(0.1, remaining))
                break
            except subprocess.TimeoutExpired:
                continue

        with seg._lock:
            err_thread = seg.err_thread
            seg.err_thread = None
            seg.proc = None

        if err_thread is not None:
            err_thread.join(timeout=2.0)
        for stream in (proc.stdin, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

        if _is_aborted():
            _handle_abort()
            return None

        if enc_rc != 0:
            seg.abort(remove_tmp=True)
            raise RuntimeError(
                f"FFmpeg segment encoder failed (exit {enc_rc}): {' | '.join(seg.stderr_lines)}"
            )

        try:
            actual_frames = _probe_segment_frame_count(
                self._probe_bin, str(seg.tmp_path), should_abort=_is_aborted
            )
        except BaseException:
            seg.abort(remove_tmp=True)
            raise
        if actual_frames != seg.frames:
            seg.abort(remove_tmp=True)
            raise RuntimeError(
                f"Segment frame count mismatch for {seg.final_path.name}: "
                f"expected {seg.frames}, probed {actual_frames}"
            )

        try:
            seg_sha256 = _compute_file_sha256(seg.tmp_path, should_abort=_is_aborted)
        except BaseException:
            seg.abort(remove_tmp=True)
            raise

        if _is_aborted():
            _handle_abort()
            return None

        with seg._lock:
            if seg.is_aborted:
                try:
                    if seg.tmp_path.is_file():
                        seg.tmp_path.unlink()
                except OSError:
                    pass
                return None
            os.replace(seg.tmp_path, seg.final_path)

        seg_bytes = seg.final_path.stat().st_size if seg.final_path.is_file() else 0
        seg_elapsed = max(0.0, time.monotonic() - seg.start_wall)
        commit_ms = (time.monotonic() - t_c0) * 1000.0

        seg_record = {
            "index": seg.index,
            "start_frame": seg.start_frame,
            "actual_frames": actual_frames,
            "file": seg.final_path.name,
            "bytes": int(seg_bytes),
            "sha256": seg_sha256,
            "is_final": bool(is_final),
            "status": "done",
        }
        seg_info = VideoSegmentInfo(
            index=seg.index,
            startFrame=seg.start_frame,
            actualFrames=actual_frames,
            filePath=str(seg.final_path),
            bytes=int(seg_bytes),
            isFinal=bool(is_final),
            elapsed=seg_elapsed,
        )
        return seg_record, seg_info, write_ms, commit_ms

    def _finalize_commit(
        self,
        seal_result: tuple[dict[str, Any], VideoSegmentInfo, float, float] | None,
    ) -> bool:
        if seal_result is None:
            return False
        seg_record, seg_info, write_ms, commit_ms = seal_result
        self.total_write_ms += write_ms
        self.total_commit_ms += commit_ms
        self._manifest.commit_segment(seg_record)
        if self._on_segment_committed is not None:
            self._on_segment_committed(seg_info)
        return True

    def poll_background_seal(self) -> None:
        """Commit a finished background seal on the main thread, raising if sealing failed."""
        if self._bg_future is None or not self._bg_future.done():
            return
        fut = self._bg_future
        self._bg_future = None
        self._bg_seg = None
        if not self._finalize_commit(fut.result()):
            raise RuntimeError("Background segment sealing failed without committing segment")

    def wait_background_seal(
        self,
        timeout: float | None = None,
        *,
        should_abort: Callable[[], bool] | None = None,
    ) -> bool:
        """Wait for any in-flight background seal with cancel/timeout support and safe ownership."""
        if self._bg_future is None:
            return True
        fut = self._bg_future
        seg = self._bg_seg
        self._bg_future = None
        self._bg_seg = None
        deadline = (time.monotonic() + timeout) if timeout is not None else None

        while not fut.done():
            if should_abort is not None and should_abort():
                if seg is not None:
                    seg.abort(remove_tmp=True)
                try:
                    fut.result(timeout=5.0)
                except Exception:
                    pass
                raise _PipelineAbortError()
            if deadline is not None and time.monotonic() >= deadline:
                if seg is not None:
                    seg.abort(remove_tmp=True)
                try:
                    fut.result(timeout=5.0)
                except Exception:
                    pass
                return False
            time.sleep(0.02)

        return self._finalize_commit(fut.result())

    def rotate_segment(
        self,
        *,
        should_abort: Callable[[], bool] | None = None,
    ) -> bool:
        """Seal the full mid-stream segment (async for SW encoders, sync for HW encoders)."""
        if not self._allow_async_seal:
            if not self.seal_current(
                is_final=False,
                should_abort=should_abort,
                raise_on_timeout=True,
            ):
                raise RuntimeError("Synchronous segment rotation failed to commit segment")
            return True

        if not self.wait_background_seal(should_abort=should_abort):
            raise RuntimeError("Background segment sealing timed out")
        seg = self._active
        self._active = None
        if seg is None or seg.frames <= 0:
            if seg is not None:
                seg.abort(remove_tmp=True)
            return False

        if self._seal_executor is None:
            self._seal_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sr-seal")
        self._bg_seg = seg
        self._bg_future = self._seal_executor.submit(
            self._seal_segment_io,
            seg,
            is_final=False,
            seal_timeout=_SEGMENT_SEAL_DEFAULT_TIMEOUT_S,
            should_abort=None,
            raise_on_timeout=True,
        )
        return True

    def seal_current(
        self,
        *,
        is_final: bool,
        seal_timeout: float | None = None,
        should_abort: Callable[[], bool] | None = None,
        raise_on_timeout: bool = False,
    ) -> bool:
        """Drain background seal first, then synchronously seal and commit the active segment."""
        if not self.wait_background_seal(timeout=seal_timeout, should_abort=should_abort):
            self.abort_current(remove_tmp=True)
            if raise_on_timeout:
                raise TimeoutError("Background segment sealing timed out before sealing current")
            return False
        seg = self._active
        self._active = None
        if seg is None or seg.frames <= 0:
            if seg is not None:
                seg.abort(remove_tmp=True)
            return False
        if not self._emit_status("committing_segment", False):
            seg.abort(remove_tmp=True)
            raise _PipelineAbortError()
        if should_abort is not None and should_abort():
            seg.abort(remove_tmp=True)
            raise _PipelineAbortError()
        return self._finalize_commit(
            self._seal_segment_io(
                seg,
                is_final=is_final,
                seal_timeout=seal_timeout,
                should_abort=should_abort,
                raise_on_timeout=raise_on_timeout,
            )
        )

    def abort_current(self, remove_tmp: bool = True) -> None:
        """Abort only the currently active segment encoder."""
        seg = self._active
        self._active = None
        if seg is not None:
            seg.abort(remove_tmp=remove_tmp)

    def abort_all(self) -> None:
        """Abort active and background encoders, waiting for worker exit before returning."""
        self.abort_current(remove_tmp=True)
        if self._bg_future is not None:
            if self._bg_future.done():
                try:
                    self.poll_background_seal()
                except Exception:
                    self._bg_future = None
                    self._bg_seg = None
            else:
                seg = self._bg_seg
                fut = self._bg_future
                self._bg_seg = None
                self._bg_future = None
                if seg is not None:
                    seg.abort(remove_tmp=True)
                try:
                    fut.result(timeout=5.0)
                except Exception:
                    pass
        if self._seal_executor is not None:
            self._seal_executor.shutdown(wait=True)
            self._seal_executor = None


def _make_upscale_result(
    output_str: str,
    *,
    frames: int = 0,
    total_frames: int = 0,
    in_w: int = 0,
    in_h: int = 0,
    out_w: int = 0,
    out_h: int = 0,
    in_bit_depth: int = 0,
    proc_bit_depth: int = 0,
    out_pix_fmt: str = "",
    vcodec: str = "",
    fps: float = 0.0,
    tick: float = 0.0,
    proc_tick: float = 0.0,
    avg_fps: float = 0.0,
    cancelled: bool = False,
    paused: bool = False,
) -> VideoUpscaleResult:
    return VideoUpscaleResult(
        outputPath=output_str,
        frames=frames,
        totalFrames=total_frames,
        inWidth=in_w,
        inHeight=in_h,
        outWidth=out_w,
        outHeight=out_h,
        inBitDepth=in_bit_depth,
        procBitDepth=proc_bit_depth,
        outPixFmt=out_pix_fmt,
        vcodec=vcodec,
        fps=fps,
        tick=tick,
        pausedTime=0.0,
        procTick=proc_tick,
        avgFps=avg_fps,
        cancelled=cancelled,
        paused=paused,
    )


@dataclass(frozen=True)
class _ResolvedRunPlan:
    """Resolved geometry, codec, timing, and hashing parameters for a segmented video run."""

    in_w: int
    in_h: int
    out_w: int
    out_h: int
    proc_bit_depth: int
    out_vcodec: str
    out_pix_fmt: str
    pipe_pix_fmt: str
    bytes_per_sample: int
    in_frame_bytes: int
    out_frame_bytes: int
    fps_frac: Fraction
    start_time_frac: Fraction
    format_start_time_frac: Fraction
    mux_start_time_frac: Fraction
    total_frames: int
    seg_frames_k: int
    max_gop_frames: int
    seg_container: str
    mp4_timescale: int | None
    preserve_sar: bool
    source_fingerprint: dict[str, Any]
    params_hash: str
    legacy_params_hash: str | None
    fps_mode_args: tuple[str, str]


def _resolve_run_plan(
    *,
    ffmpeg_str: str,
    input_p: Path,
    output_str: str,
    info: VideoInfo,
    model_index: int,
    encode: VideoEncodeConfig,
    segment: SegmentConfig,
    norm_hdr_mode: str,
    has_zscale: bool | None,
    sr_module: Any,
) -> _ResolvedRunPlan:
    """Validate gates and compute deterministic geometry, encoding, and resume-hash parameters."""
    if info["isVfr"] and not segment.allow_vfr_to_cfr:
        raise VfrConfirmationRequiredError(
            "Variable frame rate (VFR) video detected. "
            "Confirm CFR conversion with allow_vfr_to_cfr=True."
        )
    if info.get("vfrScanIncomplete") and not segment.allow_vfr_to_cfr:
        raise VfrConfirmationRequiredError(
            "Full-track VFR scan did not complete (timeout or ffprobe error), so variable frame "
            "rate cannot be ruled out. Retry probing or confirm CFR conversion with "
            "allow_vfr_to_cfr=True."
        )

    _resolve_subtitle_args(output_str, info, encode.copy_subtitles, encode.subtitle_policy)

    if norm_hdr_mode == "sdr" and info["isHdr"]:
        if has_zscale is False:
            raise RuntimeError(
                "FFmpeg build does not include the 'zscale' filter required for HDR-to-SDR"
            )
        if has_zscale is None:
            _check_zscale_filter(ffmpeg_str)

    fps_mode_args = _resolve_passthrough_fps_args(ffmpeg_str)

    in_w = info["width"]
    in_h = info["height"]
    if in_w <= 0 or in_h <= 0:
        raise RuntimeError(f"Invalid probed video dimensions: {in_w}x{in_h}")

    explicit_dims = encode.width > 0 and encode.height > 0
    if explicit_dims:
        out_w, out_h = int(encode.width), int(encode.height)
    else:
        effective_scale = (
            float(encode.scale)
            if encode.scale and encode.scale > 0
            else _resolve_model_native_scale(sr_module, int(model_index))
        )
        out_w = int(math.ceil(in_w * effective_scale))
        out_h = int(math.ceil(in_h * effective_scale))

    proc_bit_depth = _resolve_proc_bit_depth(encode.bit_depth, info["bitDepth"], norm_hdr_mode)
    out_vcodec = encode.vcodec or _default_vcodec_for_output(output_str, proc_bit_depth)
    if out_vcodec.lower() in _H264_HW_ENCODERS:
        if encode.pix_fmt and encode.pix_fmt.lower() in _TEN_BIT_PIX_FMTS:
            raise ValueError(
                f"Hardware H.264 encoder {out_vcodec!r} does not support 10-bit pixel format "
                f"{encode.pix_fmt!r}"
            )
        if proc_bit_depth == 16:
            logger.warning(
                "Hardware H.264 encoder %s does not support 10-bit output; capping to 8-bit",
                out_vcodec,
            )
            if encode.bit_depth == "auto":
                proc_bit_depth = 8

    out_pix_fmt = encode.pix_fmt or _default_out_pix_fmt(out_vcodec, proc_bit_depth)
    if encode.even_dimensions and any(
        tag in out_pix_fmt.lower() for tag in ("420", "nv12", "p010", "p012", "p016")
    ):
        out_w = _ensure_even(out_w)
        out_h = _ensure_even(out_h)

    pipe_pix_fmt = "rgb48le" if proc_bit_depth == 16 else "rgb24"
    bytes_per_sample = 2 if proc_bit_depth == 16 else 1
    in_frame_bytes = in_w * in_h * 3 * bytes_per_sample
    out_frame_bytes = out_w * out_h * 3 * bytes_per_sample

    fps_frac = _normalize_target_fps(info)
    start_time_frac = Fraction(info["startTimeStr"])
    format_start_time_frac = Fraction(info.get("formatStartTimeStr") or info["startTimeStr"])
    mux_start_time_frac = Fraction(info.get("muxStartTimeStr") or info["startTimeStr"])
    target_fps = float(fps_frac)
    stream_dur = float(info.get("streamDuration") or 0.0)
    if info["isVfr"] and (stream_dur > 0 or info["duration"] > 0):
        total_frames = max(1, int(round((stream_dur or info["duration"]) * target_fps)))
    else:
        total_frames = info["totalFrames"]
        if total_frames <= 0 and (stream_dur > 0 or info["duration"] > 0):
            total_frames = int(round((stream_dur or info["duration"]) * target_fps))

    seg_frames_k = min(
        max(1, int(round(float(segment.segment_seconds) * target_fps))),
        max(1, int(segment.max_segment_frames)),
    )
    max_gop_frames = max(24, min(250, int(round(target_fps * 5.0))))
    seg_container = _choose_segment_container(output_str, out_vcodec)
    mp4_timescale = _compute_mp4_timescale(fps_frac) if seg_container == "mp4" else None

    source_fp = _compute_source_fingerprint(input_p)
    model_id_str = (
        segment.model_identity
        if segment.model_identity is not None
        else f"index:{int(model_index)}"
    )
    crf_norm = None if encode.crf is _UNSET else encode.crf
    preset_norm = None if encode.preset is _UNSET else encode.preset
    preserve_sar = not explicit_dims
    stream_idx = int(info.get("videoStreamIndex", 0) or 0)
    video_stream_count = int(info.get("videoStreamCount", 1) or 1)
    base_hash_payload: dict[str, Any] = {
        "model_identity": model_id_str,
        "in_w": in_w,
        "in_h": in_h,
        "out_w": out_w,
        "out_h": out_h,
        "fps_num": fps_frac.numerator,
        "fps_den": fps_frac.denominator,
        "bit_depth": proc_bit_depth,
        "vcodec": out_vcodec,
        "crf": crf_norm,
        "preset": preset_norm,
        "pix_fmt": out_pix_fmt,
        "hdr_mode": norm_hdr_mode,
        "preserve_sar": preserve_sar,
        "segment_container": seg_container,
        "extra_input_args": list(encode.extra_input_args) if encode.extra_input_args else [],
        "extra_output_args": list(encode.extra_output_args) if encode.extra_output_args else [],
    }
    params_hash = _compute_params_hash({**base_hash_payload, "video_stream_index": stream_idx})
    legacy_params_hash = (
        _compute_params_hash(base_hash_payload)
        if (stream_idx == 0 and video_stream_count == 1)
        else None
    )

    return _ResolvedRunPlan(
        in_w=in_w,
        in_h=in_h,
        out_w=out_w,
        out_h=out_h,
        proc_bit_depth=proc_bit_depth,
        out_vcodec=out_vcodec,
        out_pix_fmt=out_pix_fmt,
        pipe_pix_fmt=pipe_pix_fmt,
        bytes_per_sample=bytes_per_sample,
        in_frame_bytes=in_frame_bytes,
        out_frame_bytes=out_frame_bytes,
        fps_frac=fps_frac,
        start_time_frac=start_time_frac,
        format_start_time_frac=format_start_time_frac,
        mux_start_time_frac=mux_start_time_frac,
        total_frames=total_frames,
        seg_frames_k=seg_frames_k,
        max_gop_frames=max_gop_frames,
        seg_container=seg_container,
        mp4_timescale=mp4_timescale,
        preserve_sar=preserve_sar,
        source_fingerprint=source_fp,
        params_hash=params_hash,
        legacy_params_hash=legacy_params_hash,
        fps_mode_args=fps_mode_args,
    )


def _check_early_eof_error(
    *,
    info: VideoInfo,
    frames_done: int,
    resume_frame: int,
    total_frames: int,
    target_fps: float,
    dec_stderr: deque[str],
    probe_bin: str,
    input_str: str,
    should_abort: Callable[[], bool] | None = None,
) -> tuple[str | None, int | None]:
    """Return ``(error_msg, verified_total_frames)`` when checking EOF completeness (exit 0)."""
    stream_nb = int(info.get("streamNbFrames") or 0)
    stream_dur = float(info.get("streamDuration") or 0.0)
    has_stream_meta = ("streamNbFrames" in info) or ("streamDuration" in info)

    authoritative = False
    is_exact_nb = False
    expected = 0
    if not info.get("isVfr") and stream_nb > 0:
        expected = stream_nb
        authoritative = True
        is_exact_nb = True
    elif stream_dur > 0.0 and target_fps > 0.0:
        expected = max(1, int(round(stream_dur * target_fps)))
        authoritative = True
    elif not has_stream_meta and total_frames > 0:
        # Caller provided legacy VideoInfo without split stream/format fields.
        expected = total_frames
        authoritative = False
    elif info.get("duration", 0.0) > 0.0 and target_fps > 0.0:
        expected = max(1, int(round(float(info["duration"]) * target_fps)))
        authoritative = False

    stderr_text = " | ".join(dec_stderr).strip()

    # Decoder runs with '-v error': any emitted error line indicates demux/decode corruption
    # (including truncated MKVs exiting 0 or mid-stream corrupted frames hidden by fps duplication).
    if stderr_text:
        return (
            f"Decoder reported errors before EOF at frame {frames_done}/{expected or frames_done} "
            f"({stderr_text}); keeping work directory intact",
            None,
        )

    if expected <= 0:
        return None, None

    if is_exact_nb:
        early_tol = 0 if expected < 20 else min(5, max(1, int(expected * 0.01)))
    elif expected < 100:
        early_tol = max(1, int(expected * 0.02))
    else:
        early_tol = max(2, int(expected * 0.01))

    if frames_done >= expected - early_tol:
        return None, None

    if authoritative:
        if resume_frame > 0 and frames_done == resume_frame:
            return (
                f"Decoder reached unexpected early EOF during resume at frame "
                f"{frames_done}/{expected}; keeping work directory intact",
                None,
            )
        return (
            f"Decoder reached unexpected early EOF at frame {frames_done}/{expected} "
            "(source video may be truncated or corrupted); keeping work directory intact",
            None,
        )

    # Container-only duration may reflect a longer audio track: verify actual video packets first
    # (even when resume decoded 0 new frames because the video stream already ended!).
    stream_idx = info.get("videoStreamIndex")
    stream_spec = str(int(stream_idx)) if stream_idx is not None else "v:0"
    span_info = _probe_video_stream_packet_span(
        probe_bin, input_str, stream_spec=stream_spec, should_abort=should_abort
    )
    if span_info is not None:
        pkt_count, pkt_span_s = span_info
        est_from_span = (
            max(pkt_count, int(round(pkt_span_s * target_fps)))
            if info.get("isVfr") and pkt_span_s > 0.0
            else pkt_count
        )
        span_tol = 0 if est_from_span < 20 else min(5, max(1, int(est_from_span * 0.01)))
        if frames_done >= est_from_span - span_tol:
            logger.info(
                "Video stream ended earlier than container duration (%d frames vs container %d); "
                "verified against %d actual video packets",
                frames_done,
                expected,
                pkt_count,
            )
            return None, frames_done
        return (
            f"Decoder reached unexpected early EOF at frame {frames_done}/{est_from_span} "
            f"(probed {pkt_count} video packets); keeping work directory intact",
            None,
        )

    if resume_frame > 0 and frames_done == resume_frame:
        return (
            f"Decoder reached unexpected early EOF during resume at frame "
            f"{frames_done}/{expected}; keeping work directory intact",
            None,
        )
    return (
        f"Could not verify early EOF at frame {frames_done}/{expected} (video stream packet "
        "verification failed or timed out); keeping work directory intact",
        None,
    )


def _run_final_mux(
    *,
    ffmpeg_str: str,
    probe_bin: str,
    input_str: str,
    output_p: Path,
    manifest_store: _ManifestStore,
    info: VideoInfo,
    encode: VideoEncodeConfig,
    out_vcodec: str,
    mp4_timescale: int | None,
    format_start_time_frac: Fraction,
    start_time_frac: Fraction,
    controller: VideoTaskController | None,
    emit_status: Callable[[str, bool], bool],
    source_fingerprint: dict[str, Any] | None = None,
    allow_overwrite: bool = False,
) -> tuple[bool, bool]:
    """Run final concat/mux with owned exclusive temp file, source re-check, and safe publish.

    Returns:
        ``(cancelled, paused)`` tuple; ``(False, False)`` means output was committed cleanly.
    """

    def _control_state() -> tuple[bool, bool]:
        if controller is None:
            return False, False
        if controller.is_cancelled:
            return True, False
        if controller.is_graceful_stop:
            return False, True
        return False, False

    def _abort_check() -> bool:
        return controller is not None and (controller.is_cancelled or controller.is_graceful_stop)

    c_flag, p_flag = _control_state()
    if c_flag or p_flag:
        return c_flag, p_flag

    if not emit_status("concatenating", False):
        return True, False

    c_flag, p_flag = _control_state()
    if c_flag or p_flag:
        return c_flag, p_flag

    if not allow_overwrite and output_p.exists():
        raise OutputPathExistsError(
            errno.EEXIST,
            f"Output path already exists and overwrite is not authorized: {output_p}",
            str(output_p),
        )

    try:
        manifest_store.verify_segments_integrity(
            ffmpeg_bin=ffmpeg_str,
            should_abort=_abort_check if controller is not None else None,
        )
    except _PipelineAbortError:
        c_flag, p_flag = _control_state()
        return (c_flag or not p_flag), p_flag

    input_p = Path(input_str)
    src_fh: BinaryIO | None = None
    src_file_id: tuple[int, int] | None = None
    if source_fingerprint is not None:
        try:
            src_fh = input_p.open("rb")
            pre_fp, src_file_id = _fingerprint_from_file_obj(src_fh)
        except OSError as exc:
            if src_fh is not None:
                try:
                    src_fh.close()
                except OSError:
                    pass
            raise ManifestMismatchError(
                f"Source video file is missing or unreadable before final mux: {exc}"
            ) from exc
        if pre_fp != source_fingerprint:
            src_fh.close()
            raise ManifestMismatchError(
                "Source video file changed before final mux; keeping segments intact so you can "
                "restore the original source file and resume"
            )

    tmp_output_p: Path | None = None

    def _unlink_tmp() -> None:
        if tmp_output_p is not None:
            try:
                if tmp_output_p.is_file():
                    tmp_output_p.unlink()
            except OSError:
                pass
        manifest_store.clear_pending_mux_tmp()

    try:
        concat_path = manifest_store.write_concat_file()
        # Input 0 is zeroed at video start_time; input 1 is zeroed by FFmpeg at format start_time.
        input_offset_s = float(format_start_time_frac - start_time_frac)

        tmp_output_p = _create_exclusive_mux_tmp(output_p)
        manifest_store.record_pending_mux_tmp(tmp_output_p)

        mux_cmd = _build_mux_cmd(
            ffmpeg_str,
            str(concat_path),
            input_str,
            str(tmp_output_p),
            info,
            copy_audio=encode.copy_audio,
            audio_codec=encode.audio_codec,
            copy_subtitles=encode.copy_subtitles,
            subtitle_policy=encode.subtitle_policy,
            out_vcodec=out_vcodec,
            input_offset_s=input_offset_s,
            video_track_timescale=mp4_timescale,
        )
        mux_stderr: deque[str] = deque(maxlen=200)
        mux_proc = subprocess.Popen(
            mux_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            **_subprocess_kwargs(long_running=True),
        )
        mux_err_thread = threading.Thread(
            target=_drain_stderr, args=(mux_proc.stderr, mux_stderr), daemon=True
        )
        mux_err_thread.start()

        mux_cancelled = False
        mux_paused = False
        mux_rc: int | None = None
        try:
            while True:
                mux_cancelled, mux_paused = _control_state()
                if mux_cancelled or mux_paused:
                    break
                try:
                    mux_rc = mux_proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if mux_cancelled or mux_paused or mux_rc is None:
                _stop_processes((mux_proc,), timeout=5.0)
            mux_err_thread.join(timeout=2.0)
            if mux_proc.stderr is not None:
                try:
                    mux_proc.stderr.close()
                except Exception:
                    pass

        if mux_cancelled or mux_paused:
            _unlink_tmp()
            return mux_cancelled, mux_paused

        if mux_rc != 0:
            err = " | ".join(mux_stderr)
            _unlink_tmp()
            raise RuntimeError(f"FFmpeg final concat/mux failed (exit {mux_rc}): {err}")

        c_flag, p_flag = _control_state()
        if c_flag or p_flag:
            _unlink_tmp()
            return c_flag, p_flag

        try:
            _verify_muxed_output(
                probe_bin,
                str(tmp_output_p),
                expected_frames=manifest_store.committed_frames,
                should_abort=_abort_check if controller is not None else None,
            )
        except _PipelineAbortError:
            _unlink_tmp()
            c_flag, p_flag = _control_state()
            return (c_flag or not p_flag), p_flag
        except Exception:
            _unlink_tmp()
            raise

        # Re-verify source file identity right before publishing to close any TOCTOU window.
        if source_fingerprint is not None:
            try:
                with input_p.open("rb") as verify_fh:
                    post_fp, post_id = _fingerprint_from_file_obj(verify_fh)
            except OSError as exc:
                _unlink_tmp()
                raise ManifestMismatchError(
                    f"Source video file became unavailable during final mux: {exc}"
                ) from exc
            if post_fp != source_fingerprint or (
                src_file_id is not None and post_id != src_file_id
            ):
                _unlink_tmp()
                raise ManifestMismatchError(
                    "Source video file changed during final mux; keeping segments intact so you "
                    "can restore the original source file and resume"
                )

        # Final control gate right before atomic commit: never publish after cancel/pause.
        c_flag, p_flag = _control_state()
        if c_flag or p_flag:
            _unlink_tmp()
            return c_flag, p_flag

        if allow_overwrite:
            os.replace(tmp_output_p, output_p)
        else:
            try:
                _atomic_publish_no_overwrite(tmp_output_p, output_p)
            except FileExistsError as exc:
                _unlink_tmp()
                raise OutputPathExistsError(
                    errno.EEXIST,
                    f"Output path already exists and overwrite is not authorized: {output_p}",
                    str(output_p),
                ) from exc
        manifest_store.cleanup_all()
        return False, False
    except BaseException:
        if tmp_output_p is not None and tmp_output_p.is_file():
            _unlink_tmp()
        raise
    finally:
        if src_fh is not None:
            try:
                src_fh.close()
            except OSError:
                pass


def upscale_video_segmented(
    ffmpeg_path: str | Path,
    input_path: str | Path,
    output_path: str | Path,
    work_dir: str | Path,
    model_index: int | None = None,
    *,
    encode: VideoEncodeConfig = VideoEncodeConfig(),
    segment: SegmentConfig = SegmentConfig(),
    ffprobe_path: str | Path | None = None,
    preprobed_info: VideoInfo | None = None,
    has_zscale: bool | None = None,
    progress_callback: Callable[[int, int, float], Any] | None = None,
    status_callback: Callable[[VideoProgress], Any] | None = None,
    on_segment_committed: Callable[[VideoSegmentInfo], Any] | None = None,
    controller: VideoTaskController | None = None,
    callback_interval: float = 0.15,
    sr_module: Any = None,
) -> VideoUpscaleResult:
    """Stateless segmented video super-resolution with exact rational resume and async piping."""
    if sr_module is None:
        from sr_vulkan import sr_vulkan as sr_module

    if model_index is None:
        model_index = int(getattr(sr_module, "MODEL_REALESRGAN_ANIMAVIDEOV3_UP2X"))

    norm_hdr_mode = _normalize_hdr_mode(encode.hdr_mode)
    if encode.audio_codec not in _VALID_AUDIO_CODECS:
        raise ValueError(
            f"Unsupported audio_codec: {encode.audio_codec!r}; "
            "expected 'copy', 'aac', 'libopus', or 'libvorbis'"
        )

    ffmpeg_str = str(ffmpeg_path)
    input_p = Path(input_path)
    input_str = str(input_p)
    output_p = Path(output_path)
    output_str = str(output_p)
    work_p = Path(work_dir)
    min_cb_interval = max(0.0, float(callback_interval))

    frames_done = 0
    session_start_frame = 0
    proc_tick = 0.0
    total_frames = 0
    current_seg_index = 0
    total_segments_est = 0
    recent_samples: deque[tuple[float, int]] = deque(maxlen=30)
    start_time = time.monotonic()
    last_cb_time = -1e9

    def _build_progress(stage: str, paused: bool = False) -> VideoProgress:
        active_elapsed = max(time.monotonic() - start_time, 0.0)
        session_frames = max(0, frames_done - session_start_frame)
        avg_fps_val = (session_frames / active_elapsed) if active_elapsed > 1e-6 else 0.0
        if len(recent_samples) >= 2:
            dt = recent_samples[-1][0] - recent_samples[0][0]
            df = recent_samples[-1][1] - recent_samples[0][1]
            inst_fps_val = (df / dt) if dt > 1e-6 else avg_fps_val
        else:
            inst_fps_val = avg_fps_val

        if stage == "done":
            percent_val = 100.0
            eta_val: float | None = 0.0
        elif total_frames > 0:
            percent_val = min(100.0, (frames_done / total_frames) * 100.0)
            remaining = max(0, total_frames - frames_done)
            rate = inst_fps_val if inst_fps_val > 1e-6 else avg_fps_val
            eta_val = (
                (remaining / rate)
                if (remaining > 0 and rate > 1e-6)
                else (0.0 if remaining == 0 else None)
            )
        else:
            percent_val = 0.0
            eta_val = None

        return VideoProgress(
            stage=stage,
            frames=frames_done,
            totalFrames=total_frames,
            percent=percent_val,
            fps=inst_fps_val,
            avgFps=avg_fps_val,
            elapsed=active_elapsed,
            pausedTime=0.0,
            eta=eta_val,
            paused=paused,
            procTick=proc_tick,
            segmentIndex=current_seg_index,
            totalSegments=total_segments_est,
        )

    def _emit_status(stage: str, paused: bool = False) -> bool:
        if status_callback is None:
            return True
        return status_callback(_build_progress(stage, paused=paused)) is not False

    def _load_prior_progress_for_early_abort() -> None:
        nonlocal frames_done, session_start_frame, current_seg_index, total_frames
        if total_frames <= 0 and preprobed_info is not None:
            total_frames = _estimate_preprobed_total_frames(preprobed_info)
        if not segment.resume:
            return
        prior_frames, prior_segs, prior_all_final = _peek_committed_progress(work_p)
        if prior_frames > 0:
            frames_done = prior_frames
            session_start_frame = prior_frames
            current_seg_index = prior_segs
            # Only treat committed frames as exact total_frames when the final segment is sealed.
            if prior_all_final:
                total_frames = prior_frames

    should_abort_early: Callable[[], bool] | None = (
        (lambda: controller.is_cancelled or controller.is_graceful_stop)
        if controller is not None
        else None
    )

    if controller is not None and (controller.is_cancelled or controller.is_graceful_stop):
        is_cancelled = controller.is_cancelled
        is_paused = not is_cancelled and controller.is_graceful_stop
        _load_prior_progress_for_early_abort()
        _emit_status("paused" if is_paused else "cancelled", paused=is_paused)
        return _make_upscale_result(
            output_str,
            frames=frames_done,
            total_frames=total_frames,
            cancelled=is_cancelled,
            paused=is_paused,
        )

    if not _emit_status("probing"):
        _load_prior_progress_for_early_abort()
        _emit_status("cancelled")
        return _make_upscale_result(
            output_str,
            frames=frames_done,
            total_frames=total_frames,
            cancelled=True,
        )

    probe_bin = _resolve_ffprobe(ffmpeg_str, ffprobe_path)
    if not probe_bin:
        raise FfprobeNotFoundError(
            "ffprobe executable not found; required for segmented video upscaling"
        )
    try:
        info = (
            preprobed_info
            if preprobed_info is not None
            else probe_video(
                ffmpeg_str, input_str, ffprobe_path=probe_bin, should_abort=should_abort_early
            )
        )
    except _PipelineAbortError:
        is_cancelled = bool(controller is not None and controller.is_cancelled)
        is_paused = bool(
            not is_cancelled and controller is not None and controller.is_graceful_stop
        )
        _load_prior_progress_for_early_abort()
        _emit_status("paused" if is_paused else "cancelled", paused=is_paused)
        return _make_upscale_result(
            output_str,
            frames=frames_done,
            total_frames=total_frames,
            cancelled=(is_cancelled or not is_paused),
            paused=is_paused,
        )

    plan = _resolve_run_plan(
        ffmpeg_str=ffmpeg_str,
        input_p=input_p,
        output_str=output_str,
        info=info,
        model_index=int(model_index),
        encode=encode,
        segment=segment,
        norm_hdr_mode=norm_hdr_mode,
        has_zscale=has_zscale,
        sr_module=sr_module,
    )
    total_frames = plan.total_frames

    if not segment.allow_overwrite and output_p.exists():
        raise OutputPathExistsError(
            errno.EEXIST,
            f"Output path already exists and overwrite is not authorized: {output_p}",
            str(output_p),
        )

    try:
        manifest_store = _ManifestStore(
            work_p,
            source_fingerprint=plan.source_fingerprint,
            params_hash=plan.params_hash,
            fps_frac=plan.fps_frac,
            start_time_frac=plan.start_time_frac,
            seg_frames_k=plan.seg_frames_k,
            resume=segment.resume,
            probe_bin=probe_bin,
            ffmpeg_bin=ffmpeg_str,
            legacy_params_hash=plan.legacy_params_hash,
            should_abort=should_abort_early,
        )
    except _PipelineAbortError:
        is_cancelled = bool(controller is not None and controller.is_cancelled)
        is_paused = bool(
            not is_cancelled and controller is not None and controller.is_graceful_stop
        )
        _load_prior_progress_for_early_abort()
        _emit_status("paused" if is_paused else "cancelled", paused=is_paused)
        return _make_upscale_result(
            output_str,
            frames=frames_done,
            total_frames=total_frames,
            in_w=plan.in_w,
            in_h=plan.in_h,
            out_w=plan.out_w,
            out_h=plan.out_h,
            in_bit_depth=info["bitDepth"],
            proc_bit_depth=plan.proc_bit_depth,
            out_pix_fmt=plan.out_pix_fmt,
            vcodec=plan.out_vcodec,
            fps=float(plan.fps_frac),
            tick=max(time.monotonic() - start_time, 0.0),
            cancelled=(is_cancelled or not is_paused),
            paused=is_paused,
        )
    fps_frac = manifest_store.fps_frac
    start_time_frac = manifest_store.start_time_frac
    seg_frames_k = manifest_store.seg_frames_k
    target_fps = float(fps_frac)
    target_fps_str = f"{fps_frac.numerator}/{fps_frac.denominator}"
    mp4_timescale = _compute_mp4_timescale(fps_frac) if plan.seg_container == "mp4" else None
    total_segments_est = (
        max(1, int(math.ceil(total_frames / float(seg_frames_k)))) if total_frames > 0 else 0
    )

    resume_frame = manifest_store.committed_frames
    frames_done = resume_frame
    session_start_frame = resume_frame
    all_segments_finished = manifest_store.all_segments_finished
    if all_segments_finished and resume_frame > 0:
        total_frames = resume_frame
    current_seg_index = manifest_store.next_seg_index
    if total_frames > 0:
        total_segments_est = max(
            len(manifest_store.done_segments) + (0 if all_segments_finished else 1),
            total_segments_est,
        )

    def _finish_result(
        *, cancelled_flag: bool = False, paused_flag: bool = False
    ) -> VideoUpscaleResult:
        total_tick = max(time.monotonic() - start_time, 0.0)
        session_frames = max(0, frames_done - session_start_frame)
        avg_fps = (session_frames / total_tick) if total_tick > 0 else 0.0
        return _make_upscale_result(
            output_str,
            frames=frames_done,
            total_frames=total_frames,
            in_w=plan.in_w,
            in_h=plan.in_h,
            out_w=plan.out_w,
            out_h=plan.out_h,
            in_bit_depth=info["bitDepth"],
            proc_bit_depth=plan.proc_bit_depth,
            out_pix_fmt=plan.out_pix_fmt,
            vcodec=plan.out_vcodec,
            fps=target_fps,
            tick=total_tick,
            proc_tick=proc_tick,
            avg_fps=avg_fps,
            cancelled=cancelled_flag,
            paused=paused_flag,
        )

    start_time = time.monotonic()
    cancelled = False
    paused_out = False
    total_read_ms = 0.0
    total_proc_ms = 0.0
    total_write_ms = 0.0
    total_commit_ms = 0.0

    if not all_segments_finished:
        popen_kw = _subprocess_kwargs(long_running=True)
        dec_cmd = _build_decoder_cmd(
            ffmpeg_str,
            input_str,
            info,
            plan.pipe_pix_fmt,
            norm_hdr_mode,
            extra_input_args=encode.extra_input_args,
            fps_frac=fps_frac,
            start_time_frac=start_time_frac,
            format_start_time_frac=plan.format_start_time_frac,
            resume_frame=resume_frame,
            fps_mode_args=plan.fps_mode_args,
        )
        dec_stderr: deque[str] = deque(maxlen=200)
        dec_proc = subprocess.Popen(
            dec_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            **popen_kw,
        )
        dec_err_thread = threading.Thread(
            target=_drain_stderr, args=(dec_proc.stderr, dec_stderr), daemon=True
        )
        dec_err_thread.start()
        assert dec_proc.stdout is not None
        frame_reader = _AsyncFrameReader(
            dec_proc.stdout,
            plan.in_frame_bytes,
            maxsize=_compute_pipeline_queue_size(plan.in_frame_bytes),
        )

        enc_session = _SegmentEncoderSession(
            ffmpeg_str=ffmpeg_str,
            probe_bin=probe_bin,
            work_dir=work_p,
            info=info,
            manifest_store=manifest_store,
            pipe_pix_fmt=plan.pipe_pix_fmt,
            out_w=plan.out_w,
            out_h=plan.out_h,
            out_frame_bytes=plan.out_frame_bytes,
            target_fps_str=target_fps_str,
            out_vcodec=plan.out_vcodec,
            out_pix_fmt=plan.out_pix_fmt,
            encode=encode,
            norm_hdr_mode=norm_hdr_mode,
            max_gop_frames=plan.max_gop_frames,
            preserve_sar=plan.preserve_sar,
            segment_container=plan.seg_container,
            mp4_timescale=mp4_timescale,
            popen_kw=popen_kw,
            on_segment_committed=on_segment_committed,
            emit_status=_emit_status,
        )

        should_abort: Callable[[], bool] | None = (
            (lambda: controller.is_cancelled or controller.is_graceful_stop)
            if controller is not None
            else None
        )
        should_cancel: Callable[[], bool] | None = (
            (lambda: controller.is_cancelled) if controller is not None else None
        )

        def _preserve_partial_progress(reason: str) -> None:
            if enc_session.active_frames >= 1:
                try:
                    enc_session.seal_current(
                        is_final=False,
                        seal_timeout=_GRACEFUL_SEAL_TIMEOUT_S,
                        should_abort=should_cancel,
                    )
                except Exception as seal_exc:
                    logger.warning("Failed to preserve partial segment %s: %s", reason, seal_exc)
            else:
                try:
                    enc_session.wait_background_seal(
                        timeout=_GRACEFUL_SEAL_TIMEOUT_S,
                        should_abort=should_cancel,
                    )
                except Exception as seal_exc:
                    logger.warning("Failed to flush background segment %s: %s", reason, seal_exc)

        def _perform_graceful_pause() -> None:
            nonlocal frames_done, paused_out, cancelled
            try:
                if enc_session.active_frames >= 1:
                    enc_session.seal_current(
                        is_final=False,
                        seal_timeout=_GRACEFUL_SEAL_TIMEOUT_S,
                        should_abort=should_cancel,
                    )
                else:
                    enc_session.wait_background_seal(
                        timeout=_GRACEFUL_SEAL_TIMEOUT_S,
                        should_abort=should_cancel,
                    )
                    enc_session.abort_current(remove_tmp=True)
            except _PipelineAbortError:
                cancelled = True
                frames_done = manifest_store.committed_frames
                return
            frames_done = manifest_store.committed_frames
            paused_out = True

        sticky_tile_cap: int | None = None
        decoder_exited_cleanly = False

        try:
            while True:
                enc_session.poll_background_seal()
                current_seg_index = enc_session.current_seg_index

                if controller is not None:
                    if controller.is_cancelled:
                        cancelled = True
                        break
                    if controller.is_graceful_stop:
                        _perform_graceful_pause()
                        break

                try:
                    raw_in = frame_reader.next_frame(should_abort=should_abort)
                except _PipelineAbortError:
                    if controller is not None and controller.is_cancelled:
                        cancelled = True
                    else:
                        _perform_graceful_pause()
                    break

                if raw_in is None:
                    # Wait for decoder exit BEFORE deciding whether to mark the last segment final.
                    try:
                        dec_rc = dec_proc.wait(timeout=_DECODER_EXIT_TIMEOUT_S)
                        decoder_exited_cleanly = True
                    except subprocess.TimeoutExpired:
                        _stop_processes((dec_proc,), timeout=5.0)
                        decoder_exited_cleanly = True
                        dec_rc = -1
                    frame_reader.join(timeout=2.0)
                    dec_err_thread.join(timeout=2.0)

                    if dec_rc != 0:
                        _preserve_partial_progress("after decoder error")
                        raise RuntimeError(
                            f"FFmpeg decoder failed (exit {dec_rc}): {' | '.join(dec_stderr)}"
                        )

                    try:
                        early_err, verified_total = _check_early_eof_error(
                            info=info,
                            frames_done=frames_done,
                            resume_frame=resume_frame,
                            total_frames=total_frames,
                            target_fps=target_fps,
                            dec_stderr=dec_stderr,
                            probe_bin=probe_bin,
                            input_str=input_str,
                            should_abort=should_cancel,
                        )
                    except _PipelineAbortError:
                        cancelled = True
                        break
                    if verified_total is not None:
                        total_frames = verified_total
                    if early_err is not None:
                        _preserve_partial_progress("after early EOF")
                        raise RuntimeError(early_err)

                    try:
                        if enc_session.active_frames >= 1:
                            if not enc_session.seal_current(
                                is_final=True,
                                should_abort=should_cancel,
                                raise_on_timeout=True,
                            ):
                                raise RuntimeError("Final segment sealing failed to commit")
                        else:
                            if not enc_session.wait_background_seal(should_abort=should_cancel):
                                raise RuntimeError("Background segment sealing timed out")
                            manifest_store.mark_last_final()
                    except _PipelineAbortError:
                        cancelled = True
                    break

                res, err_code, err_msg, sticky_tile_cap, infer_ms = _infer_frame_with_oom_backoff(
                    sr_module,
                    raw_in,
                    in_w=plan.in_w,
                    in_h=plan.in_h,
                    model_index=int(model_index),
                    out_w=plan.out_w,
                    out_h=plan.out_h,
                    proc_bit_depth=plan.proc_bit_depth,
                    base_tile=int(encode.tile_size),
                    sticky_tile_cap=sticky_tile_cap,
                )
                total_proc_ms += infer_ms

                if res is None:
                    _preserve_partial_progress("on inference error")
                    if err_code == "device_lost":
                        raise VulkanDeviceLostError(
                            f"Vulkan device lost at frame {frames_done}: {err_msg or 'device_lost'}"
                        )
                    raise RuntimeError(
                        f"processRaw failed at frame {frames_done} ({err_code}): "
                        f"{err_msg or 'no output data'}"
                    )

                proc_tick += float(res.get("procTick", 0.0))
                try:
                    enc_session.enqueue_frame(
                        res["data"], frame_index=frames_done, should_abort=should_abort
                    )
                except _PipelineAbortError:
                    if controller is not None and controller.is_cancelled:
                        cancelled = True
                    else:
                        _perform_graceful_pause()
                    break

                frames_done += 1
                current_seg_index = enc_session.current_seg_index

                now = time.monotonic()
                active_elapsed = max(now - start_time, 1e-6)
                session_frames = frames_done - session_start_frame
                recent_samples.append((active_elapsed, session_frames))

                should_notify = (
                    min_cb_interval <= 0.0
                    or session_frames == 1
                    or (total_frames > 0 and frames_done >= total_frames)
                    or (now - last_cb_time) >= min_cb_interval
                )
                if should_notify and (progress_callback is not None or status_callback is not None):
                    last_cb_time = now
                    if progress_callback is not None:
                        if (
                            progress_callback(
                                frames_done, total_frames, session_frames / active_elapsed
                            )
                            is False
                        ):
                            cancelled = True
                            break
                    if status_callback is not None:
                        if not _emit_status("upscaling", paused=False):
                            cancelled = True
                            break

                if controller is not None and controller.is_cancelled:
                    cancelled = True
                    break
                if controller is not None and controller.is_graceful_stop:
                    _perform_graceful_pause()
                    break

                wall_elapsed = time.monotonic() - enc_session.active_start_wall
                if enc_session.active_frames >= seg_frames_k or (
                    enc_session.active_frames >= 1
                    and wall_elapsed >= float(segment.max_segment_wall_s)
                ):
                    try:
                        enc_session.rotate_segment(should_abort=should_cancel)
                    except _PipelineAbortError:
                        cancelled = True
                        break

            total_read_ms = frame_reader.read_ms
            total_write_ms = enc_session.total_write_ms
            total_commit_ms = enc_session.total_commit_ms
        finally:
            # Ordered teardown: unblock reader queue -> abort encoders -> terminate decoder -> join.
            frame_reader.request_stop()
            enc_session.abort_all()
            if not decoder_exited_cleanly:
                _stop_processes((dec_proc,), timeout=5.0)
            frame_reader.join(timeout=2.0)
            dec_err_thread.join(timeout=1.0)
            for stream in (dec_proc.stdout, dec_proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

        if cancelled or paused_out:
            frames_done = manifest_store.committed_frames

    if cancelled or paused_out:
        _emit_status("paused" if paused_out else "cancelled", paused=paused_out)
        return _finish_result(cancelled_flag=cancelled, paused_flag=paused_out)

    if not manifest_store.done_segments:
        raise RuntimeError("No video frames were decoded or committed")

    if manifest_store.committed_frames != frames_done:
        raise RuntimeError(
            f"Committed segment frame count mismatch before mux: manifest has "
            f"{manifest_store.committed_frames} frames, pipeline processed {frames_done} frames"
        )

    mux_cancelled, mux_paused = _run_final_mux(
        ffmpeg_str=ffmpeg_str,
        probe_bin=probe_bin,
        input_str=input_str,
        output_p=output_p,
        manifest_store=manifest_store,
        info=info,
        encode=encode,
        out_vcodec=plan.out_vcodec,
        mp4_timescale=mp4_timescale,
        format_start_time_frac=plan.format_start_time_frac,
        start_time_frac=plan.mux_start_time_frac,
        controller=controller,
        emit_status=_emit_status,
        source_fingerprint=plan.source_fingerprint,
        allow_overwrite=segment.allow_overwrite,
    )
    if mux_cancelled or mux_paused:
        frames_done = manifest_store.committed_frames
        _emit_status("paused" if mux_paused else "cancelled", paused=mux_paused)
        return _finish_result(cancelled_flag=mux_cancelled, paused_flag=mux_paused)

    logger.debug(
        "upscale_video_segmented finished: frames=%d segments=%d "
        "read_ms=%.1f proc_ms=%.1f write_ms=%.1f commit_ms=%.1f",
        frames_done,
        len(manifest_store.done_segments),
        total_read_ms,
        total_proc_ms,
        total_write_ms,
        total_commit_ms,
    )
    total_frames = frames_done
    _emit_status("done")
    return _finish_result()
