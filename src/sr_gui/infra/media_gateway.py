"""Stateless, lease-free media gateway wrapping ``sr_vulkan`` (allowed import site 2/3)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from sr_gui.domain.compare import DecodedFrame, parse_rational_str
from sr_gui.domain.errors import DomainError, FfprobeMissingError, TaskAbortedError
from sr_gui.domain.jobs import FfmpegCapabilities, ProcessImageResult, VideoProbeInfo
from sr_gui.infra.subprocess_utils import subprocess_kwargs


def _load_default_modules() -> tuple[Any, Any]:
    from sr_vulkan import sr_vulkan as sr_native

    from sr_gui.infra import video_pipeline

    return sr_native, video_pipeline


class MediaCodecGateway:
    """Stateless codec and FFmpeg probe gateway safe to call while engine is busy."""

    def __init__(
        self,
        *,
        sr_module: Any = None,
        video_module: Any = None,
    ) -> None:
        self._sr_module = sr_module
        self._video_module = video_module

    def _ensure_modules(self) -> tuple[Any, Any]:
        if self._sr_module is None or self._video_module is None:
            default_sr, default_video = _load_default_modules()
            if self._sr_module is None:
                self._sr_module = default_sr
            if self._video_module is None:
                self._video_module = default_video
        return self._sr_module, self._video_module

    def decode_raw(
        self,
        data: bytes,
        *,
        max_edge: int = 0,
        auto_transform: bool | None = None,
    ) -> DecodedFrame:
        """Statelessly decode image bytes into 8-bit contiguous RGB/RGBA pixels."""
        sr_mod, _ = self._ensure_modules()
        raw = sr_mod.decodeRaw(data, maxEdge=int(max_edge), autoTransform=auto_transform)
        pixels = raw.get("data")
        width = int(raw.get("width", 0) or 0)
        height = int(raw.get("height", 0) or 0)
        orig_width = int(raw.get("origWidth", width) or width)
        orig_height = int(raw.get("origHeight", height) or height)
        channels = int(raw.get("channels", 3) or 3)
        bit_depth = int(raw.get("bitDepth", 8) or 8)
        fmt = str(raw.get("format", "") or "")
        err = str(raw.get("error", "") or "")
        if pixels is None or err:
            return DecodedFrame(
                data=b"",
                width=0,
                height=0,
                channels=channels,
                orig_width=orig_width,
                orig_height=orig_height,
                bit_depth=bit_depth,
                format_name=fmt,
                downsampled=False,
                error=err or "decodeRaw returned no data",
            )
        downsampled = (width < orig_width) or (height < orig_height)
        return DecodedFrame(
            data=bytes(pixels),
            width=width,
            height=height,
            channels=channels,
            orig_width=orig_width,
            orig_height=orig_height,
            bit_depth=bit_depth,
            format_name=fmt,
            downsampled=downsampled,
        )

    def probe_image(
        self,
        data: bytes,
        *,
        auto_transform: bool | None = None,
    ) -> dict[str, Any]:
        """Statelessly probe image container metadata via ``sr_vulkan.probe``."""
        sr_mod, _ = self._ensure_modules()
        probe_fn = getattr(sr_mod, "probe", None)
        if not callable(probe_fn):
            return {"isAnimated": False, "frameCount": 1, "format": "", "error": ""}
        raw = probe_fn(data, autoTransform=auto_transform)
        return dict(raw) if isinstance(raw, dict) else {}

    def open_anim_decoder(
        self,
        data: bytes,
        *,
        max_edge: int = 0,
        auto_transform: bool | None = None,
        pixel_format: str = "auto",
    ) -> Any:
        """Open a stateless streaming ``sr_vulkan.AnimDecoder`` for animated images."""
        sr_mod, _ = self._ensure_modules()
        decoder_cls = getattr(sr_mod, "AnimDecoder", None)
        if decoder_cls is None:
            raise RuntimeError("sr_vulkan.AnimDecoder is unavailable")
        return decoder_cls(
            data,
            maxEdge=int(max_edge),
            autoTransform=auto_transform,
            pixelFormat=pixel_format,
        )

    def convert(
        self,
        data: bytes,
        *,
        output_format: str = "",
        width: int = 0,
        height: int = 0,
        auto_transform: bool | None = None,
    ) -> ProcessImageResult:
        """Statelessly convert or resize an encoded image without initialization."""
        sr_mod, _ = self._ensure_modules()
        raw = sr_mod.convert(
            data,
            format=output_format,
            width=int(width),
            height=int(height),
            autoTransform=auto_transform,
        )
        if raw is None:
            return ProcessImageResult(
                data=None,
                error=str(sr_mod.getLastError() or "convert returned None"),
                error_code="invalid_arg",
            )
        out_data = raw.get("data")
        err = str(raw.get("error", "") or "")
        err_code = str(
            raw.get("errorCode", "") or ("ok" if out_data is not None and not err else "io_error")
        )
        return ProcessImageResult(
            data=bytes(out_data) if out_data is not None else None,
            format=str(raw.get("format", "") or ""),
            in_format=str(raw.get("inFormat", "") or ""),
            in_width=int(raw.get("inWidth", 0) or 0),
            in_height=int(raw.get("inHeight", 0) or 0),
            out_width=int(raw.get("outWidth", 0) or 0),
            out_height=int(raw.get("outHeight", 0) or 0),
            bit_depth=int(raw.get("bitDepth", 8) or 8),
            model_index=int(raw.get("modelIndex", -1)),
            is_animated=bool(raw.get("isAnimated", False)),
            tick_s=float(raw.get("tick", 0.0) or 0.0),
            decode_tick_s=float(raw.get("decodeTick", 0.0) or 0.0),
            proc_tick_s=float(raw.get("procTick", 0.0) or 0.0),
            encode_tick_s=float(raw.get("encodeTick", 0.0) or 0.0),
            error=err,
            error_code=err_code,
        )

    def probe_ffmpeg_capabilities(
        self,
        ffmpeg_dir_or_path: str | Path | None = None,
    ) -> FfmpegCapabilities:
        """Probe available FFmpeg/FFprobe binaries, hardware encoders, and filters."""
        _, video_mod = self._ensure_modules()
        target = str(ffmpeg_dir_or_path) if ffmpeg_dir_or_path else None
        raw = video_mod.probe_ffmpeg_capabilities(target)
        return FfmpegCapabilities(
            available=bool(raw.get("available", False)),
            ffmpeg_path=str(raw.get("ffmpegPath", "") or ""),
            ffprobe_path=str(raw.get("ffprobePath", "") or ""),
            version=str(raw.get("version", "") or ""),
            hw_encoders=tuple(str(enc) for enc in (raw.get("hwEncoders") or ())),
            sw_encoders=tuple(str(enc) for enc in (raw.get("swEncoders") or ())),
            has_zscale=bool(raw.get("hasZscale", False)),
            error=str(raw.get("error", "") or ""),
        )

    def probe_video(
        self,
        ffmpeg_path: str | Path,
        input_path: str | Path,
        *,
        ffprobe_path: str | Path | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> VideoProbeInfo:
        """Probe stream metadata for a source video file (requires ``ffprobe``)."""
        _, video_mod = self._ensure_modules()
        ffprobe_err = getattr(video_mod, "FfprobeNotFoundError", ())
        abort_err = getattr(video_mod, "_PipelineAbortError", ())
        probe_kwargs: dict[str, Any] = {
            "ffprobe_path": str(ffprobe_path) if ffprobe_path is not None else None,
        }
        if should_abort is not None:
            probe_kwargs["should_abort"] = should_abort
        try:
            raw = video_mod.probe_video(
                str(ffmpeg_path),
                str(input_path),
                **probe_kwargs,
            )
        except ffprobe_err as exc:
            raise FfprobeMissingError(str(exc)) from exc
        except abort_err as exc:
            raise TaskAbortedError("Video probe aborted by pause or cancel request") from exc

        return VideoProbeInfo(
            width=int(raw.get("width", 0) or 0),
            height=int(raw.get("height", 0) or 0),
            fps=float(raw.get("fps", 0.0) or 0.0),
            fps_str=str(raw.get("fpsStr", "0/1") or "0/1"),
            r_fps_str=str(raw.get("rFpsStr", "0/1") or "0/1"),
            start_time_str=str(raw.get("startTimeStr", "0/1") or "0/1"),
            format_start_time_str=str(
                raw.get("formatStartTimeStr", raw.get("startTimeStr", "0/1")) or "0/1"
            ),
            mux_start_time_str=str(raw.get("muxStartTimeStr", "") or ""),
            sar_str=str(raw.get("sarStr", "1:1") or "1:1"),
            total_frames=int(raw.get("totalFrames", 0) or 0),
            duration=float(raw.get("duration", 0.0) or 0.0),
            pix_fmt=str(raw.get("pixFmt", "") or ""),
            bit_depth=int(raw.get("bitDepth", 8) or 8),
            color_primaries=str(raw.get("colorPrimaries", "") or ""),
            color_trc=str(raw.get("colorTrc", "") or ""),
            color_space=str(raw.get("colorSpace", "") or ""),
            color_range=str(raw.get("colorRange", "") or ""),
            is_hdr=bool(raw.get("isHdr", False)),
            hdr_master_display=str(raw.get("hdrMasterDisplay", "") or ""),
            hdr_max_cll=str(raw.get("hdrMaxCll", "") or ""),
            is_vfr=bool(raw.get("isVfr", False)),
            vfr_scan_incomplete=bool(raw.get("vfrScanIncomplete", False)),
            has_audio=bool(raw.get("hasAudio", False)),
            audio_codecs=tuple(str(c) for c in (raw.get("audioCodecs") or ())),
            audio_channels=tuple(int(ch) for ch in (raw.get("audioChannels") or ())),
            has_subtitles=bool(raw.get("hasSubtitles", False)),
            subtitle_streams=tuple(dict(s) for s in (raw.get("subtitleStreams") or ())),
            rotation=int(raw.get("rotation", 0) or 0),
            used_ffprobe=bool(raw.get("usedFfprobe", False)),
            video_stream_index=int(raw.get("videoStreamIndex", 0) or 0),
            video_stream_count=int(raw.get("videoStreamCount", 1) or 1),
            stream_nb_frames=int(raw.get("streamNbFrames", 0) or 0),
            stream_duration=float(raw.get("streamDuration", 0.0) or 0.0),
        )

    def probe_video_fast(
        self,
        ffmpeg_path: str | Path,
        input_path: str | Path,
        *,
        ffprobe_path: str | Path | None = None,
        timeout_s: float = 5.0,
    ) -> VideoProbeInfo:
        """Fast single-process ``ffprobe`` metadata query for interactive video playback.

        Unlike ``probe_video()``, skips multi-process VFR packet scanning and
        frame-level start decoding so opening a video pair stays well under 100 ms.
        """
        resolved_ffprobe = str(ffprobe_path or "").strip()
        if not resolved_ffprobe:
            caps = self.probe_ffmpeg_capabilities(ffmpeg_path)
            resolved_ffprobe = caps.ffprobe_path
        if not resolved_ffprobe:
            raise FfprobeMissingError("ffprobe is required to inspect video streams")

        cmd = [
            resolved_ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(input_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
                **subprocess_kwargs(cancellable=True),
            )
        except subprocess.TimeoutExpired as exc:
            raise DomainError(f"ffprobe timed out on {input_path}", code="ffprobe_timeout") from exc
        except OSError as exc:
            raise FfprobeMissingError(f"Failed to execute ffprobe: {exc}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise DomainError(err or f"ffprobe failed (rc={proc.returncode})", code="ffprobe_error")

        try:
            payload = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise DomainError(f"Invalid ffprobe JSON output: {exc}", code="ffprobe_error") from exc

        streams = payload.get("streams") or []
        fmt_info = payload.get("format") or {}

        video_streams = [
            s
            for s in streams
            if isinstance(s, dict)
            and s.get("codec_type") == "video"
            and not int((s.get("disposition") or {}).get("attached_pic", 0) or 0)
        ]
        if not video_streams:
            raise DomainError(f"No video stream found in {input_path}", code="no_video_stream")

        primary = next(
            (s for s in video_streams if int((s.get("disposition") or {}).get("default", 0) or 0)),
            video_streams[0],
        )
        audio_streams = [
            s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"
        ]

        width = int(primary.get("width", 0) or 0)
        height = int(primary.get("height", 0) or 0)
        avg_fps_raw = str(primary.get("avg_frame_rate") or "0/1")
        r_fps_raw = str(primary.get("r_frame_rate") or "0/1")
        avg_frac = parse_rational_str(avg_fps_raw, Fraction(0, 1))
        r_frac = parse_rational_str(r_fps_raw, Fraction(0, 1))
        fps_frac = avg_frac if avg_frac > 0 else (r_frac if r_frac > 0 else Fraction(24, 1))
        fps_str = f"{fps_frac.numerator}/{fps_frac.denominator}"
        fps_val = float(fps_frac)

        def _parse_float(val: Any) -> float:
            try:
                out = float(val)
                return out if out > 0.0 else 0.0
            except (TypeError, ValueError):
                return 0.0

        stream_dur = _parse_float(primary.get("duration"))
        fmt_dur = _parse_float(fmt_info.get("duration"))
        duration = stream_dur or fmt_dur

        try:
            nb_frames = int(primary.get("nb_frames") or 0)
        except (TypeError, ValueError):
            nb_frames = 0
        total_frames = (
            nb_frames
            if nb_frames > 0
            else (int(round(duration * fps_val)) if duration > 0.0 and fps_val > 0.0 else 0)
        )

        start_time_raw = str(primary.get("start_time") or fmt_info.get("start_time") or "0")
        fmt_start_raw = str(fmt_info.get("start_time") or start_time_raw or "0")
        start_frac = parse_rational_str(start_time_raw, Fraction(0, 1))
        fmt_start_frac = parse_rational_str(fmt_start_raw, Fraction(0, 1))

        rotation = 0
        tags = primary.get("tags") or {}
        if isinstance(tags, dict) and "rotate" in tags:
            try:
                rotation = int(float(tags["rotate"])) % 360
            except (TypeError, ValueError):
                rotation = 0
        for sd in primary.get("side_data_list") or ():
            if isinstance(sd, dict) and "rotation" in sd:
                try:
                    rotation = int(round(float(sd["rotation"]))) % 360
                    break
                except (TypeError, ValueError):
                    pass

        pix_fmt = str(primary.get("pix_fmt") or "")
        bit_depth = (
            10
            if any(tok in pix_fmt for tok in ("10le", "10be", "p010"))
            else (12 if any(tok in pix_fmt for tok in ("12le", "12be")) else 8)
        )
        color_trc = str(primary.get("color_transfer") or "").strip().lower()
        color_primaries = str(primary.get("color_primaries") or "").strip().lower()
        color_space = str(primary.get("color_space") or "").strip().lower()
        color_range = str(primary.get("color_range") or "").strip().lower()
        is_hdr = color_trc in {"smpte2084", "arib-std-b67"}

        return VideoProbeInfo(
            width=width,
            height=height,
            fps=fps_val,
            fps_str=fps_str,
            r_fps_str=f"{r_frac.numerator}/{r_frac.denominator}" if r_frac > 0 else fps_str,
            start_time_str=f"{start_frac.numerator}/{start_frac.denominator}",
            format_start_time_str=f"{fmt_start_frac.numerator}/{fmt_start_frac.denominator}",
            sar_str=str(primary.get("sample_aspect_ratio") or "1:1"),
            total_frames=total_frames,
            duration=duration,
            pix_fmt=pix_fmt,
            bit_depth=bit_depth,
            color_primaries=color_primaries,
            color_trc=color_trc,
            color_space=color_space,
            color_range=color_range,
            is_hdr=is_hdr,
            is_vfr=(avg_frac > 0 and r_frac > 0 and abs(float(avg_frac) - float(r_frac)) > 0.5),
            has_audio=bool(audio_streams),
            audio_codecs=tuple(str(s.get("codec_name") or "") for s in audio_streams),
            audio_channels=tuple(int(s.get("channels") or 0) for s in audio_streams),
            rotation=rotation,
            used_ffprobe=True,
            video_stream_index=int(primary.get("index", 0) or 0),
            video_stream_count=len(video_streams),
            stream_nb_frames=nb_frames,
            stream_duration=stream_dur,
        )
