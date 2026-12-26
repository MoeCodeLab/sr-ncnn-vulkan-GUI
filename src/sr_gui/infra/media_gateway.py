"""Stateless, lease-free media gateway wrapping ``sr_vulkan`` (allowed import site 2/3)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from sr_gui.domain.compare import DecodedFrame
from sr_gui.domain.errors import FfprobeMissingError, TaskAbortedError
from sr_gui.domain.jobs import FfmpegCapabilities, ProcessImageResult, VideoProbeInfo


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
