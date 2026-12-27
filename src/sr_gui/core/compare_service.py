"""Comparison session coordinator and idle-gated single-image quick-run service."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.video_playback_controller import VideoPlaybackController
from sr_gui.domain.compare import (
    AnimationTimeline,
    AudioSinkProtocol,
    AudioStreamFormat,
    CompareEntryKind,
    CompareMetrics,
    CompareSession,
    CompareSource,
    DecodedFrame,
    SingleVideoEngineKind,
    VideoPlaybackSpec,
    VideoTimeline,
)
from sr_gui.domain.errors import DomainError, FfprobeMissingError
from sr_gui.domain.jobs import ImageTaskItem, VideoProbeInfo, VideoTask
from sr_gui.domain.models import LogicalModelKey
from sr_gui.infra.image_decode_proxy import (
    ANIMATION_MAX_EDGE,
    STATIC_MAX_EDGE,
    AnimatedFrameSequence,
    ImageDecodeProxy,
)
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.mpv_loader import MpvLibraryInfo, probe_libmpv
from sr_gui.infra.sr_adapter import SrEngineAdapter
from sr_gui.infra.video_player_stream import (
    VIDEO_PREVIEW_MAX_EDGE,
    FfmpegAudioStream,
    FfmpegVideoStream,
    clamp_compare_sync_fps,
    compute_display_dimensions,
    compute_even_target_size,
)


def _file_size(path: str | Path) -> int:
    try:
        return int(Path(path).stat().st_size)
    except OSError:
        return 0


def _atomic_write_bytes(dst_path: Path, data: bytes) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{dst_path}.sr_tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, dst_path)


@dataclass
class CompareLoadedPair:
    """Active in-memory decoded comparison pair, quick-run bytes, or video playback session."""

    session: CompareSession
    before_frame: DecodedFrame
    after_frame: DecodedFrame
    before_sequence: AnimatedFrameSequence | None = None
    after_sequence: AnimatedFrameSequence | None = None
    after_bytes: bytes | None = None
    after_format: str = ""
    video_controller: VideoPlaybackController | None = None
    libmpv_library_path: str = ""

    def close(self) -> None:
        """Release any open video controllers, frame sequences, and cached ring buffers."""
        if self.video_controller is not None:
            self.video_controller.close()
            self.video_controller = None
        if self.before_sequence is not None:
            self.before_sequence.close()
            self.before_sequence = None
        if self.after_sequence is not None:
            self.after_sequence.close()
            self.after_sequence = None


def _empty_frame() -> DecodedFrame:
    return DecodedFrame(data=b"", width=0, height=0, channels=3, orig_width=0, orig_height=0)


def _spec_from_probe(path: Path, probe: VideoProbeInfo) -> VideoPlaybackSpec:
    display_w, display_h = compute_display_dimensions(
        probe.width or 2,
        probe.height or 2,
        rotation=probe.rotation,
        sar_str=probe.sar_str,
    )
    prev_w, prev_h, downsampled = compute_even_target_size(
        display_w,
        display_h,
        max_edge=VIDEO_PREVIEW_MAX_EDGE,
    )
    return VideoPlaybackSpec(
        path=str(path),
        orig_width=display_w,
        orig_height=display_h,
        preview_width=prev_w,
        preview_height=prev_h,
        fps=probe.fps if probe.fps > 0 else 24.0,
        fps_str=probe.fps_str or "24/1",
        start_time_str=probe.start_time_str or "0/1",
        format_start_time_str=probe.format_start_time_str or "0/1",
        sar_str=probe.sar_str or "1:1",
        rotation=probe.rotation,
        duration_s=max(0.0, float(probe.duration)),
        total_frames=max(0, int(probe.total_frames)),
        video_stream_index=max(0, int(probe.video_stream_index)),
        pix_fmt=probe.pix_fmt,
        bit_depth=probe.bit_depth or 8,
        color_space=probe.color_space,
        color_primaries=probe.color_primaries,
        color_trc=probe.color_trc,
        color_range=probe.color_range,
        has_audio=probe.has_audio,
        is_hdr=probe.is_hdr,
        is_vfr=probe.is_vfr,
        downsampled=downsampled,
    )


class CompareService:
    """Coordinates off-thread decoding, comparison sessions, video playback, and quick runs."""

    def __init__(
        self,
        decode_proxy: ImageDecodeProxy,
        engine_adapter: SrEngineAdapter,
        model_catalog: ModelCatalogService,
        config_store: ConfigStore,
        *,
        media_gateway: MediaCodecGateway | None = None,
        mpv_locator: Callable[[str], MpvLibraryInfo] = probe_libmpv,
    ) -> None:
        self._decode_proxy = decode_proxy
        self._engine_adapter = engine_adapter
        self._model_catalog = model_catalog
        self._config_store = config_store
        self._media_gateway = media_gateway
        self._mpv_locator = mpv_locator
        self._active_image: CompareLoadedPair | None = None
        self._active_video: CompareLoadedPair | None = None
        self._active: CompareLoadedPair | None = None

    @property
    def active_pair(self) -> CompareLoadedPair | None:
        """Return the most recently loaded comparison or video pair, if any."""
        return self._active

    @property
    def active_image_pair(self) -> CompareLoadedPair | None:
        """Return the currently loaded image comparison pair, if any."""
        return self._active_image

    @property
    def active_video_pair(self) -> CompareLoadedPair | None:
        """Return the currently loaded video playback/comparison pair, if any."""
        return self._active_video

    def close_active_image(self) -> None:
        """Close and clear the currently active image comparison buffers."""
        if self._active_image is not None:
            if self._active is self._active_image:
                self._active = self._active_video
            self._active_image.close()
            self._active_image = None

    def close_active_video(self) -> None:
        """Close and clear the currently active video playback session."""
        if self._active_video is not None:
            if self._active is self._active_video:
                self._active = self._active_image
            self._active_video.close()
            self._active_video = None

    def close_active(self) -> None:
        """Close and clear all active image and video sessions."""
        self.close_active_image()
        self.close_active_video()
        self._active = None

    def _replace_active_image(self, pair: CompareLoadedPair) -> CompareLoadedPair:
        self.close_active_image()
        self._active_image = pair
        self._active = pair
        return pair

    def _replace_active_video(self, pair: CompareLoadedPair) -> CompareLoadedPair:
        self.close_active_video()
        self._active_video = pair
        self._active = pair
        return pair

    def _decode_side(
        self,
        source: str | Path | bytes,
        *,
        auto_transform: bool,
    ) -> tuple[DecodedFrame, AnimatedFrameSequence | None]:
        if self._decode_proxy.is_animated(source):
            seq = self._decode_proxy.open_animation(source, max_edge=ANIMATION_MAX_EDGE)
            frame = seq.get_frame(0)
            return frame, seq
        frame = self._decode_proxy.decode_static(
            source,
            max_edge=STATIC_MAX_EDGE,
            auto_transform=auto_transform,
        )
        return frame, None

    def _build_pair(
        self,
        *,
        entry_kind: CompareEntryKind,
        before_input: str | Path | bytes,
        after_input: str | Path | bytes,
        before_label: str,
        after_label: str,
        before_path: str | None,
        after_path: str | None,
        before_size: int,
        after_size: int,
        auto_transform: bool,
        metrics: CompareMetrics | None,
        after_bytes: bytes | None = None,
        after_format: str = "",
    ) -> CompareLoadedPair:
        before_frame, before_seq = self._decode_side(before_input, auto_transform=auto_transform)
        try:
            after_frame, after_seq = self._decode_side(after_input, auto_transform=auto_transform)
        except Exception:
            if before_seq is not None:
                before_seq.close()
            raise

        timeline: AnimationTimeline | None = None
        if before_seq is not None or after_seq is not None:
            timeline = AnimationTimeline(
                before_delays_ms=before_seq.delays_ms if before_seq is not None else (),
                after_delays_ms=after_seq.delays_ms if after_seq is not None else (),
            )

        session = CompareSession(
            entry_kind=entry_kind,
            before=CompareSource(
                label=before_label,
                path=before_path,
                file_size_bytes=before_size,
                width=before_frame.orig_width,
                height=before_frame.orig_height,
                format_name=before_frame.format_name,
                bit_depth=before_frame.bit_depth,
                is_animated=before_seq is not None,
            ),
            after=CompareSource(
                label=after_label,
                path=after_path,
                file_size_bytes=after_size,
                width=after_frame.orig_width,
                height=after_frame.orig_height,
                format_name=after_frame.format_name,
                bit_depth=after_frame.bit_depth,
                is_animated=after_seq is not None,
            ),
            metrics=metrics,
            timeline=timeline,
            before_downsampled=before_frame.downsampled,
            after_downsampled=after_frame.downsampled,
        )
        pair = CompareLoadedPair(
            session=session,
            before_frame=before_frame,
            after_frame=after_frame,
            before_sequence=before_seq,
            after_sequence=after_seq,
            after_bytes=after_bytes,
            after_format=after_format,
        )
        return self._replace_active_image(pair)

    def open_batch_item(
        self,
        item: ImageTaskItem,
        *,
        model_name: str = "",
        auto_transform: bool | None = None,
    ) -> CompareLoadedPair:
        """Open Entry A: completed batch image item with recorded timings."""
        use_auto = (
            self._config_store.get_settings().auto_transform
            if auto_transform is None
            else auto_transform
        )
        metrics = CompareMetrics(
            model_name=model_name,
            tick_s=item.tick_s,
            decode_tick_s=item.decode_tick_s,
            proc_tick_s=item.proc_tick_s,
            encode_tick_s=item.encode_tick_s,
        )
        return self._build_pair(
            entry_kind=CompareEntryKind.BATCH_ITEM,
            before_input=item.src_path,
            after_input=item.dst_path,
            before_label=Path(item.src_path).name,
            after_label=Path(item.dst_path).name,
            before_path=item.src_path,
            after_path=item.dst_path,
            before_size=_file_size(item.src_path),
            after_size=_file_size(item.dst_path),
            auto_transform=use_auto,
            metrics=metrics,
        )

    def open_manual_pair(
        self,
        before_path: str | Path,
        after_path: str | Path,
        *,
        auto_transform: bool | None = None,
    ) -> CompareLoadedPair:
        """Open Entry C: arbitrary local before/after pair without model or timings."""
        use_auto = (
            self._config_store.get_settings().auto_transform
            if auto_transform is None
            else auto_transform
        )
        before_p = Path(before_path)
        after_p = Path(after_path)
        return self._build_pair(
            entry_kind=CompareEntryKind.MANUAL_PAIR,
            before_input=before_p,
            after_input=after_p,
            before_label=before_p.name,
            after_label=after_p.name,
            before_path=str(before_p),
            after_path=str(after_p),
            before_size=_file_size(before_p),
            after_size=_file_size(after_p),
            auto_transform=use_auto,
            metrics=None,
        )

    def run_quick_compare(
        self,
        src_path: str | Path,
        *,
        model_key: str | LogicalModelKey,
        tta: bool = False,
        scale: float = 2.0,
        width: int = 0,
        height: int = 0,
        output_format: str = "auto",
        tile_size: int = 0,
    ) -> CompareLoadedPair:
        """Execute Entry B: idle-gated single-image quick-run preview kept in memory."""
        src = Path(src_path)
        src_bytes = src.read_bytes()
        model_index = self._model_catalog.resolve_model_index(model_key, tta=tta)
        spec = self._model_catalog.get_model(model_key)
        model_label = spec.display_name if spec is not None else str(model_key)
        if tta:
            model_label = f"{model_label} (TTA)"

        settings = self._config_store.get_settings()
        out_fmt = "" if output_format in ("", "auto") else output_format.lower()

        self._engine_adapter.update_webp_quality(settings.webp_quality)
        self._engine_adapter.update_avif_quality(settings.avif_quality)
        self._engine_adapter.update_avif_speed(settings.avif_speed)
        self._engine_adapter.update_jpeg_quality(settings.jpeg_quality)
        self._engine_adapter.update_jxl_quality(settings.jxl_quality)
        self._engine_adapter.update_gif_quality(settings.gif_quality)
        self._engine_adapter.update_auto_transform(settings.auto_transform)

        with self._engine_adapter.lease("compare_quick_run"):
            res = self._engine_adapter.process(
                src_bytes,
                model_index,
                scale=scale,
                width=width,
                height=height,
                output_format=out_fmt,
                tile_size=tile_size,
            )

        if res.data is None or res.error:
            raise DomainError(
                res.error or "Quick-run processing failed",
                code=res.error_code or "process_error",
            )

        metrics = CompareMetrics(
            model_name=model_label,
            tick_s=res.tick_s,
            decode_tick_s=res.decode_tick_s,
            proc_tick_s=res.proc_tick_s,
            encode_tick_s=res.encode_tick_s,
        )
        return self._build_pair(
            entry_kind=CompareEntryKind.QUICK_RUN,
            before_input=src_bytes,
            after_input=res.data,
            before_label=src.name,
            after_label=f"{src.stem}_preview.{res.format or 'png'}",
            before_path=str(src),
            after_path=None,
            before_size=len(src_bytes),
            after_size=len(res.data),
            auto_transform=settings.auto_transform,
            metrics=metrics,
            after_bytes=res.data,
            after_format=res.format,
        )

    def save_quick_result(self, dst_path: str | Path) -> Path:
        """Atomically save the active quick-run output buffer to disk."""
        if self._active_image is None or self._active_image.after_bytes is None:
            raise DomainError("No quick-run preview buffer is available to save", code="no_preview")
        target = Path(dst_path)
        _atomic_write_bytes(target, self._active_image.after_bytes)
        return target

    def _require_ffmpeg_caps(self) -> tuple[str, str, bool]:
        if self._media_gateway is None:
            raise DomainError(
                "Media gateway is not configured for video playback", code="no_gateway"
            )
        settings = self._config_store.get_settings()
        target = settings.ffmpeg_dir.strip() or None
        caps = self._media_gateway.probe_ffmpeg_capabilities(target)
        if not caps.available or not caps.ffmpeg_path:
            raise DomainError(
                caps.error or "FFmpeg not found; configure ffmpeg_dir in Settings",
                code="ffmpeg_missing",
            )
        if not caps.ffprobe_path:
            raise FfprobeMissingError("ffprobe not found alongside ffmpeg")
        return caps.ffmpeg_path, caps.ffprobe_path, bool(caps.has_zscale)

    def _build_video_pair_session(
        self,
        *,
        entry_kind: CompareEntryKind,
        before_path: Path,
        after_path: Path,
        metrics: CompareMetrics | None,
        audio_sink: AudioSinkProtocol | None,
    ) -> CompareLoadedPair:
        if not before_path.is_file():
            raise DomainError(f"Source video does not exist: {before_path}", code="file_not_found")
        if not after_path.is_file():
            raise DomainError(f"Target video does not exist: {after_path}", code="file_not_found")
        ffmpeg_path, ffprobe_path, has_zscale = self._require_ffmpeg_caps()
        assert self._media_gateway is not None

        b_probe = self._media_gateway.probe_video_fast(
            ffmpeg_path, before_path, ffprobe_path=ffprobe_path
        )
        a_probe = self._media_gateway.probe_video_fast(
            ffmpeg_path, after_path, ffprobe_path=ffprobe_path
        )
        b_spec = _spec_from_probe(before_path, b_probe)
        a_spec = _spec_from_probe(after_path, a_probe)

        sync_fps_str, sync_fps = clamp_compare_sync_fps(
            a_spec.fps_str or b_spec.fps_str, a_spec.fps
        )
        durations = [d for d in (b_spec.duration_s, a_spec.duration_s) if d > 0.0]
        duration_s = min(durations) if durations else 0.0
        duration_mismatch = (
            b_spec.duration_s > 0.0
            and a_spec.duration_s > 0.0
            and abs(b_spec.duration_s - a_spec.duration_s) > 0.5
        )
        fps_mismatch = abs(b_spec.fps - a_spec.fps) > 0.25
        total_frames = (
            int(round(duration_s * sync_fps))
            if duration_s > 0.0
            else min(b_spec.total_frames, a_spec.total_frames)
        )
        audio_side = "after" if a_spec.has_audio else ("before" if b_spec.has_audio else "none")
        timeline = VideoTimeline(
            before=b_spec,
            after=a_spec,
            sync_fps_str=sync_fps_str,
            sync_fps=sync_fps,
            duration_s=duration_s,
            total_frames=max(1, total_frames),
            duration_mismatch=duration_mismatch,
            fps_mismatch=fps_mismatch,
            audio_side=audio_side,  # type: ignore[arg-type]
        )

        before_stream = FfmpegVideoStream(
            ffmpeg_path, b_spec, sync_fps_str=sync_fps_str, has_zscale=has_zscale
        )
        after_stream = FfmpegVideoStream(
            ffmpeg_path, a_spec, sync_fps_str=sync_fps_str, has_zscale=has_zscale
        )
        audio_fmt = AudioStreamFormat()
        audio_stream: FfmpegAudioStream | None = None
        if audio_side == "after":
            audio_stream = FfmpegAudioStream(ffmpeg_path, after_path, fmt=audio_fmt)
        elif audio_side == "before":
            audio_stream = FfmpegAudioStream(ffmpeg_path, before_path, fmt=audio_fmt)

        try:
            init_b = before_stream.start_at_frame(0)
            init_a = after_stream.start_at_frame(0)
            if init_b is None or init_a is None:
                err = (
                    before_stream.last_error()
                    or after_stream.last_error()
                    or "Failed to decode initial video frames"
                )
                raise DomainError(err, code="video_decode_error")
            if audio_stream is not None:
                audio_stream.start_at_time(0.0)
        except Exception:
            before_stream.close()
            after_stream.close()
            if audio_stream is not None:
                audio_stream.close()
            raise

        controller = VideoPlaybackController(
            timeline,
            before_stream,
            after_stream=after_stream,
            audio_stream=audio_stream,
            audio_sink=audio_sink,
            audio_format=audio_fmt,
            initial_before=init_b,
            initial_after=init_a,
        )
        session = CompareSession(
            entry_kind=entry_kind,
            before=CompareSource(
                label=before_path.name,
                path=str(before_path),
                file_size_bytes=_file_size(before_path),
                width=b_spec.orig_width,
                height=b_spec.orig_height,
                format_name="video",
                bit_depth=b_spec.bit_depth,
                is_animated=True,
            ),
            after=CompareSource(
                label=after_path.name,
                path=str(after_path),
                file_size_bytes=_file_size(after_path),
                width=a_spec.orig_width,
                height=a_spec.orig_height,
                format_name="video",
                bit_depth=a_spec.bit_depth,
                is_animated=True,
            ),
            metrics=metrics,
            before_downsampled=b_spec.downsampled,
            after_downsampled=a_spec.downsampled,
            video_timeline=timeline,
            is_single_view=False,
            hdr_tonemap_missing=bool((b_spec.is_hdr or a_spec.is_hdr) and not has_zscale),
        )
        pair = CompareLoadedPair(
            session=session,
            before_frame=init_b.frame,
            after_frame=init_a.frame,
            video_controller=controller,
        )
        return self._replace_active_video(pair)

    def open_video_task(
        self,
        task: VideoTask,
        *,
        model_name: str = "",
        audio_sink: AudioSinkProtocol | None = None,
    ) -> CompareLoadedPair:
        """Open a completed ``VideoTask`` in dual-video synchronized compare mode."""
        metrics = CompareMetrics(model_name=model_name) if model_name else None
        return self._build_video_pair_session(
            entry_kind=CompareEntryKind.VIDEO_TASK,
            before_path=Path(task.src_path),
            after_path=Path(task.dst_path),
            metrics=metrics,
            audio_sink=audio_sink,
        )

    def open_video_pair(
        self,
        before_path: str | Path,
        after_path: str | Path,
        *,
        audio_sink: AudioSinkProtocol | None = None,
    ) -> CompareLoadedPair:
        """Open two arbitrary local videos for synchronized split-screen comparison."""
        return self._build_video_pair_session(
            entry_kind=CompareEntryKind.VIDEO_MANUAL_PAIR,
            before_path=Path(before_path),
            after_path=Path(after_path),
            metrics=None,
            audio_sink=audio_sink,
        )

    def open_single_video(
        self,
        video_path: str | Path,
        *,
        title: str = "",
        audio_sink: AudioSinkProtocol | None = None,
        prefer_libmpv: bool = True,
    ) -> CompareLoadedPair:
        """Open a single video using ``libmpv`` (4K120) if available, else FFmpeg pipe."""
        path = Path(video_path)
        if not path.is_file():
            raise DomainError(f"Video file does not exist: {path}", code="file_not_found")
        label = title.strip() or path.name
        settings = self._config_store.get_settings()

        if prefer_libmpv:
            mpv_info = self._mpv_locator(settings.libmpv_path.strip())
            if mpv_info.available and mpv_info.library_path:
                spec: VideoPlaybackSpec | None = None
                if self._media_gateway is not None:
                    try:
                        ffmpeg_path, ffprobe_path, _ = self._require_ffmpeg_caps()
                        probe = self._media_gateway.probe_video_fast(
                            ffmpeg_path, path, ffprobe_path=ffprobe_path
                        )
                        spec = _spec_from_probe(path, probe)
                    except Exception:
                        spec = None
                if spec is None:
                    spec = VideoPlaybackSpec(
                        path=str(path),
                        orig_width=0,
                        orig_height=0,
                        preview_width=0,
                        preview_height=0,
                        fps=0.0,
                        fps_str="0/1",
                        duration_s=0.0,
                        total_frames=0,
                    )
                timeline = VideoTimeline(
                    before=spec,
                    after=None,
                    sync_fps_str=spec.fps_str or "24/1",
                    sync_fps=spec.fps,
                    duration_s=spec.duration_s,
                    total_frames=spec.total_frames,
                    audio_side="before" if spec.has_audio else "none",
                )
                session = CompareSession(
                    entry_kind=CompareEntryKind.VIDEO_SINGLE,
                    before=CompareSource(
                        label=label,
                        path=str(path),
                        file_size_bytes=_file_size(path),
                        width=spec.orig_width,
                        height=spec.orig_height,
                        format_name="video",
                        bit_depth=spec.bit_depth,
                        is_animated=True,
                    ),
                    after=CompareSource.empty(),
                    video_timeline=timeline,
                    is_single_view=True,
                    single_engine=SingleVideoEngineKind.LIBMPV,
                )
                pair = CompareLoadedPair(
                    session=session,
                    before_frame=_empty_frame(),
                    after_frame=_empty_frame(),
                    libmpv_library_path=mpv_info.library_path,
                )
                return self._replace_active_video(pair)

        # Fallback: single-video playback via external FFmpeg pipe + CompareCanvas.
        ffmpeg_path, ffprobe_path, has_zscale = self._require_ffmpeg_caps()
        assert self._media_gateway is not None
        probe = self._media_gateway.probe_video_fast(ffmpeg_path, path, ffprobe_path=ffprobe_path)
        spec = _spec_from_probe(path, probe)
        sync_fps_str, sync_fps = clamp_compare_sync_fps(spec.fps_str, spec.fps)
        total_frames = (
            int(round(spec.duration_s * sync_fps)) if spec.duration_s > 0.0 else spec.total_frames
        )
        audio_side = "before" if spec.has_audio else "none"
        timeline = VideoTimeline(
            before=spec,
            after=None,
            sync_fps_str=sync_fps_str,
            sync_fps=sync_fps,
            duration_s=spec.duration_s,
            total_frames=max(1, total_frames),
            audio_side=audio_side,  # type: ignore[arg-type]
        )
        before_stream = FfmpegVideoStream(
            ffmpeg_path, spec, sync_fps_str=sync_fps_str, has_zscale=has_zscale
        )
        audio_fmt = AudioStreamFormat()
        audio_stream = (
            FfmpegAudioStream(ffmpeg_path, path, fmt=audio_fmt) if spec.has_audio else None
        )
        try:
            init_b = before_stream.start_at_frame(0)
            if init_b is None:
                raise DomainError(
                    before_stream.last_error() or "Failed to decode initial video frame",
                    code="video_decode_error",
                )
            if audio_stream is not None:
                audio_stream.start_at_time(0.0)
        except Exception:
            before_stream.close()
            if audio_stream is not None:
                audio_stream.close()
            raise

        controller = VideoPlaybackController(
            timeline,
            before_stream,
            after_stream=None,
            audio_stream=audio_stream,
            audio_sink=audio_sink,
            audio_format=audio_fmt,
            initial_before=init_b,
            initial_after=None,
        )
        session = CompareSession(
            entry_kind=CompareEntryKind.VIDEO_SINGLE,
            before=CompareSource(
                label=label,
                path=str(path),
                file_size_bytes=_file_size(path),
                width=spec.orig_width,
                height=spec.orig_height,
                format_name="video",
                bit_depth=spec.bit_depth,
                is_animated=True,
            ),
            after=CompareSource.empty(),
            before_downsampled=spec.downsampled,
            video_timeline=timeline,
            is_single_view=True,
            single_engine=SingleVideoEngineKind.FFMPEG_PIPE,
            hdr_tonemap_missing=bool(spec.is_hdr and not has_zscale),
        )
        pair = CompareLoadedPair(
            session=session,
            before_frame=init_b.frame,
            after_frame=_empty_frame(),
            video_controller=controller,
        )
        return self._replace_active_video(pair)
