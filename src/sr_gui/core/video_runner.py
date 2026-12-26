"""Segmented video batch runner with dynamic disk pre-flight (zero sr_vulkan imports)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sr_gui.core.config_store import ConfigStore
from sr_gui.domain.errors import (
    DeviceLostError,
    FfprobeMissingError,
    ManifestChangedError,
    OutputConflictError,
    SubtitleIncompatibleError,
    TaskAbortedError,
    VfrConfirmError,
)
from sr_gui.domain.jobs import (
    FfmpegCapabilities,
    VideoControlHandle,
    VideoFrameRateStatus,
    VideoProgressReport,
    VideoSegmentReport,
    VideoTask,
    VideoTaskParams,
    VideoTaskStatus,
    default_video_encoder_for_container,
    get_codec_bpp_factor,
    resolve_video_quality_defaults,
)
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.sr_adapter import SrEngineAdapter

logger = logging.getLogger("sr_gui.core.video_runner")

MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety floor

DiskUsageFn = Callable[[Path], int]
SamePartitionFn = Callable[[Path, Path], bool]
VideoTaskUpdateCallback = Callable[[VideoTask], None]
VideoProgressCallback = Callable[[VideoProgressReport], None]


@dataclass(frozen=True)
class DiskPreflightResult:
    """Result of the unified same/cross-partition video disk space pre-flight check."""

    ok: bool
    same_partition: bool
    estimated_output_bytes: int
    projected_total_bytes: int
    remaining_output_bytes: int
    work_required_bytes: int
    work_free_bytes: int
    output_required_bytes: int
    output_free_bytes: int
    message: str = ""


def _default_disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def _default_same_partition(path_a: Path, path_b: Path) -> bool:
    probe_a = path_a
    while not probe_a.exists() and probe_a.parent != probe_a:
        probe_a = probe_a.parent
    probe_b = path_b
    while not probe_b.exists() and probe_b.parent != probe_b:
        probe_b = probe_b.parent
    if os.name == "nt":
        return os.path.splitdrive(os.path.abspath(probe_a))[0].lower() == (
            os.path.splitdrive(os.path.abspath(probe_b))[0].lower()
        )
    return os.stat(probe_a).st_dev == os.stat(probe_b).st_dev


def _resolve_output_dimensions(
    in_w: int,
    in_h: int,
    params: VideoTaskParams,
) -> tuple[int, int]:
    if params.width > 0 and params.height > 0:
        out_w, out_h = int(params.width), int(params.height)
    else:
        scale = params.scale if params.scale > 0 else 2.0
        out_w = max(1, int(round(in_w * scale)))
        out_h = max(1, int(round(in_h * scale)))
    if params.even_dimensions:
        out_w = out_w + (out_w % 2)
        out_h = out_h + (out_h % 2)
    return out_w, out_h


def _read_manifest_disk_stats(work_dir: Path) -> tuple[int, int]:
    """Return ``(committed_bytes, done_frames)`` from ``manifest.json`` if present."""
    manifest_path = work_dir / "manifest.json"
    if not manifest_path.is_file():
        return 0, 0
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        segments = raw.get("segments")
        if not isinstance(segments, list):
            return 0, 0
        committed_bytes = 0
        done_frames = 0
        for seg in segments:
            if isinstance(seg, dict) and seg.get("status") == "done":
                committed_bytes += max(0, int(seg.get("bytes", 0) or 0))
                done_frames += max(0, int(seg.get("actual_frames", 0) or 0))
        return committed_bytes, done_frames
    except Exception:
        return 0, 0


def estimate_video_disk_requirements(
    *,
    source_size_bytes: int,
    in_w: int,
    in_h: int,
    out_w: int,
    out_h: int,
    fps: float,
    duration_s: float,
    total_frames: int,
    vcodec: str,
    params: VideoTaskParams,
    work_dir: Path,
    output_dir: Path,
    done_frames: int = 0,
    committed_segment_bytes: int = 0,
    disk_usage_fn: DiskUsageFn | None = None,
    same_partition_fn: SamePartitionFn | None = None,
) -> DiskPreflightResult:
    """Evaluate disk space using the unified §4.3 formula with resume correction."""
    in_area = max(1, in_w * in_h)
    out_area = max(1, out_w * out_h)
    area_scale = out_area / float(in_area)

    bpp_factor = get_codec_bpp_factor(vcodec, params.quality_preset)
    if duration_s > 0.0 and fps > 0.0:
        bitrate_est = int(out_w * out_h * fps * duration_s * bpp_factor / 8.0)
        estimated_output = max(int(source_size_bytes * area_scale), bitrate_est)
    else:
        estimated_output = int(source_size_bytes * area_scale * 2.0)

    if done_frames > 0 and committed_segment_bytes > 0:
        ratio = done_frames / float(max(1, total_frames))
        projected_total = max(estimated_output, int(committed_segment_bytes / max(ratio, 1e-6)))
    else:
        projected_total = estimated_output

    remaining_output = max(0, projected_total - committed_segment_bytes)

    usage = disk_usage_fn or _default_disk_free_bytes
    same_part_check = same_partition_fn or _default_same_partition
    same_part = bool(same_part_check(work_dir, output_dir))

    work_free = int(usage(work_dir))
    output_free = work_free if same_part else int(usage(output_dir))

    if same_part:
        required = max(MIN_FREE_BYTES, int(1.1 * remaining_output + 1.1 * projected_total))
        ok = work_free >= required
        message = (
            ""
            if ok
            else (
                f"Insufficient disk space: need {required / (1024**3):.2f} GiB, "
                f"available {work_free / (1024**3):.2f} GiB"
            )
        )
        return DiskPreflightResult(
            ok=ok,
            same_partition=True,
            estimated_output_bytes=estimated_output,
            projected_total_bytes=projected_total,
            remaining_output_bytes=remaining_output,
            work_required_bytes=required,
            work_free_bytes=work_free,
            output_required_bytes=required,
            output_free_bytes=output_free,
            message=message,
        )

    work_required = max(MIN_FREE_BYTES, int(1.1 * remaining_output))
    output_required = max(MIN_FREE_BYTES, int(1.1 * projected_total))
    ok = work_free >= work_required and output_free >= output_required
    shortfalls: list[str] = []
    if work_free < work_required:
        shortfalls.append(
            f"work_dir needs {work_required / (1024**3):.2f} GiB "
            f"(available {work_free / (1024**3):.2f} GiB)"
        )
    if output_free < output_required:
        shortfalls.append(
            f"output_dir needs {output_required / (1024**3):.2f} GiB "
            f"(available {output_free / (1024**3):.2f} GiB)"
        )
    return DiskPreflightResult(
        ok=ok,
        same_partition=False,
        estimated_output_bytes=estimated_output,
        projected_total_bytes=projected_total,
        remaining_output_bytes=remaining_output,
        work_required_bytes=work_required,
        work_free_bytes=work_free,
        output_required_bytes=output_required,
        output_free_bytes=output_free,
        message="; ".join(shortfalls),
    )


class VideoBatchRunner:
    """Orchestrates segmented video super-resolution and work-dir cleanup."""

    def __init__(
        self,
        repository: JobRepository,
        engine_adapter: SrEngineAdapter,
        media_gateway: MediaCodecGateway,
        config_store: ConfigStore,
        *,
        disk_usage_fn: DiskUsageFn | None = None,
        same_partition_fn: SamePartitionFn | None = None,
    ) -> None:
        self._repository = repository
        self._engine_adapter = engine_adapter
        self._media_gateway = media_gateway
        self._config_store = config_store
        self._disk_usage_fn = disk_usage_fn
        self._same_partition_fn = same_partition_fn
        self._ctrl_lock = threading.Lock()
        self._active_controller: VideoControlHandle | None = None

    def create_task(
        self,
        *,
        task_id: str,
        name: str,
        src_path: str | Path,
        dst_path: str | Path,
        model_key: str,
        tta: bool,
        params: VideoTaskParams,
        allow_vfr_to_cfr: bool = False,
    ) -> VideoTask:
        """Create and persist a ``VideoTask`` with a fixed absolute ``work_dir``."""
        work_root = self._config_store.effective_video_work_dir()
        work_dir = str((work_root / task_id).resolve())
        task = VideoTask(
            id=task_id,
            name=name,
            src_path=str(src_path),
            dst_path=str(dst_path),
            work_dir=work_dir,
            model_key=model_key,
            tta=tta,
            params=params,
            status=VideoTaskStatus.QUEUED,
            allow_vfr_to_cfr=allow_vfr_to_cfr,
        )
        return self._repository.create_video_task(task)

    def request_pause(self) -> None:
        """Request graceful segment-seal pause on the active video task."""
        with self._ctrl_lock:
            ctrl = self._active_controller
        if ctrl is not None:
            ctrl.request_graceful_stop()

    def request_cancel(self) -> None:
        """Request immediate cancellation on the active video task."""
        with self._ctrl_lock:
            ctrl = self._active_controller
        if ctrl is not None:
            ctrl.cancel()

    def _emit_task(self, task_id: str, callback: VideoTaskUpdateCallback | None) -> None:
        if callback is None:
            return
        task = self._repository.get_video_task(task_id)
        if task is not None:
            callback(task)

    def run_task(
        self,
        task: VideoTask,
        *,
        model_index: int,
        model_identity: str,
        ffmpeg_caps: FfmpegCapabilities,
        on_task_updated: VideoTaskUpdateCallback | None = None,
        on_progress: VideoProgressCallback | None = None,
    ) -> VideoTaskStatus:
        """Execute one segmented ``VideoTask`` and return its resulting status."""
        if not ffmpeg_caps.available or not ffmpeg_caps.ffmpeg_path:
            self._repository.update_video_task(
                task.id,
                status=VideoTaskStatus.PAUSED,
                error_msg="FFmpeg is not configured or unavailable",
            )
            self._emit_task(task.id, on_task_updated)
            return VideoTaskStatus.PAUSED

        work_dir_path = Path(task.work_dir)
        controller = self._engine_adapter.create_video_controller()
        with self._ctrl_lock:
            self._active_controller = controller

        def _should_abort_probe() -> bool:
            return controller.is_cancelled or controller.is_graceful_stop

        def _finish_early_abort() -> VideoTaskStatus:
            _, latest_manifest_frames = _read_manifest_disk_stats(work_dir_path)
            kept_frames = max(task.done_frames, latest_manifest_frames)
            if controller.is_cancelled:
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.CANCELLED,
                    done_frames=kept_frames,
                    error_msg="",
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.CANCELLED
            self._repository.update_video_task(
                task.id,
                status=VideoTaskStatus.PAUSED,
                done_frames=kept_frames,
                error_msg="",
            )
            self._emit_task(task.id, on_task_updated)
            return VideoTaskStatus.PAUSED

        try:
            self._repository.update_video_task(
                task.id, status=VideoTaskStatus.PROBING, error_msg=""
            )
            self._emit_task(task.id, on_task_updated)

            if _should_abort_probe():
                return _finish_early_abort()

            try:
                probe = self._media_gateway.probe_video(
                    ffmpeg_caps.ffmpeg_path,
                    task.src_path,
                    ffprobe_path=ffmpeg_caps.ffprobe_path or None,
                    should_abort=_should_abort_probe,
                )
            except TaskAbortedError:
                return _finish_early_abort()
            except FfprobeMissingError as exc:
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.PAUSED,
                    error_msg=str(exc),
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.PAUSED
            except Exception as exc:
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.FAILED,
                    error_msg=str(exc),
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.FAILED

            probed_vfr_status = (
                VideoFrameRateStatus.VFR
                if probe.is_vfr
                else (
                    VideoFrameRateStatus.INCOMPLETE
                    if probe.vfr_scan_incomplete
                    else VideoFrameRateStatus.CFR
                )
            )
            if _should_abort_probe():
                self._repository.update_video_task(
                    task.id,
                    is_vfr=probe.is_vfr,
                    vfr_status=probed_vfr_status,
                    total_frames=probe.total_frames,
                )
                return _finish_early_abort()

            params = task.params
            high_bit_depth = params.bit_depth in ("10", "16") or (
                params.bit_depth == "auto" and probe.bit_depth > 8 and params.hdr_mode != "sdr"
            )
            effective_vcodec = params.vcodec or default_video_encoder_for_container(
                params.container,
                high_bit_depth=high_bit_depth,
            )
            preset_defaults = resolve_video_quality_defaults(
                effective_vcodec, params.quality_preset
            )
            effective_crf = (
                params.quality_value
                if params.quality_value is not None
                else preset_defaults.quality_value
            )
            effective_preset = (
                params.preset if params.preset is not None else preset_defaults.preset
            )

            src_file = Path(task.src_path)
            source_size = src_file.stat().st_size if src_file.is_file() else 0
            out_w, out_h = _resolve_output_dimensions(probe.width, probe.height, params)
            output_dir_path = Path(task.dst_path).parent
            committed_bytes, manifest_done_frames = _read_manifest_disk_stats(work_dir_path)

            preflight = estimate_video_disk_requirements(
                source_size_bytes=source_size,
                in_w=probe.width,
                in_h=probe.height,
                out_w=out_w,
                out_h=out_h,
                fps=probe.fps,
                duration_s=probe.duration,
                total_frames=probe.total_frames,
                vcodec=effective_vcodec,
                params=params,
                work_dir=work_dir_path,
                output_dir=output_dir_path,
                done_frames=manifest_done_frames or task.done_frames,
                committed_segment_bytes=committed_bytes,
                disk_usage_fn=self._disk_usage_fn,
                same_partition_fn=self._same_partition_fn,
            )
            self._repository.update_video_task(
                task.id,
                is_vfr=probe.is_vfr,
                vfr_status=probed_vfr_status,
                total_frames=probe.total_frames,
            )
            if _should_abort_probe():
                return _finish_early_abort()
            if not preflight.ok:
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.PAUSED,
                    error_msg=preflight.message,
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.PAUSED

            committed_segments_state = {
                "frames": manifest_done_frames,
                "segments": task.done_segments,
            }

            def _on_segment(seg: VideoSegmentReport) -> None:
                committed_segments_state["segments"] = max(
                    committed_segments_state["segments"], seg.index + 1
                )
                committed_segments_state["frames"] = max(
                    committed_segments_state["frames"], seg.start_frame + seg.actual_frames
                )
                self._repository.update_video_task(
                    task.id,
                    done_segments=committed_segments_state["segments"],
                    done_frames=committed_segments_state["frames"],
                )
                self._emit_task(task.id, on_task_updated)

            def _on_progress(report: VideoProgressReport) -> None:
                if report.stage == "concatenating":
                    self._repository.update_video_task(
                        task.id,
                        status=VideoTaskStatus.CONCATENATING,
                        total_frames=report.total_frames or probe.total_frames,
                        done_frames=report.frames,
                        total_segments=report.total_segments,
                        elapsed_s=report.elapsed,
                    )
                    self._emit_task(task.id, on_task_updated)
                if on_progress is not None:
                    on_progress(report)

            if _should_abort_probe():
                return _finish_early_abort()

            self._repository.update_video_task(task.id, status=VideoTaskStatus.RUNNING)
            self._emit_task(task.id, on_task_updated)

            try:
                result = self._engine_adapter.upscale_video_segmented(
                    ffmpeg_caps.ffmpeg_path,
                    task.src_path,
                    task.dst_path,
                    task.work_dir,
                    model_index,
                    scale=params.scale,
                    width=params.width,
                    height=params.height,
                    tile_size=params.tile_size,
                    bit_depth=params.bit_depth,
                    vcodec=effective_vcodec,
                    crf=effective_crf,
                    preset=effective_preset,
                    pix_fmt=params.pix_fmt,
                    copy_audio=params.copy_audio,
                    audio_codec=params.audio_codec,
                    copy_subtitles=params.copy_subtitles,
                    subtitle_policy=params.subtitle_policy,
                    hdr_mode=params.hdr_mode,
                    even_dimensions=params.even_dimensions,
                    segment_seconds=params.segment_seconds,
                    allow_vfr_to_cfr=task.allow_vfr_to_cfr,
                    resume=True,
                    model_identity=model_identity,
                    ffprobe_path=ffmpeg_caps.ffprobe_path or None,
                    preprobed_info=probe,
                    has_zscale=ffmpeg_caps.has_zscale,
                    progress_callback=_on_progress,
                    on_segment_committed=_on_segment,
                    controller=controller,
                )
            except DeviceLostError as exc:
                logger.error("Video task %s paused after Vulkan device_lost: %s", task.id, exc)
                self._engine_adapter.mark_failed(str(exc))
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.PAUSED,
                    error_msg=str(exc),
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.PAUSED
            except (
                FfprobeMissingError,
                VfrConfirmError,
                SubtitleIncompatibleError,
                ManifestChangedError,
                OutputConflictError,
            ) as exc:
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.PAUSED,
                    error_msg=str(exc),
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.PAUSED
            except Exception as exc:
                logger.exception("Video task %s failed: %s", task.id, exc)
                self._repository.update_video_task(
                    task.id,
                    status=VideoTaskStatus.FAILED,
                    error_msg=str(exc),
                )
                self._emit_task(task.id, on_task_updated)
                return VideoTaskStatus.FAILED
        finally:
            with self._ctrl_lock:
                self._active_controller = None

        if result.cancelled:
            _, latest_manifest_frames = _read_manifest_disk_stats(work_dir_path)
            self._repository.update_video_task(
                task.id,
                status=VideoTaskStatus.CANCELLED,
                done_frames=max(result.frames, latest_manifest_frames),
                elapsed_s=result.tick,
            )
            self._emit_task(task.id, on_task_updated)
            return VideoTaskStatus.CANCELLED

        if result.paused:
            _, latest_manifest_frames = _read_manifest_disk_stats(work_dir_path)
            self._repository.update_video_task(
                task.id,
                status=VideoTaskStatus.PAUSED,
                done_frames=max(result.frames, latest_manifest_frames),
                elapsed_s=result.tick,
            )
            self._emit_task(task.id, on_task_updated)
            return VideoTaskStatus.PAUSED

        # Normal completion: remove temporary segment directory.
        self._remove_dir_safe(work_dir_path)
        self._repository.update_video_task(
            task.id,
            status=VideoTaskStatus.COMPLETED,
            total_frames=result.total_frames or result.frames,
            done_frames=result.frames,
            elapsed_s=result.tick,
            error_msg="",
        )
        self._emit_task(task.id, on_task_updated)
        return VideoTaskStatus.COMPLETED

    @staticmethod
    def _remove_dir_safe(path: Path) -> bool:
        if not path.exists():
            return False
        try:
            shutil.rmtree(path)
            return True
        except OSError as exc:
            logger.warning("Failed to remove video work directory %s: %s", path, exc)
            return False

    def cleanup_task_work_dir(self, task_id: str) -> bool:
        """Delete the temporary segment directory associated with ``task_id``."""
        task = self._repository.get_video_task(task_id)
        if task is None:
            return False
        return self._remove_dir_safe(Path(task.work_dir))

    def cleanup_orphan_work_dirs(self, work_root: Path | None = None) -> list[Path]:
        """Remove subdirectories under ``work_root`` with no matching video task row."""
        root = work_root or self._config_store.effective_video_work_dir()
        if not root.is_dir():
            return []
        known_dirs = {
            os.path.normcase(os.path.normpath(os.path.realpath(t.work_dir)))
            for t in self._repository.list_video_tasks()
        }
        removed: list[Path] = []
        for entry in list(root.iterdir()):
            if not entry.is_dir():
                continue
            resolved = os.path.normcase(os.path.normpath(os.path.realpath(str(entry))))
            if resolved not in known_dirs and self._remove_dir_safe(entry):
                removed.append(entry)
        return removed
