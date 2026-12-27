"""Environment health diagnostics service for Models, FFmpeg, and Compute Device."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.domain.jobs import FfmpegCapabilities
from sr_gui.domain.models import (
    DependencyCheckResult,
    EnvironmentHealthReport,
    HealthStatus,
)
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.mpv_loader import MpvLibraryInfo, probe_libmpv
from sr_gui.infra.sr_adapter import EngineState, SrEngineAdapter
from sr_gui.version import MODELS_REPO_URL


class EnvironmentHealthService:
    """Asynchronous diagnostics aggregating Models, FFmpeg, Device, and optional libmpv health."""

    def __init__(
        self,
        config_store: ConfigStore,
        model_catalog: ModelCatalogService,
        media_gateway: MediaCodecGateway,
        engine_adapter: SrEngineAdapter,
        *,
        mpv_locator: Callable[[str], MpvLibraryInfo] = probe_libmpv,
    ) -> None:
        self._config_store = config_store
        self._model_catalog = model_catalog
        self._media_gateway = media_gateway
        self._engine_adapter = engine_adapter
        self._mpv_locator = mpv_locator
        self._lock = threading.Lock()
        self._last_report: EnvironmentHealthReport | None = None
        self._last_ffmpeg_caps: FfmpegCapabilities | None = None
        self._last_mpv_info: MpvLibraryInfo | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sr-health")

    @property
    def last_report(self) -> EnvironmentHealthReport | None:
        """Return the most recently computed health report."""
        with self._lock:
            return self._last_report

    @property
    def last_ffmpeg_capabilities(self) -> FfmpegCapabilities | None:
        """Return the cached ``FfmpegCapabilities`` from the latest check."""
        with self._lock:
            return self._last_ffmpeg_caps

    @property
    def last_libmpv_info(self) -> MpvLibraryInfo | None:
        """Return the cached ``MpvLibraryInfo`` from the latest check."""
        with self._lock:
            return self._last_mpv_info

    @property
    def available_gpus(self) -> tuple[str, ...]:
        """Return detected GPU names from the initialized engine adapter."""
        return self._engine_adapter.available_gpus

    def _check_models(self) -> DependencyCheckResult:
        snap = self._model_catalog.refresh()
        total_ready = snap.ready_builtin_count + snap.ready_custom_count
        if total_ready > 0:
            summary = (
                f"{snap.ready_builtin_count}/{snap.total_builtin_count} built-in"
                f", {snap.ready_custom_count} custom ready"
            )
            return DependencyCheckResult(
                name="models",
                status=HealthStatus.OK,
                summary=summary,
                code="models_ready",
                params=(
                    str(snap.ready_builtin_count),
                    str(snap.total_builtin_count),
                    str(snap.ready_custom_count),
                ),
            )
        if snap.nested_dir_hint:
            return DependencyCheckResult(
                name="models",
                status=HealthStatus.WARN,
                summary="Nested models directory detected",
                details=snap.nested_dir_hint,
                hint=f"Point models_dir to {snap.nested_dir_hint}",
                code="models_nested",
                params=(snap.nested_dir_hint,),
            )
        return DependencyCheckResult(
            name="models",
            status=HealthStatus.MISSING,
            summary="No valid models found",
            hint=f"Download models from {MODELS_REPO_URL}",
            code="models_missing",
        )

    def _check_ffmpeg(self) -> tuple[DependencyCheckResult, FfmpegCapabilities]:
        settings = self._config_store.get_settings()
        target = settings.ffmpeg_dir.strip() or None
        caps = self._media_gateway.probe_ffmpeg_capabilities(target)
        if not caps.available:
            return (
                DependencyCheckResult(
                    name="ffmpeg",
                    status=HealthStatus.MISSING,
                    summary="FFmpeg not found",
                    details=caps.error,
                    hint="Configure ffmpeg_dir in Settings to enable video super-resolution.",
                    code="ffmpeg_missing",
                ),
                caps,
            )
        if not caps.ffprobe_path:
            return (
                DependencyCheckResult(
                    name="ffmpeg",
                    status=HealthStatus.WARN,
                    summary="FFmpeg found, ffprobe missing",
                    details=caps.ffmpeg_path,
                    hint="Provide ffprobe alongside ffmpeg for segmented video super-resolution.",
                    code="ffmpeg_no_ffprobe",
                ),
                caps,
            )
        hw = ", ".join(caps.hw_encoders) if caps.hw_encoders else "software only"
        ver = caps.version or "ready"
        return (
            DependencyCheckResult(
                name="ffmpeg",
                status=HealthStatus.OK,
                summary=f"FFmpeg {ver} ({hw})",
                details=caps.ffmpeg_path,
                code="ffmpeg_ready",
                params=(ver, hw),
            ),
            caps,
        )

    def _check_device(self) -> DependencyCheckResult:
        state = self._engine_adapter.state
        backend = self._engine_adapter.backend_info
        if state == EngineState.FAILED:
            return DependencyCheckResult(
                name="device",
                status=HealthStatus.MISSING,
                summary="Compute engine failed",
                details=self._engine_adapter.last_error,
                hint="Restart the application or switch to CPU mode in Settings.",
                code="device_failed",
            )
        if backend is None:
            return DependencyCheckResult(
                name="device",
                status=HealthStatus.WARN,
                summary="Engine not initialized",
                code="device_uninitialized",
            )
        if backend.is_llvmpipe:
            return DependencyCheckResult(
                name="device",
                status=HealthStatus.WARN,
                summary=f"Software Vulkan ({backend.device_name})",
                hint="GPU acceleration is unavailable; rendering falls back to llvmpipe.",
                code="device_llvmpipe",
                params=(backend.device_name,),
            )
        if backend.is_cpu:
            return DependencyCheckResult(
                name="device",
                status=HealthStatus.WARN,
                summary=f"CPU mode ({backend.cpu_threads} threads)",
                hint="Running on CPU backend.",
                code="device_cpu",
                params=(str(backend.cpu_threads),),
            )
        return DependencyCheckResult(
            name="device",
            status=HealthStatus.OK,
            summary=backend.device_name,
            code="device_gpu",
            params=(backend.device_name,),
        )

    def _check_libmpv(self) -> tuple[DependencyCheckResult, MpvLibraryInfo]:
        settings = self._config_store.get_settings()
        configured = settings.libmpv_path.strip()
        info = self._mpv_locator(configured)
        if info.available:
            return (
                DependencyCheckResult(
                    name="libmpv",
                    status=HealthStatus.OK,
                    summary="libmpv ready (4K120 hardware playback)",
                    details=info.library_path,
                    code="libmpv_ready",
                ),
                info,
            )
        if configured:
            return (
                DependencyCheckResult(
                    name="libmpv",
                    status=HealthStatus.WARN,
                    summary="Configured libmpv could not be loaded",
                    details=info.error or configured,
                    hint="Verify the libmpv library path in Settings or leave blank to auto-detect",
                    code="libmpv_invalid",
                    params=(info.error or configured,),
                ),
                info,
            )
        return (
            DependencyCheckResult(
                name="libmpv",
                status=HealthStatus.MISSING,
                summary="libmpv not detected (FFmpeg preview fallback active)",
                hint="Optional: configure libmpv in Settings for 4K120 single-video playback.",
                code="libmpv_optional",
            ),
            info,
        )

    def check(self) -> EnvironmentHealthReport:
        """Synchronously evaluate all dependencies and cache the result."""
        models = self._check_models()
        ffmpeg, caps = self._check_ffmpeg()
        device = self._check_device()
        libmpv, mpv_info = self._check_libmpv()

        engine_active = self._engine_adapter.state in (EngineState.READY, EngineState.BUSY)
        image_ready = (
            models.status == HealthStatus.OK
            and device.status != HealthStatus.MISSING
            and engine_active
        )
        video_ready = image_ready and ffmpeg.status == HealthStatus.OK

        report = EnvironmentHealthReport(
            models=models,
            ffmpeg=ffmpeg,
            device=device,
            image_sr_ready=image_ready,
            video_sr_ready=video_ready,
            libmpv=libmpv,
        )
        with self._lock:
            self._last_report = report
            self._last_ffmpeg_caps = caps
            self._last_mpv_info = mpv_info
        return report

    def check_async(
        self,
        on_complete: Callable[[EnvironmentHealthReport], None] | None = None,
    ) -> Future[EnvironmentHealthReport]:
        """Run ``check()`` on a background thread and optionally invoke ``on_complete``."""

        def _worker() -> EnvironmentHealthReport:
            report = self.check()
            if on_complete is not None:
                on_complete(report)
            return report

        return self._executor.submit(_worker)

    def shutdown(self) -> None:
        """Shut down the background health-check executor."""
        self._executor.shutdown(wait=True)
