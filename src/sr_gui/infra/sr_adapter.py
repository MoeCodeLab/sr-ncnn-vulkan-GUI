"""Stateful inference adapter wrapping ``sr_vulkan`` (allowed import site 1/3)."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

from sr_gui.domain.errors import (
    DeviceLostError,
    EngineBusyError,
    EngineNotReadyError,
    FfprobeMissingError,
    ManifestChangedError,
    OutputConflictError,
    SubtitleIncompatibleError,
    VfrConfirmError,
)
from sr_gui.domain.jobs import (
    ProcessImageResult,
    VideoControlHandle,
    VideoProbeInfo,
    VideoProgressReport,
    VideoRunResult,
    VideoSegmentReport,
)
from sr_gui.domain.models import (
    VALID_ENGINES,
    CustomModelSpec,
    DeviceBackendInfo,
    EngineInitConfig,
    EngineType,
    LogicalModelKey,
    ModelSpec,
)

logger = logging.getLogger("sr_gui.infra.sr_adapter")


class EngineState(str, Enum):
    """Lifecycle states of the in-process ``sr-vulkan`` engine adapter."""

    UNINITIALIZED = "UNINITIALIZED"
    READY = "READY"
    BUSY = "BUSY"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


def _load_default_sr_modules() -> tuple[Any, Any]:
    from sr_vulkan import sr_vulkan as sr_native

    from sr_gui.infra import video_pipeline

    return sr_native, video_pipeline


def _validate_syncgap(syncgap: int) -> int:
    value = int(syncgap)
    if value < 1 or value > 3:
        raise ValueError(f"realcugan_syncgap must be in 1..3, got {value}")
    return value


def _map_load_result(raw: dict[str, Any] | None, fallback_error: str = "") -> ProcessImageResult:
    if raw is None:
        return ProcessImageResult(
            data=None,
            error=fallback_error or "sr_vulkan returned None",
            error_code="invalid_arg",
        )
    data = raw.get("data")
    err = str(raw.get("error", "") or "")
    err_code = str(
        raw.get("errorCode", "") or ("ok" if data is not None and not err else "io_error")
    )
    return ProcessImageResult(
        data=bytes(data) if data is not None else None,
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


class _VideoControllerAdapter:
    """Adapter exposing ``VideoTaskController`` via ``VideoControlHandle``."""

    def __init__(self, raw_controller: Any) -> None:
        self.raw_controller = raw_controller

    @property
    def is_cancelled(self) -> bool:
        return bool(self.raw_controller.is_cancelled)

    @property
    def is_graceful_stop(self) -> bool:
        return bool(self.raw_controller.is_graceful_stop)

    def cancel(self) -> None:
        self.raw_controller.cancel()

    def request_graceful_stop(self) -> None:
        self.raw_controller.request_graceful_stop()


class SrEngineAdapter:
    """Stateful ``sr-vulkan`` engine coordinator with exclusive lease control.

    All lifecycle and global configuration mutations execute on a dedicated
    non-Qt background thread so Vulkan/COM initialization never collides with
    the Qt main thread STA apartment.
    """

    def __init__(
        self,
        *,
        sr_module: Any = None,
        video_module: Any = None,
    ) -> None:
        self._sr_module = sr_module
        self._video_module = video_module
        self._lock = threading.RLock()
        self._state = EngineState.UNINITIALIZED
        self._active_lease: str | None = None
        self._backend_info: DeviceBackendInfo | None = None
        self._available_gpus: tuple[str, ...] = ()
        self._last_error: str = ""
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sr-lifecycle",
        )
        self._executor_shutdown = False

    def _ensure_modules(self) -> tuple[Any, Any]:
        if self._sr_module is None or self._video_module is None:
            default_sr, default_video = _load_default_sr_modules()
            if self._sr_module is None:
                self._sr_module = default_sr
            if self._video_module is None:
                self._video_module = default_video
        return self._sr_module, self._video_module

    def _run_on_lifecycle_thread(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            if self._executor_shutdown:
                raise EngineNotReadyError("Engine lifecycle executor is already shut down")
            executor = self._executor
        return executor.submit(fn).result()

    @property
    def state(self) -> EngineState:
        """Return the current engine lifecycle state."""
        with self._lock:
            return self._state

    @property
    def active_lease(self) -> str | None:
        """Return the active exclusive lease identifier, if any."""
        with self._lock:
            return self._active_lease

    @property
    def backend_info(self) -> DeviceBackendInfo | None:
        """Return the active compute backend descriptor once initialized."""
        with self._lock:
            return self._backend_info

    @property
    def available_gpus(self) -> tuple[str, ...]:
        """Return GPU device names reported by ``sr_vulkan.getGpuInfo()``."""
        with self._lock:
            if self._available_gpus:
                return self._available_gpus
            if self._backend_info is not None:
                return self._backend_info.available_gpus
            return ()

    @property
    def last_error(self) -> str:
        """Return the last recorded adapter/native error message."""
        with self._lock:
            return self._last_error

    @property
    def has_avif_encode(self) -> bool:
        """Return True if the active ``sr_vulkan`` module supports AVIF encoding."""
        with self._lock:
            sr_mod = self._sr_module
        if sr_mod is None:
            try:
                sr_mod, _ = self._ensure_modules()
            except Exception:
                return False
        return bool(getattr(sr_mod, "HAS_AVIF_ENCODE", False))

    @property
    def has_heif_plugin(self) -> bool:
        """Return True if the optional ``sr-vulkan-plugin-heif`` decoder is loaded."""
        with self._lock:
            sr_mod = self._sr_module
        if sr_mod is None:
            try:
                sr_mod, _ = self._ensure_modules()
            except Exception:
                return False
        checker = getattr(sr_mod, "hasHeifPlugin", None)
        if not callable(checker):
            return False
        try:
            return bool(checker())
        except Exception:
            return False

    def acquire_lease(self, lease_id: str) -> None:
        """Acquire the exclusive ``BUSY`` lease for a running task or quick-run."""
        if not lease_id:
            raise ValueError("lease_id must be non-empty")
        with self._lock:
            if self._state == EngineState.BUSY:
                raise EngineBusyError(f"Engine is busy with lease {self._active_lease!r}")
            if self._state != EngineState.READY:
                raise EngineNotReadyError(
                    f"Engine cannot acquire lease in state {self._state.value}"
                )
            self._active_lease = lease_id
            self._state = EngineState.BUSY

    def release_lease(self, lease_id: str) -> None:
        """Release the exclusive ``BUSY`` lease held by ``lease_id``."""
        with self._lock:
            if self._active_lease != lease_id:
                return
            self._active_lease = None
            if self._state == EngineState.BUSY:
                self._state = EngineState.READY

    @contextmanager
    def lease(self, lease_id: str) -> Iterator[None]:
        """Context manager acquiring and releasing an exclusive engine lease."""
        self.acquire_lease(lease_id)
        try:
            yield
        finally:
            self.release_lease(lease_id)

    def mark_failed(self, reason: str) -> None:
        """Transition the engine into ``FAILED`` (e.g. after device_lost TDR)."""
        with self._lock:
            self._last_error = reason
            self._active_lease = None
            self._state = EngineState.FAILED

    def initialize(
        self,
        config: EngineInitConfig,
        custom_models: Sequence[CustomModelSpec] = (),
    ) -> dict[str, int]:
        """Initialize ``sr-vulkan`` in sync-only mode and replay custom models.

        Returns:
            Mapping of ``custom_model.id -> registered base modelIndex``.
        """

        def _do_init() -> dict[str, int]:
            sr_mod, video_mod = self._ensure_modules()

            if not getattr(sr_mod, "HAS_SYNC_STOP", False):
                raise RuntimeError("sr-vulkan >= 3.1.0 with HAS_SYNC_STOP is required")
            if not hasattr(video_mod, "upscale_video_segmented"):
                raise RuntimeError("sr-vulkan >= 3.1.0 with upscale_video_segmented is required")

            syncgap = _validate_syncgap(config.realcugan_syncgap)
            init_rc = int(sr_mod.init())

            gpus_raw = sr_mod.getGpuInfo() or []
            available_gpus = tuple(str(name) for name in gpus_raw)
            with self._lock:
                self._available_gpus = available_gpus
            cpu_cores = int(sr_mod.getCpuCoreNum() or 0)

            effective_gpu_id = config.gpu_id
            if init_rc < 0 or not available_gpus:
                effective_gpu_id = -1
            elif effective_gpu_id >= len(available_gpus) or effective_gpu_id < -1:
                effective_gpu_id = -1

            # Pure synchronous zero-queue-thread mode.
            sr_mod.setThreadNum(0, 0, 0)

            if config.models_dir:
                sr_mod.setModelPath(str(config.models_dir))

            init_set_rc = int(sr_mod.initSet(effective_gpu_id, config.cpu_num, noDefaultPath=1))
            if init_set_rc < 0 and effective_gpu_id != -1:
                logger.warning(
                    "GPU initSet(%d) failed (%d); falling back to CPU mode",
                    effective_gpu_id,
                    init_set_rc,
                )
                effective_gpu_id = -1
                init_set_rc = int(sr_mod.initSet(-1, config.cpu_num, noDefaultPath=1))
            if init_set_rc < 0:
                err = str(sr_mod.getLastError() or "initSet failed")
                with self._lock:
                    self._last_error = err
                    self._state = EngineState.FAILED
                raise RuntimeError(f"sr_vulkan initSet failed: {err}")

            sr_mod.setModelCacheSize(int(config.model_cache_size))
            # Positional-only setters in CPython extension.
            sr_mod.setWebpQuality(int(config.webp_quality))
            if hasattr(sr_mod, "setAvifQuality"):
                sr_mod.setAvifQuality(int(config.avif_quality))
            if hasattr(sr_mod, "setAvifSpeed"):
                sr_mod.setAvifSpeed(int(config.avif_speed))
            if hasattr(sr_mod, "setJpegQuality"):
                sr_mod.setJpegQuality(int(config.jpeg_quality))
            if hasattr(sr_mod, "setJxlQuality"):
                sr_mod.setJxlQuality(int(config.jxl_quality))
            if hasattr(sr_mod, "setGifQuality"):
                sr_mod.setGifQuality(int(config.gif_quality))
            sr_mod.setAutoTransform(bool(config.auto_transform))
            sr_mod.setRealcuganSyncgap(syncgap)

            registered: dict[str, int] = {}
            for spec in custom_models:
                idx = int(
                    sr_mod.registerModel(
                        modelName=spec.cpp_model_name,
                        modelDir=spec.model_dir,
                        scale=int(spec.scale),
                        prepadding=int(spec.prepadding),
                        engine=spec.engine,
                        noise=int(spec.noise),
                        fileName=spec.file_name,
                    )
                )
                if idx > 0:
                    registered[spec.id] = idx
                else:
                    logger.warning(
                        "Failed to replay custom model %s (%s): %s",
                        spec.id,
                        spec.display_name,
                        sr_mod.getLastError(),
                    )

            is_cpu = effective_gpu_id < 0
            if is_cpu:
                device_name = "CPU"
                is_llvmpipe = False
                effective_threads = (
                    config.cpu_num if config.cpu_num > 0 else max(1, (os.cpu_count() or 2) // 2)
                )
            else:
                device_name = available_gpus[effective_gpu_id]
                is_llvmpipe = "LLVM" in device_name.upper()
                effective_threads = config.cpu_num

            backend = DeviceBackendInfo(
                gpu_id=effective_gpu_id,
                device_name=device_name,
                is_cpu=is_cpu,
                is_llvmpipe=is_llvmpipe,
                available_gpus=available_gpus,
                cpu_threads=effective_threads,
                cpu_cores=cpu_cores,
            )

            with self._lock:
                self._backend_info = backend
                self._last_error = ""
                self._state = EngineState.READY

            return registered

        return self._run_on_lifecycle_thread(_do_init)  # type: ignore[no-any-return]

    def _require_idle_ready(self) -> None:
        with self._lock:
            if self._state == EngineState.BUSY:
                raise EngineBusyError("Cannot change engine setting while a task is running")
            if self._state != EngineState.READY:
                raise EngineNotReadyError(f"Engine is not ready (state={self._state.value})")

    def update_models_dir(self, models_dir: str) -> None:
        """Update the model root directory while the engine is idle."""
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            sr_mod.setModelPath(str(models_dir) if models_dir else None)

        self._run_on_lifecycle_thread(_do_update)

    def update_syncgap(self, syncgap: int) -> None:
        """Update ``realcugan_syncgap`` (1..3) while the engine is idle."""
        valid = _validate_syncgap(syncgap)
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            rc = int(sr_mod.setRealcuganSyncgap(valid))
            if rc < 0:
                raise RuntimeError(str(sr_mod.getLastError() or "setRealcuganSyncgap failed"))

        self._run_on_lifecycle_thread(_do_update)

    def update_webp_quality(self, quality: int) -> None:
        """Update WebP output quality (1..100) while the engine is idle."""
        val = int(quality)
        if val < 1 or val > 100:
            raise ValueError(f"webp_quality must be in 1..100, got {val}")
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            sr_mod.setWebpQuality(val)

        self._run_on_lifecycle_thread(_do_update)

    def update_avif_quality(self, quality: int) -> None:
        """Update AVIF output quality (1..100) while the engine is idle."""
        val = int(quality)
        if val < 1 or val > 100:
            raise ValueError(f"avif_quality must be in 1..100, got {val}")
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            if hasattr(sr_mod, "setAvifQuality"):
                sr_mod.setAvifQuality(val)

        self._run_on_lifecycle_thread(_do_update)

    def update_avif_speed(self, speed: int) -> None:
        """Update AVIF output encoding speed preset (0..10) while the engine is idle."""
        val = int(speed)
        if val < 0 or val > 10:
            raise ValueError(f"avif_speed must be in 0..10, got {val}")
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            if hasattr(sr_mod, "setAvifSpeed"):
                sr_mod.setAvifSpeed(val)

        self._run_on_lifecycle_thread(_do_update)

    def update_jpeg_quality(self, quality: int) -> None:
        """Update JPEG output quality (1..100) while the engine is idle."""
        val = int(quality)
        if val < 1 or val > 100:
            raise ValueError(f"jpeg_quality must be in 1..100, got {val}")
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            if hasattr(sr_mod, "setJpegQuality"):
                sr_mod.setJpegQuality(val)

        self._run_on_lifecycle_thread(_do_update)

    def update_jxl_quality(self, quality: int) -> None:
        """Update JPEG XL output quality (1..100) while the engine is idle."""
        val = int(quality)
        if val < 1 or val > 100:
            raise ValueError(f"jxl_quality must be in 1..100, got {val}")
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            if hasattr(sr_mod, "setJxlQuality"):
                sr_mod.setJxlQuality(val)

        self._run_on_lifecycle_thread(_do_update)

    def update_gif_quality(self, quality: int) -> None:
        """Update GIF quantization quality (1..100) while the engine is idle."""
        val = int(quality)
        if val < 1 or val > 100:
            raise ValueError(f"gif_quality must be in 1..100, got {val}")
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            if hasattr(sr_mod, "setGifQuality"):
                sr_mod.setGifQuality(val)

        self._run_on_lifecycle_thread(_do_update)

    def update_auto_transform(self, enabled: bool) -> None:
        """Update EXIF auto-transform setting while the engine is idle."""
        self._require_idle_ready()

        def _do_update() -> None:
            sr_mod, _ = self._ensure_modules()
            self._require_idle_ready()
            sr_mod.setAutoTransform(bool(enabled))

        self._run_on_lifecycle_thread(_do_update)

    def register_custom_model(self, spec: CustomModelSpec) -> int:
        """Register or update a custom model using its immutable ``custom_<id>`` name."""
        with self._lock:
            if self._state not in (EngineState.READY, EngineState.BUSY):
                raise EngineNotReadyError(f"Engine is not ready (state={self._state.value})")

        def _do_register() -> int:
            sr_mod, _ = self._ensure_modules()
            idx = int(
                sr_mod.registerModel(
                    modelName=spec.cpp_model_name,
                    modelDir=spec.model_dir,
                    scale=int(spec.scale),
                    prepadding=int(spec.prepadding),
                    engine=spec.engine,
                    noise=int(spec.noise),
                    fileName=spec.file_name,
                )
            )
            if idx <= 0:
                raise RuntimeError(str(sr_mod.getLastError() or "registerModel failed"))
            return idx

        return int(self._run_on_lifecycle_thread(_do_register))

    def unregister_custom_model(self, model_index: int) -> bool:
        """Unregister a custom model by its runtime index."""
        with self._lock:
            if self._state not in (EngineState.READY, EngineState.BUSY):
                raise EngineNotReadyError(f"Engine is not ready (state={self._state.value})")

        def _do_unregister() -> bool:
            sr_mod, _ = self._ensure_modules()
            rc = int(sr_mod.unregisterModel(int(model_index)))
            return rc == 0

        return bool(self._run_on_lifecycle_thread(_do_unregister))

    def get_model_list(self) -> list[ModelSpec]:
        """Fetch all registered models from ``sr-vulkan`` mapped to ``ModelSpec``."""
        with self._lock:
            if self._state not in (EngineState.READY, EngineState.BUSY):
                raise EngineNotReadyError(f"Engine is not ready (state={self._state.value})")

        sr_mod, _ = self._ensure_modules()
        raw_list = sr_mod.getModelList() or []
        specs: list[ModelSpec] = []
        for entry in raw_list:
            name = str(entry.get("name", ""))
            is_builtin = bool(entry.get("isBuiltin", True))
            if is_builtin:
                key = LogicalModelKey.builtin(name)
            elif name.startswith("custom_"):
                key = LogicalModelKey.custom(name[len("custom_") :])
            else:
                key = LogicalModelKey.custom(name)

            engine_raw = str(entry.get("engine", "realesrgan")).lower()
            engine: EngineType = engine_raw if engine_raw in VALID_ENGINES else "realesrgan"  # type: ignore[assignment]
            targets_raw = entry.get("routeTargets") or ()
            specs.append(
                ModelSpec(
                    key=key,
                    name=name,
                    display_name=name,
                    engine=engine,
                    model_dir=str(entry.get("modelDir", "") or ""),
                    file_name=str(entry.get("fileName", "") or ""),
                    scale=int(entry.get("scale", 2) or 2),
                    noise=int(entry.get("noise", -1)),
                    prepadding=int(entry.get("prepadding", -1)),
                    is_builtin=is_builtin,
                    is_auto_route=bool(entry.get("isAutoRoute", False)),
                    route_targets=tuple(str(t) for t in targets_raw),
                    index=int(entry.get("index", -1)),
                    tta_index=int(entry.get("ttaIndex", -1)),
                )
            )
        return specs

    def process(
        self,
        data: bytes,
        model_index: int,
        *,
        scale: float = 0.0,
        width: int = 0,
        height: int = 0,
        output_format: str = "",
        tile_size: int = 0,
        quality: int | None = None,
    ) -> ProcessImageResult:
        """Synchronously process an image buffer using scale or exact dimensions."""
        with self._lock:
            if self._state not in (EngineState.READY, EngineState.BUSY):
                raise EngineNotReadyError(f"Engine is not ready (state={self._state.value})")

        extra_kwargs: dict[str, Any] = {}
        if quality is not None:
            q_val = int(quality)
            if q_val < 1 or q_val > 100:
                raise ValueError(f"quality must be in 1..100, got {q_val}")
            extra_kwargs["quality"] = q_val

        sr_mod, _ = self._ensure_modules()
        if width > 0 and height > 0:
            raw = sr_mod.process(
                data,
                int(model_index),
                width=int(width),
                height=int(height),
                format=output_format,
                tileSize=int(tile_size),
                **extra_kwargs,
            )
        else:
            raw = sr_mod.process(
                data,
                int(model_index),
                scale=float(scale),
                format=output_format,
                tileSize=int(tile_size),
                **extra_kwargs,
            )
        fallback = str(sr_mod.getLastError() or "") if raw is None else ""
        return _map_load_result(raw, fallback_error=fallback)

    def create_video_controller(self) -> VideoControlHandle:
        """Create a handle wrapping ``sr_vulkan.VideoTaskController``."""
        _, video_mod = self._ensure_modules()
        raw_ctrl = video_mod.VideoTaskController()
        return _VideoControllerAdapter(raw_ctrl)

    def upscale_video_segmented(
        self,
        ffmpeg_path: str | Path,
        input_path: str | Path,
        output_path: str | Path,
        work_dir: str | Path,
        model_index: int | None = None,
        *,
        scale: float = 0.0,
        width: int = 0,
        height: int = 0,
        tile_size: int = 0,
        bit_depth: str = "auto",
        vcodec: str | None = None,
        crf: Any = None,
        preset: Any = None,
        pix_fmt: str | None = None,
        copy_audio: bool = True,
        audio_codec: str = "copy",
        copy_subtitles: bool = True,
        subtitle_policy: str = "strict",
        hdr_mode: str = "auto",
        even_dimensions: bool = True,
        segment_seconds: float = 30.0,
        max_segment_frames: int = 600,
        max_segment_wall_s: float = 120.0,
        allow_vfr_to_cfr: bool = False,
        allow_overwrite: bool = False,
        resume: bool = True,
        model_identity: str | None = None,
        ffprobe_path: str | Path | None = None,
        preprobed_info: VideoProbeInfo | None = None,
        has_zscale: bool | None = None,
        progress_callback: Callable[[VideoProgressReport], Any] | None = None,
        on_segment_committed: Callable[[VideoSegmentReport], None] | None = None,
        controller: VideoControlHandle | None = None,
        callback_interval: float = 0.15,
    ) -> VideoRunResult:
        """Run segmented video super-resolution, translating upstream gate errors."""
        with self._lock:
            if self._state not in (EngineState.READY, EngineState.BUSY):
                raise EngineNotReadyError(f"Engine is not ready (state={self._state.value})")

        sr_mod, video_mod = self._ensure_modules()

        encode_kwargs: dict[str, Any] = {
            "scale": float(scale),
            "width": int(width),
            "height": int(height),
            "tile_size": int(tile_size),
            "bit_depth": bit_depth,
            "vcodec": vcodec,
            "pix_fmt": pix_fmt,
            "copy_audio": bool(copy_audio),
            "audio_codec": audio_codec,
            "copy_subtitles": bool(copy_subtitles),
            "subtitle_policy": subtitle_policy,
            "hdr_mode": hdr_mode,
            "even_dimensions": bool(even_dimensions),
        }
        if crf is not None:
            encode_kwargs["crf"] = crf
        if preset is not None:
            encode_kwargs["preset"] = preset

        encode_cfg = video_mod.VideoEncodeConfig(**encode_kwargs)
        segment_cfg = video_mod.SegmentConfig(
            segment_seconds=float(segment_seconds),
            max_segment_frames=int(max_segment_frames),
            max_segment_wall_s=float(max_segment_wall_s),
            allow_vfr_to_cfr=bool(allow_vfr_to_cfr),
            allow_overwrite=bool(allow_overwrite),
            resume=bool(resume),
            model_identity=model_identity,
        )

        raw_ctrl = (
            controller.raw_controller
            if isinstance(controller, _VideoControllerAdapter)
            else controller
        )

        def _status_cb(raw_progress: dict[str, Any]) -> Any:
            if progress_callback is None:
                return None
            report = VideoProgressReport(
                stage=str(raw_progress.get("stage", "upscaling")),
                frames=int(raw_progress.get("frames", 0)),
                total_frames=int(raw_progress.get("totalFrames", 0)),
                percent=float(raw_progress.get("percent", 0.0)),
                fps=float(raw_progress.get("fps", 0.0)),
                avg_fps=float(raw_progress.get("avgFps", 0.0)),
                elapsed=float(raw_progress.get("elapsed", 0.0)),
                paused_time=float(raw_progress.get("pausedTime", 0.0)),
                eta=(float(raw_progress["eta"]) if raw_progress.get("eta") is not None else None),
                paused=bool(raw_progress.get("paused", False)),
                proc_tick=float(raw_progress.get("procTick", 0.0)),
                segment_index=int(raw_progress.get("segmentIndex", 0)),
                total_segments=int(raw_progress.get("totalSegments", 0)),
            )
            return progress_callback(report)

        def _seg_cb(raw_seg: dict[str, Any]) -> None:
            if on_segment_committed is None:
                return
            on_segment_committed(
                VideoSegmentReport(
                    index=int(raw_seg.get("index", 0)),
                    start_frame=int(raw_seg.get("startFrame", 0)),
                    actual_frames=int(raw_seg.get("actualFrames", 0)),
                    file_path=str(raw_seg.get("filePath", "")),
                    bytes=int(raw_seg.get("bytes", 0)),
                    is_final=bool(raw_seg.get("isFinal", False)),
                    elapsed=float(raw_seg.get("elapsed", 0.0)),
                )
            )

        ffprobe_err = getattr(video_mod, "FfprobeNotFoundError", ())
        vfr_err = getattr(video_mod, "VfrConfirmationRequiredError", ())
        sub_err = getattr(video_mod, "IncompatibleSubtitleError", ())
        manifest_err = getattr(video_mod, "ManifestMismatchError", ())
        output_exists_err = getattr(video_mod, "OutputPathExistsError", ())
        atomic_unsupported_err = getattr(video_mod, "AtomicPublishUnsupportedError", ())
        device_lost_err = getattr(video_mod, "VulkanDeviceLostError", ())

        extra_call_kwargs: dict[str, Any] = {}
        if has_zscale is not None:
            extra_call_kwargs["has_zscale"] = bool(has_zscale)
        if preprobed_info is not None:
            extra_call_kwargs["preprobed_info"] = {
                "width": preprobed_info.width,
                "height": preprobed_info.height,
                "fps": preprobed_info.fps,
                "fpsStr": preprobed_info.fps_str,
                "rFpsStr": preprobed_info.r_fps_str,
                "startTimeStr": preprobed_info.start_time_str,
                "formatStartTimeStr": preprobed_info.format_start_time_str,
                "muxStartTimeStr": preprobed_info.mux_start_time_str
                or preprobed_info.start_time_str,
                "sarStr": preprobed_info.sar_str,
                "totalFrames": preprobed_info.total_frames,
                "duration": preprobed_info.duration,
                "pixFmt": preprobed_info.pix_fmt,
                "bitDepth": preprobed_info.bit_depth,
                "colorPrimaries": preprobed_info.color_primaries,
                "colorTrc": preprobed_info.color_trc,
                "colorSpace": preprobed_info.color_space,
                "colorRange": preprobed_info.color_range,
                "isHdr": preprobed_info.is_hdr,
                "hdrMasterDisplay": preprobed_info.hdr_master_display,
                "hdrMaxCll": preprobed_info.hdr_max_cll,
                "isVfr": preprobed_info.is_vfr,
                "vfrScanIncomplete": preprobed_info.vfr_scan_incomplete,
                "hasAudio": preprobed_info.has_audio,
                "audioCodecs": list(preprobed_info.audio_codecs),
                "audioChannels": list(preprobed_info.audio_channels),
                "hasSubtitles": preprobed_info.has_subtitles,
                "subtitleStreams": [dict(s) for s in preprobed_info.subtitle_streams],
                "rotation": preprobed_info.rotation,
                "usedFfprobe": preprobed_info.used_ffprobe,
                "videoStreamIndex": preprobed_info.video_stream_index,
                "videoStreamCount": preprobed_info.video_stream_count,
                "streamNbFrames": preprobed_info.stream_nb_frames,
                "streamDuration": preprobed_info.stream_duration,
            }

        try:
            raw_res = video_mod.upscale_video_segmented(
                str(ffmpeg_path),
                str(input_path),
                str(output_path),
                str(work_dir),
                model_index,
                encode=encode_cfg,
                segment=segment_cfg,
                ffprobe_path=str(ffprobe_path) if ffprobe_path is not None else None,
                status_callback=_status_cb if progress_callback is not None else None,
                on_segment_committed=_seg_cb if on_segment_committed is not None else None,
                controller=raw_ctrl,
                callback_interval=float(callback_interval),
                sr_module=sr_mod,
                **extra_call_kwargs,
            )
        except ffprobe_err as exc:
            raise FfprobeMissingError(str(exc)) from exc
        except vfr_err as exc:
            raise VfrConfirmError(str(exc)) from exc
        except sub_err as exc:
            raise SubtitleIncompatibleError(str(exc)) from exc
        except manifest_err as exc:
            raise ManifestChangedError(str(exc)) from exc
        except output_exists_err as exc:
            raise OutputConflictError(str(exc)) from exc
        except atomic_unsupported_err as exc:
            raise OutputConflictError(str(exc)) from exc
        except device_lost_err as exc:
            raise DeviceLostError(str(exc)) from exc

        return VideoRunResult(
            output_path=str(raw_res.get("outputPath", "")),
            frames=int(raw_res.get("frames", 0)),
            total_frames=int(raw_res.get("totalFrames", 0)),
            in_width=int(raw_res.get("inWidth", 0)),
            in_height=int(raw_res.get("inHeight", 0)),
            out_width=int(raw_res.get("outWidth", 0)),
            out_height=int(raw_res.get("outHeight", 0)),
            in_bit_depth=int(raw_res.get("inBitDepth", 8)),
            proc_bit_depth=int(raw_res.get("procBitDepth", 8)),
            out_pix_fmt=str(raw_res.get("outPixFmt", "")),
            vcodec=str(raw_res.get("vcodec", "")),
            fps=float(raw_res.get("fps", 0.0)),
            tick=float(raw_res.get("tick", 0.0)),
            paused_time=float(raw_res.get("pausedTime", 0.0)),
            proc_tick=float(raw_res.get("procTick", 0.0)),
            avg_fps=float(raw_res.get("avgFps", 0.0)),
            cancelled=bool(raw_res.get("cancelled", False)),
            paused=bool(raw_res.get("paused", False)),
        )

    def stop(self, *, wait: bool = True) -> int:
        """Synchronously stop ``sr-vulkan`` on the lifecycle thread and shut down."""
        with self._lock:
            if self._executor_shutdown:
                return 0
            state = self._state
            executor = self._executor

        rc = 0
        if state != EngineState.UNINITIALIZED and self._sr_module is not None:
            try:
                rc = int(executor.submit(lambda: self._sr_module.stop(wait=wait)).result())
            except Exception as exc:
                logger.warning("Error during sr_vulkan.stop(wait=%s): %s", wait, exc)
                rc = -1

        with self._lock:
            self._state = EngineState.STOPPED
            self._active_lease = None
            self._executor_shutdown = True
        executor.shutdown(wait=True)
        return rc
