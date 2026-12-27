"""Serial task scheduler enforcing exclusive engine lease and idle gates."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from sr_gui.core.config_store import ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_runner import ImageBatchRunner, ItemUpdateCallback, TaskUpdateCallback
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.video_runner import (
    VideoBatchRunner,
    VideoProgressCallback,
    VideoTaskUpdateCallback,
)
from sr_gui.domain.errors import DomainError, EngineBusyError
from sr_gui.domain.jobs import (
    ImageTask,
    ImageTaskStatus,
    VideoTask,
    VideoTaskStatus,
)
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.sr_adapter import EngineState, SrEngineAdapter

logger = logging.getLogger("sr_gui.core.scheduler")

ActiveKind = Literal["image", "video"]


@dataclass(frozen=True)
class SchedulerStatus:
    """Thread-safe snapshot of serial scheduler and queue state."""

    running: bool
    busy: bool
    active_kind: ActiveKind | None
    active_task_id: str | None
    active_task_name: str
    queued_image_count: int
    queued_video_count: int
    paused_image_count: int
    paused_video_count: int

    @property
    def total_queued(self) -> int:
        """Return total number of queued image and video tasks."""
        return self.queued_image_count + self.queued_video_count


SchedulerStateCallback = Callable[[SchedulerStatus], None]


class TaskScheduler:
    """Single-model serial scheduler coordinating image and video runners."""

    def __init__(
        self,
        repository: JobRepository,
        engine_adapter: SrEngineAdapter,
        model_catalog: ModelCatalogService,
        health_service: EnvironmentHealthService,
        config_store: ConfigStore,
        image_runner: ImageBatchRunner,
        video_runner: VideoBatchRunner,
        *,
        on_image_task_updated: TaskUpdateCallback | None = None,
        on_image_item_updated: ItemUpdateCallback | None = None,
        on_video_task_updated: VideoTaskUpdateCallback | None = None,
        on_video_progress: VideoProgressCallback | None = None,
        on_state_changed: SchedulerStateCallback | None = None,
    ) -> None:
        self._repository = repository
        self._engine_adapter = engine_adapter
        self._model_catalog = model_catalog
        self._health_service = health_service
        self._config_store = config_store
        self._image_runner = image_runner
        self._video_runner = video_runner
        self._on_image_task_updated = on_image_task_updated
        self._on_image_item_updated = on_image_item_updated
        self._on_video_task_updated = on_video_task_updated
        self._on_video_progress = on_video_progress
        self._on_state_changed = on_state_changed

        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._active_task_id: str | None = None
        self._active_kind: ActiveKind | None = None
        self._active_task_name: str = ""

    @property
    def active_task_id(self) -> str | None:
        """Return the ID of the currently executing task, if any."""
        with self._lock:
            return self._active_task_id

    @property
    def is_busy(self) -> bool:
        """Return True if the engine currently holds an active lease."""
        return self._engine_adapter.state == EngineState.BUSY

    def status_snapshot(self) -> SchedulerStatus:
        """Return a thread-safe snapshot of current execution and queue counts."""
        if self._stop_event.is_set():
            return SchedulerStatus(
                running=False,
                busy=False,
                active_kind=None,
                active_task_id=None,
                active_task_name="",
                queued_image_count=0,
                queued_video_count=0,
                paused_image_count=0,
                paused_video_count=0,
            )
        with self._lock:
            running = self._worker is not None and self._worker.is_alive()
            active_kind = self._active_kind
            active_task_id = self._active_task_id
            active_task_name = self._active_task_name

        image_tasks = self._repository.list_image_tasks()
        video_tasks = self._repository.list_video_tasks()
        queued_image = sum(1 for t in image_tasks if t.status == ImageTaskStatus.QUEUED)
        paused_image = sum(1 for t in image_tasks if t.status == ImageTaskStatus.PAUSED)
        queued_video = sum(1 for t in video_tasks if t.status == VideoTaskStatus.QUEUED)
        paused_video = sum(1 for t in video_tasks if t.status == VideoTaskStatus.PAUSED)
        return SchedulerStatus(
            running=running,
            busy=self.is_busy,
            active_kind=active_kind,
            active_task_id=active_task_id,
            active_task_name=active_task_name,
            queued_image_count=queued_image,
            queued_video_count=queued_video,
            paused_image_count=paused_image,
            paused_video_count=paused_video,
        )

    def _notify_state_changed(self) -> None:
        cb = self._on_state_changed
        if cb is None:
            return
        try:
            cb(self.status_snapshot())
        except Exception as exc:
            logger.debug("Scheduler state callback error: %s", exc)

    def apply_models_dir(self, models_dir: str) -> None:
        """Update ``models_dir`` only while idle and refresh the catalog."""
        if self.is_busy:
            raise EngineBusyError("Pause the current task before changing models_dir")
        self._engine_adapter.update_models_dir(models_dir)
        self._config_store.update_settings(models_dir=models_dir)
        self._model_catalog.refresh()

    def apply_realcugan_syncgap(self, syncgap: int) -> None:
        """Update ``realcugan_syncgap`` only while idle."""
        if self.is_busy:
            raise EngineBusyError("Pause the current task before changing realcugan_syncgap")
        self._engine_adapter.update_syncgap(syncgap)
        self._config_store.update_settings(realcugan_syncgap=syncgap)

    @contextmanager
    def acquire_quick_run_lease(self, owner: str = "compare_quick_run") -> Iterator[None]:
        """Acquire the exclusive lease for a single-image quick-run preview."""
        with self._engine_adapter.lease(owner):
            self._notify_state_changed()
            try:
                yield
            finally:
                pass
        self._notify_state_changed()

    def _find_next_queued(self) -> tuple[ActiveKind, ImageTask | VideoTask] | None:
        candidates: list[tuple[float, ActiveKind, ImageTask | VideoTask]] = []
        for img_task in self._repository.list_image_tasks():
            if img_task.status == ImageTaskStatus.QUEUED:
                candidates.append((img_task.created_at, "image", img_task))
        for vid_task in self._repository.list_video_tasks():
            if vid_task.status == VideoTaskStatus.QUEUED:
                candidates.append((vid_task.created_at, "video", vid_task))
        if not candidates:
            return None
        candidates.sort(key=lambda entry: entry[0])
        _, kind, task = candidates[0]
        return kind, task

    def _apply_task_engine_params(
        self,
        *,
        webp_quality: int | None = None,
        avif_quality: int | None = None,
        avif_speed: int | None = None,
        jpeg_quality: int | None = None,
        jxl_quality: int | None = None,
        gif_quality: int | None = None,
        auto_transform: bool | None = None,
        realcugan_syncgap: int,
    ) -> None:
        if webp_quality is not None:
            self._engine_adapter.update_webp_quality(webp_quality)
        if avif_quality is not None:
            self._engine_adapter.update_avif_quality(avif_quality)
        if avif_speed is not None:
            self._engine_adapter.update_avif_speed(avif_speed)
        if jpeg_quality is not None:
            self._engine_adapter.update_jpeg_quality(jpeg_quality)
        if jxl_quality is not None:
            self._engine_adapter.update_jxl_quality(jxl_quality)
        if gif_quality is not None:
            self._engine_adapter.update_gif_quality(gif_quality)
        if auto_transform is not None:
            self._engine_adapter.update_auto_transform(auto_transform)
        self._engine_adapter.update_syncgap(realcugan_syncgap)

    def _run_image_task(self, task: ImageTask) -> None:
        try:
            model_index = self._model_catalog.resolve_model_index(task.model_key, tta=task.tta)
            model_spec = self._model_catalog.get_model(task.model_key)
        except DomainError as exc:
            logger.warning("Cannot start image task %s: %s", task.id, exc)
            self._repository.update_image_task(task.id, status=ImageTaskStatus.PAUSED)
            if self._on_image_task_updated is not None:
                updated = self._repository.get_image_task(task.id)
                if updated is not None:
                    self._on_image_task_updated(updated)
            return

        is_auto_route = bool(model_spec.is_auto_route) if model_spec is not None else False
        settings = self._config_store.get_settings()

        self._apply_task_engine_params(
            webp_quality=settings.webp_quality,
            avif_quality=settings.avif_quality,
            avif_speed=settings.avif_speed,
            jpeg_quality=settings.jpeg_quality,
            jxl_quality=settings.jxl_quality,
            gif_quality=settings.gif_quality,
            auto_transform=task.params.auto_transform,
            realcugan_syncgap=settings.realcugan_syncgap,
        )
        with self._lock:
            self._active_task_id = task.id
            self._active_kind = "image"
            self._active_task_name = task.name
        try:
            with self._engine_adapter.lease(f"image:{task.id}"):
                self._notify_state_changed()
                self._image_runner.run_task(
                    task,
                    model_index=model_index,
                    is_auto_route=is_auto_route,
                    max_concurrency=settings.image_concurrency,
                    on_task_updated=self._on_image_task_updated,
                    on_item_updated=self._on_image_item_updated,
                )
        finally:
            with self._lock:
                self._active_task_id = None
                self._active_kind = None
                self._active_task_name = ""
            self._notify_state_changed()

    def _run_video_task(self, task: VideoTask) -> None:
        try:
            model_index = self._model_catalog.resolve_model_index(task.model_key, tta=task.tta)
        except DomainError as exc:
            logger.warning("Cannot start video task %s: %s", task.id, exc)
            self._repository.update_video_task(
                task.id,
                status=VideoTaskStatus.PAUSED,
                error_msg=str(exc),
            )
            if self._on_video_task_updated is not None:
                updated = self._repository.get_video_task(task.id)
                if updated is not None:
                    self._on_video_task_updated(updated)
            return

        caps = self._health_service.last_ffmpeg_capabilities
        if caps is None:
            self._health_service.check()
            caps = self._health_service.last_ffmpeg_capabilities
        if caps is None or not caps.available:
            self._repository.update_video_task(
                task.id,
                status=VideoTaskStatus.PAUSED,
                error_msg="FFmpeg is not configured or unavailable",
            )
            if self._on_video_task_updated is not None:
                updated = self._repository.get_video_task(task.id)
                if updated is not None:
                    self._on_video_task_updated(updated)
            return

        settings = self._config_store.get_settings()
        self._apply_task_engine_params(realcugan_syncgap=settings.realcugan_syncgap)
        model_identity = f"{task.model_key}:tta={int(task.tta)}"

        with self._lock:
            self._active_task_id = task.id
            self._active_kind = "video"
            self._active_task_name = task.name
        try:
            with self._engine_adapter.lease(f"video:{task.id}"):
                self._notify_state_changed()
                self._video_runner.run_task(
                    task,
                    model_index=model_index,
                    model_identity=model_identity,
                    ffmpeg_caps=caps,
                    on_task_updated=self._on_video_task_updated,
                    on_progress=self._on_video_progress,
                )
        finally:
            with self._lock:
                self._active_task_id = None
                self._active_kind = None
                self._active_task_name = ""
            self._notify_state_changed()

    def run_next_blocking(self) -> bool:
        """Execute at most one queued task synchronously; return True if one ran."""
        if self._engine_adapter.state != EngineState.READY:
            return False
        found = self._find_next_queued()
        if found is None:
            return False
        kind, task = found
        if kind == "image":
            assert isinstance(task, ImageTask)
            self._run_image_task(task)
        else:
            assert isinstance(task, VideoTask)
            self._run_video_task(task)
        return True

    def pause_active(self) -> bool:
        """Request cooperative pause on the active image or video task."""
        with self._lock:
            kind = self._active_kind
        if kind == "image":
            self._image_runner.request_pause()
            return True
        if kind == "video":
            self._video_runner.request_pause()
            return True
        return False

    def cancel_active(self) -> bool:
        """Request cancellation on the active image or video task."""
        with self._lock:
            kind = self._active_kind
        if kind == "image":
            self._image_runner.request_cancel()
            return True
        if kind == "video":
            self._video_runner.request_cancel()
            return True
        return False

    def resume_task(self, task_id: str) -> bool:
        """Validate model readiness and re-queue a paused image or video task."""
        img = self._repository.get_image_task(task_id)
        if img is not None:
            if img.status != ImageTaskStatus.PAUSED:
                return False
            self._model_catalog.resolve_model_index(img.model_key, tta=img.tta)
            self._repository.update_image_task(task_id, status=ImageTaskStatus.QUEUED)
            self.trigger()
            return True

        vid = self._repository.get_video_task(task_id)
        if vid is not None:
            if vid.status != VideoTaskStatus.PAUSED:
                return False
            self._model_catalog.resolve_model_index(vid.model_key, tta=vid.tta)
            self._repository.update_video_task(task_id, status=VideoTaskStatus.QUEUED, error_msg="")
            self.trigger()
            return True

        return False

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            ran = False
            try:
                ran = self.run_next_blocking()
            except EngineBusyError:
                ran = False
            except Exception as exc:
                logger.exception("Scheduler loop error: %s", exc)
            if not ran:
                self._wakeup.wait(timeout=0.5)
                self._wakeup.clear()

    def start(self) -> None:
        """Start the background serial scheduler thread if not already running."""
        started = False
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._stop_event.clear()
                self._worker = threading.Thread(target=self._loop, name="sr-scheduler", daemon=True)
                self._worker.start()
                started = True
        self._wakeup.set()
        if started:
            self._notify_state_changed()

    def trigger(self) -> None:
        """Wake the background scheduler loop immediately."""
        self._wakeup.set()
        self._notify_state_changed()

    def shutdown(self) -> None:
        """Stop the scheduler loop, cancel active work, and wait for thread exit."""
        self._stop_event.set()
        self.cancel_active()
        self._wakeup.set()
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker is not None:
            worker.join(timeout=10.0)
