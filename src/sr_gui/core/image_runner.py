"""Batch image super-resolution runner with sliding-window concurrency and OOM backoff."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

from sr_gui.core.image_planner import ImagePlanner
from sr_gui.domain.jobs import (
    ImageItemStatus,
    ImageTask,
    ImageTaskItem,
    ImageTaskStatus,
    ProcessImageResult,
)
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.sr_adapter import SrEngineAdapter

logger = logging.getLogger("sr_gui.core.image_runner")

OOM_TILE_LADDER: tuple[int, ...] = (200, 100, 64)


def _atomic_write_bytes(dst_path: Path, data: bytes) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(f"{dst_path}.sr_tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _next_lower_tile(current_tile: int) -> int | None:
    """Return the next strictly lower tile size from ``OOM_TILE_LADDER``."""
    if current_tile <= 0:
        return OOM_TILE_LADDER[0]
    for candidate in OOM_TILE_LADDER:
        if candidate < current_tile:
            return candidate
    return None


def _normalize_output_format(output_format: str) -> str:
    fmt = output_format.strip().lower()
    if not fmt or fmt == "auto":
        return ""
    return fmt


def _converge_terminal_status(done: int, skipped: int, failed: int) -> ImageTaskStatus:
    if failed == 0:
        return ImageTaskStatus.COMPLETED
    if done > 0 or skipped > 0:
        return ImageTaskStatus.COMPLETED_WITH_ERRORS
    return ImageTaskStatus.FAILED


TaskUpdateCallback = Callable[[ImageTask], None]
ItemUpdateCallback = Callable[[ImageTaskItem], None]


class ImageBatchRunner:
    """Executes a single ``ImageTask`` using bounded sliding-window concurrency."""

    def __init__(
        self,
        repository: JobRepository,
        engine_adapter: SrEngineAdapter,
        planner: ImagePlanner,
    ) -> None:
        self._repository = repository
        self._engine_adapter = engine_adapter
        self._planner = planner
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()

    def request_pause(self) -> None:
        """Signal the active run to stop submitting new items and pause cleanly."""
        self._pause_event.set()

    def request_cancel(self) -> None:
        """Signal the active run to stop submitting new items and cancel cleanly."""
        self._cancel_event.set()

    def reset_control_flags(self) -> None:
        """Clear pause and cancel flags before starting a new task."""
        self._pause_event.clear()
        self._cancel_event.clear()

    def prepare_retry_failed(self, task_id: str) -> int:
        """Reset all ``FAILED`` items in ``task_id`` to ``PENDING`` and re-queue the task."""
        reset_count = self._repository.reset_failed_image_items(task_id)
        self._repository.refresh_image_task_counts(task_id)
        if reset_count > 0:
            self._repository.update_image_task(task_id, status=ImageTaskStatus.QUEUED)
        return reset_count

    def _emit_task(self, task_id: str, callback: TaskUpdateCallback | None) -> None:
        if callback is None:
            return
        task = self._repository.get_image_task(task_id)
        if task is not None:
            callback(task)

    def _ensure_scanned(
        self,
        task: ImageTask,
        on_task_updated: TaskUpdateCallback | None,
    ) -> list[ImageTaskItem] | None:
        existing = self._repository.list_image_items(task.id)
        if existing:
            return existing

        self._repository.update_image_task(task.id, status=ImageTaskStatus.SCANNING)
        self._emit_task(task.id, on_task_updated)

        plan_result = self._planner.plan(
            input_root=task.input_root,
            input_paths=task.input_paths,
            output_root=task.output_root,
            output_format=task.params.output_format,
            recursive=task.recursive,
            conflict_policy=task.conflict_policy,
            avif_encode_supported=bool(getattr(self._engine_adapter, "has_avif_encode", True)),
        )
        if self._cancel_event.is_set():
            self._repository.update_image_task(task.id, status=ImageTaskStatus.CANCELLED)
            self._emit_task(task.id, on_task_updated)
            return None

        new_items = [
            ImageTaskItem(
                id=None,
                task_id=task.id,
                src_path=p.src_path,
                dst_path=p.dst_path,
                status=p.status,
            )
            for p in plan_result.items
        ]
        self._repository.bulk_insert_image_items(task.id, new_items)
        self._repository.refresh_image_task_counts(task.id)
        self._emit_task(task.id, on_task_updated)
        return self._repository.list_image_items(task.id)

    def _process_one_item(
        self,
        item: ImageTaskItem,
        *,
        task: ImageTask,
        model_index: int,
        initial_tile: int,
        on_item_updated: ItemUpdateCallback | None = None,
    ) -> tuple[ImageTaskItem, ProcessImageResult, int, bool]:
        """Process one item with tile-size ladder retry on OOM.

        Returns:
            Tuple ``(item, final_result, succeeded_tile_size, saw_oom)``.
        """
        assert item.id is not None
        self._repository.update_image_item(item.id, status=ImageItemStatus.PROCESSING)
        if on_item_updated is not None:
            on_item_updated(replace(item, status=ImageItemStatus.PROCESSING))

        try:
            src_bytes = Path(item.src_path).read_bytes()
        except OSError as exc:
            err_res = ProcessImageResult(
                data=None,
                error=f"Failed to read input file: {exc}",
                error_code="io_error",
            )
            return item, err_res, initial_tile, False

        out_fmt = _normalize_output_format(task.params.output_format)
        tile_size = initial_tile
        saw_oom = False

        while True:
            res = self._engine_adapter.process(
                src_bytes,
                model_index,
                scale=task.params.scale,
                width=task.params.width,
                height=task.params.height,
                output_format=out_fmt,
                tile_size=tile_size,
                quality=task.params.quality,
            )
            if res.error_code == "device_lost":
                return item, res, tile_size, saw_oom
            if res.error_code == "oom":
                saw_oom = True
                next_tile = _next_lower_tile(tile_size)
                if next_tile is not None:
                    logger.warning(
                        "OOM on %s (tile=%d); retrying with tile=%d",
                        item.src_path,
                        tile_size,
                        next_tile,
                    )
                    tile_size = next_tile
                    continue
            return item, res, tile_size, saw_oom

    def run_task(
        self,
        task: ImageTask,
        *,
        model_index: int,
        is_auto_route: bool,
        max_concurrency: int,
        on_task_updated: TaskUpdateCallback | None = None,
        on_item_updated: ItemUpdateCallback | None = None,
    ) -> ImageTaskStatus:
        """Execute ``task`` synchronously and return its resulting status."""
        self.reset_control_flags()

        try:
            all_items = self._ensure_scanned(task, on_task_updated)
        except Exception as exc:
            logger.exception("Failed scanning task %s: %s", task.id, exc)
            self._repository.update_image_task(task.id, status=ImageTaskStatus.FAILED)
            self._emit_task(task.id, on_task_updated)
            return ImageTaskStatus.FAILED

        if all_items is None:
            return ImageTaskStatus.CANCELLED

        pending_items = [item for item in all_items if item.status == ImageItemStatus.PENDING]
        if not pending_items:
            _, done, skipped, failed = self._repository.refresh_image_task_counts(task.id)
            final_status = _converge_terminal_status(done, skipped, failed)
            self._repository.update_image_task(task.id, status=final_status)
            self._emit_task(task.id, on_task_updated)
            return final_status

        effective_workers = 1 if is_auto_route else max(1, min(8, int(max_concurrency)))
        state_lock = threading.Lock()
        current_limit = effective_workers
        sticky_tile_cap: int | None = None
        device_lost_error: str | None = None

        self._repository.update_image_task(task.id, status=ImageTaskStatus.RUNNING)
        self._emit_task(task.id, on_task_updated)

        pending_iter = iter(pending_items)
        exhausted = False
        in_flight: dict[
            Future[tuple[ImageTaskItem, ProcessImageResult, int, bool]], ImageTaskItem
        ] = {}
        stopping_state_emitted = False

        with ThreadPoolExecutor(
            max_workers=effective_workers,
            thread_name_prefix="sr-img",
        ) as executor:
            while True:
                if self._cancel_event.is_set() and not stopping_state_emitted:
                    stopping_state_emitted = True
                    self._repository.update_image_task(task.id, status=ImageTaskStatus.CANCELLING)
                    self._emit_task(task.id, on_task_updated)
                elif (
                    self._pause_event.is_set()
                    and not self._cancel_event.is_set()
                    and not stopping_state_emitted
                ):
                    stopping_state_emitted = True
                    self._repository.update_image_task(task.id, status=ImageTaskStatus.PAUSING)
                    self._emit_task(task.id, on_task_updated)

                can_submit = (
                    not exhausted
                    and not self._pause_event.is_set()
                    and not self._cancel_event.is_set()
                    and device_lost_error is None
                )
                while can_submit:
                    with state_lock:
                        limit = current_limit
                        tile_cap = sticky_tile_cap
                    if len(in_flight) >= limit:
                        break
                    try:
                        next_item = next(pending_iter)
                    except StopIteration:
                        exhausted = True
                        break

                    base_tile = task.params.tile_size
                    if tile_cap is not None:
                        initial_tile = tile_cap if base_tile <= 0 else min(base_tile, tile_cap)
                    else:
                        initial_tile = base_tile

                    fut = executor.submit(
                        self._process_one_item,
                        next_item,
                        task=task,
                        model_index=model_index,
                        initial_tile=initial_tile,
                        on_item_updated=on_item_updated,
                    )
                    in_flight[fut] = next_item

                if not in_flight:
                    break

                completed_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in completed_futs:
                    in_flight.pop(fut, None)
                    item, res, used_tile, saw_oom = fut.result()
                    assert item.id is not None

                    if res.error_code == "device_lost":
                        device_lost_error = res.error or "Vulkan device lost"
                        self._engine_adapter.mark_failed(device_lost_error)
                        self._repository.update_image_item(
                            item.id,
                            status=ImageItemStatus.PENDING,
                            error_msg=device_lost_error,
                        )
                        if on_item_updated is not None:
                            on_item_updated(
                                replace(
                                    item,
                                    status=ImageItemStatus.PENDING,
                                    error_msg=device_lost_error,
                                )
                            )
                        continue

                    if saw_oom:
                        with state_lock:
                            current_limit = max(1, current_limit // 2)
                            if res.data is not None and not res.error and used_tile > 0:
                                sticky_tile_cap = (
                                    used_tile
                                    if sticky_tile_cap is None
                                    else min(sticky_tile_cap, used_tile)
                                )

                    if res.data is not None and not res.error:
                        try:
                            _atomic_write_bytes(Path(item.dst_path), res.data)
                        except OSError as exc:
                            err_msg = f"Failed to write output file: {exc}"
                            self._repository.update_image_item(
                                item.id,
                                status=ImageItemStatus.FAILED,
                                error_msg=err_msg,
                            )
                            updated_item = replace(
                                item,
                                status=ImageItemStatus.FAILED,
                                error_msg=err_msg,
                            )
                        else:
                            self._repository.update_image_item(
                                item.id,
                                status=ImageItemStatus.DONE,
                                in_w=res.in_width,
                                in_h=res.in_height,
                                out_w=res.out_width,
                                out_h=res.out_height,
                                in_fmt=res.in_format,
                                out_fmt=res.format,
                                bit_depth=res.bit_depth,
                                is_animated=res.is_animated,
                                tick_s=res.tick_s,
                                decode_tick_s=res.decode_tick_s,
                                proc_tick_s=res.proc_tick_s,
                                encode_tick_s=res.encode_tick_s,
                                error_msg="",
                            )
                            updated_item = replace(
                                item,
                                status=ImageItemStatus.DONE,
                                in_w=res.in_width,
                                in_h=res.in_height,
                                out_w=res.out_width,
                                out_h=res.out_height,
                                in_fmt=res.in_format,
                                out_fmt=res.format,
                                bit_depth=res.bit_depth,
                                is_animated=res.is_animated,
                                tick_s=res.tick_s,
                                decode_tick_s=res.decode_tick_s,
                                proc_tick_s=res.proc_tick_s,
                                encode_tick_s=res.encode_tick_s,
                                error_msg="",
                            )
                    else:
                        err_msg = res.error or f"Processing failed ({res.error_code})"
                        self._repository.update_image_item(
                            item.id,
                            status=ImageItemStatus.FAILED,
                            error_msg=err_msg,
                        )
                        updated_item = replace(
                            item,
                            status=ImageItemStatus.FAILED,
                            error_msg=err_msg,
                        )

                    self._repository.refresh_image_task_counts(task.id)
                    if on_item_updated is not None:
                        on_item_updated(updated_item)
                    self._emit_task(task.id, on_task_updated)

        _, done, skipped, failed = self._repository.refresh_image_task_counts(task.id)
        if device_lost_error is not None:
            final_status = ImageTaskStatus.PAUSED
        elif self._cancel_event.is_set():
            final_status = ImageTaskStatus.CANCELLED
        elif self._pause_event.is_set():
            final_status = ImageTaskStatus.PAUSED
        else:
            final_status = _converge_terminal_status(done, skipped, failed)

        self._repository.update_image_task(task.id, status=final_status)
        self._emit_task(task.id, on_task_updated)
        return final_status
