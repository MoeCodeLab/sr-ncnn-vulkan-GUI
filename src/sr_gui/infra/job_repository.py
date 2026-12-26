"""Thread-safe SQLite WAL repository for image and video task persistence."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sr_gui.domain.errors import UnsupportedDatabaseVersionError
from sr_gui.domain.jobs import (
    ConflictPolicy,
    ImageItemStatus,
    ImageTask,
    ImageTaskItem,
    ImageTaskParams,
    ImageTaskStatus,
    VideoFrameRateStatus,
    VideoTask,
    VideoTaskParams,
    VideoTaskStatus,
)

logger = logging.getLogger("sr_gui.infra.job_repository")

CURRENT_SCHEMA_VERSION = 1
BATCH_INSERT_SIZE = 500

_INTERRUPTED_IMAGE_STATES = (
    ImageTaskStatus.SCANNING.value,
    ImageTaskStatus.RUNNING.value,
    ImageTaskStatus.PAUSING.value,
    ImageTaskStatus.CANCELLING.value,
)

_INTERRUPTED_VIDEO_STATES = (
    VideoTaskStatus.PROBING.value,
    VideoTaskStatus.RUNNING.value,
    VideoTaskStatus.PAUSING.value,
    VideoTaskStatus.CANCELLING.value,
    VideoTaskStatus.CONCATENATING.value,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS image_tasks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    input_root TEXT,
    input_paths_json TEXT NOT NULL,
    output_root TEXT NOT NULL,
    recursive INTEGER NOT NULL DEFAULT 1,
    conflict_policy TEXT NOT NULL DEFAULT 'skip',
    model_key TEXT NOT NULL,
    tta INTEGER NOT NULL DEFAULT 0,
    params_json TEXT NOT NULL,
    status TEXT NOT NULL,
    total_count INTEGER NOT NULL DEFAULT 0,
    done_count INTEGER NOT NULL DEFAULT 0,
    skipped_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS image_task_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES image_tasks(id) ON DELETE CASCADE,
    src_path TEXT NOT NULL,
    dst_path TEXT NOT NULL,
    status TEXT NOT NULL,
    in_w INTEGER DEFAULT 0,
    in_h INTEGER DEFAULT 0,
    out_w INTEGER DEFAULT 0,
    out_h INTEGER DEFAULT 0,
    in_fmt TEXT DEFAULT '',
    out_fmt TEXT DEFAULT '',
    bit_depth INTEGER DEFAULT 8,
    is_animated INTEGER DEFAULT 0,
    tick_s REAL DEFAULT 0,
    decode_tick_s REAL DEFAULT 0,
    proc_tick_s REAL DEFAULT 0,
    encode_tick_s REAL DEFAULT 0,
    error_msg TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_image_items_task_status
    ON image_task_items(task_id, status);

CREATE TABLE IF NOT EXISTS video_tasks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    src_path TEXT NOT NULL,
    dst_path TEXT NOT NULL,
    work_dir TEXT NOT NULL,
    model_key TEXT NOT NULL,
    tta INTEGER NOT NULL DEFAULT 0,
    params_json TEXT NOT NULL,
    status TEXT NOT NULL,
    is_vfr INTEGER NOT NULL DEFAULT 0,
    vfr_status TEXT NOT NULL DEFAULT 'unknown',
    allow_vfr_to_cfr INTEGER NOT NULL DEFAULT 0,
    total_frames INTEGER NOT NULL DEFAULT 0,
    done_frames INTEGER NOT NULL DEFAULT 0,
    total_segments INTEGER NOT NULL DEFAULT 0,
    done_segments INTEGER NOT NULL DEFAULT 0,
    elapsed_s REAL NOT NULL DEFAULT 0,
    error_msg TEXT DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


@dataclass(frozen=True)
class RecoveryReport:
    """Summary of state recovery actions executed at application startup."""

    paused_image_tasks: int = 0
    reset_scanning_tasks: int = 0
    reset_processing_items: int = 0
    removed_tmp_files: int = 0
    paused_video_tasks: int = 0
    refreshed_video_manifests: int = 0


_VIDEO_MUX_TMP_NAME_RE = re.compile(r"^\..+\.sr_mux_[A-Za-z0-9_-]+\.tmp(?:\.[A-Za-z0-9]+)?$")


def _cleanup_owned_video_mux_tmp(work_dir: str, dst_path: str) -> int:
    """Delete only a task-owned mux temp file explicitly recorded in ``manifest.json``."""
    if not work_dir:
        return 0
    manifest_path = Path(work_dir) / "manifest.json"
    if not manifest_path.is_file():
        return 0
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(
            "Failed to inspect video manifest %s for temp cleanup: %s", manifest_path, exc
        )
        return 0
    if not isinstance(data, dict):
        return 0
    record = data.get("pending_mux_tmp")
    if not isinstance(record, dict):
        return 0

    raw_path = str(record.get("path") or "").strip()
    raw_name = str(record.get("name") or "").strip()
    raw_dir = str(record.get("output_dir") or "").strip()
    if not raw_path or not raw_name or not raw_dir:
        return 0
    if not _VIDEO_MUX_TMP_NAME_RE.fullmatch(raw_name):
        logger.warning(
            "Refusing to remove unverified video temp entry %r from %s", raw_name, manifest_path
        )
        return 0

    try:
        tmp_resolved = Path(raw_path).resolve()
        dir_resolved = Path(raw_dir).resolve()
        dst_resolved = Path(dst_path).resolve() if dst_path else None
    except OSError:
        return 0

    if tmp_resolved.name != raw_name or tmp_resolved.parent != dir_resolved:
        return 0
    if dst_resolved is not None and (
        tmp_resolved.parent != dst_resolved.parent or tmp_resolved == dst_resolved
    ):
        return 0

    removed = 0
    if tmp_resolved.is_file():
        try:
            tmp_resolved.unlink()
            removed = 1
        except OSError as exc:
            logger.warning("Failed to remove orphan video temp file %s: %s", tmp_resolved, exc)
            return 0

    data.pop("pending_mux_tmp", None)
    tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
    try:
        tmp_manifest.write_text(
            json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_manifest, manifest_path)
    except OSError as exc:
        logger.warning("Failed to clear pending_mux_tmp in %s: %s", manifest_path, exc)
    return removed


def _read_manifest_progress(work_dir: str) -> tuple[int, int] | None:
    """Read derived ``(done_frames, done_segments)`` from ``manifest.json``."""
    manifest_path = Path(work_dir) / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        segments = data.get("segments")
        if not isinstance(segments, list):
            return None
        done_segments = 0
        done_frames = 0
        for seg in segments:
            if isinstance(seg, dict) and seg.get("status") == "done":
                done_segments += 1
                done_frames += int(seg.get("actual_frames", 0) or 0)
        return done_frames, done_segments
    except Exception as exc:
        logger.warning("Failed to parse video manifest %s: %s", manifest_path, exc)
        return None


def _row_to_image_task(row: sqlite3.Row) -> ImageTask:
    paths_raw = json.loads(str(row["input_paths_json"]))
    params_raw = json.loads(str(row["params_json"]))
    return ImageTask(
        id=str(row["id"]),
        name=str(row["name"]),
        input_root=str(row["input_root"]) if row["input_root"] is not None else None,
        input_paths=tuple(str(p) for p in paths_raw),
        output_root=str(row["output_root"]),
        recursive=bool(row["recursive"]),
        conflict_policy=ConflictPolicy(str(row["conflict_policy"])),
        model_key=str(row["model_key"]),
        tta=bool(row["tta"]),
        params=ImageTaskParams.from_dict(params_raw),
        status=ImageTaskStatus(str(row["status"])),
        total_count=int(row["total_count"]),
        done_count=int(row["done_count"]),
        skipped_count=int(row["skipped_count"]),
        failed_count=int(row["failed_count"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _row_to_image_item(row: sqlite3.Row) -> ImageTaskItem:
    return ImageTaskItem(
        id=int(row["id"]),
        task_id=str(row["task_id"]),
        src_path=str(row["src_path"]),
        dst_path=str(row["dst_path"]),
        status=ImageItemStatus(str(row["status"])),
        in_w=int(row["in_w"] or 0),
        in_h=int(row["in_h"] or 0),
        out_w=int(row["out_w"] or 0),
        out_h=int(row["out_h"] or 0),
        in_fmt=str(row["in_fmt"] or ""),
        out_fmt=str(row["out_fmt"] or ""),
        bit_depth=int(row["bit_depth"] or 8),
        is_animated=bool(row["is_animated"]),
        tick_s=float(row["tick_s"] or 0.0),
        decode_tick_s=float(row["decode_tick_s"] or 0.0),
        proc_tick_s=float(row["proc_tick_s"] or 0.0),
        encode_tick_s=float(row["encode_tick_s"] or 0.0),
        error_msg=str(row["error_msg"] or ""),
    )


def _parse_vfr_status(raw: Any, is_vfr: bool) -> VideoFrameRateStatus:
    try:
        status = VideoFrameRateStatus(str(raw or "").strip().lower())
    except ValueError:
        status = VideoFrameRateStatus.VFR if is_vfr else VideoFrameRateStatus.UNKNOWN
    if is_vfr and status == VideoFrameRateStatus.UNKNOWN:
        return VideoFrameRateStatus.VFR
    return status


def _row_to_video_task(row: sqlite3.Row) -> VideoTask:
    params_raw = json.loads(str(row["params_json"]))
    is_vfr_val = bool(row["is_vfr"])
    raw_vfr_status = row["vfr_status"] if "vfr_status" in row.keys() else None
    return VideoTask(
        id=str(row["id"]),
        name=str(row["name"]),
        src_path=str(row["src_path"]),
        dst_path=str(row["dst_path"]),
        work_dir=str(row["work_dir"]),
        model_key=str(row["model_key"]),
        tta=bool(row["tta"]),
        params=VideoTaskParams.from_dict(params_raw),
        status=VideoTaskStatus(str(row["status"])),
        is_vfr=is_vfr_val,
        vfr_status=_parse_vfr_status(raw_vfr_status, is_vfr_val),
        allow_vfr_to_cfr=bool(row["allow_vfr_to_cfr"]),
        total_frames=int(row["total_frames"]),
        done_frames=int(row["done_frames"]),
        total_segments=int(row["total_segments"]),
        done_segments=int(row["done_segments"]),
        elapsed_s=float(row["elapsed_s"]),
        error_msg=str(row["error_msg"] or ""),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


class JobRepository:
    """Synchronous lock-protected SQLite WAL repository for task state."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        try:
            self._initialize_schema()
        except Exception:
            self._conn.close()
            self._closed = True
            raise

    @property
    def db_path(self) -> Path:
        """Return the underlying SQLite file path."""
        return self._db_path

    def _initialize_schema(self) -> None:
        # Check user_version before enabling WAL or executing any writes.
        version_row = self._conn.execute("PRAGMA user_version").fetchone()
        version = int(version_row[0]) if version_row else 0
        if version > CURRENT_SCHEMA_VERSION:
            raise UnsupportedDatabaseVersionError(version, CURRENT_SCHEMA_VERSION)

        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")

        self._conn.execute("BEGIN")
        try:
            for statement in _SCHEMA_SQL.strip().split(";"):
                sql = statement.strip()
                if sql:
                    self._conn.execute(sql)
            # Backfill vfr_status column cleanly for existing v1 databases.
            v_cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(video_tasks)").fetchall()
            }
            if "vfr_status" not in v_cols:
                self._conn.execute(
                    "ALTER TABLE video_tasks ADD COLUMN vfr_status TEXT NOT NULL DEFAULT 'unknown'"
                )
                self._conn.execute("UPDATE video_tasks SET vfr_status = 'vfr' WHERE is_vfr != 0")
            if version < CURRENT_SCHEMA_VERSION:
                self._conn.execute(f"PRAGMA user_version = {CURRENT_SCHEMA_VERSION}")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Checkpoint WAL and close the SQLite connection."""
        with self._lock:
            if self._closed:
                return
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error as exc:
                logger.warning("WAL checkpoint failed on close: %s", exc)
            finally:
                self._conn.close()
                self._closed = True

    # ------------------------------------------------------------------
    # Image tasks
    # ------------------------------------------------------------------

    def create_image_task(self, task: ImageTask) -> ImageTask:
        """Insert a new ``ImageTask`` row."""
        now = time.time()
        created_at = task.created_at or now
        updated_at = task.updated_at or now
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO image_tasks (
                    id, name, input_root, input_paths_json, output_root,
                    recursive, conflict_policy, model_key, tta, params_json,
                    status, total_count, done_count, skipped_count, failed_count,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.id,
                    task.name,
                    task.input_root,
                    json.dumps(list(task.input_paths), ensure_ascii=False),
                    task.output_root,
                    int(task.recursive),
                    task.conflict_policy.value,
                    task.model_key,
                    int(task.tta),
                    json.dumps(task.params.to_dict(), ensure_ascii=False),
                    task.status.value,
                    int(task.total_count),
                    int(task.done_count),
                    int(task.skipped_count),
                    int(task.failed_count),
                    created_at,
                    updated_at,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM image_tasks WHERE id = ?",
                (task.id,),
            ).fetchone()
        return _row_to_image_task(row)

    def get_image_task(self, task_id: str) -> ImageTask | None:
        """Fetch an ``ImageTask`` by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM image_tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
        return _row_to_image_task(row) if row is not None else None

    def list_image_tasks(self) -> list[ImageTask]:
        """Return all ``ImageTask`` records ordered by creation time."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM image_tasks ORDER BY created_at ASC, id ASC"
            ).fetchall()
        return [_row_to_image_task(r) for r in rows]

    def update_image_task(
        self,
        task_id: str,
        *,
        status: ImageTaskStatus | None = None,
        total_count: int | None = None,
        done_count: int | None = None,
        skipped_count: int | None = None,
        failed_count: int | None = None,
        params: ImageTaskParams | None = None,
        model_key: str | None = None,
        tta: bool | None = None,
    ) -> None:
        """Update selected columns on an ``ImageTask``."""
        updates: list[str] = ["updated_at = ?"]
        values: list[Any] = [time.time()]
        if status is not None:
            updates.append("status = ?")
            values.append(status.value)
        if total_count is not None:
            updates.append("total_count = ?")
            values.append(int(total_count))
        if done_count is not None:
            updates.append("done_count = ?")
            values.append(int(done_count))
        if skipped_count is not None:
            updates.append("skipped_count = ?")
            values.append(int(skipped_count))
        if failed_count is not None:
            updates.append("failed_count = ?")
            values.append(int(failed_count))
        if params is not None:
            updates.append("params_json = ?")
            values.append(json.dumps(params.to_dict(), ensure_ascii=False))
        if model_key is not None:
            updates.append("model_key = ?")
            values.append(model_key)
        if tta is not None:
            updates.append("tta = ?")
            values.append(int(tta))
        values.append(task_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE image_tasks SET {', '.join(updates)} WHERE id = ?",
                values,
            )

    def delete_image_task(self, task_id: str) -> None:
        """Delete an ``ImageTask`` and cascade-delete its items."""
        with self._lock:
            self._conn.execute("DELETE FROM image_tasks WHERE id = ?", (task_id,))

    # ------------------------------------------------------------------
    # Image task items
    # ------------------------------------------------------------------

    def bulk_insert_image_items(
        self,
        task_id: str,
        items: Sequence[ImageTaskItem],
        *,
        batch_size: int = BATCH_INSERT_SIZE,
    ) -> int:
        """Insert ``image_task_items`` in batched transactions."""
        if not items:
            return 0
        chunk_size = max(1, int(batch_size))
        inserted = 0
        with self._lock:
            for start in range(0, len(items), chunk_size):
                chunk = items[start : start + chunk_size]
                self._conn.execute("BEGIN")
                try:
                    self._conn.executemany(
                        """
                        INSERT INTO image_task_items (
                            task_id, src_path, dst_path, status,
                            in_w, in_h, out_w, out_h, in_fmt, out_fmt,
                            bit_depth, is_animated, tick_s, decode_tick_s,
                            proc_tick_s, encode_tick_s, error_msg
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                task_id,
                                item.src_path,
                                item.dst_path,
                                item.status.value,
                                int(item.in_w),
                                int(item.in_h),
                                int(item.out_w),
                                int(item.out_h),
                                item.in_fmt,
                                item.out_fmt,
                                int(item.bit_depth),
                                int(item.is_animated),
                                float(item.tick_s),
                                float(item.decode_tick_s),
                                float(item.proc_tick_s),
                                float(item.encode_tick_s),
                                item.error_msg,
                            )
                            for item in chunk
                        ],
                    )
                    self._conn.execute("COMMIT")
                    inserted += len(chunk)
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise
        return inserted

    def list_image_items(
        self,
        task_id: str,
        *,
        status: ImageItemStatus | None = None,
    ) -> list[ImageTaskItem]:
        """List items belonging to ``task_id``, optionally filtered by status."""
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM image_task_items
                    WHERE task_id = ? AND status = ?
                    ORDER BY id ASC
                    """,
                    (task_id, status.value),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM image_task_items WHERE task_id = ? ORDER BY id ASC",
                    (task_id,),
                ).fetchall()
        return [_row_to_image_item(r) for r in rows]

    def update_image_item(
        self,
        item_id: int,
        *,
        status: ImageItemStatus | None = None,
        in_w: int | None = None,
        in_h: int | None = None,
        out_w: int | None = None,
        out_h: int | None = None,
        in_fmt: str | None = None,
        out_fmt: str | None = None,
        bit_depth: int | None = None,
        is_animated: bool | None = None,
        tick_s: float | None = None,
        decode_tick_s: float | None = None,
        proc_tick_s: float | None = None,
        encode_tick_s: float | None = None,
        error_msg: str | None = None,
    ) -> None:
        """Update selected columns on an ``ImageTaskItem``."""
        updates: list[str] = []
        values: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            values.append(status.value)
        if in_w is not None:
            updates.append("in_w = ?")
            values.append(int(in_w))
        if in_h is not None:
            updates.append("in_h = ?")
            values.append(int(in_h))
        if out_w is not None:
            updates.append("out_w = ?")
            values.append(int(out_w))
        if out_h is not None:
            updates.append("out_h = ?")
            values.append(int(out_h))
        if in_fmt is not None:
            updates.append("in_fmt = ?")
            values.append(in_fmt)
        if out_fmt is not None:
            updates.append("out_fmt = ?")
            values.append(out_fmt)
        if bit_depth is not None:
            updates.append("bit_depth = ?")
            values.append(int(bit_depth))
        if is_animated is not None:
            updates.append("is_animated = ?")
            values.append(int(is_animated))
        if tick_s is not None:
            updates.append("tick_s = ?")
            values.append(float(tick_s))
        if decode_tick_s is not None:
            updates.append("decode_tick_s = ?")
            values.append(float(decode_tick_s))
        if proc_tick_s is not None:
            updates.append("proc_tick_s = ?")
            values.append(float(proc_tick_s))
        if encode_tick_s is not None:
            updates.append("encode_tick_s = ?")
            values.append(float(encode_tick_s))
        if error_msg is not None:
            updates.append("error_msg = ?")
            values.append(error_msg)
        if not updates:
            return
        values.append(int(item_id))
        with self._lock:
            self._conn.execute(
                f"UPDATE image_task_items SET {', '.join(updates)} WHERE id = ?",
                values,
            )

    def reset_failed_image_items(self, task_id: str) -> int:
        """Reset all ``FAILED`` items for ``task_id`` back to ``PENDING``."""
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE image_task_items
                SET status = ?, error_msg = ''
                WHERE task_id = ? AND status = ?
                """,
                (ImageItemStatus.PENDING.value, task_id, ImageItemStatus.FAILED.value),
            )
            return int(cur.rowcount)

    def clear_image_items(self, task_id: str) -> int:
        """Delete all item rows belonging to ``task_id``."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM image_task_items WHERE task_id = ?",
                (task_id,),
            )
            return int(cur.rowcount)

    def refresh_image_task_counts(self, task_id: str) -> tuple[int, int, int, int]:
        """Recompute and persist ``(total, done, skipped, failed)`` counts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM image_task_items
                WHERE task_id = ?
                GROUP BY status
                """,
                (task_id,),
            ).fetchall()
            counts = {str(r["status"]): int(r["cnt"]) for r in rows}
            total = sum(counts.values())
            done = counts.get(ImageItemStatus.DONE.value, 0)
            skipped = counts.get(ImageItemStatus.SKIPPED.value, 0)
            failed = counts.get(ImageItemStatus.FAILED.value, 0)
            self._conn.execute(
                """
                UPDATE image_tasks
                SET total_count = ?, done_count = ?, skipped_count = ?,
                    failed_count = ?, updated_at = ?
                WHERE id = ?
                """,
                (total, done, skipped, failed, time.time(), task_id),
            )
        return total, done, skipped, failed

    # ------------------------------------------------------------------
    # Video tasks
    # ------------------------------------------------------------------

    def create_video_task(self, task: VideoTask) -> VideoTask:
        """Insert a new ``VideoTask`` row."""
        now = time.time()
        created_at = task.created_at or now
        updated_at = task.updated_at or now
        effective_vfr_status = (
            VideoFrameRateStatus.VFR
            if (task.is_vfr and task.vfr_status == VideoFrameRateStatus.UNKNOWN)
            else task.vfr_status
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO video_tasks (
                    id, name, src_path, dst_path, work_dir,
                    model_key, tta, params_json, status,
                    is_vfr, vfr_status, allow_vfr_to_cfr, total_frames, done_frames,
                    total_segments, done_segments, elapsed_s, error_msg,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.id,
                    task.name,
                    task.src_path,
                    task.dst_path,
                    task.work_dir,
                    task.model_key,
                    int(task.tta),
                    json.dumps(task.params.to_dict(), ensure_ascii=False),
                    task.status.value,
                    int(task.is_vfr or effective_vfr_status == VideoFrameRateStatus.VFR),
                    effective_vfr_status.value,
                    int(task.allow_vfr_to_cfr),
                    int(task.total_frames),
                    int(task.done_frames),
                    int(task.total_segments),
                    int(task.done_segments),
                    float(task.elapsed_s),
                    task.error_msg,
                    created_at,
                    updated_at,
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM video_tasks WHERE id = ?",
                (task.id,),
            ).fetchone()
        return _row_to_video_task(row)

    def get_video_task(self, task_id: str) -> VideoTask | None:
        """Fetch a ``VideoTask`` by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM video_tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
        return _row_to_video_task(row) if row is not None else None

    def list_video_tasks(self) -> list[VideoTask]:
        """Return all ``VideoTask`` records ordered by creation time."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM video_tasks ORDER BY created_at ASC, id ASC"
            ).fetchall()
        return [_row_to_video_task(r) for r in rows]

    def update_video_task(
        self,
        task_id: str,
        *,
        status: VideoTaskStatus | None = None,
        is_vfr: bool | None = None,
        vfr_status: VideoFrameRateStatus | None = None,
        allow_vfr_to_cfr: bool | None = None,
        total_frames: int | None = None,
        done_frames: int | None = None,
        total_segments: int | None = None,
        done_segments: int | None = None,
        elapsed_s: float | None = None,
        error_msg: str | None = None,
        params: VideoTaskParams | None = None,
    ) -> None:
        """Update selected columns on a ``VideoTask``."""
        updates: list[str] = ["updated_at = ?"]
        values: list[Any] = [time.time()]
        if status is not None:
            updates.append("status = ?")
            values.append(status.value)
        if vfr_status is not None:
            updates.append("vfr_status = ?")
            values.append(vfr_status.value)
            if is_vfr is None:
                updates.append("is_vfr = ?")
                values.append(int(vfr_status == VideoFrameRateStatus.VFR))
        if is_vfr is not None:
            updates.append("is_vfr = ?")
            values.append(int(is_vfr))
            if vfr_status is None:
                updates.append("vfr_status = ?")
                values.append(
                    VideoFrameRateStatus.VFR.value if is_vfr else VideoFrameRateStatus.CFR.value
                )
        if allow_vfr_to_cfr is not None:
            updates.append("allow_vfr_to_cfr = ?")
            values.append(int(allow_vfr_to_cfr))
        if total_frames is not None:
            updates.append("total_frames = ?")
            values.append(int(total_frames))
        if done_frames is not None:
            updates.append("done_frames = ?")
            values.append(int(done_frames))
        if total_segments is not None:
            updates.append("total_segments = ?")
            values.append(int(total_segments))
        if done_segments is not None:
            updates.append("done_segments = ?")
            values.append(int(done_segments))
        if elapsed_s is not None:
            updates.append("elapsed_s = ?")
            values.append(float(elapsed_s))
        if error_msg is not None:
            updates.append("error_msg = ?")
            values.append(error_msg)
        if params is not None:
            updates.append("params_json = ?")
            values.append(json.dumps(params.to_dict(), ensure_ascii=False))
        values.append(task_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE video_tasks SET {', '.join(updates)} WHERE id = ?",
                values,
            )

    def delete_video_task(self, task_id: str) -> None:
        """Delete a ``VideoTask`` row."""
        with self._lock:
            self._conn.execute("DELETE FROM video_tasks WHERE id = ?", (task_id,))

    # ------------------------------------------------------------------
    # Startup crash recovery
    # ------------------------------------------------------------------

    def recover_interrupted_tasks(self) -> RecoveryReport:
        """Recover interrupted image/video tasks and clean orphaned ``.sr_tmp`` files."""
        now = time.time()
        paused_images = 0
        reset_scanning = 0
        reset_items = 0
        removed_tmp = 0
        paused_videos = 0
        refreshed_manifests = 0

        with self._lock:
            self._conn.execute("BEGIN")
            try:
                placeholders = ",".join("?" for _ in _INTERRUPTED_IMAGE_STATES)
                img_rows = self._conn.execute(
                    f"SELECT id, status FROM image_tasks WHERE status IN ({placeholders})",
                    _INTERRUPTED_IMAGE_STATES,
                ).fetchall()
                for row in img_rows:
                    task_id = str(row["id"])
                    old_status = str(row["status"])
                    if old_status == ImageTaskStatus.SCANNING.value:
                        self._conn.execute(
                            "DELETE FROM image_task_items WHERE task_id = ?",
                            (task_id,),
                        )
                        self._conn.execute(
                            """
                            UPDATE image_tasks
                            SET status = ?, total_count = 0, done_count = 0,
                                skipped_count = 0, failed_count = 0, updated_at = ?
                            WHERE id = ?
                            """,
                            (ImageTaskStatus.PAUSED.value, now, task_id),
                        )
                        reset_scanning += 1
                    else:
                        self._conn.execute(
                            "UPDATE image_tasks SET status = ?, updated_at = ? WHERE id = ?",
                            (ImageTaskStatus.PAUSED.value, now, task_id),
                        )
                    paused_images += 1

                proc_rows = self._conn.execute(
                    "SELECT id, dst_path FROM image_task_items WHERE status = ?",
                    (ImageItemStatus.PROCESSING.value,),
                ).fetchall()
                for row in proc_rows:
                    tmp_path = Path(f"{row['dst_path']}.sr_tmp")
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                            removed_tmp += 1
                        except OSError as exc:
                            logger.warning(
                                "Failed to remove orphan temp file %s: %s", tmp_path, exc
                            )
                    self._conn.execute(
                        "UPDATE image_task_items SET status = ? WHERE id = ?",
                        (ImageItemStatus.PENDING.value, int(row["id"])),
                    )
                    reset_items += 1

                v_placeholders = ",".join("?" for _ in _INTERRUPTED_VIDEO_STATES)
                vid_rows = self._conn.execute(
                    "SELECT id, status, dst_path, work_dir FROM video_tasks "
                    f"WHERE status IN ({v_placeholders})",
                    _INTERRUPTED_VIDEO_STATES,
                ).fetchall()
                for row in vid_rows:
                    task_id = str(row["id"])
                    dst_str = str(row["dst_path"] or "")
                    work_dir_str = str(row["work_dir"] or "")
                    removed_tmp += _cleanup_owned_video_mux_tmp(work_dir_str, dst_str)
                    self._conn.execute(
                        "UPDATE video_tasks SET status = ?, updated_at = ? WHERE id = ?",
                        (VideoTaskStatus.PAUSED.value, now, task_id),
                    )
                    paused_videos += 1

                # Refresh derived progress cache from manifest.json for paused video tasks.
                paused_vid_rows = self._conn.execute(
                    "SELECT id, work_dir FROM video_tasks WHERE status = ?",
                    (VideoTaskStatus.PAUSED.value,),
                ).fetchall()
                for row in paused_vid_rows:
                    progress = _read_manifest_progress(str(row["work_dir"]))
                    if progress is not None:
                        done_frames, done_segments = progress
                        self._conn.execute(
                            """
                            UPDATE video_tasks
                            SET done_frames = ?, done_segments = ?, updated_at = ?
                            WHERE id = ?
                            """,
                            (done_frames, done_segments, now, str(row["id"])),
                        )
                        refreshed_manifests += 1

                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        return RecoveryReport(
            paused_image_tasks=paused_images,
            reset_scanning_tasks=reset_scanning,
            reset_processing_items=reset_items,
            removed_tmp_files=removed_tmp,
            paused_video_tasks=paused_videos,
            refreshed_video_manifests=refreshed_manifests,
        )
