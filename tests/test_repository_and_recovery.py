from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from sr_gui.domain.errors import UnsupportedDatabaseVersionError
from sr_gui.domain.jobs import (
    ConflictPolicy,
    ImageItemStatus,
    ImageTask,
    ImageTaskItem,
    ImageTaskParams,
    ImageTaskStatus,
    QualityPreset,
    VideoTask,
    VideoTaskParams,
    VideoTaskStatus,
)
from sr_gui.infra.job_repository import CURRENT_SCHEMA_VERSION, JobRepository


def _make_image_task(
    task_id: str,
    status: ImageTaskStatus = ImageTaskStatus.QUEUED,
    output_root: str = "/out",
) -> ImageTask:
    return ImageTask(
        id=task_id,
        name=f"Task {task_id}",
        input_root="/in",
        input_paths=("/in",),
        output_root=output_root,
        recursive=True,
        conflict_policy=ConflictPolicy.RENAME,
        model_key="builtin:WAIFU2X_CUNET_UP2X",
        tta=False,
        params=ImageTaskParams(scale=2.0, output_format="auto", tile_size=100),
        status=status,
    )


def _make_video_task(
    task_id: str,
    work_dir: Path,
    status: VideoTaskStatus = VideoTaskStatus.QUEUED,
) -> VideoTask:
    return VideoTask(
        id=task_id,
        name=f"Video {task_id}",
        src_path="/in/video.mkv",
        dst_path="/out/video_sr.mkv",
        work_dir=str(work_dir),
        model_key="builtin:REALESRGAN_ANIMAVIDEOV3_UP2X",
        tta=False,
        params=VideoTaskParams(scale=2.0, container="mkv", quality_preset=QualityPreset.HIGH),
        status=status,
        total_frames=200,
        total_segments=4,
    )


def test_schema_pragmas_and_close_checkpoint(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.db"
    repo = JobRepository(db_path)
    try:
        with sqlite3.connect(str(db_path)) as conn:
            ver = conn.execute("PRAGMA user_version").fetchone()[0]
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert ver == CURRENT_SCHEMA_VERSION
            assert mode.lower() == "wal"
    finally:
        repo.close()


def test_rejects_newer_user_version(tmp_path: Path) -> None:
    db_path = tmp_path / "future.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA user_version = 99")
    conn.commit()
    conn.close()

    with pytest.raises(UnsupportedDatabaseVersionError) as exc_info:
        JobRepository(db_path)
    assert exc_info.value.version == 99
    assert exc_info.value.max_supported == CURRENT_SCHEMA_VERSION


def test_image_task_crud_and_batched_items(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "tasks.db")
    try:
        created = repo.create_image_task(_make_image_task("img-1"))
        assert created.id == "img-1"
        assert repo.get_image_task("img-1") is not None
        assert len(repo.list_image_tasks()) == 1

        # Insert more than one batch (500) to exercise multi-chunk transactions.
        items = [
            ImageTaskItem(
                id=None,
                task_id="img-1",
                src_path=f"/in/{i}.png",
                dst_path=f"/out/{i}.png",
                status=ImageItemStatus.PENDING,
            )
            for i in range(520)
        ]
        inserted = repo.bulk_insert_image_items("img-1", items)
        assert inserted == 520

        fetched = repo.list_image_items("img-1")
        assert len(fetched) == 520

        assert fetched[0].id is not None
        assert fetched[1].id is not None
        repo.update_image_item(
            fetched[0].id,
            status=ImageItemStatus.DONE,
            in_w=100,
            in_h=80,
            out_w=200,
            out_h=160,
            in_fmt="png",
            out_fmt="png",
            tick_s=0.5,
            decode_tick_s=0.05,
            proc_tick_s=0.4,
            encode_tick_s=0.05,
        )
        repo.update_image_item(fetched[1].id, status=ImageItemStatus.FAILED, error_msg="boom")

        counts = repo.refresh_image_task_counts("img-1")
        assert counts == (520, 1, 0, 1)

        reset_cnt = repo.reset_failed_image_items("img-1")
        assert reset_cnt == 1
        assert repo.refresh_image_task_counts("img-1") == (520, 1, 0, 0)

        repo.update_image_task("img-1", status=ImageTaskStatus.COMPLETED)
        updated = repo.get_image_task("img-1")
        assert updated is not None and updated.status == ImageTaskStatus.COMPLETED

        repo.delete_image_task("img-1")
        assert repo.get_image_task("img-1") is None
        assert repo.list_image_items("img-1") == []
    finally:
        repo.close()


def test_video_task_crud(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "tasks.db")
    try:
        work_dir = tmp_path / "work" / "vid-1"
        repo.create_video_task(_make_video_task("vid-1", work_dir))
        repo.update_video_task(
            "vid-1",
            status=VideoTaskStatus.RUNNING,
            is_vfr=True,
            allow_vfr_to_cfr=True,
            done_frames=50,
            done_segments=1,
            elapsed_s=12.5,
        )
        vt = repo.get_video_task("vid-1")
        assert vt is not None
        assert vt.status == VideoTaskStatus.RUNNING
        assert vt.is_vfr is True
        assert vt.allow_vfr_to_cfr is True
        assert vt.done_frames == 50
        assert vt.done_segments == 1
        assert len(repo.list_video_tasks()) == 1

        repo.delete_video_task("vid-1")
        assert repo.get_video_task("vid-1") is None
    finally:
        repo.close()


def test_recover_interrupted_tasks_cleans_tmp_and_refreshes_manifest(tmp_path: Path) -> None:
    repo = JobRepository(tmp_path / "tasks.db")
    try:
        # 1. SCANNING image task -> PAUSED, incomplete items wiped
        repo.create_image_task(_make_image_task("scan-1", status=ImageTaskStatus.SCANNING))
        repo.bulk_insert_image_items(
            "scan-1",
            [
                ImageTaskItem(
                    id=None,
                    task_id="scan-1",
                    src_path="/in/a.png",
                    dst_path=str(tmp_path / "a.png"),
                    status=ImageItemStatus.PENDING,
                )
            ],
        )

        # 2. RUNNING image task with PROCESSING item + orphan .sr_tmp
        dst_file = tmp_path / "out_b.png"
        orphan_tmp = Path(f"{dst_file}.sr_tmp")
        orphan_tmp.write_bytes(b"partial")
        repo.create_image_task(_make_image_task("run-1", status=ImageTaskStatus.RUNNING))
        repo.bulk_insert_image_items(
            "run-1",
            [
                ImageTaskItem(
                    id=None,
                    task_id="run-1",
                    src_path="/in/b.png",
                    dst_path=str(dst_file),
                    status=ImageItemStatus.PROCESSING,
                )
            ],
        )

        # 3. CONCATENATING video task with committed segments in manifest.json:
        #    - Unowned preexisting out_video.sr_tmp.mp4 MUST remain untouched (V6-01)
        #    - Task-owned pending_mux_tmp recorded in manifest.json MUST be cleaned
        work_dir = tmp_path / "vid_work" / "vid-run"
        work_dir.mkdir(parents=True)
        vid_dst = tmp_path / "out_video.mp4"
        foreign_sr_tmp = vid_dst.with_name(f"{vid_dst.stem}.sr_tmp{vid_dst.suffix}")
        foreign_sr_tmp.write_bytes(b"foreign-user-video-bytes")
        owned_mux_tmp = tmp_path / ".out_video.sr_mux_deadbeef.tmp.mp4"
        owned_mux_tmp.write_bytes(b"partial-mux")
        manifest = {
            "manifest_version": 1,
            "pending_mux_tmp": {
                "path": str(owned_mux_tmp.resolve()),
                "name": owned_mux_tmp.name,
                "output_dir": str(tmp_path.resolve()),
            },
            "segments": [
                {"index": 0, "actual_frames": 60, "status": "done"},
                {"index": 1, "actual_frames": 55, "status": "done"},
                {"index": 2, "actual_frames": 30, "status": "pending"},
            ],
        }
        (work_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        vid_task_obj = _make_video_task("vid-run", work_dir, status=VideoTaskStatus.CONCATENATING)
        vid_task_obj = VideoTask(
            id=vid_task_obj.id,
            name=vid_task_obj.name,
            src_path=vid_task_obj.src_path,
            dst_path=str(vid_dst),
            work_dir=vid_task_obj.work_dir,
            model_key=vid_task_obj.model_key,
            tta=vid_task_obj.tta,
            params=vid_task_obj.params,
            status=VideoTaskStatus.CONCATENATING,
        )
        repo.create_video_task(vid_task_obj)

        # 4. PROBING video task with NO pending_mux_tmp must NOT touch foreign .sr_tmp file
        probing_work = tmp_path / "vid_work" / "vid-probe"
        probing_work.mkdir(parents=True)
        probing_dst = tmp_path / "clip_sr.mp4"
        probing_foreign_tmp = probing_dst.with_name("clip_sr.sr_tmp.mp4")
        probing_foreign_tmp.write_bytes(b"other-program-file")
        probing_task = _make_video_task("vid-probe", probing_work, status=VideoTaskStatus.PROBING)
        probing_task = VideoTask(
            id=probing_task.id,
            name=probing_task.name,
            src_path=probing_task.src_path,
            dst_path=str(probing_dst),
            work_dir=probing_task.work_dir,
            model_key=probing_task.model_key,
            tta=probing_task.tta,
            params=probing_task.params,
            status=VideoTaskStatus.PROBING,
        )
        repo.create_video_task(probing_task)

        report = repo.recover_interrupted_tasks()

        assert report.paused_image_tasks == 2
        assert report.reset_scanning_tasks == 1
        assert report.reset_processing_items == 1
        assert report.removed_tmp_files == 2
        assert report.paused_video_tasks == 2
        assert report.refreshed_video_manifests == 1

        assert not orphan_tmp.exists()
        assert not owned_mux_tmp.exists()
        assert foreign_sr_tmp.read_bytes() == b"foreign-user-video-bytes"
        assert probing_foreign_tmp.read_bytes() == b"other-program-file"
        cleaned_manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "pending_mux_tmp" not in cleaned_manifest
        scan_task = repo.get_image_task("scan-1")
        assert scan_task is not None and scan_task.status == ImageTaskStatus.PAUSED
        assert repo.list_image_items("scan-1") == []

        run_task = repo.get_image_task("run-1")
        assert run_task is not None and run_task.status == ImageTaskStatus.PAUSED
        run_items = repo.list_image_items("run-1")
        assert len(run_items) == 1
        assert run_items[0].status == ImageItemStatus.PENDING

        vid_task = repo.get_video_task("vid-run")
        assert vid_task is not None
        assert vid_task.status == VideoTaskStatus.PAUSED
        assert vid_task.done_segments == 2
        assert vid_task.done_frames == 115
    finally:
        repo.close()
