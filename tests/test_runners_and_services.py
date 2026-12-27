from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from conftest import (
    FakeFfprobeNotFoundError,
    FakeHttpTransport,
    FakeIncompatibleSubtitleError,
    FakeManifestMismatchError,
    FakeSrModule,
    FakeVfrConfirmationRequiredError,
    FakeVideoModule,
    FakeVulkanDeviceLostError,
    make_animated_gif_bytes,
    make_png_bytes,
)
from sr_gui.core.compare_service import CompareService
from sr_gui.core.config_store import ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_planner import ImagePlanner
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService, detect_nested_models_dir
from sr_gui.core.scheduler import TaskScheduler
from sr_gui.core.update_checker import (
    UpdateChecker,
    is_allowed_release_url,
    is_newer_version,
    parse_semver,
)
from sr_gui.core.video_runner import (
    MIN_FREE_BYTES,
    VideoBatchRunner,
    estimate_video_disk_requirements,
)
from sr_gui.domain.compare import CompareEntryKind
from sr_gui.domain.errors import DomainError, EngineBusyError
from sr_gui.domain.jobs import (
    ConflictPolicy,
    FfmpegCapabilities,
    ImageItemStatus,
    ImageTask,
    ImageTaskItem,
    ImageTaskParams,
    ImageTaskStatus,
    QualityPreset,
    VideoTaskParams,
    VideoTaskStatus,
)
from sr_gui.domain.models import (
    CustomModelSpec,
    EngineInitConfig,
    HealthStatus,
    HttpResponse,
    SmokeTestResult,
)
from sr_gui.infra.image_decode_proxy import ImageDecodeProxy
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.sr_adapter import EngineState, SrEngineAdapter
from sr_gui.version import REPO_URL


class _FakeSmokeTester:
    def __init__(self, result: SmokeTestResult) -> None:
        self.result = result
        self.calls: list[CustomModelSpec] = []

    def run(self, spec: CustomModelSpec, *, timeout_s: float = 30.0) -> SmokeTestResult:
        self.calls.append(spec)
        return self.result


def _touch_model_files(base: Path, subdir: str, name: str) -> None:
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{name}.param").write_text("p", encoding="utf-8")
    (target / f"{name}.bin").write_bytes(b"b")


def _build_env(
    tmp_app_paths: AppPaths,
    *,
    models_dir: Path | None = None,
    smoke_result: SmokeTestResult | None = None,
    sr_mod: FakeSrModule | None = None,
    video_mod: FakeVideoModule | None = None,
) -> dict[str, Any]:
    config = ConfigStore(tmp_app_paths)
    if models_dir is not None:
        config.update_settings(models_dir=str(models_dir))
    repo = JobRepository(tmp_app_paths.db_file)
    sr = sr_mod or FakeSrModule()
    vid = video_mod or FakeVideoModule()
    adapter = SrEngineAdapter(sr_module=sr, video_module=vid)
    gateway = MediaCodecGateway(sr_module=sr, video_module=vid)
    smoke = _FakeSmokeTester(smoke_result or SmokeTestResult(ok=True, error_code="ok"))
    catalog = ModelCatalogService(config, adapter, repo, smoke)  # type: ignore[arg-type]
    health = EnvironmentHealthService(config, catalog, gateway, adapter)
    planner = ImagePlanner()
    img_runner = ImageBatchRunner(repo, adapter, planner)
    vid_runner = VideoBatchRunner(
        repo,
        adapter,
        gateway,
        config,
        disk_usage_fn=lambda _p: 50 * 1024 * 1024 * 1024,
        same_partition_fn=lambda _a, _b: True,
    )
    scheduler = TaskScheduler(repo, adapter, catalog, health, config, img_runner, vid_runner)
    proxy = ImageDecodeProxy(media_gateway=gateway)
    compare = CompareService(proxy, adapter, catalog, config)
    return {
        "config": config,
        "repo": repo,
        "sr": sr,
        "vid": vid,
        "adapter": adapter,
        "gateway": gateway,
        "smoke": smoke,
        "catalog": catalog,
        "health": health,
        "planner": planner,
        "img_runner": img_runner,
        "vid_runner": vid_runner,
        "scheduler": scheduler,
        "compare": compare,
    }


def _teardown(env: dict[str, Any]) -> None:
    env["scheduler"].shutdown()
    env["health"].shutdown()
    env["compare"].close_active()
    env["repo"].close()
    env["adapter"].stop(wait=True)


# ---------------------------------------------------------------------------
# ModelCatalogService & EnvironmentHealthService
# ---------------------------------------------------------------------------


def test_model_catalog_routing_nested_hint_and_custom_lifecycle(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    wrapper = tmp_path / "models_wrapper"
    inner = wrapper / "sr-ncnn-vulkan-models-main"
    _touch_model_files(inner, "waifu2x", "scale2.0x_model")
    assert detect_nested_models_dir(wrapper, {"waifu2x"}) == str(inner)

    sr_mod = FakeSrModule()
    sr_mod.models.append(
        {
            "index": 5,
            "ttaIndex": 6,
            "name": "MANGAJANAI_1200P_V1_ESRGAN_UP2X",
            "modelDir": "realesrgan",
            "fileName": "manga_1200p",
            "engine": "realesrgan",
            "scale": 2,
            "noise": -1,
            "prepadding": -1,
            "isBuiltin": True,
            "isAutoRoute": False,
            "routeTargets": [],
        }
    )
    sr_mod.models.append(
        {
            "index": 7,
            "ttaIndex": 8,
            "name": "CYCLE_AUTO",
            "modelDir": "realesrgan",
            "fileName": "",
            "engine": "realesrgan",
            "scale": 2,
            "noise": -1,
            "prepadding": -1,
            "isBuiltin": True,
            "isAutoRoute": True,
            "routeTargets": ["CYCLE_AUTO"],
        }
    )
    env = _build_env(tmp_app_paths, models_dir=wrapper, sr_mod=sr_mod)
    try:
        env["adapter"].initialize(EngineInitConfig(models_dir=str(wrapper)))
        report_nested = env["health"].check()
        assert report_nested.models.status == HealthStatus.WARN
        assert report_nested.image_sr_ready is False
        assert report_nested.video_sr_ready is False

        # Point to inner dir containing waifu2x model only -> auto-route stays MISSING.
        env["config"].update_settings(models_dir=str(inner))
        snap = env["catalog"].refresh()
        assert snap.ready_builtin_count == 1
        assert env["catalog"].resolve_model_index("builtin:WAIFU2X_CUNET_UP2X", tta=False) == 1
        assert env["catalog"].resolve_model_index("builtin:WAIFU2X_CUNET_UP2X", tta=True) == 2
        assert env["catalog"].get_model("builtin:CYCLE_AUTO").readiness == HealthStatus.MISSING
        assert (
            env["catalog"].get_model("builtin:MANGAJANAI_AUTO_UP2X").readiness
            == HealthStatus.MISSING
        )

        # Add route target -> auto-route becomes OK; hidden from video selector.
        _touch_model_files(inner, "realesrgan", "manga_1200p")
        env["catalog"].refresh()
        assert env["catalog"].get_model("builtin:MANGAJANAI_AUTO_UP2X").readiness == HealthStatus.OK
        assert not any(m.is_auto_route for m in env["catalog"].list_models(for_video=True))
        groups = env["catalog"].group_models(for_video=False)
        assert "waifu2x/waifu2x" in groups

        # Missing model error
        with pytest.raises(DomainError) as exc_nf:
            env["catalog"].resolve_model_index("builtin:NOPE")
        assert exc_nf.value.code == "model_not_found"

        # Custom model registration: smoke failure blocks persistence.
        custom_dir = tmp_path / "custom"
        _touch_model_files(custom_dir, "", "cmod")
        custom_spec = CustomModelSpec(
            id="custom-1",
            display_name="Custom Anime",
            model_dir=str(custom_dir),
            file_name="cmod",
            engine="realesrgan",
            scale=4,
        )
        env["smoke"].result = SmokeTestResult(ok=False, error_code="model_error", error="bad op")
        _, fail_res = env["catalog"].register_custom_model(custom_spec)
        assert fail_res.ok is False
        assert env["config"].get_custom_models() == []

        # Smoke pass -> registered & persisted
        env["smoke"].result = SmokeTestResult(ok=True, error_code="ok")
        _, ok_res = env["catalog"].register_custom_model(custom_spec)
        assert ok_res.ok is True
        assert env["config"].get_custom_models() == [custom_spec]
        assert "Custom" in env["catalog"].group_models()

        # Update custom model
        updated_spec = CustomModelSpec(
            id="custom-1",
            display_name="Custom Anime v2",
            model_dir=str(custom_dir),
            file_name="cmod",
            engine="realesrgan",
            scale=4,
        )
        _, upd_res = env["catalog"].update_custom_model(updated_spec)
        assert upd_res.ok is True
        assert env["catalog"].get_model("custom:custom-1").display_name == "Custom Anime v2"

        # Block deletion while referenced by RUNNING task
        env["repo"].create_image_task(
            ImageTask(
                id="running-img",
                name="Active",
                input_root=None,
                input_paths=(),
                output_root=str(tmp_path / "out"),
                recursive=False,
                conflict_policy=ConflictPolicy.SKIP,
                model_key="custom:custom-1",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.RUNNING,
            )
        )
        with pytest.raises(DomainError) as exc_in_use:
            env["catalog"].delete_custom_model("custom-1")
        assert exc_in_use.value.code == "model_in_use"

        # Allow deletion once task is PAUSED
        env["repo"].update_image_task("running-img", status=ImageTaskStatus.PAUSED)
        env["catalog"].delete_custom_model("custom-1")
        assert env["config"].get_custom_models() == []
    finally:
        _teardown(env)


def test_health_service_async_and_degraded_states(tmp_path: Path, tmp_app_paths: AppPaths) -> None:
    models_dir = tmp_path / "models"
    _touch_model_files(models_dir, "waifu2x", "scale2.0x_model")
    sr_mod = FakeSrModule(gpus=["llvmpipe (LLVM 17)"])
    env = _build_env(tmp_app_paths, models_dir=models_dir, sr_mod=sr_mod)
    try:
        # Before engine init -> device WARN, image_sr_ready False
        pre = env["health"].check()
        assert pre.device.status == HealthStatus.WARN
        assert pre.image_sr_ready is False

        env["adapter"].initialize(EngineInitConfig(models_dir=str(models_dir)))
        got: list[Any] = []
        fut = env["health"].check_async(on_complete=got.append)
        report = fut.result(timeout=5.0)
        assert report.image_sr_ready is True
        assert report.video_sr_ready is True
        assert report.device.status == HealthStatus.WARN
        assert len(got) == 1

        # Missing FFmpeg disables only video SR.
        env["vid"].probe_ffmpeg_capabilities = lambda _d=None: {
            "available": False,
            "ffmpegPath": "",
            "ffprobePath": "",
            "version": "",
            "hwEncoders": [],
            "hasZscale": False,
            "error": "not found",
        }
        rep_no_ff = env["health"].check()
        assert rep_no_ff.image_sr_ready is True
        assert rep_no_ff.video_sr_ready is False
        assert rep_no_ff.ffmpeg.status == HealthStatus.MISSING

        # Engine FAILED -> device MISSING
        env["adapter"].mark_failed("TDR")
        rep_fail = env["health"].check()
        assert rep_fail.device.status == HealthStatus.MISSING
        assert rep_fail.image_sr_ready is False
    finally:
        _teardown(env)


# ---------------------------------------------------------------------------
# ImageBatchRunner
# ---------------------------------------------------------------------------


def test_image_runner_oom_backoff_and_terminal_states(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    for name in ("1.png", "2.png", "3.png"):
        (in_dir / name).write_bytes(make_png_bytes(8, 8))

    sr_mod = FakeSrModule()
    call_tiles: list[int] = []
    lock = threading.Lock()
    state = {"oom_once": True}

    def _fake_process(data: bytes, model_index: int, **kwargs: Any) -> dict[str, Any]:
        tile = int(kwargs.get("tileSize", 0))
        with lock:
            call_tiles.append(tile)
            if state["oom_once"] and tile == 0:
                state["oom_once"] = False
                return {"data": None, "error": "out of memory", "errorCode": "oom"}
        return {
            "data": b"png-data",
            "format": "png",
            "inFormat": "png",
            "inWidth": 8,
            "inHeight": 8,
            "outWidth": 16,
            "outHeight": 16,
            "bitDepth": 8,
            "modelIndex": model_index,
            "isAnimated": False,
            "tick": 0.05,
            "decodeTick": 0.01,
            "procTick": 0.03,
            "encodeTick": 0.01,
            "error": "",
            "errorCode": "ok",
        }

    sr_mod.process = _fake_process  # type: ignore[method-assign]
    env = _build_env(tmp_app_paths, sr_mod=sr_mod)
    try:
        env["adapter"].initialize(EngineInitConfig())
        task = env["repo"].create_image_task(
            ImageTask(
                id="img-oom",
                name="OOM Test",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(scale=2.0, output_format="png", tile_size=0),
                status=ImageTaskStatus.QUEUED,
            )
        )
        status = env["img_runner"].run_task(
            task,
            model_index=1,
            is_auto_route=False,
            max_concurrency=4,
        )
        assert status == ImageTaskStatus.COMPLETED
        assert 200 in call_tiles
        assert (out_dir / "1.png").read_bytes() == b"png-data"
    finally:
        _teardown(env)


def test_image_runner_auto_route_clamp_device_lost_and_retry_failed(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "ok.png").write_bytes(make_png_bytes(4, 4))
    (in_dir / "bad.png").write_bytes(make_png_bytes(4, 4))

    sr_mod = FakeSrModule()
    in_flight = {"cur": 0, "max": 0}
    lock = threading.Lock()

    def _fake_process(data: bytes, model_index: int, **kwargs: Any) -> dict[str, Any]:
        with lock:
            in_flight["cur"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["cur"])
        try:
            time.sleep(0.01)
            if kwargs.get("tileSize") == 100:
                return {"data": None, "error": "corrupt", "errorCode": "io_error"}
            return {
                "data": b"ok",
                "format": "png",
                "inFormat": "png",
                "inWidth": 4,
                "inHeight": 4,
                "outWidth": 8,
                "outHeight": 8,
                "bitDepth": 8,
                "modelIndex": model_index,
                "isAnimated": False,
                "tick": 0.02,
                "decodeTick": 0.0,
                "procTick": 0.02,
                "encodeTick": 0.0,
                "error": "",
                "errorCode": "ok",
            }
        finally:
            with lock:
                in_flight["cur"] -= 1

    sr_mod.process = _fake_process  # type: ignore[method-assign]
    env = _build_env(tmp_app_paths, sr_mod=sr_mod)
    try:
        env["adapter"].initialize(EngineInitConfig())
        task = env["repo"].create_image_task(
            ImageTask(
                id="img-auto",
                name="Auto",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:MANGAJANAI_AUTO_UP2X",
                tta=False,
                params=ImageTaskParams(tile_size=100),
                status=ImageTaskStatus.QUEUED,
            )
        )
        # All fail -> FAILED
        st = env["img_runner"].run_task(task, model_index=3, is_auto_route=True, max_concurrency=4)
        assert st == ImageTaskStatus.FAILED
        assert in_flight["max"] == 1

        # Prepare retry failed -> QUEUED and succeeds with tile_size=0
        reset = env["img_runner"].prepare_retry_failed("img-auto")
        assert reset == 2
        env["repo"].update_image_task("img-auto", params=ImageTaskParams(tile_size=0))
        task2 = env["repo"].get_image_task("img-auto")
        assert task2 is not None
        st2 = env["img_runner"].run_task(
            task2, model_index=3, is_auto_route=True, max_concurrency=4
        )
        assert st2 == ImageTaskStatus.COMPLETED

        # device_lost pauses task and marks engine FAILED without retrying tile_size
        sr_mod.process = lambda *_a, **_k: {
            "data": None,
            "error": "vkDeviceLost",
            "errorCode": "device_lost",
        }
        task3 = env["repo"].create_image_task(
            ImageTask(
                id="img-lost",
                name="Lost",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.QUEUED,
            )
        )
        st3 = env["img_runner"].run_task(
            task3, model_index=1, is_auto_route=False, max_concurrency=1
        )
        assert st3 == ImageTaskStatus.PAUSED
        assert env["adapter"].state == EngineState.FAILED
        items3 = env["repo"].list_image_items("img-lost")
        assert all(i.status == ImageItemStatus.PENDING for i in items3)
    finally:
        _teardown(env)


# ---------------------------------------------------------------------------
# VideoBatchRunner & disk preflight
# ---------------------------------------------------------------------------


def test_video_disk_preflight_same_and_cross_partition(tmp_path: Path) -> None:
    params = VideoTaskParams(scale=2.0, quality_preset=QualityPreset.BALANCED)
    # Same partition with resume correction
    res_same = estimate_video_disk_requirements(
        source_size_bytes=500 * 1024 * 1024,
        in_w=1920,
        in_h=1080,
        out_w=3840,
        out_h=2160,
        fps=24.0,
        duration_s=60.0,
        total_frames=1440,
        vcodec="libx264",
        params=params,
        work_dir=tmp_path / "work",
        output_dir=tmp_path / "out",
        done_frames=720,
        committed_segment_bytes=1024 * 1024 * 1024,
        disk_usage_fn=lambda _p: 50 * 1024 * 1024 * 1024,
        same_partition_fn=lambda _a, _b: True,
    )
    assert res_same.ok is True
    assert res_same.same_partition is True
    assert res_same.projected_total_bytes >= 2 * 1024 * 1024 * 1024

    # Cross partition shortfall
    res_cross = estimate_video_disk_requirements(
        source_size_bytes=1024,
        in_w=1920,
        in_h=1080,
        out_w=3840,
        out_h=2160,
        fps=24.0,
        duration_s=0.0,  # exercises no-duration fallback
        total_frames=0,
        vcodec="libx264",
        params=params,
        work_dir=tmp_path / "work",
        output_dir=tmp_path / "out",
        disk_usage_fn=lambda p: 100 if "work" in str(p) else 100,
        same_partition_fn=lambda _a, _b: False,
    )
    assert res_cross.ok is False
    assert res_cross.work_required_bytes == MIN_FREE_BYTES
    assert "work_dir" in res_cross.message and "output_dir" in res_cross.message


@pytest.mark.parametrize(
    "gate_exc",
    [
        FakeFfprobeNotFoundError("no ffprobe"),
        FakeVfrConfirmationRequiredError("vfr"),
        FakeIncompatibleSubtitleError("pgs"),
        FakeManifestMismatchError("mismatch"),
    ],
)
def test_video_runner_gate_errors_pause_task(
    tmp_path: Path, tmp_app_paths: AppPaths, gate_exc: Exception
) -> None:
    vid_mod = FakeVideoModule()
    vid_mod.raise_on_upscale = gate_exc
    env = _build_env(tmp_app_paths, video_mod=vid_mod)
    try:
        env["adapter"].initialize(EngineInitConfig())
        src = tmp_path / "movie.mkv"
        src.write_bytes(b"video")
        task = env["vid_runner"].create_task(
            task_id="vid-gate",
            name="Gate",
            src_path=src,
            dst_path=tmp_path / "out.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        caps = FfmpegCapabilities(
            available=True, ffmpeg_path="ffmpeg", ffprobe_path="ffprobe", version="7.0"
        )
        st = env["vid_runner"].run_task(task, model_index=1, model_identity="m1", ffmpeg_caps=caps)
        assert st == VideoTaskStatus.PAUSED
    finally:
        _teardown(env)


def test_video_runner_device_lost_marks_engine_failed_and_pauses_task(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    vid_mod = FakeVideoModule()
    vid_mod.raise_on_upscale = FakeVulkanDeviceLostError("tdr reset")
    env = _build_env(tmp_app_paths, video_mod=vid_mod)
    try:
        env["adapter"].initialize(EngineInitConfig())
        src = tmp_path / "movie.mkv"
        src.write_bytes(b"video")
        task = env["vid_runner"].create_task(
            task_id="vid-dl",
            name="DeviceLost",
            src_path=src,
            dst_path=tmp_path / "out.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        caps = FfmpegCapabilities(
            available=True, ffmpeg_path="ffmpeg", ffprobe_path="ffprobe", version="7.0"
        )
        st = env["vid_runner"].run_task(task, model_index=1, model_identity="m1", ffmpeg_caps=caps)
        assert st == VideoTaskStatus.PAUSED
        assert env["adapter"].state == EngineState.FAILED
        stored = env["repo"].get_video_task("vid-dl")
        assert stored is not None and stored.status == VideoTaskStatus.PAUSED
        assert "tdr reset" in stored.error_msg
    finally:
        _teardown(env)


def test_video_runner_complete_and_orphan_cleanup(tmp_path: Path, tmp_app_paths: AppPaths) -> None:
    env = _build_env(tmp_app_paths)
    try:
        env["adapter"].initialize(EngineInitConfig())
        src = tmp_path / "movie.mkv"
        src.write_bytes(b"video")
        task = env["vid_runner"].create_task(
            task_id="vid-ok",
            name="OK",
            src_path=src,
            dst_path=tmp_path / "out.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        work_dir = Path(task.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        orphan = env["config"].effective_video_work_dir() / "orphan-dir"
        orphan.mkdir(parents=True, exist_ok=True)

        caps = FfmpegCapabilities(
            available=True, ffmpeg_path="ffmpeg", ffprobe_path="ffprobe", version="7.0"
        )
        st = env["vid_runner"].run_task(task, model_index=1, model_identity="m1", ffmpeg_caps=caps)
        assert st == VideoTaskStatus.COMPLETED
        assert not work_dir.exists()
        assert env["vid"].last_upscale_kwargs is not None
        assert "preprobed_info" in env["vid"].last_upscale_kwargs["kwargs"]

        # 10-bit video params with auto vcodec resolve to libx265 instead of libx264.
        task10 = env["vid_runner"].create_task(
            task_id="vid-10bit",
            name="TenBit",
            src_path=src,
            dst_path=tmp_path / "out10.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(bit_depth="10", container="mkv"),
        )
        st10 = env["vid_runner"].run_task(
            task10, model_index=1, model_identity="m1", ffmpeg_caps=caps
        )
        assert st10 == VideoTaskStatus.COMPLETED
        assert env["vid"].last_upscale_kwargs["kwargs"]["encode"].vcodec == "libx265"

        removed = env["vid_runner"].cleanup_orphan_work_dirs()
        assert removed == [orphan]
    finally:
        _teardown(env)


# ---------------------------------------------------------------------------
# TaskScheduler
# ---------------------------------------------------------------------------


def test_scheduler_serial_idle_gates_and_missing_model(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    models_dir = tmp_path / "models"
    _touch_model_files(models_dir, "waifu2x", "scale2.0x_model")
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "a.png").write_bytes(make_png_bytes(4, 4))

    env = _build_env(tmp_app_paths, models_dir=models_dir)
    try:
        env["adapter"].initialize(EngineInitConfig(models_dir=str(models_dir)))
        env["catalog"].refresh()

        # Idle gates allow changes when READY, reject when BUSY.
        env["scheduler"].apply_realcugan_syncgap(2)
        env["scheduler"].apply_models_dir(str(models_dir))
        with env["scheduler"].acquire_quick_run_lease("test-owner"):
            with pytest.raises(EngineBusyError):
                env["scheduler"].apply_models_dir(str(models_dir))
            with pytest.raises(EngineBusyError):
                env["scheduler"].apply_realcugan_syncgap(1)

        # Queued task referencing deleted custom model pauses cleanly.
        env["repo"].create_image_task(
            ImageTask(
                id="missing-model-task",
                name="Missing",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="custom:deleted-id",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.QUEUED,
            )
        )
        assert env["scheduler"].run_next_blocking() is True
        paused = env["repo"].get_image_task("missing-model-task")
        assert paused is not None and paused.status == ImageTaskStatus.PAUSED

        # Valid task runs to completion.
        env["repo"].create_image_task(
            ImageTask(
                id="good-task",
                name="Good",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.QUEUED,
            )
        )
        assert env["scheduler"].run_next_blocking() is True
        done = env["repo"].get_image_task("good-task")
        assert done is not None and done.status == ImageTaskStatus.COMPLETED
        assert env["scheduler"].run_next_blocking() is False

        # Snapshot and state-change callbacks track busy leases and pause/cancel booleans.
        snapshots = []
        env["scheduler"]._on_state_changed = snapshots.append
        idle_snap = env["scheduler"].status_snapshot()
        assert idle_snap.busy is False
        assert idle_snap.active_task_id is None
        assert env["scheduler"].pause_active() is False
        assert env["scheduler"].cancel_active() is False
        with env["scheduler"].acquire_quick_run_lease("snap-owner"):
            busy_snap = env["scheduler"].status_snapshot()
            assert busy_snap.busy is True
        assert any(s.busy for s in snapshots)
        assert snapshots[-1].busy is False
    finally:
        _teardown(env)


# ---------------------------------------------------------------------------
# CompareService
# ---------------------------------------------------------------------------


def test_compare_service_entries_and_quick_run_save(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    models_dir = tmp_path / "models"
    _touch_model_files(models_dir, "waifu2x", "scale2.0x_model")
    before_path = tmp_path / "before.png"
    after_path = tmp_path / "after.png"
    gif_path = tmp_path / "anim.gif"
    before_bytes = make_png_bytes(8, 8)
    after_bytes = make_png_bytes(16, 16)
    before_path.write_bytes(before_bytes)
    after_path.write_bytes(after_bytes)
    gif_path.write_bytes(make_animated_gif_bytes(frames=3, size=(8, 8), duration_ms=50))

    sr_mod = FakeSrModule()
    sr_mod.process_result = {
        "data": after_bytes,
        "format": "png",
        "inFormat": "png",
        "inWidth": 8,
        "inHeight": 8,
        "outWidth": 16,
        "outHeight": 16,
        "bitDepth": 8,
        "modelIndex": 1,
        "isAnimated": False,
        "tick": 0.1,
        "decodeTick": 0.01,
        "procTick": 0.08,
        "encodeTick": 0.01,
        "error": "",
        "errorCode": "ok",
    }
    env = _build_env(tmp_app_paths, models_dir=models_dir, sr_mod=sr_mod)
    try:
        env["adapter"].initialize(EngineInitConfig(models_dir=str(models_dir)))
        env["catalog"].refresh()

        # Entry A: batch item
        pair_a = env["compare"].open_batch_item(
            ImageTaskItem(
                id=1,
                task_id="t1",
                src_path=str(before_path),
                dst_path=str(after_path),
                status=ImageItemStatus.DONE,
                tick_s=0.2,
                proc_tick_s=0.15,
            ),
            model_name="WAIFU2X",
        )
        assert pair_a.session.entry_kind == CompareEntryKind.BATCH_ITEM
        assert pair_a.session.show_model_and_timings is True

        # Entry C: manual pair hides model & timings
        pair_c = env["compare"].open_manual_pair(before_path, gif_path)
        assert pair_c.session.entry_kind == CompareEntryKind.MANUAL_PAIR
        assert pair_c.session.show_model_and_timings is False
        assert pair_c.after_sequence is not None
        assert pair_c.session.timeline is not None

        # Switching pairs closes previous animation sequence.
        old_seq = pair_c.after_sequence
        pair_b = env["compare"].run_quick_compare(
            before_path,
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=True,
            scale=2.0,
        )
        assert old_seq.cached_frame_count == 0
        assert pair_b.session.entry_kind == CompareEntryKind.QUICK_RUN
        saved = env["compare"].save_quick_result(tmp_path / "saved.png")
        assert saved.read_bytes() == after_bytes

        # Busy engine blocks quick run.
        with env["adapter"].lease("busy-job"):
            with pytest.raises(EngineBusyError):
                env["compare"].run_quick_compare(
                    before_path,
                    model_key="builtin:WAIFU2X_CUNET_UP2X",
                )
    finally:
        _teardown(env)


# ---------------------------------------------------------------------------
# UpdateChecker
# ---------------------------------------------------------------------------


def test_update_checker_semver_etag_and_security(tmp_app_paths: AppPaths) -> None:
    assert parse_semver("v1.2.3") == (1, 2, 3)
    assert parse_semver("bad") is None
    assert is_newer_version("v1.1.0", "1.0.0") is True
    assert is_newer_version("1.0.0", "v1.0.0") is False
    assert is_allowed_release_url(f"{REPO_URL}/releases/tag/v1.1.0") is True
    assert is_allowed_release_url("https://evil.example/releases/tag/v1.1.0") is False

    store = ConfigStore(tmp_app_paths)

    # 200 newer stable release saves ETag
    payload = json.dumps(
        {
            "tag_name": "v2.0.0",
            "html_url": f"{REPO_URL}/releases/tag/v2.0.0",
            "body": "Notes",
            "published_at": "2026-12-23T00:00:00Z",
            "draft": False,
            "prerelease": False,
        }
    ).encode("utf-8")
    t_ok = FakeHttpTransport(HttpResponse(status_code=200, body=payload, headers={"ETag": '"e1"'}))
    checker = UpdateChecker(t_ok, store, current_version="1.0.0")
    res = checker.check(manual=True)
    assert res.status == "update_available"
    assert res.release is not None and res.release.version == "2.0.0"
    assert store.get_settings().update_etag == '"e1"'

    # 304 reuses ETag header and returns up_to_date
    t_304 = FakeHttpTransport(HttpResponse(status_code=304))
    checker_304 = UpdateChecker(t_304, store, current_version="1.0.0")
    assert checker_304.check().status == "up_to_date"
    assert t_304.requests[0][1] is not None
    assert t_304.requests[0][1]["If-None-Match"] == '"e1"'

    # 404 treated as up_to_date
    t_404 = FakeHttpTransport(HttpResponse(status_code=404))
    assert UpdateChecker(t_404, store, current_version="1.0.0").check().status == "up_to_date"

    # Untrusted URL blocked
    evil_payload = json.dumps(
        {
            "tag_name": "v9.0.0",
            "html_url": "https://attacker.example/fake",
            "draft": False,
            "prerelease": False,
        }
    ).encode("utf-8")
    t_evil = FakeHttpTransport(HttpResponse(status_code=200, body=evil_payload))
    assert (
        UpdateChecker(t_evil, store, current_version="1.0.0").check(manual=True).status == "error"
    )

    # Prerelease ignored
    pre_payload = json.dumps(
        {
            "tag_name": "v9.0.0-rc1",
            "html_url": f"{REPO_URL}/releases/tag/v9.0.0-rc1",
            "prerelease": True,
        }
    ).encode("utf-8")
    t_pre = FakeHttpTransport(HttpResponse(status_code=200, body=pre_payload))
    assert (
        UpdateChecker(t_pre, store, current_version="1.0.0").check(manual=True).status
        == "up_to_date"
    )

    # HTTP 500 suppressed on startup, error on manual
    t_500 = FakeHttpTransport(HttpResponse(status_code=500))
    assert (
        UpdateChecker(t_500, store, current_version="1.0.0").check(manual=False).status
        == "suppressed"
    )
    assert UpdateChecker(t_500, store, current_version="1.0.0").check(manual=True).status == "error"

    # Network exception suppressed on startup, error on manual
    class _BoomTransport:
        def get(
            self, url: str, *, headers: dict[str, str] | None = None, timeout_s: float = 10.0
        ) -> HttpResponse:
            raise ConnectionError("offline")

    assert (
        UpdateChecker(_BoomTransport(), store, current_version="1.0.0").check(manual=False).status
        == "suppressed"
    )
    assert (
        UpdateChecker(_BoomTransport(), store, current_version="1.0.0").check(manual=True).status
        == "error"
    )


# ---------------------------------------------------------------------------
# Extra branch coverage for core runners, catalog, and scheduler
# ---------------------------------------------------------------------------


def test_model_catalog_filters_partial_route_and_video_delete_guard(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    models_dir = tmp_path / "models"
    _touch_model_files(models_dir, "realesrgan", "t1")
    sr_mod = FakeSrModule()
    sr_mod.models.extend(
        [
            {
                "index": 5,
                "ttaIndex": 6,
                "name": "T1",
                "modelDir": "realesrgan",
                "fileName": "t1",
                "engine": "realesrgan",
                "scale": 2,
                "noise": -1,
                "prepadding": -1,
                "isBuiltin": True,
                "isAutoRoute": False,
                "routeTargets": [],
            },
            {
                "index": 7,
                "ttaIndex": 8,
                "name": "T2",
                "modelDir": "realesrgan",
                "fileName": "t2",
                "engine": "realesrgan",
                "scale": 2,
                "noise": -1,
                "prepadding": -1,
                "isBuiltin": True,
                "isAutoRoute": False,
                "routeTargets": [],
            },
            {
                "index": 9,
                "ttaIndex": 10,
                "name": "PARTIAL_AUTO",
                "modelDir": "realesrgan",
                "fileName": "",
                "engine": "realesrgan",
                "scale": 2,
                "noise": -1,
                "prepadding": -1,
                "isBuiltin": True,
                "isAutoRoute": True,
                "routeTargets": ["T1", "T2"],
            },
            {
                "index": 11,
                "ttaIndex": 12,
                "name": "EMPTY_AUTO",
                "modelDir": "",
                "fileName": "",
                "engine": "realesrgan",
                "scale": 2,
                "noise": -1,
                "prepadding": -1,
                "isBuiltin": True,
                "isAutoRoute": True,
                "routeTargets": [],
            },
        ]
    )
    env = _build_env(tmp_app_paths, models_dir=models_dir, sr_mod=sr_mod)
    try:
        env["adapter"].initialize(EngineInitConfig(models_dir=str(models_dir)))
        env["catalog"].refresh()
        assert env["catalog"].get_model("builtin:PARTIAL_AUTO").readiness == HealthStatus.WARN
        assert env["catalog"].get_model("builtin:EMPTY_AUTO").readiness == HealthStatus.MISSING
        assert len(env["catalog"].list_models(engine="realesrgan", only_ready=True)) >= 1
        assert "realesrgan" in env["catalog"].group_models()

        with pytest.raises(DomainError) as exc_miss:
            env["catalog"].resolve_model_index("builtin:T2")
        assert exc_miss.value.code == "model_missing_files"

        custom_dir = tmp_path / "cdir"
        _touch_model_files(custom_dir, "", "cm")
        custom_spec = CustomModelSpec(
            id="c-vid",
            display_name="CVid",
            model_dir=str(custom_dir),
            file_name="cm",
            engine="realesrgan",
            scale=2,
        )
        missing_spec = CustomModelSpec(
            id="c-miss",
            display_name="Miss",
            model_dir=str(custom_dir),
            file_name="nope",
            engine="realesrgan",
            scale=2,
        )
        with pytest.raises(DomainError) as exc_cf:
            env["catalog"].register_custom_model(missing_spec)
        assert exc_cf.value.code == "model_missing_files"

        env["catalog"].register_custom_model(custom_spec)
        env["vid_runner"].create_task(
            task_id="vid-using",
            name="VidUsing",
            src_path=tmp_path / "v.mkv",
            dst_path=tmp_path / "vo.mkv",
            model_key="custom:c-vid",
            tta=False,
            params=VideoTaskParams(),
        )
        env["repo"].update_video_task("vid-using", status=VideoTaskStatus.RUNNING)
        with pytest.raises(DomainError) as exc_vu:
            env["catalog"].delete_custom_model("c-vid")
        assert exc_vu.value.code == "model_in_use"

        with pytest.raises(DomainError) as exc_dn:
            env["catalog"].delete_custom_model("does-not-exist")
        assert exc_dn.value.code == "model_not_found"
    finally:
        _teardown(env)


def test_image_runner_pause_cancel_partial_and_read_error(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "a.png").write_bytes(make_png_bytes(4, 4))
    (in_dir / "b.png").write_bytes(make_png_bytes(4, 4))

    sr_mod = FakeSrModule()
    env = _build_env(tmp_app_paths, sr_mod=sr_mod)
    try:
        env["adapter"].initialize(EngineInitConfig())
        task_events: list[ImageTaskStatus] = []
        item_events: list[ImageItemStatus] = []

        # Partial failure: 1 DONE + 1 missing file (io_error) -> COMPLETED_WITH_ERRORS
        task = env["repo"].create_image_task(
            ImageTask(
                id="img-partial",
                name="Partial",
                input_root=None,
                input_paths=(str(in_dir / "a.png"), str(in_dir / "b.png")),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(output_format="png"),
                status=ImageTaskStatus.QUEUED,
            )
        )
        # Pre-seed items where one source file does not exist
        env["repo"].bulk_insert_image_items(
            "img-partial",
            [
                ImageTaskItem(
                    id=None,
                    task_id="img-partial",
                    src_path=str(in_dir / "a.png"),
                    dst_path=str(out_dir / "a.png"),
                    status=ImageItemStatus.PENDING,
                ),
                ImageTaskItem(
                    id=None,
                    task_id="img-partial",
                    src_path=str(in_dir / "missing.png"),
                    dst_path=str(out_dir / "missing.png"),
                    status=ImageItemStatus.PENDING,
                ),
            ],
        )
        st = env["img_runner"].run_task(
            task,
            model_index=1,
            is_auto_route=False,
            max_concurrency=1,
            on_task_updated=lambda t: task_events.append(t.status),
            on_item_updated=lambda it: item_events.append(it.status),
        )
        assert st == ImageTaskStatus.COMPLETED_WITH_ERRORS
        assert ImageItemStatus.PROCESSING in item_events
        assert ImageItemStatus.DONE in item_events
        assert ImageItemStatus.FAILED in item_events
        assert ImageTaskStatus.RUNNING in task_events

        # No pending items converges directly
        st_again = env["img_runner"].run_task(
            task, model_index=1, is_auto_route=False, max_concurrency=1
        )
        assert st_again == ImageTaskStatus.COMPLETED_WITH_ERRORS

        # Pause during processing
        def _pause_during(*_a: Any, **_k: Any) -> dict[str, Any]:
            env["img_runner"].request_pause()
            return {
                "data": b"ok",
                "format": "png",
                "inFormat": "png",
                "inWidth": 4,
                "inHeight": 4,
                "outWidth": 8,
                "outHeight": 8,
                "bitDepth": 8,
                "modelIndex": 1,
                "isAnimated": False,
                "tick": 0.01,
                "decodeTick": 0.0,
                "procTick": 0.01,
                "encodeTick": 0.0,
                "error": "",
                "errorCode": "ok",
            }

        sr_mod.process = _pause_during  # type: ignore[method-assign]
        t_pause = env["repo"].create_image_task(
            ImageTask(
                id="img-pause",
                name="Pause",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.QUEUED,
            )
        )
        assert (
            env["img_runner"].run_task(
                t_pause, model_index=1, is_auto_route=False, max_concurrency=1
            )
            == ImageTaskStatus.PAUSED
        )

        # Cancel during processing
        def _cancel_during(*_a: Any, **_k: Any) -> dict[str, Any]:
            env["img_runner"].request_cancel()
            return _pause_during()

        sr_mod.process = _cancel_during  # type: ignore[method-assign]
        t_cancel = env["repo"].create_image_task(
            ImageTask(
                id="img-cancel",
                name="Cancel",
                input_root=str(in_dir),
                input_paths=(str(in_dir),),
                output_root=str(out_dir),
                recursive=False,
                conflict_policy=ConflictPolicy.OVERWRITE,
                model_key="builtin:WAIFU2X_CUNET_UP2X",
                tta=False,
                params=ImageTaskParams(),
                status=ImageTaskStatus.QUEUED,
            )
        )
        assert (
            env["img_runner"].run_task(
                t_cancel, model_index=1, is_auto_route=False, max_concurrency=1
            )
            == ImageTaskStatus.CANCELLED
        )
    finally:
        _teardown(env)


def test_video_runner_manifest_paused_cancelled_and_scheduler_video_flow(
    tmp_path: Path, tmp_app_paths: AppPaths
) -> None:
    models_dir = tmp_path / "models"
    _touch_model_files(models_dir, "waifu2x", "scale2.0x_model")
    vid_mod = FakeVideoModule()
    env = _build_env(tmp_app_paths, models_dir=models_dir, video_mod=vid_mod)
    try:
        env["adapter"].initialize(EngineInitConfig(models_dir=str(models_dir)))
        env["catalog"].refresh()

        src = tmp_path / "movie.mkv"
        src.write_bytes(b"video-data")

        # Missing FFmpeg pauses immediately
        task_no_ff = env["vid_runner"].create_task(
            task_id="vid-noff",
            name="NoFF",
            src_path=src,
            dst_path=tmp_path / "out_noff.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        assert (
            env["vid_runner"].run_task(
                task_no_ff,
                model_index=1,
                model_identity="m",
                ffmpeg_caps=FfmpegCapabilities(available=False),
            )
            == VideoTaskStatus.PAUSED
        )

        # Resume with valid manifest.json + paused=True return keeps work_dir
        task_pause = env["vid_runner"].create_task(
            task_id="vid-pause",
            name="VPause",
            src_path=src,
            dst_path=tmp_path / "out_pause.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        wdir = Path(task_pause.work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "manifest.json").write_text(
            json.dumps(
                {"segments": [{"index": 0, "actual_frames": 60, "bytes": 102400, "status": "done"}]}
            ),
            encoding="utf-8",
        )
        orig_upscale = vid_mod.upscale_video_segmented

        def _paused_upscale(*args: Any, **kwargs: Any) -> dict[str, Any]:
            res = orig_upscale(*args, **kwargs)
            res["paused"] = True
            return res

        vid_mod.upscale_video_segmented = _paused_upscale  # type: ignore[method-assign]
        caps = FfmpegCapabilities(
            available=True, ffmpeg_path="ffmpeg", ffprobe_path="ffprobe", version="7.0"
        )
        progress_seen: list[str] = []
        assert (
            env["vid_runner"].run_task(
                task_pause,
                model_index=1,
                model_identity="m",
                ffmpeg_caps=caps,
                on_progress=lambda p: progress_seen.append(p.stage),
            )
            == VideoTaskStatus.PAUSED
        )
        assert progress_seen == ["upscaling"]
        assert wdir.exists()
        assert env["vid_runner"].cleanup_task_work_dir("vid-pause") is True
        assert env["vid_runner"].cleanup_task_work_dir("missing-id") is False

        # Cancelled return
        def _cancel_upscale(*args: Any, **kwargs: Any) -> dict[str, Any]:
            res = orig_upscale(*args, **kwargs)
            res["cancelled"] = True
            return res

        vid_mod.upscale_video_segmented = _cancel_upscale  # type: ignore[method-assign]
        task_cancel = env["vid_runner"].create_task(
            task_id="vid-cancel",
            name="VCancel",
            src_path=src,
            dst_path=tmp_path / "out_cancel.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        assert (
            env["vid_runner"].run_task(
                task_cancel, model_index=1, model_identity="m", ffmpeg_caps=caps
            )
            == VideoTaskStatus.CANCELLED
        )

        # OutputConflictError pauses task and keeps work_dir intact (V6-02)
        conflict_task = env["vid_runner"].create_task(
            task_id="vid-conflict",
            name="VConflict",
            src_path=src,
            dst_path=tmp_path / "out_conflict.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        conflict_wdir = Path(conflict_task.work_dir)
        conflict_wdir.mkdir(parents=True, exist_ok=True)
        (conflict_wdir / "seg_0000.mkv").write_bytes(b"kept-segment")
        vid_mod.raise_on_upscale = vid_mod.OutputPathExistsError("target occupied")
        assert (
            env["vid_runner"].run_task(
                conflict_task, model_index=1, model_identity="m", ffmpeg_caps=caps
            )
            == VideoTaskStatus.PAUSED
        )
        assert (conflict_wdir / "seg_0000.mkv").read_bytes() == b"kept-segment"
        vid_mod.raise_on_upscale = None

        # Scheduler runs video task and handles resume_task + start/shutdown
        vid_mod.upscale_video_segmented = orig_upscale  # type: ignore[method-assign]
        task_sched = env["vid_runner"].create_task(
            task_id="vid-sched",
            name="VSched",
            src_path=src,
            dst_path=tmp_path / "out_sched.mkv",
            model_key="builtin:WAIFU2X_CUNET_UP2X",
            tta=False,
            params=VideoTaskParams(),
        )
        assert env["scheduler"].run_next_blocking() is True
        assert env["repo"].get_video_task("vid-sched").status == VideoTaskStatus.COMPLETED

        # resume_task re-queues paused video task and rejects unknown/completed tasks
        env["repo"].update_video_task("vid-noff", status=VideoTaskStatus.PAUSED)
        assert env["scheduler"].resume_task("vid-noff") is True
        assert env["scheduler"].resume_task("vid-sched") is False
        assert env["scheduler"].resume_task("unknown-task") is False
        env["scheduler"].start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            t = env["repo"].get_video_task("vid-noff")
            if t is not None and t.status == VideoTaskStatus.COMPLETED:
                break
            time.sleep(0.05)
        assert env["repo"].get_video_task("vid-noff").status == VideoTaskStatus.COMPLETED
        assert task_sched.id == "vid-sched"
    finally:
        _teardown(env)
