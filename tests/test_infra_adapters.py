from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from conftest import (
    FakeFfprobeNotFoundError,
    FakeIncompatibleSubtitleError,
    FakeManifestMismatchError,
    FakeSrModule,
    FakeVfrConfirmationRequiredError,
    FakeVideoModule,
    make_16bit_png_header_bytes,
    make_animated_gif_bytes,
    make_animated_webp_bytes,
    make_exif_rotated_jpeg_bytes,
    make_png_bytes,
)
from sr_gui.domain.errors import (
    EngineBusyError,
    FfprobeMissingError,
    ManifestChangedError,
    SubtitleIncompatibleError,
    VfrConfirmError,
)
from sr_gui.domain.models import CustomModelSpec, EngineInitConfig
from sr_gui.infra.image_decode_proxy import ImageDecodeProxy
from sr_gui.infra.logging_setup import redact_proxy_credentials, setup_logging
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.model_smoke_test import CustomModelSmokeTester, main_from_args
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.process_guard import ProcessGuard
from sr_gui.infra.sr_adapter import EngineState, SrEngineAdapter

# ---------------------------------------------------------------------------
# AppPaths
# ---------------------------------------------------------------------------


def test_app_paths_all_platforms_and_frozen(tmp_path: Path) -> None:
    win = AppPaths.for_platform(
        platform="win32",
        env={"APPDATA": str(tmp_path / "roaming"), "LOCALAPPDATA": str(tmp_path / "local")},
        home=tmp_path,
        frozen=True,
        meipass=tmp_path / "meipass",
    )
    assert win.config_dir == tmp_path / "roaming" / "MoeCodeLab" / "SRGUI"
    assert win.data_dir == tmp_path / "local" / "MoeCodeLab" / "SRGUI"
    assert win.video_work_dir == win.data_dir / "cache" / "video_work"
    assert win.resources_dir == tmp_path / "meipass" / "resources"

    mac = AppPaths.for_platform(platform="darwin", env={}, home=tmp_path)
    assert mac.config_dir == tmp_path / "Library" / "Application Support" / "MoeCodeLab" / "SRGUI"
    assert mac.data_dir == mac.config_dir
    assert (
        mac.video_work_dir
        == tmp_path / "Library" / "Caches" / "MoeCodeLab" / "SRGUI" / "video_work"
    )

    linux = AppPaths.for_platform(
        platform="linux",
        env={
            "XDG_CONFIG_HOME": str(tmp_path / "cfg"),
            "XDG_DATA_HOME": str(tmp_path / "dat"),
            "XDG_CACHE_HOME": str(tmp_path / "cache"),
        },
        home=tmp_path,
    )
    assert linux.config_dir == tmp_path / "cfg" / "MoeCodeLab" / "SRGUI"
    assert linux.data_dir == tmp_path / "dat" / "MoeCodeLab" / "SRGUI"
    assert linux.video_work_dir == tmp_path / "cache" / "MoeCodeLab" / "SRGUI" / "video_work"


# ---------------------------------------------------------------------------
# Logging redaction
# ---------------------------------------------------------------------------


def test_logging_redacts_proxy_credentials(tmp_path: Path) -> None:
    assert (
        redact_proxy_credentials("http://alice:s3cr3t@proxy.local:8080")
        == "http://***:***@proxy.local:8080"
    )
    assert (
        redact_proxy_credentials("socks5://user:pass@127.0.0.1:1080")
        == "socks5://***:***@127.0.0.1:1080"
    )

    logger = setup_logging(tmp_path / "logs", logger_name="sr_gui.test_redact")
    try:
        logger.info("Connecting via %s", "https://bob:hunter2@proxy.example:3128")
        for h in logger.handlers:
            h.flush()
        content = (tmp_path / "logs" / "sr_gui.log").read_text(encoding="utf-8")
        assert "hunter2" not in content
        assert "bob:" not in content
        assert "https://***:***@proxy.example:3128" in content
    finally:
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)


# ---------------------------------------------------------------------------
# ProcessGuard
# ---------------------------------------------------------------------------


def test_process_guard_non_windows_noop() -> None:
    guard = ProcessGuard()
    with patch("sr_gui.infra.process_guard.sys.platform", "linux"):
        assert guard.install() is False
        assert guard.is_installed is False


def test_process_guard_win32_access_denied_graceful_fallback() -> None:
    class _FakeK32:
        def __init__(self) -> None:
            self.closed: list[Any] = []
            self.CreateJobObjectW = type("Fn", (), {"__call__": lambda _s, a, b: 1234})()
            self.SetInformationJobObject = type("Fn", (), {"__call__": lambda _s, *args: 1})()
            self.AssignProcessToJobObject = type("Fn", (), {"__call__": lambda _s, *args: 0})()
            self.GetCurrentProcess = type("Fn", (), {"__call__": lambda _s: 99})()
            self.GetLastError = type("Fn", (), {"__call__": lambda _s: 5})()
            self.CloseHandle = type(
                "Fn", (), {"__call__": lambda _s, h: self.closed.append(h) or 1}
            )()

    fake_k32 = _FakeK32()
    fake_windll = type("WD", (), {"kernel32": fake_k32})()

    guard = ProcessGuard()
    with (
        patch("sr_gui.infra.process_guard.sys.platform", "win32"),
        patch("sr_gui.infra.process_guard.ctypes.windll", fake_windll, create=True),
    ):
        assert guard.install() is False
        assert guard.is_installed is False
        assert fake_k32.closed == [1234]


# ---------------------------------------------------------------------------
# SrEngineAdapter
# ---------------------------------------------------------------------------


def test_sr_adapter_init_replay_and_backend_detection() -> None:
    sr_mod = FakeSrModule(gpus=["llvmpipe (LLVM 17.0.6, 256 bits)"])
    video_mod = FakeVideoModule()
    adapter = SrEngineAdapter(sr_module=sr_mod, video_module=video_mod)
    try:
        custom = CustomModelSpec(
            id="abc-123",
            display_name="My Anime Model",
            model_dir="/models/custom",
            file_name="my_anime",
            engine="realesrgan",
            scale=4,
            prepadding=10,
            noise=-1,
        )
        registered = adapter.initialize(
            EngineInitConfig(
                gpu_id=0,
                models_dir="/models",
                webp_quality=85,
                avif_quality=72,
                avif_speed=4,
                jpeg_quality=88,
                jxl_quality=92,
                gif_quality=82,
                realcugan_syncgap=2,
            ),
            custom_models=[custom],
        )
        assert registered == {"abc-123": 101}
        assert adapter.state == EngineState.READY
        assert adapter.has_avif_encode is True
        assert adapter.backend_info is not None
        assert adapter.backend_info.is_llvmpipe is True
        assert adapter.backend_info.is_cpu is False

        # Verify lifecycle thread is NOT the calling test thread.
        assert sr_mod.init_thread_names
        assert sr_mod.init_thread_names[0] != threading.current_thread().name
        assert sr_mod.init_thread_names[0].startswith("sr-lifecycle")

        call_names = [c[0] for c in sr_mod.calls]
        assert ("setThreadNum", (0, 0, 0), {}) in sr_mod.calls
        assert ("setModelPath", ("/models",), {}) in sr_mod.calls
        assert ("initSet", (0, 0), {"noDefaultPath": 1}) in sr_mod.calls
        assert ("setModelCacheSize", (1,), {}) in sr_mod.calls
        assert ("setWebpQuality", (85,), {}) in sr_mod.calls
        assert ("setAvifQuality", (72,), {}) in sr_mod.calls
        assert ("setAvifSpeed", (4,), {}) in sr_mod.calls
        assert ("setJpegQuality", (88,), {}) in sr_mod.calls
        assert ("setJxlQuality", (92,), {}) in sr_mod.calls
        assert ("setGifQuality", (82,), {}) in sr_mod.calls
        assert ("setAutoTransform", (True,), {}) in sr_mod.calls
        assert ("setRealcuganSyncgap", (2,), {}) in sr_mod.calls
        assert "registerModel" in call_names

        adapter.update_avif_quality(95)
        adapter.update_avif_speed(2)
        adapter.update_jpeg_quality(91)
        adapter.update_jxl_quality(96)
        adapter.update_gif_quality(75)
        assert ("setAvifQuality", (95,), {}) in sr_mod.calls
        assert ("setAvifSpeed", (2,), {}) in sr_mod.calls
        assert ("setJpegQuality", (91,), {}) in sr_mod.calls
        assert ("setJxlQuality", (96,), {}) in sr_mod.calls
        assert ("setGifQuality", (75,), {}) in sr_mod.calls
        with pytest.raises(ValueError):
            adapter.update_avif_quality(0)
        with pytest.raises(ValueError):
            adapter.update_avif_speed(11)
        with pytest.raises(ValueError):
            adapter.update_jpeg_quality(0)
        with pytest.raises(ValueError):
            adapter.update_jxl_quality(101)
        with pytest.raises(ValueError):
            adapter.update_gif_quality(0)

        models = adapter.get_model_list()
        assert any(
            m.is_auto_route and m.route_targets == ("MANGAJANAI_1200P_V1_ESRGAN_UP2X",)
            for m in models
        )
        assert any(str(m.key) == "custom:abc-123" and not m.is_builtin for m in models)
    finally:
        assert adapter.stop(wait=True) == 0
        assert adapter.state == EngineState.STOPPED


def test_sr_adapter_empty_models_dir_and_cpu_fallback() -> None:
    sr_mod = FakeSrModule(gpus=["GPU 0"], init_set_fail_gpu=True)
    adapter = SrEngineAdapter(sr_module=sr_mod, video_module=FakeVideoModule())
    try:
        adapter.initialize(EngineInitConfig(gpu_id=0, models_dir=""))
        assert not any(c[0] == "setModelPath" for c in sr_mod.calls)
        assert adapter.backend_info is not None
        assert adapter.backend_info.is_cpu is True
        assert adapter.backend_info.gpu_id == -1
    finally:
        adapter.stop(wait=True)


def test_sr_adapter_lease_busy_and_process_overloads() -> None:
    sr_mod = FakeSrModule()
    adapter = SrEngineAdapter(sr_module=sr_mod, video_module=FakeVideoModule())
    try:
        adapter.initialize(EngineInitConfig())
        with adapter.lease("job-1"):
            assert adapter.state == EngineState.BUSY
            with pytest.raises(EngineBusyError):
                adapter.acquire_lease("job-2")
            with pytest.raises(EngineBusyError):
                adapter.update_models_dir("/other")
            with pytest.raises(EngineBusyError):
                adapter.update_syncgap(1)

            res_scale = adapter.process(
                b"img", 1, scale=2.0, output_format="webp", tile_size=100, quality=88
            )
            assert res_scale.data == b"out-bytes"
            assert res_scale.error_code == "ok"
            assert sr_mod.calls[-1][2].get("quality") == 88
            with pytest.raises(ValueError):
                adapter.process(b"img", 1, scale=2.0, quality=101)

            res_wh = adapter.process(b"img", 1, width=320, height=240, output_format="png")
            assert res_wh.out_width == 32

        assert adapter.state == EngineState.READY
        adapter.update_syncgap(1)
        adapter.update_models_dir("/new_models")

        process_calls = [c for c in sr_mod.calls if c[0] == "process"]
        assert "scale" in process_calls[0][2]
        assert "width" not in process_calls[0][2]
        assert process_calls[1][2]["width"] == 320
        assert process_calls[1][2]["height"] == 240
    finally:
        adapter.stop(wait=True)


@pytest.mark.parametrize(
    ("upstream_exc", "expected_exc"),
    [
        (FakeFfprobeNotFoundError("no ffprobe"), FfprobeMissingError),
        (FakeVfrConfirmationRequiredError("vfr"), VfrConfirmError),
        (FakeIncompatibleSubtitleError("pgs"), SubtitleIncompatibleError),
        (FakeManifestMismatchError("mismatch"), ManifestChangedError),
    ],
)
def test_sr_adapter_translates_video_errors(
    upstream_exc: Exception,
    expected_exc: type[Exception],
) -> None:
    video_mod = FakeVideoModule()
    video_mod.raise_on_upscale = upstream_exc
    adapter = SrEngineAdapter(sr_module=FakeSrModule(), video_module=video_mod)
    try:
        adapter.initialize(EngineInitConfig())
        with pytest.raises(expected_exc):
            adapter.upscale_video_segmented("ffmpeg", "in.mkv", "out.mkv", "work", 1, scale=2.0)
    finally:
        adapter.stop(wait=True)


def test_sr_adapter_upscale_video_callbacks_and_controller() -> None:
    video_mod = FakeVideoModule()
    adapter = SrEngineAdapter(sr_module=FakeSrModule(), video_module=video_mod)
    try:
        adapter.initialize(EngineInitConfig())
        ctrl = adapter.create_video_controller()
        progress_events = []
        seg_events = []
        res = adapter.upscale_video_segmented(
            "ffmpeg",
            "in.mkv",
            "out.mkv",
            "work",
            1,
            scale=2.0,
            controller=ctrl,
            progress_callback=progress_events.append,
            on_segment_committed=seg_events.append,
        )
        assert res.frames == 240
        assert len(progress_events) == 1
        assert progress_events[0].percent == 25.0
        assert len(seg_events) == 1
        assert seg_events[0].actual_frames == 60
        ctrl.request_graceful_stop()
        assert ctrl.is_graceful_stop is True
    finally:
        adapter.stop(wait=True)


# ---------------------------------------------------------------------------
# MediaCodecGateway
# ---------------------------------------------------------------------------


def test_media_codec_gateway_stateless_calls() -> None:
    sr_mod = FakeSrModule()
    video_mod = FakeVideoModule()
    gateway = MediaCodecGateway(sr_module=sr_mod, video_module=video_mod)

    frame = gateway.decode_raw(b"jxl", max_edge=8, auto_transform=False)
    assert frame.width == 8
    assert frame.height == 6
    assert frame.orig_width == 16
    assert frame.downsampled is True
    assert frame.bit_depth == 16

    conv = gateway.convert(b"png", output_format="webp", auto_transform=True)
    assert conv.data == b"converted"
    assert conv.format == "webp"

    caps = gateway.probe_ffmpeg_capabilities("/ffmpeg/bin")
    assert caps.available is True
    assert "hevc_nvenc" in caps.hw_encoders

    info = gateway.probe_video("ffmpeg", "movie.mkv")
    assert info.width == 1920
    assert info.used_ffprobe is True

    video_mod.raise_on_probe = FakeFfprobeNotFoundError("missing")
    with pytest.raises(FfprobeMissingError):
        gateway.probe_video("ffmpeg", "movie.mkv")


# ---------------------------------------------------------------------------
# CustomModelSmokeTester
# ---------------------------------------------------------------------------


def _sample_custom_spec(tmp_path: Path) -> CustomModelSpec:
    return CustomModelSpec(
        id="smoke-1",
        display_name="Smoke Test Model",
        model_dir=str(tmp_path),
        file_name="model",
        engine="realesrgan",
        scale=2,
    )


def test_smoke_test_main_from_args_ok_and_failure(tmp_path: Path) -> None:
    spec = _sample_custom_spec(tmp_path)
    payload_path = tmp_path / "payload.json"
    result_path = tmp_path / "result.json"
    payload_path.write_text(json.dumps(spec.to_dict()), encoding="utf-8")

    fake_ok = FakeSrModule()
    rc = main_from_args(payload_path, result_path, sr_module=fake_ok)
    assert rc == 0
    data = json.loads(result_path.read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert ("setThreadNum", (0, 0, 0), {}) in fake_ok.calls
    assert ("initSet", (-1, 0), {"noDefaultPath": 1}) in fake_ok.calls
    assert ("stop", (), {"wait": True}) in fake_ok.calls

    fake_fail = FakeSrModule()
    fake_fail.process_raw_result = {
        "data": None,
        "error": "unsupported layer",
        "errorCode": "model_error",
    }
    rc = main_from_args(payload_path, result_path, sr_module=fake_fail)
    assert rc == 0
    data = json.loads(result_path.read_text(encoding="utf-8"))
    assert data["ok"] is False
    assert data["error_code"] == "model_error"


def test_smoke_tester_handles_crash_timeout_and_noisy_stdout(tmp_path: Path) -> None:
    spec = _sample_custom_spec(tmp_path)
    tester = CustomModelSmokeTester()

    def _fake_noisy_ok(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        # Ignore stdout noise; only result JSON file matters.
        out_path = Path(cmd[cmd.index("--result-out") + 1])
        out_path.write_text(
            json.dumps({"ok": True, "error_code": "ok", "error": "", "elapsed_ms": 12.5}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    with patch("sr_gui.infra.model_smoke_test.subprocess.run", side_effect=_fake_noisy_ok):
        res = tester.run(spec, timeout_s=5.0)
        assert res.ok is True
        assert res.elapsed_ms == 12.5

    def _fake_crash(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, -11)

    with patch("sr_gui.infra.model_smoke_test.subprocess.run", side_effect=_fake_crash):
        res = tester.run(spec, timeout_s=5.0)
        assert res.ok is False
        assert res.error_code == "process_crash"

    def _fake_timeout(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd, timeout=0.1)

    with patch("sr_gui.infra.model_smoke_test.subprocess.run", side_effect=_fake_timeout):
        res = tester.run(spec, timeout_s=0.1)
        assert res.ok is False
        assert res.error_code == "timeout"


def test_cli_smoke_test_dispatch_does_not_import_pyside6(tmp_path: Path) -> None:
    payload_path = tmp_path / "payload.json"
    result_path = tmp_path / "result.json"
    # Intentionally nonexistent model so smoke test exits cleanly with ok=False.
    payload_path.write_text(
        json.dumps(
            {
                "id": "cli-check",
                "model_dir": str(tmp_path),
                "file_name": "does_not_exist",
                "engine": "realesrgan",
                "scale": 2,
                "prepadding": -1,
                "noise": -1,
            }
        ),
        encoding="utf-8",
    )
    script = (
        "import sys; "
        "from sr_gui.__main__ import main; "
        f"rc = main(['--smoke-test-model', {str(payload_path)!r}, "
        f"'--result-out', {str(result_path)!r}]); "
        "assert 'PySide6' not in sys.modules, 'PySide6 must not be imported'; "
        "raise SystemExit(rc)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert result_path.exists()
    data = json.loads(result_path.read_text(encoding="utf-8"))
    assert data["ok"] is False


# ---------------------------------------------------------------------------
# ImageDecodeProxy
# ---------------------------------------------------------------------------


def test_image_decode_proxy_exif_jxl_16bit_and_downscale(tmp_path: Path) -> None:
    # Real sr_vulkan decodeRaw verifies EXIF auto-orientation and max_edge downscaling.
    real_proxy = ImageDecodeProxy()
    jpeg_bytes = make_exif_rotated_jpeg_bytes(20, 10, orientation=6)
    rotated = real_proxy.decode_static(jpeg_bytes, auto_transform=True)
    assert (rotated.width, rotated.height) == (10, 20)
    raw = real_proxy.decode_static(jpeg_bytes, auto_transform=False)
    assert (raw.width, raw.height) == (20, 10)

    png_bytes = make_png_bytes(40, 20)
    small = real_proxy.decode_static(png_bytes, max_edge=10)
    assert (small.width, small.height) == (10, 5)
    assert small.downsampled is True
    assert (small.orig_width, small.orig_height) == (40, 20)

    # All formats route cleanly through MediaCodecGateway.decode_raw & probe_image.
    sr_mod = FakeSrModule()
    gateway = MediaCodecGateway(sr_module=sr_mod, video_module=FakeVideoModule())
    proxy = ImageDecodeProxy(media_gateway=gateway)

    # JXL path routes through decode_raw
    jxl_path = tmp_path / "sample.jxl"
    jxl_path.write_bytes(b"\xff\x0a\x00\x00")
    jxl_frame = proxy.decode_static(jxl_path, max_edge=8192, auto_transform=True)
    assert jxl_frame.bit_depth == 16
    assert any(c[0] == "decodeRaw" for c in sr_mod.calls)

    # AVIF / HEIC / 16-bit PNG / TIFF / JP2 / J2K / CUR / PSD / PNM / TGA all route via decode_raw
    native_samples = (
        ("sample.avif", b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1miaf"),
        ("sample.heic", b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"),
        ("sample16.png", make_16bit_png_header_bytes()),
        ("sample.tiff", b"II*\x00\x08\x00\x00\x00"),
        ("sample.jp2", b"\x00\x00\x00\x0cjP  \r\n\x87\n\x00\x00"),
        ("sample.j2k", b"\xff\x4f\xff\x51\x00\x2f"),
        ("sample.cur", b"\x00\x00\x02\x00\x01\x00\x10\x10"),
        ("sample.psd", b"8BPS\x00\x01\x00\x00\x00\x00\x00\x00"),
        ("sample.ppm", b"P6\n2 2\n255\n\x00\x00\x00"),
        ("sample.tga", b"stub-tga"),
    )
    for filename, magic_bytes in native_samples:
        sample_path = tmp_path / filename
        sample_path.write_bytes(magic_bytes)

        sr_mod.calls.clear()
        frame_by_path = proxy.decode_static(sample_path, max_edge=8192, auto_transform=True)
        assert frame_by_path.width == 8
        assert proxy.is_animated(sample_path) is False
        assert any(c[0] == "decodeRaw" for c in sr_mod.calls)

        sr_mod.calls.clear()
        frame_by_bytes = proxy.decode_static(magic_bytes, max_edge=8192, auto_transform=True)
        assert frame_by_bytes.width == 8
        assert proxy.is_animated(magic_bytes) is False
        assert any(c[0] == "decodeRaw" for c in sr_mod.calls)


def test_image_decode_proxy_animation_lru_bounds() -> None:
    proxy = ImageDecodeProxy()
    gif_bytes = make_animated_gif_bytes(frames=6, size=(32, 24), duration_ms=60)
    assert proxy.is_animated(gif_bytes) is True

    seq = proxy.open_animation(gif_bytes, max_edge=1920, max_frames=2, max_bytes=64 * 1024 * 1024)
    try:
        assert seq.frame_count == 6
        f0 = seq.get_frame(0)
        f1 = seq.get_frame(1)
        f2 = seq.get_frame(2)
        assert f0.frame_index == 0
        assert f1.frame_index == 1
        assert f2.frame_index == 2
        assert seq.cached_frame_count <= 2
    finally:
        seq.close()
        assert seq.cached_frame_count == 0
        assert seq.cached_bytes == 0

    # Byte-cap eviction test: each 24x24 RGBA frame = 2304 bytes -> cap at 4000 holds <= 1 frame
    webp_bytes = make_animated_webp_bytes(frames=4, size=(24, 24), duration_ms=50)
    wseq = proxy.open_animation(webp_bytes, max_edge=1920, max_frames=32, max_bytes=4000)
    try:
        wseq.get_frame(0)
        wseq.get_frame(2)
        assert wseq.cached_bytes <= 4000
        assert wseq.cached_frame_count <= 1
    finally:
        wseq.close()


def test_logging_and_adapter_import_without_pyside6() -> None:
    script = (
        "import sys; "
        "import sr_gui, sr_gui.domain, sr_gui.infra; "
        "import sr_gui.infra.sr_adapter, sr_gui.infra.media_gateway; "
        "import sr_gui.infra.model_smoke_test, sr_gui.infra.video_pipeline; "
        "assert 'PySide6' not in sys.modules, 'PySide6 must not be imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr


def test_local_video_pipeline_webm_vp9_av1_and_subtitles() -> None:
    import io

    from sr_gui.infra import video_pipeline as vp

    # Bit depth resolution (including GUI "10" -> 16-bit internal pipe)
    assert vp._resolve_proc_bit_depth("10", 8, "auto") == 16
    assert vp._resolve_proc_bit_depth(10, 8, "auto") == 16
    assert vp._resolve_proc_bit_depth("8", 10, "auto") == 8
    assert vp._resolve_proc_bit_depth("auto", 10, "auto") == 16
    assert vp._resolve_proc_bit_depth("auto", 10, "sdr") == 8
    with pytest.raises(ValueError):
        vp._resolve_proc_bit_depth("12", 8, "auto")

    assert vp._default_vcodec_for_output("out.webm", 8) == "libvpx-vp9"
    assert vp._default_vcodec_for_output("out.flv", 16) == "libx264"
    assert vp._default_vcodec_for_output("out.mkv", 8) == "libx264"
    assert vp._default_vcodec_for_output("out.mkv", 16) == "libx265"

    # Container-aware audio codec fallback (including RMVB cook -> MP4 aac, Opus -> WebM copy)
    assert vp._resolve_audio_codec("out.webm", "copy") == "libopus"
    assert vp._resolve_audio_codec("out.webm", "copy", ("opus",)) == "copy"
    assert vp._resolve_audio_codec("out.webm", "copy", ("aac",)) == "libopus"
    assert vp._resolve_audio_codec("out.webm", "aac") == "libopus"
    assert vp._resolve_audio_codec("out.webm", "libvorbis") == "libvorbis"
    assert vp._resolve_audio_codec("out.mp4", "copy", ("cook",)) == "aac"
    assert vp._resolve_audio_codec("out.mp4", "copy", ("aac",)) == "copy"
    assert vp._resolve_audio_codec("out.flv", "copy", ("dts",)) == "aac"
    assert vp._resolve_audio_codec("out.mkv", "copy", ("cook", "dts")) == "copy"
    assert vp._resolve_audio_codec("out.mkv", "libopus") == "libopus"

    # MP4 faststart flag in final mux command
    base_info: Any = {
        "hasAudio": True,
        "audioCodecs": ["cook"],
        "hasSubtitles": False,
        "subtitleStreams": [],
    }
    mp4_mux = vp._build_mux_cmd(
        "ffmpeg",
        "concat.txt",
        "in.rmvb",
        "out.mp4",
        base_info,
        copy_audio=True,
        audio_codec="copy",
        copy_subtitles=False,
        subtitle_policy="strict",
    )
    assert "-movflags" in mp4_mux and "+faststart" in mp4_mux
    assert "-c:a" in mp4_mux and mp4_mux[mp4_mux.index("-c:a") + 1] == "aac"

    mkv_mux = vp._build_mux_cmd(
        "ffmpeg",
        "concat.txt",
        "in.rmvb",
        "out.mkv",
        base_info,
        copy_audio=True,
        audio_codec="copy",
        copy_subtitles=False,
        subtitle_policy="strict",
    )
    assert "-movflags" not in mkv_mux
    assert mkv_mux[mkv_mux.index("-c:a") + 1] == "copy"

    vp9_cmd: list[str] = []
    vp._append_encoder_quality_and_gop(vp9_cmd, "libvpx-vp9", 30, "4", closed_gop_frames=60)
    assert "-preset" not in vp9_cmd
    assert "-b:v" in vp9_cmd and "0" in vp9_cmd
    assert "-crf" in vp9_cmd and "30" in vp9_cmd
    assert "-cpu-used" in vp9_cmd and "4" in vp9_cmd
    assert "-row-mt" in vp9_cmd

    av1_cmd: list[str] = []
    vp._append_encoder_quality_and_gop(av1_cmd, "libsvtav1", 32, "7", closed_gop_frames=60)
    assert "-preset" in av1_cmd and "7" in av1_cmd
    assert "-crf" in av1_cmd and "32" in av1_cmd

    text_info: Any = {
        "hasSubtitles": True,
        "subtitleStreams": [{"subIndex": 0, "codecName": "subrip"}],
    }
    assert vp._resolve_subtitle_args("out.webm", text_info, True, "strict") == [
        "-map",
        "1:s?",
        "-c:s",
        "webvtt",
    ]

    bitmap_info: Any = {
        "hasSubtitles": True,
        "subtitleStreams": [{"subIndex": 0, "codecName": "hdmv_pgs_subtitle"}],
    }
    with pytest.raises(vp.IncompatibleSubtitleError):
        vp._resolve_subtitle_args("out.webm", bitmap_info, True, "strict")
    assert vp._resolve_subtitle_args("out.webm", bitmap_info, True, "skip_incompatible") == []

    with pytest.raises(vp.IncompatibleSubtitleError):
        vp._resolve_subtitle_args("out.flv", text_info, True, "strict")
    assert vp._resolve_subtitle_args("out.flv", text_info, True, "skip_incompatible") == []

    # Async reader and writer round-trip without deadlocks (bytearray zero-copy return)
    reader = vp._AsyncFrameReader(io.BytesIO(b"AAAABBBB"), frame_bytes=4)
    f0 = reader.next_frame()
    f1 = reader.next_frame()
    assert isinstance(f0, bytearray) and bytes(f0) == b"AAAA"
    assert isinstance(f1, bytearray) and bytes(f1) == b"BBBB"
    assert reader.next_frame() is None
    reader.request_stop()
    reader.join(timeout=1.0)

    sink = io.BytesIO()
    written: list[bytes] = []

    class _CaptureSink:
        def write(self, data: bytes) -> int:
            written.append(data)
            return len(data)

        def close(self) -> None:
            sink.close()

    writer = vp._AsyncSegmentWriter(_CaptureSink())
    writer.enqueue(b"1111")
    writer.enqueue(b"2222")
    assert writer.finish(timeout=2.0) is True
    assert written == [b"1111", b"2222"]


def test_video_pipeline_review_bugfixes(tmp_path: Path) -> None:
    import threading
    from fractions import Fraction

    from sr_gui.infra import video_pipeline as vp

    # BUG-02: resume -ss must be relative to format_start_time and backtrack 25s
    info_ts: Any = {
        "width": 1920,
        "height": 1080,
        "isHdr": False,
        "colorSpace": "bt709",
        "colorRange": "tv",
        "colorPrimaries": "bt709",
        "colorTrc": "bt709",
        "sarStr": "32:27",
        "hasAudio": True,
        "audioCodecs": ["aac", "dts"],
        "audioChannels": [2, 6],
        "hasSubtitles": True,
        "subtitleStreams": [{"subIndex": 0, "codecName": "ass"}],
        "rotation": 0,
    }
    dec_cmd = vp._build_decoder_cmd(
        "ffmpeg",
        "rec.ts",
        info_ts,
        "rgb24",
        "auto",
        fps_frac=Fraction(24, 1),
        start_time_frac=Fraction(1000, 1),
        format_start_time_frac=Fraction(1000, 1),
        resume_frame=720,  # 30s into stream; k_anchor=716 -> ~29.83s -> seek ~4.83s (NOT 1020s!)
    )
    ss_val = float(dec_cmd[dec_cmd.index("-ss") + 1])
    assert 4.0 <= ss_val <= 6.0

    # BUG-03 + BUG-08 (SAR): explicit swscale matrix/range + setsar when preserving SAR
    enc_cmd = vp._build_segment_encoder_cmd(
        "ffmpeg",
        "seg_0000.tmp.mkv",
        info_ts,
        pipe_pix_fmt="rgb24",
        out_w=3840,
        out_h=2160,
        fps_str="24/1",
        out_vcodec="libx265",
        out_pix_fmt="yuv420p10le",
        crf=20,
        preset="medium",
        hdr_mode="auto",
        closed_gop_frames=120,
        preserve_sar=True,
    )
    vf_val = enc_cmd[enc_cmd.index("-vf") + 1]
    assert "scale=out_color_matrix=bt709:out_range=tv" in vf_val
    assert "setsar=32/27" in vf_val
    # OPT-07: no scenecut disabling or huge keyint_min
    assert "-sc_threshold" not in enc_cmd
    assert "-keyint_min" not in enc_cmd
    assert "scenecut=0" not in " ".join(enc_cmd)

    # BT.2020nc maps to scale out_color_matrix=bt2020
    info_hdr: Any = {**info_ts, "isHdr": True, "colorSpace": "bt2020nc", "colorRange": "pc"}
    assert vp._resolve_swscale_color_args(info_hdr, "auto", 3840, 2160) == ("bt2020", "pc")
    assert vp._resolve_swscale_color_args(info_hdr, "sdr", 3840, 2160) == ("bt709", "tv")

    # BUG-08: MP4 HEVC hvc1 tag, multi-audio per-stream copy/aac, no rotate=0 when rotation==0
    mp4_mux = vp._build_mux_cmd(
        "ffmpeg",
        "concat.txt",
        "in.mkv",
        "out.mp4",
        info_ts,
        copy_audio=True,
        audio_codec="copy",
        copy_subtitles=False,
        subtitle_policy="strict",
        out_vcodec="libx265",
        input_offset_s=0.0,
    )
    assert "-itsoffset" not in mp4_mux
    assert "-tag:v" in mp4_mux and mp4_mux[mp4_mux.index("-tag:v") + 1] == "hvc1"
    assert "-c:a:0" in mp4_mux and mp4_mux[mp4_mux.index("-c:a:0") + 1] == "copy"
    assert "-c:a:1" in mp4_mux and mp4_mux[mp4_mux.index("-c:a:1") + 1] == "aac"
    assert "rotate=0" not in mp4_mux

    # BUG-08: MKV copies embedded subtitle fonts (1:t?) & rotated video resets rotate=0
    info_rot: Any = {**info_ts, "rotation": 90}
    mkv_mux = vp._build_mux_cmd(
        "ffmpeg",
        "concat.txt",
        "in.mkv",
        "out.mkv",
        info_rot,
        copy_audio=True,
        audio_codec="copy",
        copy_subtitles=True,
        subtitle_policy="strict",
        out_vcodec="libx264",
    )
    assert "1:t?" in mkv_mux and "-c:t" in mkv_mux
    assert "rotate=0" in mkv_mux

    # BUG-08: WebM 5.1 audio adds -mapping_family 1; AMF adds -qp_b; HW default quality
    webm_audio = vp._resolve_audio_args("out.webm", "copy", ("aac",), (6,))
    assert "-mapping_family" in webm_audio and "1" in webm_audio

    amf_cmd: list[str] = []
    vp._append_encoder_quality_and_gop(amf_cmd, "hevc_amf", 20, None)
    assert "-qp_i" in amf_cmd and "-qp_p" in amf_cmd and "-qp_b" in amf_cmd

    nvenc_default: list[str] = []
    vp._append_encoder_quality_and_gop(nvenc_default, "h264_nvenc", vp._UNSET, vp._UNSET)
    assert "-cq" in nvenc_default

    # BUG-04: writer.finish(timeout) closes stdin and returns False on stalled write
    unblock = threading.Event()
    closed = threading.Event()

    class _BlockedSink:
        def write(self, _data: bytes) -> int:
            unblock.wait(timeout=2.0)
            return 0

        def close(self) -> None:
            closed.set()
            unblock.set()

    stalled_writer = vp._AsyncSegmentWriter(_BlockedSink())
    stalled_writer.enqueue(b"xxxx")
    assert stalled_writer.finish(timeout=0.05) is False
    assert closed.is_set()

    # BUG-13: case-insensitive ffprobe resolution & explicit missing path returns None
    ff_dir = tmp_path / "bin"
    ff_dir.mkdir()
    ff_exe = ff_dir / "FFmpeg.exe"
    fp_exe = ff_dir / "FFprobe.exe"
    ff_exe.write_bytes(b"")
    fp_exe.write_bytes(b"")
    assert vp._resolve_ffprobe(str(ff_exe)) == str(fp_exe)
    assert vp._resolve_ffprobe(str(ff_exe), str(ff_dir / "nonexistent_ffprobe.exe")) is None

    # BUG-13: 120-packet B-frame tail gap should not falsely trigger VFR
    cfr_packets = [{"pts_time": f"{i / 24.0:.6f}"} for i in range(118)]
    # Add 2 out-of-order reference frames at tail leaving a gap (simulating 120-pkt DTS cap)
    cfr_packets.extend([{"pts_time": f"{124 / 24.0:.6f}"}, {"pts_time": f"{128 / 24.0:.6f}"}])
    fake_proc = subprocess.CompletedProcess(
        args=["ffprobe"],
        returncode=0,
        stdout=json.dumps({"packets": cfr_packets}).encode("utf-8"),
        stderr=b"",
    )
    with patch("sr_gui.infra.video_pipeline.subprocess.run", return_value=fake_proc):
        res_head, abn_head, _ = vp._sample_vfr_interval(
            "ffprobe",
            "cfr.mkv",
            24.0,
            1 / 1000.0,
            stream_spec="v:0",
            interval_spec="%+#120",
            packet_cap=120,
        )
        assert res_head is False and abn_head == 0


def test_video_pipeline_v2_color_hdr_hw_fps_sar_and_params() -> None:
    from fractions import Fraction

    from sr_gui.infra import video_pipeline as vp

    # V2-02 + V2-13: untagged HD decodes as bt709; untagged SD upscaled to HD decodes as bt601
    # (source geometry) and encodes as bt709 with explicit VUI tags + spline chroma flags.
    untagged_hd: Any = {
        "width": 1280,
        "height": 720,
        "isHdr": False,
        "pixFmt": "yuv420p",
        "colorSpace": "unknown",
        "colorRange": "unknown",
        "colorPrimaries": "unknown",
        "colorTrc": "unknown",
    }
    dec_hd = vp._build_decoder_cmd(
        "ffmpeg",
        "hd.mkv",
        untagged_hd,
        "rgb24",
        "auto",
        fps_frac=Fraction(24, 1),
        start_time_frac=Fraction(0, 1),
    )
    dec_hd_vf = dec_hd[dec_hd.index("-vf") + 1]
    assert (
        "scale=in_color_matrix=bt709:in_range=tv:"
        "flags=spline+accurate_rnd+full_chroma_int+full_chroma_inp"
    ) in dec_hd_vf

    untagged_sd: Any = {
        "width": 640,
        "height": 480,
        "isHdr": False,
        "pixFmt": "yuvj420p",
        "colorSpace": "unknown",
        "colorRange": "unknown",
        "colorPrimaries": "unknown",
        "colorTrc": "unknown",
    }
    assert vp._resolve_input_color_args(untagged_sd) == ("bt601", "pc")
    assert vp._resolve_swscale_color_args(untagged_sd, "auto", 1280, 960) == ("bt709", "pc")
    dec_sd = vp._build_decoder_cmd(
        "ffmpeg",
        "sd.mkv",
        untagged_sd,
        "rgb24",
        "auto",
        fps_frac=Fraction(24, 1),
        start_time_frac=Fraction(0, 1),
    )
    assert "scale=in_color_matrix=bt601:in_range=pc:" in dec_sd[dec_sd.index("-vf") + 1]

    enc_sd = vp._build_segment_encoder_cmd(
        "ffmpeg",
        "seg_0000.tmp.mkv",
        untagged_sd,
        pipe_pix_fmt="rgb24",
        out_w=1280,
        out_h=960,
        fps_str="24/1",
        out_vcodec="libx264",
        out_pix_fmt="yuv420p",
        crf=18,
        preset="medium",
        hdr_mode="auto",
        extra_output_args=["-x264-params", "ref=4"],
    )
    assert enc_sd[enc_sd.index("-colorspace") + 1] == "bt709"
    assert enc_sd[enc_sd.index("-color_range") + 1] == "pc"
    # V2-15: single merged -x264-params containing repeat-headers=1 and user ref=4
    assert enc_sd.count("-x264-params") == 1
    x264_p = enc_sd[enc_sd.index("-x264-params") + 1]
    assert "repeat-headers=1" in x264_p and "ref=4" in x264_p

    # V2-04: VAAPI hwupload + device, H.264 HW 8-bit cap, VideoToolbox p010le
    assert vp._default_out_pix_fmt("h264_nvenc", 16) == "yuv420p"
    assert vp._default_out_pix_fmt("h264_videotoolbox", 16) == "yuv420p"
    assert vp._default_out_pix_fmt("hevc_videotoolbox", 16) == "p010le"
    assert vp._default_out_pix_fmt("h264_vaapi", 8) == "nv12"
    assert vp._default_out_pix_fmt("hevc_vaapi", 16) == "p010le"

    vaapi_cmd = vp._build_segment_encoder_cmd(
        "ffmpeg",
        "seg_0000.tmp.mkv",
        untagged_hd,
        pipe_pix_fmt="rgb48le",
        out_w=2560,
        out_h=1440,
        fps_str="24/1",
        out_vcodec="hevc_vaapi",
        out_pix_fmt="p010le",
        crf=22,
        preset=None,
        hdr_mode="auto",
    )
    assert "-vaapi_device" in vaapi_cmd
    vaapi_vf = vaapi_cmd[vaapi_cmd.index("-vf") + 1]
    assert "format=p010,hwupload" in vaapi_vf
    # VAAPI output must not emit software -pix_fmt after -c:v hevc_vaapi
    codec_pos = vaapi_cmd.index("hevc_vaapi")
    assert "-pix_fmt" not in vaapi_cmd[codec_pos:]

    # V2-07: CFR prefers exact r_frame_rate within 0.5% and snaps standard broadcast rates
    cfr_mkv: Any = {"fpsStr": "2997/125", "rFpsStr": "24000/1001", "isVfr": False}
    assert vp._normalize_target_fps(cfr_mkv) == Fraction(24000, 1001)
    broken_r: Any = {"fpsStr": "24/1", "rFpsStr": "1000/1", "isVfr": False}
    assert vp._normalize_target_fps(broken_r) == Fraction(24, 1)

    # V2-08 + V2-15: HDR10 metadata parsed & merged into libx265 / libsvtav1
    hdr_side_data = [
        {
            "side_data_type": "Mastering display metadata",
            "green_x": "13250/50000",
            "green_y": "34500/50000",
            "blue_x": "7500/50000",
            "blue_y": "3000/50000",
            "red_x": "34000/50000",
            "red_y": "16000/50000",
            "white_point_x": "15635/50000",
            "white_point_y": "16450/50000",
            "max_luminance": "10000000/10000",
            "min_luminance": "50/10000",
        },
        {
            "side_data_type": "Content light level metadata",
            "max_content": 1000,
            "max_average": 400,
        },
    ]
    md_str, cll_str = vp._parse_hdr10_side_data(hdr_side_data)
    assert md_str == "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,50)"
    assert cll_str == "1000,400"

    hdr_info: Any = {
        **untagged_hd,
        "isHdr": True,
        "colorPrimaries": "bt2020",
        "colorTrc": "smpte2084",
        "colorSpace": "bt2020nc",
        "colorRange": "tv",
        "hdrMasterDisplay": md_str,
        "hdrMaxCll": cll_str,
    }
    x265_hdr = vp._build_segment_encoder_cmd(
        "ffmpeg",
        "seg_0000.tmp.mp4",
        hdr_info,
        pipe_pix_fmt="rgb48le",
        out_w=2560,
        out_h=1440,
        fps_str="24000/1001",
        out_vcodec="libx265",
        out_pix_fmt="yuv420p10le",
        crf=18,
        preset="medium",
        hdr_mode="auto",
        extra_output_args=["-x265-params", "aq-mode=3"],
        segment_container="mp4",
        video_track_timescale=24000,
    )
    assert x265_hdr.count("-x265-params") == 1
    x265_p = x265_hdr[x265_hdr.index("-x265-params") + 1]
    assert "repeat-headers=1" in x265_p
    assert "hdr10=1" in x265_p
    assert f"master-display={md_str}" in x265_p
    assert "max-cll=1000,400" in x265_p
    assert "aq-mode=3" in x265_p
    # V2-17: MP4 segment container + exact timescale
    assert x265_hdr[x265_hdr.index("-f") + 1] == "rawvideo"
    assert x265_hdr[x265_hdr.index("-video_track_timescale") + 1] == "24000"
    assert x265_hdr[-2:] == ["mp4", "seg_0000.tmp.mp4"]

    svt_hdr = vp._build_segment_encoder_cmd(
        "ffmpeg",
        "seg_0000.tmp.mkv",
        hdr_info,
        pipe_pix_fmt="rgb48le",
        out_w=2560,
        out_h=1440,
        fps_str="24000/1001",
        out_vcodec="libsvtav1",
        out_pix_fmt="yuv420p10le",
        crf=30,
        preset="6",
        hdr_mode="auto",
    )
    svt_p = svt_hdr[svt_hdr.index("-svtav1-params") + 1]
    assert "mastering-display=G(0.265,0.69)" in svt_p
    assert "content-light=1000,400" in svt_p

    # V2-11: probe_video inverts SAR on 90-degree rotated video
    rot_payload = {
        "streams": [
            {
                "codec_type": "video",
                "width": 1920,
                "height": 1080,
                "sample_aspect_ratio": "4:3",
                "avg_frame_rate": "2997/125",
                "r_frame_rate": "24000/1001",
                "nb_frames": "100",
                "duration": "4.17",
                "pix_fmt": "yuv420p",
                "tags": {"rotate": "90"},
            }
        ],
        "format": {"duration": "4.17", "start_time": "0"},
    }
    probe_proc = subprocess.CompletedProcess(
        args=["ffprobe"], returncode=0, stdout=json.dumps(rot_payload).encode("utf-8"), stderr=b""
    )
    with (
        patch("sr_gui.infra.video_pipeline._resolve_ffprobe", return_value="ffprobe"),
        patch("sr_gui.infra.video_pipeline.subprocess.run", return_value=probe_proc),
        patch(
            "sr_gui.infra.video_pipeline._detect_vfr_from_packets",
            return_value=(False, False),
        ),
    ):
        probed = vp.probe_video("ffmpeg", "rot.mkv")
    assert probed["width"] == 1080 and probed["height"] == 1920
    assert probed["sarStr"] == "3:4"
    assert probed["fpsStr"] == "24000/1001"


def test_video_pipeline_v2_pipes_oom_device_lost_and_eof_safety(tmp_path: Path) -> None:
    import errno
    import io
    import threading
    import time

    from sr_gui.infra import video_pipeline as vp

    # V2-14: incomplete trailing frame raises RuntimeError instead of silent EOF
    bad_reader = vp._AsyncFrameReader(io.BytesIO(b"AAAABB"), frame_bytes=4)
    assert bytes(bad_reader.next_frame() or b"") == b"AAAA"
    with pytest.raises(RuntimeError, match="Incomplete frame"):
        bad_reader.next_frame()
    bad_reader.stop()

    # V2-05: next_frame & enqueue abort promptly on blocked streams
    class _NeverRead:
        def readinto(self, _buf: Any) -> int:
            time.sleep(0.5)
            return 0

    abort_flag = threading.Event()
    blocked_reader = vp._AsyncFrameReader(_NeverRead(), frame_bytes=4)
    threading.Timer(0.05, abort_flag.set).start()
    with pytest.raises(vp._PipelineAbortError):
        blocked_reader.next_frame(should_abort=abort_flag.is_set)
    blocked_reader.request_stop()

    # V2-09 + V2-16: partial writes loop to completion; Windows EINVAL translates cleanly
    chunks: list[bytes] = []

    class _PartialSink:
        def write(self, data: Any) -> int:
            raw = bytes(data)
            piece = raw[:2]
            chunks.append(piece)
            return len(piece)

        def close(self) -> None:
            pass

    pw = vp._AsyncSegmentWriter(_PartialSink())
    pw.enqueue(b"123456")
    assert pw.finish(timeout=2.0) is True
    assert b"".join(chunks) == b"123456"

    class _WinEinvalSink:
        def write(self, _data: Any) -> int:
            raise OSError(errno.EINVAL, "Invalid argument")

        def close(self) -> None:
            pass

    ew = vp._AsyncSegmentWriter(_WinEinvalSink())
    ew.enqueue(b"xxxx")
    with pytest.raises(RuntimeError, match="pipe closed unexpectedly"):
        ew.finish(timeout=2.0)

    # V2-03: OOM backoff retries 200 -> 100 and latches sticky_tile_cap; never calls getLastError
    class _FakeSrOom:
        def __init__(self) -> None:
            self.tiles: list[int] = []

        def processRaw(  # noqa: N802
            self, _raw: Any, *_args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            tile = int(kwargs["tileSize"])
            self.tiles.append(tile)
            if tile == 0 or tile > 100:
                return {"data": b"", "error": "vk oom", "errorCode": "oom"}
            return {"data": b"OK", "error": "", "errorCode": "ok", "procTick": 0.01}

        def getLastError(self) -> str:  # noqa: N802
            raise AssertionError("getLastError() must not be called")

    fake_oom = _FakeSrOom()
    res, code, _msg, cap, _ms = vp._infer_frame_with_oom_backoff(
        fake_oom,
        b"x" * 12,
        in_w=2,
        in_h=2,
        model_index=1,
        out_w=4,
        out_h=4,
        proc_bit_depth=8,
        base_tile=0,
        sticky_tile_cap=None,
    )
    assert res is not None and code == "ok" and cap == 100
    assert fake_oom.tiles == [0, 200, 100]

    # Subsequent frame respects latched sticky_tile_cap=100 directly
    res2, code2, _msg2, cap2, _ms2 = vp._infer_frame_with_oom_backoff(
        fake_oom,
        b"x" * 12,
        in_w=2,
        in_h=2,
        model_index=1,
        out_w=4,
        out_h=4,
        proc_bit_depth=8,
        base_tile=0,
        sticky_tile_cap=cap,
    )
    assert res2 is not None and code2 == "ok" and cap2 == 100
    assert fake_oom.tiles == [0, 200, 100, 100]

    # End-to-end mocked upscale_video_segmented checks:
    # 1) V2-01: decoder exits non-zero -> segment committed with is_final=False, NOT True!
    # 2) V2-06: cancel mid-segment -> result["frames"] rolls back to committed frames!
    # 3) V2-03: device_lost -> preserves partial segment & raises VulkanDeviceLostError!
    # 4) V2-18: has_zscale=False fails fast without spawning ffmpeg!
    src = tmp_path / "in.mkv"
    src.write_bytes(b"source-video-bytes")
    frame_in = b"\x01" * (2 * 2 * 3)
    frame_out = b"\x02" * (4 * 4 * 3)

    base_info: Any = {
        "width": 2,
        "height": 2,
        "fps": 24.0,
        "fpsStr": "24/1",
        "rFpsStr": "24/1",
        "startTimeStr": "0/1",
        "formatStartTimeStr": "0/1",
        "sarStr": "1:1",
        "totalFrames": 10,
        "duration": 10 / 24.0,
        "pixFmt": "yuv420p",
        "bitDepth": 8,
        "colorPrimaries": "bt709",
        "colorTrc": "bt709",
        "colorSpace": "bt709",
        "colorRange": "tv",
        "isHdr": False,
        "isVfr": False,
        "hasAudio": False,
        "audioCodecs": [],
        "audioChannels": [],
        "hasSubtitles": False,
        "subtitleStreams": [],
        "rotation": 0,
        "usedFfprobe": True,
    }

    # V2-18: has_zscale=False fails without invoking _check_zscale_filter
    hdr_probe: Any = {**base_info, "isHdr": True, "colorTrc": "smpte2084"}
    with (
        patch("sr_gui.infra.video_pipeline._resolve_ffprobe", return_value="ffprobe"),
        patch("sr_gui.infra.video_pipeline._check_zscale_filter") as zscale_spy,
    ):
        with pytest.raises(RuntimeError, match="zscale"):
            vp.upscale_video_segmented(
                "ffmpeg",
                src,
                tmp_path / "hdr.mkv",
                tmp_path / "w_zscale",
                1,
                encode=vp.VideoEncodeConfig(scale=2.0, hdr_mode="sdr"),
                preprobed_info=hdr_probe,
                has_zscale=False,
                sr_module=_FakeSrOom(),
            )
        zscale_spy.assert_not_called()

    class _FakeProc:
        def __init__(
            self,
            *,
            stdout_bytes: bytes = b"",
            rc: int = 0,
            out_file: Path | None = None,
            stderr_bytes: bytes = b"",
        ) -> None:
            self.stdin = io.BytesIO()
            self.stdout = io.BytesIO(stdout_bytes)
            self.stderr = io.BytesIO(stderr_bytes)
            self._rc = rc
            self._out_file = out_file

        def poll(self) -> int | None:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            if self._out_file is not None and self._rc == 0:
                self._out_file.write_bytes(b"segment-data")
            return self._rc

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    class _FakeSrSimple:
        def __init__(self, fail_at_frame: int | None = None, err_code: str = "device_lost") -> None:
            self.count = 0
            self.fail_at = fail_at_frame
            self.err_code = err_code

        def processRaw(  # noqa: N802
            self, _raw: Any, *_args: Any, **_kwargs: Any
        ) -> dict[str, Any]:
            idx = self.count
            self.count += 1
            if self.fail_at is not None and idx == self.fail_at:
                return {"data": b"", "error": "boom", "errorCode": self.err_code}
            return {"data": frame_out, "error": "", "errorCode": "ok", "procTick": 0.001}

    # V2-01: decoder outputs 3 frames then exits rc=1 -> segment stays is_final=False
    work_v201 = tmp_path / "work_v201"
    popen_bufsizes: list[int] = []

    def _popen_v201(cmd: list[str], **kwargs: Any) -> _FakeProc:
        popen_bufsizes.append(int(kwargs.get("bufsize", -1)))
        if "pipe:1" in cmd:
            return _FakeProc(stdout_bytes=frame_in * 3, rc=1, stderr_bytes=b"network error\n")
        return _FakeProc(rc=0, out_file=Path(cmd[-1]))

    with (
        patch("sr_gui.infra.video_pipeline._resolve_ffprobe", return_value="ffprobe"),
        patch("sr_gui.infra.video_pipeline.subprocess.Popen", side_effect=_popen_v201),
        patch("sr_gui.infra.video_pipeline._probe_segment_frame_count", return_value=3),
    ):
        with pytest.raises(RuntimeError, match="FFmpeg decoder failed"):
            vp.upscale_video_segmented(
                "ffmpeg",
                src,
                tmp_path / "out_v201.mkv",
                work_v201,
                1,
                encode=vp.VideoEncodeConfig(scale=2.0, vcodec="libx264"),
                preprobed_info=base_info,
                sr_module=_FakeSrSimple(),
            )
    manifest_v201 = json.loads((work_v201 / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest_v201["segments"]) == 1
    assert manifest_v201["segments"][0]["actual_frames"] == 3
    assert manifest_v201["segments"][0]["is_final"] is False
    # V2-09: decoder & encoder pipes both use bufsize=0
    assert popen_bufsizes == [0, 0]

    # V2-03: device_lost on frame 3 preserves frames 0..2 and raises VulkanDeviceLostError
    work_v203 = tmp_path / "work_v203"

    def _popen_v203(cmd: list[str], **kwargs: Any) -> _FakeProc:
        del kwargs
        if "pipe:1" in cmd:
            return _FakeProc(stdout_bytes=frame_in * 5, rc=0)
        return _FakeProc(rc=0, out_file=Path(cmd[-1]))

    with (
        patch("sr_gui.infra.video_pipeline._resolve_ffprobe", return_value="ffprobe"),
        patch("sr_gui.infra.video_pipeline.subprocess.Popen", side_effect=_popen_v203),
        patch("sr_gui.infra.video_pipeline._probe_segment_frame_count", return_value=3),
    ):
        with pytest.raises(vp.VulkanDeviceLostError):
            vp.upscale_video_segmented(
                "ffmpeg",
                src,
                tmp_path / "out_v203.mkv",
                work_v203,
                1,
                encode=vp.VideoEncodeConfig(scale=2.0, vcodec="libx264"),
                preprobed_info=base_info,
                sr_module=_FakeSrSimple(fail_at_frame=3, err_code="device_lost"),
            )
    manifest_v203 = json.loads((work_v203 / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest_v203["segments"]) == 1
    assert manifest_v203["segments"][0]["actual_frames"] == 3
    assert manifest_v203["segments"][0]["is_final"] is False

    # V2-06 + V2-12: segment 0 rotates async; cancel on frame 4 rolls back to committed frames
    work_v206 = tmp_path / "work_v206"
    ctrl = vp.VideoTaskController()
    committed_indices: list[int] = []

    def _on_progress_cancel(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 4:
            ctrl.cancel()
        return True

    with (
        patch("sr_gui.infra.video_pipeline._resolve_ffprobe", return_value="ffprobe"),
        patch("sr_gui.infra.video_pipeline.subprocess.Popen", side_effect=_popen_v203),
        patch("sr_gui.infra.video_pipeline._probe_segment_frame_count", return_value=2),
    ):
        res_cancel = vp.upscale_video_segmented(
            "ffmpeg",
            src,
            tmp_path / "out_v206.mkv",
            work_v206,
            1,
            encode=vp.VideoEncodeConfig(scale=2.0, vcodec="libx264"),
            segment=vp.SegmentConfig(max_segment_frames=2),
            preprobed_info=base_info,
            progress_callback=_on_progress_cancel,
            on_segment_committed=lambda seg: committed_indices.append(seg["index"]),
            controller=ctrl,
            callback_interval=0.0,
            sr_module=_FakeSrSimple(),
        )
    assert res_cancel["cancelled"] is True
    manifest_v206 = json.loads((work_v206 / "manifest.json").read_text(encoding="utf-8"))
    committed_total = sum(int(s["actual_frames"]) for s in manifest_v206["segments"])
    assert res_cancel["frames"] == committed_total
    assert committed_total <= 2


def test_video_pipeline_v3_unit_guards_and_controls(tmp_path: Path) -> None:
    import io
    import threading
    from fractions import Fraction

    from sr_gui.infra import video_pipeline as vp

    # V3-01: fps_mode detection caches -fps_mode passthrough vs legacy -vsync 0
    fake_bin_new = tmp_path / "ffmpeg_new.exe"
    fake_bin_old = tmp_path / "ffmpeg_old.exe"
    fake_bin_bad = tmp_path / "ffmpeg_bad.exe"
    for p in (fake_bin_new, fake_bin_old, fake_bin_bad):
        p.write_bytes(b"")

    def _fake_help(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        exe = cmd[0]
        if "ffmpeg_new" in exe:
            out = b"  -fps_mode[:stream_spec]  set framerate mode\n"
        elif "ffmpeg_old" in exe:
            out = b"  -vsync parameter  video sync method\n"
        else:
            out = b"  -some_other_flag\n"
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=out, stderr=b"")

    with patch("sr_gui.infra.video_pipeline.subprocess.run", side_effect=_fake_help):
        assert vp._resolve_passthrough_fps_args(str(fake_bin_new)) == ("-fps_mode", "passthrough")
        assert vp._resolve_passthrough_fps_args(str(fake_bin_old)) == ("-vsync", "0")
        with pytest.raises(RuntimeError, match="neither '-fps_mode' nor '-vsync'"):
            vp._resolve_passthrough_fps_args(str(fake_bin_bad))

    # V3-04: stream selection skips attached_pic and prefers default video track
    streams = [
        {
            "index": 0,
            "codec_type": "video",
            "width": 500,
            "height": 500,
            "disposition": {"attached_pic": 1, "default": 0},
        },
        {
            "index": 1,
            "codec_type": "video",
            "width": 64,
            "height": 48,
            "disposition": {"attached_pic": 0, "default": 0},
        },
        {
            "index": 2,
            "codec_type": "video",
            "width": 128,
            "height": 96,
            "disposition": {"attached_pic": 0, "default": 1},
        },
    ]
    picked = vp._select_primary_video_stream(streams)
    assert picked is not None and picked["index"] == 2

    # V3-04 + V3-05: decoder command uses explicit -map 0:<idx> and normalized timeline setpts
    dec_cmd = vp._build_decoder_cmd(
        "ffmpeg",
        "in.mp4",
        {
            "width": 128,
            "height": 96,
            "isHdr": False,
            "colorSpace": "bt709",
            "colorRange": "tv",
            "pixFmt": "yuv420p",
            "videoStreamIndex": 2,
        },  # type: ignore[arg-type]
        "rgb24",
        "auto",
        fps_frac=Fraction(30, 1),
        start_time_frac=Fraction(1, 4),
        format_start_time_frac=Fraction(1, 4),
        resume_frame=600,
        fps_mode_args=("-fps_mode", "passthrough"),
    )
    assert dec_cmd[dec_cmd.index("-map") + 1] == "0:2"
    assert "-fps_mode" in dec_cmd and "-vsync" not in dec_cmd
    vf_str = dec_cmd[dec_cmd.index("-vf") + 1]
    assert "setpts=PTS-((1/4)/TB)" in vf_str
    assert "fps=30/1:start_time=298/15" in vf_str

    # V3-10: memory-budgeted queue size clamps 8K RGB48 (~190 MiB) to 1 while 1080p stays 2
    assert vp._compute_pipeline_queue_size(1920 * 1080 * 3) == 2
    assert vp._compute_pipeline_queue_size(7680 * 4320 * 3 * 2) == 1

    # V3-03 + V3-11: _ManifestStore rejects path traversal, size mismatch, gaps, overlaps, bad final
    work_bad = tmp_path / "work_bad"
    work_bad.mkdir()
    seg0 = work_bad / "seg_0000.mkv"
    seg0.write_bytes(b"0123456789")
    base_manifest = {
        "manifest_version": 1,
        "source_fingerprint": {"size": 100},
        "params_hash": "abc",
        "start_time": "0/1",
        "fps_num": 30,
        "fps_den": 1,
        "segment_frames_k": 60,
    }

    def _load_manifest(segs: list[dict[str, Any]]) -> vp._ManifestStore:
        (work_bad / "manifest.json").write_text(
            json.dumps({**base_manifest, "segments": segs}), encoding="utf-8"
        )
        return vp._ManifestStore(
            work_bad,
            source_fingerprint={"size": 100},
            params_hash="abc",
            fps_frac=Fraction(30, 1),
            start_time_frac=Fraction(0, 1),
            seg_frames_k=60,
            resume=True,
        )

    # Path traversal rejected
    with pytest.raises(vp.ManifestMismatchError, match="Unsafe"):
        _load_manifest(
            [
                {
                    "index": 0,
                    "start_frame": 0,
                    "actual_frames": 10,
                    "file": "../escape.mkv",
                    "bytes": 10,
                    "is_final": False,
                    "status": "done",
                }
            ]
        )
    # Truncated segment size rejected
    with pytest.raises(vp.ManifestMismatchError, match="Corrupted"):
        _load_manifest(
            [
                {
                    "index": 0,
                    "start_frame": 0,
                    "actual_frames": 10,
                    "file": "seg_0000.mkv",
                    "bytes": 20,
                    "is_final": False,
                    "status": "done",
                }
            ]
        )
    # Non-contiguous index rejected
    seg2 = work_bad / "seg_0002.mkv"
    seg2.write_bytes(b"0123456789")
    with pytest.raises(vp.ManifestMismatchError, match="Non-contiguous segment index"):
        _load_manifest(
            [
                {
                    "index": 0,
                    "start_frame": 0,
                    "actual_frames": 10,
                    "file": "seg_0000.mkv",
                    "bytes": 10,
                    "is_final": False,
                    "status": "done",
                },
                {
                    "index": 2,
                    "start_frame": 10,
                    "actual_frames": 10,
                    "file": "seg_0002.mkv",
                    "bytes": 10,
                    "is_final": False,
                    "status": "done",
                },
            ]
        )
    # Overlapping start_frame rejected
    seg1 = work_bad / "seg_0001.mkv"
    seg1.write_bytes(b"0123456789")
    with pytest.raises(vp.ManifestMismatchError, match="Non-contiguous start_frame"):
        _load_manifest(
            [
                {
                    "index": 0,
                    "start_frame": 0,
                    "actual_frames": 10,
                    "file": "seg_0000.mkv",
                    "bytes": 10,
                    "is_final": False,
                    "status": "done",
                },
                {
                    "index": 1,
                    "start_frame": 5,
                    "actual_frames": 10,
                    "file": "seg_0001.mkv",
                    "bytes": 10,
                    "is_final": False,
                    "status": "done",
                },
            ]
        )
    # Non-terminal is_final=True rejected
    with pytest.raises(vp.ManifestMismatchError, match="Non-terminal"):
        _load_manifest(
            [
                {
                    "index": 0,
                    "start_frame": 0,
                    "actual_frames": 10,
                    "file": "seg_0000.mkv",
                    "bytes": 10,
                    "is_final": True,
                    "status": "done",
                },
                {
                    "index": 1,
                    "start_frame": 10,
                    "actual_frames": 10,
                    "file": "seg_0001.mkv",
                    "bytes": 10,
                    "is_final": True,
                    "status": "done",
                },
            ]
        )

    # V3-08: writer.finish(should_abort=...) aborts promptly when blocked
    unblock = threading.Event()
    abort_evt = threading.Event()

    class _BlockedSinkV3:
        def write(self, _data: Any) -> int:
            unblock.wait(timeout=2.0)
            return 0

        def close(self) -> None:
            unblock.set()

    bw = vp._AsyncSegmentWriter(_BlockedSinkV3())
    bw.enqueue(b"aaaa")
    threading.Timer(0.05, abort_evt.set).start()
    with pytest.raises(vp._PipelineAbortError):
        bw.finish(timeout=5.0, should_abort=abort_evt.is_set)

    # V3-07: pause during concatenating callback & cancel during _verify_muxed_output
    work_mux = tmp_path / "work_mux"
    work_mux.mkdir()
    src = tmp_path / "src.mp4"
    src.write_bytes(b"src")
    out_target = tmp_path / "final.mkv"
    out_target.write_bytes(b"original-target")
    store = vp._ManifestStore(
        work_mux,
        source_fingerprint=vp._compute_source_fingerprint(src),
        params_hash="h",
        fps_frac=Fraction(30, 1),
        start_time_frac=Fraction(0, 1),
        seg_frames_k=60,
        resume=False,
    )
    seg_ok = work_mux / "seg_0000.mkv"
    seg_ok.write_bytes(b"segment-bytes")
    store.commit_segment(
        {
            "index": 0,
            "start_frame": 0,
            "actual_frames": 30,
            "file": "seg_0000.mkv",
            "bytes": seg_ok.stat().st_size,
            "is_final": True,
            "status": "done",
        }
    )
    mux_info: Any = {
        "hasAudio": False,
        "hasSubtitles": False,
        "subtitleStreams": [],
        "rotation": 0,
    }

    # Case A: pause requested inside concatenating status callback
    ctrl_pause = vp.VideoTaskController()

    def _emit_pause(stage: str, _paused: bool) -> bool:
        if stage == "concatenating":
            ctrl_pause.request_graceful_stop()
        return True

    c_flag, p_flag = vp._run_final_mux(
        ffmpeg_str="ffmpeg",
        probe_bin="ffprobe",
        input_str=str(src),
        output_p=out_target,
        manifest_store=store,
        info=mux_info,
        encode=vp.VideoEncodeConfig(),
        out_vcodec="libx264",
        mp4_timescale=None,
        format_start_time_frac=Fraction(0, 1),
        start_time_frac=Fraction(0, 1),
        controller=ctrl_pause,
        emit_status=_emit_pause,
    )
    assert c_flag is False and p_flag is True
    assert out_target.read_bytes() == b"original-target"
    assert seg_ok.is_file()

    # Case B: cancel requested during _verify_muxed_output() must NOT replace target or clean work
    ctrl_cancel = vp.VideoTaskController()

    class _FakeMuxProc:
        def __init__(self, out_file: Path) -> None:
            self.stderr = io.BytesIO(b"")
            self._out = out_file

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            self._out.write_bytes(b"new-muxed-bytes")
            return 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    def _verify_and_cancel(
        _probe: str,
        _path: str,
        *,
        expected_frames: int = 0,
        should_abort: Any = None,
    ) -> None:
        del should_abort
        assert expected_frames == 30
        ctrl_cancel.cancel()

    # Case B1 (V6-02): default allow_overwrite=False refuses to overwrite existing target
    with pytest.raises(vp.OutputPathExistsError):
        vp._run_final_mux(
            ffmpeg_str="ffmpeg",
            probe_bin="ffprobe",
            input_str=str(src),
            output_p=out_target,
            manifest_store=store,
            info=mux_info,
            encode=vp.VideoEncodeConfig(),
            out_vcodec="libx264",
            mp4_timescale=None,
            format_start_time_frac=Fraction(0, 1),
            start_time_frac=Fraction(0, 1),
            controller=None,
            emit_status=lambda _s, _p: True,
        )
    assert out_target.read_bytes() == b"original-target"
    assert seg_ok.is_file()

    # Case B2: cancel requested during _verify_muxed_output() must NOT replace target or clean work
    with (
        patch(
            "sr_gui.infra.video_pipeline.subprocess.Popen",
            side_effect=lambda cmd, **_kw: _FakeMuxProc(Path(cmd[-1])),
        ),
        patch("sr_gui.infra.video_pipeline._verify_muxed_output", side_effect=_verify_and_cancel),
    ):
        c2, p2 = vp._run_final_mux(
            ffmpeg_str="ffmpeg",
            probe_bin="ffprobe",
            input_str=str(src),
            output_p=out_target,
            manifest_store=store,
            info=mux_info,
            encode=vp.VideoEncodeConfig(),
            out_vcodec="libx264",
            mp4_timescale=None,
            format_start_time_frac=Fraction(0, 1),
            start_time_frac=Fraction(0, 1),
            controller=ctrl_cancel,
            emit_status=lambda _s, _p: True,
            allow_overwrite=True,
        )
    assert c2 is True and p2 is False
    assert out_target.read_bytes() == b"original-target"
    assert seg_ok.is_file()
    assert list(tmp_path.glob("*.sr_mux_*")) == []

    # V4-01 + Section 3: commit_segment enforces continuity; 5-digit segment index 10000 allowed
    assert store._validate_segment_filename("seg_9999.mkv", expected_index=9999).name == (
        "seg_9999.mkv"
    )
    assert store._validate_segment_filename("seg_10000.mkv", expected_index=10000).name == (
        "seg_10000.mkv"
    )
    with pytest.raises(vp.ManifestMismatchError, match="Segment filename mismatch"):
        store._validate_segment_filename("seg_0001.mkv", expected_index=0)
    with pytest.raises(RuntimeError, match="non-contiguous segment index"):
        store.commit_segment(
            {
                "index": 2,
                "start_frame": 30,
                "actual_frames": 30,
                "file": "seg_0002.mkv",
                "bytes": 10,
                "is_final": False,
                "status": "done",
            }
        )

    # V5-04: silent subprocess stalling on stdout must still honor timeout & cancel promptly
    import time

    silent_cmd = [sys.executable, "-c", "import time; time.sleep(2.0)"]
    t0 = time.monotonic()
    _, rc_to, _ = vp._stream_subprocess_lines(silent_cmd, timeout=0.15, on_line=lambda _l: True)
    elapsed_to = time.monotonic() - t0
    assert rc_to is None
    assert elapsed_to < 1.2

    abort_silent = threading.Event()
    threading.Timer(0.1, abort_silent.set).start()
    t1 = time.monotonic()
    with pytest.raises(vp._PipelineAbortError):
        vp._stream_subprocess_lines(
            silent_cmd,
            timeout=5.0,
            should_abort=abort_silent.is_set,
            on_line=lambda _l: True,
        )
    assert (time.monotonic() - t1) < 1.2

    # Half-line stall (writes bytes without newline, then sleeps) must also abort promptly
    half_line_cmd = [
        sys.executable,
        "-c",
        "import sys, time; sys.stdout.write('1.23'); sys.stdout.flush(); time.sleep(2.0)",
    ]
    abort_half = threading.Event()
    threading.Timer(0.1, abort_half.set).start()
    t2 = time.monotonic()
    with pytest.raises(vp._PipelineAbortError):
        vp._stream_subprocess_lines(
            half_line_cmd,
            timeout=5.0,
            should_abort=abort_half.is_set,
            on_line=lambda _l: True,
        )
    assert (time.monotonic() - t2) < 1.2

    # V6-02 / V6-04 unit checks: atomic no-overwrite publish & cancellable chunked sha256
    pub_src = tmp_path / "pub_src.bin"
    pub_dst = tmp_path / "pub_dst.bin"
    pub_src.write_bytes(b"new-payload")
    pub_dst.write_bytes(b"existing-payload")
    with pytest.raises(FileExistsError):
        vp._atomic_publish_no_overwrite(pub_src, pub_dst)
    assert pub_dst.read_bytes() == b"existing-payload"
    assert pub_src.is_file()
    pub_dst.unlink()
    vp._atomic_publish_no_overwrite(pub_src, pub_dst)
    assert pub_dst.read_bytes() == b"new-payload"
    assert not pub_src.exists()

    big_blob = tmp_path / "hash_cancel.bin"
    big_blob.write_bytes(b"A" * 4096)
    calls = {"n": 0}

    def _abort_second_chunk() -> bool:
        calls["n"] += 1
        return calls["n"] >= 2

    with pytest.raises(vp._PipelineAbortError):
        vp._compute_file_sha256(big_blob, should_abort=_abort_second_chunk, chunk_size=1024)

    # V6-02 fallback without hard links: Windows MoveFileExW and POSIX non-overwriting paths
    import errno as _errno

    def _no_hardlink(_src: Any, _dst: Any) -> None:
        raise OSError(_errno.ENOTSUP, "hard links unsupported")

    # 1. Windows MoveFileExW(0) fallback when os.link fails
    if sys.platform == "win32":
        w_src = tmp_path / "win_fallback_src.bin"
        w_dst = tmp_path / "win_fallback_dst.bin"
        w_src.write_bytes(b"new-win")
        w_dst.write_bytes(b"existing-win")
        with patch.object(vp.os, "link", side_effect=_no_hardlink):
            with pytest.raises(FileExistsError):
                vp._atomic_publish_no_overwrite(w_src, w_dst)
            assert w_dst.read_bytes() == b"existing-win"
            assert w_src.is_file()
            w_dst.unlink()
            vp._atomic_publish_no_overwrite(w_src, w_dst)
            assert w_dst.read_bytes() == b"new-win"
            assert not w_src.exists()

    # 2. Non-Windows fallback: never use unsafe os.rename when target appears or unsupported
    p_src = tmp_path / "posix_src.bin"
    p_dst = tmp_path / "posix_dst.bin"
    p_src.write_bytes(b"new-posix")
    p_dst.write_bytes(b"existing-posix")
    with (
        patch.object(vp.os, "name", "posix"),
        patch.object(vp.os, "link", side_effect=_no_hardlink),
        patch.object(
            vp,
            "_posix_atomic_rename_noreplace",
            side_effect=FileExistsError(_errno.EEXIST, "target appeared"),
        ),
    ):
        with pytest.raises(FileExistsError):
            vp._atomic_publish_no_overwrite(p_src, p_dst)
        assert p_dst.read_bytes() == b"existing-posix"

    p_dst.unlink()
    with (
        patch.object(vp.os, "name", "posix"),
        patch.object(vp.os, "link", side_effect=_no_hardlink),
        patch.object(vp, "_posix_atomic_rename_noreplace", return_value=False),
        patch.object(
            vp.os, "rename", side_effect=AssertionError("unsafe os.rename must not be called")
        ),
    ):
        with pytest.raises(vp.AtomicPublishUnsupportedError):
            vp._atomic_publish_no_overwrite(p_src, p_dst)
        assert not p_dst.exists()
        assert p_src.is_file()
