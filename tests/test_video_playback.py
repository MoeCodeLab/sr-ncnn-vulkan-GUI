from __future__ import annotations

import importlib.util
import shutil
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QEvent, QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QDropEvent, QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from sr_gui.core.compare_service import CompareService
from sr_gui.core.config_store import AppSettings, ConfigStore
from sr_gui.core.health_service import EnvironmentHealthService
from sr_gui.core.image_planner import ImagePlanner
from sr_gui.core.image_runner import ImageBatchRunner
from sr_gui.core.model_catalog import ModelCatalogService
from sr_gui.core.scheduler import TaskScheduler
from sr_gui.core.video_playback_controller import VideoPlaybackController, VideoTickResult
from sr_gui.core.video_runner import VideoBatchRunner
from sr_gui.domain.compare import (
    AudioStreamFormat,
    CompareEntryKind,
    CompareMetrics,
    CompareSession,
    CompareSource,
    DecodedFrame,
    PlaybackState,
    SingleVideoEngineKind,
    TimestampedFrame,
    VideoPlaybackSpec,
    VideoTimeline,
    parse_rational_str,
)
from sr_gui.domain.errors import DomainError, FfprobeMissingError
from sr_gui.domain.jobs import (
    FfmpegCapabilities,
    VideoProbeInfo,
    VideoTask,
    VideoTaskParams,
    VideoTaskStatus,
)
from sr_gui.domain.models import HealthStatus
from sr_gui.infra.image_decode_proxy import ImageDecodeProxy
from sr_gui.infra.job_repository import JobRepository
from sr_gui.infra.media_gateway import MediaCodecGateway
from sr_gui.infra.model_smoke_test import CustomModelSmokeTester
from sr_gui.infra.mpv_loader import MPV_MIN_CLIENT_API_VERSION, MpvLibraryInfo, probe_libmpv
from sr_gui.infra.paths import AppPaths
from sr_gui.infra.sr_adapter import SrEngineAdapter
from sr_gui.infra.subprocess_utils import subprocess_kwargs, terminate_process_tree
from sr_gui.infra.video_player_stream import (
    VIDEO_FULLRES_MAX_EDGE,
    VIDEO_PREVIEW_MAX_EDGE,
    FfmpegAudioStream,
    build_audio_decode_cmd,
    build_video_decode_cmd,
    clamp_compare_sync_fps,
    compute_display_dimensions,
    compute_even_target_size,
    resolve_input_color_args,
)
from sr_gui.ui.components.qt_audio_sink import QtAudioSinkAdapter, _PcmPullDevice
from sr_gui.ui.pages.compare_canvas import CompareCanvas
from sr_gui.ui.pages.compare_page import ComparePage
from sr_gui.ui.pages.settings_page import SettingsPage
from sr_gui.ui.pages.video_player_page import VideoPlayerPage
from sr_gui.ui.pages.video_sr_page import VideoSrPage
from sr_gui.version import FFMPEG_DOWNLOAD_URL, LIBMPV_DOWNLOAD_URL


def _make_frame(
    width: int = 8,
    height: int = 6,
    *,
    orig_w: int = 16,
    orig_h: int = 12,
    frame_index: int = 0,
    downsampled: bool = True,
    fill: int = 120,
) -> DecodedFrame:
    return DecodedFrame(
        data=bytes([fill]) * (width * height * 3),
        width=width,
        height=height,
        channels=3,
        orig_width=orig_w,
        orig_height=orig_h,
        format_name="video",
        downsampled=downsampled,
        frame_index=frame_index,
    )


def _make_spec(
    path: str = "sample.mp4",
    *,
    orig_w: int = 3840,
    orig_h: int = 2160,
    fps_str: str = "24000/1001",
    fps: float = 24000 / 1001,
    start_time_str: str = "0/1",
    format_start_time_str: str = "0/1",
    duration_s: float = 10.0,
    total_frames: int = 240,
    has_audio: bool = True,
    is_hdr: bool = False,
    color_space: str = "",
    color_range: str = "",
) -> VideoPlaybackSpec:
    pw, ph, ds = compute_even_target_size(orig_w, orig_h, VIDEO_PREVIEW_MAX_EDGE)
    return VideoPlaybackSpec(
        path=path,
        orig_width=orig_w,
        orig_height=orig_h,
        preview_width=pw,
        preview_height=ph,
        fps=fps,
        fps_str=fps_str,
        start_time_str=start_time_str,
        format_start_time_str=format_start_time_str,
        duration_s=duration_s,
        total_frames=total_frames,
        video_stream_index=0,
        has_audio=has_audio,
        is_hdr=is_hdr,
        color_space=color_space,
        color_range=color_range,
        downsampled=ds,
    )


class _FakeVideoStream:
    """Deterministic in-memory video stream for controller state-machine testing."""

    def __init__(
        self,
        total_frames: int,
        *,
        fps: float = 24.0,
        fullres_delay_s: float = 0.0,
        fail_error: str = "",
    ) -> None:
        self.total_frames = total_frames
        self.fps = fps
        self.fullres_delay_s = fullres_delay_s
        self.fail_error = fail_error
        self.buffer: deque[TimestampedFrame] = deque()
        self.history: deque[TimestampedFrame] = deque(maxlen=6)
        self.eof_flag = False
        self.closed = False
        self.started_at: list[int] = []
        self.fullres_calls: list[int] = []

    def _build(self, idx: int, *, full_res: bool = False) -> TimestampedFrame:
        return TimestampedFrame(
            pts_s=idx / self.fps,
            frame_index=idx,
            frame=_make_frame(frame_index=idx, downsampled=not full_res),
            is_full_res=full_res,
        )

    def start_at_frame(self, frame_index: int) -> TimestampedFrame | None:
        self.started_at.append(frame_index)
        self.buffer.clear()
        if self.fail_error or frame_index >= self.total_frames:
            self.eof_flag = True
            return None
        self.eof_flag = False
        first = self._build(frame_index)
        self.history.append(first)
        for idx in range(frame_index + 1, self.total_frames):
            self.buffer.append(self._build(idx))
        self.eof_flag = True
        return first

    def peek_next(self) -> TimestampedFrame | None:
        return self.buffer[0] if self.buffer else None

    def pop_next(self) -> TimestampedFrame | None:
        if not self.buffer:
            return None
        item = self.buffer.popleft()
        self.history.append(item)
        return item

    def get_history_frame(self, frame_index: int) -> TimestampedFrame | None:
        for item in reversed(self.history):
            if item.frame_index == frame_index:
                return item
        return None

    def extract_fullres_frame(
        self,
        frame_index: int,
        *,
        max_edge: int = VIDEO_FULLRES_MAX_EDGE,
        cancel_check: Callable[[], bool] | None = None,
    ) -> DecodedFrame | None:
        del max_edge
        self.fullres_calls.append(frame_index)
        if self.fullres_delay_s > 0:
            deadline = time.monotonic() + self.fullres_delay_s
            while time.monotonic() < deadline:
                if cancel_check is not None and cancel_check():
                    return None
                time.sleep(0.005)
        if cancel_check is not None and cancel_check():
            return None
        return _make_frame(
            width=16, height=12, frame_index=frame_index, downsampled=False, fill=240
        )

    def is_eof(self) -> bool:
        return self.eof_flag and not self.buffer

    def last_error(self) -> str:
        return self.fail_error

    def close(self) -> None:
        self.closed = True
        self.buffer.clear()
        self.eof_flag = True


class _FakeAudioStream:
    def __init__(self, *, eof: bool = False) -> None:
        self.eof = eof
        self.started_times: list[float] = []
        self.closed = False

    def start_at_time(self, target_s: float) -> None:
        self.started_times.append(target_s)

    def read_pcm(self, max_bytes: int) -> tuple[bytes, int]:
        if self.eof:
            return b"", 0
        return bytes(max_bytes), 0

    def is_eof(self) -> bool:
        return self.eof

    def close(self) -> None:
        self.closed = True


class _FakeAudioSink:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.started = False
        self.suspended = False
        self.played_s = 0.0
        self.volume = 1.0
        self.muted = False

    def is_available(self) -> bool:
        return self.available

    def start(
        self,
        fmt: AudioStreamFormat,
        read_pcm: Callable[[int], tuple[bytes, int]],
    ) -> bool:
        del fmt, read_pcm
        if not self.available:
            return False
        self.started = True
        self.suspended = False
        return True

    def suspend(self) -> None:
        self.suspended = True

    def resume(self) -> None:
        self.suspended = False

    def stop(self) -> None:
        self.started = False
        self.suspended = False

    def set_volume(self, volume: float) -> None:
        self.volume = volume

    def set_muted(self, muted: bool) -> None:
        self.muted = muted

    def media_played_seconds(self) -> float:
        return self.played_s


# ---------------------------------------------------------------------------
# 1. Domain & timeline rational tests
# ---------------------------------------------------------------------------


def test_video_timeline_exact_rational_conversion_and_redaction() -> None:
    assert parse_rational_str("24000/1001") == Fraction(24000, 1001)
    assert parse_rational_str("N/A", Fraction(30, 1)) == Fraction(30, 1)
    assert parse_rational_str("10/0", Fraction(25, 1)) == Fraction(25, 1)

    before = _make_spec("a.mp4", fps_str="24000/1001", total_frames=240, duration_s=10.01)
    tl = VideoTimeline(
        before=before,
        after=None,
        sync_fps_str="24000/1001",
        sync_fps=24000 / 1001,
        duration_s=10.01,
        total_frames=240,
    )
    assert tl.is_single
    assert tl.frame_to_fraction(24) == Fraction(1001, 1000)
    assert tl.seconds_to_frame(1.001) == 24
    assert tl.clamp_frame(-5) == 0
    assert tl.clamp_frame(999) == 239

    metrics = CompareMetrics(model_name="RealESRGAN")
    s_task = CompareSession(
        entry_kind=CompareEntryKind.VIDEO_TASK,
        before=CompareSource(label="in.mp4"),
        after=CompareSource(label="out.mp4"),
        metrics=metrics,
    )
    s_manual = CompareSession(
        entry_kind=CompareEntryKind.VIDEO_MANUAL_PAIR,
        before=CompareSource(label="a.mp4"),
        after=CompareSource(label="b.mp4"),
        metrics=metrics,
    )
    s_single = CompareSession(
        entry_kind=CompareEntryKind.VIDEO_SINGLE,
        before=CompareSource(label="a.mp4"),
        after=CompareSource.empty(),
        metrics=metrics,
        is_single_view=True,
    )
    assert s_task.show_model_and_timings is True
    assert s_manual.show_model_and_timings is False
    assert s_single.show_model_and_timings is False


# ---------------------------------------------------------------------------
# 2. Infra geometry, color, exact rational FFmpeg commands & subprocess safety
# ---------------------------------------------------------------------------


def test_geometry_color_and_exact_ffmpeg_decode_commands() -> None:
    assert compute_display_dimensions(1080, 1920, rotation=90) == (1920, 1080)
    assert compute_display_dimensions(1440, 1080, sar_str="4:3") == (1920, 1080)
    assert compute_even_target_size(3840, 2160, VIDEO_PREVIEW_MAX_EDGE) == (1920, 1080, True)
    assert compute_even_target_size(1920, 1080, VIDEO_PREVIEW_MAX_EDGE) == (1920, 1080, False)

    assert clamp_compare_sync_fps("120000/1001") == ("60000/1001", pytest.approx(60000 / 1001))
    assert clamp_compare_sync_fps("120/1") == ("60/1", 60.0)
    assert clamp_compare_sync_fps("24000/1001") == ("24000/1001", pytest.approx(24000 / 1001))

    # SDR color matrix disambiguation (<720p defaults bt601, >=720p bt709 unless tagged)
    sd_spec = _make_spec(orig_w=640, orig_h=480)
    hd_spec = _make_spec(orig_w=1920, orig_h=1080)
    assert resolve_input_color_args(sd_spec) == ("bt601", "tv")
    assert resolve_input_color_args(hd_spec) == ("bt709", "tv")

    # Non-zero start_time & format_start_time: exact same timeline filter for live & still
    spec = _make_spec(
        "src.mkv",
        orig_w=3840,
        orig_h=2160,
        start_time_str="1/12",
        format_start_time_str="10/1",
        is_hdr=True,
    )
    live_cmd = build_video_decode_cmd(
        "ffmpeg",
        spec,
        sync_fps_str="24000/1001",
        frame_index=120,
        target_w=1920,
        target_h=1080,
        has_zscale=True,
        single_frame=False,
    )
    still_cmd = build_video_decode_cmd(
        "ffmpeg",
        spec,
        sync_fps_str="24000/1001",
        frame_index=120,
        target_w=3840,
        target_h=2160,
        has_zscale=True,
        single_frame=True,
    )
    assert "-copyts" in live_cmd
    assert "-map" in live_cmd and "0:0" in live_cmd
    assert "-frames:v" not in live_cmd
    assert "-frames:v" in still_cmd and "1" in still_cmd
    # Near zero (frame 0) omits -ss to prevent AVI/MKV zero-seek empty output
    zero_cmd = build_video_decode_cmd(
        "ffmpeg",
        spec,
        sync_fps_str="24/1",
        frame_index=0,
        target_w=1920,
        target_h=1080,
        has_zscale=False,
    )
    assert "-ss" not in zero_cmd
    vf_live = live_cmd[live_cmd.index("-vf") + 1]
    vf_still = still_cmd[still_cmd.index("-vf") + 1]
    assert "setpts=PTS-((1/12)/TB)" in vf_live
    assert "fps=24000/1001:start_time=1001/200" in vf_live
    assert "fps=24000/1001:start_time=1001/200" in vf_still
    assert "tonemap=tonemap=hable" in vf_live
    assert "scale=1920:1080" in vf_live
    assert "scale=3840:2160" in vf_still

    aud_cmd = build_audio_decode_cmd("ffmpeg", "src.mkv", target_s=12.5, fmt=AudioStreamFormat())
    assert "-ss" in aud_cmd and "-f" in aud_cmd and "s16le" in aud_cmd


def test_audio_stream_underrun_silence_accounting_and_pull_device() -> None:
    stream = FfmpegAudioStream("ffmpeg", "dummy.mp4")
    # Simulate active decoder with empty buffer (temporary underrun)
    stream._eof = False
    pcm, silence = stream.read_pcm(8192)
    assert len(pcm) == silence and silence > 0
    assert pcm == bytes(silence)

    # Simulate real PCM available
    stream._buf.extend(b"\x01\x02" * 512)
    pcm2, silence2 = stream.read_pcm(512)
    assert len(pcm2) == 512
    assert silence2 == 0

    # Verify _PcmPullDevice tracks silence separately from real bytes
    pull = _PcmPullDevice(lambda n: (bytes(n), n // 2))
    pull.open(pull.OpenModeFlag.ReadOnly)
    got = pull.readData(1024)
    assert len(got) == 1024
    assert pull.silence_bytes() == 512
    assert pull.real_bytes() == 512
    pull.mark_stopped()
    assert pull.readData(1024) == b""
    pull.close()


def test_subprocess_utils_and_mpv_probe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kw = subprocess_kwargs(cancellable=True)
    assert isinstance(kw, dict)
    # Terminate None safely no-ops
    terminate_process_tree(None, kill=True)

    # Missing explicit path returns clear error
    missing = probe_libmpv(str(tmp_path / "does_not_exist.dll"))
    assert not missing.available
    assert "not found" in missing.error.lower()

    # Incompatible API v1 rejected; API v2 accepted
    fake_dll = tmp_path / "libmpv-2.dll"
    fake_dll.write_bytes(b"stub")

    class _FakeLib:
        def __init__(self, ver: int) -> None:
            self._ver = ver

        def __getattr__(self, _name: str) -> Any:
            return type(
                "_Fn", (), {"argtypes": [], "restype": None, "__call__": lambda _s, *a: self._ver}
            )()

    monkeypatch.setattr("sr_gui.infra.mpv_loader._load_cdll", lambda _p: _FakeLib(0x00010000))
    bad_ver = probe_libmpv(str(fake_dll))
    assert not bad_ver.available
    assert "incompatible" in bad_ver.error.lower()

    monkeypatch.setattr(
        "sr_gui.infra.mpv_loader._load_cdll",
        lambda _p: _FakeLib(MPV_MIN_CLIENT_API_VERSION),
    )
    ok = probe_libmpv(str(fake_dll))
    assert ok.available
    assert ok.api_version == MPV_MIN_CLIENT_API_VERSION


# ---------------------------------------------------------------------------
# 3. Core VideoPlaybackController state machine tests
# ---------------------------------------------------------------------------


def test_playback_controller_audio_master_handoff_asymmetric_eof_and_step_prev() -> None:
    # Before has 12 frames, After has 8 frames -> should clamp/end cleanly at shorter stream
    b_stream = _FakeVideoStream(12, fps=24.0)
    a_stream = _FakeVideoStream(8, fps=24.0)
    audio = _FakeAudioStream(eof=False)
    sink = _FakeAudioSink(available=True)
    now = [100.0]

    b0 = b_stream.start_at_frame(0)
    a0 = a_stream.start_at_frame(0)
    tl = VideoTimeline(
        before=_make_spec("b.mp4", total_frames=12, duration_s=0.5),
        after=_make_spec("a.mp4", total_frames=8, duration_s=8 / 24.0),
        sync_fps_str="24/1",
        sync_fps=24.0,
        duration_s=8 / 24.0,
        total_frames=8,
        duration_mismatch=True,
        audio_side="after",
    )
    ctrl = VideoPlaybackController(
        tl,
        b_stream,
        after_stream=a_stream,
        audio_stream=audio,
        audio_sink=sink,
        clock_fn=lambda: now[0],
        initial_before=b0,
        initial_after=a0,
    )
    try:
        assert ctrl.play() == PlaybackState.PLAYING
        assert sink.started

        # Audio clock ahead by 0.0 -> frame 1 (0.0416s) is still ahead -> None
        assert ctrl.tick() is None

        # Advance audio clock to 0.25s -> behind by >80ms, drops frames up to cap
        sink.played_s = 0.25
        res = ctrl.tick()
        assert res is not None and res.before_frame is not None and res.after_frame is not None
        assert res.frame_index >= 4

        # Audio hits EOF early -> seamless handoff to monotonic clock
        audio.eof = True
        for _ in range(30):
            step = ctrl.tick()
            if step is not None and step.state == PlaybackState.ENDED:
                break
            now[0] += 0.05
        assert ctrl.state == PlaybackState.ENDED
        assert not sink.started

        # Seek sync to frame 6 and step_prev hitting warm history or reverse window
        seek_res = ctrl.seek_sync(6)
        assert seek_res is not None and seek_res.frame_index == 6
        nxt = ctrl.step_next()
        assert nxt is not None and nxt.frame_index == 7

        # Immediate cache hit in history ring for frame 6
        prev_hit = ctrl.request_step_prev()
        assert prev_hit is not None and prev_hit.frame_index == 6

        # Clear history to force reverse-window async pre-decode miss path
        b_stream.history.clear()
        a_stream.history.clear()
        done = threading.Event()
        captured: list[VideoTickResult] = []
        assert (
            ctrl.request_step_prev(on_complete=lambda r: (captured.append(r), done.set())) is None
        )
        assert done.wait(timeout=3.0)
        assert captured and captured[0].frame_index == 5
        assert ctrl.apply_seek_result(captured[0]) is True
    finally:
        ctrl.close()
        assert b_stream.closed and a_stream.closed and audio.closed


def test_playback_controller_buffering_and_fullres_cancel_on_resume() -> None:
    b_stream = _FakeVideoStream(5, fps=24.0, fullres_delay_s=0.12)
    a_stream = _FakeVideoStream(5, fps=24.0, fullres_delay_s=0.12)
    sink = _FakeAudioSink(available=True)
    audio = _FakeAudioStream(eof=False)
    b0 = b_stream.start_at_frame(0)
    a0 = a_stream.start_at_frame(0)
    # Simulate temporary underrun (buffer empty, not EOF)
    a_stream.buffer.clear()
    a_stream.eof_flag = False

    tl = VideoTimeline(
        before=_make_spec("b.mp4", total_frames=5),
        after=_make_spec("a.mp4", total_frames=5),
        sync_fps_str="24/1",
        sync_fps=24.0,
        duration_s=5 / 24.0,
        total_frames=5,
        audio_side="after",
    )
    ctrl = VideoPlaybackController(
        tl,
        b_stream,
        after_stream=a_stream,
        audio_stream=audio,
        audio_sink=sink,
        initial_before=b0,
        initial_after=a0,
    )
    try:
        ctrl.play()
        buf_res = ctrl.tick()
        assert buf_res is not None and buf_res.state == PlaybackState.BUFFERING
        assert sink.suspended is True

        # Pause and request fullres upgrade, then immediately play to cancel it
        ctrl.pause()
        upgrades: list[VideoTickResult] = []
        rev = ctrl.request_fullres_upgrade(on_ready=upgrades.append)
        assert rev > 0
        ctrl.play()
        time.sleep(0.18)
        assert not upgrades
        assert ctrl.is_upgrade_current(rev) is False
    finally:
        ctrl.close()


# ---------------------------------------------------------------------------
# 4. ConfigStore, HealthService & CompareService integration
# ---------------------------------------------------------------------------


def test_settings_health_and_compare_service_libmpv_without_ffprobe(tmp_path: Path) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "work",
        resources_dir=tmp_path / "res",
    )
    paths.ensure_dirs()
    cfg = ConfigStore(paths)
    cfg.update_settings(libmpv_path="/custom/libmpv.so.2")
    assert cfg.get_settings().libmpv_path == "/custom/libmpv.so.2"
    reloaded = AppSettings.from_dict(cfg.get_settings().to_dict())
    assert reloaded.libmpv_path == "/custom/libmpv.so.2"

    repo = JobRepository(paths.db_file)
    adapter = SrEngineAdapter()
    catalog = ModelCatalogService(cfg, adapter, repo, CustomModelSmokeTester())

    class _NoFfmpegGateway:
        def probe_ffmpeg_capabilities(self, _p: Any = None) -> FfmpegCapabilities:
            return FfmpegCapabilities(available=False, error="missing")

    health = EnvironmentHealthService(
        cfg,
        catalog,
        _NoFfmpegGateway(),  # type: ignore[arg-type]
        adapter,
        mpv_locator=lambda p: MpvLibraryInfo(available=False, configured_path=p, error="bad path"),
    )
    report = health.check()
    assert report.libmpv is not None
    assert report.libmpv.status == HealthStatus.WARN
    assert report.libmpv.code == "libmpv_invalid"

    # CompareService opens single video via libmpv even when ffprobe/ffmpeg is missing
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"fake")
    cmp_svc = CompareService(
        ImageDecodeProxy(),
        adapter,
        catalog,
        cfg,
        media_gateway=_NoFfmpegGateway(),  # type: ignore[arg-type]
        mpv_locator=lambda _p: MpvLibraryInfo(
            available=True, library_path="/opt/libmpv.so.2", api_version=MPV_MIN_CLIENT_API_VERSION
        ),
    )
    pair = cmp_svc.open_single_video(vid)
    assert pair.session.is_single_view is True
    assert pair.session.single_engine == SingleVideoEngineKind.LIBMPV
    assert pair.libmpv_library_path == "/opt/libmpv.so.2"
    cmp_svc.close_active()
    health.shutdown()
    repo.close()


# ---------------------------------------------------------------------------
# 5. Headless UI tests (CompareCanvas, ComparePage, VideoSrPage, SettingsPage)
# ---------------------------------------------------------------------------


def test_compare_canvas_single_view_and_aspect_lock(qtbot: Any) -> None:
    canvas = CompareCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(800, 600)

    spec = _make_spec("single.mp4", orig_w=3840, orig_h=1606, is_hdr=True)
    tl = VideoTimeline(before=spec, after=None, sync_fps_str="24/1", sync_fps=24.0, total_frames=10)
    session = CompareSession(
        entry_kind=CompareEntryKind.VIDEO_SINGLE,
        before=CompareSource(label="single.mp4", width=3840, height=1606),
        after=CompareSource.empty(),
        video_timeline=tl,
        is_single_view=True,
        before_downsampled=True,
        hdr_tonemap_missing=True,
    )
    f_1080 = _make_frame(width=1920, height=804, orig_w=3840, orig_h=1606, downsampled=True)
    canvas.set_session(session, f_1080, None)
    assert canvas.is_single_view is True

    # Key_T and toggle_before_after must be no-op in single view
    ratio_before = canvas.split_ratio
    canvas.toggle_before_after()
    assert canvas.split_ratio == ratio_before
    canvas.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
    )
    assert canvas.split_ratio == ratio_before

    # Aspect ratio stays locked pixel-for-pixel when upgrading from 1080p to 4K paused still
    rect_1080 = canvas.normalized_image_rect()
    f_4k = _make_frame(width=3840, height=1606, orig_w=3840, orig_h=1606, downsampled=False)
    canvas.update_frames(f_4k, None, is_full_res=True)
    rect_4k = canvas.normalized_image_rect()
    assert rect_1080 == rect_4k

    hud = canvas.hud_lines()
    assert any("Video: 3840x1606" in line for line in hud)
    assert not any(line.startswith("After:") for line in hud)
    assert any("原分辨率静帧" in line for line in hud)
    assert any("zscale" in line for line in hud)


def test_compare_page_rtl_transport_and_mixed_drop_rejection(
    qtbot: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "work",
        resources_dir=tmp_path / "res",
    )
    paths.ensure_dirs()
    cfg = ConfigStore(paths)
    repo = JobRepository(paths.db_file)
    adapter = SrEngineAdapter()
    catalog = ModelCatalogService(cfg, adapter, repo, CustomModelSmokeTester())
    cmp_svc = CompareService(ImageDecodeProxy(), adapter, catalog, cfg)

    img_page = ComparePage(cmp_svc, catalog)
    qtbot.addWidget(img_page)
    img_page.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    assert img_page.transport_buttons.layoutDirection() == Qt.LayoutDirection.LeftToRight
    img_page.retranslate_ui()
    img_page.shutdown()

    page = VideoPlayerPage(cmp_svc)
    qtbot.addWidget(page)
    page.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    # Transport seek bar and transport buttons remain strictly LeftToRight
    assert page.transport_row.layoutDirection() == Qt.LayoutDirection.LeftToRight
    assert page.transport_buttons.layoutDirection() == Qt.LayoutDirection.LeftToRight

    # Retranslate must not crash and updates text cleanly
    page.retranslate_ui()

    # Mixed image + video drop shows warning and does not start playback
    img_f = tmp_path / "a.png"
    vid_f = tmp_path / "b.mp4"
    img_f.write_bytes(b"img")
    vid_f.write_bytes(b"vid")
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _p, title, text: warnings.append(f"{title}:{text}")
    )
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(img_f)), QUrl.fromLocalFile(str(vid_f))])
    drop = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    page.dropEvent(drop)
    assert warnings
    assert page.active_backend == "none"

    page.shutdown()
    repo.close()


def test_qt_audio_sink_graceful_import_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sr_gui.ui.components.qt_audio_sink._import_qt_multimedia", lambda: None)
    sink = QtAudioSinkAdapter()
    assert sink.is_available() is False
    assert sink.start(AudioStreamFormat(), lambda _n: (b"", 0)) is False
    assert sink.media_played_seconds() == 0.0


def _load_build_package_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_package.py"
    spec = importlib.util.spec_from_file_location("build_package", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_package_strips_and_rejects_qt_ffmpeg_multimedia_binaries(tmp_path: Path) -> None:
    build_package = _load_build_package_module()
    dist_dir = tmp_path / "dist"
    bundle = dist_dir / build_package.APP_BUNDLE_NAME
    (bundle / "PySide6" / "plugins" / "multimedia").mkdir(parents=True)
    plugin = bundle / "PySide6" / "plugins" / "multimedia" / "ffmpegmediaplugin.dll"
    avcodec = bundle / "PySide6" / "avcodec-61.dll"
    keep_dll = bundle / "PySide6" / "Qt6Multimedia.dll"
    plugin.write_bytes(b"x")
    avcodec.write_bytes(b"x")
    keep_dll.write_bytes(b"x")

    assert build_package._is_forbidden_qt_ffmpeg_binary(plugin) is True
    assert build_package._is_forbidden_qt_ffmpeg_binary(avcodec) is True
    assert build_package._is_forbidden_qt_ffmpeg_binary(keep_dll) is False

    removed = build_package.strip_redundant_multimedia_binaries(dist_dir)
    assert len(removed) == 2
    assert not plugin.exists()
    assert not avcodec.exists()
    assert keep_dll.exists()


def test_playback_controller_async_seek_coalescing() -> None:
    b_stream = _FakeVideoStream(40, fps=24.0)
    a_stream = _FakeVideoStream(40, fps=24.0)
    b0 = b_stream.start_at_frame(0)
    a0 = a_stream.start_at_frame(0)
    tl = VideoTimeline(
        before=_make_spec("b.mp4", total_frames=40),
        after=_make_spec("a.mp4", total_frames=40),
        sync_fps_str="24/1",
        sync_fps=24.0,
        duration_s=40 / 24.0,
        total_frames=40,
    )
    ctrl = VideoPlaybackController(
        tl, b_stream, after_stream=a_stream, initial_before=b0, initial_after=a0
    )
    try:
        done = threading.Event()
        results: list[VideoTickResult] = []
        r1 = ctrl.request_seek(10, on_complete=lambda r: results.append(r))
        r2 = ctrl.request_seek(25, on_complete=lambda r: (results.append(r), done.set()))
        assert r2 > r1
        assert done.wait(timeout=3.0)
        assert results[-1].frame_index == 25
        # Stale revision rejected
        stale = VideoTickResult(
            state=PlaybackState.PAUSED,
            pts_s=0.0,
            frame_index=10,
            before_frame=_make_frame(frame_index=10),
            revision=r1,
        )
        assert ctrl.apply_seek_result(stale) is False
        assert ctrl.apply_seek_result(results[-1]) is True
        assert ctrl.current_frame_index == 25
    finally:
        ctrl.close()


def test_video_sr_page_double_click_gate_and_settings_libmpv(
    qtbot: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "work",
        resources_dir=tmp_path / "res",
    )
    paths.ensure_dirs()
    cfg = ConfigStore(paths)
    repo = JobRepository(paths.db_file)
    adapter = SrEngineAdapter()
    catalog = ModelCatalogService(cfg, adapter, repo, CustomModelSmokeTester())
    gateway = MediaCodecGateway()
    health = EnvironmentHealthService(
        cfg,
        catalog,
        gateway,
        adapter,
        mpv_locator=lambda _p: MpvLibraryInfo(available=True, library_path="/opt/libmpv.so.2"),
    )
    img_runner = ImageBatchRunner(repo, adapter, ImagePlanner())
    vid_runner = VideoBatchRunner(repo, adapter, gateway, cfg)
    scheduler = TaskScheduler(repo, adapter, catalog, health, cfg, img_runner, vid_runner)

    src_vid = tmp_path / "in.mp4"
    dst_vid = tmp_path / "out.mp4"
    src_vid.write_bytes(b"src")
    dst_vid.write_bytes(b"dst")
    task = VideoTask(
        id="vt-1",
        name="in.mp4",
        src_path=str(src_vid),
        dst_path=str(dst_vid),
        work_dir=str(tmp_path / "work" / "vt-1"),
        model_key="builtin:MODEL_REALESRGAN_X4PLUS",
        tta=True,
        params=VideoTaskParams(),
        status=VideoTaskStatus.COMPLETED,
    )
    repo.create_video_task(task)

    vpage = VideoSrPage(repo, catalog, health, scheduler, vid_runner)
    qtbot.addWidget(vpage)
    emitted: list[tuple[VideoTask, str]] = []
    vpage.compare_video_task_requested.connect(lambda t, m: emitted.append((t, m)))
    vpage.task_table.selectRow(0)
    vpage._on_task_double_clicked()
    assert len(emitted) == 1
    assert emitted[0][0].id == "vt-1"
    assert "(TTA)" in emitted[0][1]

    # When dst_path is missing, double-click must not emit
    dst_vid.unlink()
    vpage._on_task_double_clicked()
    assert len(emitted) == 1

    # Selecting a failed video task shows multi-line error detail and supports copy
    long_err = (
        "FFmpeg segment encoder pipe closed unexpectedly: "
        "Unrecognized option 'x264-params'. | Error splitting the argument list: Option not found"
    )
    failed_task = VideoTask(
        id="vt-err",
        name="broken.mp4",
        src_path=str(src_vid),
        dst_path=str(tmp_path / "broken_out.mp4"),
        work_dir=str(tmp_path / "work" / "vt-err"),
        model_key="builtin:MODEL_REALESRGAN_X4PLUS",
        tta=False,
        params=VideoTaskParams(),
        status=VideoTaskStatus.FAILED,
        error_msg=long_err,
    )
    repo.create_video_task(failed_task)
    vpage.reload_tasks()
    assert vpage.error_detail_card.isHidden()

    err_row = next(
        row
        for row in range(vpage.task_model.rowCount())
        if vpage.task_model.task_at(row) is not None
        and vpage.task_model.task_at(row).id == "vt-err"
    )
    err_idx = vpage.task_model.index(err_row, 6)
    assert vpage.task_model.data(err_idx, Qt.ItemDataRole.ToolTipRole) == long_err

    vpage.task_table.selectRow(err_row)
    assert not vpage.error_detail_card.isHidden()
    assert vpage.error_detail_edit.toPlainText() == long_err
    vpage.copy_error_btn.click()
    clipboard = QApplication.clipboard()
    assert clipboard is not None
    assert clipboard.text() == long_err

    # Selecting a task without error hides the detail card
    ok_row = 0 if err_row != 0 else 1
    vpage.task_table.selectRow(ok_row)
    assert vpage.error_detail_card.isHidden()

    # Video params omit TTA and global-only Real-CUGAN syncgap
    assert not hasattr(vpage.params_widget, "tta_check")
    assert not hasattr(vpage.params_widget, "syncgap_spin")
    assert vpage.params_widget.tta_enabled() is False

    # Settings page renders FFmpeg + optional libmpv health summary and download links
    spage = SettingsPage(cfg, scheduler, vid_runner, health_service=health)
    qtbot.addWidget(spage)
    report = health.check()
    spage.apply_health_report(report)
    assert not spage.ffmpeg_status_label.isHidden()
    assert not spage.libmpv_status_label.isHidden()
    assert spage.libmpv_status_label.property("status") == "ok"

    opened_urls: list[str] = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: opened_urls.append(url.toString()) or True,
    )
    assert spage.ffmpeg_download_btn.toolTip() == FFMPEG_DOWNLOAD_URL
    assert spage.libmpv_download_btn.toolTip() == LIBMPV_DOWNLOAD_URL
    spage.ffmpeg_download_btn.click()
    spage.libmpv_download_btn.click()
    assert opened_urls == [FFMPEG_DOWNLOAD_URL, LIBMPV_DOWNLOAD_URL]

    scheduler.shutdown()
    health.shutdown()
    repo.close()


def test_compare_service_video_pair_and_single_ffmpeg_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "work",
        resources_dir=tmp_path / "res",
    )
    paths.ensure_dirs()
    cfg = ConfigStore(paths)
    repo = JobRepository(paths.db_file)
    adapter = SrEngineAdapter()
    catalog = ModelCatalogService(cfg, adapter, repo, CustomModelSmokeTester())

    src_vid = tmp_path / "before.mp4"
    dst_vid = tmp_path / "after.mp4"
    src_vid.write_bytes(b"src")
    dst_vid.write_bytes(b"dst")

    class _StubGateway:
        def __init__(self, *, has_ffprobe: bool = True, has_zscale: bool = False) -> None:
            self._has_ffprobe = has_ffprobe
            self._has_zscale = has_zscale

        def probe_ffmpeg_capabilities(self, _p: Any = None) -> FfmpegCapabilities:
            return FfmpegCapabilities(
                available=True,
                ffmpeg_path="ffmpeg",
                ffprobe_path="ffprobe" if self._has_ffprobe else "",
                has_zscale=self._has_zscale,
            )

        def probe_video_fast(
            self,
            _ffmpeg: Any,
            input_path: Any,
            *,
            ffprobe_path: Any = None,
            timeout_s: float = 5.0,
        ) -> VideoProbeInfo:
            del ffprobe_path, timeout_s
            is_after = Path(input_path).name == "after.mp4"
            return VideoProbeInfo(
                width=3840 if is_after else 1920,
                height=2160 if is_after else 1080,
                fps=24.0,
                fps_str="24/1",
                r_fps_str="24/1",
                start_time_str="0/1",
                duration=2.0 if is_after else 3.0,
                total_frames=48 if is_after else 72,
                pix_fmt="yuv420p10le" if is_after else "yuv420p",
                bit_depth=10 if is_after else 8,
                has_audio=True,
                is_hdr=is_after,
            )

    monkeypatch.setattr(
        "sr_gui.core.compare_service.FfmpegVideoStream",
        lambda *_a, **_kw: _FakeVideoStream(10, fps=24.0),
    )
    monkeypatch.setattr(
        "sr_gui.core.compare_service.FfmpegAudioStream",
        lambda *_a, **_kw: _FakeAudioStream(eof=False),
    )

    # Error checks: missing gateway & missing ffprobe & missing files
    no_gw_svc = CompareService(ImageDecodeProxy(), adapter, catalog, cfg)
    with pytest.raises(DomainError):
        no_gw_svc.open_single_video(tmp_path / "nope.mp4")
    with pytest.raises(DomainError):
        no_gw_svc.open_video_pair(src_vid, dst_vid)

    no_probe_svc = CompareService(
        ImageDecodeProxy(),
        adapter,
        catalog,
        cfg,
        media_gateway=_StubGateway(has_ffprobe=False),  # type: ignore[arg-type]
        mpv_locator=lambda _p: MpvLibraryInfo(available=False),
    )
    with pytest.raises(FfprobeMissingError):
        no_probe_svc.open_video_pair(src_vid, dst_vid)

    # Paired video task & manual video pair
    svc = CompareService(
        ImageDecodeProxy(),
        adapter,
        catalog,
        cfg,
        media_gateway=_StubGateway(has_ffprobe=True, has_zscale=False),  # type: ignore[arg-type]
        mpv_locator=lambda _p: MpvLibraryInfo(available=False),
    )
    task = VideoTask(
        id="vt-pair",
        name="before.mp4",
        src_path=str(src_vid),
        dst_path=str(dst_vid),
        work_dir=str(tmp_path / "work" / "vt-pair"),
        model_key="builtin:MODEL_REALESRGAN_X4PLUS",
        tta=False,
        params=VideoTaskParams(),
        status=VideoTaskStatus.COMPLETED,
    )
    pair = svc.open_video_task(task, model_name="RealESRGAN", audio_sink=_FakeAudioSink())
    assert pair.session.entry_kind == CompareEntryKind.VIDEO_TASK
    assert pair.session.hdr_tonemap_missing is True
    assert pair.session.video_timeline is not None
    assert pair.session.video_timeline.duration_mismatch is True
    assert pair.session.video_timeline.audio_side == "after"
    assert pair.video_controller is not None

    manual_pair = svc.open_video_pair(src_vid, dst_vid, audio_sink=_FakeAudioSink())
    assert manual_pair.session.entry_kind == CompareEntryKind.VIDEO_MANUAL_PAIR
    assert manual_pair.session.show_model_and_timings is False

    # Single video FFmpeg fallback path
    single = svc.open_single_video(src_vid, prefer_libmpv=False, audio_sink=_FakeAudioSink())
    assert single.session.is_single_view is True
    assert single.session.single_engine == SingleVideoEngineKind.FFMPEG_PIPE
    assert single.video_controller is not None
    svc.close_active()
    repo.close()


def test_playback_controller_error_toggle_volume_and_fullres_success() -> None:
    b_stream = _FakeVideoStream(6, fps=24.0)
    a_stream = _FakeVideoStream(6, fps=24.0)
    sink = _FakeAudioSink(available=True)
    b0 = b_stream.start_at_frame(0)
    a0 = a_stream.start_at_frame(0)
    tl = VideoTimeline(
        before=_make_spec("b.mp4", total_frames=6),
        after=_make_spec("a.mp4", total_frames=6),
        sync_fps_str="24/1",
        sync_fps=24.0,
        duration_s=0.25,
        total_frames=6,
    )
    ctrl = VideoPlaybackController(
        tl,
        b_stream,
        after_stream=a_stream,
        audio_stream=_FakeAudioStream(),
        audio_sink=sink,
        initial_before=b0,
        initial_after=a0,
    )
    try:
        ctrl.set_volume(0.5)
        ctrl.set_muted(True)
        assert sink.volume == 0.5 and sink.muted is True
        assert ctrl.toggle_play() == PlaybackState.PLAYING
        assert ctrl.toggle_play() == PlaybackState.PAUSED

        # Successful paused full-res upgrade
        done = threading.Event()
        got: list[VideoTickResult] = []
        rev = ctrl.request_fullres_upgrade(on_ready=lambda r: (got.append(r), done.set()))
        assert done.wait(timeout=3.0)
        assert got and got[0].is_full_res is True
        assert ctrl.is_upgrade_current(rev) is True

        # Stream error transitions to ERROR state
        ctrl.play()
        b_stream.fail_error = "decode failure"
        err_res = ctrl.tick()
        assert err_res is not None and err_res.state == PlaybackState.ERROR
        assert "decode failure" in err_res.error
    finally:
        ctrl.close()


def test_real_ffmpeg_probe_fast_and_stream_e2e(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg/ffprobe not installed on PATH")

    sample = tmp_path / "tiny.mp4"
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=0.6:size=320x240:rate=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(sample),
        ],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0 or not sample.is_file():
        pytest.skip("ffmpeg could not synthesize test clip")

    gw = MediaCodecGateway()
    probe = gw.probe_video_fast(ffmpeg_bin, sample, ffprobe_path=ffprobe_bin)
    assert probe.width == 320 and probe.height == 240
    assert probe.has_audio is True
    assert probe.fps == pytest.approx(24.0, abs=0.5)

    spec = VideoPlaybackSpec(
        path=str(sample),
        orig_width=320,
        orig_height=240,
        preview_width=160,
        preview_height=120,
        fps=24.0,
        fps_str=probe.fps_str,
        start_time_str=probe.start_time_str,
        format_start_time_str=probe.format_start_time_str,
        duration_s=probe.duration,
        total_frames=probe.total_frames,
        video_stream_index=probe.video_stream_index,
        has_audio=True,
        downsampled=True,
    )
    from sr_gui.infra.video_player_stream import FfmpegVideoStream

    vstream = FfmpegVideoStream(ffmpeg_bin, spec, sync_fps_str="24/1", has_zscale=False)
    astream = FfmpegAudioStream(ffmpeg_bin, sample)
    try:
        f0 = vstream.start_at_frame(0)
        assert f0 is not None and f0.frame.width == 160 and f0.frame.height == 120
        assert vstream.get_history_frame(0) is not None

        still = vstream.extract_fullres_frame(3)
        assert still is not None and still.width == 320 and still.height == 240
        assert len(still.data) == 320 * 240 * 3

        astream.start_at_time(0.0)
        deadline = time.monotonic() + 2.0
        got_real = False
        while time.monotonic() < deadline:
            pcm, silence = astream.read_pcm(4096)
            if pcm and silence == 0:
                got_real = True
                break
            time.sleep(0.02)
        assert got_real is True
    finally:
        vstream.close()
        astream.close()
