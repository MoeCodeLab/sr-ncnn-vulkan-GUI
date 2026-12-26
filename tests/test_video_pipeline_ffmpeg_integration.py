"""Real FFmpeg integration tests reproducing and verifying V3-01 through V3-07."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from sr_gui.infra import video_pipeline as vp


def _locate_real_ffmpeg() -> tuple[str, str] | None:
    candidates: list[str] = []
    which_ff = shutil.which("ffmpeg")
    if which_ff:
        candidates.append(which_ff)
    for fallback in (r"C:\ffmpeg\bin\ffmpeg.exe", "/usr/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg"):
        if Path(fallback).is_file():
            candidates.append(fallback)
    for ff in candidates:
        fp = vp._resolve_ffprobe(ff)
        if fp and Path(fp).is_file():
            return ff, fp
    return None


_REAL_FFMPEG = _locate_real_ffmpeg()
pytestmark = pytest.mark.skipif(
    _REAL_FFMPEG is None,
    reason="Real ffmpeg/ffprobe binaries not found on system",
)


class _PassthroughSrModule:
    """Identity raw-frame mock for real FFmpeg end-to-end pipeline verification."""

    MODEL_REALESRGAN_ANIMAVIDEOV3_UP2X = 1

    def __init__(self) -> None:
        self.calls = 0

    def processRaw(  # noqa: N802
        self,
        raw: bytearray | bytes,
        width: int,
        height: int,
        channels: int,
        model_index: int,
        *,
        outWidth: int = 0,  # noqa: N803
        outHeight: int = 0,  # noqa: N803
        bitDepth: int = 8,  # noqa: N803
        tileSize: int = 0,  # noqa: N803
    ) -> dict[str, Any]:
        del width, height, channels, model_index, outWidth, outHeight, bitDepth, tileSize
        self.calls += 1
        return {
            "data": bytes(raw),
            "error": "",
            "errorCode": "ok",
            "procTick": 0.0001,
        }


def _run_ffmpeg(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")


def test_real_ffmpeg_v3_01_normal_mp4_roundtrip(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    caps = vp.probe_ffmpeg_capabilities(ff)
    assert caps["available"] is True

    src = tmp_path / "src.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(src),
        ]
    )

    out = tmp_path / "out.mp4"
    work = tmp_path / "work"
    sr = _PassthroughSrModule()
    res = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=sr,
    )
    assert res["frames"] == 30
    assert out.is_file()
    assert not work.exists()
    assert vp._probe_segment_frame_count(fp, str(out)) == 30


def test_real_ffmpeg_v3_02_truncated_mp4_rejected_and_long_audio_allowed(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    # 1) Truncated +faststart MP4 (6s, 180 frames -> chopped to ~50% bytes) must NOT commit final
    full_mp4 = tmp_path / "full.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(full_mp4),
        ]
    )
    trunc_mp4 = tmp_path / "trunc.mp4"
    raw_bytes = full_mp4.read_bytes()
    trunc_mp4.write_bytes(raw_bytes[: len(raw_bytes) // 2])

    out_trunc = tmp_path / "out_trunc.mp4"
    out_trunc.write_bytes(b"keep-existing")
    work_trunc = tmp_path / "work_trunc"
    with pytest.raises(RuntimeError, match="early EOF|FFmpeg decoder failed"):
        vp.upscale_video_segmented(
            ff,
            trunc_mp4,
            out_trunc,
            work_trunc,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(allow_overwrite=True),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert out_trunc.read_bytes() == b"keep-existing"
    assert work_trunc.is_dir()
    manifest = json.loads((work_trunc / "manifest.json").read_text(encoding="utf-8"))
    for seg in manifest["segments"]:
        assert seg["is_final"] is False

    # 2) Valid video with audio longer than video (1s video + 3s audio in MKV) must succeed
    long_audio_mkv = tmp_path / "long_audio.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(long_audio_mkv),
        ]
    )
    out_audio = tmp_path / "out_long_audio.mkv"
    res_audio = vp.upscale_video_segmented(
        ff,
        long_audio_mkv,
        out_audio,
        tmp_path / "work_audio",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_audio["frames"] == 30
    assert vp._probe_segment_frame_count(fp, str(out_audio)) == 30


def test_real_ffmpeg_v3_03_corrupted_segment_detected_on_resume(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src180.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )
    work = tmp_path / "work_corrupt"
    out = tmp_path / "out_corrupt.mkv"
    ctrl = vp.VideoTaskController()

    def _pause_at_90(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 90:
            ctrl.request_graceful_stop()
        return True

    res_p = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(max_segment_frames=60),
        ffprobe_path=fp,
        progress_callback=_pause_at_90,
        controller=ctrl,
        callback_interval=0.0,
        sr_module=_PassthroughSrModule(),
    )
    assert res_p["paused"] is True
    assert not out.exists()

    # Truncate first committed segment to half its bytes
    seg0 = work / "seg_0000.mkv"
    orig_data = seg0.read_bytes()
    seg0.write_bytes(orig_data[: len(orig_data) // 2])

    with pytest.raises(vp.ManifestMismatchError, match="Corrupted committed segment"):
        vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(max_segment_frames=60, resume=True),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert not out.exists()
    assert seg0.is_file()


def test_real_ffmpeg_v3_04_dual_video_tracks_consistent_selection(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    dual_mkv = tmp_path / "dual.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x48:r=10:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=128x96:r=10:d=1",
            "-map",
            "0:v:0",
            "-map",
            "1:v:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-disposition:v:0",
            "0",
            "-disposition:v:1",
            "default",
            str(dual_mkv),
        ]
    )

    info = vp.probe_video(ff, dual_mkv, ffprobe_path=fp)
    assert info["videoStreamIndex"] == 1
    assert info["width"] == 128 and info["height"] == 96

    out = tmp_path / "dual_out.mkv"
    res = vp.upscale_video_segmented(
        ff,
        dual_mkv,
        out,
        tmp_path / "work_dual",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=18, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res["frames"] == 10
    assert res["outWidth"] == 128 and res["outHeight"] == 96
    assert vp._probe_segment_frame_count(fp, str(out)) == 10


def test_real_ffmpeg_v3_05_half_frame_start_offset_resume_exact(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    # 30fps, 10s (300 frames) with 0.25s (7.5 frame) start offset, lossless H.264
    offset_mp4 = tmp_path / "offset.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=10",
            "-vf",
            "setpts=PTS+0.25/TB",
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-output_ts_offset",
            "0.25",
            str(offset_mp4),
        ]
    )

    info = vp.probe_video(ff, offset_mp4, ffprobe_path=fp)
    fps_frac = vp._normalize_target_fps(info)
    start_frac = Fraction(info["startTimeStr"])
    fmt_start_frac = Fraction(info["formatStartTimeStr"])
    frame_bytes = info["width"] * info["height"] * 3

    def _decode_all(resume_frame: int) -> list[bytes]:
        cmd = vp._build_decoder_cmd(
            ff,
            str(offset_mp4),
            info,
            "rgb24",
            "auto",
            fps_frac=fps_frac,
            start_time_frac=start_frac,
            format_start_time_frac=fmt_start_frac,
            resume_frame=resume_frame,
        )
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        raw = proc.stdout
        assert len(raw) % frame_bytes == 0
        return [raw[i : i + frame_bytes] for i in range(0, len(raw), frame_bytes)]

    full_frames = _decode_all(0)
    assert len(full_frames) == 300
    for resume_at in (5, 57, 93, 110, 200, 289):
        tail = _decode_all(resume_at)
        assert resume_at + len(tail) == len(full_frames), f"length mismatch at resume={resume_at}"
        assert tail == full_frames[resume_at:], f"pixel mismatch at resume={resume_at}"


def test_real_ffmpeg_v3_06_late_vfr_detected_and_gated(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    # First 5s (150 frames) CFR 30fps; second 5s drops every 12th frame keeping timestamps -> VFR
    vfr_mp4 = tmp_path / "late_vfr.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=10",
            "-vf",
            "select='lt(n,150)+gte(n,150)*mod(n,12)'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(vfr_mp4),
        ]
    )

    info = vp.probe_video(ff, vfr_mp4, ffprobe_path=fp)
    assert info["isVfr"] is True
    with pytest.raises(vp.VfrConfirmationRequiredError):
        vp.upscale_video_segmented(
            ff,
            vfr_mp4,
            tmp_path / "vfr_out.mp4",
            tmp_path / "work_vfr",
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(allow_vfr_to_cfr=False),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )


def test_real_ffmpeg_v3_07_mux_pause_and_resume_no_re_inference(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_mux.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_mux.mp4"
    work = tmp_path / "work_mux"
    ctrl = vp.VideoTaskController()
    sr1 = _PassthroughSrModule()

    def _pause_on_concat(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "concatenating":
            ctrl.request_graceful_stop()
        return True

    res_paused = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        status_callback=_pause_on_concat,
        controller=ctrl,
        sr_module=sr1,
    )
    assert res_paused["paused"] is True
    assert not out.exists()
    assert work.is_dir()
    assert sr1.calls == 30

    # Resume: segments are already final, so mux runs directly with ZERO inference calls!
    sr2 = _PassthroughSrModule()
    res_done = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=sr2,
    )
    assert res_done["paused"] is False and res_done["cancelled"] is False
    assert sr2.calls == 0
    assert out.is_file()
    assert not work.exists()
    assert vp._probe_segment_frame_count(fp, str(out)) == 30

    # Also verify cancel right inside _verify_muxed_output preserves target & work_dir
    out2 = tmp_path / "out_cancel_verify.mp4"
    out2.write_bytes(b"existing-file")
    work2 = tmp_path / "work_cancel_verify"
    ctrl2 = vp.VideoTaskController()
    orig_verify = vp._verify_muxed_output

    def _verify_then_cancel(
        probe_bin: str,
        out_path: str,
        *,
        expected_frames: int = 0,
        should_abort: Any = None,
    ) -> None:
        orig_verify(probe_bin, out_path, expected_frames=expected_frames, should_abort=should_abort)
        ctrl2.cancel()

    with patch("sr_gui.infra.video_pipeline._verify_muxed_output", side_effect=_verify_then_cancel):
        res_c = vp.upscale_video_segmented(
            ff,
            src,
            out2,
            work2,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(allow_overwrite=True),
            ffprobe_path=fp,
            controller=ctrl2,
            sr_module=_PassthroughSrModule(),
        )
    assert res_c["cancelled"] is True
    assert out2.read_bytes() == b"existing-file"
    assert work2.is_dir()


def test_real_ffmpeg_v4_01_mid_segment_seal_timeout_does_not_skip_segment(
    tmp_path: Path,
) -> None:
    import time

    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src90.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_v401.mp4"
    out.write_bytes(b"preserve-me")
    work = tmp_path / "work_v401"

    orig_finish = vp._AsyncSegmentWriter.finish
    first_call = {"done": False}

    def _timeout_first_finish(
        self: Any,
        timeout: float | None = None,
        *,
        should_abort: Any = None,
    ) -> bool:
        if not first_call["done"]:
            first_call["done"] = True
            return orig_finish(self, timeout=0.0, should_abort=should_abort)
        return orig_finish(self, timeout=timeout, should_abort=should_abort)

    def _slow_on_31(frames: int, _total: int, _fps: float) -> bool:
        if frames == 31:
            time.sleep(0.3)
        return True

    with patch.object(vp._AsyncSegmentWriter, "finish", _timeout_first_finish):
        with pytest.raises((TimeoutError, RuntimeError)):
            vp.upscale_video_segmented(
                ff,
                src,
                out,
                work,
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                segment=vp.SegmentConfig(max_segment_frames=30, allow_overwrite=True),
                ffprobe_path=fp,
                progress_callback=_slow_on_31,
                callback_interval=0.0,
                sr_module=_PassthroughSrModule(),
            )
    assert out.read_bytes() == b"preserve-me"
    assert work.is_dir()


def test_real_ffmpeg_v4_02_short_clip_truncated_to_5_of_10_rejected(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    full_mp4 = tmp_path / "short10.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=10:duration=1",
            "-g",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(full_mp4),
        ]
    )

    # Locate the byte offset of packet #5 (the 6th packet) and truncate 20 bytes into it.
    pkt_proc = subprocess.run(
        [
            fp,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pos,size",
            "-of",
            "json",
            str(full_mp4),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    assert pkt_proc.returncode == 0
    pkts = json.loads(pkt_proc.stdout.decode("utf-8"))["packets"]
    assert len(pkts) == 10
    cut_pos = int(pkts[5]["pos"]) + 20

    trunc_mp4 = tmp_path / "short_trunc.mp4"
    trunc_mp4.write_bytes(full_mp4.read_bytes()[:cut_pos])

    out = tmp_path / "out_short.mp4"
    out.write_bytes(b"original-short")
    work = tmp_path / "work_short"
    with pytest.raises(RuntimeError, match="early EOF|FFmpeg decoder failed"):
        vp.upscale_video_segmented(
            ff,
            trunc_mp4,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(allow_overwrite=True),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert out.read_bytes() == b"original-short"
    assert work.is_dir()
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    for seg in manifest["segments"]:
        assert seg["is_final"] is False


def test_real_ffmpeg_v4_03_long_gop_late_vfr_detected_and_cfr_allowed(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    # Long-GOP (-g 300 -sc_threshold 0) VFR: first 210 frames CFR, then drop every 15th frame
    vfr_mp4 = tmp_path / "long_gop_vfr.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=10",
            "-vf",
            "select='lt(n,210)+gte(n,210)*mod(n,15)'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-g",
            "300",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(vfr_mp4),
        ]
    )
    vfr_info = vp.probe_video(ff, vfr_mp4, ffprobe_path=fp)
    assert vfr_info["isVfr"] is True

    # Identical long-GOP CFR control sample must NOT be flagged as VFR
    cfr_mp4 = tmp_path / "long_gop_cfr.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=10",
            "-c:v",
            "libx264",
            "-g",
            "300",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(cfr_mp4),
        ]
    )
    cfr_info = vp.probe_video(ff, cfr_mp4, ffprobe_path=fp)
    assert cfr_info["isVfr"] is False


def test_real_ffmpeg_v4_04_cancel_during_final_seal_returns_cancelled(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_v404.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_v404.mp4"
    work = tmp_path / "work_v404"
    ctrl = vp.VideoTaskController()

    def _cancel_on_commit(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "committing_segment":
            ctrl.cancel()
        return True

    res = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        status_callback=_cancel_on_commit,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert res["cancelled"] is True
    assert not out.exists()


def test_real_ffmpeg_v4_05_long_audio_mkv_pause_at_last_frame_and_resume(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    mkv = tmp_path / "long_audio_pause.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(mkv),
        ]
    )

    out = tmp_path / "out_v405.mkv"
    work = tmp_path / "work_v405"
    ctrl = vp.VideoTaskController()

    def _pause_at_30(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 30:
            ctrl.request_graceful_stop()
        return True

    res_p = vp.upscale_video_segmented(
        ff,
        mkv,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        progress_callback=_pause_at_30,
        controller=ctrl,
        callback_interval=0.0,
        sr_module=_PassthroughSrModule(),
    )
    assert res_p["paused"] is True and res_p["frames"] == 30
    assert not out.exists()

    # Resume: video stream has 30 frames total -> must verify & mux cleanly instead of failing 30/91
    sr_resume = _PassthroughSrModule()
    res_done = vp.upscale_video_segmented(
        ff,
        mkv,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=sr_resume,
    )
    assert res_done["frames"] == 30
    assert res_done["totalFrames"] == 30
    assert sr_resume.calls == 0
    assert out.is_file()
    assert vp._probe_segment_frame_count(fp, str(out)) == 30


def test_real_ffmpeg_v4_06_legacy_single_track_manifest_migrates_cleanly(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_v406.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_v406.mp4"
    work = tmp_path / "work_v406"
    ctrl = vp.VideoTaskController()

    def _pause_at_30(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 30:
            ctrl.request_graceful_stop()
        return True

    encode_cfg = vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast")
    res_p = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=encode_cfg,
        ffprobe_path=fp,
        progress_callback=_pause_at_30,
        controller=ctrl,
        callback_interval=0.0,
        sr_module=_PassthroughSrModule(),
    )
    assert res_p["paused"] is True and res_p["frames"] == 30

    # Simulate pre-V3 manifest by writing legacy params_hash (without video_stream_index)
    info = vp.probe_video(ff, src, ffprobe_path=fp)
    plan = vp._resolve_run_plan(
        ffmpeg_str=ff,
        input_p=src,
        output_str=str(out),
        info=info,
        model_index=1,
        encode=encode_cfg,
        segment=vp.SegmentConfig(),
        norm_hdr_mode="auto",
        has_zscale=True,
        sr_module=_PassthroughSrModule(),
    )
    assert plan.legacy_params_hash is not None
    assert plan.legacy_params_hash != plan.params_hash

    manifest_p = work / "manifest.json"
    m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    m_data["params_hash"] = plan.legacy_params_hash
    manifest_p.write_text(json.dumps(m_data), encoding="utf-8")

    # Resuming single-track task migrates legacy hash and finishes cleanly
    sr_resume = _PassthroughSrModule()
    res_done = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=encode_cfg,
        ffprobe_path=fp,
        sr_module=sr_resume,
    )
    assert res_done["frames"] == 60
    assert sr_resume.calls == 30
    assert out.is_file()
    assert vp._probe_segment_frame_count(fp, str(out)) == 60


def test_real_ffmpeg_v5_01_truncated_mkv_rejected_and_long_audio_control_passes(
    tmp_path: Path,
) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    # 1) Truncated 6s 30fps MKV (-g 30 -bf 0) exits 0 with stderr "File ended prematurely"
    full_mkv = tmp_path / "full6s.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=6",
            "-c:v",
            "libx264",
            "-g",
            "30",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(full_mkv),
        ]
    )
    trunc_mkv = tmp_path / "trunc6s.mkv"
    raw = full_mkv.read_bytes()
    trunc_mkv.write_bytes(raw[: len(raw) // 2])

    out_trunc = tmp_path / "out_trunc_mkv.mkv"
    out_trunc.write_bytes(b"keep-existing-mkv")
    work_trunc = tmp_path / "work_trunc_mkv"
    with pytest.raises(RuntimeError, match="Decoder reported errors|FFmpeg decoder failed|early"):
        vp.upscale_video_segmented(
            ff,
            trunc_mkv,
            out_trunc,
            work_trunc,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(allow_overwrite=True),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert out_trunc.read_bytes() == b"keep-existing-mkv"
    assert work_trunc.is_dir()
    m_data = json.loads((work_trunc / "manifest.json").read_text(encoding="utf-8"))
    for seg in m_data["segments"]:
        assert seg["is_final"] is False

    # 2) Normal control: 3s video + 6s AAC audio MKV must deliver cleanly with 90/90 frames
    ctrl_mkv = tmp_path / "ctrl_long_audio.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=6",
            "-c:v",
            "libx264",
            "-g",
            "30",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(ctrl_mkv),
        ]
    )
    out_ctrl = tmp_path / "out_ctrl_mkv.mkv"
    res_ctrl = vp.upscale_video_segmented(
        ff,
        ctrl_mkv,
        out_ctrl,
        tmp_path / "work_ctrl_mkv",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_ctrl["frames"] == 90 and res_ctrl["totalFrames"] == 90
    assert vp._probe_segment_frame_count(fp, str(out_ctrl)) == 90


def test_real_ffmpeg_v5_02_corrupted_middle_packets_rejected_and_static_scene_passes(
    tmp_path: Path,
) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "all_i_30.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=10:duration=3",
            "-g",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    pkt_proc = subprocess.run(
        [
            fp,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pos,size",
            "-of",
            "json",
            str(src),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    assert pkt_proc.returncode == 0
    pkts = json.loads(pkt_proc.stdout.decode("utf-8"))["packets"]
    assert len(pkts) == 30

    corrupt_bytes = bytearray(src.read_bytes())
    for idx in range(10, 18):
        pos = int(pkts[idx]["pos"])
        size = int(pkts[idx]["size"])
        corrupt_bytes[pos : pos + size] = b"\x00" * size
    corrupt_mp4 = tmp_path / "corrupt_mid.mp4"
    corrupt_mp4.write_bytes(bytes(corrupt_bytes))

    out_bad = tmp_path / "out_corrupt_mid.mp4"
    out_bad.write_bytes(b"preserve-mid")
    work_bad = tmp_path / "work_corrupt_mid"
    with pytest.raises(RuntimeError, match="FFmpeg decoder failed|Decoder reported errors"):
        vp.upscale_video_segmented(
            ff,
            corrupt_mp4,
            out_bad,
            work_bad,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(allow_overwrite=True),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert out_bad.read_bytes() == b"preserve-mid"
    assert work_bad.is_dir()

    # Static scene control (identical frames are valid, must succeed cleanly)
    static_mp4 = tmp_path / "static_scene.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:s=64x48:r=10:d=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(static_mp4),
        ]
    )
    out_static = tmp_path / "out_static.mp4"
    res_static = vp.upscale_video_segmented(
        ff,
        static_mp4,
        out_static,
        tmp_path / "work_static",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_static["frames"] == 30


def test_real_ffmpeg_v5_03_long_gop_4_dropped_frames_mp4_and_mkv_detected(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    for ext in ("mp4", "mkv"):
        vfr_file = tmp_path / f"long_gop_296.{ext}"
        _run_ffmpeg(
            [
                ff,
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=30:duration=10",
                "-vf",
                "select='lt(n,240)+gte(n,240)*mod(n,15)'",
                "-fps_mode",
                "passthrough",
                "-c:v",
                "libx264",
                "-g",
                "300",
                "-sc_threshold",
                "0",
                "-pix_fmt",
                "yuv420p",
                str(vfr_file),
            ]
        )
        info = vp.probe_video(ff, vfr_file, ffprobe_path=fp)
        assert info["isVfr"] is True, f"Failed to detect VFR in {vfr_file.name}"


def test_real_ffmpeg_v5_05_mux_only_resume_preserves_verified_total_frames(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    mkv = tmp_path / "long_audio_mux_resume.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(mkv),
        ]
    )

    out = tmp_path / "out_v505.mkv"
    work = tmp_path / "work_v505"
    ctrl = vp.VideoTaskController()

    def _pause_at_concat(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "concatenating":
            ctrl.request_graceful_stop()
        return True

    res_p = vp.upscale_video_segmented(
        ff,
        mkv,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        status_callback=_pause_at_concat,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert res_p["paused"] is True
    assert res_p["frames"] == 30 and res_p["totalFrames"] == 30

    # Resume mux-only: must report 30/30 (NOT 30/91!) and 0 inference calls
    sr2 = _PassthroughSrModule()
    seen_stages: list[tuple[str, int]] = []
    res_done = vp.upscale_video_segmented(
        ff,
        mkv,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        status_callback=lambda p: seen_stages.append((p["stage"], p["totalFrames"])) or True,
        sr_module=sr2,
    )
    assert sr2.calls == 0
    assert res_done["frames"] == 30 and res_done["totalFrames"] == 30
    post_probe_totals = [t for stage, t in seen_stages if stage != "probing"]
    assert post_probe_totals and all(t == 30 for t in post_probe_totals)


def test_real_ffmpeg_v5_06_cancel_during_segment_probe_cleans_tmp_file(tmp_path: Path) -> None:
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_v506.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_v506.mp4"
    work = tmp_path / "work_v506"
    ctrl = vp.VideoTaskController()
    orig_probe = vp._probe_segment_frame_count

    def _cancel_then_probe(
        probe_bin: str,
        seg_path: str,
        *,
        timeout: float = 30.0,
        should_abort: Any = None,
    ) -> int:
        ctrl.cancel()
        return orig_probe(probe_bin, seg_path, timeout=timeout, should_abort=should_abort)

    with patch(
        "sr_gui.infra.video_pipeline._probe_segment_frame_count", side_effect=_cancel_then_probe
    ):
        res = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            controller=ctrl,
            sr_module=_PassthroughSrModule(),
        )
    assert res["cancelled"] is True
    assert not out.exists()
    assert list(work.glob("*.tmp.*")) == []


def test_real_ffmpeg_v6_01_exclusive_mux_tmp_preserves_preexisting_sr_tmp_file(
    tmp_path: Path,
) -> None:
    """V6-01: Pre-existing <stem>.sr_tmp.<ext> must stay byte-identical on ok/cancel/fail."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "clip.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    foreign_tmp = out_dir / "clip_sr.sr_tmp.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=32x32:r=10:d=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(foreign_tmp),
        ]
    )
    foreign_bytes = foreign_tmp.read_bytes()

    # 1. Success path
    out_ok = out_dir / "clip_sr.mp4"
    res_ok = vp.upscale_video_segmented(
        ff,
        src,
        out_ok,
        tmp_path / "work_ok",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_ok["frames"] == 30
    assert out_ok.is_file()
    assert foreign_tmp.is_file() and foreign_tmp.read_bytes() == foreign_bytes
    assert list(out_dir.glob("*.sr_mux_*")) == []
    out_ok.unlink()

    # 2. Cancel during mux verification path
    ctrl = vp.VideoTaskController()
    orig_verify = vp._verify_muxed_output

    def _cancel_verify(
        probe_bin: str,
        out_path: str,
        *,
        expected_frames: int = 0,
        should_abort: Any = None,
    ) -> None:
        ctrl.cancel()
        orig_verify(probe_bin, out_path, expected_frames=expected_frames, should_abort=should_abort)

    with patch("sr_gui.infra.video_pipeline._verify_muxed_output", side_effect=_cancel_verify):
        res_cancel = vp.upscale_video_segmented(
            ff,
            src,
            out_ok,
            tmp_path / "work_cancel",
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            controller=ctrl,
            sr_module=_PassthroughSrModule(),
        )
    assert res_cancel["cancelled"] is True
    assert not out_ok.exists()
    assert foreign_tmp.is_file() and foreign_tmp.read_bytes() == foreign_bytes
    assert list(out_dir.glob("*.sr_mux_*")) == []

    # 3. Failure during mux verification path
    with patch(
        "sr_gui.infra.video_pipeline._verify_muxed_output",
        side_effect=RuntimeError("injected mux verification failure"),
    ):
        with pytest.raises(RuntimeError, match="injected mux verification failure"):
            vp.upscale_video_segmented(
                ff,
                src,
                out_ok,
                tmp_path / "work_fail",
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )
    assert not out_ok.exists()
    assert foreign_tmp.is_file() and foreign_tmp.read_bytes() == foreign_bytes
    assert list(out_dir.glob("*.sr_mux_*")) == []


def test_real_ffmpeg_v6_02_no_overwrite_when_target_appears_before_or_during_commit(
    tmp_path: Path,
) -> None:
    """V6-02: Target occupied at queue/concat/commit time must not be overwritten."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "clip.mp4"
    blue = tmp_path / "blue.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=32x32:r=10:d=0.3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(blue),
        ]
    )
    blue_bytes = blue.read_bytes()

    # Case A: Target appears during concatenating callback
    out_a = tmp_path / "clip_sr_2.mp4"
    work_a = tmp_path / "work_a"

    def _occupy_on_concat(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "concatenating" and not out_a.exists():
            out_a.write_bytes(blue_bytes)
        return True

    with pytest.raises(vp.OutputPathExistsError):
        vp.upscale_video_segmented(
            ff,
            src,
            out_a,
            work_a,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            status_callback=_occupy_on_concat,
            sr_module=_PassthroughSrModule(),
        )
    assert out_a.read_bytes() == blue_bytes
    assert (work_a / "manifest.json").is_file()
    assert len(list(work_a.glob("seg_*.mp4"))) >= 1

    # Case B: Target still occupied on resume -> early reject before decoding, keeping segments
    sr_early = _PassthroughSrModule()
    with pytest.raises(vp.OutputPathExistsError):
        vp.upscale_video_segmented(
            ff,
            src,
            out_a,
            work_a,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            sr_module=sr_early,
        )
    assert sr_early.calls == 0
    assert out_a.read_bytes() == blue_bytes

    # Case C: Target appears right before final atomic commit (after _verify_muxed_output)
    out_a.unlink()
    orig_verify = vp._verify_muxed_output

    def _occupy_after_verify(
        probe_bin: str,
        out_path: str,
        *,
        expected_frames: int = 0,
        should_abort: Any = None,
    ) -> None:
        orig_verify(probe_bin, out_path, expected_frames=expected_frames, should_abort=should_abort)
        out_a.write_bytes(blue_bytes)

    with patch(
        "sr_gui.infra.video_pipeline._verify_muxed_output", side_effect=_occupy_after_verify
    ):
        with pytest.raises(vp.OutputPathExistsError):
            vp.upscale_video_segmented(
                ff,
                src,
                out_a,
                work_a,
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )
    assert out_a.read_bytes() == blue_bytes
    assert (work_a / "manifest.json").is_file()
    assert list(tmp_path.glob("*.sr_mux_*")) == []

    # After user moves conflicting file away, resume completes with 0 inference calls
    out_a.unlink()
    sr_resume = _PassthroughSrModule()
    res_done = vp.upscale_video_segmented(
        ff,
        src,
        out_a,
        work_a,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=sr_resume,
    )
    assert sr_resume.calls == 0
    assert res_done["frames"] == 30
    assert out_a.is_file() and out_a.read_bytes() != blue_bytes


def test_real_ffmpeg_v6_03_source_swapped_before_or_during_mux_rejected(tmp_path: Path) -> None:
    """V6-03: Replacing source path before/during mux must keep segments and reject delivery."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src_2s_orig = tmp_path / "orig_2s.mp4"
    src_5s_other = tmp_path / "other_5s.mp4"
    src_active = tmp_path / "active.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_2s_orig),
        ]
    )
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=64x48:r=30:d=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_5s_other),
        ]
    )
    shutil.copy2(src_2s_orig, src_active)

    out = tmp_path / "out_v603.mp4"
    work = tmp_path / "work_v603"
    swapped = False

    def _swap_on_concat(prog: vp.VideoProgress) -> bool:
        nonlocal swapped
        if prog["stage"] == "concatenating" and not swapped:
            swapped = True
            shutil.copy2(src_5s_other, src_active)
        return True

    # Case A: Source swapped during concatenating callback (before mux opens source)
    with pytest.raises(vp.ManifestMismatchError, match="changed before final mux"):
        vp.upscale_video_segmented(
            ff,
            src_active,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            status_callback=_swap_on_concat,
            sr_module=_PassthroughSrModule(),
        )
    assert not out.exists()
    assert (work / "manifest.json").is_file()

    # Restore original source and test Case B: source swapped during mux/verify window
    shutil.copy2(src_2s_orig, src_active)
    orig_verify = vp._verify_muxed_output

    def _swap_during_verify(
        probe_bin: str,
        out_path: str,
        *,
        expected_frames: int = 0,
        should_abort: Any = None,
    ) -> None:
        orig_verify(probe_bin, out_path, expected_frames=expected_frames, should_abort=should_abort)
        shutil.copy2(src_5s_other, src_active)

    with patch("sr_gui.infra.video_pipeline._verify_muxed_output", side_effect=_swap_during_verify):
        with pytest.raises(vp.ManifestMismatchError, match="changed during final mux"):
            vp.upscale_video_segmented(
                ff,
                src_active,
                out,
                work,
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )
    assert not out.exists()
    assert (work / "manifest.json").is_file()

    # Restore original 2s source: resume finishes cleanly with 2s audio & 2s video
    shutil.copy2(src_2s_orig, src_active)
    res_ok = vp.upscale_video_segmented(
        ff,
        src_active,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_ok["frames"] == 60
    assert out.is_file()
    probe_out = json.loads(
        subprocess.run(
            [fp, "-v", "error", "-show_streams", "-of", "json", str(out)],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
    )
    audio_streams = [s for s in probe_out["streams"] if s.get("codec_type") == "audio"]
    assert len(audio_streams) == 1
    assert abs(float(audio_streams[0]["duration"]) - 2.0) < 0.25


def test_real_ffmpeg_v6_04_equal_length_segment_corruption_detected_on_resume(
    tmp_path: Path,
) -> None:
    """V6-04: Equal-length packet payload zeroing in a segment must be blocked on resume."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_90f.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_v604.mp4"
    work = tmp_path / "work_v604"
    ctrl = vp.VideoTaskController()

    def _pause_on_concat(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "concatenating":
            ctrl.request_graceful_stop()
        return True

    res_p = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
        ffprobe_path=fp,
        status_callback=_pause_on_concat,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert res_p["paused"] is True
    assert res_p["frames"] == 90
    seg1 = work / "seg_0001.mp4"
    assert seg1.is_file()
    orig_seg1_bytes = seg1.read_bytes()

    # Corrupt packets 8..15 payload in seg_0001.mp4 while keeping first 6 bytes & total file size
    pkt_data = json.loads(
        subprocess.run(
            [
                fp,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pos,size",
                "-of",
                "json",
                str(seg1),
            ],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
    )
    buf = bytearray(orig_seg1_bytes)
    for pkt in pkt_data["packets"][8:16]:
        pos = int(pkt["pos"])
        size = int(pkt["size"])
        if size > 6 and pos + size <= len(buf):
            buf[pos + 6 : pos + size] = b"\x00" * (size - 6)
    seg1.write_bytes(bytes(buf))
    assert seg1.stat().st_size == len(orig_seg1_bytes)

    # 1. With checksum in manifest: caught immediately via sha256 with valid prefix info
    with pytest.raises(
        vp.ManifestMismatchError,
        match=r"seg_0001\.mp4.*sha256 mismatch.*valid prefix: 1 segments / 30 frames",
    ):
        vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert not out.exists()
    assert (work / "seg_0000.mp4").is_file()

    # 2. Legacy manifest (no sha256 field): falls back to strict ffmpeg -xerror decode and blocks
    manifest_path = work / "manifest.json"
    manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest_raw["segments"]:
        entry.pop("sha256", None)
    manifest_path.write_text(json.dumps(manifest_raw, indent=2), encoding="utf-8")

    with pytest.raises(
        vp.ManifestMismatchError,
        match=r"Corrupted legacy segment seg_0001\.mp4.*valid prefix: 1 segments / 30 frames",
    ):
        vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert not out.exists()

    # 3. Truncated segment must also be blocked while preserving valid prefix
    seg1.write_bytes(orig_seg1_bytes[: len(orig_seg1_bytes) // 2])
    with pytest.raises(
        vp.ManifestMismatchError,
        match=r"seg_0001\.mp4.*valid prefix: 1 segments / 30 frames",
    ):
        vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert not out.exists()

    # 4. Restore intact seg_0001.mp4 -> legacy manifest migrates checksums and strict decode passes
    seg1.write_bytes(orig_seg1_bytes)
    res_ok = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_ok["frames"] == 90
    strict = subprocess.run(
        [ff, "-hide_banner", "-v", "error", "-xerror", "-i", str(out), "-f", "null", "-"],
        capture_output=True,
    )
    assert strict.returncode == 0


def test_real_ffmpeg_v6_05_vfr_tail_only_high_fps_long_gop_and_nonzero_start(
    tmp_path: Path,
) -> None:
    """V6-05: Tail-only VFR across 24/30/60 fps, short/long GOP, and non-zero start time."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    def _make_tail_vfr(
        name: str, *, fps: int, duration_s: int, gop: int, start_offset_s: float = 0.0
    ) -> Path:
        p = tmp_path / name
        cutoff = (duration_s - 1) * fps
        select_expr = f"lt(n,{cutoff})+gte(n,{cutoff})*mod(n-{cutoff},3)"
        vf = f"select='{select_expr}'"
        if start_offset_s > 0.0:
            vf += f",setpts=PTS+{start_offset_s}/TB"
        _run_ffmpeg(
            [
                ff,
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=black:s=64x48:r={fps}:d={duration_s}",
                "-vf",
                vf,
                "-fps_mode",
                "passthrough",
                "-c:v",
                "libx264",
                "-g",
                str(gop),
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(p),
            ]
        )
        return p

    def _make_cfr(name: str, *, fps: int, duration_s: int, gop: int) -> Path:
        p = tmp_path / name
        _run_ffmpeg(
            [
                ff,
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=black:s=64x48:r={fps}:d={duration_s}",
                "-c:v",
                "libx264",
                "-g",
                str(gop),
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(p),
            ]
        )
        return p

    # Exact V6-05 reproduction: 20s 60fps GOP=60 tail-only VFR in MP4 and MKV + CFR controls
    vfr_60_mp4 = _make_tail_vfr("tail_vfr_60.mp4", fps=60, duration_s=20, gop=60)
    vfr_60_mkv = _make_tail_vfr("tail_vfr_60.mkv", fps=60, duration_s=20, gop=60)
    cfr_60_mp4 = _make_cfr("cfr_60.mp4", fps=60, duration_s=20, gop=60)
    cfr_60_mkv = _make_cfr("cfr_60.mkv", fps=60, duration_s=20, gop=60)

    assert vp.probe_video(ff, vfr_60_mp4, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_60_mkv, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, cfr_60_mp4, ffprobe_path=fp)["isVfr"] is False
    assert vp.probe_video(ff, cfr_60_mkv, ffprobe_path=fp)["isVfr"] is False

    # Additional matrix: 60fps long GOP (300), 30fps, 24fps, and non-zero start time (+10s)
    vfr_60_lgop = _make_tail_vfr("tail_vfr_60_lgop.mp4", fps=60, duration_s=20, gop=300)
    vfr_30_mp4 = _make_tail_vfr("tail_vfr_30.mp4", fps=30, duration_s=12, gop=150)
    vfr_24_mkv = _make_tail_vfr("tail_vfr_24.mkv", fps=24, duration_s=12, gop=120)
    vfr_nonzero = _make_tail_vfr(
        "tail_vfr_60_nonzero.mkv", fps=60, duration_s=12, gop=120, start_offset_s=10.0
    )

    assert vp.probe_video(ff, vfr_60_lgop, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_30_mp4, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_24_mkv, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_nonzero, ffprobe_path=fp)["isVfr"] is True


def test_real_ffmpeg_v7_01_long_audio_mkv_tail_only_vfr_detected_and_cfr_passes(
    tmp_path: Path,
) -> None:
    """V7-01: Long audio overhanging MKV container duration must not mask tail-only VFR."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    def _make_mkv_with_audio(name: str, *, tail_vfr: bool, audio_dur_s: int, gop: int = 60) -> Path:
        p = tmp_path / name
        cmd = [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=60:d=20",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={audio_dur_s}",
        ]
        if tail_vfr:
            cutoff = 19 * 60
            select_expr = f"lt(n,{cutoff})+gte(n,{cutoff})*mod(n-{cutoff},3)"
            cmd.extend(["-vf", f"select='{select_expr}'", "-fps_mode", "passthrough"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-g",
                str(gop),
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(p),
            ]
        )
        _run_ffmpeg(cmd)
        return p

    vfr_20a = _make_mkv_with_audio("vfr_20v_20a.mkv", tail_vfr=True, audio_dur_s=20, gop=60)
    vfr_26a = _make_mkv_with_audio("vfr_20v_26a.mkv", tail_vfr=True, audio_dur_s=26, gop=60)
    vfr_26a_lgop = _make_mkv_with_audio(
        "vfr_20v_26a_lgop.mkv", tail_vfr=True, audio_dur_s=26, gop=300
    )
    cfr_26a = _make_mkv_with_audio("cfr_20v_26a.mkv", tail_vfr=False, audio_dur_s=26, gop=60)

    assert vp.probe_video(ff, vfr_20a, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_26a, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_26a_lgop, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, cfr_26a, ffprobe_path=fp)["isVfr"] is False

    # Default unconfirmed run must reject tail-VFR + long-audio MKV
    with pytest.raises(vp.VfrConfirmationRequiredError):
        vp.upscale_video_segmented(
            ff,
            vfr_26a,
            tmp_path / "out_vfr_26a.mkv",
            tmp_path / "work_vfr_26a",
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )


def test_real_ffmpeg_v7_02_resume_verification_cancel_and_pause_preserve_progress(
    tmp_path: Path,
) -> None:
    """V7-02: Cancel & pause during resume checksum verification abort promptly & keep 90/90."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_v702.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    out = tmp_path / "out_v702.mp4"
    work = tmp_path / "work_v702"
    ctrl0 = vp.VideoTaskController()

    def _pause_before_mux(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "concatenating":
            ctrl0.request_graceful_stop()
        return True

    res_init = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
        ffprobe_path=fp,
        status_callback=_pause_before_mux,
        controller=ctrl0,
        sr_module=_PassthroughSrModule(),
    )
    assert res_init["paused"] is True
    assert res_init["frames"] == 90
    assert len(list(work.glob("seg_*.mp4"))) == 3

    orig_sha256 = vp._compute_file_sha256

    # 1. Cancel on first segment verification: stops immediately, returns 90/90, ledger intact
    ctrl_c = vp.VideoTaskController()
    checked_c: list[str] = []

    def _cancel_on_first(path: Path, **kw: Any) -> str:
        checked_c.append(path.name)
        ctrl_c.cancel()
        return orig_sha256(path, **kw)

    with patch("sr_gui.infra.video_pipeline._compute_file_sha256", side_effect=_cancel_on_first):
        res_c = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            controller=ctrl_c,
            sr_module=_PassthroughSrModule(),
        )
    assert res_c["cancelled"] is True and res_c["paused"] is False
    assert res_c["frames"] == 90 and res_c["totalFrames"] == 90
    assert checked_c == ["seg_0000.mp4"]
    assert not out.exists()

    # 2. Graceful pause on first segment verification: stops immediately without reading seg 1..2
    ctrl_p1 = vp.VideoTaskController()
    checked_p1: list[str] = []

    def _pause_on_first(path: Path, **kw: Any) -> str:
        checked_p1.append(path.name)
        ctrl_p1.request_graceful_stop()
        return orig_sha256(path, **kw)

    with patch("sr_gui.infra.video_pipeline._compute_file_sha256", side_effect=_pause_on_first):
        res_p1 = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            controller=ctrl_p1,
            sr_module=_PassthroughSrModule(),
        )
    assert res_p1["paused"] is True and res_p1["cancelled"] is False
    assert res_p1["frames"] == 90 and res_p1["totalFrames"] == 90
    assert checked_p1 == ["seg_0000.mp4"]

    # 3. Graceful pause on middle segment (seg_0001): stops before reading seg_0002
    ctrl_p2 = vp.VideoTaskController()
    checked_p2: list[str] = []

    def _pause_on_second(path: Path, **kw: Any) -> str:
        checked_p2.append(path.name)
        if len(checked_p2) == 2:
            ctrl_p2.request_graceful_stop()
        return orig_sha256(path, **kw)

    with patch("sr_gui.infra.video_pipeline._compute_file_sha256", side_effect=_pause_on_second):
        res_p2 = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            controller=ctrl_p2,
            sr_module=_PassthroughSrModule(),
        )
    assert res_p2["paused"] is True and res_p2["cancelled"] is False
    assert res_p2["frames"] == 90 and res_p2["totalFrames"] == 90
    assert checked_p2 == ["seg_0000.mp4", "seg_0001.mp4"]

    # 4. Subsequent normal resume still verifies all 3 segments and delivers 90/90 with 0 inference
    checked_final: list[str] = []
    sr_final = _PassthroughSrModule()

    def _track_all(path: Path, **kw: Any) -> str:
        checked_final.append(path.name)
        return orig_sha256(path, **kw)

    with patch("sr_gui.infra.video_pipeline._compute_file_sha256", side_effect=_track_all):
        res_done = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            sr_module=sr_final,
        )
    assert checked_final == ["seg_0000.mp4", "seg_0001.mp4", "seg_0002.mp4"]
    assert sr_final.calls == 0
    assert res_done["frames"] == 90 and res_done["totalFrames"] == 90
    assert out.is_file()
    assert not work.exists()


def test_real_ffmpeg_v8_01_localized_mid_window_vfr_detected_across_positions_and_containers(
    tmp_path: Path,
) -> None:
    """V8-01: Localized VFR between sparse windows must be detected in MP4 and MKV."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    def _make_local_vfr(name: str, *, start_n: int, end_n: int) -> Path:
        p = tmp_path / name
        select_expr = (
            f"lt(n,{start_n})+gt(n,{end_n})+between(n,{start_n},{end_n})*eq(mod(n-{start_n},2),0)"
        )
        _run_ffmpeg(
            [
                ff,
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x48:r=30:d=30",
                "-vf",
                f"select='{select_expr}'",
                "-fps_mode",
                "passthrough",
                "-c:v",
                "libx264",
                "-bf",
                "3",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(p),
            ]
        )
        return p

    # Exact V8-01 reproduction: frames 180..239 (6-8s) halved to 15fps inside 30s 30fps video
    vfr_mp4 = _make_local_vfr("local_vfr_6_8s.mp4", start_n=180, end_n=239)
    vfr_mkv_copy = tmp_path / "local_vfr_6_8s_copy.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-i",
            str(vfr_mp4),
            "-c:v",
            "copy",
            str(vfr_mkv_copy),
        ]
    )
    vfr_mkv_direct = _make_local_vfr("local_vfr_6_8s_direct.mkv", start_n=180, end_n=239)
    # Shifted VFR window (22-24s, frames 660..719) in MKV & MP4
    vfr_mkv_late = _make_local_vfr("local_vfr_22_24s.mkv", start_n=660, end_n=719)
    vfr_mp4_late = _make_local_vfr("local_vfr_22_24s.mp4", start_n=660, end_n=719)

    # Full 30s 30fps CFR MKV control with B-frames (-bf 3)
    cfr_mkv = tmp_path / "cfr_30s_bf3.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=30:d=30",
            "-c:v",
            "libx264",
            "-bf",
            "3",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(cfr_mkv),
        ]
    )

    assert vp.probe_video(ff, vfr_mp4, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_mkv_copy, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_mkv_direct, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_mkv_late, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, vfr_mp4_late, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, cfr_mkv, ffprobe_path=fp)["isVfr"] is False

    # Default unconfirmed run must reject both copied & direct MKV localized VFR
    for bad_src in (vfr_mkv_copy, vfr_mkv_direct):
        with pytest.raises(vp.VfrConfirmationRequiredError):
            vp.upscale_video_segmented(
                ff,
                bad_src,
                tmp_path / f"out_{bad_src.stem}.mkv",
                tmp_path / f"work_{bad_src.stem}",
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )


def test_real_ffmpeg_v8_02_early_abort_preserves_partial_unknown_and_final_totals(
    tmp_path: Path,
) -> None:
    """V8-02: Early pause/cancel on partial task must not report committed frames as 100%."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_v802.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )
    probed = vp.probe_video(ff, src, ffprobe_path=fp)
    assert probed["totalFrames"] == 90

    out = tmp_path / "out_v802.mp4"
    work = tmp_path / "work_v802"
    ctrl_init = vp.VideoTaskController()

    def _pause_at_30(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 30:
            ctrl_init.request_graceful_stop()
        return True

    # Step 1: Pause after first 30-frame segment (is_final=False)
    res_30 = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
        ffprobe_path=fp,
        preprobed_info=probed,
        progress_callback=_pause_at_30,
        callback_interval=0.0,
        controller=ctrl_init,
        sr_module=_PassthroughSrModule(),
    )
    assert res_30["paused"] is True and res_30["frames"] == 30 and res_30["totalFrames"] == 90
    manifest_partial = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_partial["segments"][-1]["is_final"] is False

    # Step 2a: Partial task + preprobed_info -> pre-requested pause & cancel report 30/90 (~33.3%)
    for mode in ("pause", "cancel"):
        ctrl = vp.VideoTaskController()
        if mode == "pause":
            ctrl.request_graceful_stop()
        else:
            ctrl.cancel()
        cb_reports: list[vp.VideoProgress] = []
        res = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            preprobed_info=probed,
            status_callback=lambda p, bag=cb_reports: bag.append(p) or True,
            controller=ctrl,
            sr_module=_PassthroughSrModule(),
        )
        assert res["frames"] == 30 and res["totalFrames"] == 90
        assert res["paused"] is (mode == "pause")
        assert res["cancelled"] is (mode == "cancel")
        assert cb_reports and cb_reports[-1]["frames"] == 30
        assert cb_reports[-1]["totalFrames"] == 90
        assert abs(cb_reports[-1]["percent"] - (30.0 / 90.0 * 100.0)) < 0.1

    # Step 2b: Partial task + unknown total (no preprobed_info) -> reports 30/0 (0%, not 100%)
    for mode in ("pause", "cancel"):
        ctrl = vp.VideoTaskController()
        if mode == "pause":
            ctrl.request_graceful_stop()
        else:
            ctrl.cancel()
        cb_reports_u: list[vp.VideoProgress] = []
        res_u = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            status_callback=lambda p, bag=cb_reports_u: bag.append(p) or True,
            controller=ctrl,
            sr_module=_PassthroughSrModule(),
        )
        assert res_u["frames"] == 30 and res_u["totalFrames"] == 0
        assert res_u["paused"] is (mode == "pause")
        assert res_u["cancelled"] is (mode == "cancel")
        assert cb_reports_u and cb_reports_u[-1]["frames"] == 30
        assert cb_reports_u[-1]["totalFrames"] == 0
        assert cb_reports_u[-1]["percent"] == 0.0
        assert cb_reports_u[-1]["eta"] is None

    # Step 3: Seal all 90 frames (pause before mux -> is_final=True), then pre-pause/cancel -> 90/90
    ctrl_mux = vp.VideoTaskController()

    def _pause_before_mux(prog: vp.VideoProgress) -> bool:
        if prog["stage"] == "concatenating":
            ctrl_mux.request_graceful_stop()
        return True

    res_90 = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
        ffprobe_path=fp,
        preprobed_info=probed,
        status_callback=_pause_before_mux,
        controller=ctrl_mux,
        sr_module=_PassthroughSrModule(),
    )
    assert res_90["paused"] is True and res_90["frames"] == 90 and res_90["totalFrames"] == 90

    for mode in ("pause", "cancel"):
        ctrl = vp.VideoTaskController()
        if mode == "pause":
            ctrl.request_graceful_stop()
        else:
            ctrl.cancel()
        cb_reports_f: list[vp.VideoProgress] = []
        res_f = vp.upscale_video_segmented(
            ff,
            src,
            out,
            work,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
            ffprobe_path=fp,
            status_callback=lambda p, bag=cb_reports_f: bag.append(p) or True,
            controller=ctrl,
            sr_module=_PassthroughSrModule(),
        )
        assert res_f["frames"] == 90 and res_f["totalFrames"] == 90
        assert cb_reports_f and cb_reports_f[-1]["percent"] == 100.0

    # Step 4: Normal resume completes 90/90 cleanly
    res_done = vp.upscale_video_segmented(
        ff,
        src,
        out,
        work,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=1.0, max_segment_frames=30),
        ffprobe_path=fp,
        preprobed_info=probed,
        sr_module=_PassthroughSrModule(),
    )
    assert res_done["frames"] == 90 and res_done["totalFrames"] == 90
    assert out.is_file()


def test_real_ffmpeg_v8_01_scan_timeout_and_error_require_confirmation_not_silent_cfr(
    tmp_path: Path,
) -> None:
    """V8-01 timeout/error: incomplete full-track scan must never silently treat video as CFR."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    select_expr = "lt(n,180)+gt(n,239)+between(n,180,239)*eq(mod(n-180,2),0)"
    vfr_mkv = tmp_path / "v801_timeout_vfr.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=30:d=30",
            "-vf",
            f"select='{select_expr}'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(vfr_mkv),
        ]
    )
    cfr_mkv = tmp_path / "v801_timeout_cfr.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=30:d=10",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(cfr_mkv),
        ]
    )

    # 1. Timeout injection during full-track scan -> vfrScanIncomplete=True & confirmation required
    orig_scan = vp._stream_scan_vfr_packets

    def _timeout_scan(*args: Any, **kwargs: Any) -> tuple[bool | None, bool]:
        kwargs["timeout"] = 0.0001
        return orig_scan(*args, **kwargs)

    with patch("sr_gui.infra.video_pipeline._stream_scan_vfr_packets", side_effect=_timeout_scan):
        info_to = vp.probe_video(ff, vfr_mkv, ffprobe_path=fp)
        assert info_to["isVfr"] is True or info_to.get("vfrScanIncomplete") is True
        with pytest.raises(vp.VfrConfirmationRequiredError):
            vp.upscale_video_segmented(
                ff,
                vfr_mkv,
                tmp_path / "out_to.mkv",
                tmp_path / "work_to",
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                preprobed_info=info_to,
                sr_module=_PassthroughSrModule(),
            )

    # 2. Non-zero exit / failed full-track scan -> vfrScanIncomplete=True & confirmation required
    with patch("sr_gui.infra.video_pipeline._stream_scan_vfr_packets", return_value=(None, False)):
        info_err = vp.probe_video(ff, vfr_mkv, ffprobe_path=fp)
        assert info_err.get("vfrScanIncomplete") is True
        with pytest.raises(vp.VfrConfirmationRequiredError):
            vp.upscale_video_segmented(
                ff,
                vfr_mkv,
                tmp_path / "out_err.mkv",
                tmp_path / "work_err",
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                preprobed_info=info_err,
                sr_module=_PassthroughSrModule(),
            )

    # 3. Normal completed scan: VFR detected cleanly, CFR control passes without incomplete flag
    info_vfr = vp.probe_video(ff, vfr_mkv, ffprobe_path=fp)
    assert info_vfr["isVfr"] is True and info_vfr.get("vfrScanIncomplete") is False
    info_cfr = vp.probe_video(ff, cfr_mkv, ffprobe_path=fp)
    assert info_cfr["isVfr"] is False and info_cfr.get("vfrScanIncomplete") is False


def test_real_ffmpeg_v9_01_batch_runner_pause_and_cancel_during_probing(tmp_path: Path) -> None:
    """V9-01: VideoBatchRunner pause/cancel during PROBING aborts without running inference."""
    import threading

    from sr_gui.core.config_store import ConfigStore
    from sr_gui.core.video_runner import VideoBatchRunner
    from sr_gui.domain.jobs import FfmpegCapabilities, VideoTaskParams, VideoTaskStatus
    from sr_gui.domain.models import EngineInitConfig
    from sr_gui.infra.job_repository import JobRepository
    from sr_gui.infra.media_gateway import MediaCodecGateway
    from sr_gui.infra.paths import AppPaths
    from sr_gui.infra.sr_adapter import SrEngineAdapter

    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    src = tmp_path / "src_v901.mp4"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ]
    )

    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "vwork",
        resources_dir=tmp_path / "res",
    )
    paths.ensure_dirs()
    cfg = ConfigStore(paths)
    repo = JobRepository(tmp_path / "jobs.db")

    class _MockRealSr(_PassthroughSrModule):
        HAS_SYNC_STOP = True

        def init(self) -> int:
            return 0

        def getGpuInfo(self) -> list[str]:  # noqa: N802
            return ["MockGPU"]

        def getCpuCoreNum(self) -> int:  # noqa: N802
            return 4

        def setThreadNum(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setModelPath(self, *_a: Any) -> None:  # noqa: N802
            pass

        def initSet(self, *_a: Any, **_kw: Any) -> int:  # noqa: N802
            return 0

        def setModelCacheSize(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setWebpQuality(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setAutoTransform(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setRealcuganSyncgap(self, *_a: Any) -> int:  # noqa: N802
            return 0

        def stop(self, wait: bool = True) -> int:
            del wait
            return 0

    sr_mod = _MockRealSr()
    adapter = SrEngineAdapter(sr_module=sr_mod, video_module=vp)
    adapter.initialize(EngineInitConfig(gpu_id=0))
    gateway = MediaCodecGateway(sr_module=sr_mod, video_module=vp)
    runner = VideoBatchRunner(
        repo,
        adapter,
        gateway,
        cfg,
        disk_usage_fn=lambda _p: 100 * 1024**3,
        same_partition_fn=lambda _a, _b: True,
    )
    caps = FfmpegCapabilities(available=True, ffmpeg_path=ff, ffprobe_path=fp, version="9.1")
    params = VideoTaskParams(scale=1.0, container="mp4", vcodec="libx264", preset="ultrafast")
    orig_scan = vp._stream_scan_vfr_packets

    try:
        # 1. Pause requested from another thread during full-track VFR scan in PROBING
        out_p = tmp_path / "out_v901_pause.mp4"
        task_p = runner.create_task(
            task_id="v901-pause",
            name="PauseProbe",
            src_path=src,
            dst_path=out_p,
            model_key="builtin:M",
            tta=False,
            params=params,
        )
        # Seed a prior segment in manifest to confirm segments & progress are preserved
        w_p = Path(task_p.work_dir)
        w_p.mkdir(parents=True, exist_ok=True)
        (w_p / "seg_0000.mp4").write_bytes(b"kept-segment")
        (w_p / "manifest.json").write_text(
            json.dumps(
                {
                    "manifest_version": 1,
                    "segments": [{"index": 0, "actual_frames": 30, "status": "done"}],
                }
            ),
            encoding="utf-8",
        )

        saw_abort_cb: list[bool] = []

        def _pause_in_scan(*args: Any, **kwargs: Any) -> tuple[bool | None, bool]:
            saw_abort_cb.append(kwargs.get("should_abort") is not None)
            t = threading.Thread(target=runner.request_pause)
            t.start()
            t.join(timeout=5.0)
            return orig_scan(*args, **kwargs)

        with patch(
            "sr_gui.infra.video_pipeline._stream_scan_vfr_packets", side_effect=_pause_in_scan
        ):
            st_p = runner.run_task(task_p, model_index=1, model_identity="m", ffmpeg_caps=caps)
        assert st_p == VideoTaskStatus.PAUSED
        assert saw_abort_cb == [True]
        assert sr_mod.calls == 0
        assert not out_p.exists()
        assert (w_p / "seg_0000.mp4").read_bytes() == b"kept-segment"
        row_p = repo.get_video_task("v901-pause")
        assert row_p is not None and row_p.done_frames == 30

        # 2. Cancel requested from another thread during PROBING
        out_c = tmp_path / "out_v901_cancel.mp4"
        task_c = runner.create_task(
            task_id="v901-cancel",
            name="CancelProbe",
            src_path=src,
            dst_path=out_c,
            model_key="builtin:M",
            tta=False,
            params=params,
        )

        def _cancel_in_scan(*args: Any, **kwargs: Any) -> tuple[bool | None, bool]:
            assert kwargs.get("should_abort") is not None
            t = threading.Thread(target=runner.request_cancel)
            t.start()
            t.join(timeout=5.0)
            return orig_scan(*args, **kwargs)

        with patch(
            "sr_gui.infra.video_pipeline._stream_scan_vfr_packets", side_effect=_cancel_in_scan
        ):
            st_c = runner.run_task(task_c, model_index=1, model_identity="m", ffmpeg_caps=caps)
        assert st_c == VideoTaskStatus.CANCELLED
        assert sr_mod.calls == 0
        assert not out_c.exists()

        # 3. Subsequent task must NOT inherit stale pause/cancel state and finishes 90 frames
        out_ok = tmp_path / "out_v901_ok.mp4"
        task_ok = runner.create_task(
            task_id="v901-ok",
            name="CleanNext",
            src_path=src,
            dst_path=out_ok,
            model_key="builtin:M",
            tta=False,
            params=params,
        )
        st_ok = runner.run_task(task_ok, model_index=1, model_identity="m", ffmpeg_caps=caps)
        assert st_ok == VideoTaskStatus.COMPLETED
        assert sr_mod.calls == 90
        assert out_ok.is_file()
    finally:
        adapter.stop(wait=True)
        repo.close()


def test_real_ffmpeg_v9_02_single_large_frame_gap_detected_with_cfr_controls(
    tmp_path: Path,
) -> None:
    """V9-02: Single 1s timeline gap triggers VFR confirmation; static/B-frame/NTSC CFR pass."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    def _make_single_gap(name: str) -> Path:
        p = tmp_path / name
        _run_ffmpeg(
            [
                ff,
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=30:duration=10",
                "-vf",
                "select='lt(n,120)+gte(n,150)'",
                "-fps_mode",
                "passthrough",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(p),
            ]
        )
        return p

    gap_mp4 = _make_single_gap("single_gap.mp4")
    gap_mkv = _make_single_gap("single_gap.mkv")

    assert vp.probe_video(ff, gap_mp4, ffprobe_path=fp)["isVfr"] is True
    assert vp.probe_video(ff, gap_mkv, ffprobe_path=fp)["isVfr"] is True

    for gap_src in (gap_mp4, gap_mkv):
        with pytest.raises(vp.VfrConfirmationRequiredError):
            vp.upscale_video_segmented(
                ff,
                gap_src,
                tmp_path / f"out_{gap_src.name}",
                tmp_path / f"work_{gap_src.stem}_{gap_src.suffix.lstrip('.')}",
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )

    # Controls: static CFR (MP4/MKV), B-frame reordered fractional NTSC CFR (MKV)
    static_mp4 = tmp_path / "static_cfr.mp4"
    static_mkv = tmp_path / "static_cfr.mkv"
    ntsc_bf_mkv = tmp_path / "ntsc_bf4_cfr.mkv"
    for p in (static_mp4, static_mkv):
        _run_ffmpeg(
            [
                ff,
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=gray:s=64x48:r=30:d=10",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(p),
            ]
        )
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=30000/1001:duration=10",
            "-c:v",
            "libx264",
            "-bf",
            "4",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(ntsc_bf_mkv),
        ]
    )

    assert vp.probe_video(ff, static_mp4, ffprobe_path=fp)["isVfr"] is False
    assert vp.probe_video(ff, static_mkv, ffprobe_path=fp)["isVfr"] is False
    assert vp.probe_video(ff, ntsc_bf_mkv, ffprobe_path=fp)["isVfr"] is False


def test_real_ffmpeg_v9_02_edge_single_gaps_head_mid_and_tail_detected(tmp_path: Path) -> None:
    """V9-02 edge positions: single 1s gap at first, penultimate, and last interval detected."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    gap_ranges = [
        ("first", 1, 30),
        ("mid", 120, 149),
        ("penultimate", 268, 297),
        ("last", 269, 298),
    ]
    for label, drop_start, drop_end in gap_ranges:
        select_expr = f"lt(n,{drop_start})+gt(n,{drop_end})"
        for ext in ("mp4", "mkv"):
            sample = tmp_path / f"gap_{label}.{ext}"
            _run_ffmpeg(
                [
                    ff,
                    "-hide_banner",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=64x48:rate=30:duration=10",
                    "-vf",
                    f"select='{select_expr}'",
                    "-fps_mode",
                    "passthrough",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    str(sample),
                ]
            )
            info = vp.probe_video(ff, sample, ffprobe_path=fp)
            assert info["isVfr"] is True, f"Missed {label} single gap in {ext}"
            with pytest.raises(vp.VfrConfirmationRequiredError):
                vp.upscale_video_segmented(
                    ff,
                    sample,
                    tmp_path / f"out_{label}.{ext}",
                    tmp_path / f"work_{label}_{ext}",
                    1,
                    encode=vp.VideoEncodeConfig(
                        scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                    ),
                    ffprobe_path=fp,
                    preprobed_info=info,
                    sr_module=_PassthroughSrModule(),
                )


def test_real_ffmpeg_v10_01_bframe_avi_exact_frame_count_audio_sync_and_resume(
    tmp_path: Path,
) -> None:
    """V10-01: B-frame H.264 AVI must decode 120 exact frames without head dupes & resume clean."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    class _CaptureSrModule(_PassthroughSrModule):
        def __init__(self) -> None:
            super().__init__()
            self.captured: list[bytes] = []

        def processRaw(  # noqa: N802
            self,
            raw_data: bytes | bytearray,
            width: int,
            height: int,
            channels: int,
            model_index: int,
            **kwargs: Any,
        ) -> dict[str, Any]:
            self.captured.append(bytes(raw_data))
            return super().processRaw(raw_data, width, height, channels, model_index, **kwargs)

    avi_bf0 = tmp_path / "bf0.avi"
    avi_bf2 = tmp_path / "bf2.avi"
    avi_bf2_audio = tmp_path / "bf2_audio.avi"
    for target, bf, with_audio in (
        (avi_bf0, 0, False),
        (avi_bf2, 2, False),
        (avi_bf2_audio, 2, True),
    ):
        cmd = [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=4",
        ]
        if with_audio:
            cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=4"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-bf",
                str(bf),
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if with_audio:
            cmd.extend(["-c:a", "aac"])
        cmd.append(str(target))
        _run_ffmpeg(cmd)

    # 1. AVI -bf 0 and AVI -bf 2 both deliver exactly 120 frames with distinct leading frames
    sr_bf0 = _CaptureSrModule()
    res_bf0 = vp.upscale_video_segmented(
        ff,
        avi_bf0,
        tmp_path / "out_bf0.mkv",
        tmp_path / "work_bf0",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=sr_bf0,
    )
    assert res_bf0["frames"] == 120

    sr_bf2 = _CaptureSrModule()
    res_bf2 = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        tmp_path / "out_bf2.mkv",
        tmp_path / "work_bf2",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=sr_bf2,
    )
    assert res_bf2["frames"] == 120
    assert len(sr_bf2.captured) == 120
    assert sr_bf2.captured[0] != sr_bf2.captured[1]
    assert sr_bf2.captured[1] != sr_bf2.captured[2]

    # 2. AVI -bf 2 mid-stream pause at frame 60 and resume: combined RGB frames match continuous
    work_res = tmp_path / "work_bf2_resume"
    out_res = tmp_path / "out_bf2_resume.mkv"
    ctrl = vp.VideoTaskController()
    sr_part1 = _CaptureSrModule()

    def _pause_at_60(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 60:
            ctrl.request_graceful_stop()
        return True

    r1 = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_res,
        work_res,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        progress_callback=_pause_at_60,
        callback_interval=0.0,
        controller=ctrl,
        sr_module=sr_part1,
    )
    assert r1["paused"] is True and r1["frames"] == 60

    sr_part2 = _CaptureSrModule()
    r2 = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_res,
        work_res,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        sr_module=sr_part2,
    )
    assert r2["frames"] == 120
    assert len(sr_part2.captured) == 60
    assert sr_part1.captured + sr_part2.captured == sr_bf2.captured

    # 3. AVI -bf 2 with audio: mux keeps audio aligned at 0 offset (no spurious -itsoffset)
    out_aud = tmp_path / "out_bf2_audio.mkv"
    info_aud = vp.probe_video(ff, avi_bf2_audio, ffprobe_path=fp)
    assert Fraction(info_aud["startTimeStr"]) > 0
    assert Fraction(info_aud.get("muxStartTimeStr") or "0/1") == 0
    res_aud = vp.upscale_video_segmented(
        ff,
        avi_bf2_audio,
        out_aud,
        tmp_path / "work_bf2_audio",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        preprobed_info=info_aud,
        sr_module=_PassthroughSrModule(),
    )
    assert res_aud["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_aud)) == 120
    probe_aud = json.loads(
        subprocess.run(
            [fp, "-v", "error", "-show_streams", "-of", "json", str(out_aud)],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8")
    )
    audio_sts = [s for s in probe_aud["streams"] if s.get("codec_type") == "audio"]
    assert len(audio_sts) == 1
    assert abs(float(audio_sts[0].get("start_time") or 0.0)) < 0.03


def test_real_ffmpeg_v10_02_task_table_displays_unknown_incomplete_vfr_and_cfr(
    tmp_path: Path,
) -> None:
    """V10-02: Task table & DB must distinguish unknown, incomplete, VFR, and CFR states."""
    import threading

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from sr_gui.core.config_store import ConfigStore
    from sr_gui.core.video_runner import VideoBatchRunner
    from sr_gui.domain.jobs import (
        FfmpegCapabilities,
        VideoFrameRateStatus,
        VideoTaskParams,
        VideoTaskStatus,
    )
    from sr_gui.domain.models import EngineInitConfig
    from sr_gui.infra.job_repository import JobRepository
    from sr_gui.infra.media_gateway import MediaCodecGateway
    from sr_gui.infra.paths import AppPaths
    from sr_gui.infra.sr_adapter import SrEngineAdapter
    from sr_gui.ui.models.task_table_models import VideoTaskTableModel

    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG
    if QApplication.instance() is None:
        QApplication([])

    select_expr = "lt(n,180)+gt(n,239)+between(n,180,239)*eq(mod(n-180,2),0)"
    vfr_mkv = tmp_path / "v1002_vfr.mkv"
    cfr_mkv = tmp_path / "v1002_cfr.mkv"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=30:d=30",
            "-vf",
            f"select='{select_expr}'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(vfr_mkv),
        ]
    )
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x48:r=30:d=1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(cfr_mkv),
        ]
    )

    paths = AppPaths(
        config_dir=tmp_path / "cfg",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "vwork",
        resources_dir=tmp_path / "res",
    )
    paths.ensure_dirs()
    cfg = ConfigStore(paths)
    db_path = tmp_path / "jobs.db"
    repo = JobRepository(db_path)

    class _MockSr(_PassthroughSrModule):
        HAS_SYNC_STOP = True

        def init(self) -> int:
            return 0

        def getGpuInfo(self) -> list[str]:  # noqa: N802
            return ["MockGPU"]

        def getCpuCoreNum(self) -> int:  # noqa: N802
            return 4

        def setThreadNum(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setModelPath(self, *_a: Any) -> None:  # noqa: N802
            pass

        def initSet(self, *_a: Any, **_kw: Any) -> int:  # noqa: N802
            return 0

        def setModelCacheSize(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setWebpQuality(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setAutoTransform(self, *_a: Any) -> None:  # noqa: N802
            pass

        def setRealcuganSyncgap(self, *_a: Any) -> int:  # noqa: N802
            return 0

        def stop(self, wait: bool = True) -> int:
            del wait
            return 0

    sr_mod = _MockSr()
    adapter = SrEngineAdapter(sr_module=sr_mod, video_module=vp)
    adapter.initialize(EngineInitConfig(gpu_id=0))
    gateway = MediaCodecGateway(sr_module=sr_mod, video_module=vp)
    runner = VideoBatchRunner(
        repo,
        adapter,
        gateway,
        cfg,
        disk_usage_fn=lambda _p: 100 * 1024**3,
        same_partition_fn=lambda _a, _b: True,
    )
    caps = FfmpegCapabilities(available=True, ffmpeg_path=ff, ffprobe_path=fp, version="9.1")
    params = VideoTaskParams(scale=1.0, container="mkv", vcodec="libx264", preset="ultrafast")
    model = VideoTaskTableModel()

    def _cell_vfr(task_id: str, repo_inst: JobRepository) -> str:
        t = repo_inst.get_video_task(task_id)
        assert t is not None
        model.set_tasks([t])
        return str(model.data(model.index(0, 5), Qt.ItemDataRole.DisplayRole))

    try:
        # 1. Newly queued (unprobed) & paused-during-probing -> "未知" (NOT "CFR")
        t_abort = runner.create_task(
            task_id="v1002-abort",
            name="AbortProbe",
            src_path=vfr_mkv,
            dst_path=tmp_path / "out_abort.mkv",
            model_key="builtin:M",
            tta=False,
            params=params,
        )
        assert _cell_vfr("v1002-abort", repo) == "未知"

        orig_scan = vp._stream_scan_vfr_packets

        def _pause_on_scan(*args: Any, **kwargs: Any) -> tuple[bool | None, bool]:
            th = threading.Thread(target=runner.request_pause)
            th.start()
            th.join(timeout=5.0)
            return orig_scan(*args, **kwargs)

        with patch(
            "sr_gui.infra.video_pipeline._stream_scan_vfr_packets", side_effect=_pause_on_scan
        ):
            assert (
                runner.run_task(t_abort, model_index=1, model_identity="m", ffmpeg_caps=caps)
                == VideoTaskStatus.PAUSED
            )
        assert _cell_vfr("v1002-abort", repo) == "未知"

        # 2. Scan timeout -> PAUSED + vfr_status=INCOMPLETE -> table displays "未完成" (persisted!)
        t_to = runner.create_task(
            task_id="v1002-timeout",
            name="TimeoutScan",
            src_path=vfr_mkv,
            dst_path=tmp_path / "out_timeout.mkv",
            model_key="builtin:M",
            tta=False,
            params=params,
        )
        with patch(
            "sr_gui.infra.video_pipeline._stream_scan_vfr_packets", return_value=(None, False)
        ):
            assert (
                runner.run_task(t_to, model_index=1, model_identity="m", ffmpeg_caps=caps)
                == VideoTaskStatus.PAUSED
            )
        reloaded_repo = JobRepository(db_path)
        try:
            reloaded_to = reloaded_repo.get_video_task("v1002-timeout")
            assert reloaded_to is not None
            assert reloaded_to.vfr_status == VideoFrameRateStatus.INCOMPLETE
            assert _cell_vfr("v1002-timeout", reloaded_repo) == "未完成"
        finally:
            reloaded_repo.close()

        # 3. Retry scan normally -> detects VFR, updates persisted status & table to "VFR"
        t_retry = repo.get_video_task("v1002-timeout")
        assert t_retry is not None
        assert (
            runner.run_task(t_retry, model_index=1, model_identity="m", ffmpeg_caps=caps)
            == VideoTaskStatus.PAUSED
        )
        assert _cell_vfr("v1002-timeout", repo) == "VFR"

        # 4. Normal CFR control -> COMPLETED + "CFR"
        t_cfr = runner.create_task(
            task_id="v1002-cfr",
            name="CfrControl",
            src_path=cfr_mkv,
            dst_path=tmp_path / "out_cfr.mkv",
            model_key="builtin:M",
            tta=False,
            params=params,
        )
        assert (
            runner.run_task(t_cfr, model_index=1, model_identity="m", ffmpeg_caps=caps)
            == VideoTaskStatus.COMPLETED
        )
        assert _cell_vfr("v1002-cfr", repo) == "CFR"
    finally:
        adapter.stop(wait=True)
        repo.close()


def test_real_ffmpeg_v10_01_and_v11_01_avi_scan_timeout_and_manifest_start_time_mismatch(
    tmp_path: Path,
) -> None:
    """V10-01 timeout + V11-01: AVI start_time resolves despite VFR timeout; mismatch blocks."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    avi_bf2 = tmp_path / "bf2_v11.avi"
    _run_ffmpeg(
        [
            ff,
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=4",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(avi_bf2),
        ]
    )

    # 1. V10-01 timeout: VFR full-track scan times out, yet AVI decode start_time is still 1/15!
    orig_scan = vp._stream_scan_vfr_packets

    def _timeout_scan(*args: Any, **kwargs: Any) -> tuple[bool | None, bool]:
        kwargs["timeout"] = 0.0001
        return orig_scan(*args, **kwargs)

    with patch("sr_gui.infra.video_pipeline._stream_scan_vfr_packets", side_effect=_timeout_scan):
        info_to = vp.probe_video(ff, avi_bf2, ffprobe_path=fp)
    assert info_to.get("vfrScanIncomplete") is True
    assert Fraction(info_to["startTimeStr"]) == Fraction(1, 15)
    assert Fraction(info_to.get("muxStartTimeStr") or "0/1") == 0

    # Unconfirmed run is blocked due to incomplete scan
    with pytest.raises(vp.VfrConfirmationRequiredError):
        vp.upscale_video_segmented(
            ff,
            avi_bf2,
            tmp_path / "out_unconfirmed.mkv",
            tmp_path / "work_unconfirmed",
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            ffprobe_path=fp,
            preprobed_info=info_to,
            sr_module=_PassthroughSrModule(),
        )

    # Confirmed run delivers exact 120 frames (4s), NOT 122 frames
    out_to_ok = tmp_path / "out_to_ok.mkv"
    res_to_ok = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_to_ok,
        tmp_path / "work_to_ok",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(allow_vfr_to_cfr=True),
        ffprobe_path=fp,
        preprobed_info=info_to,
        sr_module=_PassthroughSrModule(),
    )
    assert res_to_ok["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_to_ok)) == 120

    # 2. V11-01: Manifest from stale start_time="0/1" vs new probe "1/15" must block reuse
    work_stale = tmp_path / "work_stale_start"
    out_stale = tmp_path / "out_stale.mkv"
    stale_info = dict(info_to)
    stale_info["startTimeStr"] = "0/1"
    stale_info["vfrScanIncomplete"] = False
    ctrl = vp.VideoTaskController()

    def _pause_60(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 60:
            ctrl.request_graceful_stop()
        return True

    r_stale = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_stale,
        work_stale,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        preprobed_info=stale_info,  # type: ignore[arg-type]
        progress_callback=_pause_60,
        callback_interval=0.0,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert r_stale["paused"] is True
    assert (
        json.loads((work_stale / "manifest.json").read_text(encoding="utf-8"))["start_time"]
        == "0/1"
    )

    # Resume with fresh normal probe (startTimeStr="1/15") must refuse to silently reuse old start
    with pytest.raises(
        vp.ManifestMismatchError,
        match=r"start_time changed.*0/1.*1/15.*recompute required from segment 0",
    ):
        vp.upscale_video_segmented(
            ff,
            avi_bf2,
            out_stale,
            work_stale,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert not out_stale.exists()
    assert (work_stale / "seg_0000.mkv").is_file()

    # 3. Normal-to-normal resume (both 1/15) succeeds and delivers exact 120 frames
    work_norm = tmp_path / "work_norm_start"
    out_norm = tmp_path / "out_norm.mkv"
    ctrl2 = vp.VideoTaskController()

    def _pause_60_norm(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 60:
            ctrl2.request_graceful_stop()
        return True

    r_n1 = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_norm,
        work_norm,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        progress_callback=_pause_60_norm,
        callback_interval=0.0,
        controller=ctrl2,
        sr_module=_PassthroughSrModule(),
    )
    assert r_n1["paused"] is True and r_n1["frames"] == 60
    r_n2 = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_norm,
        work_norm,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert r_n2["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_norm)) == 120


def test_v12_avi_decode_start_probe_failures_and_controls(
    tmp_path: Path,
) -> None:
    """V10-01 follow-up: B-frame AVI missing-PTS probe failures must error, not fall back to 0."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG
    avi_bf2 = tmp_path / "src_bf2.avi"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "pcm_s16le",
            str(avi_bf2),
        ]
    )

    # Baseline without injected faults resolves 1/15s decode start and 0/1 mux start.
    info_ok = vp.probe_video(ff, avi_bf2, ffprobe_path=fp)
    assert Fraction(info_ok["startTimeStr"]) == Fraction(1, 15)
    assert Fraction(info_ok.get("muxStartTimeStr") or "0/1") == 0

    orig_run_json = vp._run_ffprobe_json

    def _inject_probe_fault(
        mode: str,
    ) -> Any:
        def _fake_run_json(cmd: list[str], **kwargs: Any) -> tuple[int, bytes, bytes]:
            cmd_str = " ".join(cmd)
            if "packet=pts_time" in cmd_str:
                if mode == "pkt_timeout":
                    raise subprocess.TimeoutExpired(cmd, 1.0)
                if mode == "pkt_rc1":
                    return 1, b"", b"simulated packet probe failure"
                if mode == "pkt_bad_json":
                    return 0, b"{not-json", b""
                if mode == "pkt_empty":
                    return 0, b'{"packets": []}', b""
            if "frame=best_effort_timestamp" in cmd_str:
                if mode == "fr_timeout":
                    raise subprocess.TimeoutExpired(cmd, 1.0)
                if mode == "fr_empty":
                    return 0, b'{"frames": []}', b""
                if mode == "fr_bad_json":
                    return 0, b"{not-json", b""
                if mode == "fr_no_ts":
                    return 0, b'{"frames": [{"pts": "N/A"}]}', b""
            return orig_run_json(cmd, **kwargs)

        return _fake_run_json

    for fault_mode in (
        "pkt_timeout",
        "pkt_rc1",
        "pkt_bad_json",
        "pkt_empty",
        "fr_timeout",
        "fr_empty",
        "fr_bad_json",
        "fr_no_ts",
    ):
        with (
            patch(
                "sr_gui.infra.video_pipeline._run_ffprobe_json",
                side_effect=_inject_probe_fault(fault_mode),
            ),
            pytest.raises(RuntimeError),
        ):
            vp.probe_video(ff, avi_bf2, ffprobe_path=fp)

    # Control 1: no-B-frame AVI resolves 0/1 and delivers exact 120 frames.
    avi_bf0 = tmp_path / "src_bf0.avi"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=4",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            str(avi_bf0),
        ]
    )
    info_bf0 = vp.probe_video(ff, avi_bf0, ffprobe_path=fp)
    assert Fraction(info_bf0["startTimeStr"]) == 0
    out_bf0 = tmp_path / "out_bf0.mkv"
    res_bf0 = vp.upscale_video_segmented(
        ff,
        avi_bf0,
        out_bf0,
        tmp_path / "work_bf0",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_bf0["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_bf0)) == 120

    # Control 2: B-frame MP4 with real A/V start offset (video delayed +0.5s) preserves real offset
    # even when full-track VFR scan returns pkt_vfr=None.
    mp4_offset = tmp_path / "src_av_offset.mp4"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-itsoffset",
            "0.5",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2.5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            str(mp4_offset),
        ]
    )
    with patch(
        "sr_gui.infra.video_pipeline._detect_vfr_from_packets",
        return_value=(None, True),
    ):
        info_off = vp.probe_video(ff, mp4_offset, ffprobe_path=fp)
    assert float(Fraction(info_off["startTimeStr"])) == pytest.approx(0.5, abs=0.05)
    assert info_off["startTimeStr"] == info_off["muxStartTimeStr"]


def test_v12_manifest_fps_mismatch_invalid_and_equivalent_fraction(
    tmp_path: Path,
) -> None:
    """V12-01: Resume validates manifest fps numerically against plan, rejecting bad/mismatched."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG
    src_mp4 = tmp_path / "src_25fps.mp4"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=25:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            str(src_mp4),
        ]
    )

    work_dir = tmp_path / "work_25fps"
    out_mkv = tmp_path / "out_25fps.mkv"
    ctrl = vp.VideoTaskController()

    def _pause_50(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 50:
            ctrl.request_graceful_stop()
        return True

    r1 = vp.upscale_video_segmented(
        ff,
        src_mp4,
        out_mkv,
        work_dir,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=50),
        ffprobe_path=fp,
        progress_callback=_pause_50,
        callback_interval=0.0,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert r1["paused"] is True
    assert r1["frames"] == 50
    manifest_path = work_dir / "manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert orig_manifest["fps_num"] == 25 and orig_manifest["fps_den"] == 1
    assert (work_dir / "seg_0000.mkv").is_file()

    # 1. Mismatched fps (50/1 vs 25/1) and invalid/missing fields must all raise
    # ManifestMismatchError, preserve segments, and never publish output.
    bad_mutations: list[dict[str, Any]] = [
        {"fps_num": 50, "fps_den": 1},
        {"fps_num": 0, "fps_den": 1},
        {"fps_num": 25, "fps_den": 0},
        {"fps_num": -25, "fps_den": 1},
        {"fps_num": 25, "fps_den": -1},
        {"fps_num": True, "fps_den": 1},
        {"fps_num": 25.5, "fps_den": 1},
        {"fps_num": "not_int", "fps_den": 1},
        {"fps_num": None, "fps_den": 1},
    ]
    for mut in bad_mutations:
        tampered = dict(orig_manifest)
        tampered.update(mut)
        manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(vp.ManifestMismatchError):
            vp.upscale_video_segmented(
                ff,
                src_mp4,
                out_mkv,
                work_dir,
                1,
                encode=vp.VideoEncodeConfig(
                    scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"
                ),
                segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=50),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )
        assert not out_mkv.exists()
        assert (work_dir / "seg_0000.mkv").is_file()

    # Missing fps_num key entirely also raises ManifestMismatchError.
    missing_key = dict(orig_manifest)
    missing_key.pop("fps_num")
    manifest_path.write_text(json.dumps(missing_key), encoding="utf-8")
    with pytest.raises(vp.ManifestMismatchError):
        vp.upscale_video_segmented(
            ff,
            src_mp4,
            out_mkv,
            work_dir,
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
            segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=50),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert not out_mkv.exists()
    assert (work_dir / "seg_0000.mkv").is_file()

    # 2. Numerically equivalent fraction (50/2 == 25/1) must succeed and deliver 100 frames.
    equiv_manifest = dict(orig_manifest)
    equiv_manifest["fps_num"] = 50
    equiv_manifest["fps_den"] = 2
    manifest_path.write_text(json.dumps(equiv_manifest), encoding="utf-8")
    r2 = vp.upscale_video_segmented(
        ff,
        src_mp4,
        out_mkv,
        work_dir,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=50),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert r2["frames"] == 100
    assert vp._probe_segment_frame_count(fp, str(out_mkv)) == 100


def _decode_rgb24_frames(ff: str, path: Path, width: int, height: int) -> list[bytes]:
    proc = subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    frame_bytes = width * height * 3
    raw = proc.stdout
    assert len(raw) % frame_bytes == 0
    return [raw[i : i + frame_bytes] for i in range(0, len(raw), frame_bytes)]


def test_v13_mpeg4_avi_partial_missing_pts_and_controls(tmp_path: Path) -> None:
    """V13-01: MPEG-4 Part 2 AVI with partial missing PTS aligns frame 0 without duplicating it."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    # 1. MPEG-4 Part 2 AVI (-bf 2) with PCM audio: leading I/P packets lack PTS while B packets
    # carry PTS (pkt_vfr resolves False, yet frame 0 sits at 1/30s).
    mpeg4_bf2_avi = tmp_path / "mpeg4_bf2_audio.avi"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            "-q:v",
            "5",
            "-c:a",
            "pcm_s16le",
            str(mpeg4_bf2_avi),
        ]
    )
    info_bf2 = vp.probe_video(ff, mpeg4_bf2_avi, ffprobe_path=fp)
    assert info_bf2["isVfr"] is False
    assert Fraction(info_bf2["startTimeStr"]) == Fraction(1, 30)
    assert Fraction(info_bf2.get("muxStartTimeStr") or "0/1") == 0

    out_cont = tmp_path / "out_mpeg4_bf2_cont.mkv"
    res_cont = vp.upscale_video_segmented(
        ff,
        mpeg4_bf2_avi,
        out_cont,
        tmp_path / "work_mpeg4_bf2_cont",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_cont["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_cont)) == 120
    cont_frames = _decode_rgb24_frames(ff, out_cont, 128, 96)
    assert len(cont_frames) == 120
    # Frame 0 must NOT be duplicated into frame 1.
    assert cont_frames[0] != cont_frames[1]
    # Audio stream preserved with ~4.0s duration and 0s alignment.
    out_meta = json.loads(
        subprocess.check_output(
            [
                fp,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,start_time:format=duration",
                "-of",
                "json",
                str(out_cont),
            ]
        )
    )
    streams_by_type = {s["codec_type"]: s for s in out_meta["streams"]}
    assert "video" in streams_by_type and "audio" in streams_by_type
    assert float(out_meta["format"]["duration"]) == pytest.approx(4.0, abs=0.05)
    assert float(streams_by_type["video"].get("start_time") or 0.0) == pytest.approx(0.0, abs=0.02)
    assert float(streams_by_type["audio"].get("start_time") or 0.0) == pytest.approx(0.0, abs=0.02)

    # Pause & resume on the same MPEG-4 Part 2 AVI must match continuous output byte-for-byte.
    work_res = tmp_path / "work_mpeg4_bf2_resume"
    out_res = tmp_path / "out_mpeg4_bf2_resume.mkv"
    ctrl = vp.VideoTaskController()

    def _pause_60(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 60:
            ctrl.request_graceful_stop()
        return True

    r_p1 = vp.upscale_video_segmented(
        ff,
        mpeg4_bf2_avi,
        out_res,
        work_res,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        progress_callback=_pause_60,
        callback_interval=0.0,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert r_p1["paused"] is True and r_p1["frames"] == 60
    r_p2 = vp.upscale_video_segmented(
        ff,
        mpeg4_bf2_avi,
        out_res,
        work_res,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert r_p2["frames"] == 120
    res_frames = _decode_rgb24_frames(ff, out_res, 128, 96)
    assert res_frames == cont_frames

    # 2. Controls: MPEG-4 AVI (-bf 0) and MPEG-4 MP4 (-bf 2) both keep start_time=0 and 120 frames.
    mpeg4_bf0_avi = tmp_path / "mpeg4_bf0.avi"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30:duration=4",
            "-c:v",
            "mpeg4",
            "-bf",
            "0",
            "-q:v",
            "5",
            str(mpeg4_bf0_avi),
        ]
    )
    info_bf0 = vp.probe_video(ff, mpeg4_bf0_avi, ffprobe_path=fp)
    assert Fraction(info_bf0["startTimeStr"]) == 0
    out_bf0 = tmp_path / "out_mpeg4_bf0.mkv"
    res_bf0 = vp.upscale_video_segmented(
        ff,
        mpeg4_bf0_avi,
        out_bf0,
        tmp_path / "work_mpeg4_bf0",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_bf0["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_bf0)) == 120

    mpeg4_bf2_mp4 = tmp_path / "mpeg4_bf2.mp4"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30:duration=4",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            "-q:v",
            "5",
            str(mpeg4_bf2_mp4),
        ]
    )
    info_mp4 = vp.probe_video(ff, mpeg4_bf2_mp4, ffprobe_path=fp)
    assert Fraction(info_mp4["startTimeStr"]) == 0
    out_mp4 = tmp_path / "out_mpeg4_bf2_mp4.mkv"
    res_mp4 = vp.upscale_video_segmented(
        ff,
        mpeg4_bf2_mp4,
        out_mp4,
        tmp_path / "work_mpeg4_bf2_mp4",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=23, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_mp4["frames"] == 120
    assert vp._probe_segment_frame_count(fp, str(out_mp4)) == 120

    # 3. Control: Real A/V start offset in B-frame MP4 (normal probe, no mocks) is preserved.
    mp4_offset = tmp_path / "mpeg4_av_offset.mp4"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-itsoffset",
            "0.5",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2.5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            str(mp4_offset),
        ]
    )
    info_off = vp.probe_video(ff, mp4_offset, ffprobe_path=fp)
    assert float(Fraction(info_off["startTimeStr"])) == pytest.approx(0.5, abs=0.05)
    assert info_off["startTimeStr"] == info_off["muxStartTimeStr"]


def test_v13_first_frame_missing_timestamp_never_uses_second_frame(tmp_path: Path) -> None:
    """V13-02: Missing frame-0 timestamp must re-verify and fail closed, never borrow frame 1."""
    assert _REAL_FFMPEG is not None
    ff, fp = _REAL_FFMPEG

    avi_bf2 = tmp_path / "src_h264_bf2.avi"
    _run_ffmpeg(
        [
            ff,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=4",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-c:a",
            "pcm_s16le",
            str(avi_bf2),
        ]
    )

    # Baseline normal run delivers exact 120 frames and preserves frame 0 + audio alignment.
    out_base = tmp_path / "out_base.mkv"
    res_base = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_base,
        tmp_path / "work_base",
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
        ffprobe_path=fp,
        sr_module=_PassthroughSrModule(),
    )
    assert res_base["frames"] == 120
    base_frames = _decode_rgb24_frames(ff, out_base, 160, 120)
    assert len(base_frames) == 120
    assert base_frames[0] != base_frames[1]

    # Prepare an interrupted work_dir with a committed segment to verify work_dir preservation.
    work_paused = tmp_path / "work_paused_v1302"
    out_paused = tmp_path / "out_paused_v1302.mkv"
    ctrl = vp.VideoTaskController()

    def _pause_60(frames: int, _total: int, _fps: float) -> bool:
        if frames >= 60:
            ctrl.request_graceful_stop()
        return True

    r_pause = vp.upscale_video_segmented(
        ff,
        avi_bf2,
        out_paused,
        work_paused,
        1,
        encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
        segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
        ffprobe_path=fp,
        progress_callback=_pause_60,
        callback_interval=0.0,
        controller=ctrl,
        sr_module=_PassthroughSrModule(),
    )
    assert r_pause["paused"] is True and r_pause["frames"] == 60
    assert (work_paused / "seg_0000.mkv").is_file()

    orig_run_json = vp._run_ffprobe_json
    ts_keys = ("best_effort_timestamp", "best_effort_timestamp_time", "pts", "pts_time")

    def _strip_frame_timestamps(strip_count: int, *, transient_only: bool = False) -> Any:
        calls = 0

        def _fake_run_json(cmd: list[str], **kwargs: Any) -> tuple[int, bytes, bytes]:
            nonlocal calls
            rc, out, err = orig_run_json(cmd, **kwargs)
            if rc == 0 and "frame=best_effort_timestamp" in " ".join(cmd):
                calls += 1
                if not transient_only or calls == 1:
                    payload = json.loads(out.decode("utf-8", errors="replace"))
                    frames = payload.get("frames") or []
                    for idx in range(min(strip_count, len(frames))):
                        if isinstance(frames[idx], dict):
                            for key in ts_keys:
                                frames[idx].pop(key, None)
                    out = json.dumps(payload).encode("utf-8")
            return rc, out, err

        return _fake_run_json

    # Persistent missing frame-0 (strip 1, 2, or 5 records) must fail closed, never borrow frame 1,
    # never deliver 119 frames, and preserve work_dir + committed segments.
    for strip_n, expected_pat in (
        (1, r"index 0.*frame index 1"),
        (2, r"index 0.*frame index 2"),
        (5, r"index 0"),
    ):
        with (
            patch(
                "sr_gui.infra.video_pipeline._run_ffprobe_json",
                side_effect=_strip_frame_timestamps(strip_n),
            ),
            pytest.raises(RuntimeError, match=expected_pat),
        ):
            vp.upscale_video_segmented(
                ff,
                avi_bf2,
                out_paused,
                work_paused,
                1,
                encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
                segment=vp.SegmentConfig(segment_seconds=2.0, max_segment_frames=60),
                ffprobe_path=fp,
                sr_module=_PassthroughSrModule(),
            )
        assert not out_paused.exists()
        assert (work_paused / "manifest.json").is_file()
        assert (work_paused / "seg_0000.mkv").is_file()

    # Transient single-shot frame-0 timestamp loss recovers via re-verification and preserves
    # exact frame 0 content and 120-frame total.
    out_recheck = tmp_path / "out_recheck_ok.mkv"
    with patch(
        "sr_gui.infra.video_pipeline._run_ffprobe_json",
        side_effect=_strip_frame_timestamps(1, transient_only=True),
    ):
        res_recheck = vp.upscale_video_segmented(
            ff,
            avi_bf2,
            out_recheck,
            tmp_path / "work_recheck_ok",
            1,
            encode=vp.VideoEncodeConfig(scale=1.0, vcodec="libx264", crf=0, preset="ultrafast"),
            ffprobe_path=fp,
            sr_module=_PassthroughSrModule(),
        )
    assert res_recheck["frames"] == 120
    recheck_frames = _decode_rgb24_frames(ff, out_recheck, 160, 120)
    assert recheck_frames == base_frames
