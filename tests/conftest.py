# ruff: noqa: N802, N803
from __future__ import annotations

import io
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from sr_gui.domain.models import HttpResponse
from sr_gui.infra.paths import AppPaths


@pytest.fixture()
def tmp_app_paths(tmp_path: Path) -> AppPaths:
    """Provide isolated writable AppPaths rooted under pytest tmp_path."""
    paths = AppPaths(
        config_dir=tmp_path / "config",
        data_dir=tmp_path / "data",
        video_work_dir=tmp_path / "cache" / "video_work",
        resources_dir=Path(__file__).resolve().parents[1] / "resources",
    )
    paths.ensure_dirs()
    return paths


class FakeSrModule:
    """Controllable stand-in for ``sr_vulkan.sr_vulkan`` native extension."""

    HAS_SYNC_STOP = True
    HAS_AVIF_ENCODE = True

    def __init__(
        self,
        *,
        gpus: list[str] | None = None,
        init_rc: int = 0,
        init_set_fail_gpu: bool = False,
        last_error: str = "",
    ) -> None:
        self.gpus = ["NVIDIA GeForce RTX 4090"] if gpus is None else list(gpus)
        self.init_rc = init_rc
        self.init_set_fail_gpu = init_set_fail_gpu
        self.last_error = last_error
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.init_thread_names: list[str] = []
        self.models: list[dict[str, Any]] = [
            {
                "index": 1,
                "ttaIndex": 2,
                "name": "WAIFU2X_CUNET_UP2X",
                "modelDir": "waifu2x",
                "fileName": "scale2.0x_model",
                "engine": "waifu2x",
                "scale": 2,
                "noise": -1,
                "prepadding": -1,
                "isBuiltin": True,
                "isAutoRoute": False,
                "routeTargets": [],
            },
            {
                "index": 3,
                "ttaIndex": 4,
                "name": "MANGAJANAI_AUTO_UP2X",
                "modelDir": "realesrgan",
                "fileName": "",
                "engine": "realesrgan",
                "scale": 2,
                "noise": -1,
                "prepadding": -1,
                "isBuiltin": True,
                "isAutoRoute": True,
                "routeTargets": ["MANGAJANAI_1200P_V1_ESRGAN_UP2X"],
            },
        ]
        self.next_custom_index = 101
        self.process_result: dict[str, Any] | None = {
            "data": b"out-bytes",
            "format": "png",
            "inFormat": "png",
            "inWidth": 16,
            "inHeight": 16,
            "outWidth": 32,
            "outHeight": 32,
            "bitDepth": 8,
            "modelIndex": 1,
            "isAnimated": False,
            "tick": 0.12,
            "decodeTick": 0.01,
            "procTick": 0.09,
            "encodeTick": 0.02,
            "error": "",
            "errorCode": "ok",
        }
        self.decode_raw_result: dict[str, Any] = {
            "data": bytes([10, 20, 30] * (8 * 6)),
            "width": 8,
            "height": 6,
            "channels": 3,
            "origWidth": 16,
            "origHeight": 12,
            "bitDepth": 16,
            "format": "png",
            "error": "",
        }
        self.convert_result: dict[str, Any] | None = {
            "data": b"converted",
            "format": "webp",
            "inFormat": "png",
            "inWidth": 16,
            "inHeight": 16,
            "outWidth": 16,
            "outHeight": 16,
            "bitDepth": 8,
            "modelIndex": -1,
            "isAnimated": False,
            "tick": 0.03,
            "decodeTick": 0.01,
            "procTick": 0.0,
            "encodeTick": 0.02,
            "error": "",
            "errorCode": "ok",
        }
        self.process_raw_result: dict[str, Any] | None = {
            "data": bytes(32 * 32 * 3),
            "error": "",
            "errorCode": "ok",
        }

    def init(self) -> int:
        self.init_thread_names.append(threading.current_thread().name)
        self.calls.append(("init", (), {}))
        return self.init_rc

    def getGpuInfo(self) -> list[str]:
        self.calls.append(("getGpuInfo", (), {}))
        return list(self.gpus)

    def getCpuCoreNum(self) -> int:
        self.calls.append(("getCpuCoreNum", (), {}))
        return 8

    def setThreadNum(self, d: int, p: int, e: int) -> int:
        self.calls.append(("setThreadNum", (d, p, e), {}))
        return 0

    def setModelPath(self, path: str | None = None) -> int:
        # Enforce positional-only contract like CPython extension.
        self.calls.append(("setModelPath", (path,), {}))
        return 0

    def initSet(self, gpuId: int, cpuNum: int = 0, noDefaultPath: int = 0) -> int:
        self.calls.append(("initSet", (gpuId, cpuNum), {"noDefaultPath": noDefaultPath}))
        if self.init_set_fail_gpu and gpuId >= 0:
            return -1
        return 0

    def setModelCacheSize(self, size: int) -> int:
        self.calls.append(("setModelCacheSize", (size,), {}))
        return 0

    def setWebpQuality(self, quality: int) -> int:
        self.calls.append(("setWebpQuality", (quality,), {}))
        return 0

    def setAvifQuality(self, quality: int) -> int:
        self.calls.append(("setAvifQuality", (quality,), {}))
        return 0

    def setAvifSpeed(self, speed: int) -> int:
        self.calls.append(("setAvifSpeed", (speed,), {}))
        return 0

    def setJpegQuality(self, quality: int) -> int:
        self.calls.append(("setJpegQuality", (quality,), {}))
        return 0

    def setJxlQuality(self, quality: int) -> int:
        self.calls.append(("setJxlQuality", (quality,), {}))
        return 0

    def setGifQuality(self, quality: int) -> int:
        self.calls.append(("setGifQuality", (quality,), {}))
        return 0

    def setAutoTransform(self, flag: bool) -> int:
        self.calls.append(("setAutoTransform", (flag,), {}))
        return 0

    def setRealcuganSyncgap(self, syncgap: int) -> int:
        self.calls.append(("setRealcuganSyncgap", (syncgap,), {}))
        if syncgap < 1 or syncgap > 3:
            self.last_error = "realcugan syncgap must be in 1..3"
            return -1
        return 0

    def registerModel(
        self,
        modelName: str,
        modelDir: str,
        scale: int,
        prepadding: int = -1,
        engine: str = "realesrgan",
        noise: int = -1,
        fileName: str = "",
    ) -> int:
        self.calls.append(
            (
                "registerModel",
                (),
                {
                    "modelName": modelName,
                    "modelDir": modelDir,
                    "scale": scale,
                    "prepadding": prepadding,
                    "engine": engine,
                    "noise": noise,
                    "fileName": fileName,
                },
            )
        )
        idx = self.next_custom_index
        self.next_custom_index += 2
        self.models.append(
            {
                "index": idx,
                "ttaIndex": idx + 1,
                "name": modelName,
                "modelDir": modelDir,
                "fileName": fileName,
                "engine": engine,
                "scale": scale,
                "noise": noise,
                "prepadding": prepadding,
                "isBuiltin": False,
                "isAutoRoute": False,
                "routeTargets": [],
            }
        )
        return idx

    def unregisterModel(self, modelIndex: int) -> int:
        self.calls.append(("unregisterModel", (modelIndex,), {}))
        for i, m in enumerate(self.models):
            if m["index"] == modelIndex and not m["isBuiltin"]:
                self.models.pop(i)
                return 0
        return -1

    def getModelList(self) -> list[dict[str, Any]]:
        self.calls.append(("getModelList", (), {}))
        return list(self.models)

    def process(self, data: bytes, modelIndex: int, **kwargs: Any) -> dict[str, Any] | None:
        self.calls.append(("process", (data, modelIndex), dict(kwargs)))
        return self.process_result

    def processRaw(
        self,
        data: bytes,
        width: int,
        height: int,
        channels: int,
        modelIndex: int,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        self.calls.append(("processRaw", (data, width, height, channels, modelIndex), dict(kwargs)))
        return self.process_raw_result

    def decodeRaw(
        self,
        data: bytes,
        maxEdge: int = 0,
        autoTransform: bool | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            ("decodeRaw", (data,), {"maxEdge": maxEdge, "autoTransform": autoTransform})
        )
        return dict(self.decode_raw_result)

    def probe(
        self,
        data: bytes,
        autoTransform: bool | None = None,
    ) -> dict[str, Any]:
        self.calls.append(("probe", (data,), {"autoTransform": autoTransform}))
        try:
            with Image.open(io.BytesIO(data)) as img:
                n_frames = max(1, int(getattr(img, "n_frames", 1)))
                return {
                    "format": (img.format or "").lower(),
                    "width": int(img.width),
                    "height": int(img.height),
                    "origWidth": int(img.width),
                    "origHeight": int(img.height),
                    "isAnimated": n_frames > 1,
                    "frameCount": n_frames,
                    "hasAlpha": "A" in img.mode,
                    "bitDepth": 8,
                    "loopCount": 0,
                    "orientation": 1,
                    "error": "",
                    "errorCode": "ok",
                }
        except Exception:
            return {
                "format": "",
                "width": 0,
                "height": 0,
                "origWidth": 0,
                "origHeight": 0,
                "isAnimated": False,
                "frameCount": 1,
                "hasAlpha": False,
                "bitDepth": 8,
                "loopCount": 1,
                "orientation": 1,
                "error": "",
                "errorCode": "ok",
            }

    def AnimDecoder(
        self,
        data: bytes,
        maxEdge: int = 0,
        maxWidth: int = 0,
        maxHeight: int = 0,
        autoTransform: bool | None = None,
        pixelFormat: str = "bgra",
    ) -> Any:
        self.calls.append(
            (
                "AnimDecoder",
                (data,),
                {
                    "maxEdge": maxEdge,
                    "maxWidth": maxWidth,
                    "maxHeight": maxHeight,
                    "autoTransform": autoTransform,
                    "pixelFormat": pixelFormat,
                },
            )
        )
        return _FakeAnimDecoder(data, max_edge=maxEdge)

    def convert(
        self,
        data: bytes,
        format: str = "",
        width: int = 0,
        height: int = 0,
        autoTransform: bool | None = None,
    ) -> dict[str, Any] | None:
        self.calls.append(
            (
                "convert",
                (data,),
                {
                    "format": format,
                    "width": width,
                    "height": height,
                    "autoTransform": autoTransform,
                },
            )
        )
        return self.convert_result

    def stop(self, wait: bool = False) -> int:
        self.calls.append(("stop", (), {"wait": wait}))
        return 0

    def getLastError(self) -> str:
        return self.last_error


class _FakeAnimDecoder:
    """Minimal Pillow-backed test double implementing ``sr_vulkan.AnimDecoder``."""

    def __init__(self, data: bytes, *, max_edge: int = 0) -> None:
        self._max_edge = int(max_edge)
        self._cursor = 0
        self._closed = False
        self._frames: list[dict[str, Any]] = []
        self.isValid = False
        self.format = ""
        self.width = 0
        self.height = 0
        self.origWidth = 0
        self.origHeight = 0
        self.isAnimated = False
        self.frameCount = 0
        self.loopCount = 0
        self.error = ""
        self.errorCode = "ok"
        try:
            with Image.open(io.BytesIO(data)) as img:
                self.format = (img.format or "").lower()
                self.origWidth = int(img.width)
                self.origHeight = int(img.height)
                n_frames = max(1, int(getattr(img, "n_frames", 1)))
                self.frameCount = n_frames
                self.isAnimated = n_frames > 1
                for idx in range(n_frames):
                    img.seek(idx)
                    rgba = img.convert("RGBA")
                    if self._max_edge > 0 and max(rgba.width, rgba.height) > self._max_edge:
                        scale = self._max_edge / float(max(rgba.width, rgba.height))
                        new_w = max(1, int(round(rgba.width * scale)))
                        new_h = max(1, int(round(rgba.height * scale)))
                        rgba = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    dur = int(round(float(img.info.get("duration", 100) or 100)))
                    self._frames.append(
                        {
                            "data": rgba.tobytes(),
                            "width": rgba.width,
                            "height": rgba.height,
                            "channels": 4,
                            "pixelFormat": "rgba",
                            "durationMs": max(10, dur),
                            "frameIndex": idx,
                            "error": "",
                            "errorCode": "ok",
                        }
                    )
                self.width = self._frames[0]["width"]
                self.height = self._frames[0]["height"]
                self.isValid = True
        except Exception as exc:
            self.error = str(exc)
            self.errorCode = "io_error"

    def nextFrame(self) -> dict[str, Any] | None:
        if self._closed or self._cursor >= len(self._frames):
            return None
        frame = dict(self._frames[self._cursor])
        self._cursor += 1
        return frame

    def reset(self) -> bool:
        if self._closed:
            return False
        self._cursor = 0
        return True

    def close(self) -> None:
        self._closed = True
        self._frames.clear()


class FakeFfprobeNotFoundError(RuntimeError):
    pass


class FakeVfrConfirmationRequiredError(RuntimeError):
    pass


class FakeIncompatibleSubtitleError(RuntimeError):
    pass


class FakeManifestMismatchError(RuntimeError):
    pass


class FakeOutputPathExistsError(FileExistsError):
    pass


class FakeVulkanDeviceLostError(RuntimeError):
    pass


@dataclass(frozen=True)
class FakeVideoEncodeConfig:
    scale: float = 0.0
    width: int = 0
    height: int = 0
    tile_size: int = 0
    bit_depth: str = "auto"
    vcodec: str | None = None
    crf: Any = None
    preset: Any = None
    pix_fmt: str | None = None
    copy_audio: bool = True
    audio_codec: str = "copy"
    copy_subtitles: bool = True
    subtitle_policy: str = "strict"
    hdr_mode: str = "auto"
    even_dimensions: bool = True


@dataclass(frozen=True)
class FakeSegmentConfig:
    segment_seconds: float = 30.0
    max_segment_frames: int = 600
    max_segment_wall_s: float = 120.0
    allow_vfr_to_cfr: bool = False
    allow_overwrite: bool = False
    resume: bool = True
    model_identity: str | None = None


class FakeVideoTaskController:
    def __init__(self) -> None:
        self._cancelled = False
        self._graceful = False

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def is_graceful_stop(self) -> bool:
        return self._graceful

    def cancel(self) -> None:
        self._cancelled = True

    def request_graceful_stop(self) -> None:
        self._graceful = True


class FakeVideoModule:
    FfprobeNotFoundError = FakeFfprobeNotFoundError
    VfrConfirmationRequiredError = FakeVfrConfirmationRequiredError
    IncompatibleSubtitleError = FakeIncompatibleSubtitleError
    ManifestMismatchError = FakeManifestMismatchError
    OutputPathExistsError = FakeOutputPathExistsError
    VulkanDeviceLostError = FakeVulkanDeviceLostError
    VideoEncodeConfig = FakeVideoEncodeConfig
    SegmentConfig = FakeSegmentConfig
    VideoTaskController = FakeVideoTaskController

    def __init__(self) -> None:
        self.raise_on_probe: Exception | None = None
        self.raise_on_upscale: Exception | None = None
        self.last_upscale_kwargs: dict[str, Any] | None = None

    def probe_ffmpeg_capabilities(self, ffmpeg_dir_or_path: str | None = None) -> dict[str, Any]:
        return {
            "available": True,
            "ffmpegPath": "ffmpeg",
            "ffprobePath": "ffprobe",
            "version": "7.0",
            "hwEncoders": ["hevc_nvenc"],
            "hasZscale": True,
            "error": "",
        }

    def probe_video(
        self,
        ffmpeg_path: str,
        input_path: str,
        ffprobe_path: str | None = None,
        *,
        should_abort: Any = None,
    ) -> dict[str, Any]:
        del should_abort
        if self.raise_on_probe is not None:
            raise self.raise_on_probe
        return {
            "width": 1920,
            "height": 1080,
            "fps": 24.0,
            "fpsStr": "24/1",
            "rFpsStr": "24/1",
            "startTimeStr": "0/1",
            "totalFrames": 240,
            "duration": 10.0,
            "pixFmt": "yuv420p",
            "bitDepth": 8,
            "colorPrimaries": "bt709",
            "colorTrc": "bt709",
            "colorSpace": "bt709",
            "colorRange": "tv",
            "isHdr": False,
            "hdrMasterDisplay": "",
            "hdrMaxCll": "",
            "isVfr": False,
            "hasAudio": True,
            "hasSubtitles": False,
            "subtitleStreams": [],
            "rotation": 0,
            "usedFfprobe": True,
        }

    def upscale_video_segmented(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.last_upscale_kwargs = {"args": args, "kwargs": kwargs}
        if self.raise_on_upscale is not None:
            raise self.raise_on_upscale
        status_cb = kwargs.get("status_callback")
        if status_cb is not None:
            status_cb(
                {
                    "stage": "upscaling",
                    "frames": 60,
                    "totalFrames": 240,
                    "percent": 25.0,
                    "fps": 10.0,
                    "avgFps": 10.0,
                    "elapsed": 6.0,
                    "pausedTime": 0.0,
                    "eta": 18.0,
                    "paused": False,
                    "procTick": 5.0,
                    "segmentIndex": 0,
                    "totalSegments": 4,
                }
            )
        seg_cb = kwargs.get("on_segment_committed")
        if seg_cb is not None:
            seg_cb(
                {
                    "index": 0,
                    "startFrame": 0,
                    "actualFrames": 60,
                    "filePath": "seg_0000.mkv",
                    "bytes": 1024,
                    "isFinal": True,
                    "elapsed": 6.0,
                }
            )
        return {
            "outputPath": args[2],
            "frames": 240,
            "totalFrames": 240,
            "inWidth": 1920,
            "inHeight": 1080,
            "outWidth": 3840,
            "outHeight": 2160,
            "inBitDepth": 8,
            "procBitDepth": 8,
            "outPixFmt": "yuv420p",
            "vcodec": "libx264",
            "fps": 24.0,
            "tick": 10.0,
            "pausedTime": 0.0,
            "procTick": 8.0,
            "avgFps": 24.0,
            "cancelled": False,
            "paused": False,
        }


class FakeHttpTransport:
    """Simple programmable HttpTransport for future UpdateChecker tests."""

    def __init__(self, response: HttpResponse) -> None:
        self.response = response
        self.requests: list[tuple[str, dict[str, str] | None, float]] = []

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 10.0,
    ) -> HttpResponse:
        self.requests.append((url, headers, timeout_s))
        return self.response


def make_png_bytes(
    width: int = 16, height: int = 12, color: tuple[int, int, int] = (200, 50, 80)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def make_exif_rotated_jpeg_bytes(width: int = 20, height: int = 10, orientation: int = 6) -> bytes:
    img = Image.new("RGB", (width, height), (10, 120, 220))
    exif = Image.Exif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def make_16bit_png_header_bytes() -> bytes:
    # Minimal PNG signature + IHDR chunk header with bit depth = 16.
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\r"
        + b"IHDR"
        + b"\x00\x00\x00\x04"
        + b"\x00\x00\x00\x04"
        + b"\x10\x02\x00\x00\x00"
    )


def make_animated_gif_bytes(
    *,
    frames: int = 5,
    size: tuple[int, int] = (32, 24),
    duration_ms: int = 60,
) -> bytes:
    images = [Image.new("RGB", size, ((i * 50) % 255, (i * 80) % 255, 100)) for i in range(frames)]
    buf = io.BytesIO()
    images[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )
    return buf.getvalue()


def make_animated_webp_bytes(
    *,
    frames: int = 4,
    size: tuple[int, int] = (24, 24),
    duration_ms: int = 50,
) -> bytes:
    images = [
        Image.new("RGBA", size, ((i * 60) % 255, 120, (255 - i * 40) % 255, 255))
        for i in range(frames)
    ]
    buf = io.BytesIO()
    images[0].save(
        buf,
        format="WEBP",
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
    )
    return buf.getvalue()
