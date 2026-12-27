"""QtMultimedia ``QAudioSink`` adapter implementing ``AudioSinkProtocol`` safely."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QIODevice, QObject

from sr_gui.domain.compare import AudioStreamFormat

logger = logging.getLogger("sr_gui.ui.qt_audio_sink")


def _import_qt_multimedia() -> tuple[Any, Any, Any] | None:
    """Lazily import ``PySide6.QtMultimedia`` so missing Linux libpulse never crashes startup."""
    try:
        from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices
    except Exception as exc:
        logger.info("PySide6.QtMultimedia unavailable; audio disabled (%s)", exc)
        return None
    return QAudioFormat, QAudioSink, QMediaDevices


class _PcmPullDevice(QIODevice):
    """Non-blocking pull QIODevice tracking real PCM bytes vs underrun silence padding."""

    def __init__(
        self,
        read_pcm: Callable[[int], tuple[bytes, int]],
        parent: QObject | None = None,
    ) -> None:
        if parent is not None:
            super().__init__(parent)
        else:
            super().__init__()
        self._read_pcm = read_pcm
        self._lock = threading.Lock()
        self._real_bytes = 0
        self._silence_bytes = 0
        self._stopped = False

    def reset_counters(self) -> None:
        """Reset byte accounting when starting a fresh audio segment."""
        with self._lock:
            self._real_bytes = 0
            self._silence_bytes = 0
            self._stopped = False

    def mark_stopped(self) -> None:
        """Mark the device stopped so pending backend pulls return empty immediately."""
        with self._lock:
            self._stopped = True

    def silence_bytes(self) -> int:
        """Return cumulative underrun silence bytes injected into the audio sink."""
        with self._lock:
            return self._silence_bytes

    def real_bytes(self) -> int:
        """Return cumulative real media PCM bytes pulled by the audio sink."""
        with self._lock:
            return self._real_bytes

    def isSequential(self) -> bool:  # noqa: N802
        """Return True because PCM stream is strictly sequential."""
        return True

    def bytesAvailable(self) -> int:  # noqa: N802
        """Advertise pull availability while open and active."""
        with self._lock:
            if self._stopped:
                return 0
        return 4096 + super().bytesAvailable()

    def readData(self, maxlen: int) -> bytes:  # noqa: N802
        """Pull PCM bytes from the audio stream and record any injected silence."""
        with self._lock:
            if self._stopped:
                return b""
        if maxlen <= 0:
            return b""
        try:
            data, silence = self._read_pcm(int(maxlen))
        except Exception:
            return b""
        if not data:
            return b""
        real_count = max(0, len(data) - max(0, int(silence)))
        with self._lock:
            self._real_bytes += real_count
            self._silence_bytes += max(0, int(silence))
        return data

    def writeData(self, data: Any, length: int = 0) -> int:  # noqa: N802
        """Disallow writes on read-only pull device."""
        del data, length
        return -1


class QtAudioSinkAdapter(QObject):
    """UI-thread audio output adapter using native ``QAudioSink`` with silence-corrected clock."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sink: Any = None
        self._device: _PcmPullDevice | None = None
        self._fmt = AudioStreamFormat()
        self._volume = 1.0
        self._muted = False

    def is_available(self) -> bool:
        """Return True when ``QtMultimedia`` is importable and a default output device exists."""
        mods = _import_qt_multimedia()
        if mods is None:
            return False
        _, _, q_media_devices = mods
        try:
            default_dev = q_media_devices.defaultAudioOutput()
            return bool(default_dev is not None and not default_dev.isNull())
        except Exception:
            return False

    def start(
        self,
        fmt: AudioStreamFormat,
        read_pcm: Callable[[int], tuple[bytes, int]],
    ) -> bool:
        """Open the default audio output device and begin pulling PCM chunks."""
        self.stop()
        mods = _import_qt_multimedia()
        if mods is None:
            return False
        q_audio_format, q_audio_sink, q_media_devices = mods
        try:
            default_dev = q_media_devices.defaultAudioOutput()
            if default_dev is None or default_dev.isNull():
                return False
            qfmt = q_audio_format()
            qfmt.setSampleRate(int(fmt.sample_rate))
            qfmt.setChannelCount(int(fmt.channels))
            qfmt.setSampleFormat(q_audio_format.SampleFormat.Int16)
            sink = q_audio_sink(default_dev, qfmt, self)
            sink.setVolume(0.0 if self._muted else self._volume)
            pull = _PcmPullDevice(read_pcm, self)
            pull.open(QIODevice.OpenModeFlag.ReadOnly)
            sink.start(pull)
        except Exception as exc:
            logger.warning("Failed to start QAudioSink: %s", exc)
            self.stop()
            return False

        self._fmt = fmt
        self._sink = sink
        self._device = pull
        return True

    def suspend(self) -> None:
        """Suspend hardware audio playback while preserving stream position."""
        if self._sink is not None:
            try:
                self._sink.suspend()
            except Exception:
                pass

    def resume(self) -> None:
        """Resume suspended hardware audio playback."""
        if self._sink is not None:
            try:
                self._sink.resume()
            except Exception:
                pass

    def stop(self) -> None:
        """Stop hardware playback and release the pull device."""
        if self._device is not None:
            self._device.mark_stopped()
        if self._sink is not None:
            try:
                self._sink.stop()
            except Exception:
                pass
            try:
                self._sink.deleteLater()
            except Exception:
                pass
            self._sink = None
        if self._device is not None:
            try:
                self._device.close()
                self._device.deleteLater()
            except Exception:
                pass
            self._device = None

    def set_volume(self, volume: float) -> None:
        """Set linear audio volume in ``[0.0, 1.0]``."""
        self._volume = max(0.0, min(1.0, float(volume)))
        if self._sink is not None:
            try:
                self._sink.setVolume(0.0 if self._muted else self._volume)
            except Exception:
                pass

    def set_muted(self, muted: bool) -> None:
        """Mute or unmute hardware playback."""
        self._muted = bool(muted)
        if self._sink is not None:
            try:
                self._sink.setVolume(0.0 if self._muted else self._volume)
            except Exception:
                pass

    def media_played_seconds(self) -> float:
        """Return real media playback time (seconds), excluding underrun silence padding."""
        if self._sink is None:
            return 0.0
        bps = max(1, self._fmt.bytes_per_second)
        silence_s = (self._device.silence_bytes() / float(bps)) if self._device is not None else 0.0
        try:
            processed_s = float(self._sink.processedUSecs()) / 1_000_000.0
        except Exception:
            processed_s = (
                (self._device.real_bytes() / float(bps)) if self._device is not None else 0.0
            )
            return max(0.0, processed_s)
        return max(0.0, processed_s - silence_s)
