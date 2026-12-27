"""Pure-Python video playback controller with Audio Master sync and async seek/upgrade."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from sr_gui.domain.compare import (
    AudioPcmStreamProtocol,
    AudioSinkProtocol,
    AudioStreamFormat,
    DecodedFrame,
    PlaybackState,
    TimestampedFrame,
    VideoFrameStreamProtocol,
    VideoTimeline,
)

logger = logging.getLogger("sr_gui.core.video_playback_controller")

_AHEAD_THRESHOLD_S = 0.008
_BEHIND_DROP_THRESHOLD_S = -0.080
_MAX_DROP_PER_TICK = 4
_REVERSE_WINDOW_FRAMES = 6


@dataclass(frozen=True)
class VideoTickResult:
    """Snapshot produced by a UI-thread tick or completed async seek/upgrade."""

    state: PlaybackState
    pts_s: float
    frame_index: int
    before_frame: DecodedFrame | None = None
    after_frame: DecodedFrame | None = None
    is_full_res: bool = False
    error: str = ""
    revision: int = 0


class VideoPlaybackController:
    """Thread-safe controller coordinating single or paired FFmpeg playback.

    Threading contract:
    - Control & tick methods (``play``, ``pause``, ``tick``, ``set_volume``,
      ``set_muted``, ``apply_seek_result``, ``apply_fullres_result``) MUST run
      on the UI main thread so ``AudioSinkProtocol`` is never touched cross-thread.
    - Blocking I/O (FFmpeg restart on seek, reverse pre-decode on history miss,
      full-resolution paused frame extraction) executes on internal background
      threads with monotonic ``revision`` latest-wins coalescing.
    """

    def __init__(
        self,
        timeline: VideoTimeline,
        before_stream: VideoFrameStreamProtocol,
        after_stream: VideoFrameStreamProtocol | None = None,
        audio_stream: AudioPcmStreamProtocol | None = None,
        audio_sink: AudioSinkProtocol | None = None,
        *,
        audio_format: AudioStreamFormat | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        initial_before: TimestampedFrame | None = None,
        initial_after: TimestampedFrame | None = None,
    ) -> None:
        self._timeline = timeline
        self._before = before_stream
        self._after = after_stream
        self._audio = audio_stream
        self._sink = audio_sink
        self._audio_fmt = audio_format or AudioStreamFormat()
        self._clock_fn = clock_fn

        self._state = PlaybackState.PAUSED if initial_before is not None else PlaybackState.STOPPED
        self._frame_index = initial_before.frame_index if initial_before is not None else 0
        self._current_pts = initial_before.pts_s if initial_before is not None else 0.0
        self._seek_base_pts = self._current_pts
        self._play_start_mono = self._clock_fn()
        self._using_audio_clock = False
        self._audio_started = False
        self._volume = 1.0
        self._muted = False
        self._closed = False
        self._last_error = ""

        self._rev_lock = threading.Lock()
        self._seek_revision = 0
        self._upgrade_revision = 0
        self._seek_in_flight = False
        self._pending_seek_target: tuple[int, Callable[[VideoTickResult], None] | None] | None = (
            None
        )
        self._resume_after_seek = False
        self._seek_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sr-vid-seek")
        self._upgrade_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="sr-vid-still"
        )

        self._current_before: TimestampedFrame | None = initial_before
        self._current_after: TimestampedFrame | None = initial_after

    @property
    def timeline(self) -> VideoTimeline:
        """Return the synchronized ``VideoTimeline``."""
        return self._timeline

    @property
    def state(self) -> PlaybackState:
        """Return the current ``PlaybackState``."""
        return self._state

    @property
    def current_frame_index(self) -> int:
        """Return the active synchronized integer frame index."""
        return self._frame_index

    @property
    def current_time_s(self) -> float:
        """Return the active playback position in seconds."""
        return self._current_pts

    @property
    def has_audio(self) -> bool:
        """Return True when an audio stream is attached."""
        return self._audio is not None

    @property
    def is_playing(self) -> bool:
        """Return True while actively playing or buffering during playback."""
        return self._state in (PlaybackState.PLAYING, PlaybackState.BUFFERING)

    def _bump_revisions(self) -> tuple[int, int]:
        with self._rev_lock:
            self._seek_revision += 1
            self._upgrade_revision += 1
            return self._seek_revision, self._upgrade_revision

    def _bump_upgrade_revision(self) -> int:
        with self._rev_lock:
            self._upgrade_revision += 1
            return self._upgrade_revision

    def _is_upgrade_cancelled(self, rev: int) -> bool:
        with self._rev_lock:
            return self._closed or rev != self._upgrade_revision

    def _can_use_audio_sink(self) -> bool:
        return (
            self._audio is not None
            and self._sink is not None
            and self._sink.is_available()
            and not self._audio.is_eof()
        )

    def _anchor_monotonic(self, pts_s: float) -> None:
        self._seek_base_pts = max(0.0, float(pts_s))
        self._play_start_mono = self._clock_fn()
        self._using_audio_clock = False

    def _start_or_resume_audio(self) -> None:
        if not self._can_use_audio_sink():
            self._anchor_monotonic(self._current_pts)
            return
        assert self._sink is not None
        assert self._audio is not None
        self._sink.set_volume(self._volume)
        self._sink.set_muted(self._muted)
        if self._audio_started:
            self._sink.resume()
            self._using_audio_clock = True
            return
        ok = self._sink.start(self._audio_fmt, self._audio.read_pcm)
        if ok:
            self._audio_started = True
            self._seek_base_pts = self._current_pts
            self._using_audio_clock = True
        else:
            self._anchor_monotonic(self._current_pts)

    def _stop_audio_sink(self) -> None:
        if self._sink is not None and self._audio_started:
            try:
                self._sink.stop()
            except Exception as exc:
                logger.debug("Audio sink stop error: %s", exc)
        self._audio_started = False
        self._using_audio_clock = False

    def _suspend_audio_sink(self) -> None:
        if self._sink is not None and self._audio_started:
            try:
                self._sink.suspend()
            except Exception as exc:
                logger.debug("Audio sink suspend error: %s", exc)

    def _master_pts(self) -> float:
        if self._using_audio_clock and self._sink is not None and self._audio is not None:
            if self._audio.is_eof():
                # Seamless clock handoff to monotonic once audio finishes earlier than video.
                handoff_pts = self._seek_base_pts + max(0.0, self._sink.media_played_seconds())
                self._stop_audio_sink()
                self._anchor_monotonic(handoff_pts)
                return handoff_pts
            return self._seek_base_pts + max(0.0, self._sink.media_played_seconds())
        elapsed = max(0.0, self._clock_fn() - self._play_start_mono)
        return self._seek_base_pts + elapsed

    def play(self) -> PlaybackState:
        """Start or resume synchronized playback on the UI thread."""
        if self._closed:
            return self._state
        if self._state == PlaybackState.PLAYING:
            return self._state
        self._bump_upgrade_revision()

        if self._state == PlaybackState.ENDED:
            # Caller should restart from frame 0 via seek when replaying from EOF.
            self.seek_sync(0)

        if self._state == PlaybackState.BUFFERING:
            self._state = PlaybackState.PLAYING
            self._start_or_resume_audio()
            return self._state

        self._state = PlaybackState.PLAYING
        self._start_or_resume_audio()
        return self._state

    def pause(self) -> PlaybackState:
        """Pause playback and suspend audio output without losing current position."""
        if self._closed:
            return self._state
        if self._state in (PlaybackState.PLAYING, PlaybackState.BUFFERING):
            self._current_pts = max(self._current_pts, self._master_pts())
            self._suspend_audio_sink()
            self._anchor_monotonic(self._current_pts)
            self._state = PlaybackState.PAUSED
        self._resume_after_seek = False
        return self._state

    def toggle_play(self) -> PlaybackState:
        """Toggle between playing and paused states."""
        if self.is_playing:
            return self.pause()
        return self.play()

    def set_volume(self, volume: float) -> None:
        """Set linear volume in ``[0.0, 1.0]``."""
        self._volume = max(0.0, min(1.0, float(volume)))
        if self._sink is not None:
            self._sink.set_volume(self._volume)

    def set_muted(self, muted: bool) -> None:
        """Enable or disable mute."""
        self._muted = bool(muted)
        if self._sink is not None:
            self._sink.set_muted(self._muted)

    def _dual_eof_reached(self) -> bool:
        if self._before.is_eof():
            return True
        if self._after is not None and self._after.is_eof():
            return True
        return False

    def _both_ready_to_peek(self) -> tuple[TimestampedFrame | None, TimestampedFrame | None]:
        b_next = self._before.peek_next()
        if self._after is None:
            return b_next, None
        a_next = self._after.peek_next()
        return b_next, a_next

    def _pop_pair(self) -> tuple[TimestampedFrame | None, TimestampedFrame | None]:
        b_frame = self._before.pop_next()
        a_frame = self._after.pop_next() if self._after is not None else None
        return b_frame, a_frame

    def tick(self) -> VideoTickResult | None:
        """Advance playback according to the active master clock (call on UI thread)."""
        if self._closed or self._state not in (PlaybackState.PLAYING, PlaybackState.BUFFERING):
            return None

        b_err = self._before.last_error()
        a_err = self._after.last_error() if self._after is not None else ""
        if b_err or a_err:
            self._last_error = b_err or a_err
            self._stop_audio_sink()
            self._state = PlaybackState.ERROR
            return VideoTickResult(
                state=self._state,
                pts_s=self._current_pts,
                frame_index=self._frame_index,
                error=self._last_error,
            )

        b_next, a_next = self._both_ready_to_peek()
        if b_next is None or (self._after is not None and a_next is None):
            # Asymmetric EOF: stop cleanly at the shorter stream's last valid frame.
            if self._dual_eof_reached():
                self._stop_audio_sink()
                self._state = PlaybackState.ENDED
                return VideoTickResult(
                    state=self._state,
                    pts_s=self._current_pts,
                    frame_index=self._frame_index,
                )
            # Temporary buffer underrun while both decoders remain alive.
            if self._state != PlaybackState.BUFFERING:
                self._current_pts = max(self._current_pts, self._master_pts())
                self._suspend_audio_sink()
                self._state = PlaybackState.BUFFERING
                return VideoTickResult(
                    state=self._state,
                    pts_s=self._current_pts,
                    frame_index=self._frame_index,
                )
            return None

        if self._state == PlaybackState.BUFFERING:
            self._state = PlaybackState.PLAYING
            if self._using_audio_clock:
                self._start_or_resume_audio()
            else:
                self._anchor_monotonic(self._current_pts)

        master_pts = self._master_pts()
        next_pts = b_next.pts_s
        diff = next_pts - master_pts
        if diff > _AHEAD_THRESHOLD_S:
            return None

        chosen_b: TimestampedFrame | None = None
        chosen_a: TimestampedFrame | None = None
        dropped = 0
        while True:
            b_pop, a_pop = self._pop_pair()
            if b_pop is None:
                break
            chosen_b = b_pop
            chosen_a = a_pop
            if (b_pop.pts_s - master_pts) >= _BEHIND_DROP_THRESHOLD_S:
                break
            dropped += 1
            if dropped >= _MAX_DROP_PER_TICK:
                break
            nxt_b, nxt_a = self._both_ready_to_peek()
            if nxt_b is None or (self._after is not None and nxt_a is None):
                break
            if (nxt_b.pts_s - master_pts) > _AHEAD_THRESHOLD_S:
                break

        if chosen_b is None:
            return None

        self._current_before = chosen_b
        self._current_after = chosen_a
        self._frame_index = chosen_b.frame_index
        self._current_pts = chosen_b.pts_s
        return VideoTickResult(
            state=self._state,
            pts_s=self._current_pts,
            frame_index=self._frame_index,
            before_frame=chosen_b.frame,
            after_frame=chosen_a.frame if chosen_a is not None else None,
            is_full_res=chosen_b.is_full_res and (chosen_a is None or chosen_a.is_full_res),
        )

    def step_next(self) -> VideoTickResult | None:
        """Pause and synchronously advance one frame when already buffered."""
        if self._closed:
            return None
        self.pause()
        self._bump_upgrade_revision()

        b_next, a_next = self._both_ready_to_peek()
        if b_next is None or (self._after is not None and a_next is None):
            if self._dual_eof_reached():
                self._state = PlaybackState.ENDED
                return VideoTickResult(
                    state=self._state,
                    pts_s=self._current_pts,
                    frame_index=self._frame_index,
                )
            return None

        b_pop, a_pop = self._pop_pair()
        if b_pop is None:
            return None
        self._current_before = b_pop
        self._current_after = a_pop
        self._frame_index = b_pop.frame_index
        self._current_pts = b_pop.pts_s
        self._stop_audio_sink()
        self._anchor_monotonic(self._current_pts)
        # Re-align audio stream to the newly stepped frame on next resume.
        if self._audio is not None:
            self._audio.start_at_time(self._current_pts)
        return VideoTickResult(
            state=PlaybackState.PAUSED,
            pts_s=self._current_pts,
            frame_index=self._frame_index,
            before_frame=b_pop.frame,
            after_frame=a_pop.frame if a_pop is not None else None,
            is_full_res=b_pop.is_full_res and (a_pop is None or a_pop.is_full_res),
        )

    def _run_seek_io(
        self, target_frame: int
    ) -> tuple[TimestampedFrame | None, TimestampedFrame | None]:
        clamped = self._timeline.clamp_frame(target_frame)
        target_s = self._timeline.frame_to_seconds(clamped)
        b_frame = self._before.start_at_frame(clamped)
        a_frame = self._after.start_at_frame(clamped) if self._after is not None else None
        if self._audio is not None:
            self._audio.start_at_time(target_s)
        return b_frame, a_frame

    def seek_sync(self, frame_index: int) -> VideoTickResult | None:
        """Synchronously restart streams at ``frame_index`` (primarily for tests/init)."""
        if self._closed:
            return None
        was_playing = self.is_playing
        self._stop_audio_sink()
        rev, _ = self._bump_revisions()
        clamped = self._timeline.clamp_frame(frame_index)
        b_frame, a_frame = self._run_seek_io(clamped)
        if b_frame is None:
            err = self._before.last_error() or (
                self._after.last_error() if self._after is not None else ""
            )
            self._state = PlaybackState.ERROR if err else PlaybackState.ENDED
            return VideoTickResult(
                state=self._state,
                pts_s=self._timeline.frame_to_seconds(clamped),
                frame_index=clamped,
                error=err,
                revision=rev,
            )
        self._current_before = b_frame
        self._current_after = a_frame
        self._frame_index = b_frame.frame_index
        self._current_pts = b_frame.pts_s
        self._anchor_monotonic(self._current_pts)
        self._state = PlaybackState.PAUSED
        if was_playing:
            self.play()
        return VideoTickResult(
            state=self._state,
            pts_s=self._current_pts,
            frame_index=self._frame_index,
            before_frame=b_frame.frame,
            after_frame=a_frame.frame if a_frame is not None else None,
            is_full_res=b_frame.is_full_res and (a_frame is None or a_frame.is_full_res),
            revision=rev,
        )

    def request_seek(
        self,
        frame_index: int,
        on_complete: Callable[[VideoTickResult], None] | None = None,
    ) -> int:
        """Asynchronously seek to ``frame_index`` with latest-wins revision coalescing."""
        if self._closed:
            return 0
        was_playing = self.is_playing or self._resume_after_seek
        self._stop_audio_sink()
        self._state = PlaybackState.BUFFERING
        self._resume_after_seek = was_playing
        clamped = self._timeline.clamp_frame(frame_index)
        rev, _ = self._bump_revisions()

        with self._rev_lock:
            if self._seek_in_flight:
                self._pending_seek_target = (clamped, on_complete)
                return rev
            self._seek_in_flight = True

        self._submit_seek_job(rev, clamped, on_complete)
        return rev

    def _submit_seek_job(
        self,
        rev: int,
        target_frame: int,
        on_complete: Callable[[VideoTickResult], None] | None,
    ) -> None:
        def _worker() -> None:
            b_frame: TimestampedFrame | None = None
            a_frame: TimestampedFrame | None = None
            err = ""
            try:
                if not self._closed:
                    b_frame, a_frame = self._run_seek_io(target_frame)
            except Exception as exc:
                err = str(exc)

            with self._rev_lock:
                next_pending = self._pending_seek_target
                self._pending_seek_target = None
                latest_rev = self._seek_revision
                if next_pending is not None and not self._closed:
                    next_frame, next_cb = next_pending
                    self._submit_seek_job(latest_rev, next_frame, next_cb)
                    return
                self._seek_in_flight = False

            if self._closed or rev != latest_rev:
                return

            if b_frame is None:
                err = (
                    err
                    or self._before.last_error()
                    or (self._after.last_error() if self._after is not None else "")
                )
                res = VideoTickResult(
                    state=PlaybackState.ERROR if err else PlaybackState.ENDED,
                    pts_s=self._timeline.frame_to_seconds(target_frame),
                    frame_index=target_frame,
                    error=err,
                    revision=rev,
                )
            else:
                res = VideoTickResult(
                    state=PlaybackState.PAUSED,
                    pts_s=b_frame.pts_s,
                    frame_index=b_frame.frame_index,
                    before_frame=b_frame.frame,
                    after_frame=a_frame.frame if a_frame is not None else None,
                    is_full_res=b_frame.is_full_res and (a_frame is None or a_frame.is_full_res),
                    revision=rev,
                )
            if on_complete is not None:
                on_complete(res)

        self._seek_executor.submit(_worker)

    def apply_seek_result(self, result: VideoTickResult) -> bool:
        """Apply an asynchronous seek result on the UI thread; returns False if stale."""
        with self._rev_lock:
            if self._closed or result.revision != self._seek_revision:
                return False

        self._frame_index = result.frame_index
        self._current_pts = result.pts_s
        self._anchor_monotonic(self._current_pts)
        if result.error:
            self._last_error = result.error
            self._state = PlaybackState.ERROR
            self._resume_after_seek = False
            return True

        if result.before_frame is None:
            self._state = PlaybackState.ENDED
            self._resume_after_seek = False
            return True

        self._current_before = TimestampedFrame(
            pts_s=result.pts_s,
            frame_index=result.frame_index,
            frame=result.before_frame,
            is_full_res=result.is_full_res,
        )
        self._current_after = (
            TimestampedFrame(
                pts_s=result.pts_s,
                frame_index=result.frame_index,
                frame=result.after_frame,
                is_full_res=result.is_full_res,
            )
            if result.after_frame is not None
            else None
        )
        self._state = PlaybackState.PAUSED
        if self._resume_after_seek:
            self._resume_after_seek = False
            self.play()
        return True

    def request_step_prev(
        self,
        on_complete: Callable[[VideoTickResult], None] | None = None,
    ) -> VideoTickResult | None:
        """Step backward one frame using the history ring or reverse window pre-decode."""
        if self._closed:
            return None
        self.pause()
        self._bump_upgrade_revision()

        target = max(0, self._frame_index - 1)
        if target == self._frame_index:
            return None

        b_hist = self._before.get_history_frame(target)
        a_hist = self._after.get_history_frame(target) if self._after is not None else None
        if b_hist is not None and (self._after is None or a_hist is not None):
            self._current_before = b_hist
            self._current_after = a_hist
            self._frame_index = b_hist.frame_index
            self._current_pts = b_hist.pts_s
            self._stop_audio_sink()
            self._anchor_monotonic(self._current_pts)
            res = VideoTickResult(
                state=PlaybackState.PAUSED,
                pts_s=self._current_pts,
                frame_index=self._frame_index,
                before_frame=b_hist.frame,
                after_frame=a_hist.frame if a_hist is not None else None,
                is_full_res=b_hist.is_full_res and (a_hist is None or a_hist.is_full_res),
            )
            return res

        # History cache miss: asynchronously pre-decode a small window [target-6 .. target]
        # so consecutive step_prev clicks hit the warm history ring without restarting ffmpeg.
        window_start = max(0, target - (_REVERSE_WINDOW_FRAMES - 1))
        rev, _ = self._bump_revisions()
        self._stop_audio_sink()
        self._resume_after_seek = False
        self._state = PlaybackState.BUFFERING

        def _reverse_worker() -> None:
            b_cur: TimestampedFrame | None = None
            a_cur: TimestampedFrame | None = None
            err = ""
            try:
                b_cur = self._before.start_at_frame(window_start)
                a_cur = (
                    self._after.start_at_frame(window_start) if self._after is not None else None
                )
                if b_cur is not None:
                    while b_cur.frame_index < target and not self._closed:
                        nxt_b = self._before.pop_next()
                        if nxt_b is None:
                            break
                        b_cur = nxt_b
                        if self._after is not None:
                            nxt_a = self._after.pop_next()
                            if nxt_a is not None:
                                a_cur = nxt_a
                if self._audio is not None and b_cur is not None:
                    self._audio.start_at_time(b_cur.pts_s)
            except Exception as exc:
                err = str(exc)

            with self._rev_lock:
                latest_rev = self._seek_revision
            if self._closed or rev != latest_rev:
                return
            if b_cur is None:
                res = VideoTickResult(
                    state=PlaybackState.ERROR if err else PlaybackState.PAUSED,
                    pts_s=self._timeline.frame_to_seconds(target),
                    frame_index=target,
                    error=err,
                    revision=rev,
                )
            else:
                res = VideoTickResult(
                    state=PlaybackState.PAUSED,
                    pts_s=b_cur.pts_s,
                    frame_index=b_cur.frame_index,
                    before_frame=b_cur.frame,
                    after_frame=a_cur.frame if a_cur is not None else None,
                    is_full_res=b_cur.is_full_res and (a_cur is None or a_cur.is_full_res),
                    revision=rev,
                )
            if on_complete is not None:
                on_complete(res)

        self._seek_executor.submit(_reverse_worker)
        return None

    def request_fullres_upgrade(
        self,
        on_ready: Callable[[VideoTickResult], None],
    ) -> int:
        """Extract full-resolution paused still frame(s) on background workers."""
        if self._closed or self._state != PlaybackState.PAUSED:
            return 0
        if (
            self._current_before is not None
            and self._current_before.is_full_res
            and (self._current_after is None or self._current_after.is_full_res)
        ):
            return 0

        target_idx = self._frame_index
        target_pts = self._current_pts
        rev = self._bump_upgrade_revision()

        def _cancel_check() -> bool:
            return self._is_upgrade_cancelled(rev)

        def _coordinator() -> None:
            if _cancel_check():
                return
            b_fut = self._upgrade_executor.submit(
                self._before.extract_fullres_frame,
                target_idx,
                cancel_check=_cancel_check,
            )
            a_fut = (
                self._upgrade_executor.submit(
                    self._after.extract_fullres_frame,
                    target_idx,
                    cancel_check=_cancel_check,
                )
                if self._after is not None
                else None
            )
            b_still = b_fut.result()
            a_still = a_fut.result() if a_fut is not None else None
            if _cancel_check() or b_still is None:
                return
            if self._after is not None and a_still is None:
                return
            on_ready(
                VideoTickResult(
                    state=PlaybackState.PAUSED,
                    pts_s=target_pts,
                    frame_index=target_idx,
                    before_frame=b_still,
                    after_frame=a_still,
                    is_full_res=True,
                    revision=rev,
                )
            )

        threading.Thread(
            target=_coordinator,
            name=f"sr-vid-upgrade-{rev}",
            daemon=True,
        ).start()
        return rev

    def is_upgrade_current(self, revision: int) -> bool:
        """Return True if a full-res upgrade result matches the latest revision."""
        with self._rev_lock:
            return (
                not self._closed
                and self._state == PlaybackState.PAUSED
                and revision == self._upgrade_revision
            )

    def close(self) -> None:
        """Stop audio output, cancel pending work, and kill all FFmpeg streams."""
        with self._rev_lock:
            if self._closed:
                return
            self._closed = True
            self._seek_revision += 1
            self._upgrade_revision += 1
            self._pending_seek_target = None

        self._stop_audio_sink()
        try:
            self._before.close()
        except Exception:
            pass
        if self._after is not None:
            try:
                self._after.close()
            except Exception:
                pass
        if self._audio is not None:
            try:
                self._audio.close()
            except Exception:
                pass
        self._seek_executor.shutdown(wait=False, cancel_futures=True)
        self._upgrade_executor.shutdown(wait=False, cancel_futures=True)
        self._current_before = None
        self._current_after = None
        self._state = PlaybackState.STOPPED
