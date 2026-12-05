import logging
import time
from collections import deque
from threading import Lock
from typing import Any, Iterator, Literal

import numpy as np

from streamer.track_decoders.track_decoder import (
    TrackFrame,
    TrackDecoder,
    TrackInfo,
    AudioTrackDecoderConstructor,
    TrackDecodeError,
    TrackEOFError,
    TrackOpenError,
)
from streamer.sinks.sink import (
    AudioSinkConstructor,
)
from streamer.output_channel import OutputChannel
from streamer.encoder_senders.ffmpeg_subprocess_encoder import (
    FfmpegSubprocessEncoderSender,
)
from streamer.encoder_senders.gstreamer_encoder import GstreamerEncoderSender
from streamer.get_next_track_from_rainwave import (
    GetNextTrackFromRainwaveBlockingFn,
    MarkTrackInvalidOnRainwaveFireAndForgetFn,
)
from streamer.stream_config import ShouldStopFn, StreamConfig, sample_rate, channels
import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

ahead_buffer_ms = 200
ahead_buffer_seconds = ahead_buffer_ms / 1000
# If the producer falls further behind realtime than this (slow backend,
# slow decode), re-sync the clock instead of bursting to catch up. Kept well
# under OutputChannel's queue capacity so a catch-up burst can't overflow it.
max_catchup_seconds = 5.0

# Which encoder produces the Ogg/Opus stream. "gstreamer" encodes in-process
# and sends via libshout (paced, password not on any command line); "ffmpeg"
# is the previous subprocess path, kept as a fallback.
ogg_encoder_backend: Literal["gstreamer", "ffmpeg"] = "gstreamer"


class AudioPipelineGracefulShutdownError(Exception):
    pass


class AudioPipelineStalledError(Exception):
    pass


class AudioPipeline:
    def __init__(
        self,
        config: StreamConfig,
        server_connector: AudioSinkConstructor,
        audio_track: AudioTrackDecoderConstructor,
        get_next_track_from_rainwave: GetNextTrackFromRainwaveBlockingFn,
        mark_track_invalid_on_rainwave: MarkTrackInvalidOnRainwaveFireAndForgetFn,
        should_stop: ShouldStopFn,
        performance_test: bool,
    ) -> None:
        self._config = config
        # One continuous pacing clock for the whole stream. It must NOT be
        # reset per track: each reset let us run another ahead_buffer_ms
        # ahead, and libshout (which paces at realtime) fell further behind
        # every song until the output queue overflowed and dropped audio.
        self._realtime_start: float | None = None
        self._realtime_samples_sent = 0
        self._outputs: list[OutputChannel] = []
        # Updated whenever audio moves; stream_forever uses it as a watchdog.
        self.last_progress = time.monotonic()
        self._get_next_track_from_rainwave = get_next_track_from_rainwave
        self._mark_track_invalid_on_rainwave = mark_track_invalid_on_rainwave
        self._should_stop = should_stop
        self._close_lock = Lock()
        self._closed = False
        self._audio_track = audio_track
        self._performance_test = performance_test
        self.track_change_counter = 0

        try:
            for output in (
                OutputChannel(
                    "mp3",
                    lambda: GstreamerEncoderSender(
                        config, "mp3", server_connector, should_stop
                    ),
                    should_stop,
                    block_when_full=performance_test,
                ),
                OutputChannel(
                    "ogg",
                    (
                        (
                            lambda: GstreamerEncoderSender(
                                config, "ogg", server_connector, should_stop
                            )
                        )
                        if ogg_encoder_backend == "gstreamer"
                        else (
                            lambda: FfmpegSubprocessEncoderSender(
                                config, "ogg", server_connector, should_stop
                            )
                        )
                    ),
                    should_stop,
                    block_when_full=performance_test,
                ),
            ):
                self._outputs.append(output)
                output.start()
        except Exception:
            for output in reversed(self._outputs):
                output.close()
            raise

    def _encode_frame(self, frame: TrackFrame, realtime_wait: bool) -> None:
        self._raise_if_shutting_down()
        self.last_progress = time.monotonic()

        if frame.samples <= 0:
            return
        if not self._performance_test and realtime_wait:
            self._realtime_wait(frame.samples)

        # Non-blocking: each output has its own thread and queue, so one dead
        # output can't stall the decoder or the other output.
        for output in self._outputs:
            output.submit(frame.buffer)

    def _raise_if_shutting_down(self) -> None:
        if self._should_stop():
            raise AudioPipelineGracefulShutdownError()

    def _handle_invalid_next_track(self, exc: Exception) -> None:
        if isinstance(exc, (TrackDecodeError, TrackOpenError)):
            logging.error(
                "Decode failed for track %s; marking invalid",
                exc.path,
                exc_info=exc,
            )
            self._mark_track_invalid_on_rainwave(exc.path)
        else:
            logging.error("Attempt to get a track from Rainwave failed", exc_info=exc)
            # If we don't know what error occurred, it should be re-thrown up the stack
            # to fail fast.
            raise

    def _get_next_track(
        self, get_start_buffer: bool = True
    ) -> tuple[TrackDecoder, deque[TrackFrame]]:
        self._raise_if_shutting_down()

        next_track_info = self._get_next_track_from_rainwave()
        try:
            next_track = self._audio_track(next_track_info)
            try:
                next_track_start_buffer: deque[TrackFrame] = (
                    next_track.get_start_buffer() if get_start_buffer else deque()
                )
            except Exception:
                next_track.close()
                raise
        except (TrackDecodeError, TrackOpenError) as e:
            self._handle_invalid_next_track(e)
            raise

        logging.info(f"Next song queued: {next_track_info.path}")
        return (next_track, next_track_start_buffer)

    def stream_tracks(self, first_track_info: TrackInfo) -> None:
        current_track: TrackDecoder | None = None
        next_track: TrackDecoder | None = None
        perf_timer = time.monotonic()
        show_perf_timer = self._performance_test
        try:
            self._raise_if_shutting_down()
            try:
                logging.info("Next song queued: %s", first_track_info.path)
                current_track = self._audio_track(first_track_info)
            except (TrackDecodeError, TrackOpenError) as e:
                self._handle_invalid_next_track(e)
                raise

            while True:
                try:
                    for frame in current_track.get_frames():
                        self._encode_frame(frame, realtime_wait=True)
                except TrackEOFError:
                    pass
                except TrackDecodeError as e:
                    self._handle_invalid_next_track(e)
                    raise
                # On any other error, fail fast.

                next_track, next_track_start = self._get_next_track()

                do_crossfade = self._detect_fade(
                    current_track.audio_buffer, direction="out"
                ) and self._detect_fade(next_track_start, direction="in")
                if do_crossfade:
                    for frame in self._mix_crossfade(
                        current_track.audio_buffer, next_track_start
                    ):
                        self._encode_frame(frame, realtime_wait=True)
                else:
                    for frame in current_track.audio_buffer:
                        self._encode_frame(frame, realtime_wait=True)
                    for frame in next_track_start:
                        self._encode_frame(frame, realtime_wait=True)

                finished_track = current_track
                current_track = next_track
                next_track = None
                finished_track.close()

                if show_perf_timer and self.track_change_counter > 100:
                    print("Perf: %.2f" % (time.monotonic() - perf_timer))
                    # I only need to see 1 sample for perf testing of the process.
                    # Anything after the first will just be noise.
                    show_perf_timer = False

                self.track_change_counter += 1

        finally:
            if next_track is not None:
                next_track.close()
            if current_track is not None:
                current_track.close()
            self.close()

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        for output in self._outputs:
            output.close()

    #########################################################################
    # Beware: below is AI slop territory
    #########################################################################

    def _buffer_to_float32(self, buffer: Any) -> np.ndarray:
        success, map_info = buffer.map(Gst.MapFlags.READ)
        if not success:
            return np.empty(0, dtype=np.float32)
        try:
            return np.frombuffer(map_info.data, dtype=np.float32).copy()
        finally:
            buffer.unmap(map_info)

    def _slice_frame(
        self, frame: TrackFrame, start_sample: int, sample_count: int
    ) -> TrackFrame:
        if sample_count <= 0:
            empty = Gst.Buffer.new_allocate(None, 0, None)
            if empty is None:
                raise RuntimeError("Failed to allocate empty Gst.Buffer.")
            return TrackFrame(buffer=empty, samples=0)

        bytes_per_sample = channels * 4
        start_byte = start_sample * bytes_per_sample
        length_bytes = sample_count * bytes_per_sample
        success, map_info = frame.buffer.map(Gst.MapFlags.READ)
        if not success:
            raise RuntimeError("Failed to map Gst.Buffer for slicing.")
        try:
            new_buffer = Gst.Buffer.new_allocate(None, length_bytes, None)
            if new_buffer is None:
                raise RuntimeError("Failed to allocate Gst.Buffer slice.")
            new_buffer.fill(0, map_info.data[start_byte : start_byte + length_bytes])
            return TrackFrame(buffer=new_buffer, samples=sample_count)
        finally:
            frame.buffer.unmap(map_info)

    def _detect_fade(self, frames: deque[TrackFrame], *, direction: str) -> bool:
        if not frames:
            return False

        total_samples = sum(frame.samples for frame in frames)
        if total_samples < (sample_rate * 0.5):  # Need at least 0.5s to judge fade
            return False

        window = max(1, int(total_samples / 20))
        rms: list[float] = []
        window_sum = 0.0
        window_samples = 0

        for frame in frames:
            frame_samples = frame.samples
            if frame_samples == 0:
                continue
            interleaved = self._buffer_to_float32(frame.buffer)
            if interleaved.size <= 0:
                continue
            samples = interleaved.reshape(frame_samples, channels)
            start = 0
            while start < frame_samples:
                take = min(window - window_samples, frame_samples - start)
                chunk = samples[start : start + take]
                window_sum += float(np.sum(chunk * chunk))
                window_samples += take
                start += take

                if window_samples >= window:
                    rms.append(float(np.sqrt(window_sum / (window_samples * channels))))
                    window_sum = 0.0
                    window_samples = 0

        if window_samples > 0:
            rms.append(float(np.sqrt(window_sum / (window_samples * channels))))

        if len(rms) < 2:
            return False

        slope = np.polyfit(np.arange(len(rms)), rms, 1)[0]
        threshold = 1e-5

        if direction == "out":
            return slope < -threshold
        return slope > threshold

    def _mix_crossfade(
        self, tail: deque[TrackFrame], head: deque[TrackFrame]
    ) -> Iterator[TrackFrame]:
        if not tail or not head:
            return

        tail_samples = sum(frame.samples for frame in tail)
        if tail_samples <= 0:
            return

        head_samples = sum(frame.samples for frame in head)
        if head_samples <= 0:
            return

        # Get the smallest size of the buffers
        max_fade_length_in_samples = min(tail_samples, head_samples)

        # Shrink the tail buffer so we only need to handle the "tail is shorter/equal" case.
        while tail_samples > max_fade_length_in_samples:
            tail_frame = tail.popleft()
            tail_samples -= tail_frame.samples
            yield tail_frame
        if tail_samples <= 0:
            while head:
                yield head.popleft()
            return

        fade_denom = tail_samples - 1
        mixed_samples = 0

        def _take_head_samples(count: int) -> np.ndarray:
            out = np.zeros((count, channels), dtype=np.float32)
            copied = 0
            while copied < count and head:
                head_frame = head.popleft()
                frame_samples = head_frame.samples
                if frame_samples == 0:
                    continue
                frame_data = self._buffer_to_float32(head_frame.buffer)
                if frame_data.size <= 0:
                    continue
                frame_data = frame_data.reshape(frame_samples, channels)

                take = min(frame_samples, count - copied)
                out[copied : copied + take] = frame_data[:take]
                copied += take

                if take < frame_samples:
                    head.appendleft(
                        self._slice_frame(
                            head_frame,
                            start_sample=take,
                            sample_count=frame_samples - take,
                        )
                    )

            return out

        while tail:
            tail_frame = tail.popleft()
            frame_samples = tail_frame.samples
            if frame_samples == 0:
                continue

            head_frame = _take_head_samples(frame_samples)
            if fade_denom <= 0:
                fade_in = np.ones((frame_samples, 1), dtype=np.float32)
            else:
                fade_in = np.linspace(
                    mixed_samples / fade_denom,
                    (mixed_samples + frame_samples - 1) / fade_denom,
                    num=frame_samples,
                    dtype=np.float32,
                ).reshape(frame_samples, 1)
            fade_out = 1.0 - fade_in
            mixed_samples += frame_samples

            tail_data = self._buffer_to_float32(tail_frame.buffer)
            if tail_data.size <= 0:
                continue
            tail_data = tail_data.reshape(frame_samples, channels)
            np.multiply(tail_data, fade_out, out=tail_data, casting="unsafe")
            np.multiply(head_frame, fade_in, out=head_frame, casting="unsafe")
            mixed = tail_data + head_frame

            out_buffer = Gst.Buffer.new_allocate(None, mixed.nbytes, None)
            if out_buffer is None:
                raise RuntimeError("Failed to allocate mixed Gst.Buffer.")
            out_buffer.fill(0, mixed.astype(np.float32, copy=False).tobytes())
            yield TrackFrame(buffer=out_buffer, samples=frame_samples)

        # Flush any head frames that were not part of the overlap.
        while head:
            yield head.popleft()

    def _realtime_wait(self, samples_count: int) -> None:
        if samples_count <= 0:
            return
        now = time.monotonic()
        if self._realtime_start is None:
            self._realtime_start = now
        self._realtime_samples_sent += samples_count
        target_elapsed = self._realtime_samples_sent / sample_rate
        elapsed = now - self._realtime_start

        behind_seconds = elapsed - target_elapsed
        if behind_seconds > max_catchup_seconds:
            logging.warning(
                "Audio fell %.1fs behind realtime; re-syncing pacing clock.",
                behind_seconds,
            )
            self._realtime_start = now - target_elapsed
            elapsed = target_elapsed

        sleep_time = target_elapsed - elapsed - ahead_buffer_seconds
        if sleep_time > 0:
            time.sleep(sleep_time)
