import logging
import queue
import threading
import time
from typing import Any, Callable

from streamer.encoder_senders.encoder_sender import EncoderSender
from streamer.stream_config import ShouldStopFn

# A single encode/send call taking longer than this means the output is wedged
# (e.g. Icecast dropped us and the encoder is blocked on a full buffer).
stall_timeout_seconds = 10.0
# Bounded so one dead output can never grow memory; the producer is paced at
# realtime, so a healthy queue is nearly empty.
queue_max_frames = 300
restart_backoff_min_seconds = 1.0
restart_backoff_max_seconds = 15.0
# How long a generation must stay healthy before the backoff resets.
healthy_reset_seconds = 30.0
close_timeout_seconds = 5.0
drop_log_interval_seconds = 5.0
supervisor_poll_seconds = 0.5

EncoderFactory = Callable[[], EncoderSender]


class _Generation:
    """One encoder instance plus the worker thread that feeds it."""

    def __init__(self, encoder: EncoderSender) -> None:
        self.encoder = encoder
        self.stop = threading.Event()
        self.error: BaseException | None = None
        self.busy_since: float | None = None
        self.started_at = time.monotonic()
        self.thread: threading.Thread | None = None


class OutputChannel:
    """
    Isolates one output (mp3 or ogg) from the others.

    Frames are handed over through a bounded queue and encoded on this
    channel's own thread, so a wedged or disconnected output can never block
    the decoder or the other outputs. A supervisor thread detects errors and
    stalls, tears the encoder down, and rebuilds it with backoff.
    """

    def __init__(
        self,
        name: str,
        factory: EncoderFactory,
        should_stop: ShouldStopFn,
        block_when_full: bool = False,
    ) -> None:
        self.name = name
        self._factory = factory
        self._should_stop = should_stop
        self._block_when_full = block_when_full
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=queue_max_frames)
        self._closed = threading.Event()
        # Guards self._generation against close() racing a restart.
        self._lock = threading.Lock()
        self._generation: _Generation | None = None
        self._supervisor: threading.Thread | None = None
        self._dropped_frames = 0
        self._last_drop_log = 0.0
        self.restart_count = 0

    def start(self) -> None:
        # The first build is synchronous, so local problems (missing plugin or
        # ffmpeg binary) fail fast. Connecting to Icecast happens
        # asynchronously inside the encoder, so a bad password or unreachable
        # server shows up later and is handled by the supervisor's restarts.
        self._generation = self._build_generation()
        self._supervisor = threading.Thread(
            target=self._supervise, daemon=True, name=f"OutputSupervisor-{self.name}"
        )
        self._supervisor.start()

    def submit(self, buffer: Any) -> None:
        if self._block_when_full:
            while not self._closed.is_set() and not self._should_stop():
                try:
                    self._queue.put(buffer, timeout=0.5)
                    return
                except queue.Full:
                    continue
            return

        try:
            self._queue.put_nowait(buffer)
        except queue.Full:
            self._dropped_frames += 1
            now = time.monotonic()
            if now - self._last_drop_log >= drop_log_interval_seconds:
                self._last_drop_log = now
                logging.error(
                    "Output %s is not keeping up; dropped %d frames so far.",
                    self.name,
                    self._dropped_frames,
                )

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            generation = self._generation
        if generation is not None:
            self._teardown(generation)
        supervisor = self._supervisor
        if supervisor is not None and supervisor is not threading.current_thread():
            supervisor.join(timeout=close_timeout_seconds)

    def _build_generation(self) -> _Generation:
        encoder = self._factory()
        generation = _Generation(encoder)
        generation.thread = threading.Thread(
            target=self._work,
            args=(generation,),
            daemon=True,
            name=f"OutputWorker-{self.name}",
        )
        generation.thread.start()
        return generation

    def _work(self, generation: _Generation) -> None:
        while not generation.stop.is_set():
            try:
                buffer = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            generation.busy_since = time.monotonic()
            try:
                generation.encoder.encode_and_send(buffer)
            except BaseException as e:
                if not generation.stop.is_set():
                    generation.error = e
                return
            finally:
                generation.busy_since = None

    def _check(self, generation: _Generation) -> str | None:
        if generation.error is not None:
            return f"encoder error: {generation.error!r}"
        thread = generation.thread
        if thread is not None and not thread.is_alive():
            return "worker thread exited"
        busy_since = generation.busy_since
        if busy_since is not None:
            blocked_for = time.monotonic() - busy_since
            if blocked_for > stall_timeout_seconds:
                return f"stalled for {blocked_for:.0f}s"
        return None

    def _teardown(self, generation: _Generation) -> None:
        generation.stop.set()

        # close() can itself block on a wedged pipeline, so run it off-thread
        # and abandon it if it doesn't finish.
        closer = threading.Thread(
            target=self._safe_close,
            args=(generation.encoder,),
            daemon=True,
            name=f"OutputCloser-{self.name}",
        )
        closer.start()
        closer.join(timeout=close_timeout_seconds)
        if closer.is_alive():
            logging.error(
                "Output %s encoder did not close within %.0fs; abandoning it.",
                self.name,
                close_timeout_seconds,
            )

    def _safe_close(self, encoder: EncoderSender) -> None:
        try:
            encoder.close()
        except Exception:
            logging.exception("Output %s: error while closing encoder.", self.name)

    def _drain_queue(self) -> None:
        # Audio is live; replaying stale frames after a reconnect is worse
        # than a gap.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def _supervise(self) -> None:
        backoff = restart_backoff_min_seconds
        while not self._closed.is_set() and not self._should_stop():
            generation = self._generation
            if generation is None:
                return

            reason = self._check(generation)
            if reason is None:
                if (
                    backoff > restart_backoff_min_seconds
                    and time.monotonic() - generation.started_at
                    > healthy_reset_seconds
                ):
                    backoff = restart_backoff_min_seconds
                self._closed.wait(supervisor_poll_seconds)
                continue

            self.restart_count += 1
            logging.error(
                "Output %s failed (%s); restarting (restart #%d).",
                self.name,
                reason,
                self.restart_count,
                exc_info=generation.error,
            )
            self._teardown(generation)
            self._drain_queue()

            new_generation: _Generation | None = None
            while not self._closed.is_set() and not self._should_stop():
                self._closed.wait(backoff)
                if self._closed.is_set():
                    return
                try:
                    new_generation = self._build_generation()
                    logging.info("Output %s reconnected.", self.name)
                    break
                except Exception:
                    logging.exception(
                        "Output %s failed to restart; retrying in %.0fs.",
                        self.name,
                        min(backoff * 2, restart_backoff_max_seconds),
                    )
                    backoff = min(backoff * 2, restart_backoff_max_seconds)
            if new_generation is None:
                return
            with self._lock:
                shutting_down = self._closed.is_set() or self._should_stop()
                if not shutting_down:
                    self._generation = new_generation
            if shutting_down:
                # close() ran while we were building; nobody else owns this one.
                self._teardown(new_generation)
                return
            # Next failure after a quick restart should back off further.
            backoff = min(backoff * 2, restart_backoff_max_seconds)
