import asyncio
import faulthandler
import logging
import time
import tracemalloc
from concurrent.futures import Future
from http.client import HTTPConnection
from threading import Event, Thread

import psutil

from streamer.audio_pipeline import (
    AudioPipeline,
    AudioPipelineGracefulShutdownError,
    AudioPipelineStalledError,
)
from streamer.sinks.sink import AudioSinkConstructor
from streamer.track_decoders.track_decoder import (
    AudioTrackDecoderConstructor,
    TrackInfo,
)
from streamer.get_next_track_from_rainwave import (
    get_next_track_from_rainwave,
    mark_track_invalid_on_rainwave,
)
from streamer.stream_config import StreamConfig

memory_log_interval_seconds = 30.0
bytes_per_mebibyte = 1024 * 1024
# No audio frames produced for this long means the decode side is wedged.
pipeline_stall_timeout_seconds = 60.0
# Must exceed the backend HTTP timeout so a slow /advance isn't abandoned
# (and its song lost) by the caller before the request itself gives up.
next_track_timeout_seconds = 15.0
tracemalloc_frames = 25


def probe_stream_server_root(config: StreamConfig) -> None:
    conn: HTTPConnection | None = None
    try:
        conn = HTTPConnection(config.host, config.port, timeout=2)
        conn.request("GET", "/")
        result = conn.getresponse()
        logging.debug(
            "Stream server startup probe response: %s for http://%s:%s/",
            result.status,
            config.host,
            config.port,
        )
    except Exception as e:
        raise RuntimeError(
            "Error probing stream server root URL "
            f"http://{config.host}:{config.port}/"
        ) from e
    finally:
        if conn is not None:
            conn.close()


async def stream_forever(
    config: StreamConfig,
    decoder: AudioTrackDecoderConstructor,
    connection: AudioSinkConstructor,
    performance_test: bool,
) -> None:
    loop = asyncio.get_running_loop()
    shutdown_requested = Event()
    worker_error: list[BaseException] = []
    pipeline: AudioPipeline | None = None
    worker: Thread | None = None
    first_track: TrackInfo | None = None
    process: psutil.Process | None = None

    if performance_test and not tracemalloc.is_tracing():
        tracemalloc.start(tracemalloc_frames)
        process = psutil.Process()
        next_memory_log_at = 0.0

    def log_memory_usage(pipeline: AudioPipeline | None, force: bool = False) -> None:
        if process is None:
            return

        nonlocal next_memory_log_at

        now = time.monotonic()
        if not force and now < next_memory_log_at:
            return
        next_memory_log_at = now + memory_log_interval_seconds

        try:
            rss_bytes = process.memory_info().rss
            thread_count = process.num_threads()
            traced_current, traced_peak = tracemalloc.get_traced_memory()
        except Exception as e:
            logging.debug("Unable to collect memory usage stats: %s", e)
            return

        print(
            "Memory usage after %s songs: rss=%.1fMiB python_current=%.1fMiB python_peak=%.1fMiB threads=%d"
            % (
                pipeline.track_change_counter if pipeline is not None else "???",
                rss_bytes / bytes_per_mebibyte,
                traced_current / bytes_per_mebibyte,
                traced_peak / bytes_per_mebibyte,
                thread_count,
            )
        )

    def should_stop_workers() -> bool:
        return shutdown_requested.is_set()

    def next_track_blocking() -> TrackInfo:
        if should_stop_workers():
            raise AudioPipelineGracefulShutdownError()
        future = asyncio.run_coroutine_threadsafe(
            get_next_track_from_rainwave(config.sid), loop
        )
        try:
            track_info = future.result(timeout=next_track_timeout_seconds)
            return track_info
        except Exception as e:
            future.cancel()
            if should_stop_workers():
                raise AudioPipelineGracefulShutdownError() from e
            raise RuntimeError("Error fetching next track") from e

    def mark_track_invalid_fire_and_forget(path: str) -> None:
        if should_stop_workers():
            return
        try:
            future = asyncio.run_coroutine_threadsafe(
                mark_track_invalid_on_rainwave(path), loop
            )
        except Exception:
            return

        def _ignore_mark_result(done_future: Future[None]) -> None:
            try:
                done_future.result()
            except Exception:
                pass

        future.add_done_callback(_ignore_mark_result)

    def worker_target() -> None:
        if pipeline is None or first_track is None:
            return
        try:
            pipeline.stream_tracks(first_track)
        except AudioPipelineGracefulShutdownError:
            shutdown_requested.set()
        except Exception as e:
            worker_error.append(e)
            shutdown_requested.set()

    try:
        if not performance_test:
            probe_stream_server_root(config)

        first_track = await get_next_track_from_rainwave(config.sid)

        pipeline = AudioPipeline(
            audio_track=decoder,
            config=config,
            get_next_track_from_rainwave=next_track_blocking,
            mark_track_invalid_on_rainwave=mark_track_invalid_fire_and_forget,
            server_connector=connection,
            should_stop=should_stop_workers,
            performance_test=performance_test,
        )
        worker = Thread(target=worker_target, daemon=True, name="AudioPipelineWorker")
        worker.start()

        while worker.is_alive():
            if performance_test:
                log_memory_usage(pipeline)
            if worker_error:
                raise worker_error[0]
            if not performance_test:
                idle_seconds = time.monotonic() - pipeline.last_progress
                if idle_seconds > pipeline_stall_timeout_seconds:
                    logging.error("Pipeline stalled; dumping all thread stacks.")
                    faulthandler.dump_traceback(all_threads=True)
                    raise AudioPipelineStalledError(
                        f"No audio produced for {idle_seconds:.0f}s."
                    )
            await asyncio.sleep(1)

        if worker_error:
            raise worker_error[0]
    except asyncio.CancelledError:
        shutdown_requested.set()
        raise
    finally:
        log_memory_usage(pipeline, force=True)
        shutdown_requested.set()

        worker_stopped = worker is None
        if worker is not None:
            worker.join(timeout=2.0)
            worker_stopped = not worker.is_alive()
        if not worker_stopped:
            logging.warning(
                "Worker did not stop within 2 seconds; continuing shutdown."
            )
