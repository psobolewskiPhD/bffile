"""Extra Java readers for reading one file from several threads at once.

A Bio-Formats reader is stateful (current series/resolution, file pointer,
decoder buffers), so a single reader can only serve one `openBytes()` call at a
time. Opening the same file with several readers lets planes and tiles decode
concurrently: each reader has its own file handle, and JPype releases the GIL
while Java runs.
"""

from __future__ import annotations

import logging
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import suppress
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from concurrent.futures import Future

    from loci.formats import IFormatReader

T = TypeVar("T")

log = logging.getLogger("bffile")

# One set of threads for every pool, for the life of the process. JPype attaches
# a thread to the JVM on its first Java call and never detaches it, so threads
# that come and go (e.g. an executor per pool) would leak JVM threads.
_EXECUTOR = ThreadPoolExecutor(thread_name_prefix="bffile-reader")


class ReaderPool:
    """Extra readers that share jobs with the caller's own reader.

    They are opened on first use and kept until `close()`.
    """

    def __init__(self, factory: Callable[[], IFormatReader]) -> None:
        self._factory = factory
        self._idle: list[IFormatReader] = []
        self._lock = threading.Lock()

    def run(
        self,
        fn: Callable[[IFormatReader, T], None],
        jobs: Sequence[T],
        reader: IFormatReader,
        n_readers: int,
    ) -> None:
        """Call `fn(r, job)` for every job, on `reader` and on pooled readers.

        The calling thread works through the jobs with `reader`, while up to
        `n_readers - 1` pool threads do the same with pooled readers. Pooled
        readers are extras: one that cannot open, or whose thread is busy until
        the jobs run out, leaves its share to the others.

        Returns once every job is done. After an error or an interrupt, every
        reader stops after its current job, and the error is raised (one of
        them, if several jobs fail). Never returns or raises while a pooled
        reader is still in use, so the caller can close the pool right after.

        Not thread-safe: callers must not run two jobs lists on one pool at once.
        """
        todo: queue.SimpleQueue[T] = queue.SimpleQueue()
        for job in jobs:
            todo.put(job)

        def drop_jobs() -> None:
            with suppress(queue.Empty):
                while True:
                    todo.get_nowait()

        def drain(r: IFormatReader) -> None:
            while True:
                try:
                    job = todo.get_nowait()
                except queue.Empty:
                    return
                fn(r, job)

        def work() -> None:
            if todo.empty():
                return  # e.g. queued behind another file's read until now
            try:
                r = self._borrow()
            except Exception as e:  # e.g. too many open files
                log.warning("Could not open an extra reader for parallel reads: %s", e)
                return  # the other readers do its share of the jobs
            try:
                drain(r)
            except BaseException:
                drop_jobs()  # the other readers stop after their current job
                raise
            finally:
                with self._lock:
                    self._idle.append(r)

        futures: list[Future[None]] = []
        try:
            for _ in range(min(n_readers, len(jobs)) - 1):
                try:
                    futures.append(_EXECUTOR.submit(work))
                except RuntimeError:  # e.g. in an atexit handler: no new threads
                    break
            drain(reader)
        finally:
            drop_jobs()  # after an error or interrupt: the queue is empty otherwise
            # a worker that has not started has no jobs left, so it is cancelled
            # (and wait() would block on a cancelled future until it is dequeued)
            futures = [f for f in futures if not f.cancel()]
            _wait_for_all(futures)
        # pop each future before raising its error: one still in a local would
        # make a cycle (error -> traceback -> this frame -> future -> error) that
        # keeps the jobs' data, e.g. the output array, until garbage collection
        while futures:
            futures.pop(0).result()

    def _borrow(self) -> IFormatReader:
        with self._lock:
            if self._idle:
                return self._idle.pop()
        return self._factory()

    def close(self) -> None:
        """Close every pooled reader. Must not be called during `run()`.

        The pool can still be used afterwards: it opens new readers as needed.
        """
        with self._lock:
            readers, self._idle = self._idle, []
        for reader in readers:
            with suppress(Exception):
                reader.close()


def _wait_for_all(futures: Sequence[Future[None]]) -> None:
    """Wait until every future is done, even if interrupted (e.g. by Ctrl-C).

    Python cannot stop a Java call on another thread, so the wait lasts until
    each pooled reader finishes its current job (`run()` has already dropped
    the rest). An interrupt during the wait, e.g. a second Ctrl-C, does not end
    it early: it is raised once every future is done.
    """
    try:
        wait(futures)
    except BaseException:
        _wait_for_all(futures)
        raise
