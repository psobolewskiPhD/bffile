"""Parallel reads with a pool of extra Java readers must match serial reads."""

from __future__ import annotations

import gc
import logging
import pickle
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil
import pytest

from bffile import BioFile, _reader_pool
from bffile._jimports import jimport
from bffile._lazy_array import _split_region
from bffile._reader_pool import ReaderPool

if TYPE_CHECKING:
    from pathlib import Path


def _read_both(path: Path, index: Any, resolution: int = 0) -> tuple:
    with BioFile(path) as serial, BioFile(path, max_readers=4) as par:
        expected = np.asarray(serial.as_array(resolution=resolution)[index])
        result = np.asarray(par.as_array(resolution=resolution)[index])
        assert serial._reader_pool is None
        return expected, result


def test_parallel_matches_serial_any_file(any_file: Path) -> None:
    """Whole lowest-resolution array of every series-0 test file."""
    with BioFile(any_file) as bf:
        if bf.as_array(resolution=-1).nbytes > 200_000_000:
            pytest.skip("array too large")
    expected, result = _read_both(any_file, np.s_[:], resolution=-1)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "index",
    [
        np.s_[0, 0, 0, 1000:3000, 1500:4100],  # many tiles, unaligned edges
        np.s_[0, 0, 0, 1000:3000, 1500:4100, 1],  # single RGB sample
        np.s_[0, 0, 0, 1000:3000, 1500:4100, 1:],  # RGB sample slice
        np.s_[0, 0, 0, 2000, 100:9000],  # squeezed Y: no spatial split
        np.s_[0, 0, 0, 100:9000, 2000],  # squeezed X: no spatial split
        np.s_[0, 0, 0, 300:301, 300:301],  # smaller than a tile
    ],
)
def test_tiled_region_split(pyramid_file: Path, index: tuple) -> None:
    expected, result = _read_both(pyramid_file, index)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "index",
    [
        np.s_[0],  # squeezed T
        np.s_[0, 1],  # squeezed T, C
        np.s_[0, :, 2],  # squeezed T, Z
        np.s_[:, :, :, 10],  # squeezed Y
        np.s_[0, :, :, 5:200, 7],  # squeezed T, X
    ],
)
def test_multi_plane(data_dir: Path, index: tuple) -> None:
    # 3 channels x 5 z: planes are read in parallel, each plane whole
    path = data_dir / "s_3_t_1_c_3_z_5.ome.tiff"
    expected, result = _read_both(path, index)
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("budget_in_planes", "n_readers"), [(1.5, 1), (2.5, 2), (99, 4)]
)
def test_readers_fit_in_java_heap(
    data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    budget_in_planes: float,
    n_readers: int,
) -> None:
    """Each reader holds one job (here a whole plane) in a Java array, so a
    parallel read uses only as many readers as fit in a serial read's budget."""
    path = data_dir / "s_3_t_1_c_3_z_5.ome.tiff"
    runs: list[int] = []
    real_run = ReaderPool.run

    def spy_run(self: ReaderPool, *args: Any) -> None:
        runs.append(args[-1])
        real_run(self, *args)

    monkeypatch.setattr(ReaderPool, "run", spy_run)
    with BioFile(path) as serial:
        expected = np.asarray(serial.as_array()[0])
    budget = int(budget_in_planes * expected[0, 0].nbytes)
    monkeypatch.setattr(BioFile, "_java_heap_budget", staticmethod(lambda: budget))
    with BioFile(path, max_readers=4) as bf:
        result = np.asarray(bf.as_array()[0])
        pool = bf._reader_pool
        assert pool is not None
        assert len(pool._idle) < n_readers
    np.testing.assert_array_equal(result, expected)
    assert runs == ([n_readers] if n_readers > 1 else [])


def test_closed_file_reads_with_its_own_reader(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed file is opened for one read, so extra readers would be opened
    and closed again on every read."""
    path = data_dir / "s_3_t_1_c_3_z_5.ome.tiff"
    with BioFile(path) as serial:
        expected = np.asarray(serial.as_array()[0])
    runs: list[Any] = []
    monkeypatch.setattr(ReaderPool, "run", lambda *args: runs.append(args))
    bf = BioFile(path, max_readers=4).open()
    bf.close()
    np.testing.assert_array_equal(np.asarray(bf.as_array()[0]), expected)
    assert runs == []
    assert bf.closed
    bf.destroy()


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("ND2_dims_p4z5t3c2y32x32.nd2", {"options": {"nativend2.chunkmap": False}}),
        ("s_3_t_1_c_3_z_5.czi", {"channel_filler": True}),
        ("example.gif", {}),  # indexed color: ChannelFiller is added automatically
    ],
)
def test_extra_readers_are_set_up_like_the_main_reader(
    data_dir: Path, name: str, kwargs: dict
) -> None:
    """Settings that affect pixels must reach the extra readers too."""
    ChannelFiller = jimport("loci.formats.ChannelFiller")

    def settings(r: Any) -> tuple:
        options = r.getMetadataOptions()
        fmt = r
        while hasattr(fmt, "getReader"):
            fmt = fmt.getReader()
        return (
            isinstance(r, ChannelFiller),
            str(fmt.getClass().getName()),
            bool(r.hasFlattenedResolutions()),
            {k: str(options.get(k)) for k in kwargs.get("options", {})},
        )

    with BioFile(data_dir / name, max_readers=2, **kwargs) as bf:
        pool = bf._reader_pool
        assert pool is not None
        extra = pool._factory()
        try:
            assert settings(extra) == settings(bf._java_reader)
        finally:
            extra.close()


def test_split_region() -> None:
    # untiled (full-width "tile"): never split
    assert _split_region(0, 100, 0, 50, 10, 50, 50, 100) == [(0, 100, 0, 50)]
    # chunks are native tiles, clipped to the region
    chunks = _split_region(100, 600, 500, 1100, 256, 256, 2000, 100)
    assert chunks == [
        (y0, y1, x0, x1)
        for y0, y1 in [(100, 256), (256, 512), (512, 600)]
        for x0, x1 in [(500, 512), (512, 768), (768, 1024), (1024, 1100)]
    ]
    # chunks grow (in whole tiles) to respect max_chunks
    chunks = _split_region(0, 4096, 0, 4096, 256, 256, 8192, max_chunks=16)
    assert len(chunks) <= 16
    assert all((y0 % 256, x0 % 256) == (0, 0) for y0, _, x0, _ in chunks)
    assert sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in chunks) == 4096**2


@pytest.mark.parametrize(
    ("name", "index", "full_close"),
    [
        ("CMU-1.svs", np.s_[0, 0, 0, :2048, :2048], True),  # tiles of one plane
        ("s_3_t_1_c_3_z_5.czi", np.s_[0], False),  # planes, fast reopen
    ],
)
def test_max_readers_counts_file_handles(
    data_dir: Path, name: str, index: tuple, full_close: bool
) -> None:
    abspath = str((data_dir / name).resolve())
    proc = psutil.Process()

    def n_handles() -> int:
        return [f.path for f in proc.open_files()].count(abspath)

    bf = BioFile(abspath, max_readers=4).open()
    assert bf._needs_full_close() == full_close
    if n_handles() != 1:  # extra readers are opened on first use
        pytest.skip("psutil does not list the file's handle (e.g. on Windows)")
    expected = np.asarray(bf.as_array()[index])
    assert n_handles() <= 4
    bf.close()
    assert n_handles() == 0

    # reopening and reading again reopens the extra readers
    bf.open()
    np.testing.assert_array_equal(np.asarray(bf.as_array()[index]), expected)
    assert n_handles() <= 4
    bf.destroy()
    assert n_handles() == 0


def test_files_share_reader_threads(pyramid_file: Path) -> None:
    """JPype never detaches a thread from the JVM, so pools must reuse threads."""

    def open_read_close() -> None:
        with BioFile(pyramid_file, max_readers=4) as bf:
            np.asarray(bf.as_array()[0, 0, 0, :1024, :1024])

    open_read_close()
    threads = jimport("java.lang.management.ManagementFactory").getThreadMXBean()
    before = threads.getThreadCount()
    for _ in range(5):
        open_read_close()
    assert threads.getThreadCount() - before < 3


def test_max_readers_must_be_positive(pyramid_file: Path) -> None:
    with pytest.raises(ValueError, match="max_readers"):
        BioFile(pyramid_file, max_readers=0)


def test_pickle_keeps_max_readers(pyramid_file: Path) -> None:
    with BioFile(pyramid_file, max_readers=3) as bf:
        restored = pickle.loads(pickle.dumps(bf))
        with restored:
            assert restored._max_readers == 3


class _FakeReaders:
    """Stands in for the Java reader factory, and records what it made."""

    def __init__(self) -> None:
        self.made: list[Any] = []

    def __call__(self) -> Any:
        self.made.append(object())  # the pool only hands readers to `fn`
        return self.made[-1]


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_pool_stops_after_an_error(error: type[BaseException]) -> None:
    done: list[int] = []

    def fn(r: Any, job: int) -> None:
        if job == 0:
            raise error
        time.sleep(0.01)
        done.append(job)

    readers = _FakeReaders()
    main_reader: Any = object()
    pool = ReaderPool(readers)
    with pytest.raises(error):
        pool.run(fn, range(100), main_reader, 4)
    assert len(done) < 10  # the other readers stopped after their current job
    assert len(pool._idle) == len(readers.made)  # and every pooled reader is back


def test_pool_waits_for_readers_when_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C while waiting must not leave a pooled reader in use."""
    real_wait = _reader_pool.wait
    interrupts = [KeyboardInterrupt()]

    def interrupted_wait(futures: Any) -> Any:
        if interrupts:
            raise interrupts.pop()
        return real_wait(futures)

    monkeypatch.setattr(_reader_pool, "wait", interrupted_wait)
    main_reader: Any = object()
    pooled_reader_busy = threading.Event()
    done: list[int] = []

    def fn(r: Any, job: int) -> None:
        if r is main_reader:
            assert pooled_reader_busy.wait(5)
        else:
            pooled_reader_busy.set()
            time.sleep(0.2)
        done.append(job)

    readers = _FakeReaders()
    pool = ReaderPool(readers)
    with pytest.raises(KeyboardInterrupt):
        pool.run(fn, [0, 1], main_reader, 2)
    assert sorted(done) == [0, 1]  # the pooled reader finished its job first
    assert len(pool._idle) == len(readers.made) == 1


def test_pool_skips_busy_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """With every shared thread busy (e.g. with another file's read), the
    caller's reader does all the jobs instead of waiting for a thread."""
    executor = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(_reader_pool, "_EXECUTOR", executor)
    release = threading.Event()
    executor.submit(release.wait, 5)
    readers = _FakeReaders()
    main_reader: Any = object()
    done: list[int] = []
    try:
        start = time.perf_counter()
        ReaderPool(readers).run(
            lambda r, job: done.append(job), range(8), main_reader, 4
        )
        assert time.perf_counter() - start < 1
    finally:
        release.set()
        executor.shutdown()
    assert sorted(done) == list(range(8))
    assert readers.made == []  # and no reader was opened for nothing


def test_pool_without_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """In an atexit handler, no new threads can start: the caller reads alone."""
    executor = ThreadPoolExecutor()
    executor.shutdown()
    monkeypatch.setattr(_reader_pool, "_EXECUTOR", executor)
    main_reader: Any = object()
    done: list[int] = []
    ReaderPool(_FakeReaders()).run(
        lambda r, job: done.append(job), range(8), main_reader, 4
    )
    assert sorted(done) == list(range(8))


def test_pool_reads_without_readers_that_fail_to_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An extra reader that can't open (e.g. too many open files) is skipped."""
    open_failed = threading.Event()

    def failing_factory() -> Any:
        open_failed.set()
        raise OSError("Too many open files")

    main_reader: Any = object()
    done: list[int] = []

    def fn(r: Any, job: int) -> None:
        if job == 0:  # leave job 1 for the extra reader until it has failed
            assert open_failed.wait(5)
        done.append(job)

    with caplog.at_level(logging.WARNING, logger="bffile"):
        ReaderPool(failing_factory).run(fn, [0, 1], main_reader, 2)
    assert sorted(done) == [0, 1]
    assert "Too many open files" in caplog.text


@pytest.mark.parametrize("failure", ["caller", "pooled", "interrupt"])
def test_pool_error_frees_job_data(
    failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed run must leave no reference cycle that keeps the jobs' data
    (e.g. a read's output array) alive until the next garbage collection."""
    if failure == "interrupt":  # Ctrl-C while waiting for the pooled reader
        interrupts = [KeyboardInterrupt()]
        real_wait = _reader_pool.wait

        def interrupted_wait(futures: Any) -> Any:
            if interrupts:
                raise interrupts.pop()
            return real_wait(futures)

        monkeypatch.setattr(_reader_pool, "wait", interrupted_wait)

    class Data:
        pass

    data = Data()
    data_ref = weakref.ref(data)
    main_reader: Any = object()
    pooled_job_started = threading.Event()

    # like a read job, which holds the output array
    def fn(r: Any, job: int, data: Data = data) -> None:
        if r is main_reader:
            if failure == "caller":
                raise ValueError
            assert pooled_job_started.wait(5)
        else:
            pooled_job_started.set()
            if failure == "pooled":
                raise ValueError

    pool = ReaderPool(_FakeReaders())
    gc.disable()
    try:
        try:
            pool.run(fn, [0, 1], main_reader, 2)
        except (ValueError, KeyboardInterrupt):
            pass
        del fn, data
        # a pool thread lets go of its job just after the job's future is done
        deadline = time.monotonic() + 5
        while data_ref() is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert data_ref() is None
    finally:
        gc.enable()


def test_pool_never_shares_a_reader_between_threads() -> None:
    """A Java reader serves one call at a time: no reader may run two jobs at
    once, including after its pool has been reused."""
    lock = threading.Lock()
    busy: set[Any] = set()
    shared: list[int] = []
    used: set[Any] = set()

    def fn(r: Any, job: int) -> None:
        with lock:
            if r in busy:
                shared.append(job)
            busy.add(r)
            used.add(r)
        time.sleep(0.001)
        with lock:
            busy.discard(r)

    main_reader: Any = object()
    pool = ReaderPool(_FakeReaders())
    for _ in range(5):
        pool.run(fn, range(50), main_reader, 4)
    assert shared == []
    assert len(used) > 1  # the extra readers did take jobs
