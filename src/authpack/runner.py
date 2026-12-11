"""Running parts in worker processes, within the machine's CPU and memory, surviving crashes."""

import logging
import multiprocessing
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from authpack.errors import AuthpackError

# memory a worker needs before it holds any data; MDS loads PyTorch through mosaicml-streaming
WORKER_BASE_BYTES = {"mds": 400 << 20, "parquet": 150 << 20}
MAX_CRASHES = 4


def resolve_workers(
    workers, reserve_memory, shard_size: int, largest: int, parts: int, to: str = "mds"
) -> int:
    """CPU cores minus one, fewer if the workers wouldn't fit in the free memory."""
    if workers is not None and workers < 1:
        raise AuthpackError("workers must be at least 1")
    import psutil

    memory = psutil.virtual_memory()
    if reserve_memory is None:
        reserve_memory = max(2 << 30, memory.total // 5)
    per_worker = WORKER_BASE_BYTES[to] + 3 * max(shard_size, largest)
    fits = max(1, (memory.available - reserve_memory) // per_worker)
    cores = max(1, (os.cpu_count() or 2) - 1)
    if workers is None and fits < min(cores, parts):
        logging.getLogger("authpack").warning(
            "memory limits this run to %d of %d workers (%.1f GB free, %.1f GB kept for the OS). "
            "Close other programs, or set --workers or --reserve-memory.",
            fits,
            cores,
            memory.available / 1024**3,
            reserve_memory / 1024**3,
        )
    wanted = workers if workers is not None else min(cores, fits)
    return max(1, min(wanted, parts))


def _exit_with_parent() -> None:
    """A worker must not outlive a killed parent: it would hold memory and keep writing."""
    parent = multiprocessing.parent_process()

    def watch() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def _pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_exit_with_parent,
    )


def run_parts(function, tasks: list, workers: int, state: Path, on_done) -> None:
    """Run every task. on_done(task) is called after each one and may raise to stop the run.

    When a worker dies (crash or out of memory) the pool is rebuilt with fewer workers. A part that
    was running during two crashes is then run alone, and the file it was reading when it died
    alone twice is skipped.
    """
    pending = list(tasks)
    crashes, alone_deaths = {}, {}
    pool = None
    try:
        while pending:
            suspects = [t for t in pending if crashes.get(t["index"], 0) >= 2]
            batch = suspects[:1] if suspects else pending
            size = 1 if suspects else workers
            pool = _pool(size)
            queue, running, broken = list(batch), {}, []
            while queue or running:
                while queue and len(running) < size and not broken:
                    task = queue.pop(0)
                    (state / "current" / f"{task['index']}.txt").unlink(missing_ok=True)
                    try:
                        running[pool.submit(function, task)] = task
                    except BrokenProcessPool:
                        broken.append(task)
                if not running:
                    break
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    task = running.pop(future)
                    try:
                        future.result()
                    except (BrokenProcessPool, MemoryError):
                        broken.append(task)
                        continue
                    pending.remove(task)
                    on_done(task)
            pool.shutdown()
            pool = None
            for task in broken:
                index = task["index"]
                crashes[index] = crashes.get(index, 0) + 1
                if size != 1:
                    continue
                alone_deaths[index] = alone_deaths.get(index, 0) + 1
                marker = state / "current" / f"{index}.txt"
                culprit = marker.read_text(encoding="utf-8") if marker.exists() else None
                if culprit and alone_deaths[index] >= 2 and culprit not in task["skip"]:
                    task["skip"].append(culprit)
                    alone_deaths[index] = 0
                    crashes[index] = 2
                elif crashes[index] >= MAX_CRASHES and not culprit:
                    raise AuthpackError(
                        "a worker process keeps crashing before reading any file. In a script, "
                        "call convert() under `if __name__ == '__main__':`"
                    )
            if broken:
                workers = max(1, workers // 2)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
