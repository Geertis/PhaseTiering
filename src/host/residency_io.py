"""Ordered, coalescing cgroup writes outside the host event loop."""

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import time


class ResidencyWriter:
    def __init__(self, workers: int = 4):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="residency")
        self._lock = Lock()
        self._pending: dict[Path, Future] = {}
        self._queued_at: dict[Path, float] = {}
        self._desired: dict[Path, dict[str, str]] = {}
        self._writes = self._errors = self._peak = 0
        self._slowest = self._max_submit = self._max_queue = 0.0

    def set(self, slot: dict, name: str, value: str) -> Future | None:
        """At most one job per VM. The cache tracks successful writes only."""
        started = time.monotonic()
        cg = slot["cg"]
        cache = slot["_cg_cache"]
        with self._lock:
            if cg in self._pending:
                # Even a change back to the cached value must override a write in flight.
                self._desired[cg][name] = value
                return self._pending[cg]
            if cache.get(name) == value:
                return None
            self._desired[cg] = {name: value}
            job = self._pool.submit(self._flush, cg, cache)
            self._queued_at[cg] = time.monotonic()
            self._max_submit = max(self._max_submit, self._queued_at[cg] - started)
            self._pending[cg] = job
            self._peak = max(self._peak, len(self._pending))
            return job

    def _flush(self, cg: Path, cache: dict[str, str]) -> None:
        with self._lock:
            self._max_queue = max(self._max_queue, time.monotonic() - self._queued_at[cg])
        while True:
            with self._lock:
                desired = self._desired[cg]
                if not desired:
                    del self._pending[cg], self._desired[cg], self._queued_at[cg]
                    return
                name = next(iter(desired))
                value = desired.pop(name)
                if cache.get(name) == value:
                    continue
            start = time.monotonic()
            try:
                (cg / name).write_text(value)
            except OSError:
                with self._lock:
                    cache.pop(name, None)
                    self._errors += 1
            else:
                with self._lock:
                    cache[name] = value
                    self._writes += 1
            with self._lock:
                self._slowest = max(self._slowest, time.monotonic() - start)

    def stats(self) -> dict:
        with self._lock:
            now = time.monotonic()
            oldest = next(iter(self._queued_at.values()), now)
            return dict(oldest_pending_ms=round((now - oldest) * 1000, 2),
                        pending=len(self._pending), peak_pending=self._peak,
                        writes=self._writes, errors=self._errors,
                        max_submit_ms=round(1000 * self._max_submit, 2),
                        max_queue_ms=round(1000 * self._max_queue, 2),
                        max_write_ms=round(1000 * self._slowest, 2))

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)
