"""Nonblocking telemetry and wake admission for the v3.5 replay loop."""
from __future__ import annotations

import json
import os
from pathlib import Path
from queue import SimpleQueue
import re
import threading
import time
from collections import OrderedDict


class Journal:
    """Append complete JSON lines on a dedicated thread, independent of epoll."""
    def __init__(self, path: Path):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.run = time.time_ns()
        # Preserve earlier attempts, including a partial last line after SIGKILL.
        if path.exists():
            path.rename(path.with_name(f"{path.stem}-before-{self.run}.jsonl"))
        self.file = path.open("x", encoding="utf-8")
        self.origin = time.monotonic()
        self.queue = SimpleQueue()
        self.error = None
        self.thread = threading.Thread(target=self._write, name="replay-journal", daemon=True)
        self.thread.start()

    def emit(self, kind, **fields):
        if self.error:
            return  # Never interrupt a resume operation on a logging failure.
        self.queue.put(dict(run=self.run, event=kind, t_s=round(time.monotonic() - self.origin, 6), **fields))

    def _write(self):
        try:
            last_sync = time.monotonic()
            while True:
                rec = self.queue.get()
                if rec is None:
                    break
                self.file.write(json.dumps(rec, separators=(",", ":")) + "\n")
                if self.queue.empty() or time.monotonic() - last_sync >= 1:
                    self.file.flush()
                if time.monotonic() - last_sync >= 1:
                    os.fdatasync(self.file.fileno())
                    last_sync = time.monotonic()
            self.file.flush()
            os.fdatasync(self.file.fileno())
        except Exception as exc:
            self.error = exc
        finally:
            self.file.close()

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.error:
            raise RuntimeError("replay journal failed") from self.error


def read_currents(batch):
    # Timestamp before opening the file so slow reads cannot look fresh.
    samples = {}
    for lane, cg in batch:
        started = time.monotonic()
        try:
            value = int((cg / "memory.current").read_text())
        except (OSError, ValueError):
            continue
        samples[lane] = (started, value)
    return samples


def sample_pressure(root, control, read_parent, read_host):
    started = time.monotonic()
    return started, read_parent(root), read_host(), read_currents([(-1, control)])


def reserved(slot):
    # Legacy guests can start at any time. Keep their reservation across WAIT.
    return (slot["released"] and not slot["done"] and not slot["replay_finishing"]
            and (not slot.get("gated") or slot["state"] == "ACTIVE"))


class WakeQueue:
    """FIFO. Grants consume ACTIVE capacity before the guest receives its ACK."""
    def __init__(self, swap_limit):
        self.pending = OrderedDict()
        self.swap_limit = swap_limit
        self.last_grant = float("-inf")
        self.peak = self.grants = 0
        self.max_wait = 0.0

    def enqueue(self, slot, cid, now):
        self.pending.setdefault(slot["lane"], (slot, cid, now))
        self.peak = max(self.peak, len(self.pending))

    def admit(self, now, occupied, cap, batch, pressure, stale, congestion, grant):
        headroom = pressure["host_mem_avail_mib"] - pressure["host_mem_floor_mib"]
        limited = (congestion or pressure.get("swap_critical", False)
                   or pressure.get("eff_ratio_high", 0) >= 0.93
                   or pressure["host_mem_psi_full_avg10"] >= 3
                   or pressure["host_io_psi_full_avg10"] >= 25
                   or (self.swap_limit > 0 and pressure["swap_in_mibs"] >= self.swap_limit))
        count = 0
        while self.pending and count < batch and occupied + count < cap:
            lane, (slot, cid, queued) = next(iter(self.pending.items()))
            if slot["done"] or slot["replay_finishing"] or slot["mux"].closed:
                del self.pending[lane]
                continue
            # Reserve the nonresident part of the most recent observed working set.
            cold = slot["state"] == "COLD_PARKED"
            estimate = max(128 if cold else 32, slot.get("working_mib", 256) - slot.get("resident_mib", 0))
            # At most one probe per second when all tools have drained under pressure.
            probe = occupied + count == 0 and now - self.last_grant >= 1
            if stale or (limited and not probe) or (headroom < estimate and not (probe and headroom > 0)):
                break
            del self.pending[lane]
            if not grant(slot, cid, now - queued, estimate):
                continue
            headroom -= estimate
            count += 1
            self.grants += 1
            self.max_wait = max(self.max_wait, now - queued)
            self.last_grant = now
        return count


class Predictor:
    """One owner for all predictor state. Coalesce expensive inference per VM."""
    def __init__(self, profile):
        self.profile = profile
        self.queue = SimpleQueue()
        self.pending = {}
        self.lock = threading.Lock()
        self.coalesced = self.errors = 0
        self.thread = threading.Thread(target=self._run, name="predict", daemon=True)
        self.thread.start()

    def feed(self, pred, phase, args):
        with self.lock:
            if pred not in self.pending:
                self.pending[pred] = []
                self.queue.put(pred)
            items = self.pending[pred]
            if not phase and items and not items[-1][0]:
                items.pop()
                self.coalesced += 1
            items.append((phase, args))

    def _run(self):
        while (pred := self.queue.get()) is not None:
            with self.lock:
                items = self.pending.pop(pred)
            try:
                for phase, args in items:
                    if phase:
                        pred.feed_vsock_phase_event(*args)
                    else:
                        pred.feed_vsock_diag(*args)
                if not items[-1][0]:
                    pred.step_predict(self.profile)
            except Exception:
                self.errors += 1

    def close(self):
        self.queue.put(None)
        self.thread.join()


def audit_io(batch, get_api, journal):
    for s in batch:
        counters = get_api(s["api_sock"], "vm.counters", 0.15)
        disks = {k: v for k, v in counters.items() if isinstance(v, dict) and "read_bytes" in v}
        journal.emit("disk", slot=s["lane"], state=s["state"], disks=disks, available=bool(disks))


def count_signal_retries(path, lane, journal):
    try:
        with path.open("rb") as log:
            count = sum(bool(re.search(rb"(?i)(?:vcpu|signal).*retr(?:y|ies)", line)) for line in log)
    except OSError:
        count = None
    journal.emit("vmm_exit", slot=lane, signal_retries=count)
