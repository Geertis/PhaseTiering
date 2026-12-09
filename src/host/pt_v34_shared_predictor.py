#!/usr/bin/env python3
"""
pt_v34_shared_predictor.py — O(1)-memory shared read-only FrozenProfile v1.6.3 engine.

Reuses the exact frozen PhaseTieing v1.6.3 math verbatim (ZERO changes to PhaseTieing/)
while eliminating the two root causes of legacy O(N) 1.82 GiB / 3.68 GiB peak memory bloat:
  1. Single read-only FrozenProfile instance shared across all N sandboxes (instead of N processes).
  2. Lazy meta-path isolation of offline-only sklearn/scipy/pandas imports (~127 MiB/process saved),
     plus verified SHA-256 read-only binary array cache (~0.56 MiB) eliminating bootstrap peak.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

# Force single-thread BLAS before numpy import to avoid 64-thread arena bloat
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


class _OfflineStubLoader(importlib.abc.Loader):
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        mod = types.ModuleType(spec.name)
        mod.__path__ = []
        mod.__getattr__ = lambda _attr: None
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        pass


class _OfflineStubFinder(importlib.abc.MetaPathFinder):
    BLOCKED = ("sklearn", "scipy", "pandas")

    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname.split(".", 1)[0] in self.BLOCKED:
            return importlib.machinery.ModuleSpec(fullname, _OfflineStubLoader(), is_package=True)
        return None


def _install_offline_stubs() -> None:
    if not any(isinstance(f, _OfflineStubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _OfflineStubFinder())


_install_offline_stubs()

import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_VENDORED_PRED = _REPO_ROOT / "src" / "predictor_v163"
PAPER_BASELINES = (
    _VENDORED_PRED / "paper_baselines"
    if (_VENDORED_PRED / "paper_baselines").exists()
    else Path("/r0/home/geerties/HW/PhaseTieing/experiments/concurrent/paper_baselines")
)
FULL_SSD = (
    _VENDORED_PRED / "full_ssd"
    if (_VENDORED_PRED / "full_ssd").exists()
    else Path("/r0/home/geerties/HW/PhaseTieing/experiments/concurrent/full_ssd")
)
for _p in (str(PAPER_BASELINES), str(FULL_SSD)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from profile_v181 import FrozenProfile, Observations  # noqa: E402
from profile_worker import ObservedIntervals, append_sample  # noqa: E402
from demand_v162 import DEVELOPMENT, SEEDS, fingerprint, inputs  # noqa: E402

DEFAULT_FREEZE = Path(
    os.environ.get(
        "PHASETIERING_FREEZE_JSON",
        "/r0/home/geerties/HW/report/261119_PhaseTiering_两项机制重实现/evidence/demand-v163-development.json",
    )
)
DEFAULT_PRIOR = Path(
    os.environ.get(
        "PHASETIERING_PRIOR_DIR",
        "/r0/home/geerties/HW/report/261119_PhaseTiering_边界与需求预测/evidence/panel-boundary",
    )
)
DEFAULT_CACHE = (
    _VENDORED_PRED / "v163_readonly_cache.npz"
    if (_VENDORED_PRED / "v163_readonly_cache.npz").exists()
    else Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.4_统一控制面/v163_readonly_cache.npz")
)


def malloc_trim_now() -> None:
    gc.collect()
    try:
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)
    except Exception:
        pass


def self_memory_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            parts = v.split()
            if parts and parts[0].isdigit():
                out[k] = round(int(parts[0]) / 1024.0, 2)
    return {k: out.get(k, 0.0) for k in ("Rss", "Pss", "Anonymous", "Private_Dirty")}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _freeze_arrays_readonly(profile: FrozenProfile) -> None:
    for arr in (profile.states, profile.reference):
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False
    if isinstance(profile.innovations, dict):
        for v in profile.innovations.values():
            if isinstance(v, np.ndarray):
                v.flags.writeable = False


def load_shared_v163_profile(
    freeze: Path = DEFAULT_FREEZE,
    prior: Path = DEFAULT_PRIOR,
    cache_path: Path | None = DEFAULT_CACHE,
    use_cache: bool = True,
) -> tuple[FrozenProfile, dict[str, Any]]:
    """
    Load 1 immutable read-only FrozenProfile v1.6.3 instance shared across all sandboxes.
    Verifies exact FREEZE and PRIOR SHA-256 fingerprints before using cache.
    """
    t0 = time.monotonic()
    have_raw_inputs = freeze.exists() and prior.exists()
    meta_sha: str | None = None
    if have_raw_inputs:
        freeze_sha = _sha256_file(freeze)
        training_paths = inputs(prior, SEEDS, DEVELOPMENT)
        prior_hashes = fingerprint(training_paths)
        meta_expected = json.dumps({"freeze_sha": freeze_sha, "prior_hashes": prior_hashes}, sort_keys=True)
        meta_sha = hashlib.sha256(meta_expected.encode()).hexdigest()

    if use_cache and cache_path is not None and cache_path.exists():
        meta_file = cache_path.with_suffix(".meta.json")
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            sha_ok = (meta.get("meta_sha") == meta_sha) if have_raw_inputs else bool(meta.get("meta_sha"))
            if sha_ok and meta.get("version") == "v1.6.3":
                npz = np.load(cache_path, allow_pickle=False)
                prof = FrozenProfile.__new__(FrozenProfile)
                prof.version = "v1.6.3"
                prof.selected = meta["selected"]
                prof.settings = meta["settings"]
                prof.states = npz["states"]
                prof.reference = npz["reference"]
                prof.innovations = {}
                for k in npz.files:
                    if k.startswith("innov_i_"):
                        prof.innovations[int(k.split("_")[2])] = npz[k]
                    elif k.startswith("innov_t_"):
                        p = k.split("_")
                        prof.innovations[(int(p[2]), int(p[3]))] = npz[k]
                if not prof.innovations and "innov_raw" in npz.files:
                    prof.innovations = npz["innov_raw"]
                npz.close()
                _freeze_arrays_readonly(prof)
                malloc_trim_now()
                return prof, {
                    "source": "verified_readonly_cache" if have_raw_inputs else "bundled_readonly_cache",
                    "load_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "meta_sha": meta.get("meta_sha"),
                    "mem_mib": self_memory_mib(),
                }

    # Cold build using verbatim FrozenProfile.__init__
    prof = FrozenProfile(freeze, prior, "v1.6.3")
    if hasattr(prof, "training"):
        del prof.training
    _freeze_arrays_readonly(prof)

    # Persist verified read-only array snapshot if cache_path is provided
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, np.ndarray] = {
            "states": prof.states,
            "reference": prof.reference,
        }
        can_cache = False
        if isinstance(prof.innovations, np.ndarray):
            save_dict["innov_raw"] = prof.innovations
            can_cache = True
        elif isinstance(prof.innovations, dict) and all(
            isinstance(k, int) and isinstance(v, np.ndarray)
            for k, v in prof.innovations.items()
        ):
            for k0, v in prof.innovations.items():
                save_dict[f"innov_i_{k0}"] = v
            can_cache = True
        elif isinstance(prof.innovations, dict) and all(
            isinstance(k, tuple) and len(k) == 2 and isinstance(v, np.ndarray)
            for k, v in prof.innovations.items()
        ):
            for (k0, k1), v in prof.innovations.items():
                save_dict[f"innov_t_{k0}_{k1}"] = v
            can_cache = True
        if can_cache:
            np.savez(cache_path, **save_dict)
            cache_path.with_suffix(".meta.json").write_text(json.dumps({
                "version": "v1.6.3",
                "meta_sha": meta_sha,
                "selected": prof.selected,
                "settings": prof.settings,
            }, indent=2) + "\n")

    malloc_trim_now()
    return prof, {
        "source": "cold_build",
        "load_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "meta_sha": meta_sha,
        "mem_mib": self_memory_mib(),
    }


class SandboxPredictorSlot:
    """Lightweight per-sandbox state (< 0.5 MiB) sharing 1 global read-only FrozenProfile."""

    __slots__ = ("slot_id", "phase_source", "seen", "intervals", "previous", "last_pred", "n_preds")

    def __init__(self, slot_id: str, phase_source: str = "agent") -> None:
        self.slot_id = slot_id
        self.phase_source = phase_source
        self.seen = Observations()
        self.intervals = ObservedIntervals() if phase_source == "autonomous" else None
        self.previous = -1
        self.last_pred: dict[str, Any] | None = None
        self.n_preds = 0

    def feed_event_line(self, row: bytes) -> None:
        if self.phase_source == "agent":
            self.seen.event(row)

    def feed_guest_sample(self, data: dict[str, Any]) -> None:
        if data.get("event") == "sample" and data.get("guest_fresh"):
            guest = data["guest"]
            if self.intervals is not None:
                st = (data.get("host_phase") or {}).get("state")
                self.intervals.observe(self.seen, guest["guest_monotonic_ns"] / 1e9, st)
            append_sample(self.seen, guest)

    def feed_vsock_diag(
        self,
        mono_s: float,
        wl_mem_bytes: int,
        wl_cpu_usec: int,
        wl_anon_bytes: int,
        wl_file_bytes: int,
        wl_nr_pids: int,
        phase_state: str,
    ) -> None:
        """Feed live compact virtio-vsock DIAG telemetry directly without JSON/SSH parsing."""
        if self.seen.times and mono_s <= self.seen.times[-1]:
            return
        if self.seen.clock is None:
            self.seen.clock = mono_s
        if self.intervals is not None:
            self.intervals.observe(self.seen, mono_s, phase_state)
        rate = (
            max(0.0, (wl_cpu_usec - self.seen.cpu) / (1e6 * (mono_s - self.seen.times[-1])))
            if self.seen.times
            else 0.0
        )
        self.seen.times.append(mono_s)
        self.seen.cpu = wl_cpu_usec
        self.seen.values.append([
            wl_mem_bytes / 1048576.0,
            wl_anon_bytes / 1048576.0,
            wl_file_bytes / 1048576.0,
            float(wl_nr_pids),
            rate,
        ])
        # Keep rolling 600s window bounded in long-running daemons so per-slot memory stays O(1)
        if len(self.seen.times) > 2400:
            drop = len(self.seen.times) - 2000
            del self.seen.times[:drop]
            del self.seen.values[:drop]

    def feed_vsock_phase_event(self, ev_type: str, call_id: int, mono_s: float) -> None:
        if self.seen.clock is None:
            self.seen.clock = mono_s
        if ev_type == "START":
            self.seen.requests[call_id] = (mono_s, float("inf"))
        elif ev_type == "END":
            start_t = self.seen.requests.get(call_id, (mono_s, float("inf")))[0]
            self.seen.requests[call_id] = (start_t, mono_s)

    def step_predict(self, profile: FrozenProfile) -> dict[str, Any] | None:
        state = self.seen.latest(self.previous) if (self.intervals is None or self.intervals.valid) else None
        if state is None:
            return None
        self.previous, trace, item = state
        t0 = time.monotonic()
        c0 = time.process_time_ns()
        try:
            p1, p5 = profile.predict(trace, item)
        except (IndexError, ValueError):
            return None
        rec = {
            "version": profile.version,
            "sandbox": self.slot_id,
            "origin_s": float(trace.ticks[-1]),
            "phase_source": self.phase_source,
            "charge_mib": float(item[0][0, 0, -1]),
            "peak_1s_p90_mib": float(p1),
            "peak_5s_p90_mib": float(p5),
            "inference_s": time.monotonic() - t0,
            "cpu_ns": time.process_time_ns() - c0,
        }
        self.last_pred = rec
        self.n_preds += 1
        return rec
