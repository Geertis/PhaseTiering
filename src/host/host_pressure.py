#!/usr/bin/env python3
"""
host_pressure.py — Host-wide memory/swap/PSI monitoring, closed-loop release
admission & AIMD active-concurrency governance, and an independent main-loop
stall watchdog for PhaseTiering v3 high-density deployments (pure stdlib).

Addresses failure modes observed at 2,200-VM scale (8.59 TiB nominal RAM,
4,400 vCPUs, memory.max/high=max, stagger_s=0):
  1. Host-wide pressure sensing (/proc/meminfo + /proc/pressure/{memory,io,cpu}
     + /proc/vmstat) fused with cgroup v2 watermarks so congestion governance,
     three-state cold-parking, and swap protection remain fully active even when
     cgroup memory.max / memory.high are set to `max`.
  2. Closed-loop release admission & AIMD active-concurrency capping gated on
     active VM count, host MemAvailable, host SwapFree, Memory/IO/CPU PSI, and
     reclaim queue backpressure — preventing stagger_s=0 thundering herds,
     260 GiB swap OOMs, and 100% PSI / 2.82 GiB MemAvailable collapse.
  3. Independent ControllerWatchdog thread that detects main epoll loop stalls
     within seconds and prints the live main-thread stack trace, kernel wchan,
     target VMM PID wchan, and live Memory/IO/CPU/swap attribution.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any

MIB = 1 << 20
GIB = 1 << 30
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def read_proc_meminfo() -> dict[str, int]:
    """Read key fields from /proc/meminfo in bytes (fast single-file read)."""
    want = {"MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree", "Dirty", "Writeback"}
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in want:
                parts = rest.split()
                if parts and parts[0].isdigit():
                    val = int(parts[0])
                    # /proc/meminfo reports values in kB (KiB)
                    out[key] = val * 1024
    except OSError:
        pass
    return out


def read_psi_file(path: Path) -> dict[str, float]:
    """Parse Linux PSI file (/proc/pressure/* or cgroup *.pressure)."""
    out = {
        "some_avg10": 0.0,
        "some_avg60": 0.0,
        "some_total_us": 0.0,
        "full_avg10": 0.0,
        "full_avg60": 0.0,
        "full_total_us": 0.0,
    }
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            kind = parts[0]
            if kind not in ("some", "full"):
                continue
            for tok in parts[1:]:
                k, sep, v = tok.partition("=")
                if not sep:
                    continue
                try:
                    if k == "avg10":
                        out[f"{kind}_avg10"] = float(v)
                    elif k == "avg60":
                        out[f"{kind}_avg60"] = float(v)
                    elif k == "total":
                        out[f"{kind}_total_us"] = float(v)
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def read_vmstat_swap() -> tuple[int, int]:
    """Read cumulative pswpin and pswpout page counters from /proc/vmstat."""
    pswpin = 0
    pswpout = 0
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("pswpin "):
                pswpin = int(line.split()[1])
            elif line.startswith("pswpout "):
                pswpout = int(line.split()[1])
    except (OSError, ValueError):
        pass
    return pswpin, pswpout


def read_host_snapshot() -> dict[str, Any]:
    """O(1) lightweight host-wide snapshot of memory, swap, PSI (mem/io/cpu), and vmstat."""
    mi = read_proc_meminfo()
    mem_total = mi.get("MemTotal", 0)
    mem_avail = mi.get("MemAvailable", mi.get("MemFree", 0))
    swap_total = mi.get("SwapTotal", 0)
    swap_free = mi.get("SwapFree", 0)
    mem_psi = read_psi_file(Path("/proc/pressure/memory"))
    io_psi = read_psi_file(Path("/proc/pressure/io"))
    cpu_psi = read_psi_file(Path("/proc/pressure/cpu"))
    pswpin, pswpout = read_vmstat_swap()
    return {
        "mem_total_bytes": mem_total,
        "mem_avail_bytes": mem_avail,
        "mem_total_mib": mem_total / MIB,
        "mem_avail_mib": mem_avail / MIB,
        "swap_total_bytes": swap_total,
        "swap_free_bytes": swap_free,
        "swap_total_mib": swap_total / MIB,
        "swap_free_mib": swap_free / MIB,
        "swap_used_mib": max(0, swap_total - swap_free) / MIB,
        "dirty_mib": mi.get("Dirty", 0) / MIB,
        "writeback_mib": mi.get("Writeback", 0) / MIB,
        "mem_psi": mem_psi,
        "io_psi": io_psi,
        "cpu_psi": cpu_psi,
        "pswpin": pswpin,
        "pswpout": pswpout,
    }


def compute_host_mem_ratio_high(
    mem_total_mib: float,
    mem_avail_mib: float,
    *,
    warn_mib: float | None = None,
    floor_mib: float | None = None,
    host_unbounded: bool = False,
) -> tuple[float, float, float]:
    """
    Map host MemAvailable to a normalized high-watermark pressure ratio aligned
    with PhaseTiering's cgroup thresholds (0.65 park / 0.75 zswap bypass / 0.85
    admit-gate & wait-donation / 0.93 congestion / >=1.00 emergency floor).

    In host-unbounded deployments (cgroup memory.high=max), scale warn_mib
    proportionally to MemTotal (25% free -> ~75% used starts proactive cold
    parking) without the 64 GiB shared-host cap so 1 TiB+ servers drain parked
    VMs well before DRAM approaches 94% utilization.

    Returns (host_ratio_high, warn_mib, floor_mib).
    """
    if mem_total_mib <= 0.0:
        return 0.0, 0.0, 0.0
    if floor_mib is None or floor_mib <= 0.0:
        if host_unbounded:
            floor_mib = max(4096.0, 0.05 * mem_total_mib)
        else:
            floor_mib = min(16384.0, max(2048.0, 0.04 * mem_total_mib))
    if warn_mib is None or warn_mib <= 0.0:
        if host_unbounded:
            warn_mib = max(8192.0, 0.25 * mem_total_mib)
        else:
            warn_mib = min(65536.0, max(8192.0, 0.12 * mem_total_mib))
    if warn_mib <= floor_mib + 512.0:
        warn_mib = floor_mib + max(1024.0, 0.04 * mem_total_mib)

    if mem_avail_mib >= warn_mib:
        # Plenty of host RAM available: stay safely below the 0.65 cold-park threshold
        # so small cgroup-bounded experiments on shared hosts are never disturbed.
        used_frac = max(0.0, min(1.0, 1.0 - (mem_avail_mib / mem_total_mib)))
        return round(0.60 * used_frac, 4), warn_mib, floor_mib

    if mem_avail_mib >= floor_mib:
        # Linear ramp across [warn_mib -> floor_mib] mapped to [0.65 -> 1.00].
        frac = (warn_mib - mem_avail_mib) / max(1.0, warn_mib - floor_mib)
        return round(0.65 + 0.35 * frac, 4), warn_mib, floor_mib

    # Below safety floor: exceed 1.0 proportionally to trigger full defense.
    deficit = (floor_mib - max(0.0, mem_avail_mib)) / max(1.0, floor_mib)
    return round(1.0 + deficit, 4), warn_mib, floor_mib


def format_swap_preflight_advisory(
    n_vms: int,
    guest_ram_mib: int,
    host_snap: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """
    Compute a pre-flight host memory + swap capacity summary and warn when host
    swap is tight for high-density oversubscription.
    Returns (message, is_warning).
    """
    snap = read_host_snapshot() if host_snap is None else host_snap
    nominal_gib = (n_vms * guest_ram_mib) / 1024.0
    mem_tot_gib = snap["mem_total_mib"] / 1024.0
    mem_avail_gib = snap["mem_avail_mib"] / 1024.0
    sw_tot_gib = snap["swap_total_mib"] / 1024.0
    sw_free_gib = snap["swap_free_mib"] / 1024.0
    # High-density parked SWE sandboxes typically peak around ~0.5 GiB/VM in swap
    # when total nominal memory significantly exceeds host DRAM.
    est_swap_need_gib = max(0.0, n_vms * 0.50 - max(0.0, mem_avail_gib - 32.0))
    warn = (n_vms >= 64) and (nominal_gib > mem_tot_gib * 1.5) and (sw_free_gib < est_swap_need_gib)
    base = (
        f"Host capacity preflight for n={n_vms} ({nominal_gib:.1f} GiB nominal): "
        f"MemAvail={mem_avail_gib:.1f}/{mem_tot_gib:.1f} GiB, "
        f"SwapFree={sw_free_gib:.1f}/{sw_tot_gib:.1f} GiB"
    )
    if warn:
        return (
            f"WARNING: {base} — free host swap ({sw_free_gib:.1f} GiB) is below "
            f"recommended high-density estimate (~{est_swap_need_gib:.0f} GiB); "
            f"admission control and swap guard will throttle releases to prevent host OOM.",
            True,
        )
    return base, False


class HostPressureMonitor:
    """
    Fuses cgroup v2 parent signals (when bounded) with live host-wide memory,
    swap, PSI (memory/io/cpu), and swap-I/O rate telemetry.
    """

    def __init__(
        self,
        *,
        pool_bytes: int = 0,
        high_bytes: int = 0,
        zswap_bytes: int = 0,
        swap_cap_bytes: int = 0,
        host_mem_warn_mib: float | None = None,
        host_mem_floor_mib: float | None = None,
        host_swap_reserve_ratio: float = 0.15,
    ) -> None:
        self.pool_bytes = max(0, int(pool_bytes))
        self.high_bytes = max(0, int(high_bytes))
        self.zswap_bytes = int(zswap_bytes)
        self.swap_cap_bytes = max(0, int(swap_cap_bytes))
        self.host_mem_warn_mib = host_mem_warn_mib
        self.host_mem_floor_mib = host_mem_floor_mib
        self.host_swap_reserve_ratio = max(0.02, min(0.50, float(host_swap_reserve_ratio)))

        snap0 = read_host_snapshot()
        self._prev_t = time.monotonic()
        self._prev_cg_high = 0
        self._prev_cg_psi_us = 0.0
        self._prev_host_mem_some_us = snap0["mem_psi"]["some_total_us"]
        self._prev_host_mem_full_us = snap0["mem_psi"]["full_total_us"]
        self._prev_host_io_full_us = snap0["io_psi"]["full_total_us"]
        self._prev_host_cpu_some_us = snap0["cpu_psi"]["some_total_us"]
        self._prev_pswpin = snap0["pswpin"]
        self._prev_pswpout = snap0["pswpout"]
        self.host_mem_total_mib = snap0["mem_total_mib"]
        self.host_swap_total_mib = snap0["swap_total_mib"]

    def reset_cg_baseline(self, cg_high_events: int, cg_psi_some_total_us: float) -> None:
        self._prev_cg_high = int(cg_high_events)
        self._prev_cg_psi_us = float(cg_psi_some_total_us)
        self._prev_t = time.monotonic()

    def sample(
        self,
        parent_stat: dict[str, Any],
        *,
        now: float | None = None,
        host_snap: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = time.monotonic() if now is None else now
        dt = max(1e-3, ts - self._prev_t)
        self._prev_t = ts

        snap = read_host_snapshot() if host_snap is None else host_snap
        mem_tot_mib = snap["mem_total_mib"]
        mem_avail_mib = snap["mem_avail_mib"]
        sw_tot_mib = snap["swap_total_mib"]
        sw_free_mib = snap["swap_free_mib"]
        self.host_mem_total_mib = mem_tot_mib
        self.host_swap_total_mib = sw_tot_mib

        # 1. Cgroup ratios (0.0 when memory.max / memory.high == max)
        cg_cur = parent_stat.get("current_bytes", 0)
        cg_sw_cur = parent_stat.get("swap_current_bytes", 0)
        cg_zsw_cur = parent_stat.get("zswap_current_bytes", 0)

        cg_ratio_max = (cg_cur / self.pool_bytes) if self.pool_bytes > 0 else 0.0
        cg_ratio_high = (cg_cur / self.high_bytes) if self.high_bytes > 0 else 0.0
        cg_swap_ratio = (cg_sw_cur / self.swap_cap_bytes) if self.swap_cap_bytes > 0 else 0.0
        if self.zswap_bytes > 0:
            zswap_ratio = cg_zsw_cur / self.zswap_bytes
        elif self.zswap_bytes == 0:
            zswap_ratio = 1.0
        else:
            # zswap_bytes < 0 means unbounded zswap
            zswap_ratio = 0.0

        cur_high_ev = int(parent_stat.get("events", {}).get("high", 0))
        d_high = max(0, cur_high_ev - self._prev_cg_high)
        self._prev_cg_high = cur_high_ev

        cur_cg_psi = float(parent_stat.get("psi_some_total_us", 0))
        cg_psi_pct = 100.0 * max(0.0, cur_cg_psi - self._prev_cg_psi_us) / (dt * 1e6)
        self._prev_cg_psi_us = cur_cg_psi

        # 2. Host-wide PSI deltas & swap I/O rates
        mp = snap["mem_psi"]
        ip = snap["io_psi"]
        cp = snap["cpu_psi"]

        host_mem_some_pct = 100.0 * max(0.0, mp["some_total_us"] - self._prev_host_mem_some_us) / (dt * 1e6)
        host_mem_full_pct = 100.0 * max(0.0, mp["full_total_us"] - self._prev_host_mem_full_us) / (dt * 1e6)
        host_io_full_pct = 100.0 * max(0.0, ip["full_total_us"] - self._prev_host_io_full_us) / (dt * 1e6)
        host_cpu_some_pct = 100.0 * max(0.0, cp["some_total_us"] - self._prev_host_cpu_some_us) / (dt * 1e6)
        self._prev_host_mem_some_us = mp["some_total_us"]
        self._prev_host_mem_full_us = mp["full_total_us"]
        self._prev_host_io_full_us = ip["full_total_us"]
        self._prev_host_cpu_some_us = cp["some_total_us"]

        d_pin = max(0, snap["pswpin"] - self._prev_pswpin)
        d_pout = max(0, snap["pswpout"] - self._prev_pswpout)
        self._prev_pswpin = snap["pswpin"]
        self._prev_pswpout = snap["pswpout"]
        swap_in_mibs = (d_pin * PAGE_BYTES) / (MIB * dt)
        swap_out_mibs = (d_pout * PAGE_BYTES) / (MIB * dt)

        # 3. Host-wide memory ratio & PSI elevation
        host_unbounded = (self.high_bytes <= 0)
        host_ratio_high, warn_mib, floor_mib = compute_host_mem_ratio_high(
            mem_tot_mib,
            mem_avail_mib,
            warn_mib=self.host_mem_warn_mib,
            floor_mib=self.host_mem_floor_mib,
            host_unbounded=host_unbounded,
        )
        # If host memory PSI itself is severe (e.g., NUMA/compaction stall),
        # elevate host_ratio_high even before MemAvailable crosses floor_mib.
        psi_elevated_ratio = 0.0
        if mp["full_avg10"] >= 5.0 or host_mem_full_pct >= 10.0 or mp["some_avg10"] >= 25.0:
            psi_elevated_ratio = 0.93
        elif mp["full_avg10"] >= 2.0 or mp["some_avg10"] >= 15.0:
            psi_elevated_ratio = 0.85
        elif mp["some_avg10"] >= 8.0:
            psi_elevated_ratio = 0.75

        eff_ratio_high = max(cg_ratio_high, host_ratio_high, psi_elevated_ratio)
        eff_ratio_max = max(cg_ratio_max, host_ratio_high)
        eff_psi_some_pct = max(cg_psi_pct, host_mem_some_pct)

        # 4. Host + cgroup swap guards
        host_swap_used_ratio = (
            max(0.0, min(1.0, 1.0 - (sw_free_mib / sw_tot_mib)))
            if sw_tot_mib > 0.0
            else 1.0
        )
        swap_reserve_mib = min(32768.0, max(2048.0, self.host_swap_reserve_ratio * sw_tot_mib)) if sw_tot_mib > 0.0 else 0.0
        swap_crit_mib = min(16384.0, max(1024.0, 0.08 * sw_tot_mib)) if sw_tot_mib > 0.0 else 0.0

        host_swap_tight = (sw_tot_mib <= 0.0) or (host_swap_used_ratio >= (1.0 - self.host_swap_reserve_ratio)) or (sw_free_mib < swap_reserve_mib)
        host_swap_blocks_admit = (sw_tot_mib > 0.0) and (
            (host_swap_used_ratio >= (1.0 - self.host_swap_reserve_ratio)) or (sw_free_mib < swap_reserve_mib)
        )
        host_swap_critical = (sw_tot_mib > 0.0) and ((host_swap_used_ratio >= 0.92) or (sw_free_mib < swap_crit_mib))

        cg_swap_tight = (self.swap_cap_bytes > 0) and (cg_swap_ratio >= 0.88)
        cg_swap_critical = (self.swap_cap_bytes > 0) and (cg_swap_ratio >= 0.94)

        swap_tight = cg_swap_tight or host_swap_tight
        swap_blocks_admission = cg_swap_tight or host_swap_blocks_admit
        swap_critical = cg_swap_critical or host_swap_critical

        # 5. Unified congestion signal + separate severe pause trigger
        # For host-unbounded servers, reserve active VM pausing for genuine severe
        # pressure (high PSI, critical floor, or >=0.96 ratio) while idle-peer
        # reclamation and admission gating already absorb moderate pressure at 0.65-0.95.
        raw_congested = (
            (d_high > 0)
            or (eff_ratio_high >= 0.93)
            or (eff_ratio_high >= 0.85 and eff_psi_some_pct >= 15.0)
            or (mem_tot_mib > 0.0 and mem_avail_mib < floor_mib)
            or (mp["full_avg10"] >= 5.0)
            or (mp["some_avg10"] >= 25.0)
            or swap_critical
        )
        severe_pause_pressure = (
            (d_high > 0)
            or (not host_unbounded and raw_congested)
            or (eff_ratio_high >= 0.96)
            or (mem_tot_mib > 0.0 and mem_avail_mib < floor_mib * 1.25)
            or (mp["full_avg10"] >= 5.0)
            or (mp["some_avg10"] >= 20.0)
            or swap_critical
        )

        # Effective high budget in bytes for active memory.low calculations
        if self.high_bytes > 0:
            eff_high_budget_bytes = self.high_bytes
        else:
            eff_high_budget_bytes = int(max(MIB, (mem_tot_mib - floor_mib) * MIB))

        # Bottleneck attribution for observability (memory vs swap/disk I/O vs CPU)
        if swap_critical:
            dominant = "swap_capacity"
        elif mp["full_avg10"] >= 5.0 or (mem_tot_mib > 0.0 and mem_avail_mib < floor_mib):
            dominant = "memory_stall"
        elif ip["full_avg10"] >= 20.0 or (swap_in_mibs + swap_out_mibs >= 256.0 and ip["some_avg10"] >= 15.0):
            dominant = "swap_io"
        elif cp["some_avg10"] >= 35.0:
            dominant = "cpu_oversub"
        elif mp["some_avg10"] >= 15.0 or eff_ratio_high >= 0.85:
            dominant = "memory_pressure"
        else:
            dominant = "healthy"

        return {
            "dt_s": dt,
            "cg_ratio_max": round(cg_ratio_max, 4),
            "cg_ratio_high": round(cg_ratio_high, 4),
            "cg_swap_ratio": round(cg_swap_ratio, 4),
            "zswap_ratio": round(zswap_ratio, 4),
            "d_high": d_high,
            "cur_high_ev": cur_high_ev,
            "cg_psi_some_pct": round(cg_psi_pct, 2),
            "host_mem_total_mib": round(mem_tot_mib, 1),
            "host_mem_avail_mib": round(mem_avail_mib, 1),
            "host_mem_warn_mib": round(warn_mib, 1),
            "host_mem_floor_mib": round(floor_mib, 1),
            "host_ratio_high": host_ratio_high,
            "host_swap_total_mib": round(sw_tot_mib, 1),
            "host_swap_free_mib": round(sw_free_mib, 1),
            "host_swap_used_mib": round(snap["swap_used_mib"], 1),
            "host_swap_used_ratio": round(host_swap_used_ratio, 4),
            "host_mem_psi_some_avg10": round(mp["some_avg10"], 2),
            "host_mem_psi_full_avg10": round(mp["full_avg10"], 2),
            "host_mem_psi_some_pct": round(host_mem_some_pct, 2),
            "host_mem_psi_full_pct": round(host_mem_full_pct, 2),
            "host_io_psi_some_avg10": round(ip["some_avg10"], 2),
            "host_io_psi_full_avg10": round(ip["full_avg10"], 2),
            "host_io_psi_full_pct": round(host_io_full_pct, 2),
            "host_cpu_psi_some_avg10": round(cp["some_avg10"], 2),
            "host_cpu_psi_some_pct": round(host_cpu_some_pct, 2),
            "swap_in_mibs": round(swap_in_mibs, 2),
            "swap_out_mibs": round(swap_out_mibs, 2),
            "eff_ratio_high": round(eff_ratio_high, 4),
            "eff_ratio_max": round(eff_ratio_max, 4),
            "eff_psi_some_pct": round(eff_psi_some_pct, 2),
            "eff_high_budget_bytes": eff_high_budget_bytes,
            "swap_tight": swap_tight,
            "swap_blocks_admission": swap_blocks_admission,
            "swap_critical": swap_critical,
            "raw_congested": raw_congested,
            "severe_pause_pressure": severe_pause_pressure,
            "dominant_bottleneck": dominant,
        }


class AdmissionAndConcurrencyController:
    """
    Closed-loop release admission gate + AIMD active-concurrency governor.

    Prevents stagger_s=0 thundering herds (e.g. releasing 2,200 VMs into 655
    simultaneously active VMs) by gating releases on:
      - adaptive active VM cap (bounded by VM host CPUs and shrunk via AIMD
        under memory/IO/CPU PSI or congestion),
      - per-tick release batch cap (so releasing never stalls the epoll loop),
      - effective memory high-watermark ratio & host MemAvailable headroom,
      - host/cgroup swap headroom (protecting against swap exhaustion OOM),
      - host Memory / IO / CPU PSI thresholds,
      - reclaim pool backpressure.
    """

    def __init__(
        self,
        n_vms: int,
        *,
        vm_host_cpus: int,
        vcpus_per_vm: int = 2,
        max_active_vms: int = 0,
        min_active_vms: int = 0,
        release_batch_cap: int = 0,
        enabled: bool = True,
        admit_mem_high_ratio: float = 0.82,
        admit_max_mem_psi_some: float = 15.0,
        admit_max_mem_psi_full: float = 3.0,
        admit_max_io_psi_full: float = 25.0,
        admit_max_cpu_psi_some: float = 40.0,
        aimd_backoff_cooldown_s: float = 3.0,
        aimd_recover_cooldown_s: float = 2.0,
    ) -> None:
        self.n_vms = max(1, int(n_vms))
        self.vm_host_cpus = max(1, int(vm_host_cpus))
        self.vcpus_per_vm = max(1, int(vcpus_per_vm))
        self.enabled = bool(enabled)

        cpu_derived_cap = max(2, self.vm_host_cpus // self.vcpus_per_vm)
        if max_active_vms > 0:
            self.max_active_vms = min(self.n_vms, int(max_active_vms))
        else:
            self.max_active_vms = min(self.n_vms, cpu_derived_cap)
        if min_active_vms > 0:
            self.min_active_vms = min(self.max_active_vms, max(1, int(min_active_vms)))
        elif self.max_active_vms > 32:
            # Never collapse active_cap down to 2 on large many-core hosts (avoids
            # starving hundreds of paused VMs past 300s step deadlines!).
            self.min_active_vms = min(self.max_active_vms, max(16, int(self.max_active_vms * 0.25)))
        else:
            self.min_active_vms = min(self.max_active_vms, 2)
        self.active_cap = self.max_active_vms

        if release_batch_cap > 0:
            self.release_batch_cap = int(release_batch_cap)
        else:
            # Smooth ramp: up to 16 VMs/tick at large scale, at least 2/tick.
            self.release_batch_cap = max(2, min(16, max(2, self.max_active_vms // 8)))

        self.admit_mem_high_ratio = float(admit_mem_high_ratio)
        self.admit_max_mem_psi_some = float(admit_max_mem_psi_some)
        self.admit_max_mem_psi_full = float(admit_max_mem_psi_full)
        self.admit_max_io_psi_full = float(admit_max_io_psi_full)
        self.admit_max_cpu_psi_some = float(admit_max_cpu_psi_some)
        self.aimd_backoff_cooldown_s = max(0.5, float(aimd_backoff_cooldown_s))
        self.aimd_recover_cooldown_s = max(0.5, float(aimd_recover_cooldown_s))

        self._last_backoff_t = 0.0
        self._last_recover_t = 0.0
        self.min_active_cap_observed = self.active_cap
        self.blocked_ticks = 0
        self.block_reasons: dict[str, int] = {}

    def update_active_cap(self, pressure: dict[str, Any], in_congestion: bool, now: float) -> int:
        """AIMD adjustment of target concurrent active VMs based on live pressure."""
        if not self.enabled:
            self.active_cap = self.max_active_vms
            return self.active_cap

        severe = (
            pressure.get("severe_pause_pressure", False)
            or pressure["swap_critical"]
            or pressure["eff_ratio_high"] >= 0.94
            or pressure["host_mem_psi_full_avg10"] >= 5.0
            or pressure["host_mem_psi_some_avg10"] >= 25.0
            or pressure["host_io_psi_full_avg10"] >= 35.0
        )
        moderate = (
            in_congestion
            or pressure["eff_ratio_high"] >= 0.85
            or pressure["swap_blocks_admission"]
            or pressure["host_mem_psi_some_avg10"] >= self.admit_max_mem_psi_some
            or pressure["host_io_psi_full_avg10"] >= self.admit_max_io_psi_full
            or pressure["host_cpu_psi_some_avg10"] >= self.admit_max_cpu_psi_some
        )
        calm = (
            not in_congestion
            and not pressure["swap_blocks_admission"]
            and pressure["eff_ratio_high"] < 0.78
            and pressure["host_mem_psi_some_avg10"] < 8.0
            and pressure["host_mem_psi_full_avg10"] < 1.0
            and pressure["host_io_psi_full_avg10"] < 12.0
            and pressure["host_cpu_psi_some_avg10"] < 25.0
        )

        if severe:
            if (now - self._last_backoff_t) >= self.aimd_backoff_cooldown_s:
                self._last_backoff_t = now
                self.active_cap = max(self.min_active_vms, int(self.active_cap * 0.85))
        elif moderate:
            if (now - self._last_backoff_t) >= self.aimd_backoff_cooldown_s:
                self._last_backoff_t = now
                self.active_cap = max(self.min_active_vms, int(self.active_cap * 0.93))
        elif calm and self.active_cap < self.max_active_vms:
            if (now - self._last_recover_t) >= self.aimd_recover_cooldown_s:
                self._last_recover_t = now
                step = max(2, min(16, self.max_active_vms // 10))
                self.active_cap = min(self.max_active_vms, self.active_cap + step)
        self.min_active_cap_observed = min(self.min_active_cap_observed, self.active_cap)
        return self.active_cap

    def can_admit(
        self,
        *,
        active_running: int,
        in_congestion: bool,
        pressure: dict[str, Any],
        reclaim_inflight: int = 0,
        max_reclaim_inflight: int = 32,
    ) -> tuple[bool, str]:
        """Return (allowed, reason). When disabled, always allows."""
        if not self.enabled:
            return True, ""

        reason = ""
        if active_running >= self.active_cap:
            reason = f"active_cap({active_running}/{self.active_cap})"
        elif in_congestion:
            reason = f"congestion({pressure['dominant_bottleneck']})"
        elif pressure["swap_blocks_admission"]:
            reason = f"swap_low(free={pressure['host_swap_free_mib']/1024:.1f}G)"
        elif pressure["eff_ratio_high"] >= self.admit_mem_high_ratio:
            reason = f"mem_high({pressure['eff_ratio_high']:.2f})"
        elif pressure["host_mem_psi_full_avg10"] >= self.admit_max_mem_psi_full:
            reason = f"mem_psi_full({pressure['host_mem_psi_full_avg10']:.1f}%)"
        elif pressure["host_mem_psi_some_avg10"] >= self.admit_max_mem_psi_some:
            reason = f"mem_psi_some({pressure['host_mem_psi_some_avg10']:.1f}%)"
        elif pressure["host_io_psi_full_avg10"] >= self.admit_max_io_psi_full:
            reason = f"io_psi_full({pressure['host_io_psi_full_avg10']:.1f}%)"
        elif pressure["host_cpu_psi_some_avg10"] >= self.admit_max_cpu_psi_some:
            reason = f"cpu_psi_some({pressure['host_cpu_psi_some_avg10']:.1f}%)"
        elif max_reclaim_inflight > 0 and reclaim_inflight >= max_reclaim_inflight:
            reason = f"reclaim_busy({reclaim_inflight}/{max_reclaim_inflight})"

        if reason:
            self.blocked_ticks += 1
            key = reason.split("(", 1)[0]
            self.block_reasons[key] = self.block_reasons.get(key, 0) + 1
            return False, reason
        return True, ""


def _read_wchan(path: Path) -> str:
    try:
        return path.read_text().strip() or "-"
    except OSError:
        return "?"


def _read_task_state(stat_path: Path) -> str:
    try:
        txt = stat_path.read_text()
        rp = txt.rfind(")")
        if rp >= 0:
            fields = txt[rp + 2:].split()
            if fields:
                return fields[0]
    except OSError:
        pass
    return "?"


class ControllerWatchdog:
    """
    Independent daemon thread monitoring main epoll loop heartbeats.
    If the main loop stalls longer than `stall_warn_s`, emits the live main
    thread Python stack, Linux kernel wchan/state, optional target VMM wchan,
    and host MemAvailable/SwapFree/PSI diagnostics to stderr.
    """

    def __init__(
        self,
        *,
        stall_warn_s: float = 10.0,
        report_cooldown_s: float = 30.0,
        check_interval_s: float = 2.0,
        stream: Any = None,
        journal=None,
    ) -> None:
        self.stall_warn_s = max(0.5, float(stall_warn_s))
        self.report_cooldown_s = max(1.0, float(report_cooldown_s))
        self.check_interval_s = max(0.1, min(float(check_interval_s), self.stall_warn_s / 2.0))
        self._stream = stream
        self.journal = journal

        self._main_tid = threading.get_ident()
        self._main_ktid = threading.get_native_id() if hasattr(threading, "get_native_id") else os.getpid()
        self._last_beat_t = time.monotonic()
        self._phase = "init"
        self._detail = ""
        self._target_pid = 0
        self._beat_seq = 0

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.stall_events: list[dict[str, Any]] = []

    def beat(self, phase: str, detail: str = "", target_pid: int = 0) -> None:
        self._phase = phase
        self._detail = detail
        self._target_pid = target_pid
        self._last_beat_t = time.monotonic()
        self._beat_seq += 1

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._main_tid = threading.get_ident()
        if hasattr(threading, "get_native_id"):
            self._main_ktid = threading.get_native_id()
        self._last_beat_t = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="pt-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        last_report_t = 0.0
        while not self._stop.wait(self.check_interval_s):
            now = time.monotonic()
            stall_s = now - self._last_beat_t
            if stall_s < self.stall_warn_s:
                continue
            if (now - last_report_t) < self.report_cooldown_s:
                continue
            last_report_t = now
            self._emit_stall_report(stall_s)

    def _emit_stall_report(self, stall_s: float) -> None:
        phase = self._phase
        detail = self._detail
        tpid = self._target_pid
        main_wchan = _read_wchan(Path(f"/proc/self/task/{self._main_ktid}/wchan"))
        main_state = _read_task_state(Path(f"/proc/self/task/{self._main_ktid}/stat"))
        target_wchan = _read_wchan(Path(f"/proc/{tpid}/wchan")) if tpid > 0 else "-"

        frame = sys._current_frames().get(self._main_tid)
        stack_lines = traceback.format_stack(frame) if frame is not None else ["<main frame unavailable>\n"]
        top_call = stack_lines[-1].strip().splitlines()[0] if stack_lines else "-"

        snap = read_host_snapshot()
        rec = {
            "stall_s": round(stall_s, 2),
            "phase": phase,
            "detail": detail,
            "target_pid": tpid,
            "main_state": main_state,
            "main_wchan": main_wchan,
            "target_wchan": target_wchan,
            "top_call": top_call,
            "host_mem_avail_mib": round(snap["mem_avail_mib"], 1),
            "host_swap_free_mib": round(snap["swap_free_mib"], 1),
            "mem_psi_some_avg10": round(snap["mem_psi"]["some_avg10"], 2),
            "mem_psi_full_avg10": round(snap["mem_psi"]["full_avg10"], 2),
            "io_psi_full_avg10": round(snap["io_psi"]["full_avg10"], 2),
            "cpu_psi_some_avg10": round(snap["cpu_psi"]["some_avg10"], 2),
        }
        if self.journal:
            self.journal.emit("watchdog", stack=stack_lines, **rec)
        if len(self.stall_events) < 100:
            self.stall_events.append(rec)

        out = self._stream if self._stream is not None else sys.stderr
        msg = (
            f"\n[WATCHDOG STALL {stall_s:.1f}s] phase={phase} detail={detail!r} "
            f"main_state={main_state} main_wchan={main_wchan} "
            f"target_pid={tpid} target_wchan={target_wchan} | "
            f"MemAvail={snap['mem_avail_mib']/1024:.2f}GiB SwapFree={snap['swap_free_mib']/1024:.2f}GiB "
            f"PSI(mem={snap['mem_psi']['some_avg10']:.1f}/{snap['mem_psi']['full_avg10']:.1f}%, "
            f"io={snap['io_psi']['full_avg10']:.1f}%, cpu={snap['cpu_psi']['some_avg10']:.1f}%)\n"
            + "".join(stack_lines[-6:])
        )
        try:
            out.write(msg)
            out.flush()
        except Exception:
            pass
