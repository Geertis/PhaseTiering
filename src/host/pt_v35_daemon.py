#!/usr/bin/env python3
"""
pt_v35_daemon.py — PhaseTiering v3.5: Three-State Residency (ACTIVE / WARM-WAIT / COLD-PARKED)
+ Wave-Staggered High-Density Boot + 30-VM NUMA-1 Scaling built cleanly on v3.4 unified daemon.

Exact single-mechanism increment over v3.4 (--residency-mode three-state vs two-state):
  - State 1 (ACTIVE):      memory.zswap.max=max, priority-weighted memory.low protection.
  - State 2 (WARM-WAIT):   0.8s <= wait_age < T_park -> v3.2 semantic MADV_PAGEOUT keeping
                           Tier-4 hot core in DRAM (~128 MiB shmem), memory.zswap.max=max.
  - State 3 (COLD-PARKED): wait_age >= T_park (adaptive 8s / 4s / 2s by parent_ratio_high) ->
                           memory.low=0, memory.zswap.max=0 (bypass zswap -> NVMe SSD so parked
                           VMs never pollute zswap for active/warm peers), Host deep memory.reclaim
                           down to cold_park_target_mib (~32 MiB DRAM; Guest stays in HLT for
                           1.2 ms wakeup with zero kvmclock freeze!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HOST_SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = HOST_SRC_DIR.parents[1]
V35_DIR = Path(os.environ.get("PHASETIERING_V35_OUT", str(REPO_ROOT / "results" / "v3.5")))
if str(HOST_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_SRC_DIR))

from replay_control import (Journal, Predictor, WakeQueue, audit_io, count_signal_retries,
                            read_currents, reserved, sample_pressure)
from residency_io import ResidencyWriter  # noqa: E402
from pt_v34_shared_predictor import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_FREEZE,
    DEFAULT_PRIOR,
    SandboxPredictorSlot,
    load_shared_v163_profile,
    malloc_trim_now,
    self_memory_mib,
)
from pt_v34_daemon import (  # noqa: E402
    ART_BASE,
    CH_BIN,
    CLASSIC_CASES_JSON,
    CMDLINE,
    CONTROL_CPUS,
    GIB,
    GO763_CASES_JSON,
    HOST_NODE,
    KERNEL,
    MIB,
    PR_SET_THP_DISABLE,
    ROOT_VSOCK_BASE,
    VSOCK_PORT,
    AdmissionAndConcurrencyController,
    ControllerWatchdog,
    HostPressureMonitor,
    HostVMHelper,
    InsufficientFDLimitError,
    VsockMuxClient,
    apply_host_pageout,
    audit_numa_n2_batch,
    build_replay_script,
    ch_api_put,
    cleanup_cgroup,
    configure_zswap,
    count_open_fds,
    default_auto_raise_nofile,
    default_target_nofile,
    discover_gpa_hva_zones,
    emergency_reclaim_slot,
    ensure_fd_limit,
    estimate_slot_shmem_mib,
    format_fd_preflight_summary,
    format_swap_preflight_advisory,
    harvest_api_result,
    has_numa_node2,
    has_pending_refault_batches,
    libc,
    paging_delta,
    pause_slot_worker,
    read_cg_summary,
    read_host_snapshot,
    read_parent_fast_stats,
    read_slot_fast_stats,
    read_slot_mem_stat_batch,
    read_slot_paging,
    resume_slot_worker,
    sh,
    sync_mux_events,
    update_refault_protect_on_end,
    vm_get,
    vmm_numa_mib,
)

WORK_BASE = Path("/var/tmp/geerties-pt-v35")
SWE55_IMG_DIR = Path("/var/tmp/geerties-pt-v35-swe-imgs")
SWE55_CASES_DIR = Path("/r0/home/geerties/HW/report/261201_AgentBenchmark_全轨迹/cases")

# All 30 distinct 2-vCPU pairs on NUMA Node 1 (36-63 = 14 pairs, 96-127 = 16 pairs; 32-35 = control)
NUMA1_CPU_PAIRS: list[tuple[int, int]] = (
    [(36 + 2 * i, 37 + 2 * i) for i in range(14)]
    + [(96 + 2 * i, 97 + 2 * i) for i in range(16)]
)


def parse_cpu_spec(spec: str) -> list[int]:
    """Parse Linux cpuset specification like '32-35' or '4-383' into sorted CPU IDs."""
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def build_cpu_pairs(vm_cpus_spec: str) -> list[tuple[int, int]]:
    if not vm_cpus_spec.strip():
        return list(NUMA1_CPU_PAIRS)
    cpus = parse_cpu_spec(vm_cpus_spec)
    if len(cpus) < 2:
        raise ValueError(f"--vm-cpus must contain at least 2 CPUs, got: {vm_cpus_spec!r}")
    return [(cpus[i], cpus[i + 1]) for i in range(0, len(cpus) - 1, 2)]


def make_swe55_case(case_id: str, ext4_path: Path) -> dict[str, Any]:
    return {
        "name": case_id,
        "trace": str(SWE55_CASES_DIR / case_id),
        "golden": str(ext4_path),
        "guard": False,
        "pytest_compat": False,
    }


def load_v35_specs(suite: str, n_vms: int, stagger_override: float | None = None) -> tuple[list[dict[str, Any]], float]:
    classic = json.loads(CLASSIC_CASES_JSON.read_text())
    go763 = json.loads(GO763_CASES_JSON.read_text())[0]
    dask, numba, pydicom, streamlink = classic[0], classic[1], classic[2], classic[3]

    happy_dom = make_swe55_case("capricorn86__happy-dom-824", SWE55_IMG_DIR / "happy-dom-824.ext4")
    datree = make_swe55_case("datreeio__datree-401", SWE55_IMG_DIR / "datree-401.ext4")
    go_ceph = make_swe55_case("ceph__go-ceph-889", SWE55_IMG_DIR / "go-ceph-889.ext4")

    if suite == "go763":
        specs = [
            {"role": "trace", "priority": 0, "label": f"go763-{i}", "case": go763}
            for i in range(n_vms)
        ]
        stagger = 10.0 if stagger_override is None else stagger_override
        return specs, stagger

    if suite == "mixed-n8":
        # 8-VM diverse multi-language SWE mix for Exp 2 Three-State vs Two-State ablation
        specs = [
            {"role": "trace", "priority": 0, "label": "pydicom-0", "case": pydicom},
            {"role": "trace", "priority": 0, "label": "dask-1", "case": dask},
            {"role": "trace", "priority": 1, "label": "happy-dom-2", "case": happy_dom},
            {"role": "trace", "priority": 1, "label": "datree-3", "case": datree},
            {"role": "trace", "priority": 1, "label": "streamlink-4", "case": streamlink},
            {"role": "trace", "priority": 1, "label": "go763-5", "case": go763},
            {"role": "trace", "priority": 1, "label": "go763-6", "case": go763},
            {"role": "trace", "priority": 1, "label": "go-ceph-7", "case": go_ceph},
        ]
        stagger = 5.0 if stagger_override is None else stagger_override
        return specs, stagger

    if suite == "swe55-mixed-n12":
        # 12-VM diverse multi-language heavy-peak SWE burst (all 12 arrive within 10s window!)
        specs = [
            {"role": "trace", "priority": 0, "label": "pydicom-hp-0", "case": pydicom},
            {"role": "trace", "priority": 0, "label": "dask-hp-1", "case": dask},
            {"role": "trace", "priority": 1, "label": "happy-dom-2", "case": happy_dom},
            {"role": "trace", "priority": 1, "label": "happy-dom-3", "case": happy_dom},
            {"role": "trace", "priority": 1, "label": "datree-4", "case": datree},
            {"role": "trace", "priority": 1, "label": "datree-5", "case": datree},
            {"role": "trace", "priority": 1, "label": "streamlink-6", "case": streamlink},
            {"role": "trace", "priority": 1, "label": "streamlink-7", "case": streamlink},
            {"role": "trace", "priority": 1, "label": "go763-8", "case": go763},
            {"role": "trace", "priority": 1, "label": "go763-9", "case": go763},
            {"role": "trace", "priority": 1, "label": "go-ceph-10", "case": go_ceph},
            {"role": "trace", "priority": 1, "label": "go-ceph-11", "case": go_ceph},
        ]
        stagger = 0.9 if stagger_override is None else stagger_override
        return specs, stagger

    if suite == "swe55-mixed-n16":
        # 16-VM extreme diverse multi-language heavy-peak SWE burst (96 GiB nominal / ~16 GiB peak sum in 6 GiB!)
        # Fits cleanly within the unmodified 8 GiB /dev/dm-1 host swap partition while stressing 16x oversubscription.
        base12, _ = load_v35_specs("swe55-mixed-n12", 12, stagger_override)
        extra4 = [
            {"role": "trace", "priority": 1, "label": "datree-12", "case": datree},
            {"role": "trace", "priority": 1, "label": "streamlink-13", "case": streamlink},
            {"role": "trace", "priority": 1, "label": "go763-14", "case": go763},
            {"role": "trace", "priority": 1, "label": "go-ceph-15", "case": go_ceph},
        ]
        stagger = 0.65 if stagger_override is None else stagger_override
        return base12 + extra4, stagger

    raise ValueError(f"Unknown v3.5 suite: {suite}")


def _stage_one_golden(case: dict[str, Any], dst_ext4: Path) -> None:
    """Copy a golden ext4 once and stage replay artifacts into it, then evict host page cache."""
    sh(["cp", "--reflink=auto", "--sparse=auto", case["golden"], str(dst_ext4)], timeout=300)
    mnt = dst_ext4.parent / f"mnt_{dst_ext4.stem}"
    mnt.mkdir(exist_ok=True)
    sh(["mount", "-o", "loop", str(dst_ext4), str(mnt)])
    try:
        art_dir = ART_BASE / ("vmm-v77-hardware-ssd-readguard" if case.get("guard") else "vmm-v77-hardware-ssd")
        trace_dir = Path(case["trace"])
        tmp_d = mnt / "tmp"
        tmp_d.mkdir(exist_ok=True)
        shutil.copy2(art_dir / "rg", tmp_d / "rg"); os.chmod(tmp_d / "rg", 0o755)
        shutil.copy2(art_dir / "policy_exec", tmp_d / "policy_exec"); os.chmod(tmp_d / "policy_exec", 0o755)
        shutil.copy2(art_dir / "replay_agentcgroup.py", tmp_d / "replay_agentcgroup.py"); os.chmod(tmp_d / "replay_agentcgroup.py", 0o755)
        shutil.copy2(art_dir / "tool_features.py", tmp_d / "tool_features.py")
        shutil.copy2(trace_dir / "tool_calls.json", tmp_d / "tool_calls.json")
        if (trace_dir / "trace.jsonl").exists():
            shutil.copy2(trace_dir / "trace.jsonl", tmp_d / "trace.jsonl")
        if case.get("pytest_compat"):
            deps_d = mnt / "opt/replay-deps"
            deps_d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(art_dir / "vmm_pytest_compat.py", deps_d / "vmm_pytest_compat.py")
        replay_sh = tmp_d / "replay_v34.sh"
        # Only the phase socket waits for a permit. Tool timeouts are unchanged.
        replay_sh.write_text(build_replay_script(case, phase_ack_timeout_s=0))
        os.chmod(replay_sh, 0o755)
        (mnt / "out").mkdir(exist_ok=True)
    finally:
        sh(["umount", str(mnt)])
        mnt.rmdir()
    fd = os.open(str(dst_ext4), os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def prepare_disks_v35(work_dir: Path, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Fast parallel disk staging for up to 24+ VMs:
    Deduplicates golden mount-staging per unique case, then copies cleanly in parallel with
    POSIX_FADV_DONTNEED so Host page cache stays 0 and direct=on has zero double-caching!
    """
    t0 = time.monotonic()
    templates_dir = work_dir / "_templates"
    templates_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage each unique case once
    staged_map: dict[tuple[str, str], Path] = {}
    for sp in specs:
        c = sp["case"]
        if c is None:
            continue
        key = (c["golden"], c["trace"])
        if key not in staged_map:
            tpl = templates_dir / f"tpl_{len(staged_map)}.ext4"
            _stage_one_golden(c, tpl)
            staged_map[key] = tpl

    # 2. Fan out per-slot root overlays + workload.ext4 copies in parallel
    def build_slot(i: int, sp: dict[str, Any]) -> dict[str, Any]:
        sdir = work_dir / f"slot-{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        root_qcow = sdir / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_VSOCK_BASE), str(root_qcow)])
        work_ext4 = None
        if sp["case"] is not None:
            c = sp["case"]
            tpl = staged_map[(c["golden"], c["trace"])]
            work_ext4 = sdir / "workload.ext4"
            sh(["cp", "--reflink=auto", "--sparse=auto", str(tpl), str(work_ext4)], timeout=300)
            fd = os.open(str(work_ext4), os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        return {"dir": sdir, "root": root_qcow, "workload": work_ext4}

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(build_slot, i, sp) for i, sp in enumerate(specs)]
        disks = [f.result() for f in futs]

    # Remove templates right away to save /var/tmp space before running!
    shutil.rmtree(templates_dir, ignore_errors=True)
    print(f"Prepared {len(disks)} zero-SSH disk sets in {time.monotonic() - t0:.1f}s ({work_dir})", flush=True)
    return disks


RESUME_RESERVE_S = 0.5  # One VMM API timeout.


def run_pause_slice(proc, sock, duration: float, wake: threading.Event, started: Future,
                    stopping: threading.Event, cid: int, used: float, journal=None, lane=None, seq=None) -> dict:
    """One worker owns both API calls, even if epoll never harvests the pause."""
    try:
        if stopping.is_set() or proc.poll() is not None:
            started.set_result({"ok": False})
            return {}
        ident = dict(slot=lane, call_id=cid, seq=seq)
        if journal:
            journal.emit("pause_request", **ident)
        pause = pause_slot_worker(sock, proc.pid)
    except Exception as exc:
        started.set_exception(exc)
        raise
    pause.update(call_id=cid, used_s=used)
    started.set_result(pause)
    if not pause["ok"]:
        return {}
    deadline = pause["ts"] + duration
    if journal:
        journal.emit("pause", **ident, method=pause["method"], pause_t_s=pause["ts"] - journal.origin,
                     deadline_s=deadline - journal.origin, prior_s=used)
    wake.wait(max(0.0, deadline - time.monotonic()))
    requested = time.monotonic()
    retries = 0
    while proc.poll() is None:
        if journal:
            journal.emit("resume_request", **ident, retry=retries, deadline_s=deadline - journal.origin)
        try:
            result = resume_slot_worker(sock, proc.pid, pause["method"], timeout_s=RESUME_RESERVE_S)
        except OSError:
            # Even socket creation can fail temporarily under host pressure.
            result = {"ok": False}
        if result["ok"]:
            if journal:
                journal.emit("resume_ack", **ident, resume_retries=retries, api_ms=result["api_ms"],
                             resume_t_s=result["ts"] - journal.origin, resume_request_s=requested - journal.origin,
                             deadline_s=deadline - journal.origin, dur_s=result["ts"] - pause["ts"],
                             step_paused_s=used + result["ts"] - pause["ts"])
            result.update(resume_retries=retries, resume_request_t=requested, deadline=deadline)
            return result
        retries += 1
        if stopping.wait(min(1.0, retries * 0.1)):
            break
    return {"op": "resume", "ok": False, "ts": time.monotonic()}


def start_pause(pool, slot, slice_s, step_s, stopping):
    if (slot.get("grant_pending") or slot["paused"] or slot["retired"] or slot["done"] or slot["replay_finishing"]
            or slot["api_inflight"] is not None or slot["proc"].poll() is not None):
        return False
    used = slot["cur_step_paused_s"]
    # Leave time for the resume RPC before the cumulative budget runs out.
    duration = min(slice_s, step_s - used - RESUME_RESERVE_S) if step_s > 0 else slice_s
    if duration <= 0:
        return False
    wake = threading.Event()
    started = Future()
    slot["resume_future"] = pool.submit(
        run_pause_slice, slot["proc"], slot["api_sock"], duration, wake, started,
        stopping, slot["cur_call_id"], used, slot.get("journal"), slot.get("lane"), slot["pause_count"] + 1,
    )
    slot["resume_wake"] = wake
    slot["api_pending_op"] = "pause"
    slot["api_inflight"] = started
    return True


def resume_early(slot):
    wake = slot.get("resume_wake")
    if wake is None or wake.is_set() or slot["resume_future"].done():
        return False
    wake.set()
    return True


def harvest_slice(slot, now, batch_start):
    # Both results can already be ready after a long stall. Consume in order
    # before processing new guest events or selecting reclaim victims.
    if slot["api_pending_op"] == "pause":
        if harvest_api_result(slot, now, batch_start_t=batch_start):
            slot["api_inflight"] = slot["resume_future"]
            slot["api_pending_op"] = "resume"
    if slot["api_pending_op"] == "resume" and slot["api_inflight"].done():
        if harvest_api_result(slot, now, batch_start_t=batch_start) and slot.get("journal"):
            slot["probe_ids"].append((slot["pause_started_call_id"], slot["pause_count"]))
            slot["journal"].emit("guest_probe", slot=slot["lane"], call_id=slot["pause_started_call_id"],
                                 seq=slot["pause_count"])
            slot["mux"].send_cmd(b"PING\n")


def trim_boot_slot(slot, target_mib):
    stats = read_slot_fast_stats(slot["cg"], read_stat=False)
    excess = estimate_slot_shmem_mib(stats) - target_mib
    if excess > 0:
        return emergency_reclaim_slot(slot, excess)


def submit_cold_park(pool, writer, slot, target_mib, bypass_zswap):
    writer.set(slot, "memory.low", "0")
    ready = writer.set(slot, "memory.zswap.max", "0" if bypass_zswap else "max")
    return pool.submit(cold_park_reclaim, slot, target_mib, ready)


def cold_park_reclaim(slot: dict[str, Any], target_mib: float, ready: Future | None) -> dict[str, Any]:
    """Deep Host reclaim for COLD-PARKED state (aborts immediately if slot wakes to ACTIVE)."""
    if ready is not None:
        ready.result()  # Only the reclaim worker waits for residency changes.
    if slot.get("done") or slot.get("retired") or slot.get("replay_finishing"):
        return {"cold_park": True, "aborted": True, "after_cur_mib": 0.0, "req_mib": 0.0}
    if slot.get("state") == "ACTIVE":
        return {"cold_park": True, "aborted_active": True, "after_cur_mib": 0.0, "req_mib": 0.0}
    cg: Path = slot["cg"]
    reclaimed_req = 0.0
    for _ in range(4):
        if slot.get("done") or slot.get("retired") or slot.get("replay_finishing"):
            break
        if slot.get("state") == "ACTIVE":
            break
        cs = read_slot_fast_stats(cg, read_stat=False)
        cur_mib = cs["current_bytes"] / MIB
        if cur_mib <= target_mib + 8.0:
            break
        ask_mib = min(512.0, max(8.0, cur_mib - target_mib))
        reclaimed_req += ask_mib
        try:
            (cg / "memory.reclaim").write_text(str(int(ask_mib * MIB)))
        except OSError:
            break
    cs_after = read_slot_fast_stats(cg, read_stat=False)
    return {
        "cold_park": True,
        "after_cur_mib": round(cs_after["current_bytes"] / MIB, 2),
        "req_mib": round(reclaimed_req, 1),
    }


def compute_adaptive_t_park(parent_ratio_high: float, base_t_park: float) -> float:
    """
    Pressure-aware WAIT -> COLD-PARKED threshold calibrated to Exp 1A wait quantiles:
      - Calm (< 0.72):   base_t_park (10.0s) — keeps short/medium gaps warm, parks genuine >=10s LLM waits.
      - Medium (0.72..0.85): 5.5s — preserves Go-763 p75 (5.06s) warm while parking long tail & 85%+ of 55-SWE waits.
      - High (>= 0.85):  2.0s — rapidly vacates DRAM ahead of bursts to avoid B_high hits & micro-pauses.
    """
    if parent_ratio_high >= 0.85:
        return min(base_t_park, 2.0)
    if parent_ratio_high >= 0.72:
        return min(base_t_park, 5.5)
    return base_t_park


def run_v35_daemon(args: argparse.Namespace) -> dict[str, Any]:
    specs, rel_interval = load_v35_specs(args.suite, args.n_vms, args.stagger_s)
    n = len(specs)
    wave_size = max(1, args.boot_wave_size)
    host_cpus = os.cpu_count() or 16
    reclaim_workers = min(16, max(6, min(n // 16, max(6, host_cpus // 16))))
    fd_info = ensure_fd_limit(
        n,
        boot_wave_size=wave_size,
        reclaim_workers=reclaim_workers,
        target_nofile=getattr(args, "limit_nofile", None),
        auto_raise=(
            not args.no_auto_raise_nofile
            if hasattr(args, "no_auto_raise_nofile")
            else None
        ),
    )
    print(format_fd_preflight_summary(fd_info), flush=True)
    swap_adv, _swap_warn = format_swap_preflight_advisory(n, args.guest_ram_mib)
    print(swap_adv, flush=True)

    cpu_pairs = build_cpu_pairs(getattr(args, "vm_cpus", ""))
    allow_cpu_oversub = bool(getattr(args, "allow_cpu_oversub", False))
    if not allow_cpu_oversub:
        assert n <= len(cpu_pairs), (
            f"n={n} exceeds {len(cpu_pairs)} VM CPU pairs "
            f"(pass --allow-cpu-oversub or --vm-cpus to oversubscribe CPUs)"
        )
    ctrl_cpus_spec = getattr(args, "control_cpus", CONTROL_CPUS) or CONTROL_CPUS
    ctrl_cpu_set = set(parse_cpu_spec(ctrl_cpus_spec))

    is_three_state = (args.residency_mode == "three-state")
    pool_mib = args.pool_mib
    high_mib = args.high_mib
    zswap_max_mib = args.zswap_max_mib
    swap_cap_bytes = int(args.swap_max_mib * MIB) if args.swap_max_mib > 0 else 0
    tag = args.tag or f"v35-{args.suite}-n{n}-{args.residency_mode}"

    work_dir = Path(args.prepared_work_dir) if args.prepared_work_dir else (WORK_BASE / tag)
    if args.prepared_work_dir:
        disks = []
        for i, sp in enumerate(specs):
            sdir = work_dir / f"slot-{i}"
            w_ext4 = (sdir / "workload.ext4") if sp["case"] is not None else None
            disks.append({"dir": sdir, "root": sdir / "root.qcow2", "workload": w_ext4})
    else:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
        disks = prepare_disks_v35(work_dir, specs)

    shared_profile, prof_info = load_shared_v163_profile(
        DEFAULT_FREEZE, DEFAULT_PRIOR, DEFAULT_CACHE, use_cache=True
    )
    print(f"Loaded 1x shared read-only FrozenProfile v1.6.3: {json.dumps(prof_info)}", flush=True)

    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    configure_zswap(zswap_max_mib != 0, max_pct=20)

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v35-{tag}"
    control_cg = cg_root / "control"
    pre_entered = False
    try:
        self_cg_rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        if self_cg_rel == f"/PhaseTieing-v35-{tag}/control":
            pre_entered = True
    except OSError:
        pass
    if not pre_entered:
        cleanup_cgroup(cg_root)
        cg_root.mkdir()

    slots: list[dict[str, Any]] = []
    max_reclaim_inflight = reclaim_workers * 2
    reclaim_pool = ThreadPoolExecutor(max_workers=reclaim_workers)
    api_pool = None
    stopping = threading.Event()
    residency = ResidencyWriter()
    stat_pool = ThreadPoolExecutor(max_workers=1)
    stat_fut: Future | None = None
    stat_bg_cursor = 0
    numa_audit_enabled = bool(getattr(args, "numa_audit", None)) if getattr(args, "numa_audit", None) is not None else (has_numa_node2() and n <= 64)
    numa_audit_pool = ThreadPoolExecutor(max_workers=1) if numa_audit_enabled else None
    numa_audit_fut: Future | None = None
    numa_audit_cursor = 0
    reclaim_inflight: dict[int, Future] = {}
    selector = selectors.EpollSelector()
    t_series: list[dict[str, Any]] = []
    journal = Journal(V35_DIR / f"{tag}-events.jsonl")
    journal.emit("boot", tag=tag, n=n)
    predictor = None
    current_pool = ThreadPoolExecutor(1, thread_name_prefix="current")
    pressure_pool = ThreadPoolExecutor(1, thread_name_prefix="pressure")
    disk_pool = ThreadPoolExecutor(1, thread_name_prefix="disk")
    result_pool = ThreadPoolExecutor(2, thread_name_prefix="results")
    watchdog = ControllerWatchdog(journal=journal, stall_warn_s=getattr(args, "watchdog_stall_s", 10.0))

    try:
        pool_bytes = pool_mib * MIB if pool_mib > 0 else 0
        high_bytes = high_mib * MIB if high_mib > 0 else 0
        zswap_bytes = zswap_max_mib * MIB if zswap_max_mib >= 0 else -1
        used_pairs = cpu_pairs[: min(n, len(cpu_pairs))]
        used_cpus = sorted({c for pair in used_pairs for c in pair})
        vm_host_cpus = len(used_cpus)
        cpu_spec = f"{ctrl_cpus_spec}," + ",".join(str(c) for c in used_cpus)

        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text(cpu_spec)
        (cg_root / "memory.max").write_text(str(pool_bytes) if pool_bytes > 0 else "max")
        (cg_root / "memory.high").write_text(str(high_bytes) if high_bytes > 0 else "max")
        (cg_root / "memory.swap.max").write_text(str(swap_cap_bytes) if swap_cap_bytes > 0 else "max")
        (cg_root / "memory.zswap.max").write_text(str(zswap_bytes) if zswap_bytes >= 0 else "max")
        (cg_root / "memory.oom.group").write_text("0")
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

        if not control_cg.exists():
            control_cg.mkdir()
        (control_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (control_cg / "cpuset.cpus").write_text(ctrl_cpus_spec)
        (control_cg / "memory.swap.max").write_text(str(swap_cap_bytes) if swap_cap_bytes > 0 else "max")
        if not pre_entered:
            (control_cg / "cgroup.procs").write_text(str(os.getpid()))
        try:
            Path("/proc/self/oom_score_adj").write_text("-1000")
        except OSError:
            pass
        os.sched_setaffinity(0, ctrl_cpu_set)

        pressure_mon = HostPressureMonitor(
            pool_bytes=pool_bytes,
            high_bytes=high_bytes,
            zswap_bytes=zswap_bytes,
            swap_cap_bytes=swap_cap_bytes,
            host_mem_warn_mib=getattr(args, "host_mem_warn_mib", 0.0) or None,
            host_mem_floor_mib=getattr(args, "host_mem_floor_mib", 0.0) or None,
        )
        admission = AdmissionAndConcurrencyController(
            n,
            vm_host_cpus=vm_host_cpus,
            vcpus_per_vm=2,
            max_active_vms=getattr(args, "max_active_vms", 0),
            min_active_vms=getattr(args, "min_active_vms", 0),
            release_batch_cap=getattr(args, "release_batch_cap", 0),
            enabled=not getattr(args, "no_admission_control", False),
        )
        max_step_pause_s = float(getattr(args, "max_step_pause_s", 30.0))
        _slice_arg = float(getattr(args, "max_pause_slice_s", 0.0))
        max_pause_slice_s = _slice_arg if _slice_arg > 0.0 else (2.0 if n <= 32 else 3.0)
        pause_cooldown_s = 0.50 if n <= 32 else 10.0
        _max_p_arg = int(getattr(args, "max_paused_vms", 0))
        max_paused_vms = _max_p_arg if _max_p_arg > 0 else (n if n <= 32 else max(8, min(64, admission.max_active_vms // 2)))

        api_pool = ThreadPoolExecutor(max_workers=min(n, max_paused_vms), thread_name_prefix="pause")

        b_max_lbl = f"{pool_mib}M" if pool_mib > 0 else "max"
        b_high_lbl = f"{high_mib}M" if high_mib > 0 else "max"
        print(
            f"=== Starting {tag} (suite={args.suite}, mode={args.residency_mode}, n={n}, "
            f"B_max={b_max_lbl}, B_high={b_high_lbl}, zswap={zswap_max_mib}M, guest_ram={args.guest_ram_mib}M, "
            f"stagger={rel_interval}s, boot_wave={wave_size}, vm_cpus={vm_host_cpus}, "
            f"admit={'on' if admission.enabled else 'off'}:act={admission.min_active_vms}..{admission.max_active_vms}/batch={admission.release_batch_cap}, "
            f"pause_cap={max_paused_vms}/slice={max_pause_slice_s:.1f}s/step={max_step_pause_s:.0f}s, "
            f"reclaim_w={reclaim_workers}, numa_audit={'on' if numa_audit_enabled else 'off'}) ===",
            flush=True,
        )

        # Wave-Staggered Zero-SSH Boot + Immediate Park (eliminates multi-VM boot-spike wall!)
        t_boot_start = time.monotonic()
        boot_peak_observed_mib = 0.0
        watchdog.start()

        for wave_start in range(0, n, wave_size):
            wave_end = min(n, wave_start + wave_size)
            watchdog.beat("boot_wave", f"wave={wave_start}..{wave_end - 1}/{n}")
            wave_slots = []
            for i in range(wave_start, wave_end):
                sp = specs[i]
                cpu_lo, cpu_hi = cpu_pairs[i % len(cpu_pairs)]
                sdir = disks[i]["dir"]
                vm_cg = cg_root / f"slot-{i}"
                vm_cg.mkdir()
                (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
                (vm_cg / "cpuset.cpus").write_text(f"{cpu_lo}-{cpu_hi}")
                (vm_cg / "memory.max").write_text("max")
                (vm_cg / "memory.swap.max").write_text(str(swap_cap_bytes) if swap_cap_bytes > 0 else "max")
                (vm_cg / "memory.zswap.max").write_text("max")
                (vm_cg / "memory.low").write_text("0")

                zone_bytes = (args.guest_ram_mib // 2) * MIB
                api_sock = sdir / "ch.sock"
                vsock_sock = sdir / "vsock.sock"
                vm_log_path = sdir / "vm.log"
                disk_args = [f"path={disks[i]['root']}"]
                if disks[i]["workload"] is not None:
                    disk_args.append(f"path={disks[i]['workload']},direct=on")

                ch_cmd = [
                    "numactl", f"--membind={HOST_NODE}",
                    str(CH_BIN),
                    "--cpus", f"boot=2,affinity=[0@[{cpu_lo}-{cpu_hi}],1@[{cpu_lo}-{cpu_hi}]]",
                    "--memory", "size=0,shared=on",
                    "--memory-zone",
                    f"id=dram,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
                    f"id=slow,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
                    "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
                    "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
                    "--vsock", f"cid={100 + i},socket={vsock_sock}",
                    "--kernel", str(KERNEL), "--cmdline", CMDLINE,
                    "--disk", *disk_args,
                    "--console", "off", "--serial", "tty",
                    "--api-socket", f"path={api_sock}",
                ]

                def enter_vm(target_cg=vm_cg):
                    (target_cg / "cgroup.procs").write_text(str(os.getpid()))
                    try:
                        Path("/proc/self/oom_score_adj").write_text("0")
                    except OSError:
                        pass
                    libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

                env = os.environ.copy()
                env["DEMETER_REPORTING_RECEIPTS"] = "1"
                with vm_log_path.open("w") as vm_log:
                    proc = subprocess.Popen(ch_cmd, stdout=vm_log, stderr=subprocess.STDOUT, preexec_fn=enter_vm, env=env)
                slot = {
                    "lane": i,
                    "journal": journal,
                    "probe_ids": [],
                    "gated": False,
                    "grant_pending": False,
                    "spec": sp,
                    "priority": sp["priority"],
                    "dir": sdir,
                    "cg": vm_cg,
                    "proc": proc,
                    "api_sock": api_sock,
                    "vsock_sock": vsock_sock,
                    "vm_log": None,
                    "vm_log_path": vm_log_path,
                    "mux": VsockMuxClient(i, vsock_sock, VSOCK_PORT),
                    "pred_slot": SandboxPredictorSlot(f"slot-{i}", phase_source="agent"),
                    "pm": None,
                    "released": False,
                    "replay_finishing": False,
                    "awaiting_result": False,
                    "poweroff_sent": False,
                    "done": False,
                    "retired": False,
                    "state": "BOOT",
                    "cur_call_id": 0,
                    "wait_since": time.monotonic(),
                    "last_evict_t": 0.0,
                    "last_cold_park_t": 0.0,
                    "wait_exhausted_cid": -1,
                    "wait_passes_cid": -1,
                    "wait_passes_cnt": 0,
                    "scan_inflight": False,
                    "scan_req_need_mib": 0.0,
                    "scan_req_cid": 0,
                    "diag_inflight": False,
                    "diag_sent_ns": 0,
                    "last_diag_t": 0.0,
                    "diag_rtt_ms": [],
                    "faults_last_wait": 0,
                    "active_wfb": None,
                    "wfb_list": [],
                    "prev_shmem_mib": 0.0,
                    "growth_mibs": 0.0,
                    "paused": False,
                    "pause_method": None,
                    "pause_started_t": 0.0,
                    "last_resume_t": 0.0,
                    "paused_total_s": 0.0,
                    "cur_step_paused_s": 0.0,
                    "max_step_paused_s": 0.0,
                    "pause_started_call_id": 0,
                    "pause_events": [],
                    "pause_max_slice_s": 0.0,
                    "pause_count": 0,
                    "sigstop_fallback_count": 0,
                    "pause_api_ms_list": [],
                    "resume_api_ms_list": [],
                    "api_inflight": None,
                    "api_pending_op": None,
                    "_cg_cache": {"memory.low": "0", "memory.zswap.max": "max"},
                    "_async_stat": {"shmem": 0, "zswpout": 0, "zswpin": 0, "zswpwb": 0, "pswpout": 0, "pswpin": 0},
                    "last_stat_t": 0.0,
                    "retire_wait_since": 0.0,
                    "donation_count": 0,
                    "cold_park_entries": 0,
                    "parked_wake_count": 0,
                    "parked_cur_count": 0,
                    "parked_cur_sum": 0.0,
                    "parked_cur_min": None,
                    "time_active_s": 0.0,
                    "time_warm_wait_s": 0.0,
                    "time_cold_parked_s": 0.0,
                    "eval_lock": threading.Lock(),
                    "pending_batches": [],
                    "dram_gib_s": 0.0,
                    "numa_n2_peak_mib": 0.0,
                    "paging_at_release": None,
                    "paging_at_done": None,
                    "returncode": None,
                    "wall_s": None,
                    "guest_oom_kill": 0,
                    "cg_oom_kill": 0,
                    "result": None,
                    "done_offset_s": 0.0,
                    "n_ev_rx": 0,
                    "n_scan_rx": 0,
                    "n_diag_rx": 0,
                }
                slots.append(slot)
                wave_slots.append(slot)

            # Harvest completed background boot-park futures before connecting current wave
            for lane_k in [k for k, f in reclaim_inflight.items() if f.done()]:
                reclaim_inflight.pop(lane_k, None)

            # Wait for current wave to connect over virtio-vsock, then park before/alongside next wave!
            for s in wave_slots:
                watchdog.beat("boot_wave_connect", f"slot-{s['lane']}/{n}", target_pid=s["proc"].pid)
                conn_s = s["mux"].connect_blocking(timeout_s=45.0, proc=s["proc"])
                zones, max_pfn = discover_gpa_hva_zones(s["proc"].pid, s["vm_log_path"])
                s["pm"] = HostVMHelper(s["proc"].pid, zones, max_pfn)
                selector.register(s["mux"].sock, selectors.EVENT_READ, data=s)
                s["wait_since"] = time.monotonic()

            if is_three_state:
                p_pre = read_parent_fast_stats(cg_root)
                pre_pressure = pressure_mon.sample(p_pre)
                pre_ratio = pre_pressure["eff_ratio_high"]
                remaining_waves = max(0, (n - wave_end + wave_size - 1) // wave_size)
                wave_futs: list[Future] = []
                for s in wave_slots:
                    # Cold-park wave slots if DRAM/host pressure is rising, release is delayed,
                    # or many boot waves remain (prevents 2200-VM boot DRAM accumulation!).
                    wait_before_release = s["lane"] * rel_interval
                    want_park = (pre_ratio >= 0.55) or (wait_before_release >= 15.0) or (remaining_waves >= 4)
                    if want_park and not (pre_pressure["swap_tight"] and pre_ratio < 0.85):
                        bypass = (pre_ratio >= 0.65) or (remaining_waves >= 8 and not pre_pressure["swap_tight"])
                        tgt = args.cold_park_target_mib if bypass else 64.0
                        s["state"] = "COLD_PARKED"
                        fut = submit_cold_park(reclaim_pool, residency, s, tgt, bypass)
                        reclaim_inflight[s["lane"]] = fut
                        wave_futs.append(fut)
                    else:
                        s["state"] = "WARM_WAIT"

                # For small N (<=32) or high DRAM pressure, wait for this wave's park (beating
                # watchdog every 2s so long swap-outs never trigger false boot_wave stalls).
                # For large N under calm DRAM, pipeline boot-park asynchronously while capping queue!
                if wave_futs and (n <= 32 or pre_ratio >= 0.75):
                    pending = set(wave_futs)
                    while pending:
                        watchdog.beat("boot_wave_park", f"wave={wave_start}..{wave_end - 1} pending={len(pending)}")
                        _done, pending = futures_wait(pending, timeout=2.0)
                elif len(reclaim_inflight) >= max_reclaim_inflight:
                    pending = set(reclaim_inflight.values())
                    while len(pending) >= max_reclaim_inflight:
                        watchdog.beat("boot_wave_park", f"inflight={len(pending)}/{max_reclaim_inflight}")
                        done_set, pending = futures_wait(pending, timeout=2.0, return_when=FIRST_COMPLETED)
                        if done_set:
                            for lane_k in [k for k, f in reclaim_inflight.items() if f.done()]:
                                reclaim_inflight.pop(lane_k, None)
            else:
                futs = []
                for s in wave_slots:
                    futs.append(reclaim_pool.submit(trim_boot_slot, s, args.wait_target_mib))
                    s["state"] = "WARM_WAIT"
                pending = set(futs)
                while pending:
                    watchdog.beat("boot_wave_trim", f"pending={len(pending)}")
                    _done, pending = futures_wait(pending, timeout=2.0)

            p_now = read_parent_fast_stats(cg_root)
            boot_peak_observed_mib = max(boot_peak_observed_mib, p_now["peak_bytes"] / MIB)
            print(
                f"  [boot-wave {wave_start:2d}..{wave_end-1:2d}] ready={wave_end}/{n} "
                f"parent_cur={p_now['current_bytes']/MIB:6.1f}M peak={p_now['peak_bytes']/MIB:6.1f}M "
                f"sw={p_now['swap_current_bytes']/MIB:6.1f}M zsw={p_now['zswap_current_bytes']/MIB:5.1f}M "
                f"park_q={len(reclaim_inflight)}",
                flush=True,
            )

        boot_elapsed = round(time.monotonic() - t_boot_start, 2)
        malloc_trim_now()
        ctrl_mem_boot = read_cg_summary(control_cg)
        self_mem_boot = self_memory_mib()
        print(
            f"All {n}/{n} VMs ready in {boot_elapsed}s! boot_parent_peak={boot_peak_observed_mib:.1f}M | "
            f"ctrl_cg={ctrl_mem_boot['current_bytes']/MIB:.1f}M (RSS={self_mem_boot['Rss']:.1f}M, procs=1)",
            flush=True,
        )

        # Single Unified Epoll Event Loop
        predictor = Predictor(shared_profile)
        wakes = WakeQueue(getattr(args, "swap_in_limit_mibs", 384.0))
        t_batch_start = time.monotonic()
        journal.origin = t_batch_start
        journal.emit("replay", host_mono=t_batch_start, swap_in_limit_mibs=wakes.swap_limit)
        current_fut = pressure_fut = disk_fut = None
        pressure_at = t_batch_start
        disk_cursor = 0
        ctrl_snap = ctrl_mem_boot
        parent_stat = parent_init = read_parent_fast_stats(cg_root)
        ready_queue = {}
        wake_enabled = admission.enabled and not getattr(args, "no_wake_gate", False)

        def grant(slot, cid, waited, estimate):
            if slot["state"] == "COLD_PARKED":
                slot["parked_wake_count"] += 1
            slot["state"] = "ACTIVE"
            slot["grant_pending"] = True
            residency.set(slot, "memory.zswap.max", "max")
            if not slot["mux"].send_cmd(f"GRANT {cid}\n".encode()):
                raise RuntimeError(f"slot-{slot['lane']} grant failed")
            sync_mux_events(selector, slot)
            journal.emit("grant", slot=slot["lane"], call_id=cid, wait_s=waited, estimate_mib=estimate)
            return True

        ctrl_cpu_start = ctrl_mem_boot["cpu_usage_usec"]
        daemon_proc_cpu_start = time.process_time_ns()
        main_thread_cpu_start = time.thread_time_ns()
        pressure_mon.reset_cg_baseline(
            parent_init["events"].get("high", 0),
            parent_init["psi_some_total_us"],
        )
        pressure = pressure_mon.sample(parent_init, now=t_batch_start)
        prev_loop_t = t_batch_start
        parent_dram_gib_s = 0.0
        next_release_idx = 0
        last_log_t = 0.0
        last_progress_print_t = 0.0
        last_control_tick_t = 0.0
        last_trim_t = t_batch_start
        progress_interval_s = max(2.0, float(getattr(args, "progress_interval_s", 25.0)))
        congestion_episodes = 0
        in_congestion = False
        congestion_clear_since = 0.0
        wait_donations_total = 0
        pause_budget_skips = 0
        epoll_wakeups = 0
        parent_ratio_high = pressure["eff_ratio_high"]
        parent_ratio_max = pressure["eff_ratio_max"]
        slot_stats: dict[int, dict[str, Any]] = {}
        aw_stat_cursor = 0
        cold_stat_cursor = 0
        slot_stat_budget = n if n <= 64 else 128
        tick_ms_samples: list[float] = []
        peak_active_running = 0
        peak_active_total = 0
        peak_paused_vms = 0
        min_host_mem_avail_mib = pressure["host_mem_avail_mib"]
        min_host_swap_free_mib = pressure["host_swap_free_mib"]
        max_mem_psi_some_avg10 = pressure["host_mem_psi_some_avg10"]
        max_mem_psi_full_avg10 = pressure["host_mem_psi_full_avg10"]
        max_io_psi_full_avg10 = pressure["host_io_psi_full_avg10"]
        max_cpu_psi_some_avg10 = pressure["host_cpu_psi_some_avg10"]
        last_admit_reason = ""
        ctrl_procs_list = [int(x) for x in (control_cg / "cgroup.procs").read_text().split() if x.isdigit()]
        open_fds_steady = max(0, count_open_fds())

        while not all(s["retired"] for s in slots):
            now = time.monotonic()
            elapsed = now - t_batch_start
            watchdog.beat("epoll_wait", f"t={elapsed:.1f}s")
            tick_interval = 0.05 if (wakes.pending or in_congestion or parent_ratio_high >= 0.80) else 0.25
            wait_s = max(0.005, min(tick_interval, (last_control_tick_t + tick_interval) - now))
            ready = selector.select(timeout=0 if ready_queue else wait_s)
            for key, mask in ready:
                old = ready_queue.get(key.fd)
                ready_queue[key.fd] = (key, mask | (old[1] if old else 0))
            t_tick_work_start = time.monotonic()
            now = t_tick_work_start
            elapsed = now - t_batch_start
            hiprio_just_started = False

            # Harvest completed async reclaim & VMM API futures non-blockingly
            for lane_k in [k for k, f in reclaim_inflight.items() if f.done()]:
                fut_done = reclaim_inflight.pop(lane_k)
                try:
                    em = fut_done.result()
                    if isinstance(em, dict):
                        journal.emit("reclaim", slot=lane_k, state_end=slots[lane_k]["state"],
                                     requested_mib=em.get("req_mib", em.get("reclaim_mib")),
                                     advised_pages=em.get("advised_pages"), aborted=bool(em.get("aborted") or em.get("aborted_active")))
                    if isinstance(em, dict) and em.get("exhausted"):
                        slots[lane_k]["wait_exhausted_cid"] = em.get("evict_cid", slots[lane_k]["cur_call_id"])
                except Exception as exc:
                    journal.emit("reclaim_error", slot=lane_k, error=repr(exc))
            api_inflight_cnt = 0
            for s in slots:
                if s["api_inflight"] is not None:
                    if s["api_inflight"].done():
                        harvest_slice(s, now, t_batch_start)
                        if s["mux"].tx:
                            sync_mux_events(selector, s)
                    else:
                        api_inflight_cnt += 1
            if stat_fut is not None and stat_fut.done():
                try:
                    for lane_k, st_d in stat_fut.result().items():
                        target = slots[lane_k]
                        target["_async_stat"] = st_d
                        journal.emit("memory", slot=lane_k, state=stat_states[lane_k], counters=st_d,
                                     state_end=target["state"], sampled_from_s=stat_begin - t_batch_start,
                                     low_target=target.get("low_target"), resident_mib=target.get("resident_mib"))
                except Exception as exc:
                    journal.emit("stat_error", error=repr(exc))
                stat_fut = None

            # (1) Drain incoming virtio-vsock messages & flush pending TX
            if ready_queue:
                watchdog.beat("drain_vsock", f"ready={len(ready_queue)}")
                epoll_wakeups += 1
                deadline = time.monotonic() + 0.010
                for _ in range(min(128, len(ready_queue))):
                    fd = next(iter(ready_queue))
                    key, evmask = ready_queue.pop(fd)
                    if key.data["retired"] or key.data["mux"].sock is not key.fileobj:
                        continue
                    s = key.data
                    if evmask & selectors.EVENT_WRITE:
                        s["mux"].flush_tx()
                        sync_mux_events(selector, s)
                    msgs = s["mux"].read_messages(max_messages=16) if (evmask & selectors.EVENT_READ) else []
                    if len(msgs) == 16 and not s["mux"].closed:
                        ready_queue[fd] = (key, selectors.EVENT_READ)
                    for m in msgs:
                        mtype = m[0]
                        if mtype == "EV":
                            _, ev_type, cid, g_mono_ns = m
                            s["n_ev_rx"] += 1
                            journal.emit("phase", slot=s["lane"], call_id=cid, phase=ev_type,
                                         previous=s["state"], guest_ns=g_mono_ns)
                            if ev_type == "GATED":
                                s["gated"] = True
                                continue
                            if ev_type == "BYPASS":
                                s["gated"] = False
                                wakes.pending.pop(s["lane"], None)
                                continue
                            if ev_type == "READY":
                                wakes.enqueue(s, cid, time.monotonic())
                                continue
                            predictor.feed(s["pred_slot"], True, (ev_type, cid, g_mono_ns / 1e9))
                            if ev_type == "START":
                                s["grant_pending"] = False
                                if s["state"] == "COLD_PARKED":
                                    s["parked_wake_count"] += 1
                                residency.set(s, "memory.zswap.max", "max")
                                s["cur_call_id"] = cid
                                s["cur_step_paused_s"] = 0.0
                                s["state"] = "ACTIVE"
                                s["wait_exhausted_cid"] = -1
                                if s["priority"] == 0:
                                    hiprio_just_started = True
                                if cid >= 2:
                                    s["active_wfb"] = {"cid": cid, "t0": now, "faults0": s["faults_last_wait"], "done": False}
                            elif ev_type == "END":
                                # Use async-cached memory.stat (ZERO synchronous cgroup_rstat_flush on main thread!)
                                pg_tmp = s["_async_stat"]
                                faults_now = pg_tmp["zswpin"] + pg_tmp["pswpin"]
                                s["cur_call_id"] = cid
                                s["working_mib"] = s.get("resident_mib", 256)
                                s["state"] = "WARM_WAIT"
                                s["wait_since"] = now
                                if s["active_wfb"] is not None and not s["active_wfb"]["done"]:
                                    if len(s["wfb_list"]) < 4096:
                                        s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                                    s["active_wfb"]["done"] = True
                                s["faults_last_wait"] = faults_now
                                # Offload pagemap refault check from main epoll thread to prevent mmap_lock stalls!
                                if s["pm"] is not None:
                                    s["pm"].maybe_rotate_protect(cid)
                                    if (
                                        has_pending_refault_batches(s)
                                        and s["lane"] not in reclaim_inflight
                                        and len(reclaim_inflight) < max_reclaim_inflight
                                        and not in_congestion
                                        and pressure["host_mem_psi_some_avg10"] < 25.0
                                    ):
                                        reclaim_inflight[s["lane"]] = reclaim_pool.submit(
                                            update_refault_protect_on_end, s, cid
                                        )
                        elif mtype == "DIAG":
                            _, g_ns, g_oom, cg_oom, wl_mem, wl_cpu, wl_anon, wl_file, wl_pids = m
                            s["diag_inflight"] = False
                            s["n_diag_rx"] += 1
                            if s["diag_sent_ns"] > 0:
                                if len(s["diag_rtt_ms"]) < 4096:
                                    s["diag_rtt_ms"].append((time.perf_counter_ns() - s["diag_sent_ns"]) / 1e6)
                                s["diag_sent_ns"] = 0
                            s["guest_oom_kill"] = max(s["guest_oom_kill"], g_oom)
                            s["cg_oom_kill"] = max(s["cg_oom_kill"], cg_oom)
                            p_state = "active" if s["state"] == "ACTIVE" else "wait"
                            predictor.feed(s["pred_slot"], False, (
                                g_ns / 1e9, wl_mem, wl_cpu, wl_anon, wl_file, wl_pids, p_state))
                        elif mtype == "PONG" and s["probe_ids"]:
                            cid, seq = s["probe_ids"].pop(0)
                            journal.emit("guest_pong", slot=s["lane"], call_id=cid, seq=seq, guest_ns=m[1])
                        elif mtype == "HINTS":
                            _, hmeta, raw_bytes = m
                            s["scan_inflight"] = False
                            s["n_scan_rx"] += 1
                            if (
                                not s["done"]
                                and not s["retired"]
                                and s["state"] == "WARM_WAIT"
                                and s["lane"] not in reclaim_inflight
                                and len(reclaim_inflight) < max_reclaim_inflight
                            ):
                                reclaim_inflight[s["lane"]] = reclaim_pool.submit(
                                    apply_host_pageout, s, hmeta, raw_bytes,
                                    s["scan_req_need_mib"], s["scan_req_cid"],
                                )
                        elif mtype == "DONE":
                            _, rc, wall_ms, g_oom, cg_oom = m
                            journal.emit("done", slot=s["lane"], rc=rc, wall_ms=wall_ms,
                                         guest_oom=g_oom, cg_oom=cg_oom, max_step_paused_s=s["max_step_paused_s"])
                            s["returncode"] = rc
                            s["wall_s"] = round(wall_ms / 1000.0, 3)
                            s["guest_oom_kill"] = max(s["guest_oom_kill"], g_oom)
                            s["cg_oom_kill"] = max(s["cg_oom_kill"], cg_oom)
                            s["replay_finishing"] = True
                            if s["paused"]:
                                resume_early(s)
                            s["paging_at_done"] = dict(s["_async_stat"])
                            s["awaiting_result"] = True
                            s["mux"].send_cmd(b"READFILE /mnt/workload/out/result.json\n")
                            sync_mux_events(selector, s)
                        elif mtype == "FILE":
                            _, fmeta, raw_bytes = m
                            if s["awaiting_result"]:
                                s["awaiting_result"] = False
                                if fmeta.get("ok") and raw_bytes:
                                    try:
                                        s["result_write"] = result_pool.submit((s["dir"] / "result.json").write_bytes, raw_bytes)
                                        parsed = json.loads(raw_bytes.decode("utf-8"))
                                        steps = parsed.get("steps") or []
                                        executed = [st for st in steps if not st.get("skipped")]
                                        # Guest call IDs count executed steps, not skipped trace rows.
                                        journal.emit("steps", slot=s["lane"], steps=[
                                            dict(call_id=i, **{k: st.get(k) for k in
                                                 ("source_index", "status", "elapsed_s", "execution_s", "start_ack_s")})
                                            for i, st in enumerate(executed, 1)
                                        ])
                                        times = [st["elapsed_s"] for st in executed]
                                        del executed
                                        p99 = statistics.quantiles(times, n=100, method="inclusive")[98] if len(times) >= 2 else (times[0] if times else None)
                                        p50 = statistics.median(times) if times else None
                                        s["result"] = {
                                            "e2e_s": parsed.get("e2e_s"),
                                            "executed_calls": parsed.get("executed_calls"),
                                            "tool_p50_s": round(p50, 4) if p50 is not None else None,
                                            "tool_p99_s": round(p99, 4) if p99 is not None else None,
                                        }
                                        del parsed, steps, times
                                    except Exception as exc:
                                        journal.emit("result_error", slot=s["lane"], error=repr(exc))
                                del raw_bytes
                                if n <= 16 or (now - last_trim_t) >= 15.0:
                                    malloc_trim_now()
                                    last_trim_t = now
                                s["done"] = True
                                s["done_offset_s"] = round(elapsed, 3)
                                journal.emit("result", slot=s["lane"], rc=s["returncode"], result=s["result"],
                                             paused_total_s=s["paused_total_s"], pause_count=s["pause_count"])
                                s["poweroff_sent"] = True
                                s["mux"].send_cmd(b"POWEROFF\n")
                                sync_mux_events(selector, s)
                                e2e = (s["result"] or {}).get("e2e_s")
                                p99_v = (s["result"] or {}).get("tool_p99_s")
                                print(
                                    f"  [done]    t={elapsed:6.1f}s slot-{s['lane']:2d} ({s['spec']['label']}) "
                                    f"rc={s['returncode']} e2e={e2e}s p99={p99_v}s gOOM={s['guest_oom_kill']} "
                                    f"paused={s['pause_count']}x/{s['paused_total_s']:.1f}s parked={s['cold_park_entries']}x",
                                    flush=True,
                                )

                    if s["mux"].closed:
                        try:
                            selector.unregister(key.fileobj)
                        except Exception:
                            pass
                        s["mux"].close()
                    if time.monotonic() >= deadline:
                        break

            if hiprio_just_started and now - pressure_at <= 2 and parent_ratio_high >= 0.80:
                cur_paused_n = sum(1 for x in slots if not x["retired"] and (x["paused"] or x.get("api_pending_op") == "pause"))
                paused_hp = 0
                for v in slots:
                    if paused_hp >= 16 or (cur_paused_n + paused_hp) >= max_paused_vms:
                        break
                    if not v["retired"] and not v["done"] and not v["replay_finishing"] and v["state"] == "ACTIVE" and not v["paused"] and v["priority"] > 0:
                        if max_step_pause_s > 0.0 and v["cur_step_paused_s"] + RESUME_RESERVE_S >= max_step_pause_s:
                            pause_budget_skips += 1
                            continue
                        if (now - v["last_resume_t"]) < pause_cooldown_s:
                            continue
                        if start_pause(api_pool, v, max_pause_slice_s, max_step_pause_s, stopping):
                            paused_hp += 1

            if wakes.pending:
                tick_interval = min(tick_interval, 0.05)
            if not hiprio_just_started and (now - last_control_tick_t) < tick_interval:
                continue
            dt = max(1e-3, now - prev_loop_t)
            prev_loop_t = now
            last_control_tick_t = now

            # (3) Completions & non-blocking retirements
            watchdog.beat("retire")
            for s in slots:
                if s["replay_finishing"] and s["paused"]:
                    resume_early(s)
                if not s["done"] and s["proc"].poll() is not None:
                    s["done"] = True
                    s["done_offset_s"] = round(elapsed, 3)
                    s["returncode"] = s["proc"].returncode
                if s["done"] and not s["retired"]:
                    if s["proc"].poll() is None:
                        if elapsed - s["done_offset_s"] > 12.0:
                            s["proc"].terminate()
                    else:
                        fut_ev = reclaim_inflight.get(s["lane"])
                        if fut_ev is not None and not fut_ev.done():
                            if s["retire_wait_since"] == 0.0:
                                s["retire_wait_since"] = now
                            if (now - s["retire_wait_since"]) < 10.0:
                                continue
                        reclaim_inflight.pop(s["lane"], None)
                        journal.emit("retire", slot=s["lane"], rc=s["returncode"])
                        result_pool.submit(count_signal_retries, s["vm_log_path"], s["lane"], journal)
                        s["retired"] = True
                        s["state"] = "RETIRED"
                        if s["pm"] is not None:
                            s["pm"].close()
                            s["pm"] = None
                        if s["mux"].sock is not None:
                            try:
                                selector.unregister(s["mux"].sock)
                            except Exception:
                                pass
                        s["mux"].close()
                        residency.set(s, "memory.low", "0")

            # (4) Periodic virtio-vsock DIAG (skip COLD_PARKED VMs so we don't wake their agent pages!)
            watchdog.beat("diag")
            diag_period = 0.25 if n <= 8 else (0.50 if n <= 64 else 2.0)
            diag_sent_this_tick = 0
            diag_tick_cap = n if n <= 64 else 128
            for s in slots:
                if diag_sent_this_tick >= diag_tick_cap:
                    break
                if not s["released"] or s["retired"] or s["done"] or s["paused"] or s["mux"].closed:
                    continue
                if s["state"] == "COLD_PARKED":
                    continue  # Zero polling wakeups while COLD-PARKED!
                if not s["diag_inflight"] and (now - s["last_diag_t"]) >= diag_period:
                    s["diag_inflight"] = True
                    s["last_diag_t"] = now
                    s["diag_sent_ns"] = time.perf_counter_ns()
                    s["mux"].send_cmd(b"DIAG\n")
                    sync_mux_events(selector, s)
                    diag_sent_this_tick += 1

            # Pressure I/O cannot queue behind a slow per-VM stats read.
            watchdog.beat("pressure_stats")
            if pressure_fut is not None and pressure_fut.done():
                pressure_at, parent_stat, host_snap, control = pressure_fut.result()
                if control:
                    ctrl_snap = {"current_bytes": control[-1][1]}
                pressure = pressure_mon.sample(parent_stat, now=pressure_at, host_snap=host_snap)
                pressure.update(pswpin=host_snap["pswpin"], pswpout=host_snap["pswpout"])
                pressure_fut = None
            if pressure_fut is None:
                pressure_fut = pressure_pool.submit(sample_pressure, cg_root, control_cg,
                                                    read_parent_fast_stats, read_host_snapshot)
            pressure_age = max(0.0, time.monotonic() - pressure_at)
            stale = pressure_age > 2.0
            parent_dram_gib_s += (parent_stat["current_bytes"] / GIB) * dt
            parent_ratio_max = pressure["eff_ratio_max"]
            parent_ratio_high = pressure["eff_ratio_high"]
            parent_zswap_ratio = pressure["zswap_ratio"]
            swap_tight = pressure["swap_tight"]
            cur_high_ev = pressure["cur_high_ev"]
            d_high = pressure["d_high"]

            min_host_mem_avail_mib = min(min_host_mem_avail_mib, pressure["host_mem_avail_mib"])
            min_host_swap_free_mib = min(min_host_swap_free_mib, pressure["host_swap_free_mib"])
            max_mem_psi_some_avg10 = max(max_mem_psi_some_avg10, pressure["host_mem_psi_some_avg10"])
            max_mem_psi_full_avg10 = max(max_mem_psi_full_avg10, pressure["host_mem_psi_full_avg10"])
            max_io_psi_full_avg10 = max(max_io_psi_full_avg10, pressure["host_io_psi_full_avg10"])
            max_cpu_psi_some_avg10 = max(max_cpu_psi_some_avg10, pressure["host_cpu_psi_some_avg10"])

            raw_congested = pressure["raw_congested"]
            if raw_congested:
                if not in_congestion:
                    in_congestion = True
                    congestion_episodes += 1
                congestion_clear_since = 0.0
            elif in_congestion:
                if (
                    parent_ratio_high < 0.85
                    and d_high == 0
                    and not pressure["swap_critical"]
                    and pressure["host_mem_psi_full_avg10"] < 2.0
                    and pressure["host_mem_psi_some_avg10"] < 15.0
                ):
                    if congestion_clear_since == 0.0:
                        congestion_clear_since = now
                    elif now - congestion_clear_since >= 0.25:
                        in_congestion = False
                        congestion_clear_since = 0.0

            active_cap_now = admission.active_cap if stale else admission.update_active_cap(pressure, in_congestion, now)

            # A pause retains its permit. Re-entry and RUN share one tick budget.
            watchdog.beat("wake_admission")
            active_running_cnt = sum(reserved(x) if wake_enabled else
                                     x["state"] == "ACTIVE" and not x["done"] for x in slots)
            granted = wakes.admit(time.monotonic(), active_running_cnt, active_cap_now, admission.release_batch_cap,
                                  pressure, stale, in_congestion, grant)
            active_running_cnt += granted
            swap_busy = wakes.swap_limit > 0 and pressure["swap_in_mibs"] >= wakes.swap_limit
            if next_release_idx < n and elapsed >= next_release_idx * rel_interval:
                watchdog.beat("release", f"next={next_release_idx}/{n}")
                released_this_tick = granted
                last_admit_reason = ""
                while next_release_idx < n and elapsed >= next_release_idx * rel_interval:
                    if admission.enabled and (stale or swap_busy or wakes.pending):
                        last_admit_reason = "stale" if stale else "swap_rate" if swap_busy else "wake_queue"
                        break
                    if released_this_tick >= admission.release_batch_cap:
                        last_admit_reason = "batch_cap"
                        break
                    ok_admit, reason = admission.can_admit(
                        active_running=active_running_cnt,
                        in_congestion=in_congestion,
                        pressure=pressure,
                        reclaim_inflight=len(reclaim_inflight),
                        max_reclaim_inflight=max_reclaim_inflight,
                    )
                    if not ok_admit:
                        last_admit_reason = reason
                        break
                    s = slots[next_release_idx]
                    s["released"] = True
                    s["cur_step_paused_s"] = 0.0
                    residency.set(s, "memory.zswap.max", "max")
                    s["state"] = "ACTIVE"
                    s["paging_at_release"] = dict(s["_async_stat"])
                    journal.emit("release", slot=s["lane"], cap=active_cap_now, occupied=active_running_cnt)
                    if wake_enabled:
                        s["mux"].send_cmd(b"GATE\n")
                    s["mux"].send_cmd(b"RUN /mnt/workload/tmp/replay_v34.sh\n")
                    sync_mux_events(selector, s)
                    active_running_cnt += 1
                    released_this_tick += 1
                    if n <= 8 or next_release_idx % max(4, n // 50) == 0 or next_release_idx == n - 1:
                        print(
                            f"  [release] t={elapsed:6.1f}s slot-{s['lane']:2d} ({s['spec']['label']}) "
                            f"started ({next_release_idx + 1}/{n}, active={active_running_cnt}/{admission.active_cap})",
                            flush=True,
                        )
                    next_release_idx += 1

            watchdog.beat("slot_cache")
            aw_live = [s for s in slots if not s["retired"] and not s["done"] and s["state"] != "COLD_PARKED"]
            cold_live = [s for s in slots if not s["retired"] and not s["done"] and s["state"] == "COLD_PARKED"]
            audit_slots = [s for s in slots if not s["done"] and not s["retired"] and s["released"]]
            if stat_fut is None and audit_slots:
                bg_sz = min(len(audit_slots), 32)
                bg_batch = [
                    (audit_slots[(stat_bg_cursor + k) % len(audit_slots)]["lane"], audit_slots[(stat_bg_cursor + k) % len(audit_slots)]["cg"])
                    for k in range(bg_sz)
                ]
                stat_bg_cursor = (stat_bg_cursor + bg_sz) % len(audit_slots)
                stat_states = {lane: slots[lane]["state"] for lane, _ in bg_batch}
                stat_begin = time.monotonic()
                stat_fut = stat_pool.submit(read_slot_mem_stat_batch, bg_batch)

            fresh = {}
            if current_fut is not None and current_fut.done():
                fresh = current_fut.result()
                current_fut = None
            if current_fut is None:
                to_sample: list[dict[str, Any]] = []

                if len(aw_live) <= slot_stat_budget:
                    to_sample.extend(aw_live)
                else:
                    for _ in range(slot_stat_budget):
                        to_sample.append(aw_live[aw_stat_cursor % len(aw_live)])
                        aw_stat_cursor = (aw_stat_cursor + 1) % len(aw_live)
                if len(cold_live) <= slot_stat_budget:
                    to_sample.extend(cold_live)
                else:
                    for _ in range(slot_stat_budget):
                        to_sample.append(cold_live[cold_stat_cursor % len(cold_live)])
                        cold_stat_cursor = (cold_stat_cursor + 1) % len(cold_live)
                current_fut = current_pool.submit(read_currents, [(s["lane"], s["cg"]) for s in to_sample])
            # Expire stale samples. Never turn missing data into a zero-sized VM.
            slot_stats = {k: v for k, v in slot_stats.items() if now - v["sample_t"] <= 3.0}
            for lane, (sample_t, current) in fresh.items():
                s = slots[lane]
                if s["retired"] or now - sample_t > 3.0:
                    continue
                cs = dict(current_bytes=current, stat=s["_async_stat"], sample_t=sample_t)
                slot_stats[lane] = cs
                s["resident_mib"] = current / MIB
                dt_s = max(1e-3, sample_t - s["last_stat_t"]) if s["last_stat_t"] > 0.0 else dt
                s["last_stat_t"] = sample_t
                if s["state"] != "COLD_PARKED":
                    shmem_mib = estimate_slot_shmem_mib(cs)
                    s["growth_mibs"] = (shmem_mib - s["prev_shmem_mib"]) / dt_s
                    s["prev_shmem_mib"] = shmem_mib
                if s["released"]:
                    s["dram_gib_s"] += (cs["current_bytes"] / GIB) * dt_s
                    if s["state"] == "ACTIVE":
                        s["time_active_s"] += dt_s
                    elif s["state"] == "WARM_WAIT":
                        s["time_warm_wait_s"] += dt_s
                    elif s["state"] == "COLD_PARKED":
                        s["time_cold_parked_s"] += dt_s
                        cur_m = cs["current_bytes"] / MIB
                        s["parked_cur_count"] += 1
                        s["parked_cur_sum"] += cur_m
                        if s["parked_cur_min"] is None or cur_m < s["parked_cur_min"]:
                            s["parked_cur_min"] = cur_m
                if s["active_wfb"] is not None and not s["active_wfb"]["done"] and (now - s["active_wfb"]["t0"]) >= 1.0:
                    faults_now = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]
                    if len(s["wfb_list"]) < 4096:
                        s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                    s["active_wfb"]["done"] = True

            # (6) Congestion Governance Engine (Bounded Wait-Peer Donation + Async AIMD Micro-Pause)
            watchdog.beat("congestion_gov")
            live_slots = [s for s in slots if not s["retired"] and not s["done"] and not s["replay_finishing"]]
            active_running = [s for s in live_slots if s["state"] == "ACTIVE" and not s["paused"]]
            paused_slots = [s for s in live_slots if s["paused"]]
            hiprio_active = [s for s in live_slots if s["priority"] == 0 and s["state"] == "ACTIVE"]
            peak_active_running = max(peak_active_running, len(active_running))
            peak_active_total = max(peak_active_total, len(active_running) + sum(1 for s in paused_slots if s["state"] == "ACTIVE"))
            peak_paused_vms = max(peak_paused_vms, len(paused_slots))
            reserved_pauses = sum(1 for s in slots if not s["retired"] and (s["paused"] or s["api_pending_op"] == "pause"))

            if not stale and (in_congestion or parent_ratio_high >= 0.85):
                min_active_prio = min((s["priority"] for s in active_running), default=99)
                # B1: Wait-Peer Emergency Donation (bounded inflight, largest DRAM idle peers first!)
                if not pressure["swap_critical"] and len(reclaim_inflight) < max_reclaim_inflight:
                    donors = [
                        w for w in live_slots
                        if w["state"] in ("WARM_WAIT", "COLD_PARKED")
                        and not w["paused"]
                        and w["priority"] >= min_active_prio
                        and w["lane"] not in wakes.pending
                        and w["lane"] not in reclaim_inflight
                        and (now - w["last_evict_t"]) >= 0.40
                        and (slot_stats.get(w["lane"], {}).get("current_bytes", 0) / MIB) > 64.0
                    ]
                    donors.sort(key=lambda w: slot_stats[w["lane"]]["current_bytes"], reverse=True)
                    for w in donors:
                        if len(reclaim_inflight) >= max_reclaim_inflight:
                            break
                        cs_w = slot_stats[w["lane"]]
                        w["last_evict_t"] = now
                        w["donation_count"] += 1
                        wait_donations_total += 1
                        if is_three_state:
                            reclaim_inflight[w["lane"]] = submit_cold_park(
                                reclaim_pool, residency, w, args.cold_park_target_mib, True
                            )
                        else:
                            reclaim_inflight[w["lane"]] = reclaim_pool.submit(
                                emergency_reclaim_slot, w, max(64.0, estimate_slot_shmem_mib(cs_w) - 64.0)
                            )

                # B2: Targeted Proportional Lossless Micro-Pause (severe pressure only,
                # strictly bounded by max_paused_vms & per-step max_step_pause_s budget!)
                if pressure["severe_pause_pressure"] and len(active_running) >= 2:
                    pause_headroom = max(0, max_paused_vms - reserved_pauses)
                    low_active = [s for s in active_running if s["priority"] > 0]
                    if hiprio_active and low_active:
                        victims = sorted(
                            low_active,
                            key=lambda x: (x["growth_mibs"], estimate_slot_shmem_mib(slot_stats.get(x["lane"], {}))),
                            reverse=True,
                        )
                    elif low_active and len(low_active) >= 2:
                        keep_low = 1 if n <= 32 else max(1, min(len(low_active) - 1, active_cap_now))
                        ordered = sorted(low_active, key=lambda x: (x["cur_step_paused_s"], x["paused_total_s"], x["lane"]))
                        victims = ordered[keep_low:]
                    elif len(active_running) >= 3:
                        keep_act = 2 if n <= 32 else max(admission.min_active_vms, min(len(active_running) - 1, active_cap_now))
                        ordered = sorted(active_running, key=lambda x: (x["cur_step_paused_s"], x["paused_total_s"], x["lane"]))
                        victims = ordered[keep_act:]
                    else:
                        victims = []
                    pause_batch_cap = min(pause_headroom, 16 if n > 64 else max(4, len(victims)))
                    paused_submitted = 0
                    for v in victims:
                        if paused_submitted >= pause_batch_cap:
                            break
                        if max_step_pause_s > 0.0 and v["cur_step_paused_s"] + RESUME_RESERVE_S >= max_step_pause_s:
                            pause_budget_skips += 1
                            continue
                        if (now - v["last_resume_t"]) < pause_cooldown_s:
                            continue
                        if start_pause(api_pool, v, max_pause_slice_s, max_step_pause_s, stopping):
                            paused_submitted += 1

                # B3: Drain already-paused victims while congested (bounded inflight)
                if not pressure["swap_critical"] and len(reclaim_inflight) < max_reclaim_inflight:
                    for pslot in sorted(paused_slots, key=lambda p: slot_stats.get(p["lane"], {}).get("current_bytes", 0), reverse=True):
                        if len(reclaim_inflight) >= max_reclaim_inflight:
                            break
                        cs_p = slot_stats.get(pslot["lane"])
                        if (
                            cs_p
                            and cs_p["current_bytes"] > 192 * MIB
                            and pslot["lane"] not in reclaim_inflight
                            and (now - pslot["last_evict_t"]) >= 0.40
                        ):
                            pslot["last_evict_t"] = now
                            reclaim_inflight[pslot["lane"]] = reclaim_pool.submit(
                                emergency_reclaim_slot, pslot, min(384.0, (cs_p["current_bytes"] / MIB) - 128.0)
                            )

            # Each worker enforces its own expiry independently of this loop.
            if paused_slots:
                ordered_p = sorted(paused_slots, key=lambda x: x["pause_started_t"])
                # When pressure clears, also smoothly resume remaining paused VMs
                if not pressure["severe_pause_pressure"] and parent_ratio_high < 0.85 and not (hiprio_active and parent_ratio_high >= 0.80):
                    resume_budget = 1 if n <= 32 else max(1, min(16, max(1, active_cap_now - len(active_running))))
                    resumed = 0
                    for pslot in ordered_p:
                        if resumed >= resume_budget:
                            break
                        if resume_early(pslot):
                            resumed += 1

            # (7) Three-State vs Two-State Per-Slot Residency Controller (cached cgroup writes + bounded reclaim)
            watchdog.beat("residency_ctrl")
            eff_high_budget = pressure["eff_high_budget_bytes"]
            active_now = [s for s in live_slots if s["state"] == "ACTIVE"
                          and (not s["paused"] or s["resume_future"].done())]
            hiprio_running = [s for s in active_now if s["priority"] == 0]
            t_park_now = compute_adaptive_t_park(parent_ratio_high, args.cold_park_wait_s)
            deep_reclaim_candidates: list[tuple[float, dict[str, Any], float, bool]] = []

            for s in live_slots:
                cs = slot_stats.get(s["lane"])
                if s["paused"] and not s["resume_future"].done():
                    s["low_target"] = 0
                    residency.set(s, "memory.low", "0")
                    continue

                if s["state"] == "ACTIVE":
                    if hiprio_running:
                        # Give every running tool a base share, then weight high priority.
                        base = 0.25 * eff_high_budget / max(1, len(active_now))
                        extra = 0.50 * eff_high_budget / len(hiprio_running) if s["priority"] == 0 else 0
                        low_val = min(2560 * MIB, int(base + extra))
                    else:
                        low_val = min(2048 * MIB, int(0.70 * eff_high_budget / max(1, len(active_now))))
                    s["low_target"] = low_val
                    residency.set(s, "memory.low", str(low_val))
                    residency.set(s, "memory.zswap.max", "max")
                    continue

                s["low_target"] = 0
                residency.set(s, "memory.low", "0")
                if stale or cs is None or s["lane"] in wakes.pending:
                    continue
                cur_mib = cs["current_bytes"] / MIB
                shmem_mib = estimate_slot_shmem_mib(cs)
                wait_age = now - s["wait_since"]
                s["faults_last_wait"] = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]

                # THREE-STATE TRANSITION: WARM_WAIT -> COLD_PARKED after adaptive T_park!
                if is_three_state and s["released"] and wait_age >= t_park_now:
                    if s["state"] != "COLD_PARKED":
                        s["state"] = "COLD_PARKED"
                        journal.emit("cold", slot=s["lane"], call_id=s["cur_call_id"])
                        s["cold_park_entries"] += 1
                    # Bypass zswap -> SSD only when pool/host DRAM or zswap is actually pressured
                    bypass_zswap = (parent_ratio_high >= 0.75) or (parent_zswap_ratio >= 0.80)
                    target_mib = args.cold_park_target_mib if bypass_zswap else 64.0
                    residency.set(s, "memory.zswap.max", "0" if (bypass_zswap and not pressure["swap_critical"]) else "max")
                    # Respect swap & IO PSI headroom: never flood swap I/O when DRAM is calm or swap is critical
                    need_deep_reclaim = (
                        (parent_ratio_high >= 0.65)
                        and not pressure["swap_critical"]
                        and not (swap_tight and parent_ratio_high < 0.85)
                        and pressure["host_io_psi_full_avg10"] < 40.0
                        and cur_mib > target_mib + 20.0
                        and s["lane"] not in reclaim_inflight
                        and (now - s["last_cold_park_t"]) >= 3.0
                    )
                    if need_deep_reclaim:
                        deep_reclaim_candidates.append((cur_mib, s, target_mib, bypass_zswap))
                    continue

                # WARM_WAIT (v3.2 semantic MADV_PAGEOUT keeping Tier-4 hot set)
                if parent_ratio_high > 0.88 and wait_age >= 4.0 and not pressure["swap_critical"]:
                    residency.set(s, "memory.zswap.max", "0")
                else:
                    residency.set(s, "memory.zswap.max", "max")

                if s["wait_passes_cid"] != s["cur_call_id"]:
                    s["wait_passes_cid"] = s["cur_call_id"]
                    s["wait_passes_cnt"] = 0
                exhausted = (s["wait_exhausted_cid"] == s["cur_call_id"] and parent_ratio_max <= 0.85)
                allow_pass = (s["wait_passes_cnt"] == 0) or (s["wait_passes_cnt"] == 1 and shmem_mib > args.wait_target_mib + 192.0)
                if (
                    s["released"]
                    and not s["scan_inflight"]
                    and not pressure["swap_critical"]
                    and not (swap_tight and parent_ratio_high < 0.85)
                    and wait_age >= 0.80
                    and (now - s["last_evict_t"]) >= 1.50
                    and allow_pass
                    and not exhausted
                    and shmem_mib > args.wait_target_mib + 16.0
                    and s["lane"] not in reclaim_inflight
                    and len(reclaim_inflight) < max_reclaim_inflight
                ):
                    need_mib = min(2048.0, shmem_mib - args.wait_target_mib)
                    s["last_evict_t"] = now
                    s["wait_passes_cnt"] += 1
                    s["scan_inflight"] = True
                    s["scan_req_need_mib"] = need_mib
                    s["scan_req_cid"] = s["cur_call_id"]
                    s["mux"].send_cmd(b"SCAN v32 524288\n")
                    sync_mux_events(selector, s)

            # Submit highest-DRAM cold-park reclaim candidates within global inflight budget
            if deep_reclaim_candidates and len(reclaim_inflight) < max_reclaim_inflight:
                deep_reclaim_candidates.sort(key=lambda item: item[0], reverse=True)
                for _cur_m, s_cand, tgt_m, byp in deep_reclaim_candidates:
                    if len(reclaim_inflight) >= max_reclaim_inflight:
                        break
                    s_cand["last_cold_park_t"] = now
                    s_cand["last_evict_t"] = now
                    reclaim_inflight[s_cand["lane"]] = submit_cold_park(
                        reclaim_pool, residency, s_cand, tgt_m, byp
                    )

            tick_work_ms = (time.monotonic() - t_tick_work_start) * 1000.0
            tick_ms_samples.append(tick_work_ms)
            journal.emit("tick", work_ms=round(tick_work_ms, 3), interval_s=dt, backlog=len(ready_queue),
                         pressure_age_s=pressure_age, cached_slots=len(slot_stats), cap=active_cap_now,
                         sample_age_s=max((now - v["sample_t"] for v in slot_stats.values()), default=None),
                         reserved=active_running_cnt, wake_queue=len(wakes.pending), granted=granted,
                         inflight=len(reclaim_inflight), active=len(active_running))

            # (8) Non-blocking Telemetry & Optional Background NUMA N2 audit
            if now - last_log_t >= 2.0:
                watchdog.beat("telemetry")
                if numa_audit_pool is not None:
                    if numa_audit_fut is not None and numa_audit_fut.done():
                        try:
                            for lane_k, n2_v in numa_audit_fut.result().items():
                                slots[lane_k]["numa_n2_peak_mib"] = max(slots[lane_k]["numa_n2_peak_mib"], n2_v)
                        except Exception:
                            pass
                        numa_audit_fut = None
                    if numa_audit_fut is None and not in_congestion:
                        live_pids = [(s["lane"], s["proc"].pid) for s in slots if not s["retired"] and not s["done"] and s["proc"].poll() is None]
                        if live_pids:
                            batch_sz = min(len(live_pids), 16)
                            batch = [live_pids[(numa_audit_cursor + k) % len(live_pids)] for k in range(batch_sz)]
                            numa_audit_cursor = (numa_audit_cursor + batch_sz) % len(live_pids)
                            numa_audit_fut = numa_audit_pool.submit(audit_numa_n2_batch, batch)
                if disk_fut is None or disk_fut.done():
                    if disk_fut:
                        disk_fut.result()
                    if audit_slots:
                        disk_batch = [audit_slots[(disk_cursor + k) % len(audit_slots)]
                                      for k in range(min(len(audit_slots), 16))]
                        disk_cursor = (disk_cursor + len(disk_batch)) % len(audit_slots)
                        disk_fut = disk_pool.submit(audit_io, disk_batch, vm_get, journal)
                n_act = sum(1 for s in live_slots if s["state"] == "ACTIVE" and not s["paused"])
                n_warm = sum(1 for s in live_slots if s["state"] == "WARM_WAIT")
                n_cold = sum(1 for s in live_slots if s["state"] == "COLD_PARKED")
                n_pau = sum(1 for s in live_slots if s["paused"])
                n_queued = max(0, n - next_release_idx)
                t_series.append({
                    "t_s": round(elapsed, 2),
                    "parent_cur_mib": round(parent_stat["current_bytes"] / MIB, 1),
                    "ctrl_cur_mib": round(ctrl_snap["current_bytes"] / MIB, 1),
                    "parent_zswap_mib": round(parent_stat["zswap_current_bytes"] / MIB, 1),
                    "parent_swap_mib": round(parent_stat["swap_current_bytes"] / MIB, 1),
                    "host_mem_avail_mib": pressure["host_mem_avail_mib"],
                    "host_swap_free_mib": pressure["host_swap_free_mib"],
                    "mem_psi_some_avg10": pressure["host_mem_psi_some_avg10"],
                    "mem_psi_full_avg10": pressure["host_mem_psi_full_avg10"],
                    "io_psi_full_avg10": pressure["host_io_psi_full_avg10"],
                    "cpu_psi_some_avg10": pressure["host_cpu_psi_some_avg10"],
                    "swap_in_pages": pressure.get("pswpin"),
                    "swap_out_pages": pressure.get("pswpout"),
                    "swap_in_mibs": pressure["swap_in_mibs"],
                    "swap_out_mibs": pressure["swap_out_mibs"],
                    "eff_ratio_high": parent_ratio_high,
                    "active_cap": active_cap_now,
                    "wake_queue": len(wakes.pending),
                    "max_wake_wait_s": wakes.max_wait,
                    "wake_grants": wakes.grants,
                    "pressure_age_s": pressure_age,
                    "gate_legacy_or_pending": sum(s["released"] and not s["gated"] for s in live_slots),
                    "prediction_coalesced": predictor.coalesced,
                    "prediction_errors": predictor.errors,
                    "high_ev": cur_high_ev,
                    "n_active": n_act,
                    "n_warm": n_warm,
                    "n_cold": n_cold,
                    "n_paused": n_pau,
                    "n_queued": n_queued,
                    "reclaim_inflight": len(reclaim_inflight),
                    "api_inflight": api_inflight_cnt,
                    "residency_io": residency.stats(),
                    "tick_ms": round(tick_work_ms, 2),
                    "bottleneck": pressure["dominant_bottleneck"],
                })
                journal.emit("sample", sample=t_series[-1])
                if (now - last_progress_print_t) >= progress_interval_s:
                    admit_str = f" admit={last_admit_reason}" if last_admit_reason else ""
                    print(
                        f"  [t={elapsed:5.0f}s] parent={parent_stat['current_bytes']/MIB:6.1f}/{b_max_lbl} "
                        f"ctrl={ctrl_snap['current_bytes']/MIB:4.1f}M "
                        f"hAvail={pressure['host_mem_avail_mib']/1024:.1f}G "
                        f"swFree={pressure['host_swap_free_mib']/1024:.1f}G "
                        f"psi(m={pressure['host_mem_psi_some_avg10']:.0f}/{pressure['host_mem_psi_full_avg10']:.0f}%,"
                        f"io={pressure['host_io_psi_full_avg10']:.0f}%,cpu={pressure['host_cpu_psi_some_avg10']:.0f}%) "
                        f"swIO={pressure['swap_in_mibs']:.0f}/{pressure['swap_out_mibs']:.0f}M/s "
                        f"A/W/C/P/Q={n_act}/{n_warm}/{n_cold}/{n_pau}/{n_queued} cap={active_cap_now} "
                        f"rq={len(reclaim_inflight)} aq={api_inflight_cnt} tick={tick_work_ms:.1f}ms "
                        f"bneck={pressure['dominant_bottleneck']}{admit_str}",
                        flush=True,
                    )
                    last_progress_print_t = now
                last_log_t = now

        # Collect final summary
        watchdog.beat("summary")
        journal.emit("replay_end", grants=wakes.grants, peak_queue=wakes.peak, max_wait_s=wakes.max_wait,
                     residency_io=residency.stats())
        for s in slots:
            if "result_write" in s:
                s["result_write"].result()
        batch_s = round(time.monotonic() - t_batch_start, 3)
        final_parent = read_cg_summary(cg_root)
        ctrl_final = read_cg_summary(control_cg)
        ctrl_cg_cpu_s = round(max(0, ctrl_final["cpu_usage_usec"] - ctrl_cpu_start) / 1e6, 3)
        daemon_cpu_s = round((time.process_time_ns() - daemon_proc_cpu_start) / 1e9, 3)
        main_epoll_cpu_s = round((time.thread_time_ns() - main_thread_cpu_start) / 1e9, 3)
        self_mem_final = self_memory_mib()

        slot_scores = []
        tot_zout = tot_zin = tot_zwb = tot_pout = tot_pin = 0
        tot_parked_cnt = 0
        tot_parked_sum = 0.0
        global_parked_min: float | None = None
        for s in slots:
            res = s["result"] or {}
            slot_cg_final = read_cg_summary(s["cg"])
            traj_pg = paging_delta(s["paging_at_done"] or slot_cg_final["stat"], s["paging_at_release"] or {})
            tot_zout += traj_pg["zswpout"]
            tot_zin += traj_pg["zswpin"]
            tot_zwb += traj_pg["zswpwb"]
            tot_pout += traj_pg["pswpout"]
            tot_pin += traj_pg["pswpin"]
            p_cnt_s = s["parked_cur_count"]
            p_sum_s = s["parked_cur_sum"]
            p_min_s = s["parked_cur_min"]
            tot_parked_cnt += p_cnt_s
            tot_parked_sum += p_sum_s
            if p_min_s is not None and (global_parked_min is None or p_min_s < global_parked_min):
                global_parked_min = p_min_s
            wfb = s["wfb_list"]
            slot_scores.append({
                "lane": s["lane"],
                "label": s["spec"]["label"],
                "priority": s["priority"],
                "returncode": s["returncode"],
                "e2e_s": res.get("e2e_s"),
                "tool_p50_s": res.get("tool_p50_s"),
                "tool_p99_s": res.get("tool_p99_s"),
                "executed_calls": res.get("executed_calls"),
                "guest_oom_kill": s["guest_oom_kill"],
                "cg_oom_kill": s["cg_oom_kill"],
                "slot_host_oom_kill": slot_cg_final["events"].get("oom_kill", 0),
                "host_vm_peak_mib": round(slot_cg_final["peak_bytes"] / MIB, 2),
                "host_vm_swap_peak_mib": round(slot_cg_final["swap_peak_bytes"] / MIB, 2),
                "dram_gib_s": round(s["dram_gib_s"], 2),
                "traj_paging": traj_pg,
                "wfb_mean_pages": round(statistics.mean(wfb), 1) if wfb else 0.0,
                "pause_count": s["pause_count"],
                "paused_total_s": round(s["paused_total_s"], 3),
                "max_step_paused_s": round(s["max_step_paused_s"], 3),
                "pause_events": s["pause_events"],
                "sigstop_fallback_count": s["sigstop_fallback_count"],
                "donation_count": s["donation_count"],
                "cold_park_entries": s["cold_park_entries"],
                "parked_wake_count": s["parked_wake_count"],
                "time_active_s": round(s["time_active_s"], 1),
                "time_warm_wait_s": round(s["time_warm_wait_s"], 1),
                "time_cold_parked_s": round(s["time_cold_parked_s"], 1),
                "mean_parked_mib": round(p_sum_s / p_cnt_s, 2) if p_cnt_s > 0 else None,
                "min_parked_mib": round(p_min_s, 2) if p_min_s is not None else None,
                "n_preds": s["pred_slot"].n_preds,
                "numa_n2_cxl_peak_mib": s["numa_n2_peak_mib"],
            })

        tot_pouts = tot_zout + tot_pout
        tot_pins = tot_zin + tot_pin
        rwr = round(tot_pins / tot_pouts, 4) if tot_pouts > 0 else 0.0
        e2es = [r["e2e_s"] for r in slot_scores if r["e2e_s"] is not None]
        p99s = [r["tool_p99_s"] for r in slot_scores if r["tool_p99_s"] is not None]
        p50s = [r["tool_p50_s"] for r in slot_scores if r["tool_p50_s"] is not None]
        e2e_p95 = round(sorted(e2es)[min(len(e2es) - 1, int(len(e2es) * 0.95))], 3) if e2es else None
        all_ok = all(r["returncode"] == 0 and r["e2e_s"] is not None for r in slot_scores)
        denom_mib = pool_mib if pool_mib > 0 else max(1.0, pressure_mon.host_mem_total_mib)
        nominal_ratio = round((n * args.guest_ram_mib) / denom_mib, 2)
        tick_p95_ms = round(sorted(tick_ms_samples)[min(len(tick_ms_samples) - 1, int(len(tick_ms_samples) * 0.95))], 2) if tick_ms_samples else None
        tick_max_ms = round(max(tick_ms_samples), 2) if tick_ms_samples else None

        summary = {
            "tag": tag,
            "suite": args.suite,
            "residency_mode": args.residency_mode,
            "n_vms": n,
            "pool_mib": pool_mib,
            "high_mib": high_mib,
            "guard_mib": (pool_mib - high_mib) if (pool_mib > 0 and high_mib > 0) else 0,
            "zswap_max_mib": zswap_max_mib,
            "guest_ram_mib": args.guest_ram_mib,
            "nominal_oversub_ratio": nominal_ratio,
            "stagger_s": rel_interval,
            "boot_wave_size": wave_size,
            "boot_all_ready_s": boot_elapsed,
            "boot_parent_peak_mib": round(boot_peak_observed_mib, 2),
            "batch_s": batch_s,
            "all_ok": all_ok,
            "completed_vms": sum(1 for r in slot_scores if r["returncode"] == 0 and r["e2e_s"] is not None),
            "host_oom_events": final_parent["events"].get("oom", 0),
            "host_oom_kill": final_parent["events"].get("oom_kill", 0),
            "host_max_events": final_parent["events"].get("max", 0),
            "host_high_events": final_parent["events"].get("high", 0),
            "guest_oom_total": sum(max(0, r["guest_oom_kill"] or 0) for r in slot_scores),
            "max_cxl_n2_mib": max((r["numa_n2_cxl_peak_mib"] for r in slot_scores), default=0.0),
            "parent_peak_mib": round(final_parent["peak_bytes"] / MIB, 2),
            "overshoot_above_high_mib": round(final_parent["peak_bytes"] / MIB - high_mib, 2) if high_mib > 0 else None,
            "parent_swap_peak_mib": round(final_parent["swap_peak_bytes"] / MIB, 2),
            "parent_dram_gib_s": round(parent_dram_gib_s, 2),
            "mean_parent_dram_mib": round((parent_dram_gib_s * 1024.0) / max(1.0, batch_s), 2),
            "peak_active_running": peak_active_running,
            "peak_active_total": peak_active_total,
            "peak_paused_vms": peak_paused_vms,
            "host_pressure_peaks": {
                "min_host_mem_avail_mib": round(min_host_mem_avail_mib, 1),
                "min_host_swap_free_mib": round(min_host_swap_free_mib, 1),
                "max_mem_psi_some_avg10": round(max_mem_psi_some_avg10, 2),
                "max_mem_psi_full_avg10": round(max_mem_psi_full_avg10, 2),
                "max_io_psi_full_avg10": round(max_io_psi_full_avg10, 2),
                "max_cpu_psi_some_avg10": round(max_cpu_psi_some_avg10, 2),
            },
            "admission_stats": {
                "enabled": admission.enabled,
                "min_active_vms": admission.min_active_vms,
                "max_active_vms": admission.max_active_vms,
                "min_active_cap_observed": admission.min_active_cap_observed,
                "final_active_cap": admission.active_cap,
                "release_batch_cap": admission.release_batch_cap,
                "blocked_ticks": admission.blocked_ticks,
                "block_reasons": admission.block_reasons,
            },
            "residency_io": residency.stats(),
            "reactivation": dict(enabled=wake_enabled, grants=wakes.grants, peak_queue=wakes.peak,
                                 max_wait_s=wakes.max_wait, swap_in_limit_mibs=wakes.swap_limit),
            "pause_governance": {
                "max_paused_vms": max_paused_vms,
                "max_pause_slice_s": max_pause_slice_s,
                "max_step_pause_s": max_step_pause_s,
                "pause_cooldown_s": pause_cooldown_s,
                "pause_budget_skips": pause_budget_skips,
                "resume_reserve_s": RESUME_RESERVE_S,
            },
            "mean_trace_e2e_s": round(statistics.mean(e2es), 3) if e2es else None,
            "p95_trace_e2e_s": e2e_p95,
            "mean_trace_p50_s": round(statistics.mean(p50s), 4) if p50s else None,
            "mean_trace_p99_s": round(statistics.mean(p99s), 3) if p99s else None,
            "max_trace_p99_s": round(max(p99s), 3) if p99s else None,
            "traj_zswpout": tot_zout,
            "traj_zswpin": tot_zin,
            "traj_zswpwb": tot_zwb,
            "traj_pswpout": tot_pout,
            "traj_pswpin": tot_pin,
            "rwr": rwr,
            "congestion_episodes": congestion_episodes,
            "wait_donations_total": wait_donations_total,
            "total_pauses": sum(r["pause_count"] for r in slot_scores),
            "total_paused_s": round(sum(r["paused_total_s"] for r in slot_scores), 2),
            "sigstop_fallback_total": sum(r["sigstop_fallback_count"] for r in slot_scores),
            "three_state_stats": {
                "cold_park_entries_total": sum(r["cold_park_entries"] for r in slot_scores),
                "parked_wake_total": sum(r["parked_wake_count"] for r in slot_scores),
                "mean_parked_vm_mib": round(tot_parked_sum / tot_parked_cnt, 2) if tot_parked_cnt > 0 else None,
                "min_parked_vm_mib": round(global_parked_min, 2) if global_parked_min is not None else None,
                "tot_time_active_s": round(sum(r["time_active_s"] for r in slot_scores), 1),
                "tot_time_warm_wait_s": round(sum(r["time_warm_wait_s"] for r in slot_scores), 1),
                "tot_time_cold_parked_s": round(sum(r["time_cold_parked_s"] for r in slot_scores), 1),
            },
            "control_plane": {
                "host_ctrl_processes": len(ctrl_procs_list),
                "open_fds_steady": open_fds_steady,
                "rlimit_nofile_soft": fd_info["effective_soft"],
                "rlimit_nofile_hard": fd_info["effective_hard"],
                "estimated_required_fds": fd_info["required_fds"],
                "control_cg_steady_mib": round(ctrl_final["current_bytes"] / MIB, 2),
                "control_cg_peak_mib": round(ctrl_final["peak_bytes"] / MIB, 2),
                "daemon_smaps_steady_mib": self_mem_final,
                "main_epoll_ctrl_cpu_s": main_epoll_cpu_s,
                "daemon_cpu_s": daemon_cpu_s,
                "control_cg_total_cpu_s": ctrl_cg_cpu_s,
                "epoll_wakeups": epoll_wakeups,
                "main_loop_tick_p95_ms": tick_p95_ms,
                "main_loop_tick_max_ms": tick_max_ms,
                "watchdog_stall_events": watchdog.stall_events,
                "total_predictions_computed": sum(r["n_preds"] for r in slot_scores),
            },
            "slots": slot_scores,
        }
        (V35_DIR / f"{tag}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (V35_DIR / f"{tag}-timeseries.json").write_text(json.dumps(t_series) + "\n")
        print(f"\n=== FINISHED {tag} ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "slots"}, indent=2, ensure_ascii=False), flush=True)
        return summary
    except BaseException as exc:
        journal.emit("interrupted", reason=type(exc).__name__, residency_io=residency.stats())
        for slot in slots:
            if not slot["retired"]:
                result_pool.submit(count_signal_retries, slot["vm_log_path"], slot["lane"], journal)
        raise
    finally:
        watchdog.stop()
        reclaim_pool.shutdown(wait=False)
        stopping.set()
        for slot in slots:
            resume_early(slot)
        if api_pool is not None:
            api_pool.shutdown(wait=True)
        current_pool.shutdown(wait=False, cancel_futures=True)
        pressure_pool.shutdown(wait=False, cancel_futures=True)
        disk_pool.shutdown(cancel_futures=True)
        result_pool.shutdown()
        try:
            journal.close()
        except RuntimeError as exc:
            print(f"Journal error: {exc.__cause__}", file=sys.stderr)
        if predictor is not None:
            predictor.close()
        residency.close()
        stat_pool.shutdown(wait=False)
        if numa_audit_pool is not None:
            numa_audit_pool.shutdown(wait=False)
        selector.close()
        for s in slots:
            if s.get("paused") and s["proc"].poll() is None:
                try:
                    os.kill(s["proc"].pid, signal.SIGCONT)
                except OSError:
                    pass
            try:
                s["mux"].close()
            except Exception:
                pass
            try:
                if s["pm"] is not None:
                    s["pm"].close()
            except Exception:
                pass
            try:
                if s["proc"].poll() is None:
                    s["proc"].kill()
                    s["proc"].wait(timeout=3)
            except Exception:
                pass
            try:
                if s.get("vm_log") is not None:
                    s["vm_log"].close()
            except Exception:
                pass
        try:
            Path("/sys/fs/cgroup/cgroup.procs").write_text(str(os.getpid()))
        except OSError:
            pass
        cleanup_cgroup(cg_root)
        try:
            (zp / "enabled").write_text(orig_zswap["enabled"])
            (zp / "zpool").write_text(orig_zswap["zpool"])
            (zp / "compressor").write_text(orig_zswap["compressor"])
            (zp / "max_pool_percent").write_text(orig_zswap["max_pool_percent"])
        except OSError as exc:
            print("Warning restoring zswap:", exc, file=sys.stderr)
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    if os.geteuid() != 0:
        print("Must run as root", file=sys.stderr)
        return 2
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=("go763", "mixed-n8", "swe55-mixed-n12", "swe55-mixed-n16"), required=True)
    p.add_argument("--residency-mode", choices=("two-state", "three-state"), default="three-state")
    p.add_argument("--n-vms", type=int, default=8)
    p.add_argument("--pool-mib", type=int, default=6144)
    p.add_argument("--high-mib", type=int, default=5632)
    p.add_argument("--zswap-max-mib", type=int, default=384)
    p.add_argument("--swap-max-mib", type=int, default=7800)
    p.add_argument("--wait-target-mib", type=int, default=128)
    p.add_argument("--cold-park-target-mib", type=float, default=32.0)
    p.add_argument("--cold-park-wait-s", type=float, default=10.0)
    p.add_argument("--guest-ram-mib", type=int, default=6144)
    p.add_argument("--stagger-s", type=float, default=None)
    p.add_argument("--boot-wave-size", type=int, default=4)
    p.add_argument("--prepared-work-dir", type=str, default="")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--control-cpus", type=str, default=CONTROL_CPUS)
    p.add_argument("--vm-cpus", type=str, default="")
    p.add_argument("--allow-cpu-oversub", action="store_true")
    p.add_argument("--max-active-vms", type=int, default=0, help="Max concurrent unpaused ACTIVE VMs (0=auto from VM CPUs)")
    p.add_argument("--min-active-vms", type=int, default=0, help="AIMD floor for concurrent ACTIVE VMs (0=auto: 25%% of max on large hosts)")
    p.add_argument("--max-paused-vms", type=int, default=0, help="Max simultaneously paused VMs (0=auto: <=64 on large hosts)")
    p.add_argument("--max-pause-slice-s", type=float, default=0.0, help="Seconds before worker requests resume (0=auto: 2s/3s)")
    p.add_argument("--max-step-pause-s", type=float, default=30.0, help="Cumulative per-step pause budget seconds (0=unlimited)")
    p.add_argument("--release-batch-cap", type=int, default=0, help="Max VMs released per control tick (0=auto)")
    p.add_argument("--no-wake-gate", action="store_true", help="Use first-release admission only")
    p.add_argument("--swap-in-limit-mibs", type=float, default=384.0, help="Throttle new admissions above this swap-in rate (0 disables)")
    p.add_argument("--no-admission-control", action="store_true", help="Disable closed-loop release admission control")
    p.add_argument("--host-mem-warn-mib", type=float, default=0.0, help="Host MemAvailable warn threshold MiB (0=auto)")
    p.add_argument("--host-mem-floor-mib", type=float, default=0.0, help="Host MemAvailable emergency floor MiB (0=auto)")
    p.add_argument("--watchdog-stall-s", type=float, default=10.0, help="Main-loop watchdog stall threshold in seconds")
    p.add_argument("--progress-interval-s", type=float, default=25.0, help="Periodic progress log interval in seconds")
    p.add_argument("--numa-audit", dest="numa_audit", action="store_true", default=None)
    p.add_argument("--no-numa-audit", dest="numa_audit", action="store_false")
    p.add_argument("--limit-nofile", type=int, default=default_target_nofile())
    p.add_argument("--no-auto-raise-nofile", action="store_true", default=not default_auto_raise_nofile())
    args = p.parse_args()
    V35_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    try:
        run_v35_daemon(args)
    except InsufficientFDLimitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
