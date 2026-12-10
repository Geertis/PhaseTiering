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
from concurrent.futures import Future, ThreadPoolExecutor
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
    HostVMHelper,
    InsufficientFDLimitError,
    VsockMuxClient,
    apply_host_pageout,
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
    format_fd_preflight_summary,
    libc,
    paging_delta,
    pause_slot,
    read_cg_summary,
    resume_slot,
    sh,
    update_refault_protect_on_end,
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
    sh(["cp", "--reflink=auto", "--sparse=always", case["golden"], str(dst_ext4)], timeout=300)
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
        replay_sh.write_text(build_replay_script(case))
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
            sh(["cp", "--reflink=auto", "--sparse=always", str(tpl), str(work_ext4)], timeout=300)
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


def cold_park_reclaim(slot: dict[str, Any], target_mib: float = 32.0, bypass_zswap: bool = True) -> dict[str, Any]:
    """Deep Host reclaim for COLD-PARKED state (bypass zswap -> NVMe SSD only under pool/zswap pressure)."""
    cg: Path = slot["cg"]
    try:
        (cg / "memory.low").write_text("0")
        (cg / "memory.zswap.max").write_text("0" if bypass_zswap else "max")
    except OSError:
        pass
    reclaimed_req = 0.0
    for _ in range(4):
        cs = read_cg_summary(cg)
        cur_mib = cs["current_bytes"] / MIB
        if cur_mib <= target_mib + 8.0:
            break
        ask_mib = min(512.0, max(8.0, cur_mib - target_mib))
        reclaimed_req += ask_mib
        try:
            (cg / "memory.reclaim").write_text(str(int(ask_mib * MIB)))
        except OSError:
            break
    cs_after = read_cg_summary(cg)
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
    fd_info = ensure_fd_limit(
        n,
        boot_wave_size=wave_size,
        reclaim_workers=6,
        target_nofile=getattr(args, "limit_nofile", None),
        auto_raise=(
            not args.no_auto_raise_nofile
            if hasattr(args, "no_auto_raise_nofile")
            else None
        ),
    )
    print(format_fd_preflight_summary(fd_info), flush=True)
    assert n <= len(NUMA1_CPU_PAIRS), f"n={n} exceeds {len(NUMA1_CPU_PAIRS)} NUMA-1 CPU pairs"

    is_three_state = (args.residency_mode == "three-state")
    pool_mib = args.pool_mib
    high_mib = args.high_mib
    zswap_max_mib = args.zswap_max_mib
    swap_cap_bytes = int(args.swap_max_mib * MIB)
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
    configure_zswap(zswap_max_mib > 0, max_pct=20)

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
    reclaim_pool = ThreadPoolExecutor(max_workers=6)
    reclaim_inflight: dict[int, Future] = {}
    selector = selectors.EpollSelector()
    t_series: list[dict[str, Any]] = []

    try:
        pool_bytes = pool_mib * MIB
        high_bytes = high_mib * MIB
        zswap_bytes = zswap_max_mib * MIB
        used_cpus = sorted({c for pair in NUMA1_CPU_PAIRS[:n] for c in pair})
        cpu_spec = f"{CONTROL_CPUS}," + ",".join(str(c) for c in used_cpus)

        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text(cpu_spec)
        (cg_root / "memory.max").write_text(str(pool_bytes))
        (cg_root / "memory.high").write_text(str(high_bytes))
        (cg_root / "memory.swap.max").write_text(str(swap_cap_bytes))
        (cg_root / "memory.zswap.max").write_text(str(zswap_bytes))
        (cg_root / "memory.oom.group").write_text("0")
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

        if not control_cg.exists():
            control_cg.mkdir()
        (control_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (control_cg / "cpuset.cpus").write_text(CONTROL_CPUS)
        (control_cg / "memory.swap.max").write_text(str(swap_cap_bytes))
        if not pre_entered:
            (control_cg / "cgroup.procs").write_text(str(os.getpid()))
        try:
            Path("/proc/self/oom_score_adj").write_text("-1000")
        except OSError:
            pass
        os.sched_setaffinity(0, set(range(32, 36)))

        print(
            f"=== Starting {tag} (suite={args.suite}, mode={args.residency_mode}, n={n}, "
            f"B_max={pool_mib}M, B_high={high_mib}M, zswap={zswap_max_mib}M, guest_ram={args.guest_ram_mib}M, "
            f"stagger={rel_interval}s, boot_wave={args.boot_wave_size}) ===",
            flush=True,
        )

        # Wave-Staggered Zero-SSH Boot + Immediate Park (eliminates multi-VM boot-spike wall!)
        t_boot_start = time.monotonic()
        boot_peak_observed_mib = 0.0

        for wave_start in range(0, n, wave_size):
            wave_end = min(n, wave_start + wave_size)
            wave_slots = []
            for i in range(wave_start, wave_end):
                sp = specs[i]
                cpu_lo, cpu_hi = NUMA1_CPU_PAIRS[i]
                sdir = disks[i]["dir"]
                vm_cg = cg_root / f"slot-{i}"
                vm_cg.mkdir()
                (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
                (vm_cg / "cpuset.cpus").write_text(f"{cpu_lo}-{cpu_hi}")
                (vm_cg / "memory.max").write_text("max")
                (vm_cg / "memory.swap.max").write_text(str(swap_cap_bytes))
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
                    "pause_max_slice_s": 0.0,
                    "pause_count": 0,
                    "sigstop_fallback_count": 0,
                    "pause_api_ms_list": [],
                    "resume_api_ms_list": [],
                    "donation_count": 0,
                    "cold_park_entries": 0,
                    "parked_wake_count": 0,
                    "parked_cur_samples": [],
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

            # Wait for current wave to connect over virtio-vsock, then immediately park before next wave!
            for s in wave_slots:
                conn_s = s["mux"].connect_blocking(timeout_s=45.0, proc=s["proc"])
                zones, max_pfn = discover_gpa_hva_zones(s["proc"].pid, s["vm_log_path"])
                s["pm"] = HostVMHelper(s["proc"].pid, zones, max_pfn)
                selector.register(s["mux"].sock, selectors.EVENT_READ, data=s)
                s["wait_since"] = time.monotonic()

            if is_three_state:
                p_pre = read_cg_summary(cg_root)
                pre_ratio = p_pre["current_bytes"] / max(1, high_bytes)
                futs = []
                parked_in_wave = []
                for s in wave_slots:
                    # Only cold-park wave slots if DRAM is filling up (>55% B_high) or slot waits >=15s for release
                    wait_before_release = s["lane"] * rel_interval
                    if pre_ratio >= 0.55 or wait_before_release >= 15.0:
                        bypass = (pre_ratio >= 0.65)
                        tgt = args.cold_park_target_mib if bypass else 64.0
                        futs.append(reclaim_pool.submit(cold_park_reclaim, s, tgt, bypass))
                        parked_in_wave.append(s)
                    else:
                        s["state"] = "WARM_WAIT"
                for s, f in zip(parked_in_wave, futs):
                    f.result()
                    s["state"] = "COLD_PARKED"
            else:
                futs = []
                for s in wave_slots:
                    cs0 = read_cg_summary(s["cg"])
                    sh0 = cs0["stat"]["shmem"] / MIB
                    if sh0 > args.wait_target_mib:
                        futs.append(reclaim_pool.submit(emergency_reclaim_slot, s, sh0 - args.wait_target_mib))
                    s["state"] = "WARM_WAIT"
                for f in futs:
                    f.result()

            p_now = read_cg_summary(cg_root)
            boot_peak_observed_mib = max(boot_peak_observed_mib, p_now["peak_bytes"] / MIB)
            print(
                f"  [boot-wave {wave_start:2d}..{wave_end-1:2d}] ready={wave_end}/{n} "
                f"parent_cur={p_now['current_bytes']/MIB:6.1f}M peak={p_now['peak_bytes']/MIB:6.1f}M "
                f"sw={p_now['swap_current_bytes']/MIB:6.1f}M zsw={p_now['zswap_current_bytes']/MIB:5.1f}M",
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
        t_batch_start = time.monotonic()
        ctrl_cpu_start = read_cg_summary(control_cg)["cpu_usage_usec"]
        daemon_proc_cpu_start = time.process_time_ns()
        main_thread_cpu_start = time.thread_time_ns()
        prev_parent_high = read_cg_summary(cg_root)["events"].get("high", 0)
        prev_parent_psi = read_cg_summary(cg_root)["psi_some_total_us"]
        prev_loop_t = t_batch_start
        parent_dram_gib_s = 0.0
        next_release_idx = 0
        last_log_t = 0.0
        last_control_tick_t = 0.0
        congestion_episodes = 0
        in_congestion = False
        congestion_clear_since = 0.0
        wait_donations_total = 0
        epoll_wakeups = 0
        parent_ratio_high = 0.0
        ctrl_procs_list = [int(x) for x in (control_cg / "cgroup.procs").read_text().split() if x.isdigit()]
        open_fds_steady = max(0, count_open_fds())

        while not all(s["retired"] for s in slots):
            now = time.monotonic()
            tick_interval = 0.05 if (in_congestion or parent_ratio_high >= 0.80) else 0.25
            wait_s = max(0.005, min(tick_interval, (last_control_tick_t + tick_interval) - now))
            ready = selector.select(timeout=wait_s)
            now = time.monotonic()
            elapsed = now - t_batch_start
            hiprio_just_started = False

            # (1) Drain incoming virtio-vsock messages
            if ready:
                epoll_wakeups += 1
                for key, _evmask in ready:
                    s = key.data
                    for m in s["mux"].read_messages():
                        mtype = m[0]
                        if mtype == "EV":
                            _, ev_type, cid, g_mono_ns = m
                            s["n_ev_rx"] += 1
                            s["pred_slot"].feed_vsock_phase_event(ev_type, cid, g_mono_ns / 1e9)
                            cs_tmp = read_cg_summary(s["cg"])
                            faults_now = cs_tmp["stat"]["zswpin"] + cs_tmp["stat"]["pswpin"]
                            if ev_type == "START":
                                if s["state"] == "COLD_PARKED":
                                    s["parked_wake_count"] += 1
                                try:
                                    (s["cg"] / "memory.zswap.max").write_text("max")
                                except OSError:
                                    pass
                                s["cur_call_id"] = cid
                                s["state"] = "ACTIVE"
                                s["wait_exhausted_cid"] = -1
                                if s["priority"] == 0:
                                    hiprio_just_started = True
                                if cid >= 2:
                                    s["active_wfb"] = {"cid": cid, "t0": now, "faults0": s["faults_last_wait"], "done": False}
                            elif ev_type == "END":
                                s["cur_call_id"] = cid
                                s["state"] = "WARM_WAIT"
                                s["wait_since"] = now
                                if s["active_wfb"] is not None and not s["active_wfb"]["done"]:
                                    s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                                    s["active_wfb"]["done"] = True
                                s["faults_last_wait"] = faults_now
                                update_refault_protect_on_end(s, cid)
                        elif mtype == "DIAG":
                            _, g_ns, g_oom, cg_oom, wl_mem, wl_cpu, wl_anon, wl_file, wl_pids = m
                            s["diag_inflight"] = False
                            s["n_diag_rx"] += 1
                            if s["diag_sent_ns"] > 0:
                                s["diag_rtt_ms"].append((time.perf_counter_ns() - s["diag_sent_ns"]) / 1e6)
                                s["diag_sent_ns"] = 0
                            s["guest_oom_kill"] = max(s["guest_oom_kill"], g_oom)
                            s["cg_oom_kill"] = max(s["cg_oom_kill"], cg_oom)
                            p_state = "active" if s["state"] == "ACTIVE" else "wait"
                            s["pred_slot"].feed_vsock_diag(
                                g_ns / 1e9, wl_mem, wl_cpu, wl_anon, wl_file, wl_pids, p_state
                            )
                            s["pred_slot"].step_predict(shared_profile)
                        elif mtype == "HINTS":
                            _, hmeta, raw_bytes = m
                            s["scan_inflight"] = False
                            s["n_scan_rx"] += 1
                            if not s["done"] and not s["retired"] and s["state"] == "WARM_WAIT":
                                fut = reclaim_inflight.get(s["lane"])
                                if fut is None or fut.done():
                                    reclaim_inflight[s["lane"]] = reclaim_pool.submit(
                                        apply_host_pageout, s, hmeta, raw_bytes,
                                        s["scan_req_need_mib"], s["scan_req_cid"],
                                    )
                        elif mtype == "DONE":
                            _, rc, wall_ms, g_oom, cg_oom = m
                            s["returncode"] = rc
                            s["wall_s"] = round(wall_ms / 1000.0, 3)
                            s["guest_oom_kill"] = max(s["guest_oom_kill"], g_oom)
                            s["cg_oom_kill"] = max(s["cg_oom_kill"], cg_oom)
                            s["replay_finishing"] = True
                            if s["paused"]:
                                resume_slot(s, now)
                            s["paging_at_done"] = read_cg_summary(s["cg"])["stat"]
                            s["awaiting_result"] = True
                            s["mux"].send_cmd(b"READFILE /mnt/workload/out/result.json\n")
                        elif mtype == "FILE":
                            _, fmeta, raw_bytes = m
                            if s["awaiting_result"]:
                                s["awaiting_result"] = False
                                if fmeta.get("ok") and raw_bytes:
                                    try:
                                        (s["dir"] / "result.json").write_bytes(raw_bytes)
                                        parsed = json.loads(raw_bytes.decode("utf-8"))
                                        steps = parsed.get("steps") or []
                                        times = [st["elapsed_s"] for st in steps if not st.get("skipped")]
                                        p99 = statistics.quantiles(times, n=100, method="inclusive")[98] if len(times) >= 2 else (times[0] if times else None)
                                        p50 = statistics.median(times) if times else None
                                        s["result"] = {
                                            "e2e_s": parsed.get("e2e_s"),
                                            "executed_calls": parsed.get("executed_calls"),
                                            "tool_p50_s": round(p50, 4) if p50 is not None else None,
                                            "tool_p99_s": round(p99, 4) if p99 is not None else None,
                                        }
                                        del parsed, steps, times
                                    except Exception:
                                        pass
                                del raw_bytes
                                malloc_trim_now()
                                s["done"] = True
                                s["done_offset_s"] = round(elapsed, 3)
                                s["poweroff_sent"] = True
                                s["mux"].send_cmd(b"POWEROFF\n")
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

            if hiprio_just_started and parent_ratio_high >= 0.80:
                for v in slots:
                    if not v["retired"] and not v["done"] and not v["replay_finishing"] and v["state"] == "ACTIVE" and not v["paused"] and v["priority"] > 0:
                        pause_slot(v, now)

            # (2) Release scheduled VMs via zero-SSH vsock RUN
            while next_release_idx < n and elapsed >= next_release_idx * rel_interval:
                s = slots[next_release_idx]
                s["released"] = True
                try:
                    (s["cg"] / "memory.zswap.max").write_text("max")
                except OSError:
                    pass
                s["state"] = "ACTIVE"
                s["paging_at_release"] = read_cg_summary(s["cg"])["stat"]
                s["mux"].send_cmd(b"RUN /mnt/workload/tmp/replay_v34.sh\n")
                if n <= 8 or next_release_idx % 4 == 0 or next_release_idx == n - 1:
                    print(f"  [release] t={elapsed:6.1f}s slot-{s['lane']:2d} ({s['spec']['label']}) started", flush=True)
                next_release_idx += 1

            if not hiprio_just_started and (now - last_control_tick_t) < tick_interval:
                continue
            dt = max(1e-3, now - prev_loop_t)
            prev_loop_t = now
            last_control_tick_t = now

            # (3) Completions & retirements
            for s in slots:
                if s["replay_finishing"] and s["paused"]:
                    resume_slot(s, now)
                if not s["done"] and s["proc"].poll() is not None:
                    s["done"] = True
                    s["done_offset_s"] = round(elapsed, 3)
                    s["returncode"] = s["proc"].returncode
                if s["done"] and not s["retired"]:
                    if s["proc"].poll() is None:
                        if elapsed - s["done_offset_s"] > 12.0:
                            s["proc"].terminate()
                    else:
                        s["retired"] = True
                        s["state"] = "RETIRED"
                        fut_ev = reclaim_inflight.pop(s["lane"], None)
                        if fut_ev is not None:
                            try:
                                fut_ev.result(timeout=3.0)
                            except Exception:
                                pass
                        if s["pm"] is not None:
                            s["pm"].close()
                            s["pm"] = None
                        if s["mux"].sock is not None:
                            try:
                                selector.unregister(s["mux"].sock)
                            except Exception:
                                pass
                        s["mux"].close()
                        try:
                            (s["cg"] / "memory.low").write_text("0")
                        except OSError:
                            pass

            # (4) Periodic virtio-vsock DIAG (skip COLD_PARKED VMs so we don't wake their agent pages!)
            diag_period = 0.25 if n <= 8 else 0.50
            for s in slots:
                if s["retired"] or s["done"] or s["paused"] or s["mux"].closed:
                    continue
                if s["state"] == "COLD_PARKED":
                    continue  # Zero polling wakeups while COLD-PARKED!
                if not s["diag_inflight"] and (now - s["last_diag_t"]) >= diag_period:
                    s["diag_inflight"] = True
                    s["last_diag_t"] = now
                    s["diag_sent_ns"] = time.perf_counter_ns()
                    s["mux"].send_cmd(b"DIAG\n")

            # (5) Read parent & slot cgroups + gated-PSI congestion detector
            parent_stat = read_cg_summary(cg_root)
            parent_dram_gib_s += (parent_stat["current_bytes"] / GIB) * dt
            parent_ratio_max = parent_stat["current_bytes"] / pool_bytes
            parent_ratio_high = parent_stat["current_bytes"] / max(1, high_bytes)
            parent_zswap_ratio = parent_stat["zswap_current_bytes"] / max(1, zswap_bytes) if zswap_bytes > 0 else 1.0
            swap_tight = parent_stat["swap_current_bytes"] >= 0.88 * swap_cap_bytes

            cur_high_ev = parent_stat["events"].get("high", 0)
            d_high = cur_high_ev - prev_parent_high
            prev_parent_high = cur_high_ev

            cur_psi = parent_stat["psi_some_total_us"]
            psi_pct = 100.0 * max(0, cur_psi - prev_parent_psi) / (dt * 1e6)
            prev_parent_psi = cur_psi

            raw_congested = (d_high > 0) or (parent_ratio_high >= 0.93) or (parent_ratio_high >= 0.85 and psi_pct >= 15.0)
            if raw_congested:
                if not in_congestion:
                    in_congestion = True
                    congestion_episodes += 1
                congestion_clear_since = 0.0
            elif in_congestion:
                if parent_ratio_high < 0.85 and d_high == 0:
                    if congestion_clear_since == 0.0:
                        congestion_clear_since = now
                    elif now - congestion_clear_since >= 0.25:
                        in_congestion = False
                        congestion_clear_since = 0.0

            slot_stats: dict[int, dict[str, Any]] = {}
            for s in slots:
                if s["retired"] or s["done"]:
                    continue
                cs = read_cg_summary(s["cg"])
                slot_stats[s["lane"]] = cs
                shmem_mib = cs["stat"]["shmem"] / MIB
                s["growth_mibs"] = (shmem_mib - s["prev_shmem_mib"]) / dt
                s["prev_shmem_mib"] = shmem_mib
                if s["released"]:
                    s["dram_gib_s"] += (cs["current_bytes"] / GIB) * dt
                    if s["state"] == "ACTIVE":
                        s["time_active_s"] += dt
                    elif s["state"] == "WARM_WAIT":
                        s["time_warm_wait_s"] += dt
                    elif s["state"] == "COLD_PARKED":
                        s["time_cold_parked_s"] += dt
                        s["parked_cur_samples"].append(cs["current_bytes"] / MIB)
                if s["active_wfb"] is not None and not s["active_wfb"]["done"] and (now - s["active_wfb"]["t0"]) >= 1.0:
                    faults_now = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]
                    s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                    s["active_wfb"]["done"] = True

            # (6) v3.3 Congestion Governance Engine (Wait-Peer Donation + Micro-Pause Serialization)
            live_slots = [s for s in slots if not s["retired"] and not s["done"] and not s["replay_finishing"]]
            active_running = [s for s in live_slots if s["state"] == "ACTIVE" and not s["paused"]]
            paused_slots = [s for s in live_slots if s["paused"]]
            hiprio_active = [s for s in live_slots if s["priority"] == 0 and s["state"] == "ACTIVE"]

            if in_congestion or parent_ratio_high >= 0.85:
                min_active_prio = min((s["priority"] for s in active_running), default=99)
                # B1: Wait-Peer Emergency Donation (both WARM_WAIT and under-parked COLD_PARKED)
                for w in live_slots:
                    if w["state"] in ("WARM_WAIT", "COLD_PARKED") and not w["paused"] and w["priority"] >= min_active_prio:
                        cs_w = slot_stats.get(w["lane"])
                        if cs_w is None:
                            continue
                        cur_w = cs_w["current_bytes"] / MIB
                        fut = reclaim_inflight.get(w["lane"])
                        if cur_w > 64.0 and (fut is None or fut.done()) and (now - w["last_evict_t"]) >= 0.40:
                            w["last_evict_t"] = now
                            w["donation_count"] += 1
                            wait_donations_total += 1
                            reclaim_inflight[w["lane"]] = reclaim_pool.submit(
                                cold_park_reclaim if is_three_state else emergency_reclaim_slot,
                                w,
                                args.cold_park_target_mib if is_three_state else max(64.0, (cs_w["stat"]["shmem"] / MIB) - 64.0),
                            )

                # B2: Targeted Lossless Micro-Pause Serialization
                if in_congestion and len(active_running) >= 2:
                    low_active = [s for s in active_running if s["priority"] > 0]
                    if hiprio_active and low_active:
                        victims = sorted(
                            low_active,
                            key=lambda x: (x["growth_mibs"], slot_stats[x["lane"]]["stat"]["shmem"]),
                            reverse=True,
                        )
                    elif low_active and len(low_active) >= 2:
                        ordered = sorted(low_active, key=lambda x: (x["paused_total_s"], x["lane"]))
                        victims = ordered[1:]
                    elif len(active_running) >= 3:
                        # Homogeneous extreme density: keep 2 active VMs running, serialize excess
                        ordered = sorted(active_running, key=lambda x: (x["paused_total_s"], x["lane"]))
                        victims = ordered[2:]
                    else:
                        victims = []
                    for v in victims:
                        if (now - v["last_resume_t"]) < 0.50:
                            continue
                        if pause_slot(v, now):
                            cs_v = slot_stats.get(v["lane"])
                            fut = reclaim_inflight.get(v["lane"])
                            if cs_v and cs_v["current_bytes"] > 192 * MIB and (fut is None or fut.done()):
                                v["last_evict_t"] = now
                                reclaim_inflight[v["lane"]] = reclaim_pool.submit(
                                    emergency_reclaim_slot, v, min(512.0, (cs_v["current_bytes"] / MIB) - 128.0)
                                )

                # B3: Drain already-paused victims while parent stays congested
                for pslot in paused_slots:
                    cs_p = slot_stats.get(pslot["lane"])
                    fut = reclaim_inflight.get(pslot["lane"])
                    if cs_p and cs_p["current_bytes"] > 192 * MIB and (fut is None or fut.done()) and (now - pslot["last_evict_t"]) >= 0.40:
                        pslot["last_evict_t"] = now
                        reclaim_inflight[pslot["lane"]] = reclaim_pool.submit(
                            emergency_reclaim_slot, pslot, min(384.0, (cs_p["current_bytes"] / MIB) - 128.0)
                        )

            paused_slots = [s for s in live_slots if s["paused"]]
            if paused_slots:
                if not in_congestion and parent_ratio_high < 0.85 and not (hiprio_active and parent_ratio_high >= 0.80):
                    ordered_p = sorted(paused_slots, key=lambda x: x["pause_started_t"])
                    resume_slot(ordered_p[0], now)
                else:
                    for pslot in paused_slots:
                        if (now - pslot["pause_started_t"]) >= 2.0:
                            resume_slot(pslot, now)

            # (7) Three-State vs Two-State Per-Slot Residency Controller
            active_now = [s for s in live_slots if s["state"] == "ACTIVE" and not s["paused"]]
            hiprio_running = [s for s in active_now if s["priority"] == 0]
            t_park_now = compute_adaptive_t_park(parent_ratio_high, args.cold_park_wait_s)

            for s in live_slots:
                cs = slot_stats.get(s["lane"])
                if cs is None:
                    continue
                cur_mib = cs["current_bytes"] / MIB
                shmem_mib = cs["stat"]["shmem"] / MIB

                if s["paused"]:
                    (s["cg"] / "memory.low").write_text("0")
                    continue

                if s["state"] == "ACTIVE":
                    if hiprio_running:
                        low_val = min(2560 * MIB, int(0.75 * high_bytes / len(hiprio_running))) if s["priority"] == 0 else 0
                    else:
                        low_val = min(2048 * MIB, int(0.70 * high_bytes / max(1, len(active_now))))
                    (s["cg"] / "memory.low").write_text(str(low_val))
                    (s["cg"] / "memory.zswap.max").write_text("max")
                    continue

                # Clean completed reclaim futures
                fut = reclaim_inflight.get(s["lane"])
                if fut is not None and fut.done():
                    try:
                        em = fut.result()
                        if em.get("exhausted"):
                            s["wait_exhausted_cid"] = em.get("evict_cid", s["cur_call_id"])
                    except Exception:
                        pass
                    reclaim_inflight.pop(s["lane"], None)
                    fut = None

                wait_age = now - s["wait_since"]
                s["faults_last_wait"] = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]
                (s["cg"] / "memory.low").write_text("0")

                # THREE-STATE TRANSITION: WARM_WAIT -> COLD_PARKED after adaptive T_park!
                if is_three_state and s["released"] and wait_age >= t_park_now:
                    if s["state"] != "COLD_PARKED":
                        s["state"] = "COLD_PARKED"
                        s["cold_park_entries"] += 1
                    # Bypass zswap -> SSD only when pool DRAM or zswap is actually pressured
                    bypass_zswap = (parent_ratio_high >= 0.75) or (parent_zswap_ratio >= 0.80)
                    target_mib = args.cold_park_target_mib if bypass_zswap else 64.0
                    (s["cg"] / "memory.zswap.max").write_text("0" if bypass_zswap else "max")
                    # Respect swap headroom: never dump into SSD swap when DRAM is calm (<0.65) or swap is tight
                    need_deep_reclaim = (
                        (parent_ratio_high >= 0.65)
                        and not (swap_tight and parent_ratio_high < 0.85)
                        and cur_mib > target_mib + 20.0
                        and fut is None
                        and (now - s["last_cold_park_t"]) >= 3.0
                    )
                    if need_deep_reclaim:
                        s["last_cold_park_t"] = now
                        s["last_evict_t"] = now
                        reclaim_inflight[s["lane"]] = reclaim_pool.submit(
                            cold_park_reclaim, s, target_mib, bypass_zswap
                        )
                    continue

                # WARM_WAIT (v3.2 semantic MADV_PAGEOUT keeping Tier-4 hot set)
                if parent_ratio_high > 0.88 and wait_age >= 4.0:
                    (s["cg"] / "memory.zswap.max").write_text("0")
                else:
                    (s["cg"] / "memory.zswap.max").write_text("max")

                if s["wait_passes_cid"] != s["cur_call_id"]:
                    s["wait_passes_cid"] = s["cur_call_id"]
                    s["wait_passes_cnt"] = 0
                exhausted = (s["wait_exhausted_cid"] == s["cur_call_id"] and parent_ratio_max <= 0.85)
                allow_pass = (s["wait_passes_cnt"] == 0) or (s["wait_passes_cnt"] == 1 and shmem_mib > args.wait_target_mib + 192.0)
                if (
                    s["released"]
                    and not s["scan_inflight"]
                    and not (swap_tight and parent_ratio_high < 0.85)
                    and wait_age >= 0.80
                    and (now - s["last_evict_t"]) >= 1.50
                    and allow_pass
                    and not exhausted
                    and shmem_mib > args.wait_target_mib + 16.0
                    and fut is None
                ):
                    need_mib = min(2048.0, shmem_mib - args.wait_target_mib)
                    s["last_evict_t"] = now
                    s["wait_passes_cnt"] += 1
                    s["scan_inflight"] = True
                    s["scan_req_need_mib"] = need_mib
                    s["scan_req_cid"] = s["cur_call_id"]
                    s["mux"].send_cmd(b"SCAN v32 524288\n")

            # (8) Telemetry & NUMA N2 == 0 audit
            if now - last_log_t >= 2.0:
                for s in slots:
                    if not s["retired"] and not s["done"] and s["proc"].poll() is None:
                        nm = vmm_numa_mib(s["proc"].pid)
                        s["numa_n2_peak_mib"] = max(s["numa_n2_peak_mib"], nm.get("N2", 0.0))
                ctrl_snap = read_cg_summary(control_cg)
                n_act = sum(1 for s in live_slots if s["state"] == "ACTIVE" and not s["paused"])
                n_warm = sum(1 for s in live_slots if s["state"] == "WARM_WAIT")
                n_cold = sum(1 for s in live_slots if s["state"] == "COLD_PARKED")
                n_pau = sum(1 for s in live_slots if s["paused"])
                t_series.append({
                    "t_s": round(elapsed, 2),
                    "parent_cur_mib": round(parent_stat["current_bytes"] / MIB, 1),
                    "ctrl_cur_mib": round(ctrl_snap["current_bytes"] / MIB, 1),
                    "parent_zswap_mib": round(parent_stat["zswap_current_bytes"] / MIB, 1),
                    "parent_swap_mib": round(parent_stat["swap_current_bytes"] / MIB, 1),
                    "high_ev": cur_high_ev,
                    "n_active": n_act,
                    "n_warm": n_warm,
                    "n_cold": n_cold,
                    "n_paused": n_pau,
                })
                if int(elapsed) % 25 < 2:
                    print(
                        f"  [t={elapsed:5.0f}s] parent={parent_stat['current_bytes']/MIB:6.1f}/{pool_mib}M "
                        f"ctrl={ctrl_snap['current_bytes']/MIB:4.1f}M "
                        f"(zsw={parent_stat['zswap_current_bytes']/MIB:5.1f}M, sw={parent_stat['swap_current_bytes']/MIB:6.1f}M, "
                        f"hi={cur_high_ev}, oom={parent_stat['events'].get('oom_kill',0)}, "
                        f"A/W/C/P={n_act}/{n_warm}/{n_cold}/{n_pau}, don={wait_donations_total})",
                        flush=True,
                    )
                last_log_t = now

        # Collect final summary
        batch_s = round(time.monotonic() - t_batch_start, 3)
        final_parent = read_cg_summary(cg_root)
        ctrl_final = read_cg_summary(control_cg)
        ctrl_cg_cpu_s = round(max(0, ctrl_final["cpu_usage_usec"] - ctrl_cpu_start) / 1e6, 3)
        daemon_cpu_s = round((time.process_time_ns() - daemon_proc_cpu_start) / 1e9, 3)
        main_epoll_cpu_s = round((time.thread_time_ns() - main_thread_cpu_start) / 1e9, 3)
        self_mem_final = self_memory_mib()

        slot_scores = []
        tot_zout = tot_zin = tot_zwb = tot_pout = tot_pin = 0
        all_parked_samples: list[float] = []
        for s in slots:
            res = s["result"] or {}
            slot_cg_final = read_cg_summary(s["cg"])
            traj_pg = paging_delta(s["paging_at_done"] or slot_cg_final["stat"], s["paging_at_release"] or {})
            tot_zout += traj_pg["zswpout"]
            tot_zin += traj_pg["zswpin"]
            tot_zwb += traj_pg["zswpwb"]
            tot_pout += traj_pg["pswpout"]
            tot_pin += traj_pg["pswpin"]
            all_parked_samples.extend(s["parked_cur_samples"])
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
                "sigstop_fallback_count": s["sigstop_fallback_count"],
                "donation_count": s["donation_count"],
                "cold_park_entries": s["cold_park_entries"],
                "parked_wake_count": s["parked_wake_count"],
                "time_active_s": round(s["time_active_s"], 1),
                "time_warm_wait_s": round(s["time_warm_wait_s"], 1),
                "time_cold_parked_s": round(s["time_cold_parked_s"], 1),
                "mean_parked_mib": round(statistics.mean(s["parked_cur_samples"]), 2) if s["parked_cur_samples"] else None,
                "min_parked_mib": round(min(s["parked_cur_samples"]), 2) if s["parked_cur_samples"] else None,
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
        nominal_ratio = round((n * args.guest_ram_mib) / pool_mib, 2)

        summary = {
            "tag": tag,
            "suite": args.suite,
            "residency_mode": args.residency_mode,
            "n_vms": n,
            "pool_mib": pool_mib,
            "high_mib": high_mib,
            "guard_mib": pool_mib - high_mib,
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
            "overshoot_above_high_mib": round(final_parent["peak_bytes"] / MIB - high_mib, 2),
            "parent_swap_peak_mib": round(final_parent["swap_peak_bytes"] / MIB, 2),
            "parent_dram_gib_s": round(parent_dram_gib_s, 2),
            "mean_parent_dram_mib": round((parent_dram_gib_s * 1024.0) / max(1.0, batch_s), 2),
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
                "mean_parked_vm_mib": round(statistics.mean(all_parked_samples), 2) if all_parked_samples else None,
                "min_parked_vm_mib": round(min(all_parked_samples), 2) if all_parked_samples else None,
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
                "total_predictions_computed": sum(r["n_preds"] for r in slot_scores),
            },
            "slots": slot_scores,
        }
        (V35_DIR / f"{tag}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (V35_DIR / f"{tag}-timeseries.json").write_text(json.dumps(t_series) + "\n")
        print(f"\n=== FINISHED {tag} ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "slots"}, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        reclaim_pool.shutdown(wait=False)
        selector.close()
        for s in slots:
            if s.get("paused"):
                try:
                    resume_slot(s, time.monotonic())
                except Exception:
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
    p.add_argument("--limit-nofile", type=int, default=default_target_nofile())
    p.add_argument("--no-auto-raise-nofile", action="store_true", default=not default_auto_raise_nofile())
    args = p.parse_args()
    V35_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    try:
        run_v35_daemon(args)
    except InsufficientFDLimitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
