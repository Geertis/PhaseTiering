#!/usr/bin/env python3
"""
PhaseTiering v3.2: Multi-arm Host-Guest semantic tiering ablation harness under the
Agent-Lifecycle Tiering Standard (ALTS).

Arms:
  - ample               : Unlimited DRAM (28 GiB), no reclaim; measures M_ample(t), E2E & p99 baseline.
  - v31-blind-mglru     : Host native memory.reclaim on WAIT down to wait_target_mib (uncompressed).
  - baseline-short500ms : Traditional 500ms short-window coldness -> Host process_madvise(MADV_PAGEOUT).
  - baseline-chrono-lru : Traditional Guest Inactive-LRU -> Host process_madvise(MADV_PAGEOUT).
  - v32-semantic        : Agent cross-call semantic tiers (Tier 0/1/2, protect Tier 3)
                          + Host Present & refault-feedback protection -> process_madvise(MADV_PAGEOUT).
  - v32-guest-only      : Same Guest Tier 0/1/2/3 without Host refault-feedback bitmap (optional ablation).

All arms use identical Agent tool boundaries (pt_v32_guest_agent + --phase-socket) and identical
Host hardware /proc/<vmm_pid>/pagemap bitmaps (via libhost_pm.so) to measure FCR_500ms, FCR_next1,
FCR_next3, WFB, RWR, DRAM Saved, PCPS, E2E, tool p99, and CPU costs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

MIB = 1 << 20
GIB = 1 << 30
PAGE = 4096
CLK_TCK = os.sysconf("SC_CLK_TCK")
SYS_PIDFD_OPEN = 434

BASE_DIR = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传")
AGENT_BIN = BASE_DIR / "pt_v32_guest_agent"
HOST_PM_SO = BASE_DIR / "libhost_pm.so"
WORK_BASE = Path("/var/tmp/geerties-pt-v32")

CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = Path("/r0/home/geerties/HW/report/261120_PhaseTiering_v1.5.2_SSD/evidence/vmlinux.bin")
ROOT_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
ART_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts")
CLASSIC_CASES_JSON = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/results/PhaseTieing-concurrent-20261110-v77-hardware-ssd/inputs/cases.json")

HOST_NODE = 1
CONTROL_CPUS = "32-35"
VM_CPU_BASE = 36
NET_LANE_BASE = 12
AGENT_TCP_PORT = 9753

CMDLINE = (
    "root=/dev/vda2 rw console=ttyS0 modprobe.blacklist=virtio_balloon "
    "transparent_hugepage=never cgroup_no_v1=all sysctl.vm.mem_profiling=never "
    "swiotlb=1024 dhash_entries=131072 ihash_entries=65536 "
    "thash_entries=8192 uhash_entries=512 coherent_pool=128K"
)

libc = ctypes.CDLL(None, use_errno=True)
libpm = ctypes.CDLL(str(HOST_PM_SO))

libpm.pm_snapshot_present.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_uint64,
]
libpm.pm_snapshot_present.restype = ctypes.c_int64

libpm.pm_diff_evicted.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32,
]
libpm.pm_diff_evicted.restype = ctypes.c_uint32

libpm.pm_check_refaults.argtypes = [
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
]
libpm.pm_check_refaults.restype = ctypes.c_uint32

libpm.pm_filter_and_pageout.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
]
libpm.pm_filter_and_pageout.restype = ctypes.c_int


def sh(cmd: list[str], check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(ip: str, remote: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "BatchMode=yes",
        f"clear@{ip}", remote,
    ], check=False, timeout=timeout)


def scp_to(ip: str, files: list[Path], remote_dir: str) -> None:
    sh([
        "scp", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        *[str(f) for f in files], f"clear@{ip}:{remote_dir}",
    ], check=True, timeout=120)


def read_kv(path: Path) -> dict[str, int]:
    out = {}
    try:
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) == 2 and p[1].isdigit():
                out[p[0]] = int(p[1])
    except OSError:
        pass
    return out


def read_cg_summary(cg: Path) -> dict:
    stat = read_kv(cg / "memory.stat")
    ev = read_kv(cg / "memory.events")
    cpu = read_kv(cg / "cpu.stat")
    def rint(name: str) -> int:
        try:
            return int((cg / name).read_text().strip())
        except (OSError, ValueError):
            return 0
    return {
        "current_bytes": rint("memory.current"),
        "peak_bytes": rint("memory.peak"),
        "swap_current_bytes": rint("memory.swap.current"),
        "swap_peak_bytes": rint("memory.swap.peak"),
        "zswap_current_bytes": rint("memory.zswap.current"),
        "cpu_usage_usec": cpu.get("usage_usec", 0),
        "stat": {k: stat.get(k, 0) for k in ("anon", "file", "shmem", "kernel", "zswap", "zswapped", "zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")},
        "events": ev,
    }


def vmm_numa_mib(pid: int) -> dict[str, float]:
    out: dict[str, int] = {}
    try:
        for line in (Path("/proc") / str(pid) / "numa_maps").read_text().splitlines():
            fields = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
            psize = int(fields.get("kernelpagesize_kB", 4)) * 1024
            for k, v in fields.items():
                if k.startswith("N") and k[1:].isdigit():
                    out[k] = out.get(k, 0) + int(v) * psize
    except OSError:
        pass
    return {k: round(v / MIB, 2) for k, v in sorted(out.items())}


def proc_cpu_ticks(pid: int) -> int | None:
    try:
        rest = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return int(rest[11]) + int(rest[12])
    except (OSError, IndexError, ValueError):
        return None


def configure_zswap(enable: bool, max_pct: int = 20) -> dict:
    p = Path("/sys/module/zswap/parameters")
    if enable:
        try:
            (p / "compressor").write_text("zstd")
        except OSError:
            pass
        (p / "max_pool_percent").write_text(str(max_pct))
        (p / "enabled").write_text("Y")
    else:
        (p / "enabled").write_text("N")
    return {k: (p / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}


def cleanup_cgroup(root: Path) -> None:
    if not root.exists():
        return
    try:
        (root / "cgroup.kill").write_text("1")
    except OSError:
        pass
    time.sleep(0.4)
    for child in sorted(root.iterdir(), reverse=True):
        if child.is_dir():
            for _ in range(40):
                try:
                    child.rmdir()
                    break
                except OSError:
                    time.sleep(0.1)
    for _ in range(40):
        try:
            root.rmdir()
            break
        except OSError:
            time.sleep(0.1)


def load_suite(suite: str) -> list[dict]:
    classic = json.loads(CLASSIC_CASES_JSON.read_text())
    if suite == "dp-n2":
        return [classic[0], classic[2]]  # Dask + Pydicom
    if suite == "classic-n4":
        return classic  # Dask, Numba, Pydicom, Streamlink
    raise ValueError(f"Unknown suite: {suite}")


def discover_gpa_hva_zones(vmm_pid: int, vm_log_path: Path) -> tuple[list[tuple[int, int, int]], int]:
    """Build exact (gpa_lo, gpa_hi, hva_lo) zones sorted by memfd inode ascending (creation order)."""
    log_txt = vm_log_path.read_text(errors="replace")
    srat = [
        (int(lo, 16), int(hi, 16) + 1)
        for lo, hi in re.findall(r"SRAT: Node \d+ PXM \d+ \[mem 0x([0-9a-f]+)-0x([0-9a-f]+)\]", log_txt)
    ]
    memfds = []
    for line in (Path("/proc") / str(vmm_pid) / "maps").read_text().splitlines():
        if re.search(r"/memfd:ch_ram(?: \(deleted\))?$", line.strip()):
            parts = line.split()
            h_lo, h_hi = [int(x, 16) for x in parts[0].split("-")]
            inode = int(parts[4])
            memfds.append((inode, h_lo, h_hi))
    memfds.sort(key=lambda x: x[0])
    if len(srat) != len(memfds) or not srat:
        raise RuntimeError(f"Zone mismatch for pid={vmm_pid}: srat={len(srat)}, memfds={len(memfds)}")
    zones = [(g_lo, g_hi, h_lo) for (g_lo, g_hi), (_, h_lo, _) in zip(srat, memfds)]
    max_pfn = max(g_hi >> 12 for _, g_hi, _ in zones)
    return zones, max_pfn


class GuestAgentClient:
    """Thread-safe framing client for pt_v32_guest_agent TCP protocol (EV lines + HINTS binary)."""

    def __init__(self, ip: str, port: int = AGENT_TCP_PORT) -> None:
        self.ip = ip
        self.port = port
        self.sock: socket.socket | None = None
        self.lock = threading.Lock()
        self.buf = bytearray()
        self.ev_queue: list[tuple[str, int, float]] = []

    def connect(self, timeout_s: float = 20.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                s = socket.create_connection((self.ip, self.port), timeout=2.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.sock = s
                if self.ping():
                    return
            except OSError as exc:
                last_err = exc
                time.sleep(0.2)
        raise RuntimeError(f"Failed to connect to guest agent {self.ip}:{self.port}: {last_err}")

    def close(self) -> None:
        with self.lock:
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None

    def _read_line_locked(self, timeout_s: float) -> str | None:
        assert self.sock is not None
        self.sock.settimeout(timeout_s)
        while True:
            nl = self.buf.find(b"\n")
            if nl >= 0:
                line = bytes(self.buf[:nl]).decode("ascii", errors="replace")
                del self.buf[:nl + 1]
                return line
            chunk = self.sock.recv(65536)
            if not chunk:
                return None
            self.buf.extend(chunk)

    def _read_exact_locked(self, nbytes: int, timeout_s: float) -> bytes:
        assert self.sock is not None
        self.sock.settimeout(timeout_s)
        while len(self.buf) < nbytes:
            chunk = self.sock.recv(min(262144, nbytes - len(self.buf)))
            if not chunk:
                raise EOFError("Guest agent closed during binary HINTS read")
            self.buf.extend(chunk)
        out = bytes(self.buf[:nbytes])
        del self.buf[:nbytes]
        return out

    def _maybe_queue_ev(self, line: str) -> bool:
        if line.startswith("EV "):
            parts = line.split()
            if len(parts) >= 3:
                self.ev_queue.append((parts[1], int(parts[2]), time.monotonic()))
            return True
        return False

    def ping(self) -> bool:
        with self.lock:
            if self.sock is None:
                return False
            self.sock.sendall(b"PING\n")
            for _ in range(16):
                line = self._read_line_locked(3.0)
                if line is None:
                    return False
                if self._maybe_queue_ev(line):
                    continue
                return line.strip() == "PONG"
            return False

    def drain_events(self) -> list[tuple[str, int, float]]:
        with self.lock:
            if self.sock is not None:
                self.sock.setblocking(False)
                try:
                    while True:
                        chunk = self.sock.recv(65536)
                        if not chunk:
                            break
                        self.buf.extend(chunk)
                except (BlockingIOError, InterruptedError):
                    pass
                except OSError:
                    pass
                finally:
                    try:
                        self.sock.setblocking(True)
                    except OSError:
                        pass
                while True:
                    nl = self.buf.find(b"\n")
                    if nl < 0:
                        break
                    line = bytes(self.buf[:nl]).decode("ascii", errors="replace")
                    del self.buf[:nl + 1]
                    self._maybe_queue_ev(line)
            out = self.ev_queue
            self.ev_queue = []
            return out

    def scan(self, mode: str, max_pages: int = 524288) -> tuple[dict, bytes] | None:
        with self.lock:
            if self.sock is None:
                return None
            try:
                self.sock.settimeout(10.0)
                self.sock.sendall(f"SCAN {mode} {max_pages}\n".encode("ascii"))
                while True:
                    line = self._read_line_locked(15.0)
                    if line is None:
                        return None
                    if self._maybe_queue_ev(line):
                        continue
                    if line.startswith("HINTS "):
                        parts = line.split()
                        n_ranges = int(parts[1])
                        meta = {
                            "n_ranges": n_ranges,
                            "out_pages": int(parts[2]),
                            "t0": int(parts[3]),
                            "t1": int(parts[4]),
                            "t2": int(parts[5]),
                            "t3_prot": int(parts[6]),
                            "scan_us": int(parts[7]),
                        }
                        raw = self._read_exact_locked(n_ranges * 16, 15.0) if n_ranges > 0 else b""
                        return meta, raw
            except (OSError, EOFError, ValueError):
                return None


class HostVMHelper:
    """Per-VM Host pagemap & process_madvise context backed by libhost_pm.so."""

    def __init__(self, vmm_pid: int, zones: list[tuple[int, int, int]], max_pfn: int) -> None:
        self.vmm_pid = vmm_pid
        self.zones = zones
        self.n_zones = len(zones)
        self.max_pfn = max_pfn
        self.bm_bytes = (max_pfn + 7) // 8
        self.z_gpa_lo = (ctypes.c_uint64 * self.n_zones)(*[z[0] for z in zones])
        self.z_gpa_hi = (ctypes.c_uint64 * self.n_zones)(*[z[1] for z in zones])
        self.z_hva_lo = (ctypes.c_uint64 * self.n_zones)(*[z[2] for z in zones])
        self.pm_fd = os.open(f"/proc/{vmm_pid}/pagemap", os.O_RDONLY)
        pidfd = libc.syscall(SYS_PIDFD_OPEN, ctypes.c_int(vmm_pid), ctypes.c_uint(0))
        if pidfd < 0:
            os.close(self.pm_fd)
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        self.pidfd = int(pidfd)
        self.prot_cur_bm = (ctypes.c_uint8 * self.bm_bytes)()
        self.prot_prev_bm = (ctypes.c_uint8 * self.bm_bytes)()
        self.protect_count = 0
        self.cur_prot_count = 0
        self.last_rot_cid = 0
        self.pm_lock = threading.Lock()
        self.last_snap_t = 0.0
        self.last_snap_pres = (ctypes.c_uint8 * self.bm_bytes)()

    def close(self) -> None:
        with self.pm_lock:
            if self.pm_fd >= 0:
                try:
                    os.close(self.pm_fd)
                except OSError:
                    pass
                self.pm_fd = -1
            if self.pidfd >= 0:
                try:
                    os.close(self.pidfd)
                except OSError:
                    pass
                self.pidfd = -1

    def maybe_rotate_protect(self, cid: int) -> None:
        """2-gen rolling refault hot-core (rotates every 30 calls; never wipes mid-window)."""
        if cid - self.last_rot_cid >= 30:
            self.prot_prev_bm = self.prot_cur_bm
            self.prot_cur_bm = (ctypes.c_uint8 * self.bm_bytes)()
            self.cur_prot_count = 0
            self.last_rot_cid = cid

    def snapshot_present(self, max_age_s: float = 0.0) -> tuple[ctypes.Array, int]:
        with self.pm_lock:
            now = time.monotonic()
            if max_age_s > 0.0 and (now - self.last_snap_t) <= max_age_s:
                pres = (ctypes.c_uint8 * self.bm_bytes)()
                ctypes.memmove(pres, self.last_snap_pres, self.bm_bytes)
                return pres, -1
            pres = (ctypes.c_uint8 * self.bm_bytes)()
            if self.pm_fd < 0:
                return pres, 0
            cnt = libpm.pm_snapshot_present(
                self.pm_fd, self.z_gpa_lo, self.z_gpa_hi, self.z_hva_lo,
                self.n_zones, ctypes.byref(pres), ctypes.c_uint64(self.max_pfn),
            )
            ctypes.memmove(self.last_snap_pres, pres, self.bm_bytes)
            self.last_snap_t = time.monotonic()
            return pres, int(cnt)

    def diff_evicted(self, before_pres: ctypes.Array, after_pres: ctypes.Array, mask_bm: ctypes.Array | None,
                     max_out: int = 524288) -> tuple[ctypes.Array, int]:
        tmp = (ctypes.c_uint32 * max_out)()
        mask_ptr = ctypes.byref(mask_bm) if mask_bm is not None else None
        total = int(libpm.pm_diff_evicted(
            ctypes.byref(before_pres), ctypes.byref(after_pres), mask_ptr,
            ctypes.c_uint64(self.max_pfn), tmp, ctypes.c_uint32(max_out),
        ))
        n_keep = min(total, max_out)
        if n_keep == 0:
            return (ctypes.c_uint32 * 1)(), 0
        out = (ctypes.c_uint32 * n_keep)()
        ctypes.memmove(out, tmp, n_keep * 4)
        return out, n_keep

    def check_refaults(self, pfns: ctypes.Array, n_ev: int, now_pres: ctypes.Array,
                       seen_flags: ctypes.Array | None, update_protect: bool) -> int:
        if n_ev <= 0:
            return 0
        new_prot = ctypes.c_uint32(0)
        seen_ptr = ctypes.byref(seen_flags) if seen_flags is not None else None
        allow_add = update_protect and (self.cur_prot_count < 24576)
        prot_ptr = ctypes.byref(self.prot_cur_bm) if allow_add else None
        res = int(libpm.pm_check_refaults(
            pfns, ctypes.c_uint32(n_ev), ctypes.byref(now_pres),
            seen_ptr, prot_ptr, ctypes.byref(new_prot),
        ))
        if allow_add:
            self.protect_count += int(new_prot.value)
            self.cur_prot_count += int(new_prot.value)
        return res

    def filter_and_pageout(self, raw_pairs: bytes, n_ranges: int, present_bm: ctypes.Array,
                           use_protect: bool, target_pages: int) -> tuple[dict, ctypes.Array]:
        advised_bm = (ctypes.c_uint8 * self.bm_bytes)()
        if n_ranges <= 0 or target_pages <= 0 or self.pidfd < 0:
            return {"advised_pages": 0, "skipped_absent": 0, "skipped_prot": 0, "syscalls": 0, "err": 0}, advised_bm
        buf = (ctypes.c_char * len(raw_pairs)).from_buffer_copy(raw_pairs)
        advised = ctypes.c_uint32(0)
        skip_abs = ctypes.c_uint32(0)
        skip_prot = ctypes.c_uint32(0)
        syscalls = ctypes.c_uint32(0)
        pcur = ctypes.byref(self.prot_cur_bm) if use_protect else None
        pprev = ctypes.byref(self.prot_prev_bm) if use_protect else None
        err = int(libpm.pm_filter_and_pageout(
            self.pidfd, self.z_gpa_lo, self.z_gpa_hi, self.z_hva_lo, self.n_zones,
            ctypes.byref(buf), ctypes.c_uint32(n_ranges),
            ctypes.byref(present_bm), pcur, pprev, ctypes.byref(advised_bm),
            ctypes.c_uint64(self.max_pfn), ctypes.c_uint32(target_pages),
            ctypes.byref(advised), ctypes.byref(skip_abs), ctypes.byref(skip_prot), ctypes.byref(syscalls),
        ))
        return {
            "advised_pages": int(advised.value),
            "skipped_absent": int(skip_abs.value),
            "skipped_prot": int(skip_prot.value),
            "syscalls": int(syscalls.value),
            "err": err,
        }, advised_bm


def prepare_disks(work_dir: Path, cases: list[dict]) -> list[dict]:
    disks = []
    for i, case in enumerate(cases):
        sdir = work_dir / f"slot-{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        root_qcow = sdir / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_qcow)])
        work_ext4 = sdir / "workload.ext4"
        sh(["cp", "--reflink=auto", "--sparse=always", case["golden"], str(work_ext4)], timeout=300)
        fd = os.open(str(work_ext4), os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        disks.append({"dir": sdir, "root": root_qcow, "workload": work_ext4})
    print(f"Prepared {len(disks)} disposable disk sets in {work_dir}", flush=True)
    return disks


def setup_guest(slot: dict, arm: str) -> None:
    ip = slot["ip"]
    case = slot["case"]
    art_dir = ART_BASE / ("vmm-v77-hardware-ssd-readguard" if case.get("guard") else "vmm-v77-hardware-ssd")
    trace_dir = Path(case["trace"])
    files = [
        AGENT_BIN,
        art_dir / "rg",
        art_dir / "policy_exec",
        art_dir / "replay_agentcgroup.py",
        art_dir / "tool_features.py",
        art_dir / "vmm_pytest_compat.py",
        art_dir / "demeter_balloon.ko",
        trace_dir / "tool_calls.json",
    ]
    if (trace_dir / "trace.jsonl").exists():
        files.append(trace_dir / "trace.jsonl")
    scp_to(ip, files, "/tmp/")

    pytest_compat = 1 if case.get("pytest_compat") else 0
    short_tick = 1 if arm == "baseline-short500ms" else 0
    setup_script = f"""set -euo pipefail
sudo swapoff -a
sudo insmod /tmp/demeter_balloon.ko
echo 0 | sudo tee /sys/module/page_reporting/parameters/page_reporting_order >/dev/null
echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null
sudo sysctl -w vm.overcommit_memory=1 >/dev/null
sudo mkdir -p /mnt/workload
sudo mount /dev/vdb /mnt/workload
sudo mount --bind /proc /mnt/workload/proc
sudo mount --rbind /dev /mnt/workload/dev
sudo mount --make-rslave /mnt/workload/dev
sudo mount --rbind /sys /mnt/workload/sys
sudo mount --make-rslave /mnt/workload/sys
sudo mount --bind /mnt/workload/usr /mnt/workload/usr
sudo mount -o remount,bind,ro /mnt/workload/usr
if [[ -f /mnt/workload/opt/replay-readonly-conda ]]; then
  sudo mount --bind /mnt/workload/opt/conda /mnt/workload/opt/conda
  sudo mount -o remount,bind,ro /mnt/workload/opt/conda
fi
sudo chmod 0755 /tmp/pt_v32_guest_agent
sudo install -m 0755 /tmp/rg /mnt/workload/tmp/rg
sudo install -m 0755 /tmp/policy_exec /mnt/workload/tmp/policy_exec
sudo install -m 0755 /tmp/replay_agentcgroup.py /mnt/workload/tmp/replay_agentcgroup.py
sudo install -m 0644 /tmp/tool_features.py /mnt/workload/tmp/tool_features.py
sudo install -m 0644 /tmp/tool_calls.json /mnt/workload/tmp/tool_calls.json
if [[ -f /tmp/trace.jsonl ]]; then sudo install -m 0644 /tmp/trace.jsonl /mnt/workload/tmp/trace.jsonl; fi
if [[ {pytest_compat} == 1 ]]; then
  sudo mkdir -p /mnt/workload/opt/replay-deps
  sudo install -m 0644 /tmp/vmm_pytest_compat.py /mnt/workload/opt/replay-deps/vmm_pytest_compat.py
fi
sudo mkdir -p /mnt/workload/out
sudo mkdir -p /sys/fs/cgroup/agent-workload
sudo chroot /mnt/workload /usr/bin/env PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root git config --global --add safe.directory /testbed || true
sudo chroot /mnt/workload /usr/bin/env PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root git config --global user.email test@test.com || true
sudo chroot /mnt/workload /usr/bin/env PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root git config --global user.name Test || true
sync
echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
sudo setsid -f /tmp/pt_v32_guest_agent /mnt/workload/tmp/controller.sock {AGENT_TCP_PORT} {short_tick} </dev/null >/tmp/pt_v32_agent.log 2>&1
"""
    r = ssh_cmd(ip, setup_script, timeout=90)
    if r.returncode != 0:
        raise RuntimeError(f"slot-{slot['lane']} guest setup failed: {r.stderr[-600:]}")


def run_guest_replay(slot: dict) -> dict:
    ip = slot["ip"]
    case = slot["case"]
    use_testbed = 1 if case.get("tool_environment_override") == "image-testbed" else 0
    has_trace = (Path(case["trace"]) / "trace.jsonl").exists()
    trace_arg = "--trace /tmp/trace.jsonl" if has_trace else ""
    replay_script = f"""set -uo pipefail
tool_path=/usr/local/bin:/opt/conda/bin:/usr/local/go/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin
driver_python=/opt/conda/bin/python
workdir_args=()
oci_env=()
if [[ -d /mnt/workload/ptbench-runtime ]]; then
  driver_python=/ptbench-runtime/bin/python
  workdir_args=(--workdir /)
  mapfile -d '' -t oci_env < <(python3 -c 'import json,sys; sys.stdout.buffer.write(b"".join(s.encode()+b"\\0" for s in json.load(open("/mnt/workload/ptbench-runtime/env.json"))))')
  for kv in "${{oci_env[@]}}"; do [[ "$kv" != PATH=* ]] || tool_path=${{kv#PATH=}}; done
fi
if [[ {use_testbed} == 1 && -x /mnt/workload/opt/conda/envs/testbed/bin/python ]]; then
  tool_path=/opt/conda/envs/testbed/bin:$tool_path
fi
echo $$ | sudo tee /sys/fs/cgroup/agent-workload/cgroup.procs >/dev/null
sudo chroot /mnt/workload /usr/bin/env ${{oci_env[@]+"${{oci_env[@]}}"}} \
  PATH="$tool_path" REPLAY_SEARCH_BACKEND=ripgrep HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8 PHASE_ACK_TIMEOUT_S=5 \
  "$driver_python" /tmp/replay_agentcgroup.py /tmp/tool_calls.json \
  ${{workdir_args[@]+"${{workdir_args[@]}}"}} --output /out/result.json \
  --cgroup /sys/fs/cgroup/agent-workload --join-cgroup \
  --phase-socket /tmp/controller.sock --phase-slow-node 0 \
  --timing gaps --speed 1 --disable-command-timeouts \
  --e2e-origin trajectory-loaded {trace_arg}
rc=$?
echo "REPLAY_EXIT=$rc"
exit $rc
"""
    log_path = slot["dir"] / "replay.log"
    t0 = time.monotonic()
    with log_path.open("w") as lf:
        p = subprocess.run([
            "ssh", "-i", str(SSH_KEY),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=30",
            "-o", "BatchMode=yes",
            f"clear@{ip}", replay_script,
        ], stdout=lf, stderr=subprocess.STDOUT, timeout=2400)
    wall = round(time.monotonic() - t0, 3)

    # Snapshot exact end-of-trajectory Host counters & VMM CPU before poweroff
    slot["paging_at_done"] = read_cg_summary(slot["cg"])["stat"]
    slot["vmm_cpu_end"] = proc_cpu_ticks(slot["proc"].pid)

    r_res = ssh_cmd(ip, "sudo cat /mnt/workload/out/result.json", timeout=60)
    r_diag = ssh_cmd(
        ip,
        "python3 -c 'import json, os; from pathlib import Path; "
        "vs={l.split()[0]:int(l.split()[1]) for l in Path(\"/proc/vmstat\").read_text().splitlines() if len(l.split())==2}; "
        "mi={l.split()[0].rstrip(\":\"):int(l.split()[1]) for l in Path(\"/proc/meminfo\").read_text().splitlines() if len(l.split())>=2}; "
        "ev={l.split()[0]:int(l.split()[1]) for l in Path(\"/sys/fs/cgroup/agent-workload/memory.events\").read_text().splitlines() if len(l.split())==2}; "
        "ag_cpu=0.0; "
        "import subprocess; pids=subprocess.run([\"pidof\",\"pt_v32_guest_agent\"],capture_output=True,text=True).stdout.split(); "
        "clk=os.sysconf(\"SC_CLK_TCK\"); "
        "ag_cpu=round(sum((lambda r: int(r[11])+int(r[12]))(Path(f\"/proc/{p}/stat\").read_text().rsplit(\")\",1)[1].split()) for p in pids)/clk, 3) if pids else 0.0; "
        "print(json.dumps({\"guest_oom_kill\":vs.get(\"oom_kill\",0),\"cg_oom\":ev.get(\"oom\",0),\"cg_oom_kill\":ev.get(\"oom_kill\",0),"
        "\"mem_total_mib\":round(mi[\"MemTotal\"]/1024,2),\"mem_avail_mib\":round(mi[\"MemAvailable\"]/1024,2),"
        "\"swap_total_mib\":round(mi.get(\"SwapTotal\",0)/1024,2),\"guest_agent_cpu_s\":ag_cpu}))'",
        timeout=30,
    )
    guest_diag = json.loads(r_diag.stdout.strip()) if r_diag.returncode == 0 else {"error": r_diag.stderr}
    result_data = json.loads(r_res.stdout) if r_res.returncode == 0 and r_res.stdout.strip() else None
    if result_data is not None:
        (slot["dir"] / "result.json").write_text(r_res.stdout)

    slot["replay_finishing"] = True
    ssh_cmd(ip, "sudo poweroff", timeout=15)
    return {
        "returncode": p.returncode,
        "wall_s": wall,
        "guest_diag": guest_diag,
        "result": result_data,
    }


def evict_slot_pass(slot: dict, arm: str, need_mib: float, parent_ratio: float, record_eval: bool) -> dict:
    """Execute one WAIT eviction pass for a slot according to `arm`, returning hardware-diffed evicted PFNs."""
    t0 = time.monotonic()
    pm: HostVMHelper = slot["pm"]
    agent: GuestAgentClient = slot["agent"]
    cg: Path = slot["cg"]
    need_pages = max(1, int(need_mib * 256))
    need_bytes = need_pages * PAGE
    evict_cid = slot["cur_call_id"]

    before_pres, _ = pm.snapshot_present()
    meta: dict = {"method": arm, "need_pages": need_pages, "exhausted": False}
    mask_bm: ctypes.Array | None = None

    if arm == "v31-blind-mglru":
        # memory.reclaim targets memory.current (uncompressed + zswap); scale by ~0.78 so zstd ~4.5x
        # compression does not overshoot wait_target_mib down to 15 MiB (fair Iso-DRAM vs MADV_PAGEOUT).
        reclaim_bytes = max(4 * MIB, int(need_bytes * 0.78))
        try:
            (cg / "memory.reclaim").write_text(str(reclaim_bytes))
        except OSError:
            pass
    else:
        scan_mode = {
            "baseline-short500ms": "short500",
            "baseline-chrono-lru": "chrono",
            "v32-semantic": "v32",
            "v32-guest-only": "v32",
        }[arm]
        use_prot = (arm == "v32-semantic")
        res = agent.scan(scan_mode, 524288)
        if res is not None:
            hmeta, raw = res
            meta.update(hmeta)
            po, advised_bm = pm.filter_and_pageout(raw, hmeta["n_ranges"], before_pres, use_prot, need_pages)
            meta.update(po)
            mask_bm = advised_bm
            if po["advised_pages"] < 512:
                meta["exhausted"] = True
            # Emergency pool safety fallback ONLY under high global pool occupancy
            if parent_ratio > 0.85 and po["advised_pages"] < need_pages // 2:
                rem_bytes = max(0, (need_pages - po["advised_pages"]) * PAGE)
                if rem_bytes >= 16 * MIB:
                    try:
                        (cg / "memory.reclaim").write_text(str(rem_bytes))
                        meta["fallback_reclaim_mib"] = round(rem_bytes / MIB, 1)
                        mask_bm = None
                    except OSError:
                        pass
        else:
            meta["scan_failed"] = True

    after_pres, _ = pm.snapshot_present()
    ev_pfns, n_ev = pm.diff_evicted(before_pres, after_pres, mask_bm)
    meta["hw_evicted_pages"] = n_ev
    meta["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
    meta["evict_cid"] = evict_cid
    if record_eval and n_ev > 0:
        batch = {
            "evict_call": evict_cid,
            "t_evict": time.monotonic(),
            "pfns": ev_pfns,
            "n_evicted": n_ev,
            "seen_next3": (ctypes.c_uint8 * n_ev)(),
            "checked_500ms": False,
            "checked_next1": False,
            "checked_next3": False,
        }
        with slot["eval_lock"]:
            slot["pending_batches"].append(batch)
    return meta


def evaluate_slot_on_end(slot: dict, cid: int, update_protect: bool) -> None:
    """After EV END <cid>, snapshot Host pagemap once and update FCR_next1, FCR_next3 & Host refault_protected."""
    if update_protect:
        slot["pm"].maybe_rotate_protect(cid)
    with slot["eval_lock"]:
        batches = list(slot["pending_batches"])
    if not batches:
        return
    now_pres, _ = slot["pm"].snapshot_present()
    still_pending = []
    for b in batches:
        age = cid - b["evict_call"]
        if age <= 0:
            still_pending.append(b)
            continue
        # Promote to Host protect_bm ONLY on immediate next-1-tool refault (provably cross-call hot)
        do_prot = update_protect and (age == 1)
        cum_ref = slot["pm"].check_refaults(b["pfns"], b["n_evicted"], now_pres, b["seen_next3"], do_prot)
        if not b["checked_next1"] and age >= 1:
            b["checked_next1"] = True
            slot["fcr_next1_evicted"] += b["n_evicted"]
            slot["fcr_next1_refaulted"] += cum_ref
        if age >= 3:
            b["checked_next3"] = True
            slot["fcr_next3_evicted"] += b["n_evicted"]
            slot["fcr_next3_refaulted"] += cum_ref
        else:
            still_pending.append(b)
    with slot["eval_lock"]:
        cur_ids = {id(x) for x in batches}
        newer = [x for x in slot["pending_batches"] if id(x) not in cur_ids]
        slot["pending_batches"] = still_pending + newer


def check_500ms_batches(slot: dict, now: float) -> None:
    with slot["eval_lock"]:
        due = [b for b in slot["pending_batches"] if not b["checked_500ms"] and (now - b["t_evict"]) >= 0.50]
    if not due:
        return
    now_pres, _ = slot["pm"].snapshot_present(max_age_s=0.10)
    for b in due:
        ref_500 = slot["pm"].check_refaults(b["pfns"], b["n_evicted"], now_pres, None, False)
        b["checked_500ms"] = True
        slot["fcr_500ms_evicted"] += b["n_evicted"]
        slot["fcr_500ms_refaulted"] += ref_500


def paging_delta(end_stat: dict, start_stat: dict) -> dict[str, int]:
    keys = ("zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")
    return {k: max(0, end_stat.get(k, 0) - start_stat.get(k, 0)) for k in keys}


def run_experiment(args: argparse.Namespace) -> dict:
    cases = load_suite(args.suite)
    n = len(cases)
    is_ample = (args.arm == "ample")
    pool_mib = 28672 if is_ample else args.pool_mib
    high_mib = 28672 if is_ample else args.high_mib
    zswap_max_mib = 0 if is_ample else args.zswap_max_mib

    tag = args.tag or f"{args.suite}-{args.arm}-p{pool_mib}m-z{zswap_max_mib}m-w{args.wait_target_mib}m"
    work_dir = WORK_BASE / tag
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    disks = prepare_disks(work_dir, cases)

    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    zswap_actual = configure_zswap(zswap_max_mib > 0, max_pct=20)
    print(f"=== Starting {tag} (arm={args.arm}, n={n}, pool={pool_mib}M, high={high_mib}M, zswap={zswap_max_mib}M, wait_target={args.wait_target_mib}M) ===", flush=True)

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v32-{tag}"
    cleanup_cgroup(cg_root)
    cg_root.mkdir()
    control_cg = cg_root / "control"

    slots: list[dict] = []
    reclaim_pool = ThreadPoolExecutor(max_workers=max(2, n))
    replay_pool = ThreadPoolExecutor(max_workers=n)
    reclaim_inflight: dict[int, Future] = {}
    t_series: list[dict] = []

    try:
        pool_bytes = pool_mib * MIB
        high_bytes = high_mib * MIB
        zswap_bytes = zswap_max_mib * MIB
        max_vm_cpu = VM_CPU_BASE + 2 * n - 1
        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text(f"{CONTROL_CPUS},{VM_CPU_BASE}-{max_vm_cpu}")
        (cg_root / "memory.max").write_text(str(pool_bytes))
        (cg_root / "memory.high").write_text(str(high_bytes))
        (cg_root / "memory.swap.max").write_text("max")
        (cg_root / "memory.zswap.max").write_text(str(zswap_bytes))
        (cg_root / "memory.oom.group").write_text("1")
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

        control_cg.mkdir()
        (control_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (control_cg / "cpuset.cpus").write_text(CONTROL_CPUS)
        (control_cg / "memory.swap.max").write_text("max")
        (control_cg / "cgroup.procs").write_text(str(os.getpid()))
        os.sched_setaffinity(0, set(range(32, 36)))

        t_boot_start = time.monotonic()
        for i, case in enumerate(cases):
            net_lane = NET_LANE_BASE + i
            subnet = 92 + net_lane
            host_ip = f"192.168.{subnet}.1"
            guest_ip = f"192.168.{subnet}.100"
            tap = f"demeter{net_lane}"
            mac = f"2e:89:a8:e4:93:{net_lane:02x}"
            cpu_lo = VM_CPU_BASE + 2 * i
            cpu_hi = cpu_lo + 1

            sh(["ip", "link", "set", tap, "down"], check=False)
            sh(["ip", "tuntap", "del", "dev", tap, "mode", "tap"], check=False)
            sh(["ip", "tuntap", "add", "dev", tap, "mode", "tap"])
            sh(["ip", "addr", "add", f"{host_ip}/24", "dev", tap])
            sh(["ip", "link", "set", tap, "up"])

            sdir = disks[i]["dir"]
            dns_pid = sdir / "dnsmasq.pid"
            sh([
                "dnsmasq", "--port=0", f"--interface={tap}", "--except-interface=lo",
                "--bind-interfaces", f"--dhcp-range={guest_ip},{guest_ip},12h",
                f"--dhcp-host={mac},{guest_ip}",
                f"--pid-file={dns_pid}", f"--log-facility={sdir / 'dnsmasq.log'}",
            ])

            vm_cg = cg_root / f"slot-{i}"
            vm_cg.mkdir()
            (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
            (vm_cg / "cpuset.cpus").write_text(f"{cpu_lo}-{cpu_hi}")
            (vm_cg / "memory.max").write_text("max")
            (vm_cg / "memory.swap.max").write_text("max")
            (vm_cg / "memory.zswap.max").write_text("max")
            (vm_cg / "memory.low").write_text("0")

            zone_bytes = (args.guest_ram_mib // 2) * MIB
            api_sock = sdir / "ch.sock"
            vm_log_path = sdir / "vm.log"
            vm_log = vm_log_path.open("w")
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
                "--kernel", str(KERNEL),
                "--cmdline", CMDLINE,
                "--disk", f"path={disks[i]['root']}", f"path={disks[i]['workload']},direct=on",
                "--net", f"tap={tap},mac={mac}",
                "--console", "off", "--serial", "tty",
                "--api-socket", f"path={api_sock}",
            ]

            def enter_vm(target_cg=vm_cg):
                (target_cg / "cgroup.procs").write_text(str(os.getpid()))

            env = os.environ.copy()
            env["DEMETER_REPORTING_RECEIPTS"] = "1"
            proc = subprocess.Popen(ch_cmd, stdout=vm_log, stderr=subprocess.STDOUT, preexec_fn=enter_vm, env=env)

            slot = {
                "lane": i,
                "case": case,
                "dir": sdir,
                "tap": tap,
                "ip": guest_ip,
                "dns_pid": dns_pid,
                "cg": vm_cg,
                "proc": proc,
                "vm_log": vm_log,
                "vm_log_path": vm_log_path,
                "ready": False,
                "released": False,
                "replay_finishing": False,
                "done": False,
                "retired": False,
                "state": "BOOT",
                "cur_call_id": 0,
                "wait_since": time.monotonic(),
                "last_evict_t": 0.0,
                "wait_exhausted_cid": -1,
                "wait_passes_cid": -1,
                "wait_passes_cnt": 0,
                "faults_last_wait": 0,
                "agent": GuestAgentClient(guest_ip, AGENT_TCP_PORT),
                "pm": None,
                "eval_lock": threading.Lock(),
                "pending_batches": [],
                "fcr_500ms_evicted": 0,
                "fcr_500ms_refaulted": 0,
                "fcr_next1_evicted": 0,
                "fcr_next1_refaulted": 0,
                "fcr_next3_evicted": 0,
                "fcr_next3_refaulted": 0,
                "active_wfb": None,
                "wfb_list": [],
                "evict_passes": 0,
                "scan_us_list": [],
                "t_stats_last": {},
                "dram_gib_s": 0.0,
                "non_zswap_gib_s": 0.0,
                "shmem_gib_s": 0.0,
                "file_gib_s": 0.0,
                "zswap_gib_s": 0.0,
                "swap_gib_s": 0.0,
                "min_wait_cur_mib": None,
                "min_wait_non_zswap_mib": None,
                "wait_non_zswap_samples": [],
                "numa_n2_peak_mib": 0.0,
                "paging_at_release": None,
                "paging_at_done": None,
                "vmm_cpu_start": None,
                "vmm_cpu_end": None,
                "future": None,
                "outcome": None,
            }
            slots.append(slot)
            short_name = case["name"].split("-")[-2] if "-" in case["name"] else case["name"]
            print(f"  [boot] slot-{i} ({short_name}) pid={proc.pid} cpus={cpu_lo}-{cpu_hi}", flush=True)

            for _ in range(45):
                if proc.poll() is not None:
                    raise RuntimeError(f"slot-{i} VMM exited during boot rc={proc.returncode}")
                if ssh_cmd(guest_ip, "uname -r", timeout=8).returncode == 0:
                    break
                time.sleep(1.0)
            else:
                raise RuntimeError(f"slot-{i} SSH boot timeout")

            setup_guest(slot, args.arm)
            zones, max_pfn = discover_gpa_hva_zones(proc.pid, vm_log_path)
            slot["pm"] = HostVMHelper(proc.pid, zones, max_pfn)
            slot["agent"].connect(timeout_s=20.0)
            slot["ready"] = True
            slot["state"] = "WAIT"
            slot["wait_since"] = time.monotonic()

            # Pre-release boot trim (uses each arm's own mechanism; skipped for ample)
            if not is_ample:
                cs0 = read_cg_summary(vm_cg)
                shmem0 = cs0["stat"]["shmem"] / MIB
                if shmem0 > args.wait_target_mib:
                    evict_slot_pass(slot, args.arm, shmem0 - args.wait_target_mib, 0.0, record_eval=False)

            cg_now = read_cg_summary(vm_cg)
            p_now = read_cg_summary(cg_root)
            print(
                f"  [ready] slot-{i}: zones={len(zones)} vm_cur={cg_now['current_bytes']/MIB:.1f} MiB "
                f"(non_zsw={(cg_now['current_bytes']-cg_now['zswap_current_bytes'])/MIB:.1f}, "
                f"zswap={cg_now['zswap_current_bytes']/MIB:.1f}, swap={cg_now['swap_current_bytes']/MIB:.1f}) | "
                f"parent={p_now['current_bytes']/MIB:.1f} MiB",
                flush=True,
            )

        boot_elapsed = round(time.monotonic() - t_boot_start, 2)
        print(f"All {n}/{n} VMs ready in {boot_elapsed}s! Starting staggered release...", flush=True)

        t_batch_start = time.monotonic()
        ctrl_cpu_start = read_cg_summary(control_cg)["cpu_usage_usec"]
        parent_paging_start = read_cg_summary(cg_root)["stat"]
        parent_dram_gib_s = 0.0
        parent_non_zswap_gib_s = 0.0
        prev_loop_t = t_batch_start
        next_release_idx = 0
        last_log_t = 0.0
        max_inflight = 0

        while not all(s["retired"] for s in slots):
            now = time.monotonic()
            dt = max(0.0, now - prev_loop_t)
            prev_loop_t = now
            elapsed = now - t_batch_start

            # 1. Staggered release
            if next_release_idx < n and elapsed >= next_release_idx * args.release_interval_s:
                s = slots[next_release_idx]
                s["released"] = True
                s["release_offset_s"] = round(elapsed, 3)
                s["state"] = "ACTIVE"
                s["paging_at_release"] = read_cg_summary(s["cg"])["stat"]
                s["vmm_cpu_start"] = proc_cpu_ticks(s["proc"].pid)
                (s["cg"] / "memory.zswap.max").write_text("max")
                s["future"] = replay_pool.submit(run_guest_replay, s)
                print(f"  [release] t={elapsed:6.1f}s slot-{s['lane']} started", flush=True)
                next_release_idx += 1

            # 2. Check completions & retirements
            for s in slots:
                if s["future"] is not None and not s["done"] and s["future"].done():
                    s["done"] = True
                    s["done_offset_s"] = round(elapsed, 3)
                    s["outcome"] = s["future"].result()
                    fut_ev = reclaim_inflight.pop(s["lane"], None)
                    if fut_ev is not None:
                        try:
                            fut_ev.result(timeout=5.0)
                        except Exception:
                            pass
                    s["agent"].close()
                    if s["pm"] is not None:
                        s["pm"].close()
                    e2e = (s["outcome"]["result"] or {}).get("e2e_s")
                    rc = s["outcome"]["returncode"]
                    g_oom = (s["outcome"].get("guest_diag") or {}).get("guest_oom_kill", -1)
                    perr = len(((s["outcome"].get("result") or {}).get("phase_runtime_errors") or []))
                    print(f"  [done]    t={elapsed:6.1f}s slot-{s['lane']} rc={rc} e2e={e2e}s guest_oom={g_oom} phase_err={perr}", flush=True)
                if s["done"] and not s["retired"]:
                    if s["proc"].poll() is None:
                        if elapsed - s["done_offset_s"] > 12:
                            s["proc"].terminate()
                    else:
                        s["retired"] = True
                        s["state"] = "RETIRED"
                        try:
                            (s["cg"] / "memory.low").write_text("0")
                        except OSError:
                            pass

            active_running = [s for s in slots if s["released"] and not s["done"]]
            max_inflight = max(max_inflight, len(active_running))

            # 3. Drain exact Agent START/END boundary events & process WFB / FCR_next1 / FCR_next3 / FCR_500ms
            for s in slots:
                if s["retired"] or s["done"] or s["replay_finishing"]:
                    continue
                evs = s["agent"].drain_events()
                cs_tmp = None
                for ev_type, cid, ev_t in evs:
                    if cs_tmp is None:
                        cs_tmp = read_cg_summary(s["cg"])
                    faults_now = cs_tmp["stat"]["zswpin"] + cs_tmp["stat"]["pswpin"]
                    if ev_type == "START":
                        s["cur_call_id"] = cid
                        s["state"] = "ACTIVE"
                        s["wait_exhausted_cid"] = -1
                        if cid >= 2:
                            s["active_wfb"] = {"cid": cid, "t0": ev_t, "faults0": s["faults_last_wait"], "done": False}
                    elif ev_type == "END":
                        s["cur_call_id"] = cid
                        s["state"] = "WAIT"
                        s["wait_since"] = ev_t
                        if s["active_wfb"] is not None and not s["active_wfb"]["done"]:
                            s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                            s["active_wfb"]["done"] = True
                        s["faults_last_wait"] = faults_now
                        if not is_ample:
                            # Evaluate hardware refaults across previous WAIT eviction batches
                            evaluate_slot_on_end(s, cid, update_protect=(args.arm == "v32-semantic"))

                # Close 1.0s WFB window if tool is still running past 1s
                if s["active_wfb"] is not None and not s["active_wfb"]["done"] and (now - s["active_wfb"]["t0"]) >= 1.0:
                    if cs_tmp is None:
                        cs_tmp = read_cg_summary(s["cg"])
                    faults_now = cs_tmp["stat"]["zswpin"] + cs_tmp["stat"]["pswpin"]
                    s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                    s["active_wfb"]["done"] = True

                # Check traditional 500ms window on pending batches
                if not is_ample and s["pending_batches"]:
                    check_500ms_batches(s, now)

            # 4. Parent accounting + per-slot integrals + WAIT eviction dispatch
            parent_stat = read_cg_summary(cg_root)
            parent_dram_gib_s += (parent_stat["current_bytes"] / GIB) * dt
            parent_non_zswap_gib_s += (max(0, parent_stat["current_bytes"] - parent_stat["zswap_current_bytes"]) / GIB) * dt
            parent_ratio = parent_stat["current_bytes"] / pool_bytes

            active_slots = [s for s in slots if not s["retired"] and not s["done"] and s["state"] == "ACTIVE"]
            active_low = 0 if is_ample else min(2048 * MIB, int(0.70 * pool_bytes / max(1, len(active_slots))))

            slot_snaps = {}
            for s in slots:
                if s["retired"] or s["done"]:
                    continue
                cs = read_cg_summary(s["cg"])
                cur_mib = cs["current_bytes"] / MIB
                zsw_mib = cs["zswap_current_bytes"] / MIB
                non_zsw_mib = max(0.0, (cs["current_bytes"] - cs["zswap_current_bytes"]) / MIB)
                shmem_mib = cs["stat"]["shmem"] / MIB
                file_mib = cs["stat"]["file"] / MIB
                sw_mib = cs["swap_current_bytes"] / MIB

                if s["released"]:
                    s["dram_gib_s"] += (cs["current_bytes"] / GIB) * dt
                    s["non_zswap_gib_s"] += (non_zsw_mib / 1024.0) * dt
                    s["shmem_gib_s"] += (shmem_mib / 1024.0) * dt
                    s["file_gib_s"] += (file_mib / 1024.0) * dt
                    s["zswap_gib_s"] += (zsw_mib / 1024.0) * dt
                    s["swap_gib_s"] += (sw_mib / 1024.0) * dt

                slot_snaps[f"slot-{s['lane']}"] = {
                    "state": s["state"],
                    "cid": s["cur_call_id"],
                    "cur_mib": round(cur_mib, 1),
                    "non_zsw_mib": round(non_zsw_mib, 1),
                    "shmem_mib": round(shmem_mib, 1),
                    "file_mib": round(file_mib, 1),
                    "zswap_mib": round(zsw_mib, 1),
                    "swap_mib": round(sw_mib, 1),
                }

                if is_ample:
                    continue

                if s["state"] == "ACTIVE":
                    (s["cg"] / "memory.low").write_text(str(active_low))
                    (s["cg"] / "memory.zswap.max").write_text("max")
                elif s["state"] == "WAIT":
                    s["faults_last_wait"] = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]
                    (s["cg"] / "memory.low").write_text("0")
                    if s["released"]:
                        if s["min_wait_cur_mib"] is None or cur_mib < s["min_wait_cur_mib"]:
                            s["min_wait_cur_mib"] = round(cur_mib, 2)
                        if s["min_wait_non_zswap_mib"] is None or non_zsw_mib < s["min_wait_non_zswap_mib"]:
                            s["min_wait_non_zswap_mib"] = round(non_zsw_mib, 2)

                    # Under high parent DRAM pressure + sustained wait, allow zswap writeback to SSD
                    if parent_ratio > 0.82 and (now - s["wait_since"]) >= 5.0:
                        (s["cg"] / "memory.zswap.max").write_text("0")
                    else:
                        (s["cg"] / "memory.zswap.max").write_text("max")

                    # Check completion of any previous eviction future
                    fut = reclaim_inflight.get(s["lane"])
                    if fut is not None and fut.done():
                        try:
                            em = fut.result()
                            s["evict_passes"] += 1
                            if "scan_us" in em:
                                s["scan_us_list"].append(em["scan_us"])
                            if "t3_prot" in em:
                                s["t_stats_last"] = {k: em.get(k) for k in ("t0", "t1", "t2", "t3_prot", "advised_pages", "skipped_absent", "skipped_prot", "hw_evicted_pages")}
                            if em.get("exhausted"):
                                s["wait_exhausted_cid"] = em.get("evict_cid", s["cur_call_id"])
                        except Exception as exc:
                            print(f"  [warn] slot-{s['lane']} evict error: {exc}", flush=True)
                        reclaim_inflight.pop(s["lane"], None)
                        fut = None

                    wait_age = now - s["wait_since"]
                    since_evict = now - s["last_evict_t"]
                    if s["wait_passes_cid"] != s["cur_call_id"]:
                        s["wait_passes_cid"] = s["cur_call_id"]
                        s["wait_passes_cnt"] = 0
                    exhausted = (s["wait_exhausted_cid"] == s["cur_call_id"] and parent_ratio <= 0.85)
                    # At most 1 eviction pass per WAIT (or 2nd pass only to drain a >192 MiB spike)
                    allow_pass = (s["wait_passes_cnt"] == 0) or (s["wait_passes_cnt"] == 1 and shmem_mib > args.wait_target_mib + 192.0)
                    if (
                        s["released"]
                        and not s["replay_finishing"]
                        and wait_age >= 0.80
                        and since_evict >= 1.50
                        and allow_pass
                        and not exhausted
                        and shmem_mib > args.wait_target_mib + 16.0
                        and fut is None
                    ):
                        need_mib = min(2048.0, shmem_mib - args.wait_target_mib)
                        s["last_evict_t"] = now
                        s["wait_passes_cnt"] += 1
                        reclaim_inflight[s["lane"]] = reclaim_pool.submit(
                            evict_slot_pass, s, args.arm, need_mib, parent_ratio, True
                        )

            # 5. Periodic telemetry & NUMA N2=0 assertion
            if now - last_log_t >= 2.0:
                for s in slots:
                    if not s["retired"] and not s["done"] and s["proc"].poll() is None:
                        nm = vmm_numa_mib(s["proc"].pid)
                        s["numa_n2_peak_mib"] = max(s["numa_n2_peak_mib"], nm.get("N2", 0.0))
                        if s["released"] and s["state"] == "WAIT":
                            cs_s = slot_snaps.get(f"slot-{s['lane']}")
                            if cs_s is not None:
                                s["wait_non_zswap_samples"].append(cs_s["non_zsw_mib"])
                t_series.append({
                    "t_s": round(elapsed, 2),
                    "parent_cur_mib": round(parent_stat["current_bytes"] / MIB, 1),
                    "parent_zswap_mib": round(parent_stat["zswap_current_bytes"] / MIB, 1),
                    "parent_swap_mib": round(parent_stat["swap_current_bytes"] / MIB, 1),
                    "n_active": len(active_slots),
                    "slots": slot_snaps,
                })
                if int(elapsed) % 30 < 2:
                    st = parent_stat["stat"]
                    print(
                        f"  [t={elapsed:5.0f}s] parent={parent_stat['current_bytes']/MIB:6.1f}/{pool_mib}M "
                        f"(zsw={parent_stat['zswap_current_bytes']/MIB:5.1f}M, sw={parent_stat['swap_current_bytes']/MIB:5.1f}M, "
                        f"zout={st['zswpout']}, zin={st['zswpin']}, wb={st['zswpwb']}, pin={st['pswpin']}, "
                        f"hi={parent_stat['events'].get('high',0)}, oom={parent_stat['events'].get('oom',0)}) | "
                        f"act={len(active_slots)}/{len(active_running)}",
                        flush=True,
                    )
                last_log_t = now

            time.sleep(0.10)

        batch_s = round(time.monotonic() - t_batch_start, 3)
        final_parent = read_cg_summary(cg_root)
        ctrl_final = read_cg_summary(control_cg)
        ctrl_cpu_s = round(max(0, ctrl_final["cpu_usage_usec"] - ctrl_cpu_start) / 1e6, 3)
        parent_traj_paging = paging_delta(final_parent["stat"], parent_paging_start)

        slot_scores = []
        tot_zout = tot_zin = tot_zwb = tot_pout = tot_pin = 0
        tot_f500_ev = tot_f500_ref = 0
        tot_f1_ev = tot_f1_ref = 0
        tot_f3_ev = tot_f3_ref = 0
        all_wfb: list[int] = []
        tot_dram_gib_s = 0.0
        tot_non_zsw_gib_s = 0.0
        tot_vmm_cpu_s = 0.0
        tot_gagent_cpu_s = 0.0

        for s in slots:
            out = s["outcome"] or {}
            res = out.get("result") or {}
            steps = res.get("steps") or []
            times = [st["elapsed_s"] for st in steps if not st.get("skipped")]
            p99 = statistics.quantiles(times, n=100, method="inclusive")[98] if len(times) >= 2 else (times[0] if times else None)
            p50 = statistics.median(times) if times else None
            slot_cg_final = read_cg_summary(s["cg"])
            traj_pg = paging_delta(s["paging_at_done"] or slot_cg_final["stat"], s["paging_at_release"] or {})

            pouts = traj_pg["zswpout"] + traj_pg["pswpout"]
            pins = traj_pg["zswpin"] + traj_pg["pswpin"]
            rwr = round(pins / pouts, 4) if pouts > 0 else 0.0

            vmm_cpu_s = None
            if s["vmm_cpu_start"] is not None and s["vmm_cpu_end"] is not None:
                vmm_cpu_s = round(max(0, s["vmm_cpu_end"] - s["vmm_cpu_start"]) / CLK_TCK, 3)
                tot_vmm_cpu_s += vmm_cpu_s
            gdiag = out.get("guest_diag") or {}
            gagent_cpu_s = float(gdiag.get("guest_agent_cpu_s") or 0.0)
            tot_gagent_cpu_s += gagent_cpu_s

            wfb = s["wfb_list"]
            wfb_mean = round(statistics.mean(wfb), 1) if wfb else 0.0
            wfb_p99 = round(statistics.quantiles(wfb, n=100, method="inclusive")[98], 1) if len(wfb) >= 2 else (float(wfb[0]) if wfb else 0.0)

            tot_zout += traj_pg["zswpout"]
            tot_zin += traj_pg["zswpin"]
            tot_zwb += traj_pg["zswpwb"]
            tot_pout += traj_pg["pswpout"]
            tot_pin += traj_pg["pswpin"]
            tot_f500_ev += s["fcr_500ms_evicted"]
            tot_f500_ref += s["fcr_500ms_refaulted"]
            tot_f1_ev += s["fcr_next1_evicted"]
            tot_f1_ref += s["fcr_next1_refaulted"]
            tot_f3_ev += s["fcr_next3_evicted"]
            tot_f3_ref += s["fcr_next3_refaulted"]
            all_wfb.extend(wfb)
            tot_dram_gib_s += s["dram_gib_s"]
            tot_non_zsw_gib_s += s["non_zswap_gib_s"]

            slot_scores.append({
                "lane": s["lane"],
                "case": s["case"]["name"],
                "returncode": out.get("returncode"),
                "executed_calls": res.get("executed_calls"),
                "phase_runtime_errors": len(res.get("phase_runtime_errors") or []),
                "e2e_s": res.get("e2e_s"),
                "execution_s": round(sum(times), 3) if times else None,
                "tool_p50_s": round(p50, 4) if p50 is not None else None,
                "tool_p99_s": round(p99, 4) if p99 is not None else None,
                "guest_oom_kill": gdiag.get("guest_oom_kill"),
                "dram_gib_s": round(s["dram_gib_s"], 2),
                "non_zswap_gib_s": round(s["non_zswap_gib_s"], 2),
                "shmem_gib_s": round(s["shmem_gib_s"], 2),
                "file_gib_s": round(s["file_gib_s"], 2),
                "zswap_gib_s": round(s["zswap_gib_s"], 2),
                "swap_gib_s": round(s["swap_gib_s"], 2),
                "min_wait_cur_mib": s["min_wait_cur_mib"],
                "min_wait_non_zswap_mib": s["min_wait_non_zswap_mib"],
                "mean_wait_non_zswap_mib": round(statistics.mean(s["wait_non_zswap_samples"]), 1) if s["wait_non_zswap_samples"] else None,
                "host_vm_peak_mib": round(slot_cg_final["peak_bytes"] / MIB, 2),
                "host_vm_swap_peak_mib": round(slot_cg_final["swap_peak_bytes"] / MIB, 2),
                "numa_n2_cxl_peak_mib": s["numa_n2_peak_mib"],
                "traj_paging": traj_pg,
                "rwr": rwr,
                "fcr_500ms": round(s["fcr_500ms_refaulted"] / s["fcr_500ms_evicted"], 4) if s["fcr_500ms_evicted"] > 0 else None,
                "fcr_next1": round(s["fcr_next1_refaulted"] / s["fcr_next1_evicted"], 4) if s["fcr_next1_evicted"] > 0 else None,
                "fcr_next3": round(s["fcr_next3_refaulted"] / s["fcr_next3_evicted"], 4) if s["fcr_next3_evicted"] > 0 else None,
                "fcr_next1_evicted_pages": s["fcr_next1_evicted"],
                "fcr_next1_refaulted_pages": s["fcr_next1_refaulted"],
                "wfb_calls": len(wfb),
                "wfb_mean_pages": wfb_mean,
                "wfb_p99_pages": wfb_p99,
                "evict_passes": s["evict_passes"],
                "mean_scan_ms": round(statistics.mean(s["scan_us_list"]) / 1000.0, 2) if s["scan_us_list"] else None,
                "host_refault_prot_pages": s["pm"].protect_count if s["pm"] else 0,
                "last_tier_stats": s["t_stats_last"],
                "vmm_cpu_s": vmm_cpu_s,
                "guest_agent_cpu_s": gagent_cpu_s,
            })

        e2es = [r["e2e_s"] for r in slot_scores if r["e2e_s"] is not None]
        p99s = [r["tool_p99_s"] for r in slot_scores if r["tool_p99_s"] is not None]
        tot_pouts = tot_zout + tot_pout
        tot_pins = tot_zin + tot_pin
        overall_rwr = round(tot_pins / tot_pouts, 4) if tot_pouts > 0 else 0.0

        summary = {
            "tag": tag,
            "suite": args.suite,
            "arm": args.arm,
            "n_vms": n,
            "guest_ram_mib": args.guest_ram_mib,
            "pool_mib": pool_mib,
            "high_mib": high_mib,
            "zswap_max_mib": zswap_max_mib,
            "wait_target_mib": args.wait_target_mib,
            "zswap_actual": zswap_actual,
            "boot_all_ready_s": boot_elapsed,
            "batch_s": batch_s,
            "max_inflight_observed": max_inflight,
            "completed_ok": sum(1 for r in slot_scores if r["returncode"] == 0 and r["e2e_s"] is not None),
            "mean_e2e_s": round(statistics.mean(e2es), 3) if e2es else None,
            "mean_tool_p99_s": round(statistics.mean(p99s), 3) if p99s else None,
            "host_oom_events": final_parent["events"].get("oom", 0),
            "host_oom_kill": final_parent["events"].get("oom_kill", 0),
            "host_high_events": final_parent["events"].get("high", 0),
            "guest_oom_total": sum((r["guest_oom_kill"] or 0) for r in slot_scores),
            "max_cxl_n2_mib": max((r["numa_n2_cxl_peak_mib"] for r in slot_scores), default=0.0),
            "parent_peak_mib": round(final_parent["peak_bytes"] / MIB, 2),
            "parent_swap_peak_mib": round(final_parent["swap_peak_bytes"] / MIB, 2),
            "control_peak_mib": round(ctrl_final["peak_bytes"] / MIB, 2),
            "alts": {
                "traj_zswpout": tot_zout,
                "traj_zswpin": tot_zin,
                "traj_zswpwb": tot_zwb,
                "traj_pswpout": tot_pout,
                "traj_pswpin": tot_pin,
                "traj_total_pageouts": tot_pouts,
                "traj_total_pageins": tot_pins,
                "parent_traj_paging": parent_traj_paging,
                "rwr": overall_rwr,
                "sum_slot_dram_gib_s": round(tot_dram_gib_s, 2),
                "sum_slot_non_zswap_gib_s": round(tot_non_zsw_gib_s, 2),
                "parent_dram_gib_s": round(parent_dram_gib_s, 2),
                "parent_non_zswap_gib_s": round(parent_non_zswap_gib_s, 2),
                "fcr_500ms": round(tot_f500_ref / tot_f500_ev, 4) if tot_f500_ev > 0 else None,
                "fcr_next1": round(tot_f1_ref / tot_f1_ev, 4) if tot_f1_ev > 0 else None,
                "fcr_next3": round(tot_f3_ref / tot_f3_ev, 4) if tot_f3_ev > 0 else None,
                "fcr_500ms_counts": [tot_f500_ref, tot_f500_ev],
                "fcr_next1_counts": [tot_f1_ref, tot_f1_ev],
                "fcr_next3_counts": [tot_f3_ref, tot_f3_ev],
                "wfb_mean_pages": round(statistics.mean(all_wfb), 1) if all_wfb else 0.0,
                "wfb_p99_pages": round(statistics.quantiles(all_wfb, n=100, method="inclusive")[98], 1) if len(all_wfb) >= 2 else 0.0,
                "sum_vmm_cpu_s": round(tot_vmm_cpu_s, 2),
                "host_ctrl_cpu_s": ctrl_cpu_s,
                "sum_guest_agent_cpu_s": round(tot_gagent_cpu_s, 2),
            },
            "slots": slot_scores,
        }
        (BASE_DIR / f"{tag}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (BASE_DIR / f"{tag}-timeseries.json").write_text(json.dumps(t_series) + "\n")
        print(f"\n=== FINISHED {tag} ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "slots"}, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        reclaim_pool.shutdown(wait=False)
        replay_pool.shutdown(wait=False)
        for s in slots:
            try:
                s["agent"].close()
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
                s["vm_log"].close()
            except Exception:
                pass
            if s["dns_pid"].exists():
                try:
                    os.kill(int(s["dns_pid"].read_text().strip()), signal.SIGTERM)
                except OSError:
                    pass
            sh(["ip", "link", "set", s["tap"], "down"], check=False)
            sh(["ip", "tuntap", "del", "dev", s["tap"], "mode", "tap"], check=False)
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
        print("Must run as root via sudo -n python3", file=sys.stderr)
        return 2
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=("dp-n2", "classic-n4"), required=True)
    p.add_argument(
        "--arm",
        choices=("ample", "v31-blind-mglru", "baseline-short500ms", "baseline-chrono-lru", "v32-semantic", "v32-guest-only"),
        required=True,
    )
    p.add_argument("--pool-mib", type=int, default=3584)
    p.add_argument("--high-mib", type=int, default=3072)
    p.add_argument("--zswap-max-mib", type=int, default=128)
    p.add_argument("--wait-target-mib", type=int, default=128)
    p.add_argument("--guest-ram-mib", type=int, default=6144)
    p.add_argument("--release-interval-s", type=float, default=10.0)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
