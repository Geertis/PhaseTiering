#!/usr/bin/env python3
"""
PhaseTiering v3.3: Deterministic Zero-OOM Guard & Congestion Micro-Pause Governance
built cleanly on top of v3.2 (Host-Guest cross-call semantic tiering).

Added mechanisms in v3.3 over v3.2:
  1. Hard Dual-Watermark Guard: B_high = B_max - ΔB_guard + prctl(PR_SET_THP_DISABLE, 1) on VMMs.
  2. Real-time Parent Congestion Detector (50ms loop): monitors memory.events(high),
     memory.current / B_high, and memory.pressure (PSI some).
  3. Three-Part Congestion Governance (ZERO predictor):
     - Wait-Peer Emergency Donation: WAIT VMs immediately shed DRAM (bypassing Tier 4) down to 64 MiB.
     - Priority-Weighted memory.low Protection: shields high-priority active VMs from reclaim.
     - Lossless Micro-Pause Serialization: pauses colliding low-priority / high-growth active VMs
       via Cloud Hypervisor PUT /api/v1/vm.pause (fallback SIGSTOP), optionally drains excess RAM
       while paused, and resumes immediately on congestion clear or anti-starvation cap (4.0s).

Suites:
  - suiteA : Green->Emergency synchronized synthetic burst collision (3x 1152 MiB x 3 waves)
             colliding against High-Priority real Dask SWE trace (2560 MiB DRAM / 192 MiB zswap).
  - suiteB1: Direct v3.3 repair on v3.2 Phase 2-B classic-n4 tight pool (4096 MiB DRAM / 128 MiB zswap).
  - suiteB2: Real Heavy-Peak SWE Head-On Collision (2x Pydicom 4.4 GiB @ 0s stagger + Dask 1.6 GiB
             + Go-763 from 55-SWE suite = >10.6 GiB peak in 3584 MiB DRAM / 192 MiB zswap).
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
PR_SET_THP_DISABLE = 41

V32_DIR = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传")
OUT_DIR = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.3_零OOM保障")
AGENT_BIN = V32_DIR / "pt_v32_guest_agent"
HOST_PM_SO = V32_DIR / "libhost_pm.so"
BURST_BIN = OUT_DIR / "v33_burst"
WORK_BASE = Path("/var/tmp/geerties-pt-v33")

CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = Path("/r0/home/geerties/HW/report/261120_PhaseTiering_v1.5.2_SSD/evidence/vmlinux.bin")
ROOT_BASE = (
    Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
    if Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/bin/root.img").exists()
    else Path("/var/tmp/geerties-pt-v33-base/root-demeter.qcow2")
)
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
ART_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts")
CLASSIC_CASES_JSON = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/results/PhaseTieing-concurrent-20261110-v77-hardware-ssd/inputs/cases.json")
GO763_CASES_JSON = Path("/r0/home/geerties/HW/report/261201_AgentBenchmark_超售/inputs/cases.json")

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
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=6",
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


def read_psi_some_total_us(cg: Path) -> int:
    try:
        for line in (cg / "memory.pressure").read_text().splitlines():
            if line.startswith("some "):
                for tok in line.split():
                    if tok.startswith("total="):
                        return int(tok.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return 0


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
        "psi_some_total_us": read_psi_some_total_us(cg),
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


def ch_api_put(sock_path: Path, endpoint: str, timeout_s: float = 0.25) -> tuple[int, float]:
    t0 = time.monotonic()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(str(sock_path))
        req = f"PUT /api/v1/{endpoint} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n".encode()
        s.sendall(req)
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = s.recv(4096)
            if not chunk:
                break
            resp += chunk
        status_line = resp.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        code = int(status_line.split()[1]) if len(status_line.split()) >= 2 else 0
        return code, round((time.monotonic() - t0) * 1000.0, 2)
    except OSError:
        return 0, round((time.monotonic() - t0) * 1000.0, 2)
    finally:
        s.close()


def pause_slot(slot: dict, now: float) -> bool:
    """Lossless micro-pause: Cloud Hypervisor vm.pause (~2.4ms) with safe SIGSTOP fallback."""
    if slot["paused"] or slot["retired"] or slot["done"] or slot["replay_finishing"]:
        return False
    if slot["proc"].poll() is not None:
        return False
    code, ms = ch_api_put(slot["api_sock"], "vm.pause", timeout_s=1.0)
    if code == 204:
        slot["paused"] = True
        slot["pause_method"] = "vm.pause"
        slot["pause_started_t"] = now
        slot["pause_count"] += 1
        slot["pause_api_ms_list"].append(ms)
        return True
    try:
        os.kill(slot["proc"].pid, signal.SIGSTOP)
        slot["paused"] = True
        slot["pause_method"] = "sigstop"
        slot["pause_started_t"] = now
        slot["pause_count"] += 1
        slot["sigstop_fallback_count"] += 1
        return True
    except OSError:
        return False


def resume_slot(slot: dict, now: float) -> bool:
    if not slot["paused"]:
        return False
    dur = max(0.0, now - slot["pause_started_t"])
    method = slot["pause_method"]
    ok = False
    if method == "sigstop":
        try:
            os.kill(slot["proc"].pid, signal.SIGCONT)
            ok = True
        except OSError:
            ok = False
        # Also send idempotent vm.resume in case the earlier timed-out vm.pause was processed by CH!
        ch_api_put(slot["api_sock"], "vm.resume", timeout_s=2.0)
    elif method == "vm.pause":
        code, ms = ch_api_put(slot["api_sock"], "vm.resume", timeout_s=2.0)
        ok = (code == 204)
        if ok:
            slot["resume_api_ms_list"].append(ms)
    slot["paused"] = False
    slot["pause_method"] = None
    slot["paused_total_s"] += dur
    slot["pause_max_slice_s"] = max(slot["pause_max_slice_s"], dur)
    slot["last_resume_t"] = now
    return ok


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


def load_suite_spec(suite: str) -> tuple[list[dict], float]:
    """Return (list of slot specs, release_interval_s)."""
    classic = json.loads(CLASSIC_CASES_JSON.read_text())
    go763 = json.loads(GO763_CASES_JSON.read_text())[0]
    dask, numba, pydicom, streamlink = classic[0], classic[1], classic[2], classic[3]

    if suite == "suiteA":
        # High-priority real Dask + 3 Low-priority Green->Emergency synthetic burst VMs
        specs = [
            {"role": "trace", "priority": 0, "label": "dask-hiprio", "case": dask},
            {"role": "synth-burst", "priority": 1, "label": "burst-1", "case": None, "waves": [(25.0, 1152, 2500), (105.0, 1152, 2500), (185.0, 1152, 2500)]},
            {"role": "synth-burst", "priority": 1, "label": "burst-2", "case": None, "waves": [(25.0, 1152, 2500), (105.0, 1152, 2500), (185.0, 1152, 2500)]},
            {"role": "synth-burst", "priority": 1, "label": "burst-3", "case": None, "waves": [(25.0, 1152, 2500), (105.0, 1152, 2500), (185.0, 1152, 2500)]},
        ]
        return specs, 0.0
    if suite == "suiteB1":
        # Direct repair check on v3.2 Phase 2-B classic-n4 tight pool (10s stagger)
        specs = [
            {"role": "trace", "priority": 0, "label": "dask", "case": dask},
            {"role": "trace", "priority": 0, "label": "numba", "case": numba},
            {"role": "trace", "priority": 0, "label": "pydicom", "case": pydicom},
            {"role": "trace", "priority": 0, "label": "streamlink", "case": streamlink},
        ]
        return specs, 10.0
    if suite == "suiteB2":
        # Real Heavy-Peak SWE Head-On Collision: 2x Pydicom (4.4 GiB each, 0s stagger!) + Dask (1.6 GiB) + Go-763 (55-SWE)
        specs = [
            {"role": "trace", "priority": 0, "label": "pydicom-hiprio", "case": pydicom},
            {"role": "trace", "priority": 1, "label": "pydicom-lowprio", "case": pydicom},
            {"role": "trace", "priority": 1, "label": "dask-lowprio", "case": dask},
            {"role": "trace", "priority": 1, "label": "go763-lowprio", "case": go763},
        ]
        return specs, 0.0
    raise ValueError(f"Unknown suite: {suite}")


def discover_gpa_hva_zones(vmm_pid: int, vm_log_path: Path) -> tuple[list[tuple[int, int, int]], int]:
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
                self.sock.settimeout(8.0)
                self.sock.sendall(f"SCAN {mode} {max_pages}\n".encode("ascii"))
                while True:
                    line = self._read_line_locked(12.0)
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
                        raw = self._read_exact_locked(n_ranges * 16, 12.0) if n_ranges > 0 else b""
                        return meta, raw
            except (OSError, EOFError, ValueError):
                return None


class HostVMHelper:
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
        if cid - self.last_rot_cid >= 30:
            self.prot_prev_bm = self.prot_cur_bm
            self.prot_cur_bm = (ctypes.c_uint8 * self.bm_bytes)()
            self.cur_prot_count = 0
            self.last_rot_cid = cid

    def snapshot_present(self) -> tuple[ctypes.Array, int]:
        with self.pm_lock:
            pres = (ctypes.c_uint8 * self.bm_bytes)()
            if self.pm_fd < 0:
                return pres, 0
            cnt = libpm.pm_snapshot_present(
                self.pm_fd, self.z_gpa_lo, self.z_gpa_hi, self.z_hva_lo,
                self.n_zones, ctypes.byref(pres), ctypes.c_uint64(self.max_pfn),
            )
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

    def check_refaults(self, pfns: ctypes.Array, n_ev: int, now_pres: ctypes.Array, update_protect: bool) -> int:
        if n_ev <= 0:
            return 0
        new_prot = ctypes.c_uint32(0)
        allow_add = update_protect and (self.cur_prot_count < 24576)
        prot_ptr = ctypes.byref(self.prot_cur_bm) if allow_add else None
        res = int(libpm.pm_check_refaults(
            pfns, ctypes.c_uint32(n_ev), ctypes.byref(now_pres),
            None, prot_ptr, ctypes.byref(new_prot),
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


def prepare_disks(work_dir: Path, specs: list[dict]) -> list[dict]:
    disks = []
    for i, sp in enumerate(specs):
        sdir = work_dir / f"slot-{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        root_qcow = sdir / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_qcow)])
        work_ext4 = None
        if sp["case"] is not None:
            work_ext4 = sdir / "workload.ext4"
            sh(["cp", "--reflink=auto", "--sparse=always", sp["case"]["golden"], str(work_ext4)], timeout=300)
            fd = os.open(str(work_ext4), os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        disks.append({"dir": sdir, "root": root_qcow, "workload": work_ext4})
    print(f"Prepared {len(disks)} disposable disk sets in {work_dir}", flush=True)
    return disks


def setup_guest(slot: dict) -> None:
    ip = slot["ip"]
    sp = slot["spec"]
    if sp["role"] == "synth-burst":
        art_dir = ART_BASE / "vmm-v77-hardware-ssd"
        scp_to(ip, [BURST_BIN, art_dir / "demeter_balloon.ko"], "/tmp/")
        r = ssh_cmd(
            ip,
            "set -euo pipefail; sudo swapoff -a; sudo insmod /tmp/demeter_balloon.ko; "
            "echo 0 | sudo tee /sys/module/page_reporting/parameters/page_reporting_order >/dev/null; "
            "echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null; "
            "sudo sysctl -w vm.overcommit_memory=1 >/dev/null; "
            "sudo chmod 0755 /tmp/v33_burst; sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null",
            timeout=60,
        )
        if r.returncode != 0:
            raise RuntimeError(f"slot-{slot['lane']} synth guest setup failed: {r.stderr[-400:]}")
        return

    case = sp["case"]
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
sudo setsid -f /tmp/pt_v32_guest_agent /mnt/workload/tmp/controller.sock {AGENT_TCP_PORT} 0 </dev/null >/tmp/pt_v32_agent.log 2>&1
"""
    r = ssh_cmd(ip, setup_script, timeout=90)
    if r.returncode != 0:
        raise RuntimeError(f"slot-{slot['lane']} guest setup failed: {r.stderr[-600:]}")


def run_slot_workload(slot: dict, t_batch_start: float) -> dict:
    ip = slot["ip"]
    sp = slot["spec"]
    if sp["role"] == "synth-burst":
        # Green->Emergency unpredictable bursts (NO notice sent to Host!)
        wave_results = []
        rc_all = 0
        for w_idx, (target_t, mib, hold_ms) in enumerate(sp["waves"], 1):
            while True:
                if slot["proc"].poll() is not None:
                    rc_all = -9
                    break
                rem = target_t - (time.monotonic() - t_batch_start)
                if rem <= 0:
                    break
                time.sleep(min(0.2, rem))
            if slot["proc"].poll() is not None:
                rc_all = -9
                break
            t0 = time.monotonic()
            p = subprocess.Popen([
                "ssh", "-i", str(SSH_KEY),
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=10",
                "-o", "ServerAliveCountMax=6",
                "-o", "BatchMode=yes",
                f"clear@{ip}", f"/tmp/v33_burst {mib} {hold_ms} 2",
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            out_txt = ""
            w_rc = -1
            while True:
                if p.poll() is not None:
                    out_txt, _ = p.communicate()
                    w_rc = p.returncode
                    break
                if slot["proc"].poll() is not None:
                    p.kill()
                    p.wait(timeout=3)
                    w_rc = -9
                    break
                if time.monotonic() - t0 > 180.0:
                    p.kill()
                    p.wait(timeout=3)
                    w_rc = -15
                    break
                time.sleep(0.1)
            bj = None
            if w_rc == 0 and out_txt.strip():
                try:
                    bj = json.loads(out_txt.strip().splitlines()[-1])
                except json.JSONDecodeError:
                    pass
            else:
                rc_all = w_rc
            wave_results.append({
                "wave": w_idx,
                "target_t_s": target_t,
                "wall_s": round(time.monotonic() - t0, 3),
                "rc": w_rc,
                "burst": bj,
            })
            print(f"  [burst-wave] slot-{slot['lane']} ({sp['label']}) w{w_idx} rc={w_rc} wall={wave_results[-1]['wall_s']}s burst={bj}", flush=True)
            if w_rc == -9:
                break

        slot["replay_finishing"] = True
        # Wait briefly so main loop immediately resumes this slot if it was paused
        for _ in range(30):
            if not slot["paused"]:
                break
            time.sleep(0.05)
        slot["paging_at_done"] = read_cg_summary(slot["cg"])["stat"]
        slot["vmm_cpu_end"] = proc_cpu_ticks(slot["proc"].pid)
        guest_oom = -1
        if slot["proc"].poll() is None:
            try:
                ro = ssh_cmd(ip, "grep '^oom_kill ' /proc/vmstat | awk '{print $2}'", timeout=20)
                guest_oom = int(ro.stdout.strip()) if ro.returncode == 0 and ro.stdout.strip().isdigit() else -1
            except subprocess.TimeoutExpired:
                guest_oom = -1
        if slot["proc"].poll() is None:
            try:
                ssh_cmd(ip, "sudo poweroff", timeout=15)
            except subprocess.TimeoutExpired:
                pass
        return {
            "returncode": rc_all,
            "waves": wave_results,
            "waves_ok": sum(1 for w in wave_results if w["rc"] == 0),
            "waves_total": len(sp["waves"]),
            "guest_diag": {"guest_oom_kill": guest_oom},
            "result": None,
        }

    # Real SWE trace replay
    case = sp["case"]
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
elif [[ ! -d /mnt/workload/testbed ]]; then
  workdir_args=(--workdir /)
fi
if [[ {use_testbed} == 1 && -x /mnt/workload/opt/conda/envs/testbed/bin/python ]]; then
  tool_path=/opt/conda/envs/testbed/bin:$tool_path
fi
echo $$ | sudo tee /sys/fs/cgroup/agent-workload/cgroup.procs >/dev/null
sudo chroot /mnt/workload /usr/bin/env ${{oci_env[@]+"${{oci_env[@]}}"}} \
  PATH="$tool_path" REPLAY_SEARCH_BACKEND=ripgrep HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8 PHASE_ACK_TIMEOUT_S=8 \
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
        p = subprocess.Popen([
            "ssh", "-i", str(SSH_KEY),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=30",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=6",
            "-o", "BatchMode=yes",
            f"clear@{ip}", replay_script,
        ], stdout=lf, stderr=subprocess.STDOUT)
        rc = -1
        while True:
            if p.poll() is not None:
                rc = p.returncode
                break
            if slot["proc"].poll() is not None:
                time.sleep(0.3)
                p.kill()
                p.wait(timeout=3)
                rc = -9
                break
            if time.monotonic() - t0 > 2400.0:
                p.kill()
                p.wait(timeout=3)
                rc = -15
                break
            time.sleep(0.2)
    wall = round(time.monotonic() - t0, 3)

    slot["replay_finishing"] = True
    for _ in range(30):
        if not slot["paused"]:
            break
        time.sleep(0.05)
    slot["paging_at_done"] = read_cg_summary(slot["cg"])["stat"]
    slot["vmm_cpu_end"] = proc_cpu_ticks(slot["proc"].pid)

    result_data = None
    guest_diag: dict = {"guest_oom_kill": -1}
    if slot["proc"].poll() is None:
        try:
            r_res = ssh_cmd(ip, "sudo cat /mnt/workload/out/result.json", timeout=60)
            r_diag = ssh_cmd(
                ip,
                "python3 -c 'import json; from pathlib import Path; "
                "vs={l.split()[0]:int(l.split()[1]) for l in Path(\"/proc/vmstat\").read_text().splitlines() if len(l.split())==2}; "
                "ev={l.split()[0]:int(l.split()[1]) for l in Path(\"/sys/fs/cgroup/agent-workload/memory.events\").read_text().splitlines() if len(l.split())==2}; "
                "print(json.dumps({\"guest_oom_kill\":vs.get(\"oom_kill\",0),\"cg_oom_kill\":ev.get(\"oom_kill\",0)}))'",
                timeout=30,
            )
            if r_diag.returncode == 0 and r_diag.stdout.strip():
                guest_diag = json.loads(r_diag.stdout.strip())
            if r_res.returncode == 0 and r_res.stdout.strip():
                result_data = json.loads(r_res.stdout)
                (slot["dir"] / "result.json").write_text(r_res.stdout)
        except subprocess.TimeoutExpired:
            pass
    if slot["proc"].poll() is None:
        try:
            ssh_cmd(ip, "sudo poweroff", timeout=15)
        except subprocess.TimeoutExpired:
            pass
    return {
        "returncode": rc,
        "wall_s": wall,
        "guest_diag": guest_diag,
        "result": result_data,
    }


def evict_slot_semantic(slot: dict, need_mib: float, emergency: bool) -> dict:
    """v3.2 semantic eviction (or emergency memory.reclaim during v3.3 congestion donation)."""
    cg: Path = slot["cg"]
    if emergency or slot["agent"] is None:
        reclaim_bytes = max(4 * MIB, int(need_mib * 0.78 * MIB))
        try:
            (cg / "memory.reclaim").write_text(str(reclaim_bytes))
        except OSError:
            pass
        return {"emergency": True, "reclaim_mib": round(reclaim_bytes / MIB, 1), "evict_cid": slot["cur_call_id"]}

    pm: HostVMHelper = slot["pm"]
    agent: GuestAgentClient = slot["agent"]
    need_pages = max(1, int(need_mib * 256))
    evict_cid = slot["cur_call_id"]
    before_pres, _ = pm.snapshot_present()
    res = agent.scan("v32", 524288)
    meta: dict = {"evict_cid": evict_cid, "exhausted": False}
    if res is not None:
        hmeta, raw = res
        po, advised_bm = pm.filter_and_pageout(raw, hmeta["n_ranges"], before_pres, True, need_pages)
        meta.update(po)
        if po["advised_pages"] < 512:
            meta["exhausted"] = True
        after_pres, _ = pm.snapshot_present()
        ev_pfns, n_ev = pm.diff_evicted(before_pres, after_pres, advised_bm)
        if n_ev > 0:
            with slot["eval_lock"]:
                slot["pending_batches"].append({"evict_call": evict_cid, "pfns": ev_pfns, "n_evicted": n_ev})
    return meta


def update_refault_protect_on_end(slot: dict, cid: int) -> None:
    if slot["pm"] is None:
        return
    slot["pm"].maybe_rotate_protect(cid)
    with slot["eval_lock"]:
        batches = list(slot["pending_batches"])
        slot["pending_batches"] = []
    if not batches:
        return
    now_pres, _ = slot["pm"].snapshot_present()
    keep = []
    for b in batches:
        age = cid - b["evict_call"]
        if age <= 0:
            keep.append(b)
            continue
        if age == 1:
            slot["pm"].check_refaults(b["pfns"], b["n_evicted"], now_pres, True)
    with slot["eval_lock"]:
        slot["pending_batches"].extend(keep)


def paging_delta(end_stat: dict, start_stat: dict) -> dict[str, int]:
    keys = ("zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")
    return {k: max(0, end_stat.get(k, 0) - start_stat.get(k, 0)) for k in keys}


def run_experiment(args: argparse.Namespace) -> dict:
    specs, rel_interval = load_suite_spec(args.suite)
    n = len(specs)
    is_noswap = (args.arm == "noswap-control")
    is_v33 = (args.arm == "v33-guarded")
    pool_mib = args.pool_mib
    high_mib = None if is_noswap else args.high_mib
    zswap_max_mib = 0 if is_noswap else args.zswap_max_mib

    tag = args.tag or f"{args.suite}-{args.arm}-p{pool_mib}m"
    work_dir = WORK_BASE / tag
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    disks = prepare_disks(work_dir, specs)

    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    zswap_actual = configure_zswap(zswap_max_mib > 0, max_pct=20)
    print(
        f"=== Starting {tag} (suite={args.suite}, arm={args.arm}, n={n}, "
        f"B_max={pool_mib}M, B_high={high_mib}, zswap={zswap_max_mib}M, no_thp={is_v33}) ===",
        flush=True,
    )

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v33-{tag}"
    cleanup_cgroup(cg_root)
    cg_root.mkdir()
    control_cg = cg_root / "control"

    slots: list[dict] = []
    reclaim_pool = ThreadPoolExecutor(max_workers=max(4, n))
    replay_pool = ThreadPoolExecutor(max_workers=n)
    reclaim_inflight: dict[int, Future] = {}
    t_series: list[dict] = []

    try:
        pool_bytes = pool_mib * MIB
        high_bytes = (high_mib * MIB) if high_mib is not None else pool_bytes
        zswap_bytes = zswap_max_mib * MIB
        max_vm_cpu = VM_CPU_BASE + 2 * n - 1
        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text(f"{CONTROL_CPUS},{VM_CPU_BASE}-{max_vm_cpu}")
        (cg_root / "memory.max").write_text(str(pool_bytes))
        (cg_root / "memory.high").write_text("max" if high_mib is None else str(high_bytes))
        (cg_root / "memory.swap.max").write_text("0" if is_noswap else str(8 * GIB))
        (cg_root / "memory.zswap.max").write_text(str(zswap_bytes))
        (cg_root / "memory.oom.group").write_text("0")  # Let per-VM OOM kill (if any) be observable per slot!
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

        control_cg.mkdir()
        (control_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (control_cg / "cpuset.cpus").write_text(CONTROL_CPUS)
        (control_cg / "memory.swap.max").write_text("0" if is_noswap else "max")
        (control_cg / "cgroup.procs").write_text(str(os.getpid()))
        try:
            Path("/proc/self/oom_score_adj").write_text("-1000")
        except OSError:
            pass
        os.sched_setaffinity(0, set(range(32, 36)))

        t_boot_start = time.monotonic()
        for i, sp in enumerate(specs):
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
            (vm_cg / "memory.swap.max").write_text("0" if is_noswap else "max")
            (vm_cg / "memory.zswap.max").write_text("max")
            (vm_cg / "memory.low").write_text("0")

            zone_bytes = (args.guest_ram_mib // 2) * MIB
            api_sock = sdir / "ch.sock"
            vm_log_path = sdir / "vm.log"
            vm_log = vm_log_path.open("w")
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
                "--kernel", str(KERNEL), "--cmdline", CMDLINE,
                "--disk", *disk_args,
                "--net", f"tap={tap},mac={mac}",
                "--console", "off", "--serial", "tty",
                "--api-socket", f"path={api_sock}",
            ]

            def enter_vm(target_cg=vm_cg, no_thp=is_v33):
                (target_cg / "cgroup.procs").write_text(str(os.getpid()))
                try:
                    Path("/proc/self/oom_score_adj").write_text("0")
                except OSError:
                    pass
                if no_thp:
                    libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

            env = os.environ.copy()
            env["DEMETER_REPORTING_RECEIPTS"] = "1"
            proc = subprocess.Popen(ch_cmd, stdout=vm_log, stderr=subprocess.STDOUT, preexec_fn=enter_vm, env=env)

            slot = {
                "lane": i,
                "spec": sp,
                "priority": sp["priority"],
                "dir": sdir,
                "tap": tap,
                "ip": guest_ip,
                "dns_pid": dns_pid,
                "cg": vm_cg,
                "proc": proc,
                "api_sock": api_sock,
                "vm_log": vm_log,
                "vm_log_path": vm_log_path,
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
                "active_wfb": None,
                "wfb_list": [],
                "prev_ticks": None,
                "prev_t": None,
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
                "agent": GuestAgentClient(guest_ip, AGENT_TCP_PORT) if sp["role"] == "trace" else None,
                "pm": None,
                "eval_lock": threading.Lock(),
                "pending_batches": [],
                "dram_gib_s": 0.0,
                "numa_n2_peak_mib": 0.0,
                "paging_at_release": None,
                "paging_at_done": None,
                "vmm_cpu_start": None,
                "vmm_cpu_end": None,
                "future": None,
                "outcome": None,
            }
            slots.append(slot)
            print(f"  [boot] slot-{i} ({sp['label']}, prio={sp['priority']}) pid={proc.pid} cpus={cpu_lo}-{cpu_hi}", flush=True)

            for _ in range(45):
                if proc.poll() is not None:
                    raise RuntimeError(f"slot-{i} VMM exited during boot rc={proc.returncode}")
                if ssh_cmd(guest_ip, "uname -r", timeout=8).returncode == 0:
                    break
                time.sleep(1.0)
            else:
                raise RuntimeError(f"slot-{i} SSH boot timeout")

            setup_guest(slot)
            zones, max_pfn = discover_gpa_hva_zones(proc.pid, vm_log_path)
            slot["pm"] = HostVMHelper(proc.pid, zones, max_pfn)
            if slot["agent"] is not None:
                slot["agent"].connect(timeout_s=20.0)
            slot["state"] = "WAIT"
            slot["wait_since"] = time.monotonic()

            if not is_noswap:
                cs0 = read_cg_summary(vm_cg)
                shmem0 = cs0["stat"]["shmem"] / MIB
                if shmem0 > args.wait_target_mib:
                    evict_slot_semantic(slot, shmem0 - args.wait_target_mib, emergency=(slot["agent"] is None))

            cg_now = read_cg_summary(vm_cg)
            p_now = read_cg_summary(cg_root)
            print(
                f"  [ready] slot-{i} ({sp['label']}): cur={cg_now['current_bytes']/MIB:.1f}M "
                f"(shmem={cg_now['stat']['shmem']/MIB:.1f}M, zsw={cg_now['zswap_current_bytes']/MIB:.1f}M) | "
                f"parent={p_now['current_bytes']/MIB:.1f}M",
                flush=True,
            )

        boot_elapsed = round(time.monotonic() - t_boot_start, 2)
        print(f"All {n}/{n} VMs ready in {boot_elapsed}s! Releasing (stagger={rel_interval}s)...", flush=True)

        t_batch_start = time.monotonic()
        ctrl_cpu_start = read_cg_summary(control_cg)["cpu_usage_usec"]
        parent_paging_start = read_cg_summary(cg_root)["stat"]
        prev_parent_high = read_cg_summary(cg_root)["events"].get("high", 0)
        prev_parent_psi = read_cg_summary(cg_root)["psi_some_total_us"]
        prev_loop_t = t_batch_start
        parent_dram_gib_s = 0.0
        next_release_idx = 0
        last_log_t = 0.0
        congestion_episodes = 0
        in_congestion = False
        congestion_clear_since = 0.0
        wait_donations_total = 0

        while not all(s["retired"] for s in slots):
            now = time.monotonic()
            dt = max(1e-3, now - prev_loop_t)
            prev_loop_t = now
            elapsed = now - t_batch_start

            # 1. Release VMs
            while next_release_idx < n and elapsed >= next_release_idx * rel_interval:
                s = slots[next_release_idx]
                s["released"] = True
                s["state"] = "ACTIVE" if s["spec"]["role"] == "trace" else "WAIT"
                s["paging_at_release"] = read_cg_summary(s["cg"])["stat"]
                s["vmm_cpu_start"] = proc_cpu_ticks(s["proc"].pid)
                s["future"] = replay_pool.submit(run_slot_workload, s, t_batch_start)
                print(f"  [release] t={elapsed:6.1f}s slot-{s['lane']} ({s['spec']['label']}) started", flush=True)
                next_release_idx += 1

            # 2. Check completions, finishing resumes, & retirements
            for s in slots:
                if s["replay_finishing"] and s["paused"]:
                    resume_slot(s, now)
                if s["future"] is not None and not s["done"] and s["future"].done():
                    if s["paused"]:
                        resume_slot(s, now)
                    s["done"] = True
                    s["done_offset_s"] = round(elapsed, 3)
                    s["outcome"] = s["future"].result()
                    fut_ev = reclaim_inflight.pop(s["lane"], None)
                    if fut_ev is not None:
                        try:
                            fut_ev.result(timeout=5.0)
                        except Exception:
                            pass
                    if s["agent"] is not None:
                        s["agent"].close()
                    if s["pm"] is not None:
                        s["pm"].close()
                    e2e = (s["outcome"].get("result") or {}).get("e2e_s")
                    rc = s["outcome"]["returncode"]
                    goom = (s["outcome"].get("guest_diag") or {}).get("guest_oom_kill", -1)
                    print(
                        f"  [done]    t={elapsed:6.1f}s slot-{s['lane']} ({s['spec']['label']}) "
                        f"rc={rc} e2e={e2e}s guest_oom={goom} paused={s['pause_count']}x/{s['paused_total_s']:.2f}s",
                        flush=True,
                    )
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

            # 3. Drain exact Agent events (trace slots) + passive activity check (synth-burst slots)
            hiprio_just_started = False
            for s in slots:
                if s["retired"] or s["done"] or s["replay_finishing"]:
                    continue
                if s["agent"] is not None:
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
                            if s["priority"] == 0:
                                hiprio_just_started = True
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
                            if not is_noswap:
                                update_refault_protect_on_end(s, cid)
                    if s["active_wfb"] is not None and not s["active_wfb"]["done"] and (now - s["active_wfb"]["t0"]) >= 1.0:
                        if cs_tmp is None:
                            cs_tmp = read_cg_summary(s["cg"])
                        faults_now = cs_tmp["stat"]["zswpin"] + cs_tmp["stat"]["pswpin"]
                        s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                        s["active_wfb"]["done"] = True

            # 4. Read parent & slot cgroup states + compute real-time congestion signal
            parent_stat = read_cg_summary(cg_root)
            parent_dram_gib_s += (parent_stat["current_bytes"] / GIB) * dt
            parent_ratio_max = parent_stat["current_bytes"] / pool_bytes
            parent_ratio_high = parent_stat["current_bytes"] / max(1, high_bytes)

            cur_high_ev = parent_stat["events"].get("high", 0)
            d_high = cur_high_ev - prev_parent_high
            prev_parent_high = cur_high_ev

            cur_psi = parent_stat["psi_some_total_us"]
            psi_pct = 100.0 * max(0, cur_psi - prev_parent_psi) / (dt * 1e6)
            prev_parent_psi = cur_psi

            # Gate PSI on actual parent DRAM occupancy (>=85% of B_high) so self-induced swap-in /
            # MADV_PAGEOUT stalls at low DRAM occupancy NEVER false-trigger emergency donations/pauses!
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

            slot_stats = {}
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

                # For synth-burst VMs (no phase socket), infer ACTIVE/WAIT purely from VMM CPU or shmem growth (NO predictor!)
                if s["spec"]["role"] == "synth-burst" and not s["paused"]:
                    ticks = proc_cpu_ticks(s["proc"].pid)
                    cpu_pct = 0.0
                    if ticks is not None and s["prev_ticks"] is not None and s["prev_t"] is not None:
                        cpu_pct = 100.0 * (ticks - s["prev_ticks"]) / (CLK_TCK * max(1e-3, now - s["prev_t"]))
                    s["prev_ticks"] = ticks
                    s["prev_t"] = now
                    if cpu_pct >= 12.0 or s["growth_mibs"] >= 20.0 or shmem_mib >= 240.0:
                        s["state"] = "ACTIVE"
                    elif s["state"] == "ACTIVE" and cpu_pct < 5.0 and shmem_mib < 220.0:
                        s["state"] = "WAIT"
                        s["wait_since"] = now

            # 5. v3.3 Congestion Governance Engine (ONLY when arm == "v33-guarded")
            if is_v33:
                live_slots = [s for s in slots if not s["retired"] and not s["done"] and not s["replay_finishing"]]
                active_running = [s for s in live_slots if s["state"] == "ACTIVE" and not s["paused"]]
                paused_slots = [s for s in live_slots if s["paused"]]
                hiprio_active = [s for s in live_slots if s["priority"] == 0 and s["state"] == "ACTIVE"]

                # (A) Preemptive pause: if High-Priority VM wakes up under high occupancy, pause low-priority active peers!
                if hiprio_just_started and parent_ratio_high >= 0.80:
                    for v in active_running:
                        if v["priority"] > 0:
                            pause_slot(v, now)
                    active_running = [s for s in live_slots if s["state"] == "ACTIVE" and not s["paused"]]
                    paused_slots = [s for s in live_slots if s["paused"]]

                # (B) Active Congestion Governance: Priority-Gated Wait-Peer Donation + Collision Micro-Pause
                if in_congestion or parent_ratio_high >= 0.85:
                    min_active_prio = min((s["priority"] for s in active_running), default=99)
                    # B1: Wait-Peer Emergency Donation (ONLY shed WAIT peers with priority >= highest active priority,
                    # so a low-priority burst NEVER drains a high-priority interactive VM's Tier 4 hot set!)
                    for w in live_slots:
                        if w["state"] == "WAIT" and not w["paused"] and w["priority"] >= min_active_prio:
                            cs_w = slot_stats.get(w["lane"])
                            if cs_w is None:
                                continue
                            sh_w = cs_w["stat"]["shmem"] / MIB
                            fut = reclaim_inflight.get(w["lane"])
                            if sh_w > 80.0 and (fut is None or fut.done()) and (now - w["last_evict_t"]) >= 0.35:
                                w["last_evict_t"] = now
                                w["donation_count"] += 1
                                wait_donations_total += 1
                                reclaim_inflight[w["lane"]] = reclaim_pool.submit(
                                    evict_slot_semantic, w, max(64.0, sh_w - 64.0), True
                                )

                    # B2: Targeted Lossless Micro-Pause when >= 2 ACTIVE VMs collide!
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
                        else:
                            victims = []

                        for v in victims:
                            # Unconditional 0.50s post-resume breathing grace guarantees SSH/TCP liveness & zero starvation!
                            if (now - v["last_resume_t"]) < 0.50:
                                continue
                            if pause_slot(v, now):
                                cs_v = slot_stats.get(v["lane"])
                                fut = reclaim_inflight.get(v["lane"])
                                if cs_v and cs_v["current_bytes"] > 192 * MIB and (fut is None or fut.done()):
                                    v["last_evict_t"] = now
                                    reclaim_inflight[v["lane"]] = reclaim_pool.submit(
                                        evict_slot_semantic, v, min(512.0, (cs_v["current_bytes"] / MIB) - 128.0), True
                                    )

                    # B3: Continue draining already-paused victims while parent stays congested
                    for pslot in paused_slots:
                        cs_p = slot_stats.get(pslot["lane"])
                        fut = reclaim_inflight.get(pslot["lane"])
                        if cs_p and cs_p["current_bytes"] > 192 * MIB and (fut is None or fut.done()) and (now - pslot["last_evict_t"]) >= 0.35:
                            pslot["last_evict_t"] = now
                            reclaim_inflight[pslot["lane"]] = reclaim_pool.submit(
                                evict_slot_semantic, pslot, min(384.0, (cs_p["current_bytes"] / MIB) - 128.0), True
                            )

                # (C) Instant Resume on Congestion Clear OR Anti-Starvation Cap (2.0s max continuous pause slice)
                paused_slots = [s for s in live_slots if s["paused"]]
                if paused_slots:
                    if not in_congestion and parent_ratio_high < 0.85 and not (hiprio_active and parent_ratio_high >= 0.80):
                        ordered_p = sorted(paused_slots, key=lambda x: x["pause_started_t"])
                        resume_slot(ordered_p[0], now)
                    else:
                        for pslot in paused_slots:
                            if (now - pslot["pause_started_t"]) >= 2.0:
                                resume_slot(pslot, now)

            # 6. Standard v3.2 Per-Slot Controls (memory.low + WAIT semantic eviction)
            if not is_noswap:
                active_now = [s for s in slots if not s["retired"] and not s["done"] and s["state"] == "ACTIVE" and not s["paused"]]
                hiprio_running = [s for s in active_now if s["priority"] == 0]
                for s in slots:
                    if s["retired"] or s["done"] or s["replay_finishing"]:
                        continue
                    cs = slot_stats.get(s["lane"])
                    if cs is None:
                        continue
                    shmem_mib = cs["stat"]["shmem"] / MIB

                    if s["paused"]:
                        (s["cg"] / "memory.low").write_text("0")
                        continue

                    if s["state"] == "ACTIVE":
                        if is_v33 and hiprio_running:
                            if s["priority"] == 0:
                                low_val = min(2560 * MIB, int(0.75 * high_bytes / len(hiprio_running)))
                            else:
                                low_val = 0
                        else:
                            low_val = min(2048 * MIB, int(0.70 * high_bytes / max(1, len(active_now))))
                        (s["cg"] / "memory.low").write_text(str(low_val))
                        (s["cg"] / "memory.zswap.max").write_text("max")
                    elif s["state"] == "WAIT":
                        s["faults_last_wait"] = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]
                        (s["cg"] / "memory.low").write_text("0")
                        if parent_ratio_high > 0.88 and (now - s["wait_since"]) >= 4.0:
                            (s["cg"] / "memory.zswap.max").write_text("0")
                        else:
                            (s["cg"] / "memory.zswap.max").write_text("max")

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

                        if s["wait_passes_cid"] != s["cur_call_id"]:
                            s["wait_passes_cid"] = s["cur_call_id"]
                            s["wait_passes_cnt"] = 0
                        exhausted = (s["wait_exhausted_cid"] == s["cur_call_id"] and parent_ratio_max <= 0.85)
                        allow_pass = (s["wait_passes_cnt"] == 0) or (s["wait_passes_cnt"] == 1 and shmem_mib > args.wait_target_mib + 192.0)
                        if (
                            s["released"]
                            and (now - s["wait_since"]) >= 0.80
                            and (now - s["last_evict_t"]) >= 1.50
                            and allow_pass
                            and not exhausted
                            and shmem_mib > args.wait_target_mib + 16.0
                            and fut is None
                        ):
                            need_mib = min(2048.0, shmem_mib - args.wait_target_mib)
                            s["last_evict_t"] = now
                            s["wait_passes_cnt"] += 1
                            reclaim_inflight[s["lane"]] = reclaim_pool.submit(
                                evict_slot_semantic, s, need_mib, False
                            )

            # 7. Periodic telemetry & NUMA N2=0 check
            if now - last_log_t >= 2.0:
                for s in slots:
                    if not s["retired"] and not s["done"] and s["proc"].poll() is None:
                        nm = vmm_numa_mib(s["proc"].pid)
                        s["numa_n2_peak_mib"] = max(s["numa_n2_peak_mib"], nm.get("N2", 0.0))
                t_series.append({
                    "t_s": round(elapsed, 2),
                    "parent_cur_mib": round(parent_stat["current_bytes"] / MIB, 1),
                    "parent_zswap_mib": round(parent_stat["zswap_current_bytes"] / MIB, 1),
                    "parent_swap_mib": round(parent_stat["swap_current_bytes"] / MIB, 1),
                    "high_ev": cur_high_ev,
                    "in_congestion": in_congestion,
                    "paused_lanes": [s["lane"] for s in slots if s["paused"]],
                })
                if int(elapsed) % 20 < 2:
                    st = parent_stat["stat"]
                    p_cnt = sum(1 for s in slots if s["paused"])
                    a_cnt = sum(1 for s in slots if not s["retired"] and not s["done"] and s["state"] == "ACTIVE" and not s["paused"])
                    print(
                        f"  [t={elapsed:5.0f}s] parent={parent_stat['current_bytes']/MIB:6.1f}/{pool_mib}M "
                        f"(zsw={parent_stat['zswap_current_bytes']/MIB:5.1f}M, sw={parent_stat['swap_current_bytes']/MIB:6.1f}M, "
                        f"hi={cur_high_ev}, oom={parent_stat['events'].get('oom_kill',0)}, cong={int(in_congestion)}, "
                        f"act={a_cnt}, paused={p_cnt}, don={wait_donations_total})",
                        flush=True,
                    )
                last_log_t = now

            time.sleep(0.05)

        batch_s = round(time.monotonic() - t_batch_start, 3)
        final_parent = read_cg_summary(cg_root)
        ctrl_final = read_cg_summary(control_cg)
        ctrl_cpu_s = round(max(0, ctrl_final["cpu_usage_usec"] - ctrl_cpu_start) / 1e6, 3)

        slot_scores = []
        tot_zout = tot_zin = tot_zwb = tot_pout = tot_pin = 0
        tot_host_oom = final_parent["events"].get("oom_kill", 0)
        for s in slots:
            out = s["outcome"] or {}
            res = out.get("result") or {}
            steps = res.get("steps") or []
            times = [st["elapsed_s"] for st in steps if not st.get("skipped")]
            p99 = statistics.quantiles(times, n=100, method="inclusive")[98] if len(times) >= 2 else (times[0] if times else None)
            p50 = statistics.median(times) if times else None
            slot_cg_final = read_cg_summary(s["cg"])
            traj_pg = paging_delta(s["paging_at_done"] or slot_cg_final["stat"], s["paging_at_release"] or {})
            tot_zout += traj_pg["zswpout"]
            tot_zin += traj_pg["zswpin"]
            tot_zwb += traj_pg["zswpwb"]
            tot_pout += traj_pg["pswpout"]
            tot_pin += traj_pg["pswpin"]
            wfb = s["wfb_list"]

            slot_scores.append({
                "lane": s["lane"],
                "label": s["spec"]["label"],
                "role": s["spec"]["role"],
                "priority": s["priority"],
                "returncode": out.get("returncode"),
                "e2e_s": res.get("e2e_s"),
                "tool_p50_s": round(p50, 4) if p50 is not None else None,
                "tool_p99_s": round(p99, 4) if p99 is not None else None,
                "executed_calls": res.get("executed_calls"),
                "waves_ok": out.get("waves_ok"),
                "waves_total": out.get("waves_total"),
                "waves": out.get("waves"),
                "guest_oom_kill": (out.get("guest_diag") or {}).get("guest_oom_kill"),
                "slot_host_oom_kill": slot_cg_final["events"].get("oom_kill", 0),
                "host_vm_peak_mib": round(slot_cg_final["peak_bytes"] / MIB, 2),
                "host_vm_swap_peak_mib": round(slot_cg_final["swap_peak_bytes"] / MIB, 2),
                "dram_gib_s": round(s["dram_gib_s"], 2),
                "traj_paging": traj_pg,
                "wfb_mean_pages": round(statistics.mean(wfb), 1) if wfb else 0.0,
                "pause_count": s["pause_count"],
                "paused_total_s": round(s["paused_total_s"], 3),
                "pause_max_slice_s": round(s["pause_max_slice_s"], 3),
                "sigstop_fallback_count": s["sigstop_fallback_count"],
                "mean_pause_api_ms": round(statistics.mean(s["pause_api_ms_list"]), 2) if s["pause_api_ms_list"] else None,
                "donation_count": s["donation_count"],
                "numa_n2_cxl_peak_mib": s["numa_n2_peak_mib"],
            })

        tot_pouts = tot_zout + tot_pout
        tot_pins = tot_zin + tot_pin
        rwr = round(tot_pins / tot_pouts, 4) if tot_pouts > 0 else 0.0
        trace_slots = [r for r in slot_scores if r["role"] == "trace"]
        e2es = [r["e2e_s"] for r in trace_slots if r["e2e_s"] is not None]
        p99s = [r["tool_p99_s"] for r in trace_slots if r["tool_p99_s"] is not None]
        all_ok = all(
            (r["returncode"] == 0 and (r["e2e_s"] is not None if r["role"] == "trace" else r["waves_ok"] == r["waves_total"]))
            for r in slot_scores
        )

        summary = {
            "tag": tag,
            "suite": args.suite,
            "arm": args.arm,
            "n_vms": n,
            "pool_mib": pool_mib,
            "high_mib": high_mib,
            "guard_mib": (pool_mib - high_mib) if high_mib is not None else 0,
            "zswap_max_mib": zswap_max_mib,
            "boot_all_ready_s": boot_elapsed,
            "batch_s": batch_s,
            "all_ok": all_ok,
            "host_oom_events": final_parent["events"].get("oom", 0),
            "host_oom_kill": tot_host_oom,
            "host_max_events": final_parent["events"].get("max", 0),
            "host_high_events": final_parent["events"].get("high", 0),
            "guest_oom_total": sum(max(0, r["guest_oom_kill"] or 0) for r in slot_scores),
            "max_cxl_n2_mib": max((r["numa_n2_cxl_peak_mib"] for r in slot_scores), default=0.0),
            "parent_peak_mib": round(final_parent["peak_bytes"] / MIB, 2),
            "overshoot_above_high_mib": round(final_parent["peak_bytes"] / MIB - high_mib, 2) if high_mib is not None else None,
            "parent_swap_peak_mib": round(final_parent["swap_peak_bytes"] / MIB, 2),
            "parent_dram_gib_s": round(parent_dram_gib_s, 2),
            "mean_trace_e2e_s": round(statistics.mean(e2es), 3) if e2es else None,
            "mean_trace_p99_s": round(statistics.mean(p99s), 3) if p99s else None,
            "traj_zswpout": tot_zout,
            "traj_zswpin": tot_zin,
            "traj_zswpwb": tot_zwb,
            "rwr": rwr,
            "congestion_episodes": congestion_episodes,
            "wait_donations_total": wait_donations_total,
            "total_pauses": sum(r["pause_count"] for r in slot_scores),
            "total_paused_s": round(sum(r["paused_total_s"] for r in slot_scores), 2),
            "host_ctrl_cpu_s": ctrl_cpu_s,
            "slots": slot_scores,
        }
        (OUT_DIR / f"{tag}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (OUT_DIR / f"{tag}-timeseries.json").write_text(json.dumps(t_series) + "\n")
        print(f"\n=== FINISHED {tag} ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "slots"}, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        reclaim_pool.shutdown(wait=False)
        replay_pool.shutdown(wait=False)
        for s in slots:
            if s.get("paused"):
                try:
                    resume_slot(s, time.monotonic())
                except Exception:
                    pass
            try:
                if s["agent"] is not None:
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
    p.add_argument("--suite", choices=("suiteA", "suiteB1", "suiteB2"), required=True)
    p.add_argument("--arm", choices=("noswap-control", "v32-no-congestion", "v33-guarded"), required=True)
    p.add_argument("--pool-mib", type=int, default=2560)
    p.add_argument("--high-mib", type=int, default=2048)
    p.add_argument("--zswap-max-mib", type=int, default=192)
    p.add_argument("--wait-target-mib", type=int, default=128)
    p.add_argument("--guest-ram-mib", type=int, default=6144)
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
