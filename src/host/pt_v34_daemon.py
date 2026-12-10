#!/usr/bin/env python3
"""
pt_v34_daemon.py — PhaseTiering v3.4 Unified Host Control Plane Daemon.

Replaces:
  - N x profile_worker.py  (legacy v2.2: 1.82-2.14 GiB steady, 3.68 GiB peak @ N=14)
  - N x lean_host_monitor.py + N x ssh  (legacy v2.2: ~250ms SSH overhead)
  - N x TCP-over-TAP + N x dnsmasq + 50ms busy-poll (v3.3)

With ONE single host daemon process featuring:
  1. 1x shared read-only FrozenProfile v1.6.3 (pure numpy, SHA-256 verified cache, ~37 MiB base).
  2. Single selectors.EpollSelector multiplexing N non-blocking Cloud Hypervisor hybrid-vsock FDs
     (AF_VSOCK:9753 -> ZERO SSH, ZERO TAP, ZERO dnsmasq from boot to poweroff).
  3. Event-driven adaptive tick (250ms calm + <0.05ms epoll wakeup on Guest push; 50ms when
     parent_ratio_high >= 0.80 or congested).
  4. Full v3.2 cross-call semantic tiering (GPA->HVA process_madvise) + full v3.3 deterministic
     zero-OOM dual-watermark & vm.pause/resume micro-pause governance (zero predictor gating).

Modes:
  - --mode scale   --n-vms <1|4|8|14>   (Exp 3: live multi-VM memory/process/FD/CPU scaling sweep)
  - --mode suiteB1                      (Exp 4: 1:1 paired classic-n4 4 GiB tight-pool vs v3.3)
  - --mode suiteB2                      (Exp 4: 1:1 paired 2x Pydicom + Dask + Go-763 vs v3.3)
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import errno
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from typing import Any

# Ensure pure-numpy single-thread BLAS before shared predictor import
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

HOST_SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = HOST_SRC_DIR.parents[1]
V34_DIR = Path(os.environ.get("PHASETIERING_V34_OUT", str(REPO_ROOT / "results" / "v3.4")))
if str(HOST_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_SRC_DIR))

from fd_limits import (  # noqa: E402
    DEFAULT_TARGET_NOFILE,
    InsufficientFDLimitError,
    PERSISTENT_FDS_PER_VM,
    count_open_fds,
    default_auto_raise_nofile,
    default_target_nofile,
    ensure_fd_limit,
    estimate_fd_requirement,
    format_emfile_hint,
    format_fd_preflight_summary,
)
from pt_v34_shared_predictor import (  # noqa: E402
    DEFAULT_CACHE,
    DEFAULT_FREEZE,
    DEFAULT_PRIOR,
    SandboxPredictorSlot,
    load_shared_v163_profile,
    malloc_trim_now,
    self_memory_mib,
)

MIB = 1 << 20
GIB = 1 << 30
PAGE = 4096
SYS_PIDFD_OPEN = 434
PR_SET_THP_DISABLE = 41

_PM_CANDIDATES = [
    REPO_ROOT / "build" / "libhost_pm.so",
    HOST_SRC_DIR / "libhost_pm.so",
    Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传/libhost_pm.so"),
]
HOST_PM_SO = next((p for p in _PM_CANDIDATES if p.exists()), _PM_CANDIDATES[0])
KERNEL = Path(
    os.environ.get(
        "PHASETIERING_KERNEL",
        str(REPO_ROOT / "build" / "vmlinux-v34-vsock.bin")
        if (REPO_ROOT / "build" / "vmlinux-v34-vsock.bin").exists()
        else "/r0/home/geerties/HW/report/261208_PhaseTiering_v3.4_统一控制面/vmlinux-v34-vsock.bin",
    )
)
ROOT_VSOCK_BASE = Path(os.environ.get("PHASETIERING_ROOT_QCOW2", "/var/tmp/geerties-pt-v34-base/root-v34-vsock.qcow2"))
WORK_BASE = Path(os.environ.get("PHASETIERING_WORK_BASE", "/var/tmp/geerties-pt-v34"))

CH_BIN = Path(os.environ.get("PHASETIERING_CH_BIN", "/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor"))
ART_BASE = Path(os.environ.get("PHASETIERING_ART_BASE", "/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts"))
CLASSIC_CASES_JSON = Path(os.environ.get("PHASETIERING_CLASSIC_CASES", "/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/results/PhaseTieing-concurrent-20261110-v77-hardware-ssd/inputs/cases.json"))
GO763_CASES_JSON = Path(os.environ.get("PHASETIERING_GO763_CASES", "/r0/home/geerties/HW/report/261201_AgentBenchmark_超售/inputs/cases.json"))

HOST_NODE = 1
CONTROL_CPUS = "32-35"
VM_CPU_BASE = 36
VSOCK_PORT = 9753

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


def read_kv(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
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


def read_cg_summary(cg: Path) -> dict[str, Any]:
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
        "stat": {
            k: stat.get(k, 0)
            for k in ("anon", "file", "shmem", "kernel", "zswap", "zswapped", "zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")
        },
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


def ch_api_put(sock_path: Path, endpoint: str, timeout_s: float = 1.0) -> tuple[int, float]:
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


def configure_zswap(enable: bool, max_pct: int = 20) -> dict[str, str]:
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
    time.sleep(0.35)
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


class HostVMHelper:
    """Compact GPA->HVA bitmap + process_madvise(MADV_PAGEOUT) helper (~0.6 MiB per 6 GiB VM)."""

    def __init__(self, vmm_pid: int, zones: list[tuple[int, int, int]], max_pfn: int) -> None:
        self.pid = vmm_pid
        self.max_pfn = max_pfn
        self.bm_bytes = (max_pfn + 7) // 8
        self.n_zones = len(zones)
        self.z_gpa_lo = (ctypes.c_uint64 * self.n_zones)(*[z[0] for z in zones])
        self.z_gpa_hi = (ctypes.c_uint64 * self.n_zones)(*[z[1] for z in zones])
        self.z_hva_lo = (ctypes.c_uint64 * self.n_zones)(*[z[2] for z in zones])
        self.pm_fd = -1
        self.pidfd = -1
        try:
            self.pm_fd = os.open(f"/proc/{vmm_pid}/pagemap", os.O_RDONLY)
        except OSError as exc:
            if exc.errno == errno.EMFILE:
                raise OSError(
                    errno.EMFILE,
                    format_emfile_hint(f"open(/proc/{vmm_pid}/pagemap) failed"),
                ) from exc
            raise
        ctypes.set_errno(0)
        pidfd = int(libc.syscall(SYS_PIDFD_OPEN, ctypes.c_int(vmm_pid), ctypes.c_uint(0)))
        if pidfd < 0:
            err = ctypes.get_errno()
            self.close()
            if err == errno.EMFILE:
                raise OSError(err, format_emfile_hint(f"pidfd_open({vmm_pid}) failed"))
            raise OSError(err, f"pidfd_open({vmm_pid}) failed: {os.strerror(err)}")
        self.pidfd = pidfd
        self.prot_cur_bm = (ctypes.c_uint8 * self.bm_bytes)()
        self.prot_prev_bm = (ctypes.c_uint8 * self.bm_bytes)()
        self.prot_epoch = 0
        self.cur_prot_count = 0
        self._prot_lock = threading.Lock()

    def close(self) -> None:
        pm_fd = getattr(self, "pm_fd", -1)
        if pm_fd >= 0:
            self.pm_fd = -1
            try:
                os.close(pm_fd)
            except OSError:
                pass
        pidfd = getattr(self, "pidfd", -1)
        if pidfd >= 0:
            self.pidfd = -1
            try:
                os.close(pidfd)
            except OSError:
                pass

    def __enter__(self) -> HostVMHelper:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def snapshot_present(self) -> tuple[ctypes.Array, int]:
        bm = (ctypes.c_uint8 * self.bm_bytes)()
        if self.pm_fd < 0:
            return bm, 0
        cnt = int(libpm.pm_snapshot_present(
            self.pm_fd, self.z_gpa_lo, self.z_gpa_hi, self.z_hva_lo,
            self.n_zones, ctypes.byref(bm), ctypes.c_uint64(self.max_pfn),
        ))
        return bm, cnt

    def diff_evicted(self, before_bm: ctypes.Array, after_bm: ctypes.Array, advised_bm: ctypes.Array) -> tuple[ctypes.Array, int]:
        max_out = 524288
        out_arr = (ctypes.c_uint32 * max_out)()
        cnt = int(libpm.pm_diff_evicted(
            ctypes.byref(before_bm), ctypes.byref(after_bm), ctypes.byref(advised_bm),
            ctypes.c_uint64(self.max_pfn), out_arr, ctypes.c_uint32(max_out),
        ))
        n_keep = min(cnt, max_out)
        if n_keep <= 0:
            return (ctypes.c_uint32 * 1)(), 0
        if n_keep < max_out:
            compact = (ctypes.c_uint32 * n_keep)()
            ctypes.memmove(compact, out_arr, n_keep * ctypes.sizeof(ctypes.c_uint32))
            return compact, n_keep
        return out_arr, n_keep

    def maybe_rotate_protect(self, call_id: int) -> None:
        epoch = call_id // 30
        with self._prot_lock:
            if epoch > self.prot_epoch:
                self.prot_prev_bm = self.prot_cur_bm
                self.prot_cur_bm = (ctypes.c_uint8 * self.bm_bytes)()
                self.prot_epoch = epoch
                self.cur_prot_count = 0

    def check_refaults(self, pfns_arr: ctypes.Array, n_pfns: int, now_bm: ctypes.Array, mark_protect: bool) -> int:
        n_check = min(int(n_pfns), len(pfns_arr))
        if n_check <= 0:
            return 0
        with self._prot_lock:
            allow_mark = mark_protect and (self.cur_prot_count < 24576)
            prot_cur_bm = self.prot_cur_bm
            new_prot = ctypes.c_uint32(0)
            res = int(libpm.pm_check_refaults(
                pfns_arr, ctypes.c_uint32(n_check), ctypes.byref(now_bm),
                None,
                ctypes.byref(prot_cur_bm) if allow_mark else None,
                ctypes.byref(new_prot),
            ))
            if allow_mark:
                self.cur_prot_count += int(new_prot.value)
        return res

    def filter_and_pageout(
        self, raw_pairs: bytes, n_ranges: int, present_bm: ctypes.Array, use_protect: bool, target_pages: int
    ) -> tuple[dict[str, int], ctypes.Array]:
        advised_bm = (ctypes.c_uint8 * self.bm_bytes)()
        n_ranges = min(int(n_ranges), len(raw_pairs) // 16)
        if n_ranges <= 0 or target_pages <= 0 or self.pidfd < 0:
            return {"advised_pages": 0, "skipped_absent": 0, "skipped_prot": 0, "syscalls": 0, "err": 0}, advised_bm
        buf = (ctypes.c_char * len(raw_pairs)).from_buffer_copy(raw_pairs)
        advised = ctypes.c_uint32(0)
        skip_abs = ctypes.c_uint32(0)
        skip_prot = ctypes.c_uint32(0)
        syscalls = ctypes.c_uint32(0)
        prot_cur_snap: ctypes.Array | None = None
        prot_prev_ref: ctypes.Array | None = None
        if use_protect:
            with self._prot_lock:
                prot_cur_snap = (ctypes.c_uint8 * self.bm_bytes).from_buffer_copy(self.prot_cur_bm)
                prot_prev_ref = self.prot_prev_bm
        pcur = ctypes.byref(prot_cur_snap) if prot_cur_snap is not None else None
        pprev = ctypes.byref(prot_prev_ref) if prot_prev_ref is not None else None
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


class VsockMuxClient:
    """Non-blocking Cloud Hypervisor hybrid-vsock stream owned exclusively by the single epoll loop."""

    def __init__(self, lane: int, sock_path: Path, guest_port: int = VSOCK_PORT) -> None:
        self.lane = lane
        self.sock_path = sock_path
        self.guest_port = guest_port
        self.sock: socket.socket | None = None
        self.rx = bytearray()
        self.tx = bytearray()
        self.binary_state: tuple[str, dict[str, Any], int] | None = None
        self.closed = False

    def connect_blocking(self, timeout_s: float = 25.0, proc: subprocess.Popen | None = None) -> float:
        t0 = time.monotonic()
        deadline = t0 + timeout_s
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"slot-{self.lane} VMM exited during boot rc={proc.returncode}")
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            except OSError as exc:
                if exc.errno == errno.EMFILE:
                    raise OSError(
                        errno.EMFILE,
                        format_emfile_hint(f"slot-{self.lane} vsock socket() failed"),
                    ) from exc
                raise
            s.settimeout(1.5)
            try:
                s.connect(str(self.sock_path))
                s.sendall(f"CONNECT {self.guest_port}\n".encode())
                line = b""
                while not line.endswith(b"\n"):
                    ch = s.recv(1)
                    if not ch:
                        raise RuntimeError("EOF during vsock handshake")
                    line += ch
                if line.startswith(b"OK "):
                    s.setblocking(False)
                    self.sock = s
                    return round(time.monotonic() - t0, 3)
                raise RuntimeError(f"bad vsock handshake: {line!r}")
            except Exception as exc:
                s.close()
                last_err = exc
                time.sleep(0.12)
        raise RuntimeError(f"slot-{self.lane} vsock connect timeout: {last_err}")

    def send_cmd(self, line: bytes) -> bool:
        if self.sock is None or self.closed:
            return False
        self.tx.extend(line)
        return self.flush_tx()

    def flush_tx(self) -> bool:
        if self.sock is None or self.closed:
            return False
        while self.tx:
            try:
                n = self.sock.send(self.tx)
                if n <= 0:
                    self.closed = True
                    return False
                del self.tx[:n]
            except BlockingIOError:
                return True
            except OSError:
                self.closed = True
                return False
        return True

    def read_messages(self) -> list[tuple]:
        """Drain non-blocking socket and return all complete framed messages."""
        if self.sock is None or self.closed:
            return []
        while True:
            try:
                chunk = self.sock.recv(65536)
                if not chunk:
                    self.closed = True
                    break
                self.rx.extend(chunk)
            except BlockingIOError:
                break
            except OSError:
                self.closed = True
                break

        msgs: list[tuple] = []
        while True:
            if self.binary_state is not None:
                kind, meta, need = self.binary_state
                if len(self.rx) < need:
                    break
                payload = bytes(self.rx[:need])
                del self.rx[:need]
                self.binary_state = None
                msgs.append((kind, meta, payload))
                continue

            nl = self.rx.find(b"\n")
            if nl < 0:
                break
            raw_line = bytes(self.rx[:nl]).decode("ascii", errors="replace").strip()
            del self.rx[: nl + 1]
            if not raw_line:
                continue
            parts = raw_line.split()
            tag = parts[0]
            if tag == "EV" and len(parts) >= 4:
                msgs.append(("EV", parts[1], int(parts[2]), int(parts[3])))
            elif tag == "DONE" and len(parts) >= 5:
                msgs.append(("DONE", int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
            elif tag == "DIAG" and len(parts) >= 9:
                msgs.append((
                    "DIAG", int(parts[1]), int(parts[2]), int(parts[3]),
                    int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]), int(parts[8]),
                ))
            elif tag == "HINTS" and len(parts) >= 8:
                n_ranges = int(parts[1])
                meta = {
                    "n_ranges": n_ranges,
                    "pages": int(parts[2]),
                    "t0": int(parts[3]),
                    "t1": int(parts[4]),
                    "t23": int(parts[5]),
                    "t4_prot": int(parts[6]),
                    "scan_us": int(parts[7]),
                }
                need = n_ranges * 16
                if need == 0:
                    msgs.append(("HINTS", meta, b""))
                else:
                    self.binary_state = ("HINTS", meta, need)
            elif tag == "FILE" and len(parts) >= 2:
                flen = int(parts[1])
                if flen < 0:
                    msgs.append(("FILE", {"ok": False, "len": flen}, b""))
                elif flen == 0:
                    msgs.append(("FILE", {"ok": True, "len": 0}, b""))
                else:
                    self.binary_state = ("FILE", {"ok": True, "len": flen}, flen)
            elif tag == "RUN_OK" and len(parts) >= 2:
                msgs.append(("RUN_OK", int(parts[1])))
            elif tag == "PONG" and len(parts) >= 2:
                msgs.append(("PONG", int(parts[1])))
            elif tag == "BYE":
                msgs.append(("BYE",))
        return msgs

    def close(self) -> None:
        self.closed = True
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


def build_replay_script(case: dict[str, Any]) -> str:
    use_testbed = 1 if case.get("tool_environment_override") == "image-testbed" else 0
    has_trace = (Path(case["trace"]) / "trace.jsonl").exists()
    trace_arg = "--trace /tmp/trace.jsonl" if has_trace else ""
    return f"""#!/bin/bash
set -uo pipefail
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
echo $$ > /sys/fs/cgroup/agent-workload/cgroup.procs
chroot /mnt/workload /usr/bin/env ${{oci_env[@]+"${{oci_env[@]}}"}} \\
  PATH="$tool_path" REPLAY_SEARCH_BACKEND=ripgrep HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8 PHASE_ACK_TIMEOUT_S=8 \\
  "$driver_python" /tmp/replay_agentcgroup.py /tmp/tool_calls.json \\
  ${{workdir_args[@]+"${{workdir_args[@]}}"}} --output /out/result.json \\
  --cgroup /sys/fs/cgroup/agent-workload --join-cgroup \\
  --phase-socket /tmp/controller.sock --phase-slow-node 0 \\
  --timing gaps --speed 1 --disable-command-timeouts \\
  --e2e-origin trajectory-loaded {trace_arg}
rc=$?
echo "REPLAY_EXIT=$rc"
exit $rc
"""


def prepare_disks_v34(work_dir: Path, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prepare zero-SSH root overlays + pre-staged workload.ext4 disks (NO scp/ssh needed!)."""
    disks = []
    for i, sp in enumerate(specs):
        sdir = work_dir / f"slot-{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        root_qcow = sdir / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_VSOCK_BASE), str(root_qcow)])
        work_ext4 = None
        if sp["case"] is not None:
            case = sp["case"]
            work_ext4 = sdir / "workload.ext4"
            sh(["cp", "--reflink=auto", "--sparse=always", case["golden"], str(work_ext4)], timeout=300)

            # Pre-stage replay artifacts directly into disposable workload.ext4 (zero SCP/SSH!)
            mnt = sdir / "mnt_stage"
            mnt.mkdir(exist_ok=True)
            sh(["mount", "-o", "loop", str(work_ext4), str(mnt)])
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

            # Evict host page cache so direct=on has zero host double-caching
            fd = os.open(str(work_ext4), os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        disks.append({"dir": sdir, "root": root_qcow, "workload": work_ext4})
    print(f"Prepared {len(disks)} zero-SSH disk sets in {work_dir}", flush=True)
    return disks


def load_specs(mode: str, n_vms: int) -> tuple[list[dict[str, Any]], float]:
    if mode == "scale":
        return [{"role": "scale", "priority": 0, "label": f"scale-vm-{i}", "case": None} for i in range(n_vms)], 0.0
    classic = json.loads(CLASSIC_CASES_JSON.read_text())
    go763 = json.loads(GO763_CASES_JSON.read_text())[0]
    dask, numba, pydicom, streamlink = classic[0], classic[1], classic[2], classic[3]
    if mode == "suiteB1":
        return [
            {"role": "trace", "priority": 0, "label": "dask", "case": dask},
            {"role": "trace", "priority": 0, "label": "numba", "case": numba},
            {"role": "trace", "priority": 0, "label": "pydicom", "case": pydicom},
            {"role": "trace", "priority": 0, "label": "streamlink", "case": streamlink},
        ], 10.0
    if mode == "suiteB2":
        return [
            {"role": "trace", "priority": 0, "label": "pydicom-hiprio", "case": pydicom},
            {"role": "trace", "priority": 1, "label": "pydicom-lowprio", "case": pydicom},
            {"role": "trace", "priority": 1, "label": "dask-lowprio", "case": dask},
            {"role": "trace", "priority": 1, "label": "go763-lowprio", "case": go763},
        ], 0.0
    raise ValueError(f"Unknown mode: {mode}")


def pause_slot(slot: dict[str, Any], now: float) -> bool:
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


def resume_slot(slot: dict[str, Any], now: float) -> bool:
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


def emergency_reclaim_slot(slot: dict[str, Any], need_mib: float) -> dict[str, Any]:
    cg: Path = slot["cg"]
    reclaim_bytes = max(4 * MIB, int(need_mib * 0.78 * MIB))
    try:
        (cg / "memory.reclaim").write_text(str(reclaim_bytes))
    except OSError:
        pass
    return {"emergency": True, "reclaim_mib": round(reclaim_bytes / MIB, 1), "evict_cid": slot["cur_call_id"]}


def apply_host_pageout(slot: dict[str, Any], hmeta: dict[str, Any], raw: bytes, need_mib: float, evict_cid: int) -> dict[str, Any]:
    pm: HostVMHelper = slot["pm"]
    if pm is None or pm.pidfd < 0:
        return {"evict_cid": evict_cid, "exhausted": False}
    need_pages = max(1, int(need_mib * 256))
    before_pres, _ = pm.snapshot_present()
    po, advised_bm = pm.filter_and_pageout(raw, hmeta["n_ranges"], before_pres, True, need_pages)
    meta: dict[str, Any] = {"evict_cid": evict_cid, "exhausted": po["advised_pages"] < 512, **po}
    after_pres, _ = pm.snapshot_present()
    ev_pfns, n_ev = pm.diff_evicted(before_pres, after_pres, advised_bm)
    if n_ev > 0:
        with slot["eval_lock"]:
            slot["pending_batches"].append({"evict_call": evict_cid, "pfns": ev_pfns, "n_evicted": n_ev})
    return meta


def update_refault_protect_on_end(slot: dict[str, Any], cid: int) -> None:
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
            slot["pm"].check_refaults(b["pfns"], b["n_evicted"], now_bm=now_pres, mark_protect=True)
    with slot["eval_lock"]:
        slot["pending_batches"].extend(keep)


def paging_delta(end_stat: dict[str, int], start_stat: dict[str, int]) -> dict[str, int]:
    keys = ("zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")
    return {k: max(0, end_stat.get(k, 0) - start_stat.get(k, 0)) for k in keys}


def run_unified_daemon(args: argparse.Namespace) -> dict[str, Any]:
    specs, rel_interval = load_specs(args.mode, args.n_vms)
    n = len(specs)
    fd_info = ensure_fd_limit(
        n,
        boot_wave_size=1,
        reclaim_workers=4,
        target_nofile=getattr(args, "limit_nofile", None),
        auto_raise=(
            not args.no_auto_raise_nofile
            if hasattr(args, "no_auto_raise_nofile")
            else None
        ),
    )
    print(format_fd_preflight_summary(fd_info), flush=True)
    pool_mib = args.pool_mib
    high_mib = args.high_mib
    zswap_max_mib = args.zswap_max_mib
    tag = args.tag or f"v34-{args.mode}-n{n}"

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
        disks = prepare_disks_v34(work_dir, specs)

    # 1. Load 1x shared read-only FrozenProfile v1.6.3 inside THIS single daemon process!
    shared_profile, prof_info = load_shared_v163_profile(
        DEFAULT_FREEZE, DEFAULT_PRIOR, DEFAULT_CACHE, use_cache=True
    )
    print(f"Loaded 1x shared read-only FrozenProfile v1.6.3: {json.dumps(prof_info)}", flush=True)

    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    configure_zswap(zswap_max_mib > 0, max_pct=20)

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v34-{tag}"
    control_cg = cg_root / "control"
    pre_entered = False
    try:
        self_cg_rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1]
        if self_cg_rel == f"/PhaseTieing-v34-{tag}/control":
            pre_entered = True
    except OSError:
        pass
    if not pre_entered:
        cleanup_cgroup(cg_root)
        cg_root.mkdir()

    slots: list[dict[str, Any]] = []
    reclaim_pool = ThreadPoolExecutor(max_workers=4)
    reclaim_inflight: dict[int, Future] = {}
    selector = selectors.EpollSelector()
    t_series: list[dict[str, Any]] = []

    try:
        pool_bytes = pool_mib * MIB
        high_bytes = high_mib * MIB
        zswap_bytes = zswap_max_mib * MIB
        max_vm_cpu = VM_CPU_BASE + 2 * n - 1
        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text(f"{CONTROL_CPUS},{VM_CPU_BASE}-{max_vm_cpu}")
        (cg_root / "memory.max").write_text(str(pool_bytes))
        (cg_root / "memory.high").write_text(str(high_bytes))
        (cg_root / "memory.swap.max").write_text(str(8 * GIB))
        (cg_root / "memory.zswap.max").write_text(str(zswap_bytes))
        (cg_root / "memory.oom.group").write_text("0")
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

        if not control_cg.exists():
            control_cg.mkdir()
        (control_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (control_cg / "cpuset.cpus").write_text(CONTROL_CPUS)
        (control_cg / "memory.swap.max").write_text(str(8 * GIB))
        if not pre_entered:
            (control_cg / "cgroup.procs").write_text(str(os.getpid()))
        try:
            Path("/proc/self/oom_score_adj").write_text("-1000")
        except OSError:
            pass
        os.sched_setaffinity(0, set(range(32, 36)))

        print(
            f"=== Starting {tag} (mode={args.mode}, n={n}, B_max={pool_mib}M, B_high={high_mib}M, "
            f"zswap={zswap_max_mib}M, guest_ram={args.guest_ram_mib}M, ZERO-SSH virtio-vsock) ===",
            flush=True,
        )

        # 2. Launch all N VMs with ZERO TAP / ZERO dnsmasq / ZERO SSH (only --vsock!)
        t_boot_start = time.monotonic()
        for i, sp in enumerate(specs):
            cpu_lo = VM_CPU_BASE + 2 * i
            cpu_hi = cpu_lo + 1
            sdir = disks[i]["dir"]
            vm_cg = cg_root / f"slot-{i}"
            vm_cg.mkdir()
            (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
            (vm_cg / "cpuset.cpus").write_text(f"{cpu_lo}-{cpu_hi}")
            (vm_cg / "memory.max").write_text("max")
            (vm_cg / "memory.swap.max").write_text(str(8 * GIB))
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
            slots.append({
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
                "pred_slot": SandboxPredictorSlot(f"slot-{i}", phase_source="agent" if sp["role"] == "trace" else "autonomous"),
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
            })

        # Connect all N VMs over virtio-vsock and register in ONE single epoll selector!
        for s in slots:
            conn_s = s["mux"].connect_blocking(timeout_s=35.0, proc=s["proc"])
            zones, max_pfn = discover_gpa_hva_zones(s["proc"].pid, s["vm_log_path"])
            s["pm"] = HostVMHelper(s["proc"].pid, zones, max_pfn)
            selector.register(s["mux"].sock, selectors.EVENT_READ, data=s)
            s["state"] = "WAIT"
            s["wait_since"] = time.monotonic()

            # Initial pre-release idle trim (same as v3.3, keeping parent well below B_high even at N=14!)
            cs0 = read_cg_summary(s["cg"])
            sh0 = cs0["stat"]["shmem"] / MIB
            if sh0 > args.wait_target_mib:
                emergency_reclaim_slot(s, sh0 - args.wait_target_mib)
            cg_now = read_cg_summary(s["cg"])
            p_now = read_cg_summary(cg_root)
            print(
                f"  [vsock-ready] slot-{s['lane']:2d} ({s['spec']['label']}, {conn_s:.2f}s): "
                f"cur={cg_now['current_bytes']/MIB:5.1f}M (shmem={cg_now['stat']['shmem']/MIB:5.1f}M) | "
                f"parent={p_now['current_bytes']/MIB:6.1f}M",
                flush=True,
            )

        boot_elapsed = round(time.monotonic() - t_boot_start, 2)
        malloc_trim_now()
        ctrl_mem_boot = read_cg_summary(control_cg)
        self_mem_boot = self_memory_mib()
        print(
            f"All {n}/{n} VMs vsock-ready in {boot_elapsed}s! "
            f"Control leaf cur={ctrl_mem_boot['current_bytes']/MIB:.1f}M peak={ctrl_mem_boot['peak_bytes']/MIB:.1f}M "
            f"(daemon RSS={self_mem_boot['Rss']:.1f}M, PSS={self_mem_boot['Pss']:.1f}M, procs=1)",
            flush=True,
        )

        # 3. Single Unified Epoll Event Loop (handles BOTH scale mode AND real SWE suiteB1/B2!)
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
        scale_phase_done = False
        scale_ctrl_cg_snap = read_cg_summary(control_cg)
        scale_self_mem_snap = self_memory_mib()
        if args.mode == "scale":
            for s in slots:
                s["pred_slot"].phase_source = "agent"
                s["pred_slot"].intervals = None

        # Snapshot initial control-plane process count
        ctrl_procs_list = [int(x) for x in (control_cg / "cgroup.procs").read_text().split() if x.isdigit()]
        open_fds_steady = max(0, count_open_fds())

        while not all(s["retired"] for s in slots):
            now = time.monotonic()
            elapsed = now - t_batch_start

            # Adaptive epoll wait: 250ms calm (instant <0.05ms wakeup on vsock push!) vs 50ms under pressure
            tick_interval = 0.05 if (in_congestion or parent_ratio_high >= 0.80) else 0.25
            wait_s = max(0.005, min(tick_interval, (last_control_tick_t + tick_interval) - now))
            ready = selector.select(timeout=wait_s)
            now = time.monotonic()
            elapsed = now - t_batch_start

            hiprio_just_started = False

            # (1) Drain ALL incoming virtio-vsock events/responses immediately via epoll!
            if ready:
                epoll_wakeups += 1
                for key, _evmask in ready:
                    s = key.data
                    msgs = s["mux"].read_messages()
                    for m in msgs:
                        mtype = m[0]
                        if mtype == "EV":
                            _, ev_type, cid, g_mono_ns = m
                            s["n_ev_rx"] += 1
                            s["pred_slot"].feed_vsock_phase_event(ev_type, cid, g_mono_ns / 1e9)
                            cs_tmp = read_cg_summary(s["cg"])
                            faults_now = cs_tmp["stat"]["zswpin"] + cs_tmp["stat"]["pswpin"]
                            if ev_type == "START":
                                s["cur_call_id"] = cid
                                s["state"] = "ACTIVE"
                                s["wait_exhausted_cid"] = -1
                                if s["priority"] == 0:
                                    hiprio_just_started = True
                                if cid >= 2:
                                    s["active_wfb"] = {"cid": cid, "t0": now, "faults0": s["faults_last_wait"], "done": False}
                            elif ev_type == "END":
                                s["cur_call_id"] = cid
                                s["state"] = "WAIT"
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
                            if args.mode == "scale" and s["n_diag_rx"] == 1:
                                s["pred_slot"].feed_vsock_phase_event("START", 1, g_ns / 1e9)
                            elif args.mode == "scale" and s["n_diag_rx"] == 3:
                                s["pred_slot"].feed_vsock_phase_event("END", 1, g_ns / 1e9)
                            s["pred_slot"].feed_vsock_diag(
                                g_ns / 1e9, wl_mem, wl_cpu, wl_anon, wl_file, wl_pids, p_state
                            )
                            s["pred_slot"].step_predict(shared_profile)
                        elif mtype == "HINTS":
                            _, hmeta, raw_bytes = m
                            s["scan_inflight"] = False
                            s["n_scan_rx"] += 1
                            if not s["done"] and not s["retired"] and s["spec"]["role"] == "trace":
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
                                print(
                                    f"  [done]    t={elapsed:6.1f}s slot-{s['lane']} ({s['spec']['label']}) "
                                    f"rc={s['returncode']} e2e={e2e}s guest_oom={s['guest_oom_kill']} "
                                    f"paused={s['pause_count']}x/{s['paused_total_s']:.2f}s preds={s['pred_slot'].n_preds}",
                                    flush=True,
                                )
                        elif mtype == "BYE":
                            pass

                    if s["mux"].closed:
                        try:
                            selector.unregister(key.fileobj)
                        except Exception:
                            pass
                        s["mux"].close()

            # Immediate preemptive pause if High-Priority VM just woke up on epoll under high occupancy!
            if hiprio_just_started and parent_ratio_high >= 0.80:
                live_slots = [x for x in slots if not x["retired"] and not x["done"] and not x["replay_finishing"]]
                for v in live_slots:
                    if v["state"] == "ACTIVE" and not v["paused"] and v["priority"] > 0:
                        pause_slot(v, now)

            # (2) Release scheduled VMs (via pure virtio-vsock RUN command — ZERO SSH!)
            if args.mode == "scale":
                if not scale_phase_done and elapsed >= args.scale_duration_s:
                    scale_phase_done = True
                    # Snapshot steady-state control-plane metrics BEFORE shutting down VMs!
                    scale_ctrl_cg_snap = read_cg_summary(control_cg)
                    scale_self_mem_snap = self_memory_mib()
                    open_fds_steady = max(0, count_open_fds())
                    ctrl_procs_list = [int(x) for x in (control_cg / "cgroup.procs").read_text().split() if x.isdigit()]
                    for s in slots:
                        s["done"] = True
                        s["done_offset_s"] = round(elapsed, 3)
                        s["poweroff_sent"] = True
                        s["mux"].send_cmd(b"POWEROFF\n")
            else:
                while next_release_idx < n and elapsed >= next_release_idx * rel_interval:
                    s = slots[next_release_idx]
                    s["released"] = True
                    s["state"] = "ACTIVE"
                    s["paging_at_release"] = read_cg_summary(s["cg"])["stat"]
                    s["mux"].send_cmd(b"RUN /mnt/workload/tmp/replay_v34.sh\n")
                    print(f"  [release] t={elapsed:6.1f}s slot-{s['lane']} ({s['spec']['label']}) started via vsock RUN", flush=True)
                    next_release_idx += 1

            # Check whether it is time for periodic control-plane governance tick
            if not hiprio_just_started and (now - last_control_tick_t) < tick_interval:
                continue
            dt = max(1e-3, now - prev_loop_t)
            prev_loop_t = now
            last_control_tick_t = now

            # (3) Check completions, VMM crashes/exits, and retirements
            for s in slots:
                if s["replay_finishing"] and s["paused"]:
                    resume_slot(s, now)
                if not s["done"] and s["proc"].poll() is not None:
                    s["done"] = True
                    s["done_offset_s"] = round(elapsed, 3)
                    s["returncode"] = s["proc"].returncode
                if s["done"] and not s["retired"]:
                    if s["proc"].poll() is None:
                        if elapsed - s["done_offset_s"] > 10.0:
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

            # (4) Periodic virtio-vsock DIAG (4 Hz / 0.25s matching legacy lean_host_monitor cadence -> live v1.6.3 forecasts!)
            diag_period = 0.25
            for s in slots:
                if s["retired"] or s["done"] or s["paused"] or s["mux"].closed:
                    continue
                if not s["diag_inflight"] and (now - s["last_diag_t"]) >= diag_period:
                    s["diag_inflight"] = True
                    s["last_diag_t"] = now
                    s["diag_sent_ns"] = time.perf_counter_ns()
                    s["mux"].send_cmd(b"DIAG\n")
                if args.mode == "scale" and not s["scan_inflight"] and (now - s["last_evict_t"]) >= 5.0:
                    s["scan_inflight"] = True
                    s["last_evict_t"] = now
                    s["mux"].send_cmd(b"SCAN v32 65536\n")

            # (5) Read parent & slot cgroups + gated-PSI congestion detector (identical to frozen v3.3!)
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
                if s["active_wfb"] is not None and not s["active_wfb"]["done"] and (now - s["active_wfb"]["t0"]) >= 1.0:
                    faults_now = cs["stat"]["zswpin"] + cs["stat"]["pswpin"]
                    s["wfb_list"].append(max(0, faults_now - s["active_wfb"]["faults0"]))
                    s["active_wfb"]["done"] = True

            # (6) v3.3 Congestion Governance Engine (for real trace modes)
            if args.mode != "scale":
                live_slots = [s for s in slots if not s["retired"] and not s["done"] and not s["replay_finishing"]]
                active_running = [s for s in live_slots if s["state"] == "ACTIVE" and not s["paused"]]
                paused_slots = [s for s in live_slots if s["paused"]]
                hiprio_active = [s for s in live_slots if s["priority"] == 0 and s["state"] == "ACTIVE"]

                if in_congestion or parent_ratio_high >= 0.85:
                    min_active_prio = min((s["priority"] for s in active_running), default=99)
                    # B1: Priority-Gated Wait-Peer Emergency Donation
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
                                    emergency_reclaim_slot, w, max(64.0, sh_w - 64.0)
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
                        if cs_p and cs_p["current_bytes"] > 192 * MIB and (fut is None or fut.done()) and (now - pslot["last_evict_t"]) >= 0.35:
                            pslot["last_evict_t"] = now
                            reclaim_inflight[pslot["lane"]] = reclaim_pool.submit(
                                emergency_reclaim_slot, pslot, min(384.0, (cs_p["current_bytes"] / MIB) - 128.0)
                            )

                # Instant resume on congestion clear OR anti-starvation cap (2.0s)
                paused_slots = [s for s in live_slots if s["paused"]]
                if paused_slots:
                    if not in_congestion and parent_ratio_high < 0.85 and not (hiprio_active and parent_ratio_high >= 0.80):
                        ordered_p = sorted(paused_slots, key=lambda x: x["pause_started_t"])
                        resume_slot(ordered_p[0], now)
                    else:
                        for pslot in paused_slots:
                            if (now - pslot["pause_started_t"]) >= 2.0:
                                resume_slot(pslot, now)

                # (7) v3.2 Per-Slot Controls (memory.low + WAIT semantic vsock SCAN -> Host pageout)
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
                        if hiprio_running:
                            low_val = min(2560 * MIB, int(0.75 * high_bytes / len(hiprio_running))) if s["priority"] == 0 else 0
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
                            and not s["scan_inflight"]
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
                            s["scan_inflight"] = True
                            s["scan_req_need_mib"] = need_mib
                            s["scan_req_cid"] = s["cur_call_id"]
                            s["mux"].send_cmd(b"SCAN v32 524288\n")

            # (8) Periodic telemetry & NUMA N2 == 0 check
            if now - last_log_t >= 2.0:
                for s in slots:
                    if not s["retired"] and not s["done"] and s["proc"].poll() is None:
                        nm = vmm_numa_mib(s["proc"].pid)
                        s["numa_n2_peak_mib"] = max(s["numa_n2_peak_mib"], nm.get("N2", 0.0))
                ctrl_snap = read_cg_summary(control_cg)
                t_series.append({
                    "t_s": round(elapsed, 2),
                    "parent_cur_mib": round(parent_stat["current_bytes"] / MIB, 1),
                    "ctrl_cur_mib": round(ctrl_snap["current_bytes"] / MIB, 1),
                    "parent_zswap_mib": round(parent_stat["zswap_current_bytes"] / MIB, 1),
                    "parent_swap_mib": round(parent_stat["swap_current_bytes"] / MIB, 1),
                    "high_ev": cur_high_ev,
                    "in_congestion": in_congestion,
                    "paused_lanes": [s["lane"] for s in slots if s["paused"]],
                })
                if int(elapsed) % 20 < 2 or args.mode == "scale":
                    p_cnt = sum(1 for s in slots if s["paused"])
                    a_cnt = sum(1 for s in slots if not s["retired"] and not s["done"] and s["state"] == "ACTIVE" and not s["paused"])
                    tot_preds = sum(s["pred_slot"].n_preds for s in slots)
                    print(
                        f"  [t={elapsed:5.0f}s] parent={parent_stat['current_bytes']/MIB:6.1f}/{pool_mib}M "
                        f"ctrl={ctrl_snap['current_bytes']/MIB:5.1f}M "
                        f"(zsw={parent_stat['zswap_current_bytes']/MIB:5.1f}M, sw={parent_stat['swap_current_bytes']/MIB:6.1f}M, "
                        f"hi={cur_high_ev}, oom={parent_stat['events'].get('oom_kill',0)}, act={a_cnt}, paused={p_cnt}, "
                        f"don={wait_donations_total}, preds={tot_preds})",
                        flush=True,
                    )
                last_log_t = now

        # 4. Collect final summary
        batch_s = round(time.monotonic() - t_batch_start, 3)
        final_parent = read_cg_summary(cg_root)
        ctrl_final = read_cg_summary(control_cg)
        ctrl_cg_cpu_s = round(max(0, ctrl_final["cpu_usage_usec"] - ctrl_cpu_start) / 1e6, 3)
        daemon_cpu_s = round((time.process_time_ns() - daemon_proc_cpu_start) / 1e9, 3)
        main_epoll_cpu_s = round((time.thread_time_ns() - main_thread_cpu_start) / 1e9, 3)
        self_mem_final = self_memory_mib()

        if args.mode == "scale":
            ctrl_steady_mib = round(scale_ctrl_cg_snap["current_bytes"] / MIB, 2)
            ctrl_peak_mib = round(scale_ctrl_cg_snap["peak_bytes"] / MIB, 2)
            self_steady = scale_self_mem_snap
        else:
            ctrl_steady_mib = round(ctrl_final["current_bytes"] / MIB, 2)
            ctrl_peak_mib = round(ctrl_final["peak_bytes"] / MIB, 2)
            self_steady = self_mem_final

        slot_scores = []
        tot_zout = tot_zin = tot_zwb = tot_pout = tot_pin = 0
        all_diag_rtts: list[float] = []
        for s in slots:
            res = s["result"] or {}
            p99 = res.get("tool_p99_s")
            p50 = res.get("tool_p50_s")
            slot_cg_final = read_cg_summary(s["cg"])
            traj_pg = paging_delta(s["paging_at_done"] or slot_cg_final["stat"], s["paging_at_release"] or {})
            tot_zout += traj_pg["zswpout"]
            tot_zin += traj_pg["zswpin"]
            tot_zwb += traj_pg["zswpwb"]
            tot_pout += traj_pg["pswpout"]
            tot_pin += traj_pg["pswpin"]
            all_diag_rtts.extend(s["diag_rtt_ms"])
            wfb = s["wfb_list"]
            slot_scores.append({
                "lane": s["lane"],
                "label": s["spec"]["label"],
                "role": s["spec"]["role"],
                "priority": s["priority"],
                "returncode": s["returncode"],
                "e2e_s": res.get("e2e_s"),
                "tool_p50_s": round(p50, 4) if p50 is not None else None,
                "tool_p99_s": round(p99, 4) if p99 is not None else None,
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
                "mean_pause_api_ms": round(statistics.mean(s["pause_api_ms_list"]), 2) if s["pause_api_ms_list"] else None,
                "donation_count": s["donation_count"],
                "n_ev_rx": s["n_ev_rx"],
                "n_scan_rx": s["n_scan_rx"],
                "n_diag_rx": s["n_diag_rx"],
                "n_preds": s["pred_slot"].n_preds,
                "diag_rtt_p50_ms": round(statistics.median(s["diag_rtt_ms"]), 4) if s["diag_rtt_ms"] else None,
                "numa_n2_cxl_peak_mib": s["numa_n2_peak_mib"],
            })

        tot_pouts = tot_zout + tot_pout
        tot_pins = tot_zin + tot_pin
        rwr = round(tot_pins / tot_pouts, 4) if tot_pouts > 0 else 0.0
        trace_slots = [r for r in slot_scores if r["role"] == "trace"]
        e2es = [r["e2e_s"] for r in trace_slots if r["e2e_s"] is not None]
        p99s = [r["tool_p99_s"] for r in trace_slots if r["tool_p99_s"] is not None]
        if args.mode == "scale":
            all_ok = all(r["n_diag_rx"] >= 10 and r["n_scan_rx"] >= 1 and r["slot_host_oom_kill"] == 0 for r in slot_scores)
        else:
            all_ok = all(r["returncode"] == 0 and r["e2e_s"] is not None for r in slot_scores)

        summary = {
            "tag": tag,
            "mode": args.mode,
            "n_vms": n,
            "pool_mib": pool_mib,
            "high_mib": high_mib,
            "guard_mib": pool_mib - high_mib,
            "zswap_max_mib": zswap_max_mib,
            "guest_ram_mib": args.guest_ram_mib,
            "transport": "virtio-vsock (zero-SSH, zero-TAP, zero-dnsmasq)",
            "shared_predictor": prof_info,
            "boot_all_ready_s": boot_elapsed,
            "batch_s": batch_s,
            "all_ok": all_ok,
            "control_plane": {
                "host_ctrl_processes": len(ctrl_procs_list),
                "ssh_processes": 0,
                "dnsmasq_processes": 0,
                "profile_worker_processes": 0,
                "open_fds_steady": open_fds_steady,
                "rlimit_nofile_soft": fd_info["effective_soft"],
                "rlimit_nofile_hard": fd_info["effective_hard"],
                "estimated_required_fds": fd_info["required_fds"],
                "control_cg_steady_mib": ctrl_steady_mib,
                "control_cg_peak_mib": ctrl_peak_mib,
                "daemon_smaps_steady_mib": self_steady,
                "main_epoll_ctrl_cpu_s": main_epoll_cpu_s,
                "daemon_cpu_s": daemon_cpu_s,
                "control_cg_total_cpu_s": ctrl_cg_cpu_s,
                "epoll_wakeups": epoll_wakeups,
                "total_predictions_computed": sum(r["n_preds"] for r in slot_scores),
                "total_diag_rpcs": sum(r["n_diag_rx"] for r in slot_scores),
                "total_scan_rpcs": sum(r["n_scan_rx"] for r in slot_scores),
                "vsock_diag_rtt_p50_ms": round(statistics.median(all_diag_rtts), 4) if all_diag_rtts else None,
                "vsock_diag_rtt_p99_ms": round(sorted(all_diag_rtts)[min(len(all_diag_rtts) - 1, int(len(all_diag_rtts) * 0.99))], 4) if all_diag_rtts else None,
            },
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
            "slots": slot_scores,
        }
        (V34_DIR / f"{tag}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (V34_DIR / f"{tag}-timeseries.json").write_text(json.dumps(t_series) + "\n")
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
        print("Must run as root via sudo -n /var/tmp/.../python", file=sys.stderr)
        return 2
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("scale", "suiteB1", "suiteB2"), required=True)
    p.add_argument("--n-vms", type=int, default=4)
    p.add_argument("--scale-duration-s", type=float, default=22.0)
    p.add_argument("--pool-mib", type=int, default=4096)
    p.add_argument("--high-mib", type=int, default=3584)
    p.add_argument("--zswap-max-mib", type=int, default=128)
    p.add_argument("--wait-target-mib", type=int, default=128)
    p.add_argument("--guest-ram-mib", type=int, default=6144)
    p.add_argument("--prepared-work-dir", type=str, default="")
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--limit-nofile", type=int, default=default_target_nofile())
    p.add_argument("--no-auto-raise-nofile", action="store_true", default=not default_auto_raise_nofile())
    args = p.parse_args()
    V34_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    try:
        run_unified_daemon(args)
    except InsufficientFDLimitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
