#!/usr/bin/env python3
"""v3.2 Experiment 1: Verify exact GPA->HVA translation, selective process_madvise(MADV_PAGEOUT)
on Cloud Hypervisor memfd:ch_ram, and Guest kpageflags/kpagecgroup scan overhead."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

MIB = 1 << 20
GIB = 1 << 30
PAGE = 4096

SYS_PIDFD_OPEN = 434
SYS_PROCESS_MADVISE = 440
MADV_COLD = 20
MADV_PAGEOUT = 21

OUT = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传")
WORK = Path("/var/tmp/geerties-pt-v32-prim")
CGROUP_ROOT = Path("/sys/fs/cgroup/PhaseTieing-v32-prim-probe")

CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = Path("/r0/home/geerties/HW/report/261120_PhaseTiering_v1.5.2_SSD/evidence/vmlinux.bin")
ROOT_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
BALLOON_KO = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts/vmm-v77-hardware-ssd/demeter_balloon.ko")

HOST_NODE = 1
HOST_CPUS = "36-37"
NET_LANE = 15
SUBNET = 92 + NET_LANE
HOST_IP = f"192.168.{SUBNET}.1"
GUEST_IP = f"192.168.{SUBNET}.100"
TAP = f"demeter{NET_LANE}"
MAC = f"2e:89:a8:e4:93:{NET_LANE:02x}"

CMDLINE = (
    "root=/dev/vda2 rw console=ttyS0 modprobe.blacklist=virtio_balloon "
    "transparent_hugepage=never cgroup_no_v1=all sysctl.vm.mem_profiling=never "
    "swiotlb=1024 dhash_entries=131072 ihash_entries=65536 "
    "thash_entries=8192 uhash_entries=512 coherent_pool=128K"
)

GUEST_SCRIPT = r'''#!/usr/bin/env python3
"""Allocate two 128 MiB buffers (COLD & HOT), export their exact Guest GPA ranges,
measure /proc/kpageflags + /proc/kpagecgroup scan speed, and time selective touch."""
import ctypes, json, mmap, os, struct, time
from pathlib import Path

MIB = 1 << 20
PAGE = 4096
BUF_MIB = 128
N_PAGES = BUF_MIB * 256

def alloc_realistic(mib: int, tag: bytes):
    # mmap anonymous private region aligned to 4 KiB
    size = mib * MIB
    mm = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    pat = ((tag + b"_phasetiering_v32_semantic_hint_payload_pattern_") * 100)[:PAGE]
    seed = os.urandom(PAGE)
    mv = memoryview(mm)
    for p in range(mib * 256):
        off = p * PAGE
        if p & 1:
            mv[off:off+2560] = pat[:2560]
            mv[off+2560:off+PAGE] = seed[:1536]
        else:
            mv[off:off+PAGE] = pat
        mv[off:off+8] = p.to_bytes(8, "little")
    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    return mm, addr, size

def va_to_gpa_ranges(addr: int, size: int) -> tuple[list[list[int]], int]:
    n = size // PAGE
    start_vpn = addr >> 12
    with open("/proc/self/pagemap", "rb") as f:
        f.seek(start_vpn * 8)
        raw = f.read(n * 8)
    entries = struct.unpack(f"<{n}Q", raw)
    pfns = []
    for e in entries:
        if (e >> 63) & 1:  # present
            pfns.append(e & ((1 << 55) - 1))
    pfns.sort()
    ranges = []
    for pfn in pfns:
        gpa = pfn << 12
        if ranges and ranges[-1][0] + ranges[-1][1] == gpa:
            ranges[-1][1] += PAGE
        else:
            ranges.append([gpa, PAGE])
    return ranges, len(pfns)

def scan_kpage_breakdown():
    # Parse /proc/iomem for System RAM ranges and scan /proc/kpageflags + /proc/kpagecgroup
    t0 = time.monotonic()
    ram_ranges = []
    for line in Path("/proc/iomem").read_text().splitlines():
        if line.endswith(": System RAM"):
            lo, hi = [int(x, 16) for x in line.split()[0].split("-")]
            ram_ranges.append((lo >> 12, (hi + 1) >> 12))
    # Bit masks from linux/kernel-page-flags.h
    KPF_REFERENCED = 1 << 2
    KPF_UPTODATE   = 1 << 3
    KPF_LRU        = 1 << 5
    KPF_ACTIVE     = 1 << 6
    KPF_SLAB       = 1 << 7
    KPF_BUDDY      = 1 << 10
    KPF_MMAP       = 1 << 11
    KPF_ANON       = 1 << 12
    KPF_NOPAGE     = 1 << 20

    counts = {"total_pfns": 0, "buddy_free": 0, "slab": 0, "anon_active": 0, "anon_inactive": 0,
              "file_active": 0, "file_inactive": 0, "other_kernel": 0, "workload_cg_pages": 0}
    wl_ino = os.stat("/sys/fs/cgroup/agent-workload").st_ino if Path("/sys/fs/cgroup/agent-workload").exists() else -1
    has_kpageflags = Path("/proc/kpageflags").exists()
    has_kpagecgroup = Path("/proc/kpagecgroup").exists()
    if has_kpageflags and has_kpagecgroup:
        with open("/proc/kpageflags", "rb") as ff, open("/proc/kpagecgroup", "rb") as fc:
            # Scan in 64K-PFN chunks (256 MiB physical RAM per chunk)
            chunk = 65536
            for p_lo, p_hi in ram_ranges:
                cur = p_lo
                while cur < p_hi:
                    cnt = min(chunk, p_hi - cur)
                    ff.seek(cur * 8)
                    fc.seek(cur * 8)
                    bf = ff.read(cnt * 8)
                    bc = fc.read(cnt * 8)
                    actual = min(len(bf), len(bc)) // 8
                    if actual == 0:
                        break
                    counts["total_pfns"] += actual
                    # Sample every 16th page in pure Python for fast probe timing; full scan will be in C
                    flags = struct.unpack_from(f"<{actual}Q", bf)
                    cgs = struct.unpack_from(f"<{actual}Q", bc)
                    for i in range(0, actual, 16):
                        fl = flags[i]
                        if fl & KPF_NOPAGE:
                            continue
                        if cgs[i] == wl_ino:
                            counts["workload_cg_pages"] += 16
                        if fl & KPF_BUDDY:
                            counts["buddy_free"] += 16
                        elif fl & KPF_SLAB:
                            counts["slab"] += 16
                        elif fl & KPF_ANON:
                            if fl & (KPF_ACTIVE | KPF_REFERENCED):
                                counts["anon_active"] += 16
                            else:
                                counts["anon_inactive"] += 16
                        elif fl & KPF_LRU:
                            if fl & (KPF_ACTIVE | KPF_REFERENCED):
                                counts["file_active"] += 16
                            else:
                                counts["file_inactive"] += 16
                        else:
                            counts["other_kernel"] += 16
                    cur += cnt
    return {
        "has_kpageflags": has_kpageflags,
        "has_kpagecgroup": has_kpagecgroup,
        "ram_pfn_ranges": ram_ranges,
        "workload_cg_ino": wl_ino,
        "scan_sampled_s": round(time.monotonic() - t0, 4),
        "breakdown_mib": {k: round(v * 4 / 1024, 2) for k, v in counts.items() if k != "total_pfns"},
    }

def touch_all(mm) -> tuple[float, int]:
    t0 = time.monotonic()
    mv = memoryview(mm)
    acc = 0
    for p in range(N_PAGES):
        off = p * PAGE
        b = mv[off]
        acc ^= b
        mv[off] = (b + 1) & 0xFF
    return round(time.monotonic() - t0, 4), acc

# Join agent-workload cgroup so kpagecgroup test sees our pages!
Path("/sys/fs/cgroup/agent-workload").mkdir(exist_ok=True)
Path("/sys/fs/cgroup/agent-workload/cgroup.procs").write_text(str(os.getpid()))

buf_cold, addr_cold, size_cold = alloc_realistic(BUF_MIB, b"COLD")
buf_hot, addr_hot, size_hot = alloc_realistic(BUF_MIB, b"HOT_")

cold_ranges, cold_present = va_to_gpa_ranges(addr_cold, size_cold)
hot_ranges, hot_present = va_to_gpa_ranges(addr_hot, size_hot)
kpage_info = scan_kpage_breakdown()

meta = {
    "pid": os.getpid(),
    "cold_present_pages": cold_present,
    "cold_range_count": len(cold_ranges),
    "cold_ranges": cold_ranges,
    "hot_present_pages": hot_present,
    "hot_range_count": len(hot_ranges),
    "hot_ranges": hot_ranges,
    "kpage_info": kpage_info,
}
Path("/tmp/v32_meta.json").write_text(json.dumps(meta))
Path("/tmp/v32_ready").write_text("1")

# Phase 1: Wait for Host to selectively MADV_PAGEOUT ONLY BUF_COLD
while not Path("/tmp/v32_touch_hot").exists():
    time.sleep(0.05)
hot_s, hot_acc = touch_all(buf_hot)
Path("/tmp/v32_hot_done.json").write_text(json.dumps({"touch_hot_s": hot_s, "acc": hot_acc}))

# Phase 2: Wait for Host signal to touch BUF_COLD
while not Path("/tmp/v32_touch_cold").exists():
    time.sleep(0.05)
cold_s, cold_acc = touch_all(buf_cold)
Path("/tmp/v32_cold_done.json").write_text(json.dumps({"touch_cold_s": cold_s, "acc": cold_acc}))

while not Path("/tmp/v32_stop").exists():
    time.sleep(0.1)
'''


class Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


libc = ctypes.CDLL(None, use_errno=True)


def host_process_madvise(pid: int, hva_ranges: list[tuple[int, int]], advice: int) -> dict:
    t0 = time.monotonic()
    pidfd = libc.syscall(SYS_PIDFD_OPEN, ctypes.c_int(pid), ctypes.c_uint(0))
    if pidfd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"pidfd_open({pid}) failed: {os.strerror(err)}")
    total_requested = sum(length for _, length in hva_ranges)
    total_advised = 0
    syscalls = 0
    errors = []
    try:
        # Process in batches of up to 1024 iovecs (UIO_MAXIOV)
        batch_size = 1024
        for off in range(0, len(hva_ranges), batch_size):
            batch = hva_ranges[off:off + batch_size]
            arr = (Iovec * len(batch))(*[Iovec(ctypes.c_void_p(addr), ctypes.c_size_t(ln)) for addr, ln in batch])
            rc = libc.syscall(
                SYS_PROCESS_MADVISE,
                ctypes.c_int(pidfd),
                ctypes.byref(arr),
                ctypes.c_size_t(len(batch)),
                ctypes.c_int(advice),
                ctypes.c_uint(0),
            )
            syscalls += 1
            if rc < 0:
                err = ctypes.get_errno()
                errors.append({"batch": syscalls, "errno": err, "msg": os.strerror(err)})
            else:
                total_advised += int(rc)
    finally:
        os.close(pidfd)
    return {
        "advice": advice,
        "ranges_in": len(hva_ranges),
        "syscalls": syscalls,
        "requested_mib": round(total_requested / MIB, 2),
        "advised_mib": round(total_advised / MIB, 2),
        "elapsed_s": round(time.monotonic() - t0, 4),
        "errors": errors,
    }


def build_gpa_to_hva_map(vmm_pid: int, vm_log_text: str) -> list[tuple[int, int, int]]:
    """Build [(gpa_start, gpa_end, hva_base), ...] from SRAT zones + /proc/<pid>/maps memfd:ch_ram."""
    srat = [(int(lo, 16), int(hi, 16) + 1) for lo, hi in re.findall(r"SRAT: Node \d+ PXM \d+ \[mem 0x([0-9a-f]+)-0x([0-9a-f]+)\]", vm_log_text)]
    memfds = []
    for line in (Path("/proc") / str(vmm_pid) / "maps").read_text().splitlines():
        if re.search(r"/memfd:ch_ram(?: \(deleted\))?$", line.strip()):
            parts = line.split()
            span = parts[0]
            inode = int(parts[4])
            h_lo, h_hi = [int(x, 16) for x in span.split("-")]
            memfds.append((h_lo, h_hi, h_hi - h_lo, inode))
    memfds.sort(key=lambda x: x[3])
    if len(srat) != len(memfds):
        raise RuntimeError(f"Zone mismatch: srat={srat} memfds={memfds}")
    mapping = []
    for (g_lo, g_hi), (h_lo, h_hi, h_sz, _) in zip(srat, memfds):
        if (g_hi - g_lo) != h_sz:
            raise RuntimeError(f"Size mismatch: gpa={(g_hi-g_lo)} vs hva={h_sz}")
        mapping.append((g_lo, g_hi, h_lo))
    return mapping


def translate_gpa_ranges(gpa_ranges: list[list[int]], mapping: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    hvas = []
    for gpa, length in gpa_ranges:
        end = gpa + length
        for g_lo, g_hi, h_lo in mapping:
            if gpa >= g_lo and end <= g_hi:
                hva = h_lo + (gpa - g_lo)
                if hvas and hvas[-1][0] + hvas[-1][1] == hva:
                    hvas[-1] = (hvas[-1][0], hvas[-1][1] + length)
                else:
                    hvas.append((hva, length))
                break
        else:
            raise RuntimeError(f"GPA range [{hex(gpa)}, {hex(end)}) not found in mapping {mapping}")
    return hvas


def sh(cmd: list[str], check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(remote: str, timeout: int = 45) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10", "-o", "BatchMode=yes",
        f"clear@{GUEST_IP}", remote,
    ], check=False, timeout=timeout)


def scp_to(local: Path, remote: str) -> None:
    sh([
        "scp", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10", str(local), f"clear@{GUEST_IP}:{remote}",
    ], check=True, timeout=45)


def read_cg(cg: Path) -> dict:
    stat = {}
    for line in (cg / "memory.stat").read_text().splitlines():
        p = line.split()
        if len(p) == 2 and p[1].isdigit():
            stat[p[0]] = int(p[1])
    return {
        "current_mib": round(int((cg / "memory.current").read_text()) / MIB, 2),
        "zswap_mib": round(int((cg / "memory.zswap.current").read_text()) / MIB, 2),
        "swap_mib": round(int((cg / "memory.swap.current").read_text()) / MIB, 2),
        "zswpout": stat.get("zswpout", 0),
        "zswpin": stat.get("zswpin", 0),
        "pswpout": stat.get("pswpout", 0),
        "pswpin": stat.get("pswpin", 0),
    }


def cleanup_cgroup(root: Path) -> None:
    if not root.exists():
        return
    try:
        (root / "cgroup.kill").write_text("1")
    except OSError:
        pass
    time.sleep(0.3)
    for child in sorted(root.iterdir(), reverse=True):
        if child.is_dir():
            for _ in range(30):
                try:
                    child.rmdir()
                    break
                except OSError:
                    time.sleep(0.1)
    for _ in range(30):
        try:
            root.rmdir()
            break
        except OSError:
            time.sleep(0.1)


def main() -> int:
    if os.geteuid() != 0:
        print("Must run as root", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    (zp / "compressor").write_text("zstd")
    (zp / "max_pool_percent").write_text("20")
    (zp / "enabled").write_text("Y")

    cleanup_cgroup(CGROUP_ROOT)
    CGROUP_ROOT.mkdir()
    (CGROUP_ROOT / "cpuset.mems").write_text(str(HOST_NODE))
    (CGROUP_ROOT / "cpuset.cpus").write_text(HOST_CPUS)
    (CGROUP_ROOT / "memory.max").write_text(str(6 * GIB))
    (CGROUP_ROOT / "memory.swap.max").write_text("max")
    (CGROUP_ROOT / "memory.zswap.max").write_text("max")
    (CGROUP_ROOT / "cgroup.subtree_control").write_text("+memory +cpu +cpuset")
    vm_cg = CGROUP_ROOT / "vm0"
    vm_cg.mkdir()
    (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
    (vm_cg / "cpuset.cpus").write_text(HOST_CPUS)
    (vm_cg / "memory.swap.max").write_text("max")
    (vm_cg / "memory.zswap.max").write_text("max")

    root_disk = WORK / "root.qcow2"
    sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_disk)])
    sh(["ip", "link", "set", TAP, "down"], check=False)
    sh(["ip", "tuntap", "del", "dev", TAP, "mode", "tap"], check=False)
    sh(["ip", "tuntap", "add", "dev", TAP, "mode", "tap"])
    sh(["ip", "addr", "add", f"{HOST_IP}/24", "dev", TAP])
    sh(["ip", "link", "set", TAP, "up"])
    dns_pid = WORK / "dnsmasq.pid"
    sh([
        "dnsmasq", "--port=0", f"--interface={TAP}", "--except-interface=lo", "--bind-interfaces",
        f"--dhcp-range={GUEST_IP},{GUEST_IP},12h", f"--dhcp-host={MAC},{GUEST_IP}",
        f"--pid-file={dns_pid}", f"--log-facility={WORK / 'dnsmasq.log'}",
    ])

    vm_log = WORK / "vm.log"
    ch_proc = None
    try:
        zone_bytes = 3 * GIB
        ch_cmd = [
            "numactl", f"--membind={HOST_NODE}",
            str(CH_BIN),
            "--cpus", f"boot=2,affinity=[0@[{HOST_CPUS}],1@[{HOST_CPUS}]]",
            "--memory", "size=0,shared=on",
            "--memory-zone",
            f"id=dram,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            f"id=slow,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
            "--kernel", str(KERNEL), "--cmdline", CMDLINE,
            "--disk", f"path={root_disk}",
            "--net", f"tap={TAP},mac={MAC}",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={WORK / 'ch.sock'}",
        ]
        lf = vm_log.open("w")
        def enter_vm():
            (vm_cg / "cgroup.procs").write_text(str(os.getpid()))
        env = os.environ.copy()
        env["DEMETER_REPORTING_RECEIPTS"] = "1"
        ch_proc = subprocess.Popen(ch_cmd, stdout=lf, stderr=subprocess.STDOUT, preexec_fn=enter_vm, env=env)
        for _ in range(45):
            if ssh_cmd("uname -r", timeout=8).returncode == 0:
                break
            time.sleep(1.0)
        else:
            raise RuntimeError("SSH boot timeout")

        helper = WORK / "guest_prim.py"
        helper.write_text(GUEST_SCRIPT)
        scp_to(BALLOON_KO, "/tmp/demeter_balloon.ko")
        scp_to(helper, "/tmp/guest_prim.py")
        ssh_cmd("sudo swapoff -a && sudo insmod /tmp/demeter_balloon.ko && echo 0 | sudo tee /sys/module/page_reporting/parameters/page_reporting_order >/dev/null")
        ssh_cmd("nohup sudo python3 /tmp/guest_prim.py >/tmp/v32_prim.log 2>&1 &")
        for _ in range(60):
            if ssh_cmd("test -f /tmp/v32_ready").returncode == 0:
                break
            time.sleep(0.3)
        else:
            raise RuntimeError(f"guest helper failed: {ssh_cmd('cat /tmp/v32_prim.log').stdout}")

        meta = json.loads(ssh_cmd("sudo cat /tmp/v32_meta.json").stdout)
        mapping = build_gpa_to_hva_map(ch_proc.pid, vm_log.read_text(errors="replace"))
        cold_hvas = translate_gpa_ranges(meta["cold_ranges"], mapping)
        hot_hvas = translate_gpa_ranges(meta["hot_ranges"], mapping)

        before_evict = read_cg(vm_cg)
        madv_res = host_process_madvise(ch_proc.pid, cold_hvas, MADV_PAGEOUT)
        time.sleep(0.5)
        after_evict = read_cg(vm_cg)

        # Touch HOT buffer first — should trigger ~0 zswpin!
        ssh_cmd("sudo touch /tmp/v32_touch_hot")
        for _ in range(60):
            if ssh_cmd("test -f /tmp/v32_hot_done.json").returncode == 0:
                break
            time.sleep(0.1)
        hot_done = json.loads(ssh_cmd("cat /tmp/v32_hot_done.json").stdout)
        after_hot = read_cg(vm_cg)

        # Touch COLD buffer next — should trigger ~32,768 zswpin (128 MiB)!
        ssh_cmd("sudo touch /tmp/v32_touch_cold")
        for _ in range(60):
            if ssh_cmd("test -f /tmp/v32_cold_done.json").returncode == 0:
                break
            time.sleep(0.1)
        cold_done = json.loads(ssh_cmd("cat /tmp/v32_cold_done.json").stdout)
        after_cold = read_cg(vm_cg)
        ssh_cmd("sudo touch /tmp/v32_stop")

        report = {
            "gpa_hva_zones": [{"gpa_lo": hex(a), "gpa_hi": hex(b), "hva_lo": hex(c), "size_gib": round((b - a) / GIB, 2)} for a, b, c in mapping],
            "guest_kpage_info": meta["kpage_info"],
            "cold_buf": {"present_pages": meta["cold_present_pages"], "gpa_ranges": meta["cold_range_count"], "hva_ranges": len(cold_hvas)},
            "hot_buf": {"present_pages": meta["hot_present_pages"], "gpa_ranges": meta["hot_range_count"], "hva_ranges": len(hot_hvas)},
            "process_madvise_pageout_cold": madv_res,
            "cg_before_evict": before_evict,
            "cg_after_evict": after_evict,
            "evict_delta": {
                "dram_drop_mib": round(before_evict["current_mib"] - after_evict["current_mib"], 2),
                "zswap_gain_mib": round(after_evict["zswap_mib"] - before_evict["zswap_mib"], 2),
                "swap_gain_mib": round(after_evict["swap_mib"] - before_evict["swap_mib"], 2),
                "zswpout_pages": after_evict["zswpout"] - before_evict["zswpout"],
                "pswpout_pages": after_evict["pswpout"] - before_evict["pswpout"],
            },
            "touch_hot_result": {
                "touch_s": hot_done["touch_hot_s"],
                "delta_zswpin_pages": after_hot["zswpin"] - after_evict["zswpin"],
                "delta_pswpin_pages": after_hot["pswpin"] - after_evict["pswpin"],
            },
            "touch_cold_result": {
                "touch_s": cold_done["touch_cold_s"],
                "delta_zswpin_pages": after_cold["zswpin"] - after_hot["zswpin"],
                "delta_pswpin_pages": after_cold["pswpin"] - after_hot["pswpin"],
            },
        }
        out_path = OUT / "exp1_primitives_verification.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return 0
    finally:
        if ch_proc is not None and ch_proc.poll() is None:
            ch_proc.kill()
            ch_proc.wait()
        if dns_pid.exists():
            try:
                os.kill(int(dns_pid.read_text().strip()), signal.SIGTERM)
            except OSError:
                pass
        sh(["ip", "link", "set", TAP, "down"], check=False)
        sh(["ip", "tuntap", "del", "dev", TAP, "mode", "tap"], check=False)
        cleanup_cgroup(CGROUP_ROOT)
        (zp / "enabled").write_text(orig_zswap["enabled"])
        (zp / "zpool").write_text(orig_zswap["zpool"])
        (zp / "compressor").write_text(orig_zswap["compressor"])
        (zp / "max_pool_percent").write_text(orig_zswap["max_pool_percent"])
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
