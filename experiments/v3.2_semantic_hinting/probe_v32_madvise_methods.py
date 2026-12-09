#!/usr/bin/env python3
"""Quick 35s probe: test which Host syscall selectively evicts ONLY targeted cold GPAs
from Cloud Hypervisor's memfd:ch_ram (MAP_SHARED shmem) while keeping HOT GPAs in DRAM."""

from __future__ import annotations

import ctypes
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import signal
import struct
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
MADV_POPULATE_READ = 22

OUT = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传")
WORK = Path("/var/tmp/geerties-pt-v32-methods")
CGROUP_ROOT = Path("/sys/fs/cgroup/PhaseTieing-v32-methods")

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
import ctypes, json, mmap, os, struct, time
from pathlib import Path

MIB = 1 << 20
PAGE = 4096
BUF_MIB = 128
N_PAGES = BUF_MIB * 256

def alloc_realistic(mib: int, tag: bytes):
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

def va_to_gpa_ranges(addr: int, size: int):
    n = size // PAGE
    with open("/proc/self/pagemap", "rb") as f:
        f.seek((addr >> 12) * 8)
        raw = f.read(n * 8)
    pfns = sorted(e & ((1 << 55) - 1) for e in struct.unpack(f"<{n}Q", raw) if (e >> 63) & 1)
    ranges = []
    for pfn in pfns:
        gpa = pfn << 12
        if ranges and ranges[-1][0] + ranges[-1][1] == gpa:
            ranges[-1][1] += PAGE
        else:
            ranges.append([gpa, PAGE])
    return ranges

def touch_all(mm):
    t0 = time.monotonic()
    mv = memoryview(mm)
    acc = 0
    for p in range(N_PAGES):
        off = p * PAGE
        b = mv[off]
        acc ^= b
        mv[off] = (b + 1) & 0xFF
    return round(time.monotonic() - t0, 4), acc

buf_cold, addr_cold, size_cold = alloc_realistic(BUF_MIB, b"COLD")
buf_hot, addr_hot, size_hot = alloc_realistic(BUF_MIB, b"HOT_")
Path("/tmp/v32_meta.json").write_text(json.dumps({
    "cold_ranges": va_to_gpa_ranges(addr_cold, size_cold),
    "hot_ranges": va_to_gpa_ranges(addr_hot, size_hot),
}))
Path("/tmp/v32_ready").write_text("1")

cmd_file = Path("/tmp/v32_cmd")
res_file = Path("/tmp/v32_res.json")
while True:
    if cmd_file.exists():
        cmd = cmd_file.read_text().strip()
        cmd_file.unlink()
        if cmd == "stop":
            break
        elif cmd == "touch_hot":
            dt, acc = touch_all(buf_hot)
            res_file.write_text(json.dumps({"cmd": cmd, "dt": dt, "acc": acc}))
        elif cmd == "touch_cold":
            dt, acc = touch_all(buf_cold)
            res_file.write_text(json.dumps({"cmd": cmd, "dt": dt, "acc": acc}))
    time.sleep(0.03)
'''


class Iovec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


libc = ctypes.CDLL(None, use_errno=True)


def proc_madvise(pid: int, hva_ranges: list[tuple[int, int]], advice: int) -> dict:
    t0 = time.monotonic()
    pidfd = libc.syscall(SYS_PIDFD_OPEN, ctypes.c_int(pid), ctypes.c_uint(0))
    if pidfd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    total = 0
    errs = []
    try:
        for off in range(0, len(hva_ranges), 1024):
            batch = hva_ranges[off:off + 1024]
            arr = (Iovec * len(batch))(*[Iovec(ctypes.c_void_p(a), ctypes.c_size_t(l)) for a, l in batch])
            rc = libc.syscall(SYS_PROCESS_MADVISE, ctypes.c_int(pidfd), ctypes.byref(arr),
                              ctypes.c_size_t(len(batch)), ctypes.c_int(advice), ctypes.c_uint(0))
            if rc < 0:
                err = ctypes.get_errno()
                errs.append((err, os.strerror(err)))
            else:
                total += int(rc)
    finally:
        os.close(pidfd)
    return {"advice": advice, "advised_mib": round(total / MIB, 2), "elapsed_s": round(time.monotonic() - t0, 4), "errs": errs}


def check_vmm_ptes_present(pid: int, hva_ranges: list[tuple[int, int]]) -> dict:
    present = 0
    total = 0
    with open(f"/proc/{pid}/pagemap", "rb") as f:
        for hva, ln in hva_ranges:
            n = ln // PAGE
            f.seek((hva >> 12) * 8)
            raw = f.read(n * 8)
            for e in struct.unpack(f"<{n}Q", raw):
                total += 1
                if (e >> 63) & 1:
                    present += 1
    return {"total_pages": total, "vmm_pte_present": present}


def sh(cmd: list[str], check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(remote: str, timeout: int = 45) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", f"clear@{GUEST_IP}", remote,
    ], check=False, timeout=timeout)


def read_cg(cg: Path) -> dict:
    stat = {p[0]: int(p[1]) for l in (cg / "memory.stat").read_text().splitlines() if len(p := l.split()) == 2 and p[1].isdigit()}
    return {
        "cur_mib": round(int((cg / "memory.current").read_text()) / MIB, 2),
        "zswap_mib": round(int((cg / "memory.zswap.current").read_text()) / MIB, 2),
        "swap_mib": round(int((cg / "memory.swap.current").read_text()) / MIB, 2),
        "zswpout": stat.get("zswpout", 0),
        "zswpin": stat.get("zswpin", 0),
    }


def guest_cmd(cmd: str) -> dict:
    ssh_cmd(f"sudo rm -f /tmp/v32_res.json && echo {cmd} | sudo tee /tmp/v32_cmd >/dev/null")
    for _ in range(100):
        r = ssh_cmd("cat /tmp/v32_res.json 2>/dev/null")
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout.strip())
        time.sleep(0.05)
    raise RuntimeError(f"timeout waiting for {cmd}")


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
            "numactl", f"--membind={HOST_NODE}", str(CH_BIN),
            "--cpus", f"boot=2,affinity=[0@[{HOST_CPUS}],1@[{HOST_CPUS}]]",
            "--memory", "size=0,shared=on",
            "--memory-zone",
            f"id=dram,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            f"id=slow,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
            "--kernel", str(KERNEL), "--cmdline", CMDLINE,
            "--disk", f"path={root_disk}", "--net", f"tap={TAP},mac={MAC}",
            "--console", "off", "--serial", "tty", "--api-socket", f"path={WORK / 'ch.sock'}",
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
        helper = WORK / "guest_m.py"
        helper.write_text(GUEST_SCRIPT)
        sh(["scp", "-i", str(SSH_KEY), "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            str(helper), f"clear@{GUEST_IP}:/tmp/guest_m.py"])
        ssh_cmd("sudo swapoff -a && sudo setsid -f python3 /tmp/guest_m.py </dev/null >/tmp/v32_m.log 2>&1")
        for _ in range(60):
            if ssh_cmd("test -f /tmp/v32_ready").returncode == 0:
                break
            time.sleep(0.3)

        meta = json.loads(ssh_cmd("cat /tmp/v32_meta.json").stdout)
        # Parse zones + map_files
        srat = [(int(lo, 16), int(hi, 16) + 1) for lo, hi in re.findall(r"SRAT: Node \d+ PXM \d+ \[mem 0x([0-9a-f]+)-0x([0-9a-f]+)\]", vm_log.read_text(errors="replace"))]
        memfds = []
        for line in (Path("/proc") / str(ch_proc.pid) / "maps").read_text().splitlines():
            if re.search(r"/memfd:ch_ram(?: \(deleted\))?$", line.strip()):
                parts = line.split()
                span = parts[0]
                inode = int(parts[4])
                h_lo, h_hi = [int(x, 16) for x in span.split("-")]
                memfds.append((h_lo, h_hi, span, line.strip(), inode))
        # Linux mmap grows downward: sort by inode ascending to match creation order (dram first, slow second)!
        memfds.sort(key=lambda x: x[4])
        zones = [(g_lo, g_hi, h_lo, span) for (g_lo, g_hi), (h_lo, _, span, _, _) in zip(srat, memfds)]
        print("Zones:", [(hex(a), hex(b), hex(c), s) for a, b, c, s in zones], flush=True)

        def to_hva_and_file(gpa_ranges):
            hvas = []
            foffs = []  # (span, offset_in_memfd, len)
            for gpa, ln in gpa_ranges:
                for g_lo, g_hi, h_lo, span in zones:
                    if gpa >= g_lo and gpa + ln <= g_hi:
                        hvas.append((h_lo + (gpa - g_lo), ln))
                        foffs.append((span, gpa - g_lo, ln))
                        break
            return hvas, foffs

        cold_hvas, cold_foffs = to_hva_and_file(meta["cold_ranges"])
        hot_hvas, hot_foffs = to_hva_and_file(meta["hot_ranges"])

        print("VMM PTEs before populate:", check_vmm_ptes_present(ch_proc.pid, cold_hvas), flush=True)

        # === METHOD 1: MADV_POPULATE_READ + MADV_PAGEOUT via process_madvise ===
        c0 = read_cg(vm_cg)
        r_pop = proc_madvise(ch_proc.pid, cold_hvas, MADV_POPULATE_READ)
        ptes_after_pop = check_vmm_ptes_present(ch_proc.pid, cold_hvas)
        r_out = proc_madvise(ch_proc.pid, cold_hvas, MADV_PAGEOUT)
        time.sleep(0.3)
        c1 = read_cg(vm_cg)
        m1_hot = guest_cmd("touch_hot")
        c2 = read_cg(vm_cg)
        m1_cold = guest_cmd("touch_cold")
        c3 = read_cg(vm_cg)
        m1 = {
            "method": "M1_process_madvise_POPULATE_READ_then_PAGEOUT",
            "ptes_after_populate": ptes_after_pop,
            "pop_res": r_pop, "pageout_res": r_out,
            "evict_dram_drop_mib": round(c0["cur_mib"] - c1["cur_mib"], 2),
            "evict_zswpout": c1["zswpout"] - c0["zswpout"],
            "touch_hot_dt": m1_hot["dt"], "touch_hot_zswpin": c2["zswpin"] - c1["zswpin"],
            "touch_cold_dt": m1_cold["dt"], "touch_cold_zswpin": c3["zswpin"] - c2["zswpin"],
        }
        print("M1 result:", json.dumps(m1, indent=2), flush=True)

        # === METHOD 2: posix_fadvise(DONTNEED) on memfd map_files + memory.reclaim(128M) ===
        # First make sure both buffers are resident (just touched both in M1!)
        c0 = read_cg(vm_cg)
        t_f0 = time.monotonic()
        fadv_ok = 0
        for span, off, ln in cold_foffs:
            fd = os.open(f"/proc/{ch_proc.pid}/map_files/{span}", os.O_RDWR)
            try:
                os.posix_fadvise(fd, off, ln, os.POSIX_FADV_DONTNEED)
                fadv_ok += ln
            finally:
                os.close(fd)
        fadv_dt = round(time.monotonic() - t_f0, 4)
        # Reclaim 128 MiB from vm_cg (should preferentially evict the fadvise'd COLD pages!)
        try:
            (vm_cg / "memory.reclaim").write_text(str(128 * MIB))
        except OSError:
            pass
        time.sleep(0.3)
        c1 = read_cg(vm_cg)
        m2_hot = guest_cmd("touch_hot")
        c2 = read_cg(vm_cg)
        m2_cold = guest_cmd("touch_cold")
        c3 = read_cg(vm_cg)
        m2 = {
            "method": "M2_posix_fadvise_DONTNEED_then_reclaim_128M",
            "fadv_mib": round(fadv_ok / MIB, 2), "fadv_dt": fadv_dt,
            "evict_dram_drop_mib": round(c0["cur_mib"] - c1["cur_mib"], 2),
            "evict_zswpout": c1["zswpout"] - c0["zswpout"],
            "touch_hot_dt": m2_hot["dt"], "touch_hot_zswpin": c2["zswpin"] - c1["zswpin"],
            "touch_cold_dt": m2_cold["dt"], "touch_cold_zswpin": c3["zswpin"] - c2["zswpin"],
        }
        print("M2 result:", json.dumps(m2, indent=2), flush=True)

        # === METHOD 3: Host mmap(map_files, MAP_SHARED) + verify magic bytes + MADV_PAGEOUT ===
        print("memfds full lines:", [m[3] for m in memfds], flush=True)
        print("cold_foffs:", [(s, hex(o), l) for s, o, l in cold_foffs], flush=True)
        c0 = read_cg(vm_cg)
        t_m3 = time.monotonic()
        m3_errs = []
        magic_samples = []
        for span, off, ln in cold_foffs:
            fd = os.open(f"/proc/{ch_proc.pid}/map_files/{span}", os.O_RDWR)
            try:
                mm = mmap.mmap(fd, ln, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
                try:
                    magic_samples.append(bytes(mm[8:40]).decode("latin1", errors="replace"))
                    mm.madvise(MADV_POPULATE_READ)
                    mm.madvise(MADV_PAGEOUT)
                    mm.madvise(MADV_PAGEOUT)
                except OSError as exc:
                    m3_errs.append(repr(exc))
                finally:
                    mm.close()
            finally:
                os.close(fd)
        print("M3 magic_samples:", magic_samples[:4], flush=True)
        m3_dt = round(time.monotonic() - t_m3, 4)
        time.sleep(0.3)
        c1 = read_cg(vm_cg)
        m3_hot = guest_cmd("touch_hot")
        c2 = read_cg(vm_cg)
        m3_cold = guest_cmd("touch_cold")
        c3 = read_cg(vm_cg)
        m3 = {
            "method": "M3_host_mmap_map_files_2x_MADV_PAGEOUT",
            "m3_dt": m3_dt, "errs": m3_errs,
            "evict_dram_drop_mib": round(c0["cur_mib"] - c1["cur_mib"], 2),
            "evict_zswpout": c1["zswpout"] - c0["zswpout"],
            "touch_hot_dt": m3_hot["dt"], "touch_hot_zswpin": c2["zswpin"] - c1["zswpin"],
            "touch_cold_dt": m3_cold["dt"], "touch_cold_zswpin": c3["zswpin"] - c2["zswpin"],
        }
        print("M3 result:", json.dumps(m3, indent=2), flush=True)

        guest_cmd("stop") if False else ssh_cmd("echo stop | sudo tee /tmp/v32_cmd >/dev/null")
        (OUT / "exp1_madvise_methods.json").write_text(json.dumps({"M1": m1, "M2": m2, "M3": m3}, indent=2) + "\n")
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
