#!/usr/bin/env python3
"""v3.1 Experiment 1: Single-VM Host memory.reclaim + zswap floor & stability probe."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

MIB = 1 << 20
GIB = 1 << 30

OUT = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.1_Host分层摸底")
WORK = Path("/var/tmp/geerties-pt-v31-probe")
CGROUP_ROOT = Path("/sys/fs/cgroup/PhaseTieing-v31-single-probe")

CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = Path("/r0/home/geerties/HW/report/261120_PhaseTiering_v1.5.2_SSD/evidence/vmlinux.bin")
ROOT_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/swebench/root-demeter.qcow2")
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
BALLOON_KO = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts/vmm-v77-hardware-ssd/demeter_balloon.ko")

HOST_NODE = 1
HOST_CPUS = "36-37"
NET_LANE = 15
SUBNET = 92 + NET_LANE  # 107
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

GUEST_HELPER = r'''#!/usr/bin/env python3
"""In-guest persistent working-set + ephemeral burst helper."""
import os, sys, time, signal
from pathlib import Path

MIB = 1 << 20
STAGE_FILE = Path("/tmp/v31_stage.json")
WAKE_FILE = Path("/tmp/v31_wake")
BURST_FILE = Path("/tmp/v31_burst")
STOP_FILE = Path("/tmp/v31_stop")

def make_realistic_buf(mib: int) -> bytearray:
    """Half compressible structured text/bytecode, half deterministic pseudo-random."""
    buf = bytearray(mib * MIB)
    # Fill 4 KiB pages: alternating compressible pattern and incompressible chunk
    # so zswap sees realistic ~2x-3x compression ratio rather than all-zero cheat.
    pat_a = (b"def phasetiering_runtime_frame(idx=0x1234, tag='agent_python_obj'): return idx\n" * 60)[:4096]
    seed = os.urandom(4096)
    mv = memoryview(buf)
    for p in range(mib * 256):
        off = p * 4096
        if p & 1:
            # Semi-compressible: 2560B structured + 1536B random-like
            mv[off:off+2560] = pat_a[:2560]
            mv[off+2560:off+4096] = seed[:1536]
        else:
            mv[off:off+4096] = pat_a
        # Stamp page index so pages are unique (not zero/samepage)
        mv[off:off+8] = p.to_bytes(8, "little")
    return buf

def write_status(obj):
    import json
    tmp = STAGE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(STAGE_FILE)

persist_mib = int(sys.argv[1])
ephemeral_mib = int(sys.argv[2])

t0 = time.monotonic()
persist = make_realistic_buf(persist_mib)
ephemeral = make_realistic_buf(ephemeral_mib)
t_peak = time.monotonic()
write_status({"phase": "peak", "alloc_s": round(t_peak - t0, 3), "persist_mib": persist_mib, "ephemeral_mib": ephemeral_mib})
time.sleep(1.5)

del ephemeral
import ctypes, gc
gc.collect()
try:
    ctypes.CDLL(None).malloc_trim(0)
except Exception:
    pass
t_rel = time.monotonic()
write_status({"phase": "released", "release_s": round(t_rel - t_peak, 3)})

# Wait for wake trigger
while not WAKE_FILE.exists():
    if STOP_FILE.exists():
        sys.exit(0)
    time.sleep(0.05)

# Touch every 4 KiB page of persistent working set (read + modify 1 byte)
t_w0 = time.monotonic()
checksum = 0
mv = memoryview(persist)
n_pages = persist_mib * 256
for p in range(n_pages):
    off = p * 4096
    b = mv[off]
    checksum ^= b
    mv[off] = (b + 1) & 0xFF
t_w1 = time.monotonic()
write_status({"phase": "woke", "wake_touch_s": round(t_w1 - t_w0, 4), "pages": n_pages, "checksum": checksum})

# Wait for burst trigger (S4)
while not BURST_FILE.exists():
    if STOP_FILE.exists():
        sys.exit(0)
    time.sleep(0.05)

burst_mib = int(BURST_FILE.read_text().strip() or "1536")
t_b0 = time.monotonic()
burst = make_realistic_buf(burst_mib)
t_b1 = time.monotonic()
# Quick verify pass
s = 0
mv2 = memoryview(burst)
for p in range(0, burst_mib * 256, 64):
    s ^= mv2[p * 4096]
del burst
gc.collect()
write_status({"phase": "bursted", "burst_mib": burst_mib, "burst_s": round(t_b1 - t_b0, 3), "checksum": s})

while not STOP_FILE.exists():
    time.sleep(0.1)
'''


def sh(cmd: list[str], check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(remote: str, timeout: int = 45) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10",
        "-o", "BatchMode=yes",
        f"clear@{GUEST_IP}", remote,
    ], check=False, timeout=timeout)


def scp_to_guest(local: Path, remote: str) -> None:
    sh([
        "scp", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10",
        str(local), f"clear@{GUEST_IP}:{remote}",
    ], check=True, timeout=45)


def read_kv(path: Path) -> dict[str, int]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def read_vm_cgroup(vm_cg: Path, pid: int) -> dict:
    stat = read_kv(vm_cg / "memory.stat")
    ev = read_kv(vm_cg / "memory.events")
    sw_ev = read_kv(vm_cg / "memory.swap.events")
    numa_bytes: dict[str, int] = {}
    try:
        for line in (Path("/proc") / str(pid) / "numa_maps").read_text().splitlines():
            fields = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
            psize = int(fields.get("kernelpagesize_kB", 4)) * 1024
            for k, v in fields.items():
                if k.startswith("N") and k[1:].isdigit():
                    numa_bytes[k] = numa_bytes.get(k, 0) + int(v) * psize
    except OSError:
        pass
    rss_kib = 0
    try:
        for line in (Path("/proc") / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_kib = int(line.split()[1])
    except OSError:
        pass
    return {
        "memory_current_mib": round(int((vm_cg / "memory.current").read_text()) / MIB, 2),
        "memory_peak_mib": round(int((vm_cg / "memory.peak").read_text()) / MIB, 2),
        "memory_swap_current_mib": round(int((vm_cg / "memory.swap.current").read_text()) / MIB, 2),
        "memory_swap_peak_mib": round(int((vm_cg / "memory.swap.peak").read_text()) / MIB, 2),
        "memory_zswap_current_mib": round(int((vm_cg / "memory.zswap.current").read_text()) / MIB, 2),
        "vmm_rss_mib": round(rss_kib / 1024, 2),
        "vmm_numa_mib": {k: round(v / MIB, 2) for k, v in sorted(numa_bytes.items())},
        "stat_mib": {
            k: round(stat.get(k, 0) / MIB, 2)
            for k in ("anon", "file", "shmem", "kernel", "slab_reclaimable", "slab_unreclaimable", "pagetables", "zswap", "zswapped")
        },
        "paging_counts": {
            k: stat.get(k, 0)
            for k in ("pswpin", "pswpout", "zswpin", "zswpout", "zswpwb", "pgfault", "pgmajfault")
        },
        "memory_events": ev,
        "swap_events": sw_ev,
    }


def read_guest_state() -> dict:
    t0 = time.monotonic()
    r = ssh_cmd(
        "python3 -c 'import json; from pathlib import Path; "
        "mi={l.split()[0].rstrip(\":\"):int(l.split()[1]) for l in Path(\"/proc/meminfo\").read_text().splitlines() if len(l.split())>=2}; "
        "vs={l.split()[0]:int(l.split()[1]) for l in Path(\"/proc/vmstat\").read_text().splitlines() if len(l.split())==2}; "
        "rp=Path(\"/sys/module/demeter_balloon/parameters/reporting_pages\"); "
        "st=Path(\"/tmp/v31_stage.json\"); "
        "print(json.dumps({\"mem_total_mib\":round(mi[\"MemTotal\"]/1024,2),\"mem_free_mib\":round(mi[\"MemFree\"]/1024,2),"
        "\"mem_avail_mib\":round(mi[\"MemAvailable\"]/1024,2),\"cached_mib\":round(mi.get(\"Cached\",0)/1024,2),"
        "\"swap_total_mib\":round(mi.get(\"SwapTotal\",0)/1024,2),\"oom_kill\":vs.get(\"oom_kill\",0),"
        "\"reporting_pages\":int(rp.read_text().strip()) if rp.exists() else -1,"
        "\"helper\":json.loads(st.read_text()) if st.exists() else None}))'",
        timeout=30,
    )
    rtt = round(time.monotonic() - t0, 4)
    if r.returncode != 0:
        return {"error": r.stderr.strip(), "ssh_rtt_s": rtt}
    data = json.loads(r.stdout.strip())
    data["ssh_rtt_s"] = rtt
    return data


def reclaim_down_to(vm_cg: Path, target_mib: int, max_iters: int = 80) -> dict:
    t0 = time.monotonic()
    attempts = 0
    eagain = 0
    stalled = 0
    while attempts < max_iters:
        cur = int((vm_cg / "memory.current").read_text())
        if cur <= target_mib * MIB:
            break
        need = min(64 * MIB, cur - target_mib * MIB)
        attempts += 1
        try:
            (vm_cg / "memory.reclaim").write_text(str(need))
        except OSError:
            eagain += 1
        after = int((vm_cg / "memory.current").read_text())
        if cur - after < 2 * MIB:
            stalled += 1
            if stalled >= 4:
                break
        else:
            stalled = 0
    return {
        "target_mib": target_mib,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "attempts": attempts,
        "eagain": eagain,
        "final_current_mib": round(int((vm_cg / "memory.current").read_text()) / MIB, 2),
    }


def configure_zswap(enable: bool, zpool: str = "zsmalloc", compressor: str = "zstd", max_pct: int = 20) -> dict:
    p = Path("/sys/module/zswap/parameters")
    if enable:
        # Try zsmalloc first; fall back to existing zpool if unavailable
        try:
            (p / "zpool").write_text(zpool)
        except OSError:
            pass
        try:
            (p / "compressor").write_text(compressor)
        except OSError:
            pass
        (p / "max_pool_percent").write_text(str(max_pct))
        (p / "enabled").write_text("Y")
    else:
        (p / "enabled").write_text("N")
    return {k: (p / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}


def setup_network(run_dir: Path) -> subprocess.Popen:
    sh(["ip", "link", "set", TAP, "down"], check=False)
    sh(["ip", "tuntap", "del", "dev", TAP, "mode", "tap"], check=False)
    sh(["ip", "tuntap", "add", "dev", TAP, "mode", "tap"])
    sh(["ip", "addr", "add", f"{HOST_IP}/24", "dev", TAP])
    sh(["ip", "link", "set", TAP, "up"])
    dns_pid = run_dir / "dnsmasq.pid"
    dns_log = run_dir / "dnsmasq.log"
    sh([
        "dnsmasq", "--port=0", f"--interface={TAP}", "--except-interface=lo",
        "--bind-interfaces", f"--dhcp-range={GUEST_IP},{GUEST_IP},12h",
        f"--dhcp-host={MAC},{GUEST_IP}",
        f"--pid-file={dns_pid}", f"--log-facility={dns_log}",
    ])
    return dns_pid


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


def run_arm(name: str, shared: bool, enable_zswap: bool) -> dict:
    print(f"\n=== Running Arm: {name} (shared={shared}, zswap={enable_zswap}) ===", flush=True)
    run_dir = WORK / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    root_disk = run_dir / "root.qcow2"
    sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_disk)])
    api_sock = run_dir / "ch.sock"
    vm_log = run_dir / "vm.log"

    zswap_state = configure_zswap(enable_zswap)
    print("  zswap config:", zswap_state, flush=True)

    cleanup_cgroup(CGROUP_ROOT)
    CGROUP_ROOT.mkdir()
    (CGROUP_ROOT / "cpuset.mems").write_text(str(HOST_NODE))
    (CGROUP_ROOT / "cpuset.cpus").write_text(HOST_CPUS)
    (CGROUP_ROOT / "memory.max").write_text(str(4 * GIB))
    (CGROUP_ROOT / "memory.swap.max").write_text(str(4 * GIB))
    (CGROUP_ROOT / "memory.zswap.max").write_text("max" if enable_zswap else "0")
    (CGROUP_ROOT / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

    vm_cg = CGROUP_ROOT / "vm0"
    vm_cg.mkdir()
    (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
    (vm_cg / "cpuset.cpus").write_text(HOST_CPUS)
    (vm_cg / "memory.max").write_text(str(4 * GIB))
    (vm_cg / "memory.swap.max").write_text(str(4 * GIB))
    (vm_cg / "memory.zswap.max").write_text("max" if enable_zswap else "0")

    dns_pid_file = setup_network(run_dir)
    ch_proc = None
    result = {
        "arm": name,
        "shared": shared,
        "zswap_requested": enable_zswap,
        "zswap_actual": zswap_state,
        "stages": {},
    }
    try:
        sh_flag = "on" if shared else "off"
        zone_bytes = 2 * GIB
        ch_cmd = [
            "numactl", f"--membind={HOST_NODE}",
            str(CH_BIN),
            "--cpus", f"boot=2,affinity=[0@[{HOST_CPUS}],1@[{HOST_CPUS}]]",
            "--memory", f"size=0,shared={sh_flag}",
            "--memory-zone",
            f"id=dram,size={zone_bytes},shared={sh_flag},host_numa_node={HOST_NODE}",
            f"id=slow,size={zone_bytes},shared={sh_flag},host_numa_node={HOST_NODE}",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
            "--kernel", str(KERNEL),
            "--cmdline", CMDLINE,
            "--disk", f"path={root_disk}",
            "--net", f"tap={TAP},mac={MAC}",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={api_sock}",
        ]
        log_f = vm_log.open("w")

        def enter_cg():
            (vm_cg / "cgroup.procs").write_text(str(os.getpid()))

        env = os.environ.copy()
        env["DEMETER_REPORTING_RECEIPTS"] = "1"
        ch_proc = subprocess.Popen(ch_cmd, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=enter_cg, env=env)
        print(f"  Launched cloud-hypervisor pid={ch_proc.pid}", flush=True)

        # Wait for SSH
        boot_t0 = time.monotonic()
        for _ in range(45):
            if ch_proc.poll() is not None:
                raise RuntimeError(f"cloud-hypervisor exited early rc={ch_proc.returncode}: {vm_log.read_text()[-600:]}")
            r = ssh_cmd("uname -r", timeout=10)
            if r.returncode == 0:
                break
            time.sleep(1.5)
        else:
            raise RuntimeError(f"SSH timeout: {vm_log.read_text()[-600:]}")
        boot_s = round(time.monotonic() - boot_t0, 2)
        print(f"  Guest booted in {boot_s}s", flush=True)

        # Load balloon/reporting module and disable guest swap
        helper_local = run_dir / "guest_helper.py"
        helper_local.write_text(GUEST_HELPER)
        scp_to_guest(BALLOON_KO, "/tmp/demeter_balloon.ko")
        scp_to_guest(helper_local, "/tmp/guest_helper.py")
        setup_r = ssh_cmd(
            "sudo swapoff -a && sudo insmod /tmp/demeter_balloon.ko && "
            "echo 0 | sudo tee /sys/module/page_reporting/parameters/page_reporting_order >/dev/null && "
            "echo never | sudo tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null && "
            "chmod +x /tmp/guest_helper.py && echo READY"
        )
        if setup_r.returncode != 0:
            raise RuntimeError(f"Guest setup failed: {setup_r.stderr}")
        time.sleep(2.0)

        # S0: Boot Ready
        s0 = {"boot_s": boot_s, "host": read_vm_cgroup(vm_cg, ch_proc.pid), "guest": read_guest_state()}
        result["stages"]["S0_boot_ready"] = s0
        print(f"  S0 boot_ready: host_cur={s0['host']['memory_current_mib']} MiB, guest_avail={s0['guest']['mem_avail_mib']} MiB, numa={s0['host']['vmm_numa_mib']}", flush=True)

        # S1: Start Guest helper (256 MiB persistent + 1024 MiB ephemeral -> release)
        ssh_cmd("nohup python3 /tmp/guest_helper.py 256 1024 >/tmp/v31_helper.log 2>&1 &")
        # Wait for peak
        for _ in range(60):
            g = read_guest_state()
            if (g.get("helper") or {}).get("phase") == "peak":
                result["stages"]["S1_peak"] = {"host": read_vm_cgroup(vm_cg, ch_proc.pid), "guest": g}
                print(f"  S1 peak: host_cur={result['stages']['S1_peak']['host']['memory_current_mib']} MiB, guest_avail={g['mem_avail_mib']} MiB", flush=True)
                break
            time.sleep(0.3)
        # Wait for release + free_page_reporting
        for _ in range(60):
            g = read_guest_state()
            if (g.get("helper") or {}).get("phase") == "released":
                break
            time.sleep(0.3)
        time.sleep(4.0)
        s1_rel = {"host": read_vm_cgroup(vm_cg, ch_proc.pid), "guest": read_guest_state()}
        result["stages"]["S1_post_release_reporting"] = s1_rel
        print(f"  S1 post_release (after 4s FPR): host_cur={s1_rel['host']['memory_current_mib']} MiB, reporting_pages={s1_rel['guest']['reporting_pages']}, guest_avail={s1_rel['guest']['mem_avail_mib']} MiB", flush=True)

        # S2a: Direct Host memory.reclaim WITHOUT guest drop_caches
        steps = []
        for tgt in (256, 128, 64, 32):
            rec = reclaim_down_to(vm_cg, tgt)
            snap = {"reclaim": rec, "host": read_vm_cgroup(vm_cg, ch_proc.pid), "guest": read_guest_state()}
            steps.append(snap)
            print(
                f"  S2a reclaim->{tgt}M: cur={snap['host']['memory_current_mib']} MiB "
                f"(zswap={snap['host']['memory_zswap_current_mib']}, swap={snap['host']['memory_swap_current_mib']}, "
                f"zswpout={snap['host']['paging_counts']['zswpout']}, pswpout={snap['host']['paging_counts']['pswpout']}), "
                f"guest_avail={snap['guest']['mem_avail_mib']} MiB, oom={snap['guest']['oom_kill']}, dt={rec['elapsed_s']}s",
                flush=True,
            )
        result["stages"]["S2a_host_reclaim_ladder"] = steps

        # S2b: Guest drop clean page caches + FPR + extreme Host memory.reclaim
        ssh_cmd("sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null")
        time.sleep(2.5)
        rec_ext = reclaim_down_to(vm_cg, 16, max_iters=100)
        s2b = {"reclaim": rec_ext, "host": read_vm_cgroup(vm_cg, ch_proc.pid), "guest": read_guest_state()}
        result["stages"]["S2b_extreme_wait_floor"] = s2b
        print(
            f"  S2b extreme WAIT floor: host_cur={s2b['host']['memory_current_mib']} MiB, "
            f"vmm_rss={s2b['host']['vmm_rss_mib']} MiB, zswap={s2b['host']['memory_zswap_current_mib']} MiB, "
            f"swap={s2b['host']['memory_swap_current_mib']} MiB, stat={s2b['host']['stat_mib']}, "
            f"guest_avail={s2b['guest']['mem_avail_mib']} MiB, oom={s2b['guest']['oom_kill']}",
            flush=True,
        )

        # S3: Wake from extreme cold floor & touch 256 MiB persistent WS
        before_wake = read_vm_cgroup(vm_cg, ch_proc.pid)
        t_ssh0 = time.monotonic()
        ssh_cmd("touch /tmp/v31_wake")
        wake_cmd_s = round(time.monotonic() - t_ssh0, 4)
        for _ in range(120):
            g = read_guest_state()
            if (g.get("helper") or {}).get("phase") == "woke":
                after_wake = read_vm_cgroup(vm_cg, ch_proc.pid)
                result["stages"]["S3_cold_wakeup"] = {
                    "wake_ssh_cmd_s": wake_cmd_s,
                    "wake_touch_256m_s": g["helper"]["wake_touch_s"],
                    "delta_zswpin": after_wake["paging_counts"]["zswpin"] - before_wake["paging_counts"]["zswpin"],
                    "delta_pswpin": after_wake["paging_counts"]["pswpin"] - before_wake["paging_counts"]["pswpin"],
                    "host": after_wake,
                    "guest": g,
                }
                print(
                    f"  S3 wake: ssh={wake_cmd_s}s, touch_256M={g['helper']['wake_touch_s']}s, "
                    f"delta_zswpin={result['stages']['S3_cold_wakeup']['delta_zswpin']}, "
                    f"delta_pswpin={result['stages']['S3_cold_wakeup']['delta_pswpin']}, "
                    f"host_cur={after_wake['memory_current_mib']} MiB",
                    flush=True,
                )
                break
            time.sleep(0.25)

        # S4: Unpredicted 1536 MiB burst under Host memory.high=512 MiB, memory.max=1024 MiB (0 Balloon, 0 Guest Swap)
        (vm_cg / "memory.max").write_text(str(1024 * MIB))
        (vm_cg / "memory.high").write_text(str(512 * MIB))
        # Reset peak by observing before/after; memory.peak is monotonic since cgroup creation, so track via sampling
        before_s4 = read_vm_cgroup(vm_cg, ch_proc.pid)
        ssh_cmd("echo 1536 > /tmp/v31_burst")
        s4_peak_cur = 0.0
        for _ in range(240):
            h = read_vm_cgroup(vm_cg, ch_proc.pid)
            s4_peak_cur = max(s4_peak_cur, h["memory_current_mib"])
            g = read_guest_state()
            if (g.get("helper") or {}).get("phase") == "bursted":
                result["stages"]["S4_unpredicted_burst_under_high"] = {
                    "host_high_mib": 512,
                    "host_max_mib": 1024,
                    "burst_mib": 1536,
                    "burst_s": g["helper"]["burst_s"],
                    "sampled_host_peak_mib": s4_peak_cur,
                    "delta_high_events": h["memory_events"].get("high", 0) - before_s4["memory_events"].get("high", 0),
                    "delta_oom_events": h["memory_events"].get("oom", 0) - before_s4["memory_events"].get("oom", 0),
                    "delta_oom_kill": h["memory_events"].get("oom_kill", 0) - before_s4["memory_events"].get("oom_kill", 0),
                    "delta_zswpout": h["paging_counts"]["zswpout"] - before_s4["paging_counts"]["zswpout"],
                    "delta_pswpout": h["paging_counts"]["pswpout"] - before_s4["paging_counts"]["pswpout"],
                    "host": h,
                    "guest": g,
                }
                print(
                    f"  S4 burst 1536M under high=512M/max=1024M: burst_s={g['helper']['burst_s']}s, "
                    f"sampled_peak={s4_peak_cur} MiB, high_ev={result['stages']['S4_unpredicted_burst_under_high']['delta_high_events']}, "
                    f"host_oom={result['stages']['S4_unpredicted_burst_under_high']['delta_oom_events']}, guest_oom={g['oom_kill']}",
                    flush=True,
                )
                break
            time.sleep(0.2)
        ssh_cmd("touch /tmp/v31_stop")
    finally:
        if ch_proc is not None and ch_proc.poll() is None:
            ch_proc.terminate()
            try:
                ch_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                ch_proc.kill()
                ch_proc.wait()
        if dns_pid_file.exists():
            try:
                os.kill(int(dns_pid_file.read_text().strip()), signal.SIGTERM)
            except OSError:
                pass
        sh(["ip", "link", "set", TAP, "down"], check=False)
        sh(["ip", "tuntap", "del", "dev", TAP, "mode", "tap"], check=False)
        cleanup_cgroup(CGROUP_ROOT)
        shutil.rmtree(run_dir, ignore_errors=True)
    return result


def main() -> int:
    if os.geteuid() != 0:
        print("Run with sudo -n python3", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    p = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (p / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    print("Original host zswap params:", orig_zswap, flush=True)
    results = {"host_kernel": sh(["uname", "-r"]).stdout.strip(), "orig_zswap": orig_zswap, "arms": []}
    try:
        for name, shared, enable_zswap in [
            ("shared-on_zswap-off", True, False),
            ("shared-on_zswap-on", True, True),
            ("shared-off_zswap-on", False, True),
        ]:
            results["arms"].append(run_arm(name, shared, enable_zswap))
    finally:
        # Restore exact original host zswap parameters
        try:
            (p / "enabled").write_text(orig_zswap["enabled"])
            (p / "zpool").write_text(orig_zswap["zpool"])
            (p / "compressor").write_text(orig_zswap["compressor"])
            (p / "max_pool_percent").write_text(orig_zswap["max_pool_percent"])
        except OSError as exc:
            print("Warning restoring zswap:", exc, file=sys.stderr)
        print("Restored zswap params:", {k: (p / k).read_text().strip() for k in orig_zswap}, flush=True)
        shutil.rmtree(WORK, ignore_errors=True)
    out_file = OUT / "exp1_single_vm_floor.json"
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\nSaved results to {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
