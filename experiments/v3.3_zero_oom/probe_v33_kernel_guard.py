#!/usr/bin/env python3
"""
PhaseTiering v3.3 Experiment 1: Kernel memory.high synchronous interception,
4-VM 8-vCPU synchronized cold-to-burst collision overshoot measurement, and
lossless micro-pause primitive benchmark (cgroup.freeze vs Cloud Hypervisor vm.pause).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

MIB = 1 << 20
PR_SET_THP_DISABLE = 41

OUT_DIR = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.3_零OOM保障")
BURST_BIN = OUT_DIR / "v33_burst"
WORK_BASE = Path("/var/tmp/geerties-pt-v33-probe")

CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = Path("/r0/home/geerties/HW/report/261120_PhaseTiering_v1.5.2_SSD/evidence/vmlinux.bin")
ROOT_BASE = (
    Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
    if Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/bin/root.img").exists()
    else Path("/var/tmp/geerties-pt-v33-base/root-demeter.qcow2")
)
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
BALLOON_KO = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts/vmm-v77-hardware-ssd/demeter_balloon.ko")

HOST_NODE = 1
CONTROL_CPUS = "32-35"
VM_CPU_BASE = 36
NET_LANE_BASE = 12

CMDLINE = (
    "root=/dev/vda2 rw console=ttyS0 modprobe.blacklist=virtio_balloon "
    "transparent_hugepage=never cgroup_no_v1=all sysctl.vm.mem_profiling=never "
    "swiotlb=1024 dhash_entries=131072 ihash_entries=65536 "
    "thash_entries=8192 uhash_entries=512 coherent_pool=128K"
)

libc = ctypes.CDLL(None, use_errno=True)


def sh(cmd: list[str], check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(ip: str, remote: str, timeout: int = 90) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=2",
        "-o", "ServerAliveCountMax=3",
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
    ], check=True, timeout=90)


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


def read_psi(path: Path) -> dict[str, dict[str, float]]:
    out = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            kind = parts[0]
            out[kind] = {}
            for tok in parts[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out[kind][k] = float(v)
    except OSError:
        pass
    return out


def read_cg(cg: Path) -> dict:
    stat = read_kv(cg / "memory.stat")
    ev = read_kv(cg / "memory.events")
    psi = read_psi(cg / "memory.pressure")
    def rint(name: str) -> int:
        try:
            return int((cg / name).read_text().strip())
        except (OSError, ValueError):
            return 0
    return {
        "cur_mib": round(rint("memory.current") / MIB, 2),
        "peak_mib": round(rint("memory.peak") / MIB, 2),
        "swap_cur_mib": round(rint("memory.swap.current") / MIB, 2),
        "swap_peak_mib": round(rint("memory.swap.peak") / MIB, 2),
        "zswap_cur_mib": round(rint("memory.zswap.current") / MIB, 2),
        "kernel_mib": round(stat.get("kernel", 0) / MIB, 2),
        "slab_mib": round(stat.get("slab", 0) / MIB, 2),
        "pagetables_mib": round(stat.get("pagetables", 0) / MIB, 2),
        "shmem_mib": round(stat.get("shmem", 0) / MIB, 2),
        "anon_thp_mib": round(stat.get("anon_thp", 0) / MIB, 2),
        "shmem_thp_mib": round(stat.get("shmem_thp", 0) / MIB, 2),
        "zswpout": stat.get("zswpout", 0),
        "zswpin": stat.get("zswpin", 0),
        "zswpwb": stat.get("zswpwb", 0),
        "pswpout": stat.get("pswpout", 0),
        "pswpin": stat.get("pswpin", 0),
        "events": ev,
        "psi": psi,
    }


def ch_api_put(sock_path: Path, endpoint: str) -> tuple[int, float]:
    """Send PUT /api/v1/<endpoint> over Cloud Hypervisor Unix HTTP socket."""
    t0 = time.monotonic()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(10.0)
    try:
        s.connect(str(sock_path))
        req = f"PUT /api/v1/{endpoint} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode()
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
    finally:
        s.close()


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


def launch_vms(
    tag: str,
    n_vms: int,
    max_mib: int,
    high_mib: int | None,
    swap_max: str,
    zswap_mib: int,
    disable_thp: bool,
) -> tuple[Path, Path, list[dict]]:
    work = WORK_BASE / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v33-probe-{tag}"
    cleanup_cgroup(cg_root)
    cg_root.mkdir()
    max_vm_cpu = VM_CPU_BASE + 2 * n_vms - 1
    (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
    (cg_root / "cpuset.cpus").write_text(f"{CONTROL_CPUS},{VM_CPU_BASE}-{max_vm_cpu}")
    (cg_root / "memory.max").write_text(str(max_mib * MIB))
    (cg_root / "memory.high").write_text("max" if high_mib is None else str(high_mib * MIB))
    (cg_root / "memory.swap.max").write_text(swap_max)
    (cg_root / "memory.zswap.max").write_text(str(zswap_mib * MIB))
    (cg_root / "memory.oom.group").write_text("1")
    (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset")

    vms = []
    for i in range(n_vms):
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

        sdir = work / f"vm-{i}"
        sdir.mkdir()
        root_qcow = sdir / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_qcow)])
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

        zone_bytes = 3072 * MIB
        api_sock = sdir / "ch.sock"
        vm_log = (sdir / "vm.log").open("w")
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
            "--disk", f"path={root_qcow}",
            "--net", f"tap={tap},mac={mac}",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={api_sock}",
        ]

        def preexec(target_cg=vm_cg, no_thp=disable_thp):
            (target_cg / "cgroup.procs").write_text(str(os.getpid()))
            if no_thp:
                libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

        env = os.environ.copy()
        env["DEMETER_REPORTING_RECEIPTS"] = "1"
        proc = subprocess.Popen(ch_cmd, stdout=vm_log, stderr=subprocess.STDOUT, preexec_fn=preexec, env=env)
        for _ in range(45):
            if proc.poll() is not None:
                raise RuntimeError(f"{tag} vm-{i} died during boot rc={proc.returncode}")
            if ssh_cmd(guest_ip, "uname -r", timeout=8).returncode == 0:
                break
            time.sleep(1.0)
        else:
            raise RuntimeError(f"{tag} vm-{i} SSH boot timeout")

        scp_to(guest_ip, [BURST_BIN, BALLOON_KO], "/tmp/")
        r = ssh_cmd(
            guest_ip,
            "sudo swapoff -a && sudo insmod /tmp/demeter_balloon.ko && "
            "echo 0 | sudo tee /sys/module/page_reporting/parameters/page_reporting_order >/dev/null && "
            "sudo chmod 0755 /tmp/v33_burst && sudo sysctl -w vm.overcommit_memory=1 >/dev/null && "
            "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null",
            timeout=30,
        )
        if r.returncode != 0:
            raise RuntimeError(f"{tag} vm-{i} setup failed: {r.stderr}")

        thp_status = ""
        for line in (Path("/proc") / str(proc.pid) / "status").read_text().splitlines():
            if line.startswith("THP_enabled:"):
                thp_status = line.split(":", 1)[1].strip()
                break

        vms.append({
            "lane": i,
            "ip": guest_ip,
            "tap": tap,
            "dns_pid": dns_pid,
            "cg": vm_cg,
            "proc": proc,
            "vm_log": vm_log,
            "api_sock": api_sock,
            "thp_enabled": thp_status,
        })
    return work, cg_root, vms


def teardown_vms(work: Path, cg_root: Path, vms: list[dict]) -> None:
    for v in vms:
        try:
            if v["proc"].poll() is None:
                v["proc"].kill()
                v["proc"].wait(timeout=3)
        except Exception:
            pass
        try:
            v["vm_log"].close()
        except Exception:
            pass
        if v["dns_pid"].exists():
            try:
                os.kill(int(v["dns_pid"].read_text().strip()), signal.SIGTERM)
            except OSError:
                pass
        sh(["ip", "link", "set", v["tap"], "down"], check=False)
        sh(["ip", "tuntap", "del", "dev", v["tap"], "mode", "tap"], check=False)
    cleanup_cgroup(cg_root)
    shutil.rmtree(work, ignore_errors=True)


def run_m1_variant(name: str, high_mib: int | None, swap_max: str, zswap_mib: int, disable_thp: bool) -> dict:
    print(f"\n--- Running {name} (max=1024M, high={high_mib}, swap={swap_max}, zswap={zswap_mib}M, no_thp={disable_thp}) ---", flush=True)
    configure_zswap(zswap_mib > 0, max_pct=20)
    work, cg_root, vms = launch_vms(name, 1, 1024, high_mib, swap_max, zswap_mib, disable_thp)
    try:
        v = vms[0]
        # Reclaim idle boot down if swap allowed, then reset/sample baseline
        if swap_max != "0":
            try:
                (v["cg"] / "memory.reclaim").write_text(str(256 * MIB))
            except OSError:
                pass
            time.sleep(0.5)
        before = read_cg(cg_root)
        p_ssh = subprocess.Popen([
            "ssh", "-i", str(SSH_KEY),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=2",
            "-o", "ServerAliveCountMax=3",
            "-o", "BatchMode=yes",
            f"clear@{v['ip']}", "/tmp/v33_burst 1536 500 2",
        ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        t_start = time.monotonic()
        stdout_txt = ""
        ssh_rc = -1
        while True:
            if p_ssh.poll() is not None:
                stdout_txt, _ = p_ssh.communicate()
                ssh_rc = p_ssh.returncode
                break
            if v["proc"].poll() is not None:
                # VMM was killed by Host OOM! Terminate dead SSH socket immediately
                time.sleep(0.3)
                p_ssh.kill()
                p_ssh.wait(timeout=3)
                ssh_rc = -9
                break
            if time.monotonic() - t_start > 120.0:
                p_ssh.kill()
                p_ssh.wait(timeout=3)
                ssh_rc = -15
                break
            time.sleep(0.1)
        after = read_cg(cg_root)
        vmm_alive = (v["proc"].poll() is None)
        guest_oom = -1
        if vmm_alive:
            ro = ssh_cmd(v["ip"], "grep '^oom_kill ' /proc/vmstat | awk '{print $2}'", timeout=15)
            guest_oom = int(ro.stdout.strip()) if ro.returncode == 0 and ro.stdout.strip().isdigit() else -1
        burst_json = None
        if ssh_rc == 0 and stdout_txt.strip():
            try:
                burst_json = json.loads(stdout_txt.strip().splitlines()[-1])
            except json.JSONDecodeError:
                pass
        overshoot = round(after["peak_mib"] - high_mib, 2) if high_mib is not None else None
        res = {
            "name": name,
            "max_mib": 1024,
            "high_mib": high_mib,
            "swap_max": swap_max,
            "zswap_mib": zswap_mib,
            "disable_thp": disable_thp,
            "vmm_thp_enabled_proc_status": v["thp_enabled"],
            "vmm_alive_after": vmm_alive,
            "vmm_returncode": v["proc"].poll(),
            "ssh_rc": ssh_rc,
            "burst": burst_json,
            "guest_oom_kill": guest_oom,
            "before": before,
            "after": after,
            "overshoot_above_high_mib": overshoot,
        }
        print(
            f"  Result {name}: alive={vmm_alive} vmm_rc={v['proc'].poll()} ssh_rc={ssh_rc} peak={after['peak_mib']}M "
            f"overshoot={overshoot}M high_ev={after['events'].get('high',0)} max_ev={after['events'].get('max',0)} "
            f"oom_kill={after['events'].get('oom_kill',0)} guest_oom={guest_oom} burst={burst_json}",
            flush=True,
        )
        return res
    finally:
        teardown_vms(work, cg_root, vms)


def run_m2_4vm_collision() -> dict:
    print("\n--- Running M2: 4-VM (8-vCPU) Synchronized Green->Emergency Collision (4x1024M=4096M into max=1536M / high=1152M) ---", flush=True)
    configure_zswap(True, max_pct=20)
    work, cg_root, vms = launch_vms("m2-4vm-collision", 4, 1536, 1152, "max", 256, True)
    try:
        # First reclaim all 4 VMs to calm Green idle state (~100 MiB each = ~400 MiB total)
        for v in vms:
            try:
                (v["cg"] / "memory.reclaim").write_text(str(300 * MIB))
            except OSError:
                pass
        time.sleep(1.0)
        before_parent = read_cg(cg_root)
        print(f"  Green Idle pre-collision: parent_cur={before_parent['cur_mib']}M / 1536M (zswap={before_parent['zswap_cur_mib']}M)", flush=True)

        # Synchronized barrier trigger across all 4 VMs at t=0.000s (NO predictor!)
        barrier = threading.Barrier(4)
        def fire(v):
            barrier.wait()
            t0 = time.monotonic()
            r = ssh_cmd(v["ip"], "/tmp/v33_burst 1024 1000 2", timeout=180)
            dt = round(time.monotonic() - t0, 3)
            bj = None
            if r.returncode == 0 and r.stdout.strip():
                try:
                    bj = json.loads(r.stdout.strip().splitlines()[-1])
                except json.JSONDecodeError:
                    pass
            ro = ssh_cmd(v["ip"], "grep '^oom_kill ' /proc/vmstat | awk '{print $2}'", timeout=15)
            goom = int(ro.stdout.strip()) if ro.returncode == 0 and ro.stdout.strip().isdigit() else -1
            return {
                "lane": v["lane"],
                "thp_enabled": v["thp_enabled"],
                "rc": r.returncode,
                "wall_s": dt,
                "burst": bj,
                "guest_oom_kill": goom,
                "slot_cg": read_cg(v["cg"]),
                "vmm_alive": v["proc"].poll() is None,
            }

        with ThreadPoolExecutor(max_workers=4) as ex:
            vm_results = list(ex.map(fire, vms))

        after_parent = read_cg(cg_root)
        overshoot = round(after_parent["peak_mib"] - 1152.0, 2)
        res = {
            "name": "m2-4vm-8vcpu-sync-collision",
            "n_vms": 4,
            "total_burst_mib": 4096,
            "max_mib": 1536,
            "high_mib": 1152,
            "guard_mib": 384,
            "zswap_mib": 256,
            "before_parent": before_parent,
            "after_parent": after_parent,
            "overshoot_above_high_mib": overshoot,
            "all_ok": all(r["rc"] == 0 and r["vmm_alive"] and r["guest_oom_kill"] == 0 for r in vm_results),
            "vms": vm_results,
        }
        print(
            f"  Result M2: all_ok={res['all_ok']} peak={after_parent['peak_mib']}M (overshoot=+{overshoot}M vs guard=384M) "
            f"high_ev={after_parent['events'].get('high',0)} max_ev={after_parent['events'].get('max',0)} "
            f"oom={after_parent['events'].get('oom',0)} oom_kill={after_parent['events'].get('oom_kill',0)} "
            f"kernel_mib={after_parent['kernel_mib']}M (per-VM ~{after_parent['kernel_mib']/4:.1f}M)",
            flush=True,
        )
        return res
    finally:
        teardown_vms(work, cg_root, vms)


def run_m3_micropause_benchmark() -> dict:
    print("\n--- Running M3: Lossless Micro-Pause Primitive Benchmark (cgroup.freeze vs CH vm.pause) ---", flush=True)
    configure_zswap(True, max_pct=20)
    work, cg_root, vms = launch_vms("m3-micropause", 1, 2048, 1792, "max", 256, True)
    try:
        v = vms[0]
        # Start a persistent 512 MiB memory holder inside Guest (lives 40s) so we can reclaim while paused
        ssh_cmd(v["ip"], "sudo setsid -f /tmp/v33_burst 512 40000 2 </dev/null >/tmp/holder.log 2>&1", timeout=20)
        time.sleep(2.0)
        results = {}

        # 1. cgroup.freeze (with 2.0s convergence timeout — proves KVM vCPU HLT behavior on 6.10!)
        t0 = time.monotonic()
        (v["cg"] / "cgroup.freeze").write_text("1")
        converged = False
        while time.monotonic() - t0 < 2.0:
            if read_kv(v["cg"] / "cgroup.events").get("frozen", 0) == 1:
                converged = True
                break
            time.sleep(0.01)
        freeze_ms = round((time.monotonic() - t0) * 1000.0, 2)
        (v["cg"] / "cgroup.freeze").write_text("0")
        time.sleep(0.1)
        results["cgroup_freeze_probe"] = {
            "converged_to_frozen_1": converged,
            "waited_ms": freeze_ms,
            "note": "KVM vCPU HLT/KVM_RUN threads ignore JOBCTL_TRAP_FREEZE until forced VM-exit" if not converged else "ok",
        }
        print(f"  cgroup.freeze probe: {results['cgroup_freeze_probe']}", flush=True)

        # 2. Cloud Hypervisor PUT /api/v1/vm.pause & vm.resume (0.5s & 2.0s)
        for dur_s in (0.5, 2.0):
            cg_pre = read_cg(v["cg"])
            code_p, pause_ms = ch_api_put(v["api_sock"], "vm.pause")

            tr0 = time.monotonic()
            reclaim_ok = True
            try:
                (v["cg"] / "memory.reclaim").write_text(str(128 * MIB))
            except OSError:
                reclaim_ok = False
            reclaim_ms = round((time.monotonic() - tr0) * 1000.0, 2)
            cg_paused = read_cg(v["cg"])

            time.sleep(max(0.0, dur_s - reclaim_ms / 1000.0))
            code_r, resume_ms = ch_api_put(v["api_sock"], "vm.resume")

            r_ssh = ssh_cmd(v["ip"], "echo ALIVE && dmesg | grep -icE 'soft lockup|rcu_sched|hung_task' || true", timeout=15)
            results[f"vm_pause_{dur_s}s"] = {
                "http_pause_code": code_p,
                "pause_ms": pause_ms,
                "http_resume_code": code_r,
                "resume_ms": resume_ms,
                "reclaim_while_paused_ok": reclaim_ok,
                "reclaim_ms": reclaim_ms,
                "cur_before_mib": cg_pre["cur_mib"],
                "cur_while_paused_mib": cg_paused["cur_mib"],
                "ssh_ok": r_ssh.returncode == 0 and "ALIVE" in r_ssh.stdout,
                "dmesg_warn_count": int(r_ssh.stdout.strip().splitlines()[-1]) if r_ssh.returncode == 0 and r_ssh.stdout.strip().splitlines()[-1].isdigit() else -1,
            }
            print(f"  vm.pause ({dur_s}s): {results[f'vm_pause_{dur_s}s']}", flush=True)

        # Re-warm memory so SIGSTOP/SIGCONT also has resident RAM to reclaim
        ssh_cmd(v["ip"], "sudo setsid -f /tmp/v33_burst 512 40000 2 </dev/null >/tmp/holder2.log 2>&1", timeout=20)
        time.sleep(2.0)

        # 3. SIGSTOP / SIGCONT on VMM process (0.5s & 2.0s)
        for dur_s in (0.5, 2.0):
            cg_pre = read_cg(v["cg"])
            t0 = time.monotonic()
            os.kill(v["proc"].pid, signal.SIGSTOP)
            # Wait until main state shows 'T' (stopped) or 200ms
            while time.monotonic() - t0 < 0.2:
                try:
                    st = (Path("/proc") / str(v["proc"].pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
                    if st == "T":
                        break
                except OSError:
                    break
                time.sleep(0.001)
            stop_ms = round((time.monotonic() - t0) * 1000.0, 2)

            tr0 = time.monotonic()
            reclaim_ok = True
            try:
                (v["cg"] / "memory.reclaim").write_text(str(128 * MIB))
            except OSError:
                reclaim_ok = False
            reclaim_ms = round((time.monotonic() - tr0) * 1000.0, 2)
            cg_paused = read_cg(v["cg"])

            time.sleep(max(0.0, dur_s - reclaim_ms / 1000.0))
            t1 = time.monotonic()
            os.kill(v["proc"].pid, signal.SIGCONT)
            cont_ms = round((time.monotonic() - t1) * 1000.0, 2)

            r_ssh = ssh_cmd(v["ip"], "echo ALIVE && dmesg | grep -icE 'soft lockup|rcu_sched|hung_task' || true", timeout=15)
            results[f"sigstop_{dur_s}s"] = {
                "stop_ms": stop_ms,
                "cont_ms": cont_ms,
                "reclaim_while_paused_ok": reclaim_ok,
                "reclaim_ms": reclaim_ms,
                "cur_before_mib": cg_pre["cur_mib"],
                "cur_while_paused_mib": cg_paused["cur_mib"],
                "ssh_ok": r_ssh.returncode == 0 and "ALIVE" in r_ssh.stdout,
                "dmesg_warn_count": int(r_ssh.stdout.strip().splitlines()[-1]) if r_ssh.returncode == 0 and r_ssh.stdout.strip().splitlines()[-1].isdigit() else -1,
            }
            print(f"  sigstop ({dur_s}s): {results[f'sigstop_{dur_s}s']}", flush=True)

        return results
    finally:
        teardown_vms(work, cg_root, vms)


def main() -> int:
    if os.geteuid() != 0:
        print("Must run as root via sudo -n python3", file=sys.stderr)
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    # Clean any stale probe cgroups/dnsmasq from interrupted runs
    for old_cg in Path("/sys/fs/cgroup").glob("PhaseTieing-v33-probe-*"):
        try:
            for pf in WORK_BASE.rglob("dnsmasq.pid"):
                try:
                    os.kill(int(pf.read_text().strip()), signal.SIGTERM)
                except OSError:
                    pass
        except OSError:
            pass
        cleanup_cgroup(old_cg)
    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}

    try:
        report = {
            "host_kernel": os.uname().release,
            "host_thp_global": Path("/sys/kernel/mm/transparent_hugepage/enabled").read_text().strip(),
            "m1_no_swap_control": run_m1_variant("m1a-noswap", None, "0", 0, False),
            "m1_high_thp_default": run_m1_variant("m1b-high-thp-on", 768, "max", 256, False),
            "m1_high_thp_disabled": run_m1_variant("m1c-high-thp-off", 768, "max", 256, True),
            "m2_4vm_collision": run_m2_4vm_collision(),
            "m3_micropause": run_m3_micropause_benchmark(),
        }
        out_p = OUT_DIR / "exp1_kernel_guard_verification.json"
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"\nSaved Exp 1 verification to {out_p}", flush=True)
        return 0
    finally:
        try:
            (zp / "enabled").write_text(orig_zswap["enabled"])
            (zp / "zpool").write_text(orig_zswap["zpool"])
            (zp / "compressor").write_text(orig_zswap["compressor"])
            (zp / "max_pool_percent").write_text(orig_zswap["max_pool_percent"])
        except OSError as exc:
            print("Warning restoring zswap:", exc, file=sys.stderr)
        shutil.rmtree(WORK_BASE, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
