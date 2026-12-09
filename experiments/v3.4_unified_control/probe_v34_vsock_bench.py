#!/usr/bin/env python3
"""
Exp 1: Control-Plane Transport Microbenchmark on live Cloud Hypervisor 2U6G VM
running vmlinux-v34-vsock.bin (+ demeter_balloon.ko compatibility verification).

Measures 500-iteration RTT (p50 / p95 / p99 / mean) across all 4 control transports:
  1. Legacy SSH short-lived exec (`ssh ... echo ok`) — the ~200-300 ms bottleneck
  2. Legacy persistent SSH stdio pipe (lean_host_monitor.py style JSON line RTT)
  3. v3.3 persistent TCP-over-TAP (`192.168.x.100:9753` PING/PONG & DIAG)
  4. v3.4 persistent virtio-vsock (Cloud Hypervisor hybrid-vsock Unix socket -> AF_VSOCK:9753)
Plus semantic SCAN RTT (v3.3 TCP vs v3.4 virtio-vsock) and READFILE throughput!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time

MIB = 1 << 20
OUT_DIR = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.4_统一控制面")
WORK_DIR = Path("/var/tmp/geerties-pt-v34-exp1")
CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = OUT_DIR / "vmlinux-v34-vsock.bin"
AGENT_BIN = OUT_DIR / "pt_v34_guest_agent"
ROOT_BASE = (
    Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
    if Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/bin/root.img").exists()
    else Path("/var/tmp/geerties-pt-v33-base/root-demeter.qcow2")
)
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
BALLOON_KO = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts/vmm-v77-hardware-ssd/demeter_balloon.ko")

CMDLINE = (
    "root=/dev/vda2 rw console=ttyS0 modprobe.blacklist=virtio_balloon "
    "transparent_hugepage=never cgroup_no_v1=all sysctl.vm.mem_profiling=never "
    "swiotlb=1024 dhash_entries=131072 ihash_entries=65536 "
    "thash_entries=8192 uhash_entries=512 coherent_pool=128K"
)


def sh(cmd: list[str], check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(ip: str, remote: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10",
        "-o", "BatchMode=yes",
        f"clear@{ip}", remote,
    ], check=False, timeout=timeout)


def scp_to(ip: str, files: list[Path], remote_dir: str) -> None:
    sh([
        "scp", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10",
        *[str(f) for f in files], f"clear@{ip}:{remote_dir}",
    ], check=True, timeout=60)


def summarize_ms(samples_ms: list[float]) -> dict[str, float]:
    s = sorted(samples_ms)
    n = len(s)
    return {
        "n": n,
        "min_ms": round(s[0], 4),
        "p50_ms": round(statistics.median(s), 4),
        "mean_ms": round(statistics.mean(s), 4),
        "p95_ms": round(s[min(n - 1, int(n * 0.95))], 4),
        "p99_ms": round(s[min(n - 1, int(n * 0.99))], 4),
        "max_ms": round(s[-1], 4),
    }


def connect_hybrid_vsock(sock_path: Path, guest_port: int, timeout_s: float = 10.0) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        try:
            s.connect(str(sock_path))
            s.sendall(f"CONNECT {guest_port}\n".encode())
            line = b""
            while not line.endswith(b"\n"):
                ch = s.recv(1)
                if not ch:
                    raise RuntimeError(f"vsock handshake EOF: {line!r}")
                line += ch
            if not line.startswith(b"OK "):
                raise RuntimeError(f"vsock handshake failed: {line!r}")
            return s
        except Exception as exc:
            s.close()
            last_err = exc
            time.sleep(0.1)
    raise RuntimeError(f"Failed to connect hybrid-vsock {sock_path}:{guest_port}: {last_err}")


def readline_sock(sock: socket.socket) -> bytes:
    buf = bytearray()
    while not buf.endswith(b"\n"):
        ch = sock.recv(4096)
        if not ch:
            raise RuntimeError("socket EOF")
        buf.extend(ch)
        if b"\n" in buf:
            break
    return bytes(buf)


def bench_line_rpc(sock: socket.socket, cmd: bytes, n_warmup: int = 20, n_iters: int = 500) -> dict[str, float]:
    for _ in range(n_warmup):
        sock.sendall(cmd)
        readline_sock(sock)
    samples = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        sock.sendall(cmd)
        resp = readline_sock(sock)
        t1 = time.perf_counter_ns()
        if not resp:
            raise RuntimeError("empty resp")
        samples.append((t1 - t0) / 1e6)
    return summarize_ms(samples)


def bench_scan_rpc(sock: socket.socket, n_iters: int = 20) -> dict:
    samples = []
    last_hdr = ""
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        sock.sendall(b"SCAN v32 262144\n")
        buf = bytearray()
        while b"\n" not in buf:
            buf.extend(sock.recv(65536))
        nl = buf.index(b"\n")
        hdr = bytes(buf[:nl]).decode()
        last_hdr = hdr
        n_ranges = int(hdr.split()[1])
        need = n_ranges * 16
        rem = bytearray(buf[nl + 1:])
        while len(rem) < need:
            rem.extend(sock.recv(65536))
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / 1e6)
    res = summarize_ms(samples)
    res["last_hdr"] = last_hdr
    return res


def main() -> int:
    if os.geteuid() != 0:
        print("Must run via sudo -n python3", file=sys.stderr)
        return 2
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    tap = "demeter29"
    host_ip = "192.168.121.1"
    guest_ip = "192.168.121.100"
    mac = "2e:89:a8:e4:93:1d"
    vsock_sock = WORK_DIR / "vsock.sock"
    api_sock = WORK_DIR / "ch.sock"
    dns_pid = WORK_DIR / "dnsmasq.pid"
    root_qcow = WORK_DIR / "root.qcow2"
    vm_log_path = WORK_DIR / "vm.log"
    proc = None
    ssh_pipe = None

    try:
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_qcow)])
        sh(["ip", "link", "set", tap, "down"], check=False)
        sh(["ip", "tuntap", "del", "dev", tap, "mode", "tap"], check=False)
        sh(["ip", "tuntap", "add", "dev", tap, "mode", "tap"])
        sh(["ip", "addr", "add", f"{host_ip}/24", "dev", tap])
        sh(["ip", "link", "set", tap, "up"])
        sh([
            "dnsmasq", "--port=0", f"--interface={tap}", "--except-interface=lo",
            "--bind-interfaces", f"--dhcp-range={guest_ip},{guest_ip},12h",
            f"--dhcp-host={mac},{guest_ip}",
            f"--pid-file={dns_pid}", f"--log-facility={WORK_DIR / 'dnsmasq.log'}",
        ])

        zone_bytes = 3072 * MIB
        vm_log = vm_log_path.open("w")
        ch_cmd = [
            "numactl", "--membind=1",
            str(CH_BIN),
            "--cpus", "boot=2,affinity=[0@[36-37],1@[36-37]]",
            "--memory", "size=0,shared=on",
            "--memory-zone", f"id=dram,size={zone_bytes},shared=on,host_numa_node=1",
            f"id=slow,size={zone_bytes},shared=on,host_numa_node=1",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
            "--vsock", f"cid=100,socket={vsock_sock}",
            "--kernel", str(KERNEL), "--cmdline", CMDLINE,
            "--disk", f"path={root_qcow}",
            "--net", f"tap={tap},mac={mac}",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={api_sock}",
        ]
        proc = subprocess.Popen(ch_cmd, stdout=vm_log, stderr=subprocess.STDOUT)

        t_boot0 = time.monotonic()
        for _ in range(45):
            if proc.poll() is not None:
                raise RuntimeError(f"VMM exited early rc={proc.returncode}")
            r = ssh_cmd(guest_ip, "uname -r", timeout=8)
            if r.returncode == 0:
                guest_uname = r.stdout.strip()
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("SSH boot timeout")
        boot_s = round(time.monotonic() - t_boot0, 2)
        print(f"Booted {guest_uname} in {boot_s}s; staging agent & testing demeter_balloon.ko...", flush=True)

        scp_to(guest_ip, [AGENT_BIN, BALLOON_KO], "/tmp/")
        setup = ssh_cmd(
            guest_ip,
            "set -euo pipefail; sudo swapoff -a; sudo insmod /tmp/demeter_balloon.ko; "
            "echo 0 | sudo tee /sys/module/page_reporting/parameters/page_reporting_order >/dev/null; "
            "sudo mkdir -p /sys/fs/cgroup/agent-workload; "
            "sudo chmod 0755 /tmp/pt_v34_guest_agent; "
            "ls -la /dev/vsock || true; "
            "sudo setsid -f /tmp/pt_v34_guest_agent /tmp/controller.sock 9753 9754 </dev/null >/tmp/agent.log 2>&1; "
            "sleep 0.5; cat /tmp/agent.log",
            timeout=45,
        )
        if setup.returncode != 0:
            raise RuntimeError(f"setup failed: {setup.stdout}\n{setup.stderr}")
        print("Agent log:", setup.stdout.strip(), flush=True)

        # Verify demeter_balloon.ko loaded & reporting active
        r_bal = ssh_cmd(guest_ip, "lsmod | grep -i balloon; cat /sys/module/PhaseTieing_balloon/parameters/reporting_pages 2>/dev/null || echo NA")
        balloon_info = r_bal.stdout.strip()

        # 1. Benchmark SSH short-lived exec (30 iterations — real legacy SSH invocation cost!)
        ssh_exec_ms = []
        for _ in range(30):
            t0 = time.perf_counter_ns()
            rr = ssh_cmd(guest_ip, "echo ok", timeout=15)
            t1 = time.perf_counter_ns()
            if rr.returncode != 0:
                raise RuntimeError("ssh exec failed")
            ssh_exec_ms.append((t1 - t0) / 1e6)
        ssh_exec_stats = summarize_ms(ssh_exec_ms)
        print("1. SSH exec (30x):", ssh_exec_stats, flush=True)

        # 2. Benchmark persistent SSH stdio pipe (lean_host_monitor.py pattern, 200x)
        ssh_pipe = subprocess.Popen(
            [
                "ssh", "-i", str(SSH_KEY),
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "BatchMode=yes",
                f"clear@{guest_ip}",
                "python3 -u -c 'import sys,time\nfor l in sys.stdin:\n  print(time.monotonic_ns(), flush=True)'",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        # warmup
        for _ in range(10):
            ssh_pipe.stdin.write("ping\n"); ssh_pipe.stdin.flush(); ssh_pipe.stdout.readline()
        ssh_pipe_ms = []
        for _ in range(200):
            t0 = time.perf_counter_ns()
            ssh_pipe.stdin.write("ping\n"); ssh_pipe.stdin.flush()
            _ = ssh_pipe.stdout.readline()
            t1 = time.perf_counter_ns()
            ssh_pipe_ms.append((t1 - t0) / 1e6)
        ssh_pipe.terminate(); ssh_pipe.wait(timeout=5); ssh_pipe = None
        ssh_pipe_stats = summarize_ms(ssh_pipe_ms)
        print("2. Persistent SSH pipe (200x):", ssh_pipe_stats, flush=True)

        # 3. Benchmark v3.3 TCP-over-TAP (500x PING, 200x DIAG, 20x SCAN)
        tcp_sock = socket.create_connection((guest_ip, 9754), timeout=5.0)
        tcp_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tcp_ping_stats = bench_line_rpc(tcp_sock, b"PING\n", 20, 500)
        tcp_diag_stats = bench_line_rpc(tcp_sock, b"DIAG\n", 10, 200)
        tcp_scan_stats = bench_scan_rpc(tcp_sock, 20)
        tcp_sock.close()
        print("3. TCP-over-TAP PING (500x):", tcp_ping_stats, flush=True)
        print("   TCP-over-TAP DIAG (200x):", tcp_diag_stats, flush=True)

        # 4. Benchmark v3.4 virtio-vsock (500x PING, 200x DIAG, 20x SCAN, + READFILE + POWEROFF test)
        vsock = connect_hybrid_vsock(vsock_sock, 9753, timeout_s=10.0)
        vsock_ping_stats = bench_line_rpc(vsock, b"PING\n", 20, 500)
        vsock_diag_stats = bench_line_rpc(vsock, b"DIAG\n", 10, 200)
        vsock_scan_stats = bench_scan_rpc(vsock, 20)
        # Test DIAG content & READFILE over pure vsock
        vsock.sendall(b"DIAG\n")
        sample_diag = readline_sock(vsock).decode().strip()
        vsock.sendall(b"READFILE /proc/version\n")
        hdr = readline_sock(vsock).decode().strip()
        flen = int(hdr.split()[1])
        fbytes = bytearray()
        while len(fbytes) < flen:
            fbytes.extend(vsock.recv(4096))
        readfile_ok = (flen > 0 and b"6.10.0-demeter-v77-ssd" in bytes(fbytes))
        # Test POWEROFF over pure vsock
        vsock.sendall(b"POWEROFF\n")
        bye = readline_sock(vsock).decode().strip()
        vsock.close()
        print("4. virtio-vsock PING (500x):", vsock_ping_stats, flush=True)
        print("   virtio-vsock DIAG (200x):", vsock_diag_stats, flush=True)
        print(f"   sample_diag={sample_diag!r}, readfile_ok={readfile_ok}, poweroff_reply={bye!r}", flush=True)

        # Wait briefly for VM poweroff via vsock
        poweroff_ok = False
        for _ in range(40):
            if proc.poll() is not None:
                poweroff_ok = True
                break
            time.sleep(0.25)

        report = {
            "guest_uname": guest_uname,
            "boot_s": boot_s,
            "demeter_balloon_compat": balloon_info,
            "ssh_exec_rtt": ssh_exec_stats,
            "ssh_pipe_rtt": ssh_pipe_stats,
            "tcp_tap_ping_rtt": tcp_ping_stats,
            "tcp_tap_diag_rtt": tcp_diag_stats,
            "tcp_tap_scan_rtt": tcp_scan_stats,
            "vsock_ping_rtt": vsock_ping_stats,
            "vsock_diag_rtt": vsock_diag_stats,
            "vsock_scan_rtt": vsock_scan_stats,
            "vsock_speedup_vs_ssh_exec_p50": round(ssh_exec_stats["p50_ms"] / max(1e-6, vsock_ping_stats["p50_ms"]), 1),
            "vsock_speedup_vs_ssh_pipe_p50": round(ssh_pipe_stats["p50_ms"] / max(1e-6, vsock_ping_stats["p50_ms"]), 2),
            "vsock_speedup_vs_tcp_p50": round(tcp_ping_stats["p50_ms"] / max(1e-6, vsock_ping_stats["p50_ms"]), 2),
            "sample_diag": sample_diag,
            "readfile_ok": readfile_ok,
            "vsock_poweroff_ok": poweroff_ok,
        }
        (OUT_DIR / "exp1_vsock_transport_bench.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print("\n=== EXP 1 SUMMARY ===")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    finally:
        if ssh_pipe is not None and ssh_pipe.poll() is None:
            ssh_pipe.kill()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        if dns_pid.exists():
            try:
                os.kill(int(dns_pid.read_text().strip()), signal.SIGTERM)
            except OSError:
                pass
        sh(["ip", "link", "set", tap, "down"], check=False)
        sh(["ip", "tuntap", "del", "dev", tap, "mode", "tap"], check=False)
        shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
