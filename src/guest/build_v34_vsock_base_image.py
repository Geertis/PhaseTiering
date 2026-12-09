#!/usr/bin/env python3
"""
Build immutable /var/tmp/geerties-pt-v34-base/root-v34-vsock.qcow2 (overlay on root-demeter.qcow2)
with systemd unit `pt-v34-agent.service` pre-installed so every v3.4 VM boots straight into
`pt_v34_guest_agent` over AF_VSOCK:9753 with ZERO TAP, ZERO dnsmasq, and ZERO SSH.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

MIB = 1 << 20
V34_DIR = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.4_统一控制面")
BASE_OUT = Path("/var/tmp/geerties-pt-v34-base")
WORK_DIR = Path("/var/tmp/geerties-pt-v34-imgbuild")
CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = V34_DIR / "vmlinux-v34-vsock.bin"
AGENT_BIN = V34_DIR / "pt_v34_guest_agent"
BALLOON_KO = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts/vmm-v77-hardware-ssd/demeter_balloon.ko")
ROOT_BASE = (
    Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
    if Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/bin/root.img").exists()
    else Path("/var/tmp/geerties-pt-v33-base/root-demeter.qcow2")
)
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")

CMDLINE = (
    "root=/dev/vda2 rw console=ttyS0 modprobe.blacklist=virtio_balloon "
    "transparent_hugepage=never cgroup_no_v1=all sysctl.vm.mem_profiling=never "
    "swiotlb=1024 dhash_entries=131072 ihash_entries=65536 "
    "thash_entries=8192 uhash_entries=512 coherent_pool=128K"
)

BOOT_SCRIPT = r"""#!/bin/bash
set -euo pipefail
swapoff -a || true
if ! lsmod | grep -q PhaseTieing_balloon; then
  insmod /opt/pt-v34/demeter_balloon.ko || true
fi
if [[ -w /sys/module/page_reporting/parameters/page_reporting_order ]]; then
  echo 0 > /sys/module/page_reporting/parameters/page_reporting_order || true
fi
if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  echo never > /sys/kernel/mm/transparent_hugepage/enabled || true
fi
sysctl -w vm.overcommit_memory=1 >/dev/null || true
mkdir -p /sys/fs/cgroup/agent-workload

CTRL_SOCK=/tmp/controller.sock
if [[ -b /dev/vdb ]]; then
  mkdir -p /mnt/workload
  mount /dev/vdb /mnt/workload
  mount --bind /proc /mnt/workload/proc
  mount --rbind /dev /mnt/workload/dev
  mount --make-rslave /mnt/workload/dev
  mount --rbind /sys /mnt/workload/sys
  mount --make-rslave /mnt/workload/sys
  mount --bind /mnt/workload/usr /mnt/workload/usr
  mount -o remount,bind,ro /mnt/workload/usr
  if [[ -f /mnt/workload/opt/replay-readonly-conda ]]; then
    mount --bind /mnt/workload/opt/conda /mnt/workload/opt/conda
    mount -o remount,bind,ro /mnt/workload/opt/conda
  fi
  mkdir -p /mnt/workload/out /mnt/workload/tmp
  chroot /mnt/workload /usr/bin/env PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root git config --global --add safe.directory /testbed || true
  chroot /mnt/workload /usr/bin/env PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root git config --global user.email test@test.com || true
  chroot /mnt/workload /usr/bin/env PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root git config --global user.name Test || true
  CTRL_SOCK=/mnt/workload/tmp/controller.sock
fi

sync
echo 3 > /proc/sys/vm/drop_caches || true
exec /opt/pt-v34/pt_v34_guest_agent "$CTRL_SOCK" 9753 0
"""

SERVICE_UNIT = """[Unit]
Description=PhaseTiering v3.4 Unified virtio-vsock Guest Agent
After=local-fs.target
DefaultDependencies=no

[Service]
Type=simple
ExecStart=/opt/pt-v34/pt-v34-boot.sh
Restart=on-failure
RestartSec=1
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"""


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


def verify_vsock_zero_net(img_path: Path) -> None:
    """Boot a disposable overlay with ZERO --net and verify AF_VSOCK PING + DIAG + POWEROFF!"""
    test_dir = WORK_DIR / "verify"
    test_dir.mkdir(parents=True, exist_ok=True)
    test_qcow = test_dir / "root.qcow2"
    sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(img_path), str(test_qcow)])
    vsock_sock = test_dir / "vsock.sock"
    api_sock = test_dir / "ch.sock"
    vm_log = (test_dir / "vm.log").open("w")
    zone_bytes = 2048 * MIB
    proc = subprocess.Popen([
        "numactl", "--membind=1",
        str(CH_BIN),
        "--cpus", "boot=2,affinity=[0@[36-37],1@[36-37]]",
        "--memory", "size=0,shared=on",
        "--memory-zone", f"id=dram,size={zone_bytes},shared=on,host_numa_node=1",
        f"id=slow,size={zone_bytes},shared=on,host_numa_node=1",
        "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
        "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
        "--vsock", f"cid=105,socket={vsock_sock}",
        "--kernel", str(KERNEL), "--cmdline", CMDLINE,
        "--disk", f"path={test_qcow}",
        "--console", "off", "--serial", "tty",
        "--api-socket", f"path={api_sock}",
    ], stdout=vm_log, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        sock = None
        while time.monotonic() - t0 < 25.0:
            if proc.poll() is not None:
                raise RuntimeError(f"Verify VM exited rc={proc.returncode}")
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(1.5)
            try:
                s.connect(str(vsock_sock))
                s.sendall(b"CONNECT 9753\n")
                hdr = b""
                while not hdr.endswith(b"\n"):
                    ch = s.recv(1)
                    if not ch:
                        break
                    hdr += ch
                if hdr.startswith(b"OK "):
                    sock = s
                    break
            except OSError:
                pass
            s.close()
            time.sleep(0.15)
        if sock is None:
            raise RuntimeError("Zero-net vsock auto-boot connect timeout")
        ready_s = round(time.monotonic() - t0, 2)
        sock.sendall(b"PING\n")
        pong = sock.recv(256).decode().strip()
        sock.sendall(b"DIAG\n")
        diag = sock.recv(256).decode().strip()
        sock.sendall(b"READFILE /proc/version\n")
        buf = bytearray()
        while b"\n" not in buf:
            buf.extend(sock.recv(4096))
        nl = buf.index(b"\n")
        flen = int(bytes(buf[:nl]).decode().split()[1])
        body = bytearray(buf[nl + 1:])
        while len(body) < flen:
            body.extend(sock.recv(4096))
        ver = bytes(body[:flen]).decode().strip()
        sock.sendall(b"POWEROFF\n")
        bye = sock.recv(64).decode().strip()
        sock.close()
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        print(f"ZERO-NET VSOCK VERIFY PASSED in {ready_s}s! pong={pong!r}, diag={diag!r}, readfile_len={flen}, ver={ver[:55]!r}, bye={bye!r}", flush=True)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        vm_log.close()


def main() -> int:
    if os.geteuid() != 0:
        print("Must run via sudo -n python3", file=sys.stderr)
        return 2
    BASE_OUT.mkdir(parents=True, exist_ok=True)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    target_qcow = BASE_OUT / "root-v34-vsock.qcow2"
    if target_qcow.exists():
        target_qcow.unlink()

    tap = "demeter28"
    host_ip = "192.168.120.1"
    guest_ip = "192.168.120.100"
    mac = "2e:89:a8:e4:93:1c"
    dns_pid = WORK_DIR / "dnsmasq.pid"
    api_sock = WORK_DIR / "ch.sock"
    vm_log_path = WORK_DIR / "vm.log"
    proc = None

    try:
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(target_qcow)])
        boot_sh = WORK_DIR / "pt-v34-boot.sh"
        unit_f = WORK_DIR / "pt-v34-agent.service"
        boot_sh.write_text(BOOT_SCRIPT)
        unit_f.write_text(SERVICE_UNIT)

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

        zone_bytes = 2048 * MIB
        vm_log = vm_log_path.open("w")
        proc = subprocess.Popen([
            "numactl", "--membind=1",
            str(CH_BIN),
            "--cpus", "boot=2,affinity=[0@[36-37],1@[36-37]]",
            "--memory", "size=0,shared=on",
            "--memory-zone", f"id=dram,size={zone_bytes},shared=on,host_numa_node=1",
            f"id=slow,size={zone_bytes},shared=on,host_numa_node=1",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--kernel", str(KERNEL), "--cmdline", CMDLINE,
            "--disk", f"path={target_qcow}",
            "--net", f"tap={tap},mac={mac}",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={api_sock}",
        ], stdout=vm_log, stderr=subprocess.STDOUT)

        for _ in range(45):
            if proc.poll() is not None:
                raise RuntimeError(f"Builder VM exited rc={proc.returncode}")
            if ssh_cmd(guest_ip, "uname -r", timeout=8).returncode == 0:
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("Builder SSH timeout")

        scp_to(guest_ip, [AGENT_BIN, BALLOON_KO, boot_sh, unit_f], "/tmp/")
        r = ssh_cmd(
            guest_ip,
            "set -euo pipefail; sudo mkdir -p /opt/pt-v34; "
            "sudo install -m 0755 /tmp/pt_v34_guest_agent /opt/pt-v34/pt_v34_guest_agent; "
            "sudo install -m 0644 /tmp/demeter_balloon.ko /opt/pt-v34/demeter_balloon.ko; "
            "sudo install -m 0755 /tmp/pt-v34-boot.sh /opt/pt-v34/pt-v34-boot.sh; "
            "sudo install -m 0644 /tmp/pt-v34-agent.service /etc/systemd/system/pt-v34-agent.service; "
            "sudo systemctl enable pt-v34-agent.service; "
            "sudo rm -f /tmp/pt_v34_guest_agent /tmp/demeter_balloon.ko /tmp/pt-v34-boot.sh /tmp/pt-v34-agent.service; "
            "sync",
            timeout=45,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Install failed: {r.stdout}\n{r.stderr}")
        ssh_cmd(guest_ip, "sudo poweroff", timeout=15)
        for _ in range(40):
            if proc.poll() is not None:
                break
            time.sleep(0.25)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        vm_log.close()
        proc = None
        print(f"Built immutable zero-SSH base image: {target_qcow}", flush=True)

        # Clean network before zero-net verify!
        if dns_pid.exists():
            try:
                os.kill(int(dns_pid.read_text().strip()), signal.SIGTERM)
            except OSError:
                pass
        sh(["ip", "link", "set", tap, "down"], check=False)
        sh(["ip", "tuntap", "del", "dev", tap, "mode", "tap"], check=False)

        verify_vsock_zero_net(target_qcow)
        return 0
    finally:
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
