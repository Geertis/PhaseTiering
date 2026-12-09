#!/usr/bin/env python3
"""
Exp 1C: Cloud Hypervisor Snapshot/Restore Clone Feasibility & Startup-Spike Elimination Probe.

Measures on our exact vmlinux-v34-vsock.bin + root-v34-vsock.qcow2 2U6G VM:
  1. Cold Boot baseline: time-to-vsock-ready, startup DRAM peak (memory.peak), steady DRAM
  2. Snapshot Creation: vm.pause -> PUT /api/v1/vm.snapshot (time + snapshot directory size)
  3. Snapshot Restore (prefault=off): cloud-hypervisor --restore source_url=file://...,prefault=off
     -> vm.resume -> vsock PING/DIAG liveness, exact restore time AND startup DRAM memory.peak!
  4. Multi-clone constraint check: inspect config.json inside snapshot to verify whether paths
     (vsock socket, disk path) can be overridden per clone for concurrent multi-VM snapshot cloning.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

V34_DIR = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.4_统一控制面")
V35_DIR = Path("/r0/home/geerties/HW/report/261209_PhaseTiering_v3.5_三态高密破墙")
if str(V34_DIR) not in sys.path:
    sys.path.insert(0, str(V34_DIR))

from pt_v34_daemon import (
    CH_BIN,
    CMDLINE,
    HOST_NODE,
    KERNEL,
    MIB,
    PR_SET_THP_DISABLE,
    ROOT_VSOCK_BASE,
    VSOCK_PORT,
    ch_api_put,
    cleanup_cgroup,
    libc,
    read_cg_summary,
    sh,
)

WORK_DIR = Path("/var/tmp/geerties-pt-v35-exp1c")


def ch_api_put_json(sock_path: Path, endpoint: str, payload: dict, timeout_s: float = 30.0) -> tuple[int, str, float]:
    t0 = time.monotonic()
    body = json.dumps(payload).encode()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(str(sock_path))
        req = (
            f"PUT /api/v1/{endpoint} HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode() + body
        s.sendall(req)
        resp = b""
        while b"\r\n\r\n" not in resp:
            ch = s.recv(4096)
            if not ch:
                break
            resp += ch
        hdr, rest = resp.split(b"\r\n\r\n", 1)
        status_line = hdr.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        code = int(status_line.split()[1]) if len(status_line.split()) >= 2 else 0
        return code, rest.decode("utf-8", errors="replace"), round((time.monotonic() - t0) * 1000.0, 2)
    except OSError as exc:
        return 0, str(exc), round((time.monotonic() - t0) * 1000.0, 2)
    finally:
        s.close()


def wait_vsock_ping(sock_path: Path, timeout_s: float = 20.0) -> tuple[bool, float, str]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(1.5)
        try:
            s.connect(str(sock_path))
            s.sendall(f"CONNECT {VSOCK_PORT}\n".encode())
            line = b""
            while not line.endswith(b"\n"):
                ch = s.recv(1)
                if not ch:
                    break
                line += ch
            if line.startswith(b"OK "):
                s.sendall(b"PING\n")
                pong = s.recv(128).decode("ascii", errors="replace").strip()
                s.close()
                return pong.startswith("PONG"), round((time.monotonic() - t0) * 1000.0, 2), pong
        except OSError:
            pass
        s.close()
        time.sleep(0.02)
    return False, round((time.monotonic() - t0) * 1000.0, 2), ""


def main() -> int:
    if os.geteuid() != 0:
        print("Must run as root", file=sys.stderr)
        return 2
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    cg_root = Path("/sys/fs/cgroup/PhaseTieing-v35-exp1c")
    cleanup_cgroup(cg_root)
    cg_root.mkdir()
    cg_cold = cg_root / "cold"
    cg_rest = cg_root / "restore"

    proc_cold = None
    proc_rest = None
    try:
        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text("32-41")
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset")
        for c, cpus in ((cg_cold, "36-37"), (cg_rest, "38-39")):
            c.mkdir()
            (c / "cpuset.mems").write_text(str(HOST_NODE))
            (c / "cpuset.cpus").write_text(cpus)

        # 1. Cold Boot Baseline (2U6G)
        root_qcow = WORK_DIR / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_VSOCK_BASE), str(root_qcow)])
        api_cold = WORK_DIR / "ch-cold.sock"
        vsock_sock = WORK_DIR / "vsock.sock"
        snap_dir = WORK_DIR / "snap"
        snap_dir.mkdir()

        def enter_cold():
            (cg_cold / "cgroup.procs").write_text(str(os.getpid()))
            libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

        zone_bytes = 3072 * MIB
        t0 = time.monotonic()
        proc_cold = subprocess.Popen([
            "numactl", f"--membind={HOST_NODE}",
            str(CH_BIN),
            "--cpus", "boot=2,affinity=[0@[36-37],1@[36-37]]",
            "--memory", "size=0,shared=on",
            "--memory-zone", f"id=dram,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            f"id=slow,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
            "--vsock", f"cid=121,socket={vsock_sock}",
            "--kernel", str(KERNEL), "--cmdline", CMDLINE,
            "--disk", f"path={root_qcow}",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={api_cold}",
        ], stdout=(WORK_DIR / "cold.log").open("w"), stderr=subprocess.STDOUT, preexec_fn=enter_cold)

        ok_cold, cold_ms, cold_pong = wait_vsock_ping(vsock_sock, 25.0)
        assert ok_cold, "cold boot vsock ping failed"
        cs_cold = read_cg_summary(cg_cold)
        cold_stats = {
            "ready_ms": cold_ms,
            "boot_peak_mib": round(cs_cold["peak_bytes"] / MIB, 2),
            "boot_cur_mib": round(cs_cold["current_bytes"] / MIB, 2),
            "boot_shmem_mib": round(cs_cold["stat"]["shmem"] / MIB, 2),
            "pong": cold_pong,
        }
        print("1. COLD BOOT:", json.dumps(cold_stats), flush=True)

        # 2. Take Cloud Hypervisor VM snapshot
        p_code, p_ms = ch_api_put(api_cold, "vm.pause", timeout_s=2.0)
        s_code, s_body, s_ms = ch_api_put_json(api_cold, "vm.snapshot", {"destination_url": f"file://{snap_dir}"})
        snap_files = {f.name: round(f.stat().st_size / MIB, 2) for f in sorted(snap_dir.iterdir())} if snap_dir.exists() else {}
        print(f"2. SNAPSHOT: pause={p_code}({p_ms}ms) snap={s_code}({s_ms}ms) body={s_body!r} files={snap_files}", flush=True)

        # Kill cold VM and drop host page cache on snapshot files so restore measurement is 100% honest!
        proc_cold.kill(); proc_cold.wait(timeout=3); proc_cold = None
        if vsock_sock.exists():
            vsock_sock.unlink()
        for f in snap_dir.iterdir():
            if f.is_file():
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    os.fsync(fd)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)

        # 3. Restore snapshot with prefault=off and measure startup peak DRAM + restore time!
        restore_stats: dict = {"supported": False}
        if s_code in (200, 204):
            api_rest = WORK_DIR / "ch-rest.sock"
            cfg_json = json.loads((snap_dir / "config.json").read_text()) if (snap_dir / "config.json").exists() else {}

            def enter_rest():
                (cg_rest / "cgroup.procs").write_text(str(os.getpid()))
                libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

            t_r0 = time.monotonic()
            proc_rest = subprocess.Popen([
                "numactl", f"--membind={HOST_NODE}",
                str(CH_BIN),
                "--api-socket", f"path={api_rest}",
                "--restore", f"source_url=file://{snap_dir},prefault=off",
            ], stdout=(WORK_DIR / "rest.log").open("w"), stderr=subprocess.STDOUT, preexec_fn=enter_rest)

            # Wait briefly for api_rest socket then resume!
            for _ in range(100):
                if proc_rest.poll() is not None:
                    break
                if api_rest.exists():
                    break
                time.sleep(0.01)

            if proc_rest.poll() is None and api_rest.exists():
                r_code, r_ms = ch_api_put(api_rest, "vm.resume", timeout_s=5.0)
                ok_rest, ping_ms, rest_pong = wait_vsock_ping(vsock_sock, 10.0)
                total_rest_ms = round((time.monotonic() - t_r0) * 1000.0, 2)
                cs_rest = read_cg_summary(cg_rest)
                restore_stats = {
                    "supported": ok_rest and r_code == 204,
                    "resume_code": r_code,
                    "resume_api_ms": r_ms,
                    "total_restore_to_ping_ms": total_rest_ms,
                    "restore_peak_mib": round(cs_rest["peak_bytes"] / MIB, 2),
                    "restore_cur_mib": round(cs_rest["current_bytes"] / MIB, 2),
                    "restore_shmem_mib": round(cs_rest["stat"]["shmem"] / MIB, 2),
                    "restore_file_mib": round(cs_rest["stat"]["file"] / MIB, 2),
                    "pong": rest_pong,
                    "config_has_vsock": "vsock" in cfg_json,
                    "config_has_disks": len(cfg_json.get("disks", [])),
                    "config_memory_zones": len((cfg_json.get("memory") or {}).get("zones", [])),
                    "speedup_vs_cold_boot": round(cold_ms / max(1.0, total_rest_ms), 2),
                    "peak_dram_saving_pct": round(100.0 * (1.0 - (cs_rest["peak_bytes"] / max(1, cs_cold["peak_bytes"]))), 1),
                }
            else:
                restore_stats["error"] = (WORK_DIR / "rest.log").read_text(errors="replace")[-500:]
        else:
            restore_stats["snapshot_error"] = s_body

        print("3. SNAPSHOT RESTORE:", json.dumps(restore_stats, indent=2), flush=True)

        report = {
            "cold_boot": cold_stats,
            "snapshot_create": {"pause_code": p_code, "snap_code": s_code, "snap_ms": s_ms, "files_mib": snap_files},
            "snapshot_restore": restore_stats,
        }
        V35_DIR.mkdir(parents=True, exist_ok=True)
        (V35_DIR / "exp1c_snapshot_clone_probe.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        return 0
    finally:
        for p in (proc_cold, proc_rest):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=3)
        cleanup_cgroup(cg_root)
        shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
