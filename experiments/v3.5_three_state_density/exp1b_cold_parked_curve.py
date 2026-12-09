#!/usr/bin/env python3
"""
Exp 1B: Measure real single-VM Host DRAM residency floor & wake-up latency curve across:
  - State 0: ACTIVE (post-workload warm working set in DRAM)
  - State 1: WARM-WAIT (v3.4 semantic MADV_PAGEOUT keeping Tier-4 hot core)
  - State 2a: COLD-PARKED (HLT idle + Host deep memory.reclaim with zswap ON, targets 96/64/32/16/0 MiB)
  - State 2b: COLD-PARKED (vm.pause + Host deep memory.reclaim with zswap ON, targets 64/32/16/0 MiB)
  - State 2c: COLD-PARKED (vm.pause + Host deep memory.reclaim with zswap OFF -> SSD, target 0 MiB)
  - State 2d: COLD-PARKED (HLT idle + Host deep memory.reclaim with zswap OFF -> SSD, target 0 MiB)

At each residency point, measures:
  1. Actual achieved Host cgroup DRAM residency (current, shmem, kernel, zswap, swap)
  2. Exact wake-up latency: vm.resume (if paused) + first vsock PING RTT + real Python/Go tool call execution
  3. Refault pages (zswpin + pswpin) incurred during wake-up!
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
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
    HostVMHelper,
    ch_api_put,
    cleanup_cgroup,
    configure_zswap,
    discover_gpa_hva_zones,
    libc,
    read_cg_summary,
    sh,
)

WORK_DIR = Path("/var/tmp/geerties-pt-v35-exp1b")
GO763_EXT4 = Path("/var/tmp/geerties-pt-c152-cap6-hvxssyh8/go763.ext4")
DASK_EXT4 = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/dask-5510-compatible.ext4")


def connect_vsock_blocking(sock_path: Path, timeout_s: float = 20.0) -> socket.socket:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(3.0)
        try:
            s.connect(str(sock_path))
            s.sendall(f"CONNECT {VSOCK_PORT}\n".encode())
            line = b""
            while not line.endswith(b"\n"):
                ch = s.recv(1)
                if not ch:
                    raise RuntimeError("EOF")
                line += ch
            if line.startswith(b"OK "):
                s.settimeout(30.0)
                return s
        except Exception:
            pass
        s.close()
        time.sleep(0.1)
    raise RuntimeError("vsock connect timeout")


def recv_line(sock: socket.socket) -> str:
    buf = bytearray()
    while not buf.endswith(b"\n"):
        ch = sock.recv(1)
        if not ch:
            raise RuntimeError("vsock EOF")
        buf.extend(ch)
    return buf.decode("ascii", errors="replace").strip()


def run_tool_script_over_vsock(sock: socket.socket, script_path: str) -> tuple[float, int]:
    t0 = time.perf_counter_ns()
    sock.sendall(f"RUN {script_path}\n".encode())
    ack = recv_line(sock)
    if not ack.startswith("RUN_OK"):
        raise RuntimeError(f"RUN failed: {ack}")
    while True:
        line = recv_line(sock)
        if line.startswith("DONE "):
            parts = line.split()
            rc = int(parts[1])
            wall_ms = (time.perf_counter_ns() - t0) / 1e6
            return round(wall_ms, 2), rc


def stage_probe_disk(dst_ext4: Path) -> None:
    sh(["cp", "--reflink=auto", "--sparse=always", str(DASK_EXT4), str(dst_ext4)], timeout=180)
    mnt = dst_ext4.parent / "mnt"
    mnt.mkdir(exist_ok=True)
    sh(["mount", "-o", "loop", str(dst_ext4), str(mnt)])
    try:
        # Realistic warm-up + repeated agent tool call (import numpy/pandas/dask + allocate/touch ~240 MiB + compute)
        warm_sh = mnt / "tmp/v35_warm.sh"
        warm_sh.write_text(
            "#!/bin/bash\nset -e\n"
            "echo $$ > /sys/fs/cgroup/agent-workload/cgroup.procs\n"
            "PY=/opt/conda/envs/testbed/bin/python\n"
            "[[ -x /mnt/workload/$PY ]] || PY=/opt/conda/bin/python\n"
            "chroot /mnt/workload \"$PY\" - <<'PY'\n"
            "import numpy as np, pandas as pd\n"
            "a = np.arange(30_000_000, dtype=np.int64); s = int(a[::64].sum())\n"
            "df = pd.DataFrame({'x': np.arange(1_000_000), 'y': np.arange(1_000_000) * 2})\n"
            "print('WARM_OK', s, int(df['y'].sum()))\n"
            "PY\n"
        )
        os.chmod(warm_sh, 0o755)

        # Fast repeated interactive tool call (imports cached in guest page cache + python libs!)
        probe_sh = mnt / "tmp/v35_probe_call.sh"
        probe_sh.write_text(
            "#!/bin/bash\nset -e\n"
            "echo $$ > /sys/fs/cgroup/agent-workload/cgroup.procs\n"
            "PY=/opt/conda/envs/testbed/bin/python\n"
            "[[ -x /mnt/workload/$PY ]] || PY=/opt/conda/bin/python\n"
            "chroot /mnt/workload \"$PY\" - <<'PY'\n"
            "import numpy as np, pandas as pd\n"
            "x = np.linspace(0, 1, 200_000)\n"
            "print('CALL_OK', round(float(x.mean()), 4))\n"
            "PY\n"
        )
        os.chmod(probe_sh, 0o755)
    finally:
        sh(["umount", str(mnt)])
        mnt.rmdir()
    fd = os.open(str(dst_ext4), os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def reclaim_down_to(cg: Path, target_mib: float, max_rounds: int = 8) -> dict:
    t0 = time.perf_counter_ns()
    for _ in range(max_rounds):
        cs = read_cg_summary(cg)
        cur_mib = cs["current_bytes"] / MIB
        if cur_mib <= target_mib + 4.0:
            break
        ask = max(4 * MIB, int((cur_mib - target_mib) * MIB))
        try:
            (cg / "memory.reclaim").write_text(str(ask))
        except OSError:
            # EAGAIN when nothing more is reclaimable
            break
    elapsed_ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
    cs = read_cg_summary(cg)
    return {
        "reclaim_ms": elapsed_ms,
        "cur_mib": round(cs["current_bytes"] / MIB, 2),
        "shmem_mib": round(cs["stat"]["shmem"] / MIB, 2),
        "kernel_mib": round(cs["stat"]["kernel"] / MIB, 2),
        "zswap_mib": round(cs["zswap_current_bytes"] / MIB, 2),
        "swap_mib": round(cs["swap_current_bytes"] / MIB, 2),
    }


def main() -> int:
    if os.geteuid() != 0:
        print("Must run as root", file=sys.stderr)
        return 2
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    configure_zswap(True, max_pct=20)

    cg_root = Path("/sys/fs/cgroup/PhaseTieing-v35-exp1b")
    cleanup_cgroup(cg_root)
    cg_root.mkdir()
    vm_cg = cg_root / "slot-0"

    proc = None
    sock = None
    pm = None
    try:
        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text("32-39")
        (cg_root / "memory.max").write_text(str(4096 * MIB))
        (cg_root / "memory.swap.max").write_text(str(6144 * MIB))
        (cg_root / "memory.zswap.max").write_text(str(512 * MIB))
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset")

        vm_cg.mkdir()
        (vm_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (vm_cg / "cpuset.cpus").write_text("36-37")
        (vm_cg / "memory.max").write_text("max")
        (vm_cg / "memory.swap.max").write_text("max")
        (vm_cg / "memory.zswap.max").write_text("max")

        root_qcow = WORK_DIR / "root.qcow2"
        work_ext4 = WORK_DIR / "workload.ext4"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_VSOCK_BASE), str(root_qcow)])
        stage_probe_disk(work_ext4)

        api_sock = WORK_DIR / "ch.sock"
        vsock_sock = WORK_DIR / "vsock.sock"
        vm_log_path = WORK_DIR / "vm.log"
        vm_log = vm_log_path.open("w")

        def enter_vm():
            (vm_cg / "cgroup.procs").write_text(str(os.getpid()))
            libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)

        zone_bytes = 3072 * MIB
        env = os.environ.copy()
        env["DEMETER_REPORTING_RECEIPTS"] = "1"
        proc = subprocess.Popen([
            "numactl", f"--membind={HOST_NODE}",
            str(CH_BIN),
            "--cpus", "boot=2,affinity=[0@[36-37],1@[36-37]]",
            "--memory", "size=0,shared=on",
            "--memory-zone", f"id=dram,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            f"id=slow,size={zone_bytes},shared=on,host_numa_node={HOST_NODE}",
            "--numa", "guest_numa_id=1,cpus=[0-1],memory_zones=[dram]", "guest_numa_id=2,memory_zones=[slow]",
            "--balloon", "size=[0,0],heterogeneous_memory=on,free_page_reporting=on",
            "--vsock", f"cid=120,socket={vsock_sock}",
            "--kernel", str(KERNEL), "--cmdline", CMDLINE,
            "--disk", f"path={root_qcow}", f"path={work_ext4},direct=on",
            "--console", "off", "--serial", "tty",
            "--api-socket", f"path={api_sock}",
        ], stdout=vm_log, stderr=subprocess.STDOUT, preexec_fn=enter_vm, env=env)

        sock = connect_vsock_blocking(vsock_sock, 25.0)
        zones, max_pfn = discover_gpa_hva_zones(proc.pid, vm_log_path)
        pm = HostVMHelper(proc.pid, zones, max_pfn)

        # Warm up working set with real numpy/pandas/dask workload!
        w_ms, w_rc = run_tool_script_over_vsock(sock, "/mnt/workload/tmp/v35_warm.sh")
        assert w_rc == 0, f"warm failed rc={w_rc}"
        # Run probe call twice to get steady hot baseline
        c_ms1, _ = run_tool_script_over_vsock(sock, "/mnt/workload/tmp/v35_probe_call.sh")
        c_ms2, _ = run_tool_script_over_vsock(sock, "/mnt/workload/tmp/v35_probe_call.sh")
        cs_hot = read_cg_summary(vm_cg)
        hot_baseline = {
            "state": "ACTIVE_HOT",
            "dram_cur_mib": round(cs_hot["current_bytes"] / MIB, 2),
            "shmem_mib": round(cs_hot["stat"]["shmem"] / MIB, 2),
            "kernel_mib": round(cs_hot["stat"]["kernel"] / MIB, 2),
            "zswap_mib": round(cs_hot["zswap_current_bytes"] / MIB, 2),
            "swap_mib": round(cs_hot["swap_current_bytes"] / MIB, 2),
            "warm_call_ms": w_ms,
            "hot_probe_call_ms": c_ms2,
        }
        print("HOT BASELINE:", json.dumps(hot_baseline), flush=True)

        # Test matrix of residency states
        points = [
            # (label, use_pause, zswap_on, target_mib)
            ("WARM-WAIT (zswap, target=192M)", False, True, 192),
            ("WARM-WAIT (zswap, target=128M)", False, True, 128),
            ("COLD-HLT  (zswap, target=96M)", False, True, 96),
            ("COLD-HLT  (zswap, target=64M)", False, True, 64),
            ("COLD-HLT  (zswap, target=32M)", False, True, 32),
            ("COLD-HLT  (zswap, target=0M)", False, True, 0),
            ("COLD-PAUSE (zswap, target=64M)", True, True, 64),
            ("COLD-PAUSE (zswap, target=32M)", True, True, 32),
            ("COLD-PAUSE (zswap, target=0M)", True, True, 0),
            ("COLD-HLT  (SSD-only, target=0M)", False, False, 0),
            ("COLD-PAUSE (SSD-only, target=0M)", True, False, 0),
        ]

        results = []
        for label, use_pause, zswap_on, target_mib in points:
            # Re-warm cleanly before every point so all measurements share identical hot starting state!
            (vm_cg / "memory.zswap.max").write_text("max")
            run_tool_script_over_vsock(sock, "/mnt/workload/tmp/v35_probe_call.sh")
            time.sleep(0.3)

            (vm_cg / "memory.zswap.max").write_text("max" if zswap_on else "0")
            pause_ms = 0.0
            if use_pause:
                code, pause_ms = ch_api_put(api_sock, "vm.pause", timeout_s=1.0)
                assert code == 204, f"vm.pause failed {code}"

            park = reclaim_down_to(vm_cg, float(target_mib))
            # Hold 2.0s to verify steady-state parked residency (does HLT drift upward vs vm.pause?)
            time.sleep(2.0)
            cs_after_hold = read_cg_summary(vm_cg)
            held_cur_mib = round(cs_after_hold["current_bytes"] / MIB, 2)
            held_shmem_mib = round(cs_after_hold["stat"]["shmem"] / MIB, 2)
            held_kernel_mib = round(cs_after_hold["stat"]["kernel"] / MIB, 2)
            held_zswap_mib = round(cs_after_hold["zswap_current_bytes"] / MIB, 2)
            held_swap_mib = round(cs_after_hold["swap_current_bytes"] / MIB, 2)

            # Now measure WAKE-UP latency + refaults!
            st_before = cs_after_hold["stat"]
            z_in0, p_in0 = st_before["zswpin"], st_before["pswpin"]
            (vm_cg / "memory.zswap.max").write_text("max")
            t_wake0 = time.perf_counter_ns()
            resume_ms = 0.0
            if use_pause:
                code, resume_ms = ch_api_put(api_sock, "vm.resume", timeout_s=2.0)
                assert code == 204, f"vm.resume failed {code}"
            sock.sendall(b"PING\n")
            pong = recv_line(sock)
            assert pong.startswith("PONG"), f"bad pong {pong}"
            ping_wake_ms = round((time.perf_counter_ns() - t_wake0) / 1e6, 2)

            call_ms, rc = run_tool_script_over_vsock(sock, "/mnt/workload/tmp/v35_probe_call.sh")
            assert rc == 0
            cs_post = read_cg_summary(vm_cg)
            z_refault = cs_post["stat"]["zswpin"] - z_in0
            p_refault = cs_post["stat"]["pswpin"] - p_in0
            row = {
                "label": label,
                "use_pause": use_pause,
                "zswap_on": zswap_on,
                "target_mib": target_mib,
                "pause_api_ms": pause_ms,
                "reclaim_ms": park["reclaim_ms"],
                "parked_cur_mib": held_cur_mib,
                "parked_shmem_mib": held_shmem_mib,
                "parked_kernel_mib": held_kernel_mib,
                "parked_zswap_mib": held_zswap_mib,
                "parked_swap_mib": held_swap_mib,
                "resume_api_ms": resume_ms,
                "wake_to_ping_ms": ping_wake_ms,
                "wake_tool_call_ms": call_ms,
                "added_tool_latency_ms": round(call_ms - c_ms2, 2),
                "wake_zswpin_pages": z_refault,
                "wake_pswpin_pages": p_refault,
            }
            results.append(row)
            print(
                f"  {label:34s}: parked={held_cur_mib:6.2f}M (sh={held_shmem_mib:5.1f}M, k={held_kernel_mib:5.1f}M, zsw={held_zswap_mib:5.1f}M, sw={held_swap_mib:5.1f}M) "
                f"| wake_ping={ping_wake_ms:6.2f}ms tool={call_ms:7.1f}ms (+{row['added_tool_latency_ms']:6.1f}ms) refaults=z:{z_refault}/p:{p_refault}",
                flush=True,
            )

        out = {"hot_baseline": hot_baseline, "curve": results}
        V35_DIR.mkdir(parents=True, exist_ok=True)
        (V35_DIR / "exp1b_cold_parked_curve.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        return 0
    finally:
        if sock is not None:
            try:
                sock.sendall(b"POWEROFF\n")
            except OSError:
                pass
            sock.close()
        if pm is not None:
            pm.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        cleanup_cgroup(cg_root)
        for k, v in orig_zswap.items():
            try:
                (zp / k).write_text(v)
            except OSError:
                pass
        shutil.rmtree(WORK_DIR, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
