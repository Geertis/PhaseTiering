#!/usr/bin/env python3
"""v3.1 Experiment 2: Multi-VM Scenario-A Host-side phase-aware tiering (no Guest balloon shrink, no Guest swap)."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time

MIB = 1 << 20
GIB = 1 << 30
CLK_TCK = os.sysconf("SC_CLK_TCK")

OUT = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.1_Host分层摸底")
WORK_BASE = Path("/var/tmp/geerties-pt-v31-multi")

CH_BIN = Path("/r0/home/geerties/HW/Demeter/sosp25-demeter/hypervisor/target/host-returns-v32-http-yield/cloud-hypervisor")
KERNEL = Path("/r0/home/geerties/HW/report/261120_PhaseTiering_v1.5.2_SSD/evidence/vmlinux.bin")
ROOT_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/validated-root-disks/root-demeter.qcow2")
SSH_KEY = Path("/r0/home/geerties/HW/Demeter/experiments/physical-smoke/id_ed25519")
ART_BASE = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/phase/PhaseTieing_concurrent_v81/artifacts")

CLASSIC_CASES_JSON = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/results/PhaseTieing-concurrent-20261110-v77-hardware-ssd/inputs/cases.json")
GO763_CASES_JSON = Path("/r0/home/geerties/HW/report/261201_AgentBenchmark_超售/inputs/cases.json")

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


def sh(cmd: list[str], check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=True, timeout=timeout)


def ssh_cmd(ip: str, remote: str, timeout: int = 60) -> subprocess.CompletedProcess:
    return sh([
        "ssh", "-i", str(SSH_KEY),
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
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


def read_cg_summary(cg: Path) -> dict:
    stat = read_kv(cg / "memory.stat")
    ev = read_kv(cg / "memory.events")
    sw_ev = read_kv(cg / "memory.swap.events")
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
        "stat": {k: stat.get(k, 0) for k in ("anon", "file", "shmem", "kernel", "zswap", "zswapped", "zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")},
        "events": ev,
        "swap_events": sw_ev,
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


def load_suite(suite: str) -> list[dict]:
    if suite == "go763-n10":
        base = json.loads(GO763_CASES_JSON.read_text())[0]
        return [dict(base) for _ in range(10)]
    if suite == "classic-n4":
        return json.loads(CLASSIC_CASES_JSON.read_text())
    raise ValueError(f"Unknown suite: {suite}")


def prepare_disks(work_dir: Path, cases: list[dict]) -> list[dict]:
    """Copy disposable ext4 & qcow2 overlays BEFORE entering the 6 GiB budget cgroup."""
    disks = []
    for i, case in enumerate(cases):
        sdir = work_dir / f"slot-{i}"
        sdir.mkdir(parents=True, exist_ok=True)
        root_qcow = sdir / "root.qcow2"
        sh(["qemu-img", "create", "-q", "-f", "qcow2", "-F", "qcow2", "-b", str(ROOT_BASE), str(root_qcow)])
        work_ext4 = sdir / "workload.ext4"
        sh(["cp", "--reflink=auto", "--sparse=always", case["golden"], str(work_ext4)], timeout=300)
        # Flush & drop host page cache so disk copies don't pollute DRAM accounting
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
    case = slot["case"]
    art_dir = ART_BASE / ("vmm-v77-hardware-ssd-readguard" if case.get("guard") else "vmm-v77-hardware-ssd")
    trace_dir = Path(case["trace"])
    files = [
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
"""
    r = ssh_cmd(ip, setup_script, timeout=90)
    if r.returncode != 0:
        raise RuntimeError(f"slot-{slot['lane']} guest setup failed: {r.stderr[-600:]}")


def run_guest_replay(slot: dict) -> dict:
    ip = slot["ip"]
    case = slot["case"]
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
fi
if [[ {use_testbed} == 1 && -x /mnt/workload/opt/conda/envs/testbed/bin/python ]]; then
  tool_path=/opt/conda/envs/testbed/bin:$tool_path
fi
sudo chroot /mnt/workload /usr/bin/env ${{oci_env[@]+"${{oci_env[@]}}"}} \
  PATH="$tool_path" REPLAY_SEARCH_BACKEND=ripgrep HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8 \
  "$driver_python" /tmp/replay_agentcgroup.py /tmp/tool_calls.json \
  ${{workdir_args[@]+"${{workdir_args[@]}}"}} --output /out/result.json \
  --cgroup /sys/fs/cgroup/agent-workload --join-cgroup \
  --timing gaps --speed 1 --disable-command-timeouts \
  --e2e-origin trajectory-loaded {trace_arg}
rc=$?
echo "REPLAY_EXIT=$rc"
exit $rc
"""
    log_path = slot["dir"] / "replay.log"
    t0 = time.monotonic()
    with log_path.open("w") as lf:
        p = subprocess.run([
            "ssh", "-i", str(SSH_KEY),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=30",
            "-o", "BatchMode=yes",
            f"clear@{ip}", replay_script,
        ], stdout=lf, stderr=subprocess.STDOUT, timeout=2400)
    wall = round(time.monotonic() - t0, 3)

    # Fetch result.json & guest oom_kill / meminfo
    r_res = ssh_cmd(ip, "sudo cat /mnt/workload/out/result.json", timeout=60)
    r_oom = ssh_cmd(
        ip,
        "python3 -c 'import json; from pathlib import Path; "
        "vs={l.split()[0]:int(l.split()[1]) for l in Path(\"/proc/vmstat\").read_text().splitlines() if len(l.split())==2}; "
        "mi={l.split()[0].rstrip(\":\"):int(l.split()[1]) for l in Path(\"/proc/meminfo\").read_text().splitlines() if len(l.split())>=2}; "
        "ev={l.split()[0]:int(l.split()[1]) for l in Path(\"/sys/fs/cgroup/agent-workload/memory.events\").read_text().splitlines() if len(l.split())==2}; "
        "print(json.dumps({\"guest_oom_kill\":vs.get(\"oom_kill\",0),\"cg_oom\":ev.get(\"oom\",0),\"cg_oom_kill\":ev.get(\"oom_kill\",0),"
        "\"mem_total_mib\":round(mi[\"MemTotal\"]/1024,2),\"mem_avail_mib\":round(mi[\"MemAvailable\"]/1024,2),\"swap_total_mib\":round(mi.get(\"SwapTotal\",0)/1024,2)}))'",
        timeout=30,
    )
    guest_diag = json.loads(r_oom.stdout.strip()) if r_oom.returncode == 0 else {"error": r_oom.stderr}
    result_data = json.loads(r_res.stdout) if r_res.returncode == 0 and r_res.stdout.strip() else None
    if result_data is not None:
        (slot["dir"] / "result.json").write_text(r_res.stdout)

    # Cleanly shut down VM so its DRAM is retired cleanly back to the pool
    ssh_cmd(ip, "sudo poweroff", timeout=15)
    return {
        "returncode": p.returncode,
        "wall_s": wall,
        "guest_diag": guest_diag,
        "result": result_data,
    }


def reclaim_chunk(cg: Path, amount_bytes: int) -> None:
    try:
        (cg / "memory.reclaim").write_text(str(amount_bytes))
    except OSError:
        pass


def run_experiment(args: argparse.Namespace) -> dict:
    cases = load_suite(args.suite)
    n = len(cases)
    label = f"v31-{args.suite}-pool{args.pool_mib}m-zswap{args.zswap_max_mib}m"
    work_dir = WORK_BASE / label
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    # Step 1: Prepare disposable disk images BEFORE entering the budget cgroup
    disks = prepare_disks(work_dir, cases)

    # Step 2: Configure host zswap & save original settings
    zp = Path("/sys/module/zswap/parameters")
    orig_zswap = {k: (zp / k).read_text().strip() for k in ("enabled", "compressor", "zpool", "max_pool_percent")}
    zswap_actual = configure_zswap(args.zswap_max_mib > 0, max_pct=20)
    print(f"Starting {label}: n={n}, pool={args.pool_mib} MiB, high={args.high_mib} MiB, zswap={zswap_actual}", flush=True)

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-{label}"
    cleanup_cgroup(cg_root)
    cg_root.mkdir()
    control_cg = cg_root / "control"

    slots: list[dict] = []
    reclaim_pool = ThreadPoolExecutor(max_workers=4)
    replay_pool = ThreadPoolExecutor(max_workers=n)
    reclaim_inflight: dict[int, Future] = {}
    t_series: list[dict] = []
    host_oom_detected = False

    try:
        pool_bytes = args.pool_mib * MIB
        high_bytes = args.high_mib * MIB
        zswap_bytes = args.zswap_max_mib * MIB
        max_vm_cpu = VM_CPU_BASE + 2 * n - 1
        (cg_root / "cpuset.mems").write_text(str(HOST_NODE))
        (cg_root / "cpuset.cpus").write_text(f"{CONTROL_CPUS},{VM_CPU_BASE}-{max_vm_cpu}")
        (cg_root / "memory.max").write_text(str(pool_bytes))
        (cg_root / "memory.high").write_text(str(high_bytes))
        (cg_root / "memory.swap.max").write_text("max")
        (cg_root / "memory.zswap.max").write_text(str(zswap_bytes))
        (cg_root / "memory.oom.group").write_text("1")
        (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")

        control_cg.mkdir()
        (control_cg / "cpuset.mems").write_text(str(HOST_NODE))
        (control_cg / "cpuset.cpus").write_text(CONTROL_CPUS)
        (control_cg / "memory.swap.max").write_text("max")
        # Account THIS coordinator process inside the shared budget cgroup!
        (control_cg / "cgroup.procs").write_text(str(os.getpid()))
        os.sched_setaffinity(0, set(range(32, 36)))

        # Boot all N VMs (staggered slightly; ready VMs get gentle reclaim while waiting)
        t_boot_start = time.monotonic()
        for i, case in enumerate(cases):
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
            (vm_cg / "memory.swap.max").write_text("max")
            (vm_cg / "memory.zswap.max").write_text("max")
            (vm_cg / "memory.low").write_text("0")

            zone_bytes = (args.guest_ram_mib // 2) * MIB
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
                "--kernel", str(KERNEL),
                "--cmdline", CMDLINE,
                "--disk", f"path={disks[i]['root']}", f"path={disks[i]['workload']}",
                "--net", f"tap={tap},mac={mac}",
                "--console", "off", "--serial", "tty",
                "--api-socket", f"path={api_sock}",
            ]

            def enter_vm(target_cg=vm_cg):
                (target_cg / "cgroup.procs").write_text(str(os.getpid()))

            env = os.environ.copy()
            env["DEMETER_REPORTING_RECEIPTS"] = "1"
            proc = subprocess.Popen(ch_cmd, stdout=vm_log, stderr=subprocess.STDOUT, preexec_fn=enter_vm, env=env)
            slot = {
                "lane": i,
                "case": case,
                "dir": sdir,
                "tap": tap,
                "ip": guest_ip,
                "dns_pid": dns_pid,
                "cg": vm_cg,
                "proc": proc,
                "vm_log": vm_log,
                "ready": False,
                "released": False,
                "done": False,
                "retired": False,
                "state": "BOOT",
                "last_active": time.monotonic(),
                "wait_since": time.monotonic(),
                "prev_ticks": None,
                "prev_t": None,
                "min_wait_cur_mib": None,
                "min_wait_non_zswap_mib": None,
                "numa_n2_peak_mib": 0.0,
                "future": None,
                "outcome": None,
            }
            slots.append(slot)
            print(f"  [boot] slot-{i} ({case['name'].split('-')[-2] if '-' in case['name'] else case['name']}) pid={proc.pid} cpus={cpu_lo}-{cpu_hi}", flush=True)

            # Wait for SSH and set up guest, then reclaim idle boot RAM before next VM
            for _ in range(45):
                if proc.poll() is not None:
                    raise RuntimeError(f"slot-{i} VMM exited during boot rc={proc.returncode}")
                if ssh_cmd(guest_ip, "uname -r", timeout=8).returncode == 0:
                    break
                time.sleep(1.0)
            else:
                raise RuntimeError(f"slot-{i} SSH boot timeout")
            setup_guest(slot)
            slot["ready"] = True
            slot["state"] = "WAIT"
            slot["wait_since"] = time.monotonic()
            # Reclaim ready-but-waiting VM down toward 96 MiB so remaining boots fit comfortably
            reclaim_chunk(vm_cg, 256 * MIB)
            cg_now = read_cg_summary(vm_cg)
            p_now = read_cg_summary(cg_root)
            print(
                f"  [ready] slot-{i}: vm_cur={cg_now['current_bytes']/MIB:.1f} MiB "
                f"(zswap={cg_now['zswap_current_bytes']/MIB:.1f}, swap={cg_now['swap_current_bytes']/MIB:.1f}) | "
                f"parent_cur={p_now['current_bytes']/MIB:.1f} MiB",
                flush=True,
            )

        boot_elapsed = round(time.monotonic() - t_boot_start, 2)
        print(f"All {n}/{n} VMs booted & ready in {boot_elapsed}s! Starting staggered release (interval={args.release_interval_s}s)...", flush=True)

        # Step 3: Staggered release every 10s + 250ms Host phase-aware tiering loop
        t_batch_start = time.monotonic()
        next_release_idx = 0
        last_log_t = 0.0
        max_inflight = 0

        while not all(s["retired"] for s in slots):
            now = time.monotonic()
            elapsed = now - t_batch_start

            # Release next VM on schedule
            if next_release_idx < n and elapsed >= next_release_idx * args.release_interval_s:
                s = slots[next_release_idx]
                s["released"] = True
                s["release_offset_s"] = round(elapsed, 3)
                s["state"] = "ACTIVE"
                s["last_active"] = now
                (s["cg"] / "memory.zswap.max").write_text("max")
                s["future"] = replay_pool.submit(run_guest_replay, s)
                print(f"  [release] t={elapsed:6.1f}s slot-{s['lane']} started", flush=True)
                next_release_idx += 1

            # Check completions & retire finished VMs
            for s in slots:
                if s["future"] is not None and not s["done"] and s["future"].done():
                    s["done"] = True
                    s["done_offset_s"] = round(elapsed, 3)
                    s["outcome"] = s["future"].result()
                    e2e = (s["outcome"]["result"] or {}).get("e2e_s")
                    rc = s["outcome"]["returncode"]
                    g_oom = s["outcome"]["guest_diag"].get("guest_oom_kill", -1)
                    print(f"  [done]    t={elapsed:6.1f}s slot-{s['lane']} rc={rc} e2e={e2e}s guest_oom={g_oom}", flush=True)
                if s["done"] and not s["retired"]:
                    if s["proc"].poll() is None:
                        if elapsed - s["done_offset_s"] > 12:
                            s["proc"].terminate()
                    else:
                        s["retired"] = True
                        s["state"] = "RETIRED"
                        (s["cg"] / "memory.low").write_text("0")

            active_running = [s for s in slots if s["released"] and not s["done"]]
            max_inflight = max(max_inflight, len(active_running))

            # Update per-VM phase (passive Host vCPU utilization) & compute ACTIVE count
            for s in slots:
                if s["retired"] or s["done"]:
                    continue
                ticks = proc_cpu_ticks(s["proc"].pid)
                cpu_pct = 0.0
                if ticks is not None and s["prev_ticks"] is not None and s["prev_t"] is not None:
                    dt = max(1e-3, now - s["prev_t"])
                    cpu_pct = 100.0 * (ticks - s["prev_ticks"]) / (CLK_TCK * dt)
                s["prev_ticks"] = ticks
                s["prev_t"] = now
                s["cpu_pct"] = round(cpu_pct, 1)
                if not s["released"]:
                    s["state"] = "WAIT"
                elif cpu_pct >= 5.0:
                    s["state"] = "ACTIVE"
                    s["last_active"] = now
                elif now - s["last_active"] >= 2.0:
                    if s["state"] != "WAIT":
                        s["wait_since"] = now
                    s["state"] = "WAIT"

            # Parent cgroup reading
            parent_stat = read_cg_summary(cg_root)
            if parent_stat["events"].get("oom", 0) or parent_stat["events"].get("oom_kill", 0):
                host_oom_detected = True

            parent_ratio = parent_stat["current_bytes"] / pool_bytes
            active_slots = [s for s in slots if not s["retired"] and s["state"] == "ACTIVE"]
            active_low = min(2048 * MIB, int(0.70 * pool_bytes / max(1, len(active_slots))))

            # Apply v3.1 Host controls: memory.low for ACTIVE, gentle memory.reclaim for WAIT
            slot_snaps = {}
            for s in slots:
                if s["retired"]:
                    continue
                cs = read_cg_summary(s["cg"])
                cur_mib = cs["current_bytes"] / MIB
                zsw_mib = cs["zswap_current_bytes"] / MIB
                non_zsw_mib = (cs["current_bytes"] - cs["zswap_current_bytes"]) / MIB
                slot_snaps[f"slot-{s['lane']}"] = {
                    "state": s["state"],
                    "cur_mib": round(cur_mib, 1),
                    "zswap_mib": round(zsw_mib, 1),
                    "swap_mib": round(cs["swap_current_bytes"] / MIB, 1),
                }
                if s["state"] == "ACTIVE":
                    (s["cg"] / "memory.low").write_text(str(active_low))
                    (s["cg"] / "memory.zswap.max").write_text("max")
                elif s["state"] == "WAIT":
                    (s["cg"] / "memory.low").write_text("0")
                    if s["min_wait_cur_mib"] is None or cur_mib < s["min_wait_cur_mib"]:
                        s["min_wait_cur_mib"] = round(cur_mib, 2)
                    if s["min_wait_non_zswap_mib"] is None or non_zsw_mib < s["min_wait_non_zswap_mib"]:
                        s["min_wait_non_zswap_mib"] = round(non_zsw_mib, 2)

                    # Under higher global pressure & longer WAIT (>=5s), let zswap writeback to SSD swap
                    if parent_ratio > 0.80 and (now - s["wait_since"]) >= 5.0:
                        (s["cg"] / "memory.zswap.max").write_text("0")
                    else:
                        (s["cg"] / "memory.zswap.max").write_text("max")

                    wait_target_mib = 64 if parent_ratio > 0.70 else 128
                    fut = reclaim_inflight.get(s["lane"])
                    if cur_mib > wait_target_mib + 16 and (fut is None or fut.done()):
                        chunk = min(64 * MIB, int((cur_mib - wait_target_mib) * MIB))
                        reclaim_inflight[s["lane"]] = reclaim_pool.submit(reclaim_chunk, s["cg"], chunk)

            if now - last_log_t >= 2.0:
                # Periodic NUMA check (confirm 0 bytes on N2 CXL)
                for s in slots:
                    if not s["retired"] and s["proc"].poll() is None:
                        nm = vmm_numa_mib(s["proc"].pid)
                        s["numa_n2_peak_mib"] = max(s["numa_n2_peak_mib"], nm.get("N2", 0.0))
                t_series.append({
                    "t_s": round(elapsed, 2),
                    "parent_cur_mib": round(parent_stat["current_bytes"] / MIB, 1),
                    "parent_zswap_mib": round(parent_stat["zswap_current_bytes"] / MIB, 1),
                    "parent_swap_mib": round(parent_stat["swap_current_bytes"] / MIB, 1),
                    "n_active": len(active_slots),
                    "slots": slot_snaps,
                })
                if int(elapsed) % 30 < 2:
                    print(
                        f"  [stat t={elapsed:5.0f}s] parent={parent_stat['current_bytes']/MIB:6.1f}/{args.pool_mib} MiB "
                        f"(zswap={parent_stat['zswap_current_bytes']/MIB:5.1f}, swap={parent_stat['swap_current_bytes']/MIB:5.1f}, "
                        f"high_ev={parent_stat['events'].get('high',0)}, oom={parent_stat['events'].get('oom',0)}) | "
                        f"active={len(active_slots)}/{len(active_running)} inflight",
                        flush=True,
                    )
                last_log_t = now

            time.sleep(0.25)

        batch_s = round(time.monotonic() - t_batch_start, 3)
        final_parent = read_cg_summary(cg_root)
        ctrl_final = read_cg_summary(control_cg)

        # Build structured per-slot score
        slot_scores = []
        for s in slots:
            out = s["outcome"] or {}
            res = out.get("result") or {}
            steps = res.get("steps") or []
            times = [st["elapsed_s"] for st in steps if not st.get("skipped")]
            p99 = statistics.quantiles(times, n=100, method="inclusive")[98] if len(times) >= 2 else (times[0] if times else None)
            p50 = statistics.median(times) if times else None
            slot_cg_final = read_cg_summary(s["cg"])
            slot_scores.append({
                "lane": s["lane"],
                "case": s["case"]["name"],
                "returncode": out.get("returncode"),
                "executed_calls": res.get("executed_calls"),
                "skipped_calls": res.get("skipped_calls"),
                "e2e_s": res.get("e2e_s"),
                "execution_s": round(sum(times), 3) if times else None,
                "tool_p50_s": round(p50, 4) if p50 is not None else None,
                "tool_p99_s": round(p99, 4) if p99 is not None else None,
                "guest_oom_kill": (out.get("guest_diag") or {}).get("guest_oom_kill"),
                "guest_mem_total_mib": (out.get("guest_diag") or {}).get("mem_total_mib"),
                "guest_mem_avail_mib": (out.get("guest_diag") or {}).get("mem_avail_mib"),
                "guest_swap_total_mib": (out.get("guest_diag") or {}).get("swap_total_mib"),
                "min_wait_host_cur_mib": s["min_wait_cur_mib"],
                "min_wait_non_zswap_mib": s["min_wait_non_zswap_mib"],
                "numa_n2_cxl_peak_mib": s["numa_n2_peak_mib"],
                "host_vm_peak_mib": round(slot_cg_final["peak_bytes"] / MIB, 2),
                "host_vm_swap_peak_mib": round(slot_cg_final["swap_peak_bytes"] / MIB, 2),
                "host_zswpout": slot_cg_final["stat"]["zswpout"],
                "host_zswpin": slot_cg_final["stat"]["zswpin"],
                "host_zswpwb": slot_cg_final["stat"]["zswpwb"],
                "host_pswpout": slot_cg_final["stat"]["pswpout"],
                "host_pswpin": slot_cg_final["stat"]["pswpin"],
            })

        e2es = [r["e2e_s"] for r in slot_scores if r["e2e_s"] is not None]
        p99s = [r["tool_p99_s"] for r in slot_scores if r["tool_p99_s"] is not None]
        summary = {
            "label": label,
            "suite": args.suite,
            "n_vms": n,
            "guest_ram_mib": args.guest_ram_mib,
            "nominal_total_mib": n * args.guest_ram_mib,
            "pool_mib": args.pool_mib,
            "high_mib": args.high_mib,
            "zswap_max_mib": args.zswap_max_mib,
            "nominal_oversub_ratio": round((n * args.guest_ram_mib) / args.pool_mib, 2),
            "zswap_actual": zswap_actual,
            "boot_all_ready_s": boot_elapsed,
            "batch_s": batch_s,
            "max_inflight_observed": max_inflight,
            "completed_ok": sum(1 for r in slot_scores if r["returncode"] == 0 and r["e2e_s"] is not None),
            "mean_e2e_s": round(statistics.mean(e2es), 3) if e2es else None,
            "mean_tool_p99_s": round(statistics.mean(p99s), 3) if p99s else None,
            "host_oom_events": final_parent["events"].get("oom", 0),
            "host_oom_kill": final_parent["events"].get("oom_kill", 0),
            "host_high_events": final_parent["events"].get("high", 0),
            "guest_oom_total": sum((r["guest_oom_kill"] or 0) for r in slot_scores),
            "parent_peak_mib": round(final_parent["peak_bytes"] / MIB, 2),
            "parent_swap_peak_mib": round(final_parent["swap_peak_bytes"] / MIB, 2),
            "control_peak_mib": round(ctrl_final["peak_bytes"] / MIB, 2),
            "parent_paging": {k: final_parent["stat"][k] for k in ("zswpout", "zswpin", "zswpwb", "pswpout", "pswpin")},
            "max_cxl_n2_mib": max((r["numa_n2_cxl_peak_mib"] for r in slot_scores), default=0.0),
            "slots": slot_scores,
            "timeseries_count": len(t_series),
        }
        (OUT / f"{label}-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        (OUT / f"{label}-timeseries.json").write_text(json.dumps(t_series) + "\n")
        print(f"\n=== FINISHED {label} ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "slots"}, indent=2, ensure_ascii=False), flush=True)
        return summary
    finally:
        reclaim_pool.shutdown(wait=False)
        replay_pool.shutdown(wait=False)
        for s in slots:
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
        # Move self back to root cgroup before removing cg_root
        try:
            Path("/sys/fs/cgroup/cgroup.procs").write_text(str(os.getpid()))
        except OSError:
            pass
        cleanup_cgroup(cg_root)
        # Restore exact original host zswap parameters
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
    p.add_argument("--suite", choices=("go763-n10", "classic-n4"), required=True)
    p.add_argument("--pool-mib", type=int, default=6144)
    p.add_argument("--high-mib", type=int, default=5760)
    p.add_argument("--zswap-max-mib", type=int, default=1536)
    p.add_argument("--guest-ram-mib", type=int, default=6144)
    p.add_argument("--release-interval-s", type=float, default=10.0)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    WORK_BASE.mkdir(parents=True, exist_ok=True)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
