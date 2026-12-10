#!/usr/bin/env python3
"""
Sequential batch orchestrator for PhaseTiering v3.4 matrices (Exp 3 scale + Exp 4 paired SWE).

1. Pre-stages disposable root overlays & workload.ext4 disks OUTSIDE the cgroup (evicting all
   host page cache via posix_fadvise(DONTNEED)), so disk-copy file cache NEVER pollutes control_cg
   or parent_peak_mib!
2. Pre-creates PhaseTieing-v34-<tag>/control and enters it in preexec_fn BEFORE execve(python)
   so Linux cgroup v2 charges 100% of interpreter + numpy + FrozenProfile + epoll memory honestly
   into control/memory.current and control/memory.peak (1:1 comparable to legacy v2.2!).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
HOST_SRC_DIR = REPO_ROOT / "src" / "host"
V34_DIR = Path(os.environ.get("PHASETIERING_V34_OUT", str(REPO_ROOT / "results" / "v3.4")))
if str(HOST_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_SRC_DIR))

from fd_limits import (  # noqa: E402
    InsufficientFDLimitError,
    ensure_fd_limit,
    format_fd_preflight_summary,
)

DAEMON = HOST_SRC_DIR / "pt_v34_daemon.py"
VENV_PY = os.environ.get("PHASETIERING_PYTHON", sys.executable)
WORK_BASE = Path(os.environ.get("PHASETIERING_WORK_BASE", "/var/tmp/geerties-pt-v34"))

MATRICES = {
    "exp3_scale": [
        ("--mode", "scale", "--n-vms", "1", "--guest-ram-mib", "4096", "--pool-mib", "9298", "--high-mib", "8786", "--zswap-max-mib", "192", "--scale-duration-s", "22", "--tag", "exp3-scale-n1"),
        ("--mode", "scale", "--n-vms", "4", "--guest-ram-mib", "4096", "--pool-mib", "9298", "--high-mib", "8786", "--zswap-max-mib", "192", "--scale-duration-s", "22", "--tag", "exp3-scale-n4"),
        ("--mode", "scale", "--n-vms", "8", "--guest-ram-mib", "4096", "--pool-mib", "9298", "--high-mib", "8786", "--zswap-max-mib", "192", "--scale-duration-s", "22", "--tag", "exp3-scale-n8"),
        ("--mode", "scale", "--n-vms", "14", "--guest-ram-mib", "4096", "--pool-mib", "9298", "--high-mib", "8786", "--zswap-max-mib", "192", "--scale-duration-s", "22", "--tag", "exp3-scale-n14"),
    ],
    "exp4_suiteB1": [
        ("--mode", "suiteB1", "--n-vms", "4", "--guest-ram-mib", "6144", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "128", "--tag", "exp4-suiteB1-v34-unified"),
    ],
    "exp4_suiteB2": [
        ("--mode", "suiteB2", "--n-vms", "4", "--guest-ram-mib", "6144", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "exp4-suiteB2-v34-r1"),
        ("--mode", "suiteB2", "--n-vms", "4", "--guest-ram-mib", "6144", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "exp4-suiteB2-v34-r2"),
        ("--mode", "suiteB2", "--n-vms", "4", "--guest-ram-mib", "6144", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "exp4-suiteB2-v34-r3"),
    ],
}


def cleanup_cg(root: Path) -> None:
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


def parse_flag(argv: tuple[str, ...], key: str, default: str = "") -> str:
    for idx, tok in enumerate(argv):
        if tok == key and idx + 1 < len(argv):
            return argv[idx + 1]
    return default


def run_scoped(argv: tuple[str, ...]) -> int:
    tag = parse_flag(argv, "--tag")
    mode = parse_flag(argv, "--mode")
    n_vms = int(parse_flag(argv, "--n-vms", "4"))

    fd_info = ensure_fd_limit(n_vms, boot_wave_size=1, reclaim_workers=4)
    print(format_fd_preflight_summary(fd_info), flush=True)

    # Stage disposable disks OUTSIDE cgroup so cp/mount file cache never charges control_cg!
    work_dir = WORK_BASE / tag
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    subprocess.run(
        [
            VENV_PY, "-c",
            "import sys; from pathlib import Path; sys.path.insert(0, %r); "
            "from pt_v34_daemon import load_specs, prepare_disks_v34; "
            "specs, _ = load_specs(%r, %d); prepare_disks_v34(Path(%r), specs)"
            % (str(HOST_SRC_DIR), mode, n_vms, str(work_dir)),
        ],
        check=True,
    )

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v34-{tag}"
    control_cg = cg_root / "control"
    cleanup_cg(cg_root)
    cg_root.mkdir()
    (cg_root / "cpuset.mems").write_text("1")
    (cg_root / "cpuset.cpus").write_text("32-63")
    (cg_root / "cgroup.subtree_control").write_text("+memory +cpu +cpuset +io")
    control_cg.mkdir()
    (control_cg / "cpuset.mems").write_text("1")
    (control_cg / "cpuset.cpus").write_text("32-35")

    def enter_ctrl(target=control_cg):
        (target / "cgroup.procs").write_text(str(os.getpid()))

    try:
        r = subprocess.run(
            [VENV_PY, str(DAEMON), *argv, "--prepared-work-dir", str(work_dir)],
            preexec_fn=enter_ctrl,
        )
        return r.returncode
    finally:
        cleanup_cg(cg_root)
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", choices=tuple(MATRICES.keys()), required=True)
    args = p.parse_args()
    runs = MATRICES[args.matrix]
    for idx, argv in enumerate(runs, 1):
        tag = parse_flag(argv, "--tag")
        out_json = V34_DIR / f"{tag}-summary.json"
        if out_json.exists():
            print(f"[{idx}/{len(runs)}] SKIP already completed: {tag}", flush=True)
            continue
        print(f"\n[{idx}/{len(runs)}] LAUNCHING {tag} ...", flush=True)
        try:
            rc = run_scoped(argv)
        except InsufficientFDLimitError as exc:
            print(f"[{idx}/{len(runs)}] PREFLIGHT FAILED {tag}: {exc}", file=sys.stderr, flush=True)
            return 2
        if rc != 0:
            print(f"[{idx}/{len(runs)}] FAILED {tag} rc={rc}", flush=True)
            return rc
    print(f"\nALL {len(runs)} RUNS IN {args.matrix} COMPLETED CLEANLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
