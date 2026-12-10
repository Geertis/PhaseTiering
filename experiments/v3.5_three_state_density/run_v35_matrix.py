#!/usr/bin/env python3
"""
Sequential batch orchestrator for PhaseTiering v3.5 matrices:
  - exp2_ablation_go763 : 3 GiB tight pool, 16x Go-763 (two-state v3.4 vs three-state v3.5)
  - exp2_ablation_mixed : 4 GiB tight pool, 8x diverse multi-language SWE mix (two-state vs three-state)
  - exp3_go763_6g_sweep : 6 GiB pool Go-763 (2U6G) wall-breaking sweep: N = 8, 12, 16, 20, 24 (8x..24x!)
  - exp4_swe55_6g_burst : 6 GiB pool diverse 55-SWE heavy-peak mixed burst: 12-VM 3/3 rounds + 16-VM extreme!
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
V35_DIR = Path(os.environ.get("PHASETIERING_V35_OUT", str(REPO_ROOT / "results" / "v3.5")))
if str(HOST_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_SRC_DIR))

from fd_limits import (  # noqa: E402
    InsufficientFDLimitError,
    ensure_fd_limit,
    format_fd_preflight_summary,
)

DAEMON = HOST_SRC_DIR / "pt_v35_daemon.py"
VENV_PY = os.environ.get("PHASETIERING_PYTHON", sys.executable)
WORK_BASE = Path(os.environ.get("PHASETIERING_WORK_BASE", "/var/tmp/geerties-pt-v35"))

MATRICES = {
    "exp2_ablation_go763": [
        ("--suite", "go763", "--residency-mode", "two-state", "--n-vms", "16", "--pool-mib", "3072", "--high-mib", "2560", "--zswap-max-mib", "256", "--stagger-s", "5.0", "--tag", "exp2-go763-n16-3g-twostate"),
        ("--suite", "go763", "--residency-mode", "three-state", "--n-vms", "16", "--pool-mib", "3072", "--high-mib", "2560", "--zswap-max-mib", "256", "--stagger-s", "5.0", "--tag", "exp2-go763-n16-3g-threestate"),
    ],
    "exp2_ablation_mixed": [
        ("--suite", "mixed-n8", "--residency-mode", "two-state", "--n-vms", "8", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "256", "--stagger-s", "5.0", "--tag", "exp2-mixed-n8-4g-twostate"),
        ("--suite", "mixed-n8", "--residency-mode", "three-state", "--n-vms", "8", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "256", "--stagger-s", "5.0", "--tag", "exp2-mixed-n8-4g-threestate"),
    ],
    "exp3_go763_6g_sweep": [
        ("--suite", "go763", "--residency-mode", "three-state", "--n-vms", "8", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "10.0", "--tag", "exp3-go763-6g-n8"),
        ("--suite", "go763", "--residency-mode", "three-state", "--n-vms", "12", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "10.0", "--tag", "exp3-go763-6g-n12"),
        ("--suite", "go763", "--residency-mode", "three-state", "--n-vms", "16", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "10.0", "--tag", "exp3-go763-6g-n16"),
        ("--suite", "go763", "--residency-mode", "three-state", "--n-vms", "20", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "10.0", "--tag", "exp3-go763-6g-n20"),
        ("--suite", "go763", "--residency-mode", "three-state", "--n-vms", "24", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "10.0", "--tag", "exp3-go763-6g-n24"),
    ],
    "exp4_swe55_6g_burst": [
        ("--suite", "swe55-mixed-n12", "--residency-mode", "three-state", "--n-vms", "12", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "0.9", "--tag", "exp4-swe55-6g-n12-r1"),
        ("--suite", "swe55-mixed-n12", "--residency-mode", "three-state", "--n-vms", "12", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "0.9", "--tag", "exp4-swe55-6g-n12-r2"),
        ("--suite", "swe55-mixed-n12", "--residency-mode", "three-state", "--n-vms", "12", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "0.9", "--tag", "exp4-swe55-6g-n12-r3"),
        ("--suite", "swe55-mixed-n16", "--residency-mode", "three-state", "--n-vms", "16", "--pool-mib", "6144", "--high-mib", "5632", "--zswap-max-mib", "384", "--stagger-s", "0.65", "--tag", "exp4-swe55-6g-n16-r1"),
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
    suite = parse_flag(argv, "--suite")
    n_vms = int(parse_flag(argv, "--n-vms", "8"))
    boot_wave_size = int(parse_flag(argv, "--boot-wave-size", "4"))

    fd_info = ensure_fd_limit(n_vms, boot_wave_size=boot_wave_size, reclaim_workers=6)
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
            "from pt_v35_daemon import load_v35_specs, prepare_disks_v35; "
            "specs, _ = load_v35_specs(%r, %d); prepare_disks_v35(Path(%r), specs)"
            % (str(HOST_SRC_DIR), suite, n_vms, str(work_dir)),
        ],
        check=True,
    )

    cg_root = Path("/sys/fs/cgroup") / f"PhaseTieing-v35-{tag}"
    control_cg = cg_root / "control"
    cleanup_cg(cg_root)
    cg_root.mkdir()
    (cg_root / "cpuset.mems").write_text("1")
    (cg_root / "cpuset.cpus").write_text("32-63,96-127")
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
        out_json = V35_DIR / f"{tag}-summary.json"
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
