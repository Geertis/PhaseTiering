#!/usr/bin/env python3
"""
fd_limits.py — File descriptor budgeting, RLIMIT_NOFILE raising, and preflight
verification for PhaseTiering v3 unified host controllers (pure stdlib).

Each managed VM slot in the unified controller holds 3 persistent FDs:
  1. AF_UNIX hybrid-vsock stream (VsockMuxClient.sock)
  2. /proc/<vmm_pid>/pagemap (HostVMHelper.pm_fd)
  3. pidfd_open(vmm_pid) (HostVMHelper.pidfd)
(Child stdout/stderr vm.log is closed in the controller immediately after Popen.)

Under Linux/systemd defaults (soft RLIMIT_NOFILE=1024), high-concurrency sweeps
(e.g. 250-330+ VMs) exhaust the soft FD table with Errno 24 (EMFILE) mid-boot.
This module estimates FD demand before launching VMs, attempts to raise the soft
limit (and hard limit when permitted) to >= 65536 without ever lowering a higher
existing limit, verifies the actual effective soft limit from the kernel, and
fails fast with actionable remediation if the effective limit is still too low.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import resource
import sys
from typing import Any

DEFAULT_TARGET_NOFILE = 65536
PERSISTENT_FDS_PER_VM = 3
FD_HEADROOM_MIN = 128


class InsufficientFDLimitError(RuntimeError):
    """Raised when effective RLIMIT_NOFILE soft limit cannot satisfy target VM concurrency."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = details or {}


def default_target_nofile() -> int:
    raw = os.environ.get("PHASETIERING_LIMIT_NOFILE", "").strip()
    if not raw:
        return DEFAULT_TARGET_NOFILE
    try:
        val = int(raw)
        return val if val > 0 else DEFAULT_TARGET_NOFILE
    except ValueError:
        return DEFAULT_TARGET_NOFILE


def default_auto_raise_nofile() -> bool:
    raw = os.environ.get("PHASETIERING_AUTO_RAISE_NOFILE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def format_rlimit(val: int) -> str:
    return "unlimited" if val == resource.RLIM_INFINITY else str(val)


def _rlim_lt(limit: int, threshold: int) -> bool:
    return limit != resource.RLIM_INFINITY and limit < threshold


def _next_power_of_two(val: int) -> int:
    if val <= 1:
        return 1
    return 1 << (val - 1).bit_length()


def count_open_fds() -> int:
    """Return open FD count for the current process, or -1 if unavailable (e.g. EMFILE)."""
    try:
        # os.listdir opens 1 directory FD during the scan; exclude it from the count.
        return max(0, len(os.listdir("/proc/self/fd")) - 1)
    except OSError:
        return -1


def read_nr_open() -> int | None:
    """Return kernel per-process hard cap /proc/sys/fs/nr_open, if readable."""
    try:
        val = int(Path("/proc/sys/fs/nr_open").read_text().strip())
        return val if val > 0 else None
    except (OSError, ValueError):
        return None


def estimate_fd_requirement(
    n_vms: int,
    *,
    boot_wave_size: int = 4,
    reclaim_workers: int = 6,
    per_vm_fds: int = PERSISTENT_FDS_PER_VM,
    current_open_fds: int | None = None,
    min_recommended_nofile: int = DEFAULT_TARGET_NOFILE,
) -> dict[str, int]:
    """Estimate total FD budget needed for `n_vms` concurrent VMs plus transient headroom."""
    n = max(0, int(n_vms))
    wave = max(1, int(boot_wave_size))
    workers = max(1, int(reclaim_workers))
    per_vm = max(1, int(per_vm_fds))
    if current_open_fds is None:
        detected = count_open_fds()
        cur_open = detected if detected >= 0 else 16
    else:
        cur_open = max(0, int(current_open_fds))

    persistent_vm_fds = n * per_vm
    # Transient FDs: boot wave spawn (vm.log closed right after Popen, Popen errpipe,
    # vsock handshake, maps/log scan, disk prep) + runtime (epoll, reclaim threads,
    # cgroup/proc reads, Cloud Hypervisor HTTP API sockets, JSON output).
    boot_transient_fds = wave * 2 + 16
    runtime_transient_fds = workers * 4 + 32
    transient_fds = boot_transient_fds + runtime_transient_fds
    # Headroom scales with N (+1 FD/VM cushion, floor 128) to cover transient spikes or
    # callers retaining an extra per-VM descriptor.
    safety_headroom = max(FD_HEADROOM_MIN, n)

    required_fds = cur_open + persistent_vm_fds + transient_fds + safety_headroom
    recommended_nofile = max(int(min_recommended_nofile), _next_power_of_two(required_fds))
    return {
        "n_vms": n,
        "per_vm_fds": per_vm,
        "boot_wave_size": wave,
        "reclaim_workers": workers,
        "current_open_fds": cur_open,
        "persistent_vm_fds": persistent_vm_fds,
        "transient_fds": transient_fds,
        "safety_headroom": safety_headroom,
        "required_fds": required_fds,
        "recommended_nofile": recommended_nofile,
    }


def ensure_fd_limit(
    n_vms: int,
    *,
    boot_wave_size: int = 4,
    reclaim_workers: int = 6,
    per_vm_fds: int = PERSISTENT_FDS_PER_VM,
    target_nofile: int | None = None,
    auto_raise: bool | None = None,
) -> dict[str, Any]:
    """
    Estimate FD demand for `n_vms`, raise RLIMIT_NOFILE when permitted, verify the
    effective soft limit, and raise InsufficientFDLimitError if it remains too low.
    """
    target = default_target_nofile() if target_nofile is None else max(0, int(target_nofile))
    do_raise = default_auto_raise_nofile() if auto_raise is None else bool(auto_raise)

    est = estimate_fd_requirement(
        n_vms,
        boot_wave_size=boot_wave_size,
        reclaim_workers=reclaim_workers,
        per_vm_fds=per_vm_fds,
        min_recommended_nofile=max(DEFAULT_TARGET_NOFILE, target),
    )
    required_fds = est["required_fds"]
    recommended_nofile = est["recommended_nofile"]
    desired = max(target, required_fds) if target > 0 else recommended_nofile

    orig_soft, orig_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    nr_open = read_nr_open()
    if nr_open is not None and desired > nr_open:
        desired = nr_open

    raise_err: str | None = None
    if do_raise and _rlim_lt(orig_soft, desired):
        if orig_hard == resource.RLIM_INFINITY or orig_hard >= desired:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (desired, orig_hard))
            except (OSError, ValueError) as exc:
                raise_err = str(exc)
        else:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (desired, desired))
            except (OSError, ValueError) as exc:
                raise_err = str(exc)
                if _rlim_lt(orig_soft, orig_hard):
                    try:
                        resource.setrlimit(resource.RLIMIT_NOFILE, (orig_hard, orig_hard))
                    except (OSError, ValueError):
                        pass

    # Re-query the kernel to verify the actual effective soft/hard limits.
    eff_soft, eff_hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    info: dict[str, Any] = {
        **est,
        "target_nofile": target,
        "desired_nofile": desired,
        "auto_raise": do_raise,
        "orig_soft": orig_soft,
        "orig_hard": orig_hard,
        "effective_soft": eff_soft,
        "effective_hard": eff_hard,
        "nr_open": nr_open,
        "raised": (eff_soft != orig_soft) or (eff_hard != orig_hard),
        "raise_error": raise_err,
    }

    if _rlim_lt(eff_soft, required_fds):
        nr_note = (
            f"; kernel fs.nr_open={nr_open} is also below required={required_fds} "
            f"(raise sysctl fs.nr_open)"
            if (nr_open is not None and nr_open < required_fds)
            else ""
        )
        raise_note = f" [auto-raise to {desired} failed: {raise_err}]" if raise_err else ""
        msg = (
            f"Insufficient RLIMIT_NOFILE for n_vms={est['n_vms']}: "
            f"effective soft={format_rlimit(eff_soft)} hard={format_rlimit(eff_hard)}, "
            f"estimated required={required_fds} FDs "
            f"(persistent={est['persistent_vm_fds']} [{est['n_vms']}x{est['per_vm_fds']}: "
            f"vsock+pagemap+pidfd], open_now={est['current_open_fds']}, "
            f"transient={est['transient_fds']}, headroom={est['safety_headroom']}). "
            f"Raise service/shell FD limit to at least {recommended_nofile} "
            f"(e.g., systemd LimitNOFILE={recommended_nofile} or `ulimit -n {recommended_nofile}`) "
            f"and verify the effective soft limit via /proc/<pid>/limits before retrying."
            f"{nr_note}{raise_note}"
        )
        raise InsufficientFDLimitError(msg, details=info)

    return info


def format_fd_preflight_summary(info: dict[str, Any]) -> str:
    return (
        f"FD preflight OK for n={info['n_vms']}: "
        f"RLIMIT_NOFILE soft={format_rlimit(info['effective_soft'])} "
        f"hard={format_rlimit(info['effective_hard'])} "
        f"(orig={format_rlimit(info['orig_soft'])}:{format_rlimit(info['orig_hard'])}, "
        f"est_required={info['required_fds']}, open_now={info['current_open_fds']})"
    )


def format_emfile_hint(op: str) -> str:
    """Build an actionable EMFILE diagnostic without requiring free file descriptors."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    open_fds = count_open_fds()
    open_str = str(open_fds) if open_fds >= 0 else "at limit"
    rec = (
        max(DEFAULT_TARGET_NOFILE, _next_power_of_two(soft * 2))
        if (soft != resource.RLIM_INFINITY and soft > 0)
        else DEFAULT_TARGET_NOFILE
    )
    return (
        f"{op}: Too many open files (open_fds={open_str}, "
        f"RLIMIT_NOFILE soft={format_rlimit(soft)} hard={format_rlimit(hard)}; "
        f"raise LimitNOFILE to >= {rec})"
    )


def _main() -> int:
    p = argparse.ArgumentParser(description="Preflight check RLIMIT_NOFILE for PhaseTiering concurrency.")
    p.add_argument("--n-vms", type=int, required=True, help="Target concurrent VM count.")
    p.add_argument("--boot-wave-size", type=int, default=4, help="Concurrent VM boot wave size.")
    p.add_argument("--reclaim-workers", type=int, default=6, help="Background reclaim worker thread count.")
    p.add_argument("--limit-nofile", type=int, default=default_target_nofile(), help="Target soft RLIMIT_NOFILE.")
    p.add_argument(
        "--no-auto-raise",
        action="store_true",
        help="Only inspect effective RLIMIT_NOFILE without calling setrlimit.",
    )
    args = p.parse_args()
    try:
        info = ensure_fd_limit(
            args.n_vms,
            boot_wave_size=args.boot_wave_size,
            reclaim_workers=args.reclaim_workers,
            target_nofile=args.limit_nofile,
            auto_raise=not args.no_auto_raise,
        )
    except InsufficientFDLimitError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(format_fd_preflight_summary(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
