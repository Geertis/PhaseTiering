"""Observe one SSD Sandbox and publish a frozen peak forecast asynchronously."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_baselines"))
from profile_v181 import FrozenProfile, Observations, PROFILE_VERSIONS, Tail


def release_initialization_memory():
    """Return unused allocator pages once, before the worker signals readiness."""
    import ctypes
    import gc

    def anonymous_kib():
        return next(int(row.split()[1]) for row in Path("/proc/self/smaps_rollup").read_text().splitlines()
                    if row.startswith("Anonymous:"))

    before = anonymous_kib()
    gc.collect()
    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes = [ctypes.c_size_t]
    trim.restype = ctypes.c_int
    trim(0)
    return dict(anonymous_before_kib=before, anonymous_after_kib=anonymous_kib())


def append_sample(observations, guest):
    stamp = guest["guest_monotonic_ns"] / 1e9
    if observations.times and stamp <= observations.times[-1]:
        return
    usage = guest.get("cpu_stat", {}).get("usage_usec")
    processes = guest.get("process_memory")
    if usage is None or not processes or not guest.get("memory_numa_stat"):
        return
    pids = []
    for process in processes["rows"]:
        group = process["cgroup"].partition("0::")[2]
        if group == "/agent-workload" or group.startswith("/agent-workload/"):
            pids.append(process["pid"])
    observations.sample(json.dumps(dict(time_s=stamp, cpu_stat=f"usage_usec {usage}",
                                        pids=pids, memory_numa_stat=guest["memory_numa_stat"],
                                        memory_current=guest["memory_current"])))


class ObservedIntervals:
    """Supply inferred resource episodes to the frozen model in Guest time."""

    def __init__(self):
        self.last_stamp = None
        self.open_id = None
        self.valid = False

    def observe(self, seen, stamp, state):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return
        # A gap or UNKNOWN censors the open episode. Its final duration and
        # memory footprint cannot be used as a completed-tool feature.
        if state not in ("active", "wait") or (self.last_stamp is not None and
                                              stamp - self.last_stamp > 1.):
            if self.open_id is not None:
                del seen.requests[self.open_id]
                self.open_id = None
        self.last_stamp = stamp
        self.valid = state in ("active", "wait")
        if not self.valid:
            return
        if seen.clock is None:
            seen.clock = stamp
        if state == "active" and self.open_id is None:
            self.open_id = stamp
            seen.requests[stamp] = (stamp, float("inf"))
        elif state == "wait" and self.open_id is not None:
            seen.requests[self.open_id] = (self.open_id, stamp)
            self.open_id = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("lane", type=int)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--phase-source", choices=("agent", "autonomous"), default="agent")
    parser.add_argument("--model-version", choices=PROFILE_VERSIONS, default="v1.8.1")
    parser.add_argument("--trim-bootstrap", action="store_true")
    args = parser.parse_args()
    profile = FrozenProfile(args.freeze, args.prior, args.model_version)
    if args.trim_bootstrap:
        print(json.dumps(release_initialization_memory()), flush=True)
    key = f"slot-{args.lane}"
    out = args.run / key
    samples = Tail(out / "host-capacity.jsonl")
    events = Tail(out / "replay.log") if args.phase_source == "agent" else None
    intervals = ObservedIntervals() if events is None else None
    seen = Observations()
    previous = -1
    (args.output / f"{key}.ready").write_text(f"{os.getpid()}\n")
    while not out.is_dir():
        time.sleep(.05)
    with (args.output / f"{key}-predictions.jsonl").open("w", buffering=1) as ledger:
        while not (args.run / "barrier" / f"lane{args.lane}.done").exists():
            if events is not None:
                for row in events.read():
                    seen.event(row)
            for row in samples.read():
                data = json.loads(row)
                if data.get("event") == "sample" and data.get("guest_fresh"):
                    guest = data["guest"]
                    if intervals is not None:
                        state = (data.get("host_phase") or {}).get("state")
                        intervals.observe(seen, guest["guest_monotonic_ns"] / 1e9, state)
                    append_sample(seen, guest)
            state = seen.latest(previous) if intervals is None or intervals.valid else None
            if state is not None:
                previous, trace, item = state
                start = time.monotonic()
                cpu = time.process_time_ns()
                p1, p5 = profile.predict(trace, item)
                record = dict(version=profile.version, sandbox=key, origin_s=float(trace.ticks[-1]),
                              phase_source=args.phase_source, charge_mib=float(item[0][0, 0, -1]), peak_1s_p90_mib=float(p1),
                              peak_5s_p90_mib=float(p5), inference_s=time.monotonic() - start,
                              cpu_ns=time.process_time_ns() - cpu)
                tmp = args.output / f"{key}-profile.tmp"
                record["publish_started_monotonic_ns"] = time.monotonic_ns()
                tmp.write_text(json.dumps(record, allow_nan=False) + "\n")
                tmp.replace(args.output / f"{key}-profile.json")
                record["published_by_monotonic_ns"] = time.monotonic_ns()
                ledger.write(json.dumps(record, allow_nan=False) + "\n")
            time.sleep(.05)


if __name__ == "__main__":
    main()
