#!/usr/bin/env python3
"""Summarize the last v3.5 run from its journal, including partial runs."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path


def stats(values):
    values = sorted(values)
    if values:
        return dict(n=len(values), p95=round(values[math.ceil(0.95 * len(values)) - 1], 6),
                    max=round(values[-1], 6))
    return dict(n=0)


def summarize(lines):
    run = None
    for line in lines:
        if not line.endswith("\n"):
            break  # Only the in-progress last record may be incomplete.
        row = json.loads(line)
        if row["run"] != run:
            run = row["run"]
            counts = Counter()
            metrics = defaultdict(list)
            confirmed = {}
            retries = vmm_retries = 0
            io_peak = {}
            io_last = None
            gates = Counter()
        event = row["event"]
        counts[event] += 1
        if event == "tick":
            for key in ("work_ms", "active", "reserved", "wake_queue", "pressure_age_s"):
                metrics[key].append(row[key])
        elif event == "phase":
            gates[row["phase"]] += 1
        elif event == "grant":
            metrics["wake_wait_s"].append(row["wait_s"])
        elif event == "resume_request":
            retries += int(row["retry"] > 0)
            if not row["retry"]:
                metrics["request_minus_deadline_s"].append(row["t_s"] - row["deadline_s"])
        elif event == "resume_ack":
            confirmed[row["slot"], row["call_id"], row["seq"]] = row["resume_t_s"]
            metrics["ack_latency_s"].append(row["resume_t_s"] - row["resume_request_s"])
            metrics["step_paused_s"].append(row["step_paused_s"])
        elif event == "guest_pong":
            ack = confirmed.get((row["slot"], row["call_id"], row["seq"]))
            if ack is not None:
                metrics["pong_after_ack_s"].append(row["t_s"] - ack)
        elif event == "vmm_exit":
            if row["signal_retries"] is None:
                counts["unreadable_vm_logs"] += 1
            else:
                vmm_retries += row["signal_retries"]
        sample = row.get("sample", row)
        if "residency_io" in sample:
            io_last = sample["residency_io"]
            for key, value in io_last.items():
                if key not in io_peak or value > io_peak[key]["value"]:
                    io_peak[key] = dict(value=value, t_s=row["t_s"])
    if run is None:
        raise ValueError("no complete journal records")
    return dict(run=run, replay_ended=bool(counts["replay_end"]), counts=counts, phases=gates,
                controller_resume_retries=retries, vmm_signal_retry_lines=vmm_retries,
                metrics={k: stats(v) for k, v in metrics.items()},
                residency_peaks=io_peak, residency_last=io_last)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    with args.events.open() as f:
        print(json.dumps(summarize(f), indent=2))
