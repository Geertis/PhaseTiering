#!/usr/bin/env python3
"""
Exp 2: 100% Bit-Exact Predictor Consistency Verification across ALL 14 Real Sandboxes
(8,346 real prediction windows from 261202_SSD_14台_预测输入配对).

Compares:
  - Legacy v2.2: 14 independent profile_worker.py processes (1,822-2,196 MiB steady, 3,679-3,708 MiB peak)
  - Unified v3.4: 1 single process holding 1 shared read-only FrozenProfile v1.6.3 (pure numpy)
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import time

from pt_v34_shared_predictor import (
    DEFAULT_CACHE,
    DEFAULT_FREEZE,
    DEFAULT_PRIOR,
    SandboxPredictorSlot,
    load_shared_v163_profile,
    malloc_trim_now,
    self_memory_mib,
)

OUT_DIR = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.4_统一控制面")
RUN_DIR = Path("/r0/home/geerties/HW/report/261202_SSD_14台_预测输入配对/runs/fullssd-cap6-predict-pair261202-n14-b1-active")
PROF_DIR = Path("/r0/home/geerties/HW/report/261202_SSD_14台_预测输入配对/profiles/fullssd-cap6-predict-pair261202-n14-b1-active")


def main() -> int:
    # 1. Cold build once (and save verified cache), then verify warm verified cache load too
    if DEFAULT_CACHE.exists():
        DEFAULT_CACHE.unlink()
    prof, cold_info = load_shared_v163_profile(DEFAULT_FREEZE, DEFAULT_PRIOR, DEFAULT_CACHE, use_cache=True)
    print("Cold build:", json.dumps(cold_info), flush=True)

    # Also test warm cache load in-process to verify cache metadata & exact structure
    prof_cached, warm_info = load_shared_v163_profile(DEFAULT_FREEZE, DEFAULT_PRIOR, DEFAULT_CACHE, use_cache=True)
    print("Warm cache load:", json.dumps(warm_info), flush=True)
    del prof
    malloc_trim_now()
    prof = prof_cached

    # 2. Load all 14 sandboxes concurrently into ONE single unified daemon memory space
    slots: dict[int, SandboxPredictorSlot] = {}
    gt_records: dict[int, list[dict]] = {}
    for lane in range(14):
        key = f"slot-{lane}"
        slots[lane] = SandboxPredictorSlot(key, phase_source="agent")
        gt_path = PROF_DIR / f"{key}-predictions.jsonl"
        gt_records[lane] = [json.loads(line) for line in gt_path.read_text().splitlines() if line.strip()]

    t_start = time.monotonic()
    cpu_start = time.process_time_ns()

    total_gt = 0
    total_matched = 0
    total_exact_zero_diff = 0
    max_diff_p1 = 0.0
    max_diff_p5 = 0.0
    max_diff_charge = 0.0
    per_slot = []

    for lane in range(14):
        key = f"slot-{lane}"
        slot = slots[lane]
        sdir = RUN_DIR / key

        # Replay exact events from replay.log (matching profile_worker.py behavior)
        # Note: in live run, replay.log events arrive before/alongside host-capacity samples.
        # Feed PT_PROFILE lines in timestamp order interleaved with host-capacity.jsonl.gz!
        replay_lines = (sdir / "replay.log").read_bytes().splitlines(keepends=True)
        ev_queue: list[tuple[float, bytes]] = []
        clock_val = None
        for row in replay_lines:
            if row.startswith(b"PT_PROFILE "):
                parts = row.split()
                if parts[1] == b"clock":
                    clock_val = float(parts[2])
                    slot.feed_event_line(row)
                else:
                    ev_t = float(parts[3])
                    ev_queue.append((ev_t, row))
        ev_idx = 0
        # Build ground-truth lookup by origin_s (rounded to 1e-6)
        gt_list = gt_records[lane]
        gt_by_origin = {round(r["origin_s"], 6): r for r in gt_list}

        preds: dict[float, dict] = {}
        with gzip.open(sdir / "host-capacity.jsonl.gz", "rb") as f:
            for line in f:
                data = json.loads(line)
                if data.get("event") == "sample" and data.get("guest_fresh"):
                    g_ts = data["guest"]["guest_monotonic_ns"] / 1e9
                    while ev_idx < len(ev_queue) and ev_queue[ev_idx][0] <= g_ts:
                        slot.feed_event_line(ev_queue[ev_idx][1])
                        ev_idx += 1
                    slot.feed_guest_sample(data)
                    rec = slot.step_predict(prof)
                    if rec is not None:
                        preds[round(rec["origin_s"], 6)] = rec

        # Flush any remaining events
        while ev_idx < len(ev_queue):
            slot.feed_event_line(ev_queue[ev_idx][1])
            ev_idx += 1

        # Compare every ground-truth window!
        s_matched = 0
        s_exact = 0
        s_max_p1 = 0.0
        s_max_p5 = 0.0
        s_missing = 0
        for g_org, g_rec in gt_by_origin.items():
            u_rec = preds.get(g_org)
            if u_rec is None:
                s_missing += 1
                continue
            d1 = abs(u_rec["peak_1s_p90_mib"] - g_rec["peak_1s_p90_mib"])
            d5 = abs(u_rec["peak_5s_p90_mib"] - g_rec["peak_5s_p90_mib"])
            dc = abs(u_rec["charge_mib"] - g_rec["charge_mib"])
            s_max_p1 = max(s_max_p1, d1)
            s_max_p5 = max(s_max_p5, d5)
            max_diff_p1 = max(max_diff_p1, d1)
            max_diff_p5 = max(max_diff_p5, d5)
            max_diff_charge = max(max_diff_charge, dc)
            if d1 <= 1e-12 and d5 <= 1e-12 and dc <= 1e-12:
                s_matched += 1
            if d1 == 0.0 and d5 == 0.0 and dc == 0.0:
                s_exact += 1

        total_gt += len(gt_by_origin)
        total_matched += s_matched
        total_exact_zero_diff += s_exact
        per_slot.append({
            "slot": key,
            "gt_windows": len(gt_by_origin),
            "unified_windows": len(preds),
            "matched_windows": s_matched,
            "exact_zero_diff": s_exact,
            "missing": s_missing,
            "max_abs_diff_1s_mib": s_max_p1,
            "max_abs_diff_5s_mib": s_max_p5,
        })
        print(
            f"  {key:7s}: gt={len(gt_by_origin):4d} unified={len(preds):4d} matched={s_matched:4d} "
            f"exact0={s_exact:4d} missing={s_missing} max_d1={s_max_p1:.3e} max_d5={s_max_p5:.3e}",
            flush=True,
        )

    wall_s = round(time.monotonic() - t_start, 3)
    cpu_s = round((time.process_time_ns() - cpu_start) / 1e9, 3)
    mem_all_14_live = self_memory_mib()
    malloc_trim_now()
    mem_after_trim = self_memory_mib()

    # Check total legacy CPU recorded inside gt_records
    legacy_infer_cpu_s = round(
        sum(r.get("cpu_ns", 0) for lst in gt_records.values() for r in lst) / 1e9, 3
    )

    report = {
        "n_sandboxes": 14,
        "total_gt_windows": total_gt,
        "total_matched_1e_12": total_matched,
        "total_exact_bit_zero": total_exact_zero_diff,
        "consistency_pct": round(100.0 * total_matched / max(1, total_gt), 6),
        "max_abs_diff_1s_mib": max_diff_p1,
        "max_abs_diff_5s_mib": max_diff_p5,
        "max_abs_diff_charge_mib": max_diff_charge,
        "cold_build": cold_info,
        "warm_cache_load": warm_info,
        "mem_14_slots_loaded_mib": mem_all_14_live,
        "mem_14_slots_trimmed_mib": mem_after_trim,
        "replay_14_wall_s": wall_s,
        "unified_total_cpu_s": cpu_s,
        "legacy_14_worker_infer_cpu_s": legacy_infer_cpu_s,
        "per_slot": per_slot,
    }
    out_path = OUT_DIR / "exp2_predictor_consistency_14vm.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("\n=== EXP 2 SUMMARY ===")
    print(json.dumps({k: v for k, v in report.items() if k != "per_slot"}, indent=2, ensure_ascii=False))
    return 0 if total_matched == total_gt else 1


if __name__ == "__main__":
    raise SystemExit(main())
