#!/usr/bin/env python3
"""
Exp 1A: Analyze real inter-tool WAIT interval distributions across ALL 55 SWE-bench traces
+ 4 classic traces (Dask, Numba, Pydicom, Streamlink) to evaluate whether the Three-State
Residency Model (ACTIVE / WARM-WAIT / COLD-PARKED) has strong empirical time-domain headroom.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

OUT_DIR = Path("/r0/home/geerties/HW/report/261209_PhaseTiering_v3.5_三态高密破墙")
SWE55_CASES_DIR = Path("/r0/home/geerties/HW/report/261201_AgentBenchmark_全轨迹/cases")
SWE55_CSV = Path("/r0/home/geerties/HW/report/261201_AgentBenchmark_全轨迹/单轨迹_2U4G/逐轨迹结果.csv")
CLASSIC_CASES = Path("/r0/home/geerties/HW/Demeter/experiments/agentcgroup-demeter/results/PhaseTieing-concurrent-20261110-v77-hardware-ssd/inputs/cases.json")

THRESHOLDS_S = (3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0)


def parse_iso(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def extract_gaps(tool_calls_path: Path) -> tuple[list[float], int]:
    calls = json.loads(tool_calls_path.read_text())
    gaps: list[float] = []
    prev_end: float | None = None
    for c in calls:
        ts_start = c.get("timestamp")
        ts_end = c.get("end_timestamp") or ts_start
        if ts_start is None:
            continue
        t0 = parse_iso(ts_start)
        t1 = parse_iso(ts_end)
        if prev_end is not None:
            gaps.append(max(0.0, t0 - prev_end))
        prev_end = max(t0, t1)
    return gaps, len(calls)


def summarize_gaps(gaps: list[float], total_e2e_s: float | None = None) -> dict:
    s = sorted(gaps)
    n = len(s)
    tot_wait = sum(s)
    if n == 0:
        return {"n_gaps": 0, "total_wait_s": 0.0}

    def pct(p: float) -> float:
        return round(s[min(n - 1, int(n * p))], 2)

    by_thr = {}
    for thr in THRESHOLDS_S:
        long_g = [g for g in s if g >= thr]
        # Excess time BEYOND thr (actual time spendable in COLD-PARKED!)
        parked_time = sum(g - thr for g in long_g)
        by_thr[f">={int(thr)}s"] = {
            "count": len(long_g),
            "count_pct": round(100.0 * len(long_g) / n, 1),
            "wait_time_share_pct": round(100.0 * sum(long_g) / max(1e-9, tot_wait), 1),
            "parked_time_share_pct": round(100.0 * parked_time / max(1e-9, tot_wait), 1),
        }

    out = {
        "n_gaps": n,
        "total_wait_s": round(tot_wait, 2),
        "mean_s": round(statistics.mean(s), 2),
        "p25_s": pct(0.25),
        "p50_s": pct(0.50),
        "p75_s": pct(0.75),
        "p90_s": pct(0.90),
        "p95_s": pct(0.95),
        "max_s": round(s[-1], 2),
        "thresholds": by_thr,
    }
    if total_e2e_s and total_e2e_s > 0:
        out["total_e2e_s"] = round(total_e2e_s, 2)
        out["wait_fraction_of_e2e_pct"] = round(100.0 * tot_wait / total_e2e_s, 1)
    return out


def main() -> int:
    # 1. Load 55-SWE E2E & peak metadata
    swe_meta = {}
    with SWE55_CSV.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            swe_meta[row["case"]] = {
                "e2e_s": float(row["e2e_s"]),
                "wl_peak_mib": float(row["workload_peak_mib"]),
                "vmm_peak_mib": float(row["vmm_peak_rss_mib"]),
            }

    all_55_gaps: list[float] = []
    tot_55_e2e = 0.0
    per_swe55 = {}
    for case_dir in sorted(SWE55_CASES_DIR.iterdir()):
        tc = case_dir / "tool_calls.json"
        if not tc.exists():
            continue
        name = case_dir.name
        gaps, n_calls = extract_gaps(tc)
        all_55_gaps.extend(gaps)
        e2e = swe_meta.get(name, {}).get("e2e_s")
        if e2e:
            tot_55_e2e += e2e
        per_swe55[name] = {
            "n_calls": n_calls,
            **swe_meta.get(name, {}),
            **summarize_gaps(gaps, e2e),
        }

    # 2. Classic 4 traces
    classic_list = json.loads(CLASSIC_CASES.read_text())
    classic_e2e_ref = {"dask": 274.0, "numba": 838.0, "pydicom": 405.0, "streamlink": 725.0}
    all_classic_gaps: list[float] = []
    per_classic = {}
    for c in classic_list:
        tc = Path(c["trace"]) / "tool_calls.json"
        label = next(k for k in classic_e2e_ref if k in c["name"].lower())
        gaps, n_calls = extract_gaps(tc)
        all_classic_gaps.extend(gaps)
        per_classic[label] = {
            "name": c["name"],
            "n_calls": n_calls,
            **summarize_gaps(gaps, classic_e2e_ref[label]),
        }

    report = {
        "swe55_aggregate": {
            "n_traces": len(per_swe55),
            **summarize_gaps(all_55_gaps, tot_55_e2e),
        },
        "classic4_aggregate": {
            "n_traces": len(per_classic),
            **summarize_gaps(all_classic_gaps, sum(classic_e2e_ref.values())),
        },
        "classic4_per_trace": per_classic,
        "swe55_highlights": {
            k: per_swe55[k]
            for k in ("vaskoz__dailycodingproblem-go-763", "alangpierce__sucrase-800",
                      "fhir__sushi-513", "capricorn86__happy-dom-824", "ceph__go-ceph-889")
            if k in per_swe55
        },
        "swe55_all": per_swe55,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "exp1a_wait_distribution.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    print("=== 55-SWE AGGREGATE ===")
    print(json.dumps(report["swe55_aggregate"], indent=2, ensure_ascii=False))
    print("\n=== CLASSIC-4 AGGREGATE ===")
    print(json.dumps(report["classic4_aggregate"], indent=2, ensure_ascii=False))
    print("\n=== PER-TRACE HIGHLIGHTS ===")
    for k, v in {**per_classic, **report["swe55_highlights"]}.items():
        t10 = v["thresholds"][">=10s"]
        t5 = v["thresholds"][">=5s"]
        print(
            f"  {k:36s}: calls={v['n_calls']:3d} wait%={v.get('wait_fraction_of_e2e_pct',0):5.1f}% "
            f"p50={v['p50_s']:5.2f}s p75={v['p75_s']:5.2f}s p90={v['p90_s']:5.2f}s max={v['max_s']:6.2f}s | "
            f">=5s: {t5['count_pct']:4.1f}%cnt/{t5['parked_time_share_pct']:4.1f}%park | "
            f">=10s: {t10['count_pct']:4.1f}%cnt/{t10['parked_time_share_pct']:4.1f}%park"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
