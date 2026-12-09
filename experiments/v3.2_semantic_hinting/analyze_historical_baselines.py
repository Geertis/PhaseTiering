#!/usr/bin/env python3
"""Extract exact ALTS metrics for historical 6 GiB classic-n4 baselines (ample, pressure, static, v21, v22)
from /r0/home/geerties/HW/report/261127_SSD_6GiB_共同预算/runs/fullssd-cap6-n4-b* and v3.1."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import statistics

HIST_ROOT = Path("/r0/home/geerties/HW/report/261127_SSD_6GiB_共同预算/runs")
V31_DIR = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.1_Host分层摸底")
OUT_JSON = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传/historical_baselines_alts.json")

GIB = 1 << 30
MIB = 1 << 20


def parse_after_log(path: Path) -> dict[str, int]:
    out = {"pswpin": 0, "pswpout": 0, "pgmajfault": 0, "oom_kill": 0}
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        p = line.split()
        if len(p) == 2 and p[0] in out and p[1].isdigit():
            out[p[0]] = int(p[1])
    return out


def parse_selector_log(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    if not path.exists():
        return out
    for line in path.read_text(errors="replace").splitlines():
        p = line.split()
        if len(p) == 2 and p[1].isdigit():
            out[p[0]] = int(p[1])
    return out


def compute_pool_dram_integral(l1_path: Path, t_start_ns: int | None, t_end_ns: int | None) -> tuple[float, float, float]:
    """Return (dram_integral_gib_s, peak_mib, mean_mib) of parent memory_pool during [t_start_ns, t_end_ns]."""
    prev_t = None
    prev_b = None
    integral = 0.0
    peak = 0
    dur = 0.0
    with gzip.open(l1_path, "rt") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            mp = rec.get("memory_pool")
            if not mp or mp.get("current_bytes") is None:
                continue
            t = int(rec["monotonic_ns"])
            if t_start_ns is not None and t < t_start_ns:
                continue
            if t_end_ns is not None and t > t_end_ns:
                break
            cur = int(mp["current_bytes"])
            pk = int(mp.get("peak_bytes") or cur)
            if pk > peak:
                peak = pk
            if prev_t is not None and t > prev_t:
                dt = (t - prev_t) / 1e9
                integral += (prev_b / GIB) * dt
                dur += dt
            prev_t = t
            prev_b = cur
    mean_mib = (integral / dur * 1024.0) if dur > 0 else 0.0
    return round(integral, 2), round(peak / MIB, 2), round(mean_mib, 1)


def analyze_run(run_dir: Path) -> dict:
    st = json.loads((run_dir / "status.json").read_text())
    rel_evs = st.get("release_events") or []
    comp_evs = st.get("completion_events") or []
    t_start_ns = min((int(e["monotonic_ns"]) for e in rel_evs if "monotonic_ns" in e), default=None)
    t_end_ns = max((int(e["monotonic_ns"]) for e in comp_evs if "monotonic_ns" in e), default=None)

    dram_int, peak_mib, mean_mib = compute_pool_dram_integral(run_dir / "l1-resources.jsonl.gz", t_start_ns, t_end_ns)

    slots = []
    tot_in = tot_out = tot_maj = tot_oom = 0
    for i in range(4):
        sdir = run_dir / f"slot-{i}"
        after = parse_after_log(sdir / "after.log")
        sel = parse_selector_log(sdir / "guest-selector-final.txt")
        res_p = sdir / "guest-out" / "result.json"
        e2e = p99 = None
        case_name = f"slot-{i}"
        if res_p.exists():
            res = json.loads(res_p.read_text())
            e2e = res.get("e2e_s")
            steps = res.get("steps") or []
            times = [x["elapsed_s"] for x in steps if not x.get("skipped")]
            if len(times) >= 2:
                p99 = statistics.quantiles(times, n=100, method="inclusive")[98]
            elif times:
                p99 = times[0]
        man_p = sdir / "manifest.json"
        if man_p.exists():
            man = json.loads(man_p.read_text())
            case_name = man.get("case") or man.get("name") or case_name
        tot_in += after["pswpin"]
        tot_out += after["pswpout"]
        tot_maj += after["pgmajfault"]
        tot_oom += after["oom_kill"]
        slots.append({
            "lane": i,
            "case": case_name,
            "e2e_s": round(e2e, 3) if e2e is not None else None,
            "tool_p99_s": round(p99, 4) if p99 is not None else None,
            **after,
            "v152_scored": sel.get("v152_scored", 0),
            "v152_reordered": sel.get("v152_reordered", 0),
        })

    rwr_swap = round(tot_in / tot_out, 4) if tot_out > 0 else 0.0
    return {
        "run": run_dir.name,
        "parent_dram_gib_s": dram_int,
        "parent_peak_mib": peak_mib,
        "parent_mean_mib": mean_mib,
        "guest_pswpout": tot_out,
        "guest_pswpin": tot_in,
        "guest_pgmajfault": tot_maj,
        "guest_oom_kill": tot_oom,
        "rwr_swap": rwr_swap,
        "mean_e2e_s": round(statistics.mean(s["e2e_s"] for s in slots if s["e2e_s"] is not None), 3),
        "mean_tool_p99_s": round(statistics.mean(s["tool_p99_s"] for s in slots if s["tool_p99_s"] is not None), 3),
        "slots": slots,
    }


def main() -> None:
    arms = ("ample", "pressure", "static", "v21", "v22")
    by_arm: dict[str, list[dict]] = {a: [] for a in arms}
    for b in range(1, 6):
        for a in arms:
            d = HIST_ROOT / f"fullssd-cap6-n4-b{b}-{a}"
            if d.exists():
                by_arm[a].append(analyze_run(d))

    # Compute medians/means across 5 blocks and PCPS relative to ample
    ample_dram_mean = statistics.mean(r["parent_dram_gib_s"] for r in by_arm["ample"])
    summary = {}
    for a in arms:
        runs = by_arm[a]
        dram_m = statistics.mean(r["parent_dram_gib_s"] for r in runs)
        dram_saved = max(0.0, ample_dram_mean - dram_m)
        pout_m = statistics.mean(r["guest_pswpout"] for r in runs)
        pin_m = statistics.mean(r["guest_pswpin"] for r in runs)
        maj_m = statistics.mean(r["guest_pgmajfault"] for r in runs)
        rwr_m = pin_m / pout_m if pout_m > 0 else 0.0
        pcps_swap = ((pout_m + pin_m) / 1000.0 / dram_saved) if dram_saved > 1.0 else None
        per_case = {}
        for i, cname in enumerate(("dask", "numba", "pydicom", "streamlink")):
            per_case[cname] = {
                "e2e_mean": round(statistics.mean(r["slots"][i]["e2e_s"] for r in runs), 2),
                "p99_mean": round(statistics.mean(r["slots"][i]["tool_p99_s"] for r in runs), 3),
                "pswpout_mean": round(statistics.mean(r["slots"][i]["pswpout"] for r in runs), 0),
                "pswpin_mean": round(statistics.mean(r["slots"][i]["pswpin"] for r in runs), 0),
                "pgmajfault_mean": round(statistics.mean(r["slots"][i]["pgmajfault"] for r in runs), 0),
            }
        summary[a] = {
            "blocks": len(runs),
            "parent_dram_gib_s_mean": round(dram_m, 2),
            "dram_saved_gib_s": round(dram_saved, 2),
            "parent_peak_mib_mean": round(statistics.mean(r["parent_peak_mib"] for r in runs), 1),
            "parent_mean_mib": round(statistics.mean(r["parent_mean_mib"] for r in runs), 1),
            "guest_pswpout_mean": round(pout_m, 0),
            "guest_pswpin_mean": round(pin_m, 0),
            "guest_pgmajfault_mean": round(maj_m, 0),
            "rwr_swap": round(rwr_m, 4),
            "pcps_swap_kpages_per_gibs": round(pcps_swap, 3) if pcps_swap is not None else None,
            "mean_e2e_s": round(statistics.mean(r["mean_e2e_s"] for r in runs), 2),
            "mean_tool_p99_s": round(statistics.mean(r["mean_tool_p99_s"] for r in runs), 3),
            "per_case": per_case,
        }

    # Also compute v3.1 6 GiB DRAM integral from its timeseries
    v31_sum = json.loads((V31_DIR / "v31-classic-n4-pool6144m-zswap1536m-summary.json").read_text())
    v31_ts = json.loads((V31_DIR / "v31-classic-n4-pool6144m-zswap1536m-timeseries.json").read_text())
    v31_int = 0.0
    for j in range(1, len(v31_ts)):
        dt = v31_ts[j]["t_s"] - v31_ts[j - 1]["t_s"]
        v31_int += (v31_ts[j - 1]["parent_cur_mib"] / 1024.0) * dt
    v31_pg = v31_sum["parent_paging"]
    v31_saved = max(0.0, ample_dram_mean - v31_int)
    v31_tot_io = v31_pg["zswpout"] + v31_pg["zswpin"] + v31_pg["pswpout"] + v31_pg["pswpin"]
    summary["v31_6gib_ref"] = {
        "parent_dram_gib_s": round(v31_int, 2),
        "dram_saved_vs_hist_ample_gib_s": round(v31_saved, 2),
        "parent_peak_mib": v31_sum["parent_peak_mib"],
        "parent_mean_mib": round(v31_int / max(1.0, v31_ts[-1]["t_s"]) * 1024.0, 1),
        "zswpout": v31_pg["zswpout"],
        "zswpin": v31_pg["zswpin"],
        "rwr": round(v31_pg["zswpin"] / v31_pg["zswpout"], 4),
        "pcps_kpages_per_gibs": round(v31_tot_io / 1000.0 / v31_saved, 3) if v31_saved > 1.0 else None,
        "mean_e2e_s": v31_sum["mean_e2e_s"],
        "mean_tool_p99_s": v31_sum["mean_tool_p99_s"],
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

