#!/usr/bin/env python3
"""Compute complete ALTS comparison tables from PhaseTiering v3.2 summary JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

BASE = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传")


def load_summary(tag: str) -> dict | None:
    p = BASE / f"{tag}-summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def format_group(title: str, ample_tag: str, arm_tags: list[str]) -> str:
    ample = load_summary(ample_tag)
    if not ample:
        return f"### {title}\n(Missing ample reference: {ample_tag})\n"
    ample_dram = ample["alts"]["parent_dram_gib_s"]
    ample_slot_dram = ample["alts"]["sum_slot_dram_gib_s"]

    lines = [
        f"### {title}",
        "",
        "| Arm | OK | Mean E2E (s) | Mean p99 (s) | Peak (MiB) | Parent DRAM (GiB·s) | DRAM Saved (GiB·s) | PageOut (k) | PageIn (k) | SSD wb/in (k) | **RWR** | **PCPS** (kPg/GiB·s) | FCR_500ms | **FCR_next1** | **FCR_next3** | **WFB_mean** | Host Ctrl CPU (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for tag in [ample_tag, *arm_tags]:
        d = load_summary(tag)
        if not d:
            lines.append(f"| `{tag}` | MISSING | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        a = d["alts"]
        pout = a["traj_total_pageouts"]
        pin = a["traj_total_pageins"]
        saved = max(0.0, ample_dram - a["parent_dram_gib_s"])
        pcps = ((pout + pin) / 1000.0 / saved) if saved > 1.0 else None
        f500 = f"{a['fcr_500ms']*100:.1f}%" if a["fcr_500ms"] is not None else "—"
        f1 = f"{a['fcr_next1']*100:.1f}%" if a["fcr_next1"] is not None else "—"
        f3 = f"{a['fcr_next3']*100:.1f}%" if a["fcr_next3"] is not None else "—"
        rwr_s = f"{a['rwr']*100:.1f}%" if pout > 0 else "—"
        pcps_s = f"{pcps:.2f}" if pcps is not None else "—"
        ok = f"{d['completed_ok']}/{d['n_vms']} (OOM={d['host_oom_kill']}/{d['guest_oom_total']})"
        lines.append(
            f"| `{d['arm']}` | {ok} | {d['mean_e2e_s']:.2f} | {d['mean_tool_p99_s']:.3f} | "
            f"{d['parent_peak_mib']:.1f} | {a['parent_dram_gib_s']:.1f} | {saved:.1f} | "
            f"{pout/1000:.1f} | {pin/1000:.1f} | {a['traj_zswpwb']/1000:.1f}/{a['traj_pswpin']/1000:.1f} | "
            f"{rwr_s} | {pcps_s} | {f500} | {f1} | {f3} | {a['wfb_mean_pages']:.0f} | {a['host_ctrl_cpu_s']:.1f} |"
        )

    lines.append("")
    lines.append("#### Per-Workload Breakdown")
    lines.append("")
    lines.append("| Arm | Workload | E2E (s) | p50 (ms) | p99 (s) | Slot DRAM (GiB·s) | PageOut (k) | PageIn (k) | RWR | FCR_500ms | FCR_next1 | WFB_mean | Min/Mean WAIT non-zsw (MiB) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for tag in [ample_tag, *arm_tags]:
        d = load_summary(tag)
        if not d:
            continue
        for s in d["slots"]:
            cname = s["case"].split("__")[-1].split("-")[0]
            pg = s["traj_paging"]
            pout = pg["zswpout"] + pg["pswpout"]
            pin = pg["zswpin"] + pg["pswpin"]
            f500 = f"{s['fcr_500ms']*100:.1f}%" if s["fcr_500ms"] is not None else "—"
            f1 = f"{s['fcr_next1']*100:.1f}%" if s["fcr_next1"] is not None else "—"
            rwr_s = f"{s['rwr']*100:.1f}%" if pout > 0 else "—"
            p50_ms = f"{s['tool_p50_s']*1000:.1f}" if s["tool_p50_s"] is not None else "—"
            mw = f"{s['min_wait_non_zswap_mib'] or 0:.0f}/{s['mean_wait_non_zswap_mib'] or 0:.0f}"
            lines.append(
                f"| `{d['arm']}` | {cname} | {s['e2e_s']:.2f} | {p50_ms} | {s['tool_p99_s']:.3f} | "
                f"{s['dram_gib_s']:.1f} | {pout/1000:.1f} | {pin/1000:.1f} | {rwr_s} | {f500} | {f1} | "
                f"{s['wfb_mean_pages']:.0f} | {mw} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=("phase1", "phase2-std6g", "phase2-tight", "all"), default="all")
    args = p.parse_args()
    out = []
    if args.group in ("phase1", "all"):
        out.append(format_group(
            "Phase 1: dp-n2 Tight Pool (3584 MiB DRAM / 128 MiB zswap / 128 MiB WAIT target, direct=on)",
            "dp-n2-ample",
            ["dp-n2-v31-blind-mglru", "dp-n2-baseline-short500ms", "dp-n2-baseline-chrono-lru", "dp-n2-v32-semantic"],
        ))
    if args.group in ("phase2-std6g", "all"):
        out.append(format_group(
            "Phase 2-A: classic-n4 Standard 6 GiB Pool (6144 MiB DRAM / 1536 MiB zswap / 128 MiB WAIT target, direct=on)",
            "n4-std6g-ample",
            ["n4-std6g-v31-blind-mglru", "n4-std6g-v32-semantic"],
        ))
    if args.group in ("phase2-tight", "all"):
        out.append(format_group(
            "Phase 2-B: classic-n4 Tight High-Density Pool (4096 MiB DRAM / 128 MiB zswap / 128 MiB WAIT target, direct=on)",
            "n4-std6g-ample",
            ["n4-tight-v31-blind-mglru", "n4-tight-baseline-short500ms", "n4-tight-baseline-chrono-lru", "n4-tight-v32-semantic"],
        ))
    print("\n".join(out))


if __name__ == "__main__":
    main()

