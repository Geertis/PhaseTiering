#!/usr/bin/env python3
"""Sequential batch orchestrator for PhaseTiering v3.2 ALTS ablation matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

BASE = Path("/r0/home/geerties/HW/report/261207_PhaseTiering_v3.2_语义透传")
RUNNER = BASE / "run_v32_ablation.py"

MATRICES = {
    "phase1-rest": [
        ("--suite", "dp-n2", "--arm", "ample", "--pool-mib", "28672", "--high-mib", "28672", "--zswap-max-mib", "0", "--wait-target-mib", "128", "--tag", "dp-n2-ample"),
        ("--suite", "dp-n2", "--arm", "v31-blind-mglru", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "dp-n2-v31-blind-mglru"),
        ("--suite", "dp-n2", "--arm", "baseline-short500ms", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "dp-n2-baseline-short500ms"),
        ("--suite", "dp-n2", "--arm", "baseline-chrono-lru", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "dp-n2-baseline-chrono-lru"),
    ],
    "phase2-std6g": [
        ("--suite", "classic-n4", "--arm", "ample", "--pool-mib", "28672", "--high-mib", "28672", "--zswap-max-mib", "0", "--wait-target-mib", "128", "--tag", "n4-std6g-ample"),
        ("--suite", "classic-n4", "--arm", "v31-blind-mglru", "--pool-mib", "6144", "--high-mib", "5760", "--zswap-max-mib", "1536", "--wait-target-mib", "128", "--tag", "n4-std6g-v31-blind-mglru"),
        ("--suite", "classic-n4", "--arm", "v32-semantic", "--pool-mib", "6144", "--high-mib", "5760", "--zswap-max-mib", "1536", "--wait-target-mib", "128", "--tag", "n4-std6g-v32-semantic"),
    ],
    "phase2-tight": [
        ("--suite", "classic-n4", "--arm", "v31-blind-mglru", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "n4-tight-v31-blind-mglru"),
        ("--suite", "classic-n4", "--arm", "baseline-short500ms", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "n4-tight-baseline-short500ms"),
        ("--suite", "classic-n4", "--arm", "baseline-chrono-lru", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "n4-tight-baseline-chrono-lru"),
        ("--suite", "classic-n4", "--arm", "v32-semantic", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "128", "--wait-target-mib", "128", "--tag", "n4-tight-v32-semantic"),
    ],
}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", choices=tuple(MATRICES.keys()), required=True)
    args = p.parse_args()
    runs = MATRICES[args.matrix]
    for idx, argv in enumerate(runs, 1):
        tag = argv[-1]
        out_json = BASE / f"{tag}-summary.json"
        if out_json.exists():
            print(f"[{idx}/{len(runs)}] SKIP already completed: {tag}", flush=True)
            continue
        print(f"\n[{idx}/{len(runs)}] LAUNCHING {tag} ...", flush=True)
        cmd = [sys.executable, str(RUNNER), *argv]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[{idx}/{len(runs)}] FAILED {tag} rc={r.returncode}", file=sys.stderr, flush=True)
            return r.returncode
    print(f"\nALL {len(runs)} RUNS IN {args.matrix} COMPLETED CLEANLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
