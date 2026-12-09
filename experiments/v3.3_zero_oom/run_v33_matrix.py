#!/usr/bin/env python3
"""Sequential batch orchestrator for PhaseTiering v3.3 adversarial zero-OOM matrices."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

BASE = Path("/r0/home/geerties/HW/report/261208_PhaseTiering_v3.3_零OOM保障")
RUNNER = BASE / "run_v33_adversarial.py"

MATRICES = {
    "suiteA": [
        ("--suite", "suiteA", "--arm", "noswap-control", "--pool-mib", "2560", "--high-mib", "2560", "--zswap-max-mib", "0", "--tag", "suiteA-noswap-control"),
        ("--suite", "suiteA", "--arm", "v32-no-congestion", "--pool-mib", "2560", "--high-mib", "2048", "--zswap-max-mib", "192", "--tag", "suiteA-v32-no-congestion"),
        ("--suite", "suiteA", "--arm", "v33-guarded", "--pool-mib", "2560", "--high-mib", "2048", "--zswap-max-mib", "192", "--tag", "suiteA-v33-r1"),
        ("--suite", "suiteA", "--arm", "v33-guarded", "--pool-mib", "2560", "--high-mib", "2048", "--zswap-max-mib", "192", "--tag", "suiteA-v33-r2"),
        ("--suite", "suiteA", "--arm", "v33-guarded", "--pool-mib", "2560", "--high-mib", "2048", "--zswap-max-mib", "192", "--tag", "suiteA-v33-r3"),
    ],
    "suiteB1": [
        ("--suite", "suiteB1", "--arm", "v33-guarded", "--pool-mib", "4096", "--high-mib", "3584", "--zswap-max-mib", "128", "--tag", "suiteB1-n4-tight-v33-guarded"),
    ],
    "suiteB2": [
        ("--suite", "suiteB2", "--arm", "v32-no-congestion", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "suiteB2-v32-no-congestion"),
        ("--suite", "suiteB2", "--arm", "v33-guarded", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "suiteB2-v33-r1"),
        ("--suite", "suiteB2", "--arm", "v33-guarded", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "suiteB2-v33-r2"),
        ("--suite", "suiteB2", "--arm", "v33-guarded", "--pool-mib", "3584", "--high-mib", "3072", "--zswap-max-mib", "192", "--tag", "suiteB2-v33-r3"),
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
        r = subprocess.run([sys.executable, str(RUNNER), *argv])
        if r.returncode != 0:
            print(f"[{idx}/{len(runs)}] FAILED {tag} rc={r.returncode}", file=sys.stderr, flush=True)
            return r.returncode
    print(f"\nALL {len(runs)} RUNS IN {args.matrix} COMPLETED CLEANLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
