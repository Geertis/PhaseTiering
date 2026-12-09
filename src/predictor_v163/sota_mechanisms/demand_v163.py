"""Calibrate historical demand matching separately for 1 s and 5 s."""

import argparse
import json
from pathlib import Path

from demand_v162 import (CANDIDATES, DEVELOPMENT, HOLDOUT, OLD_VALIDATION_SEEDS, SEEDS, VALIDATION_SEEDS,
                         apps, evaluate_paths, fingerprint, inputs, summarize)

CONFIRMATION_SEEDS = (74527, 74551)
DEVELOPMENT_SETS = ("old", "first-recheck")
SHORT = (1., 1., .5, 0., 1.5)
LONG = (.5, 1., .5, .25, 4.)
CALIBRATIONS = {
    "by-horizon": (SHORT, SHORT, LONG, LONG),
    "by-horizon-long-local": (SHORT, SHORT, (1., 1., .125, .25, 1.5), (1., 1., .125, .25, 1.5)),
    "by-horizon-short-shrinkage": ((1., 1., .5, .25, 1.5), (1., 1., .5, .25, 1.5), LONG, LONG),
}


def inputs_for_panel(root, app_root, seeds):
    # Prefix the keys with the development set when creating the receipt.
    return inputs(root, seeds, HOLDOUT) | apps(app_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--old-apps", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--first-apps", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--validation-apps", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()
    if len({bool(args.validation), bool(args.validation_apps), bool(args.freeze)}) != 1:
        parser.error("validation requires both captures and the development freeze")
    training = inputs(args.training, SEEDS, DEVELOPMENT)
    development = {
        DEVELOPMENT_SETS[0]: inputs_for_panel(args.old, args.old_apps, OLD_VALIDATION_SEEDS),
        DEVELOPMENT_SETS[1]: inputs_for_panel(args.first, args.first_apps, VALIDATION_SEEDS),
    }
    digests = {name: fingerprint(paths) for name, paths in development.items()}
    digests["prior"] = fingerprint(training)
    if args.freeze:
        receipt = json.loads(args.freeze.read_text())
        if (not receipt["development_only"] or receipt["development_sha256"] != digests
                or receipt["selected"] not in CALIBRATIONS):
            parser.error("invalid development freeze")
        choice = receipt["selected"]
        paths = {"confirmation": inputs_for_panel(args.validation, args.validation_apps, CONFIRMATION_SEEDS)}
    else:
        paths = development
    reports = {}
    for panel, cases in paths.items():
        trace_output = args.traces if args.freeze else args.traces.with_name(panel + "-" + args.traces.name)
        scores = evaluate_paths(training, cases, args.cache, trace_output, CALIBRATIONS)
        all_gates, paper_gates, means = summarize(scores, (*CANDIDATES, *CALIBRATIONS))
        reports[panel] = dict(results=scores, gate=all_gates, papers=paper_gates, mean_loss=means,
                              evaluation_sha256=fingerprint(cases))
    if not args.freeze:
        def merit(model):
            # Require width of improvement to survive both old panels.
            return (min(r["gate"][model]["wins"] for r in reports.values()),
                    min(r["papers"][model]["wins"] for r in reports.values()),
                    -sum(r["mean_loss"][model] for r in reports.values()))

        choice = max(CALIBRATIONS, key=merit)
    out = dict(version="1.6.3", selected=choice, development_only=not args.freeze,
               development_sha256=digests, calibrations=CALIBRATIONS, panels=reports)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
