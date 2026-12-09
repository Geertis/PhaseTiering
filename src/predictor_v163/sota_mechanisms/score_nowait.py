"""Score frozen no-wait models and unchanged baselines on fresh replays."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from demand_forecast import BASELINES, PRIMARY_SCOPES, PRIMARY_TARGETS, gate
from demand_queue import ChronosBaseline
from demand_nowait import mix_forecasts, renewal_forecasts
from demand_v162 import (APPS, DEVELOPMENT, DENSE_VARIANTS, HOLDOUT, PAPERS, RETAINED,
                         SEEDS, apps, dense_forecasts, fingerprint, history, inputs,
                         memory_state, phase_clock)
from demand_v163 import CALIBRATIONS
from forecast_capacity import local_innovation, peak_max, prepare_prior, score
from score_profile import collect, forecast_data, read_payload

FROZEN = ("xonsh", "github3", *APPS)
CALIBRATED = {**{k: (v,) * 4 for k, v in DENSE_VARIANTS.items()}, **CALIBRATIONS}


def independent_observation(path):
    payload = read_payload(path)
    if payload.get("request_queue"):
        raise ValueError(f"dispatch instrumentation is outside the validation protocol for {path}")
    return collect(path, payload=payload)


def compute_basis(trace, item, states, reference, innovations, chronos):
    x, _, _, t = item
    clock = phase_clock(trace.requests, t)
    local = history(trace)
    retained = local_innovation(x, item, innovations)
    basis = {RETAINED: retained, "Peak-Max": peak_max(x), "Chronos-2": chronos(x)}
    basis.update(dense_forecasts(item, clock, local, reference, states, retained, CALIBRATED))
    basis.update(renewal_forecasts(trace, item, states, reference, local))
    return clock, basis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("agent", type=Path)
    parser.add_argument("apps", type=Path)
    parser.add_argument("--seeds", type=int, nargs=2, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.freeze.read_text())
    training = inputs(args.legacy, SEEDS, DEVELOPMENT)
    source = inputs(args.agent, tuple(args.seeds), HOLDOUT) | apps(args.apps)
    if frozen["legacy_sha256"] != fingerprint(training):
        raise ValueError("legacy prior differs from the frozen prior")
    recorded = fingerprint(source)
    if set(recorded.values()) & set(frozen["development_sha256"]):
        raise ValueError("validation capture is part of development")
    train = [forecast_data(collect(path)) for path in training.values()]
    states = np.concatenate([memory_state(x) for x, *_ in train])
    reference = np.concatenate([y - x[:, 0, -1, None] for x, y, _, _ in train])
    innovations = prepare_prior(train)
    chronos = ChronosBaseline(args.cache)
    all_runs = {}
    with gzip.open(args.traces, "wt", encoding="utf-8") as archive:
        for tag, path in source.items():
            case, seed = tag.split("/")
            trace = independent_observation(path)
            item = forecast_data(trace)
            x, y, near, t = item
            clock, basis = compute_basis(trace, item, states, reference, innovations, chronos)
            candidates = {name: mix_forecasts(x, clock, basis, m) for name, m in frozen["models"].items()}
            predictions = {**basis, **candidates}
            all_runs.setdefault(case, []).append((y, near, predictions))
            archive.write(json.dumps(dict(case=case, seed=seed, origins_s=t.tolist(),
                                          actual_mib=y.tolist(), pre_action=near.tolist(),
                                          forecasts={name: p.tolist() for name, p in predictions.items()}),
                                     separators=(",", ":"), allow_nan=False) + "\n")
            print(tag, flush=True)
    results = {}
    for case, runs in all_runs.items():
        y = np.concatenate([item[0] for item in runs])
        near = np.concatenate([item[1] for item in runs])
        if not near.any():
            raise ValueError(f"{case} has no ACTION-front prediction origins")
        results[case] = {}
        for name in runs[0][2]:
            predictions = np.concatenate([r[2][name] for r in runs])
            results[case][name] = {"all": score(y, predictions), "pre-action": score(y[near], predictions[near])}
    methods = (*frozen["models"], "by-horizon-long-local", "completed-tool", "completed-tool-sharp")
    gates = {name: gate(results, FROZEN, name, BASELINES) for name in methods}
    papers = {name: gate(results, FROZEN, name, PAPERS) for name in methods}
    avg_loss = {m: float(np.mean([results[c][m][s][h]["0.9"]["pinball_mib"]
                                 for c in FROZEN for s in PRIMARY_SCOPES for h in PRIMARY_TARGETS]))
                for m in (*methods, *BASELINES)}
    args.output.write_text(json.dumps(dict(selected=frozen["selected"], results=results,
                                            gate=gates, papers=papers, mean_loss=avg_loss,
                                            evaluation_sha256=recorded), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
