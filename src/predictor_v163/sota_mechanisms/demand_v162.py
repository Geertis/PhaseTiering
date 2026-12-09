"""Forecast cgroup demand from causal phase clocks and matched mature excursions."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from cold_boundaries import PROJECTS, SEEDS
from cold_v152 import OLD_VALIDATION_SEEDS, VALIDATION_SEEDS
from demand_forecast import PRIMARY_SCOPES, PRIMARY_TARGETS, gate
from demand_v161 import RETAINED
from forecast_capacity import Q, QUANTUM_MIB, chronos_predict, local_innovation, peak_max, prepare_prior, score
from score_profile import CHRONOS_REVISION, DEVELOPMENT, FORECAST_CONTEXT, HOLDOUT, STEP, collect, forecast_data

APPS = ("interpreter", "terminal", "browser")
DENSE_VARIANTS = {
    "dense-recurrence": (1., .25, .125, 0., 0.),
    "dense-boundary-risk": (.75, 1., .125, .25, 1.5),
    "dense-boundary-shrinkage": (.75, 1., .5, .25, 3.),
}
CANDIDATES = ("memory-excursions", "phase-clock", *DENSE_VARIANTS)
PAPERS = ("Chronos-2", "Peak-Max")
TARGET_SECONDS = (1., 1., 5., 5.)


def phase_clock(requests, origins):
    """Elapsed time and two completed start-to-start intervals."""
    starts = np.sort(requests[:, 0])
    ends = np.sort(requests[:, 1])
    n = np.searchsorted(starts, origins, side="right")
    done = np.searchsorted(ends, origins, side="right")
    age = np.where(n > 0, origins - starts[np.maximum(n - 1, 0)], 64.)
    intervals = []
    for i in (1, 2):
        r = np.maximum(n - i, 0)
        intervals.append(np.where(r > 0, starts[r] - starts[np.maximum(r - 1, 0)], 64.))
    return np.column_stack((n > done, age, *intervals))


def memory_state(x):
    charge = x[:, 0]
    anon = x[:, 1]
    level = charge[:, -1]
    change = level - charge[:, -5]
    state = np.digitize(change, (-QUANTUM_MIB, QUANTUM_MIB))
    drop = np.diff(charge, axis=1) < -2 * QUANTUM_MIB
    rise = np.diff(charge, axis=1) > 2 * QUANTUM_MIB
    offsets = np.arange(charge.shape[1] - 2, -1, -1) * STEP
    since_drop = np.where(drop, offsets[None, :], 16.).min(1)
    since_rise = np.where(rise, offsets[None, :], 16.).min(1)
    # Absolute charge matters for cache, while relative height distinguishes
    # the bottom of an allocation cycle from a full working set.
    height = (level - charge.min(1)) / np.maximum(QUANTUM_MIB, np.ptp(charge, axis=1))
    return np.column_stack((state, np.log2(np.maximum(level, QUANTUM_MIB)), height,
                            np.log2(1 + np.ptp(charge, axis=1) / QUANTUM_MIB),
                            since_drop, since_rise, np.log2(1 + anon[:, -1]),
                            np.log1p(x[:, 4, -4:].mean(1)), x[:, 3, -1] > x[:, 3, -5]))


def distance(state, states):
    return ((state[0] != states[:, 0]) + abs(state[1] - states[:, 1])
            + abs(state[2] - states[:, 2]) + .35 * abs(state[3] - states[:, 3])
            + .2 * abs(state[4] - states[:, 4]) + .1 * abs(state[5] - states[:, 5])
            + .25 * abs(state[6] - states[:, 6]) + abs(state[7] - states[:, 7])
            + .25 * (state[8] != states[:, 8]))


def phase_distance(clock, clocks):
    return (3 * (clock[0] != clocks[:, 0]) + np.minimum(4., abs(clock[1] - clocks[:, 1]))
            + .5 * np.minimum(6., abs(clock[2] - clocks[:, 2]))
            + .35 * np.minimum(6., abs(clock[3] - clocks[:, 3])))


def excursion_forecast(item, clocks, reference, pooled_states, mode):
    x, y, _, times = item
    states = memory_state(x)
    charge = x[:, 0, -1]
    delta = y - charge[:, None]
    out = np.empty((*y.shape, len(Q)))
    for i, now in enumerate(times):
        d_pool = distance(states[i], pooled_states)
        pool_weights = (1 + d_pool) ** -2
        pool_weights /= pool_weights.sum()
        for target, horizon in enumerate(TARGET_SECONDS):
            ready = int(np.searchsorted(times, now - horizon + 1e-8, side="right"))
            local = slice(max(0, ready - 256), ready)
            d = distance(states[i], states[local])
            if mode != "memory-excursions":
                d += phase_distance(clocks[i], clocks[local])
            values = np.r_[reference[:, target], delta[local, target]]
            q = np.quantile(values, Q, weights=np.r_[pool_weights, (1 + d) ** -2],
                            method="inverted_cdf")
            out[i, target] = charge[i] + q
    return out.clip(0)


def history(trace):
    """Build local response samples on the same grid, with causal warmup."""
    length = FORECAST_CONTEXT
    warmup = length - 1
    first = np.flatnonzero(trace.valid)[0]
    values = np.pad(trace.values[first:], ((warmup, 0), (0, 0)), mode="edge")
    valid = np.r_[np.ones(warmup, dtype=bool), trace.valid[first:]]
    max_steps = int(max(TARGET_SECONDS) / STEP)
    # Feature validity can be checked at the origin. Label validity is checked
    # separately for each horizon and only after that horizon has matured.
    indices = np.flatnonzero(sliding_window_view(valid, length).all(1)) + first
    contexts = sliding_window_view(values, length, axis=0)[indices - first]
    future_indices = indices[:, None] + np.arange(1, max_steps + 1)
    exists = future_indices < len(trace.ticks)
    bounded = np.minimum(future_indices, len(trace.ticks) - 1)
    future = trace.values[bounded, 0]
    valid_targets = []
    responses = []
    for j, seconds in enumerate(TARGET_SECONDS):
        width = int(seconds / STEP)
        valid_targets.append((exists[:, :width] & trace.valid[bounded[:, :width]]).all(1))
        responses.append(future[:, :width].max(1) if j % 2 else future[:, width - 1])
    marks = np.stack(responses, axis=1) - trace.values[indices, 0, None]
    times = trace.ticks[indices]
    starts = np.sort(trace.requests[:, 0])
    after = np.searchsorted(starts, times, side="left")
    event = (after < len(starts)) & (starts[np.minimum(after, len(starts) - 1)] <= times + 1.)
    return times, memory_state(contexts), phase_clock(trace.requests, times), marks, np.stack(valid_targets, 1), event


def dense_forecasts(item, clock, local_history, reference, pooled_states, retained, variants=None):
    """Infer quantiles from mature analogues, independent of the score mask."""
    x, y, _, times = item
    state = memory_state(x)
    charge = x[:, 0, -1]
    past_times, past_states, past_clock, responses, valid, boundary = local_history
    if variants is None:
        variants = {name: (config,) * len(TARGET_SECONDS) for name, config in DENSE_VARIANTS.items()}
    predictions = {name: np.empty((*y.shape, len(Q))) for name in variants}
    for i, now in enumerate(times):
        pooled = (1 + distance(state[i], pooled_states)) ** -2
        count = min(len(pooled), 128)
        nearest = np.argpartition(-pooled, count - 1)[:count]
        weights = pooled[nearest] / pooled[nearest].sum()
        for j, horizon in enumerate(TARGET_SECONDS):
            last = np.searchsorted(past_times, now - horizon + 1e-8, side="right")
            recent = np.searchsorted(past_times, now - horizon - 256., side="left")
            usable = np.arange(recent, last)[valid[recent:last, j]]
            memory_gap = distance(state[i], past_states[usable])
            phase_gap = phase_distance(clock[i], past_clock[usable])
            values = np.r_[reference[nearest, j], responses[usable, j]]
            for name, settings in variants.items():
                stage, memory, strength, blend, edge = settings[j]
                local_weight = STEP * (1 + memory * memory_gap + stage * phase_gap) ** -2
                local_weight *= 1 + edge * boundary[usable]
                innovation = np.quantile(values, Q, weights=np.r_[strength * weights, local_weight],
                                         method="inverted_cdf")
                anchor = np.maximum(0., charge[i] + innovation)
                predictions[name][i, j] = (1 - blend) * anchor + blend * retained[i, j]
    return predictions


def read_item(path):
    trace = collect(path)
    item = forecast_data(trace)
    return item, phase_clock(trace.requests, item[3]), history(trace)


def fingerprint(paths):
    result = {}
    for tag, path in paths.items():
        with path.open("rb") as stream:
            result[tag] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def inputs(root, seeds, projects):
    return {f"{p}/{s}": root / p / f"{s}.log" for p in projects for s in seeds}


def apps(root):
    return {f"{p}/0": root / f"fullssd-designapp-{p}-ample/slot-0/guest-out/result.json" for p in APPS}


def grouped(paths):
    return {p: [(k.split("/")[1], *read_item(path)) for k, path in paths.items() if k.split("/")[0] == p]
            for p in dict.fromkeys(k.split("/")[0] for k in paths)}


def evaluate_paths(training_paths, paths, baseline_cache, traces, additional=None):
    fits = grouped(training_paths)
    tests = grouped(paths)
    baseline_cache.mkdir(parents=True, exist_ok=True)
    model = None
    results = {}
    with gzip.open(traces, "wt", encoding="utf-8") as stream:
        for case, runs in tests.items():
            folds = [item for name in fits if name != case for _, item, _, _ in fits[name]]
            prior = prepare_prior(folds)
            states = np.concatenate([memory_state(x) for x, *_ in folds])
            reference = np.concatenate([y - x[:, 0, -1, None] for x, y, _, _ in folds])
            outputs = []
            for seed, item, clocks, local in runs:
                x, y, near, times = item
                predictions = {name: excursion_forecast(item, clocks, reference, states, name)
                               for name in ("memory-excursions", "phase-clock")}
                predictions[RETAINED] = local_innovation(x, item, prior)
                predictions.update(dense_forecasts(item, clocks, local, reference, states, predictions[RETAINED]))
                if additional:
                    predictions.update(dense_forecasts(item, clocks, local, reference, states,
                                                       predictions[RETAINED], additional))
                predictions["Peak-Max"] = peak_max(x)
                cache = baseline_cache / (hashlib.sha256(x.tobytes()).hexdigest() + ".npy")
                if not cache.is_file():
                    if model is None:
                        import torch
                        from chronos import Chronos2Pipeline

                        torch.set_num_threads(4)
                        model = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=CHRONOS_REVISION,
                                                                device_map="cpu", local_files_only=True)
                    np.save(cache, chronos_predict(model, x))
                predictions["Chronos-2"] = np.load(cache)
                outputs.append(predictions)
                stream.write(json.dumps(dict(case=case, seed=seed, origins_s=times.tolist(),
                    pre_action=near.tolist(), actual_mib=y.tolist(),
                    forecasts={k: v.tolist() for k, v in predictions.items()}),
                    separators=(",", ":"), allow_nan=False) + "\n")
            actual = np.concatenate([item[1] for _, item, _, _ in runs])
            near = np.concatenate([item[2] for _, item, _, _ in runs])
            results[case] = {}
            for name in outputs[0]:
                values = np.concatenate([d[name] for d in outputs])
                results[case][name] = {"all": score(actual, values),
                                       "pre-action": score(actual[near], values[near]) if near.any() else {}}
            print(case, flush=True)
    return results


def summarize(results, candidates):
    primary = HOLDOUT + APPS
    gates = {name: gate(results, primary, name) for name in candidates}
    papers = {name: gate(results, primary, name, PAPERS) for name in (*candidates, RETAINED)}
    means = {name: float(np.mean([results[c][name][scope][target]["0.9"]["pinball_mib"]
              for c in primary for scope in PRIMARY_SCOPES for target in PRIMARY_TARGETS]))
             for name in (*candidates, RETAINED, *PAPERS)}
    return gates, papers, means


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training", type=Path)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--previous-apps", type=Path, required=True)
    p.add_argument("--validation", type=Path)
    p.add_argument("--validation-apps", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    a = p.parse_args()
    if len({bool(a.validation), bool(a.validation_apps), bool(a.freeze)}) != 1:
        p.error("validation requires the development freeze and application captures")
    training_paths = inputs(a.training, SEEDS, DEVELOPMENT)
    earlier_paths = inputs(a.previous, OLD_VALIDATION_SEEDS, PROJECTS) | apps(a.previous_apps)
    digest = fingerprint(training_paths | earlier_paths)
    if a.freeze:
        frozen = json.loads(a.freeze.read_text())
        if (not frozen["development_only"] or frozen["training_sha256"] != digest
                or frozen["selected"] not in CANDIDATES):
            p.error("invalid development freeze")
        selected = frozen["selected"]
        paths = inputs(a.validation, VALIDATION_SEEDS, HOLDOUT) | apps(a.validation_apps)
    else:
        selected = None
        paths = earlier_paths
    results = evaluate_paths(training_paths, paths, a.cache, a.traces)
    gates, papers, means = summarize(results, CANDIDATES)
    if selected is None:
        selected = max(CANDIDATES, key=lambda name: (gates[name]["wins"], -means[name]))
    a.output.write_text(json.dumps(dict(version="1.6.2", selected=selected, training_sha256=digest,
        evaluation_sha256=fingerprint(paths), development_only=a.validation is None,
        chronos_revision=CHRONOS_REVISION, results=results, gate=gates, papers=papers, mean_loss=means),
        indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
