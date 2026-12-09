"""Evaluate one-second demand forecasts using timestamped runtime queue receipts."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cold_boundaries import SEEDS
from demand_forecast import PRIMARY_SCOPES, PRIMARY_TARGETS, gate
from demand_v162 import (APPS, PAPERS, RETAINED, apps, dense_forecasts, distance, fingerprint, history,
                         inputs, memory_state, phase_clock)
from demand_v163 import CALIBRATIONS
from forecast_capacity import Q, QUANTUM_MIB, chronos_predict, local_innovation, peak_max, prepare_prior, score
from score_profile import (CHRONOS_REVISION, DEVELOPMENT, FORECAST_CONTEXT, HOLDOUT, HORIZONS, STEP,
                           collect, forecast_data, read_payload, resource_samples, sample_grid)

BACKGROUND = "v1.6.3"
VARIANTS = ("queue-state", "queue-tool", "queue-tool-shrinkage", "queue-repeated-tool")
ARMS = {"development": (80211, (100, 500)), "validation": ((81221, 81239), (100, 500)),
        "zero": (82217, (0, 0)), "extended": (83221, (500, 900))}
APP_SEEDS = {"development": 80231, "validation": 81253, "zero": 82243, "extended": 83243}


@dataclass
class QueueEvents:
    arrival: np.ndarray
    release: np.ndarray
    start: np.ndarray
    families: np.ndarray
    signatures: np.ndarray

    @classmethod
    def from_payload(cls, data, expected_hold, seed):
        settings = data.get("request_queue", {})
        if tuple(settings.get("hold_ms", ())) != expected_hold or settings.get("seed") != seed:
            raise ValueError(f"unexpected queue settings: {settings}")
        rows = data["requests"]
        receipts = [row["request_admission"] for row in rows]
        arrivals = np.array([r["enqueued_monotonic_s"] for r in receipts])
        released = np.array([r["dequeued_monotonic_s"] for r in receipts])
        starts = np.array([row["service_started_monotonic_s"] for row in rows])
        finished = np.array([row["service_finished_monotonic_s"] for row in rows])
        ids = np.array([r["source_index"] for r in receipts])
        if (not len(ids) or not np.isfinite(np.stack((arrivals, released, starts, finished))).all()
                or np.any(np.diff(ids) <= 0) or np.any(released < arrivals)
                or np.any(starts < released) or np.any(finished < starts)
                or np.any(arrivals[1:] < finished[:-1])
                or np.any(released - arrivals + .001 < expected_hold[0] / 1000)):
            raise ValueError("invalid request chronology or admission hold")
        return cls(arrivals, released, starts, np.array([r["family"] for r in receipts]),
                   np.array([r["work_signature"] for r in receipts]))

    def pending(self, times, lag=0.):
        """Use only receipts that have arrived and have no observed terminal event."""
        index = np.searchsorted(self.arrival + lag, times, side="right") - 1
        endpoint = np.minimum(self.release + lag, self.start)
        return np.where((index >= 0) & (times < endpoint[index]), index, -1)


@dataclass
class Response:
    time: np.ndarray
    age: np.ndarray
    state: np.ndarray
    family: np.ndarray
    signature: np.ndarray
    mark: np.ndarray
    weights: np.ndarray
    request: np.ndarray

    @classmethod
    def from_history(cls, events, local, lag):
        times, states, _, marks, valid, _ = local
        indices = events.pending(times, lag)
        mask = (indices >= 0) & valid[:, :2].all(1)
        selected = indices[mask]
        return cls(times[mask], times[mask] - events.arrival[selected] - lag,
                   states[mask], events.families[selected], events.signatures[selected],
                   marks[mask, :2], episode_weights(selected), selected)

    @classmethod
    def combine(cls, runs):
        return cls(*(np.concatenate([getattr(item, field) for item in runs])
                     for field in cls.__dataclass_fields__))


def episode_weights(requests):
    """Give each submit event one unit of evidence regardless of grid overlap."""
    _, inverse, counts = np.unique(requests, return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def queued_forecasts(item, events, local, prior, background, lag=0.):
    """Update only pending one-second predictions with mature observed responses."""
    x, _, _, times = item
    charge = x[:, 0, -1]
    states = memory_state(x)
    pending = events.pending(times, lag)
    rows = Response.from_history(events, local, lag)
    forecasts = {name: background.copy() for name in VARIANTS}
    for i in np.flatnonzero(pending >= 0):
        req = pending[i]
        age = times[i] - events.arrival[req] - lag
        cutoff = np.searchsorted(rows.time, times[i] - 1. + 1e-8, side="right")
        floor = np.searchsorted(rows.time, times[i] - 257., side="left")
        recent = slice(floor, cutoff)
        local_weight = episode_weights(rows.request[recent])
        local_gap = distance(states[i], rows.state[recent]) + 2 * abs(age - rows.age[recent])
        prior_gap = distance(states[i], prior.state) + 2 * abs(age - prior.age)
        signature = events.signatures[req]
        family = events.families[req]
        marks = np.concatenate((prior.mark, rows.mark[recent]))
        if not len(marks):
            continue
        for name in VARIANTS:
            if name == VARIANTS[0]:
                weights_prior = prior.weights / (1 + prior_gap) ** 2
                weights_local = local_weight / (1 + local_gap) ** 2
            else:
                weights_prior = prior.weights * np.where(prior.family == family, 1., .2) / (1 + prior_gap) ** 2
                match = np.where(rows.signature[recent] == signature, 6.,
                                 np.where(rows.family[recent] == family, 1., .2))
                weights_local = local_weight * match / (1 + local_gap) ** 2
            # Pool transfers a limited amount of evidence. Accumulating local
            # observations with the same command can eventually dominate it.
            if weights_prior.size:
                weights_prior = .5 * weights_prior / weights_prior.sum()
            weights = np.r_[weights_prior, weights_local]
            q = np.quantile(marks, Q, axis=0, weights=weights, method="inverted_cdf").T
            estimate = np.maximum(0., charge[i] + q)
            if name == "queue-tool-shrinkage":
                reliance = .25 + .68 * weights_local.sum() / (1. + weights_local.sum())
            elif name == "queue-repeated-tool":
                exact = weights_local[rows.signature[recent] == signature].sum()
                reliance = .9 * exact / (.5 + exact)
            else:
                reliance = .75
            forecasts[name][i, :2] = reliance * estimate + (1. - reliance) * background[i, :2]
    return forecasts, pending


def queue_diagnostics(item, events, pending, forecasts):
    x, y, near, times = item
    passive = ((abs(x[:, 0, -1] - x[:, 0, -5]) <= QUANTUM_MIB)
               & (x[:, 3, -1] <= x[:, 3, -5]))
    rising = y[:, 1] > x[:, 0, -1] + QUANTUM_MIB
    observed = pending >= 0
    lead = 1000 * (events.start - events.arrival)
    return dict(requests=len(lead), lead_ms=np.quantile(lead, (0., .5, .95, 1.)).tolist(),
                origins=len(times), near=int(near.sum()), pending=int(observed.sum()),
                near_pending=int((near & observed).sum()), silent_rises=int((near & passive & rising).sum()),
                silent_rises_pending=int((near & passive & rising & observed).sum()),
                near_pending_peak_pinball={
                    name: float(np.maximum(.9 * residual, -.1 * residual).mean()) if len(residual) else None
                    for name, values in forecasts.items()
                    for residual in (y[near & observed, 1] - values[near & observed, 1, 1],)})


def arrival_origins(path, data, events, lag):
    """Use the same grid spacing anchored at actual delivery times."""
    origins = events.arrival + lag
    offsets = STEP * np.arange(1 - FORECAST_CONTEXT, max(HORIZONS) + 1)
    grid = origins[:, None] + offsets
    samples, valid = sample_grid(*resource_samples(path, data), grid)
    keep = (valid.all(1) & (grid[:, 0] >= data["e2e_started_monotonic_s"])
            & (grid[:, -1] < data["e2e_finished_monotonic_s"]))
    context = samples[keep, :FORECAST_CONTEXT].swapaxes(1, 2).copy()
    future = samples[keep, FORECAST_CONTEXT:, 0]
    y = np.column_stack([v for h in HORIZONS for v in (future[:, h - 1], future[:, :h].max(1))])
    return context, y, np.ones(len(y), dtype=bool), origins[keep]


@dataclass
class Run:
    seed: str
    item: tuple
    local: tuple
    events: QueueEvents
    requests: np.ndarray
    on_arrival: tuple


class ChronosBaseline:
    def __init__(self, cache):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.model = None

    def __call__(self, x):
        path = self.cache / (hashlib.sha256(x.tobytes()).hexdigest() + ".npy")
        if not path.is_file():
            if self.model is None:
                import torch
                from chronos import Chronos2Pipeline

                torch.set_num_threads(4)
                self.model = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=CHRONOS_REVISION,
                                                              device_map="cpu", local_files_only=True)
            np.save(path, chronos_predict(self.model, x))
        return np.load(path)


def arm_paths(arm, agent_root, app_root):
    seed, _ = ARMS[arm]
    if arm == "development":
        return inputs(agent_root, (seed,), DEVELOPMENT) | apps(app_root)
    return inputs(agent_root, seed if isinstance(seed, tuple) else (seed,), HOLDOUT) | apps(app_root)


def load_runs(paths, arm, lag):
    result = {}
    for key, path in paths.items():
        case, index = key.split("/")
        data = read_payload(path)
        events = QueueEvents.from_payload(data, ARMS[arm][1], APP_SEEDS[arm] if case in APPS else int(index))
        trace = collect(path, payload=data)
        result.setdefault(case, []).append(Run(index, forecast_data(trace), history(trace), events,
                                              trace.requests, arrival_origins(path, data, events, lag)))
    return result


def replay(paths, dev, legacy, chronos, trace_path, lag):
    results, diagnostics = {}, {}
    with gzip.open(trace_path, "wt", encoding="utf-8") as stream:
        for case, runs in paths.items():
            legacy_fold = [item for project, group in legacy.items() if project != case for item in group]
            prior_innovation = prepare_prior(legacy_fold)
            states = np.concatenate([memory_state(x) for x, *_ in legacy_fold])
            reference = np.concatenate([y - x[:, 0, -1, None] for x, y, _, _ in legacy_fold])
            pool = Response.combine([Response.from_history(run.events, run.local, lag)
                                     for project in DEVELOPMENT if project != case
                                     for run in dev[project]])
            actual, near_action, stacked = [], [], {}
            diagnostics[case] = {}
            for run in runs:
                item, local, events = run.item, run.local, run.events
                x, y, near, times = item
                retained = local_innovation(x, item, prior_innovation)
                base, = dense_forecasts(item, phase_clock(run.requests, times), local, reference, states, retained,
                                       {BACKGROUND: CALIBRATIONS["by-horizon-long-local"]}).values()
                adapted, pending = queued_forecasts(item, events, local, pool, base, lag)
                perfect = base.copy()
                perfect[pending >= 0, :2] = y[pending >= 0, :2, None]
                predictions = {**adapted, BACKGROUND: base, RETAINED: retained, "Peak-Max": peak_max(x),
                               "Chronos-2": chronos(x), "observed-queue-upper-bound": perfect}
                diag = queue_diagnostics(item, events, pending, {BACKGROUND: base, **adapted})
                arrival_x, arrival_y, _, arrival_times = run.on_arrival
                at_event = {}
                event_pending = np.empty(0, dtype=int)
                if len(arrival_y):
                    carry = local_innovation(arrival_x, item, prior_innovation, origins_s=arrival_times)
                    fallback, = dense_forecasts(run.on_arrival, phase_clock(run.requests, arrival_times),
                                               local, reference, states, carry,
                                               {BACKGROUND: CALIBRATIONS["by-horizon-long-local"]}).values()
                    at_event, event_pending = queued_forecasts(run.on_arrival, events, local, pool, fallback, lag)
                    at_event[BACKGROUND] = fallback
                diag["at_enqueue"] = dict(origins=len(arrival_y), pending=int((event_pending >= 0).sum()),
                    scores={name: score(arrival_y, pred)["1s_peak"] for name, pred in at_event.items()})
                diagnostics[case][run.seed] = diag
                actual.append(y)
                near_action.append(near)
                for name, pred in predictions.items():
                    stacked.setdefault(name, []).append(pred)
                stream.write(json.dumps(dict(case=case, seed=run.seed, origins_s=times.tolist(),
                    pre_action=near.tolist(), queue_visible=(pending >= 0).tolist(), actual_mib=y.tolist(),
                    forecasts={k: v.tolist() for k, v in predictions.items()},
                    enqueue_origins=dict(times=arrival_times.tolist(), actual_mib=arrival_y[:, 1].tolist(),
                        pending=(event_pending >= 0).tolist(),
                        forecasts={k: v[:, 1].tolist() for k, v in at_event.items()})),
                    separators=(",", ":"), allow_nan=False) + "\n")
            y = np.concatenate(actual)
            near = np.concatenate(near_action)
            results[case] = {}
            for name, predictions in stacked.items():
                forecast = np.concatenate(predictions)
                results[case][name] = {"all": score(y, forecast), "pre-action": score(y[near], forecast[near])}
            print(case, flush=True)
    return results, diagnostics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical", type=Path)
    p.add_argument("agent", type=Path)
    p.add_argument("development_apps", type=Path)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--apps", type=Path, required=True)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--latency-ms", type=int, default=0)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    a = p.parse_args()
    if (a.arm == "development") == bool(a.freeze) or a.latency_ms < 0:
        p.error("non-development runs require a freeze, and latency cannot be negative")
    legacy_paths = inputs(a.historical, SEEDS, DEVELOPMENT)
    dev_paths = arm_paths("development", a.agent, a.development_apps)
    identity = dict(historical=fingerprint(legacy_paths), development=fingerprint(dev_paths))
    if a.freeze:
        frozen = json.loads(a.freeze.read_text())
        if (frozen["arm"] != "development" or frozen["identity"] != identity
                or frozen["selected"] not in VARIANTS):
            p.error("inconsistent development freeze")
    legacy = {}
    for key, path in legacy_paths.items():
        legacy.setdefault(key.split("/")[0], []).append(forecast_data(collect(path)))
    lag = a.latency_ms / 1000
    development = load_runs(dev_paths, "development", lag)
    paths = arm_paths(a.arm, a.agent, a.apps)
    panel = development if a.arm == "development" else load_runs(paths, a.arm, lag)
    scores, diagnostics = replay(panel, development, legacy, ChronosBaseline(a.cache), a.traces, lag)
    workloads = tuple(panel)
    models = (*VARIANTS, BACKGROUND, "observed-queue-upper-bound")
    all_gates = {name: gate(scores, workloads, name) for name in models}
    papers = {name: gate(scores, workloads, name, PAPERS) for name in models}
    queue_only = {name: gate(scores, workloads, name, (BACKGROUND,)) for name in VARIANTS}
    means = {name: {target: float(np.mean([scores[c][name][scope][target]["0.9"]["pinball_mib"]
                                          for c in workloads for scope in PRIMARY_SCOPES]))
                    for target in PRIMARY_TARGETS}
             for name in (*models, RETAINED, *PAPERS)}
    # The queue can only improve the short targets over the matched
    # ablation. Prefer wider short-horizon gains, then lower mean short loss.
    short_wins = lambda name: sum(value == "win" and "/1s_peak/" in row
                                  for row, value in queue_only[name]["outcomes"].items())
    chosen = frozen["selected"] if a.freeze else max(VARIANTS, key=lambda m: (short_wins(m), -means[m]["1s_peak"]))
    a.output.write_text(json.dumps(dict(version="v1.7", arm=a.arm, latency_ms=a.latency_ms, selected=chosen,
        identity=identity, evaluation_sha256=fingerprint(paths), results=scores, gate=all_gates, papers=papers,
        vs_hidden_queue=queue_only, means=means, coverage=diagnostics), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
