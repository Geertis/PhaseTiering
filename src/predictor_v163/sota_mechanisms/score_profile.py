"""Evaluate causal phase classification and memory forecasts at fixed DRAM."""

import argparse
import base64
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import confusion_matrix, f1_score

STEP = .25
PHASE_CONTEXT = 16
FORECAST_CONTEXT = 64
HORIZONS = (4, 20)
CHRONOS_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
PAPER_FORECASTS = ("Chronos-2", "Chronos-2-multivariate", "Chronos-2-direct-peak")
DEVELOPMENT = ("dask", "numba", "pydicom", "streamlink")
HOLDOUT = ("xonsh", "github3")
PHASE_COLUMNS = {"cpu": (4,), "lifecycle": (3,4), "lifecycle-memory": (0,1,2,3,4)}
FORECAST_COLUMNS = {"charge-residual": (0,), "lifecycle-residual": (0,1,2,3,4)}


@dataclass
class Trace:
    ticks: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    labels: np.ndarray
    requests: np.ndarray


def read_payload(path):
    if path.suffix == ".log":
        with path.open() as handle:
            payload = [line.split()[1] for line in handle if line.startswith("AUDIT_RESOURCES ")]
        data, = payload
        return json.loads(zlib.decompress(base64.b64decode(data, validate=True)))
    data = json.loads(path.read_text())
    data["requests"] = [step for step in data["steps"] if not step.get("skipped")]
    return data


def resource_samples(path, data):
    samples = data["resource_samples"]
    times = np.array([s.get("sample_finished_monotonic_s", s["monotonic_s"]) for s in samples])
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError(f"missing or unordered resource times: {path}")
    if any(s["memory_events"].get(k, 0) for s in samples for k in ("high","max","oom","oom_kill")):
        raise ValueError(f"pressure changed the fixed-DRAM target: {path}")
    cpu = np.array([s["cpu_stat"]["usage_usec"] for s in samples])/1e6
    cpu = np.r_[0., np.maximum(0, np.diff(cpu)/np.diff(times))]
    columns = np.array([[s["memory_current"]/(1<<20),
                         sum(s["memory_numa_stat"].get("anon", {}).values())/(1<<20),
                         sum(s["memory_numa_stat"].get("file", {}).values())/(1<<20),
                         s["recursive_pid_count"], cpu[i]] for i,s in enumerate(samples)])
    return times, columns


def sample_grid(times, columns, ticks):
    index = np.searchsorted(times, ticks, side="right")-1
    valid = (index >= 0) & (ticks-times[index] <= 2*STEP)
    return columns[index], valid


def collect(path, *, payload=None):
    data = read_payload(path) if payload is None else payload
    ticks = np.arange(data["e2e_started_monotonic_s"], data["e2e_finished_monotonic_s"], STEP)
    values, valid = sample_grid(*resource_samples(path, data), ticks)
    requests = np.array([(s["service_started_monotonic_s"], s["service_finished_monotonic_s"])
                         for s in data["requests"]])
    starts, finishes = requests.T
    labels = (np.searchsorted(np.sort(starts), ticks, side="right")
              > np.searchsorted(np.sort(finishes), ticks, side="right"))
    return Trace(ticks, values, valid, labels, requests)


def windows(trace, length, horizon=0):
    valid = sliding_window_view(trace.valid, length+horizon).all(axis=1)
    end = np.flatnonzero(valid)+length-1
    values = sliding_window_view(trace.values, length, axis=0)[end-length+1].copy()
    return end, values


def features(context, names):
    x = context[:, names, :]
    last = x[:, :, -1]
    parts = [last]
    for length in (2, 4, 8, 16):
        tail = x[:, :, -length:]
        parts.extend((tail.mean(2), tail.max(2)-tail.min(2), last-tail[:, :, 0]))
    return np.concatenate(parts, axis=1)


def phase_training(traces, cases):
    generator = np.random.default_rng(1702)
    a, b = [], []
    for name in cases:
        for trace in traces[name]:
            ends, x = windows(trace, PHASE_CONTEXT)
            y = trace.labels[ends]
            n = min(1600, int(y.sum()), int((~y).sum()))
            selected = np.sort(np.r_[generator.choice(np.flatnonzero(y), n, replace=False),
                                     generator.choice(np.flatnonzero(~y), n, replace=False)])
            a.append(x[selected])
            b.append(y[selected])
    return np.vstack(a), np.concatenate(b)


def phase_models(traces, cases, variants, include_paper):
    x, y = phase_training(traces, cases)
    models = {}
    if include_paper:
        from aeon.classification.convolution_based import MultiRocketHydraClassifier

        model = MultiRocketHydraClassifier(n_jobs=2, random_state=1702).fit(x, y)
        models["MultiRocket-HYDRA"] = (model, None, None)
    fitted = {}
    for name in variants:
        base = name.removesuffix("-0.65")
        columns = PHASE_COLUMNS[base]
        if base not in fitted:
            fitted[base] = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=12,
                l2_regularization=.1, random_state=1702).fit(features(x, columns), y)
        models[name] = (fitted[base], columns, .65 if name.endswith("-0.65") else .5)
    return models


def phase_score(models, traces):
    labels, predictions = [], {name:[] for name in models}
    events = {name:np.zeros(3, dtype=int) for name in models}
    delays = {name:[] for name in models}
    for trace in traces:
        ends, x = windows(trace, PHASE_CONTEXT)
        t = trace.ticks[ends]
        labels.extend(trace.labels[ends])
        for name, (model, columns, threshold) in models.items():
            fitted = (model.predict(x) if columns is None
                      else model.predict_proba(features(x, columns))[:, 1] >= threshold)
            predictions[name].extend(fitted)
            for start, stop in trace.requests:
                i,j = np.searchsorted(t, (start,stop))
                hits = np.flatnonzero(fitted[i:j])
                events[name][0 if i == j else (1 if len(hits) else 2)] += 1
                if len(hits):
                    delays[name].append(1000*(t[i+hits[0]]-start))
    out = {}
    for name, p in predictions.items():
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(labels, p, labels=[False, True]).ravel())
        out[name] = dict(tn=tn,fp=fp,fn=fn,tp=tp,macro_f1=f1_score(labels,p,average="macro"),
                         missed_action=fn/(tp+fn),false_action=fp/(tn+fp),
                         request_counts=dict(zip(("no_grid_sample","detected","missed"), map(int,events[name]))),
                         request_detection_p95_ms=float(np.quantile(delays[name],.95)) if delays[name] else None)
    return out


def forecast_data(trace):
    ends, x = windows(trace, FORECAST_CONTEXT, max(HORIZONS))
    # Roughly one prediction per second. The same origins are used by all methods.
    take = ends % 4 == 0
    ends, x = ends[take], x[take]
    future = trace.values[ends[:,None]+np.arange(1,max(HORIZONS)+1),0]
    y = np.column_stack([v for h in HORIZONS for v in (future[:,h-1],future[:,:h].max(1))])
    starts = trace.requests[:,0]
    pos = np.searchsorted(trace.ticks[ends], starts, side="right")-1
    boundaries = np.zeros(len(ends), dtype=bool)
    candidates = pos[(pos >= 0) & (starts-trace.ticks[ends[pos]] <= 1.)]
    boundaries[candidates] = True
    return x, y, boundaries, trace.ticks[ends]


def chronos_predict(model, x, multivariate, direct_peak=False):
    values = x.astype(np.float32)
    if not multivariate:
        values = values[:, :1, :]
    if direct_peak:
        target = values[:, 0, :]
        peaks = []
        for horizon in HORIZONS:
            padded = np.pad(target, ((0,0),(horizon-1,0)), mode="edge")
            peaks.append(sliding_window_view(padded, horizon, axis=1).max(2))
        values = np.concatenate((values, np.stack(peaks,axis=1)), axis=1)
    quantiles, _ = model.predict_quantiles(list(values), prediction_length=max(HORIZONS),
                                           quantile_levels=[.5], batch_size=160, cross_learning=False)
    future = np.stack([q[0,:,0].cpu().numpy() for q in quantiles]).clip(0)
    if direct_peak:
        peak_values = np.stack([q[-len(HORIZONS):,:,0].cpu().numpy() for q in quantiles]).clip(0)
        return np.column_stack([v for i,h in enumerate(HORIZONS)
                                for v in (future[:,h-1],peak_values[:,i,h-1])])
    return np.column_stack([v for h in HORIZONS for v in (future[:,h-1],future[:,:h].max(1))])


def baseline_forecasts(pipeline, x, cache, case):
    if cache is None:
        return {name:chronos_predict(pipeline,x,mode != 0,direct_peak=mode == 2)
                for mode,name in enumerate(PAPER_FORECASTS)}
    key = hashlib.sha256((CHRONOS_REVISION+"/direct-peak-v1").encode() + x.astype("<f4").tobytes()).hexdigest()
    path = cache / f"{case}-{key}.npz"
    if path.is_file():
        with np.load(path) as entry:
            return {name:entry[name] for name in entry.files}
    prediction = baseline_forecasts(pipeline,x,None,case)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **prediction)
    temporary.replace(path)
    return prediction


def fit_forecast(x, y, columns):
    basis = features(x, columns)
    # Regress the change relative to the current footprint instead of fitting
    # absolute application-specific memory sizes.
    residual = y-x[:,0,-1,None]
    models = [HistGradientBoostingRegressor(max_iter=105, max_leaf_nodes=12,
                  loss="absolute_error", l2_regularization=.1, random_state=1702).fit(basis, target)
              for target in residual.T]
    return models


def predict_forecast(model, x, columns):
    basis = features(x, columns)
    return (x[:,0,-1,None]+np.column_stack([m.predict(basis) for m in model])).clip(0)


def order_peaks(prediction):
    result = prediction.copy()
    result[:, 1] = np.maximum(result[:, 1], result[:, 0])
    result[:, 3] = np.maximum.reduce((result[:, 3], result[:, 2], result[:, 1]))
    return result


def errors(y, prediction):
    if not np.isfinite(prediction).all():
        raise ValueError("forecaster returned a nonfinite memory value")
    delta = prediction-y
    labels = ("1s","1s_peak","5s","5s_peak")
    return {name: dict(n=len(y), mae_mib=float(np.mean(abs(d))), rmse_mib=float(np.sqrt(np.mean(d*d))),
                p95_shortfall_mib=float(np.quantile(np.maximum(-d,0),.95)),
                bias_mib=float(np.mean(d))) for name,d in zip(labels,delta.T)}


def capture_hashes(work, fixed_app_runs):
    inputs = {f"{case}/{seed}": work / case / f"{seed}.log"
              for case in DEVELOPMENT + HOLDOUT for seed in (7319,9137)}
    if fixed_app_runs:
        inputs.update({app: fixed_app_runs / f"fullssd-reworkapp-{app}-ample/slot-0/guest-out/result.json"
                       for app in ("interpreter", "terminal", "browser")})
    result = {}
    for name, path in inputs.items():
        with path.open("rb") as handle:
            result[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed-app-runs", type=Path)
    parser.add_argument("--forecast-traces", type=Path)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--iteration", choices=(1,2), type=int, default=2)
    parser.add_argument("--paper-phase-from", type=Path,
                        help="reuse the paper classifier scores from the same captured panel")
    args = parser.parse_args()
    from chronos import Chronos2Pipeline
    import torch

    torch.set_num_threads(4)
    if args.baseline_cache:
        args.baseline_cache.mkdir(parents=True, exist_ok=True)
    traces={case:[collect(args.work/case/f"{seed}.log") for seed in (7319,9137)]
            for case in DEVELOPMENT+HOLDOUT}
    hashes = capture_hashes(args.work, args.fixed_app_runs)
    reference = json.loads(args.paper_phase_from.read_text()) if args.paper_phase_from else None
    if reference is not None and reference.get("capture_hashes") != hashes:
        raise ValueError("paper classification reference belongs to a different capture")
    phase_variants = list(PHASE_COLUMNS)
    if args.iteration == 2:
        phase_variants.extend(f"{name}-0.65" for name in PHASE_COLUMNS)

    def score_phase(case, training, variants, split):
        scores = phase_score(phase_models(traces, training, variants, not reference), traces[case])
        if reference:
            if split == "external":
                entry = reference["external_fixed_apps"][case]["phase"]
            else:
                entry = reference["phase"][split][case]
            paper = entry["MultiRocket-HYDRA"]
            local = next(iter(scores.values()))
            if (paper["tp"] + paper["fn"], paper["tn"] + paper["fp"]) != (local["tp"] + local["fn"], local["tn"] + local["fp"]):
                raise ValueError(f"paper score has different phase labels for {case}")
            scores["MultiRocket-HYDRA"] = paper
        return scores

    dev = {}
    for case in DEVELOPMENT:
        dev[case] = score_phase(case, [c for c in DEVELOPMENT if c != case], phase_variants, "development")
        print("development phase", case, flush=True)
    phase_choice=max(phase_variants,
                     key=lambda k:np.mean([d[k]["macro_f1"] for d in dev.values()]))
    forecast={case:[forecast_data(t) for t in cases] for case,cases in traces.items()}
    forecast_variants = list(FORECAST_COLUMNS)
    if args.iteration == 2:
        forecast_variants.extend(f"{name}-ordered" for name in FORECAST_COLUMNS)
    pipeline=Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=CHRONOS_REVISION,
                                                device_map="cpu",local_files_only=True)
    report={}
    trace_output = []
    def fit(cases, names):
        training=[items for case in cases for items in forecast[case]]
        x=np.vstack([items[0] for items in training])
        y=np.vstack([items[1] for items in training])
        bases = dict.fromkeys(name.removesuffix("-ordered") for name in names)
        return {base:fit_forecast(x,y,FORECAST_COLUMNS[base]) for base in bases}
    def score(case, models, variants):
        x,y,boundaries,ticks=(np.concatenate(values) for values in zip(*forecast[case]))
        base_predictions = {name:predict_forecast(model,x,FORECAST_COLUMNS[name]) for name,model in models.items()}
        predictions = {name:order_peaks(base_predictions[name.removesuffix("-ordered")]) if name.endswith("-ordered")
                       else base_predictions[name] for name in variants}
        predictions.update(baseline_forecasts(pipeline,x,args.baseline_cache,case))
        if args.forecast_traces:
            offset = 0
            for run, (_,truth,_,_) in enumerate(forecast[case]):
                stop = offset+len(truth)
                trace_output.append(dict(case=case,run=run,seed=(7319,9137)[run] if case in DEVELOPMENT+HOLDOUT else None,
                    guest_origin_s=ticks[offset:stop].tolist(),
                    targets=("1s","1s_peak","5s","5s_peak"), actual_mib=truth.tolist(),
                    action_boundary=boundaries[offset:stop].tolist(), predicted_mib={
                        name: pred[offset:stop].tolist() for name,pred in predictions.items()}))
                offset = stop
        return {name:dict(all=errors(y,p), action_boundary=errors(y[boundaries],p[boundaries]) if boundaries.any() else {})
                for name,p in predictions.items()}
    for case in DEVELOPMENT:
        report[case]=score(case,fit([c for c in DEVELOPMENT if c != case],forecast_variants),forecast_variants)
        print("development memory", case, flush=True)
    memory_choice=min(forecast_variants,key=lambda k:
        np.mean([r[k]["all"]["5s_peak"]["mae_mib"] for r in report.values()]))
    model=fit(DEVELOPMENT,(memory_choice,))
    test={case:score_phase(case,DEVELOPMENT,(phase_choice,),"holdout") for case in HOLDOUT}
    for case in HOLDOUT:
        report[case]=score(case,model,(memory_choice,))
        print("holdout memory", case, flush=True)
    phase_gate = {case:(r[phase_choice]["macro_f1"] >= r["MultiRocket-HYDRA"]["macro_f1"] and
                        r[phase_choice]["missed_action"] <= r["MultiRocket-HYDRA"]["missed_action"])
                  for case,r in test.items()}
    memory_gate = {}
    for case in HOLDOUT:
        for scope in ("all", "action_boundary"):
            candidate = report[case][memory_choice][scope]
            for name in PAPER_FORECASTS:
                baseline = report[case][name][scope]
                memory_gate[f"{case}/{scope}/{name}"] = bool(candidate and all(
                    candidate[target]["mae_mib"] <= baseline[target]["mae_mib"] and
                    candidate[target]["p95_shortfall_mib"] <= baseline[target]["p95_shortfall_mib"]
                    for target in baseline))
    external = {}
    if args.fixed_app_runs:
        for app in ("interpreter", "terminal", "browser"):
            path = args.fixed_app_runs/f"fullssd-reworkapp-{app}-ample"
            plan = json.loads((path/"status.json").read_text())
            if plan.get("result") != "completed" or not plan.get("ample_reference"):
                raise ValueError(f"invalid fixed-DRAM application run: {path}")
            local = collect(path/"slot-0/guest-out/result.json")
            traces[app] = [local]
            forecast[app] = [forecast_data(local)]
            external[app] = dict(phase=score_phase(app,DEVELOPMENT,(phase_choice,),"external"),
                                 memory=score(app,model,(memory_choice,)))
    external_gate = {}
    for app, scores in external.items():
        candidate = scores["phase"][phase_choice]
        paper = scores["phase"]["MultiRocket-HYDRA"]
        external_gate[app] = (candidate["tp"] > 0 and candidate["tn"] > 0 and
                              candidate["macro_f1"] >= paper["macro_f1"] and
                              candidate["missed_action"] <= paper["missed_action"] and
                              candidate["false_action"] <= paper["false_action"])
    args.output.write_text(json.dumps(dict(phase=dict(development=dev,holdout=test,selected=phase_choice),
       memory=report,selected_memory=memory_choice,chronos_revision=CHRONOS_REVISION,iteration=args.iteration,
       capture_hashes=hashes,
       phase_gate=phase_gate,memory_gate=memory_gate,external_fixed_apps=external,external_phase_gate=external_gate,
       eligible_for_integration=all(phase_gate.values()) and all(memory_gate.values()) and all(external_gate.values())),
       indent=2,allow_nan=False)+"\n")
    if args.forecast_traces:
        with gzip.open(args.forecast_traces, "wt", encoding="utf-8") as handle:
            for row in trace_output:
                handle.write(json.dumps(row,separators=(",", ":"),allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
