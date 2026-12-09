"""Measure forecast accuracy and provisioning cost on the same causal origins."""

import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from cold_reuse import SEEDS
from score_profile import CHRONOS_REVISION, DEVELOPMENT, HOLDOUT, HORIZONS, collect, forecast_data

Q = (.50, .90, .95)
TARGETS = ("1s", "1s_peak", "5s", "5s_peak")
QUANTUM_MIB = 4


def mark(x):
    movement = x[:,0,-1] - x[:,0,-5]
    return np.digitize(movement, (-QUANTUM_MIB, QUANTUM_MIB))


def empirical_quantiles(x, local, reference, prior_mass=20., *, origins_s=None):
    """Estimate the marks of matured jumps, conditional on observed growth."""
    origins = mark(x)
    history_x, history_y, _, history_times = local
    historical_states = mark(history_x) if origins_s is not None else origins
    if origins_s is None:
        origins_s = history_times
    output = np.empty((len(x), len(TARGETS), len(Q)))
    matured = deque(maxlen=64)
    next_ready = 0
    for i, (time, mode) in enumerate(zip(origins_s, origins)):
        while next_ready < len(history_times) and history_times[next_ready] + 5. <= time + 1e-8:
            matured.append(next_ready)
            next_ready += 1
        prior_values = reference[mode]
        recent = [j for j in matured if historical_states[j] == mode]
        # Only mature outcomes enter. Tail-sized shrinkage uses 20 outcomes
        # for a .95 tail. The local-update ablation uses one prior observation.
        if recent:
            recent_values = history_y[recent] - history_x[recent,0,-1,None]
            values = np.concatenate((prior_values, recent_values))
            weights = np.repeat([prior_mass/len(prior_values),1.],[len(prior_values),len(recent_values)])
            quantiles = np.quantile(values, Q, axis=0, weights=weights, method="inverted_cdf").T
        else:
            quantiles = np.quantile(prior_values,Q,axis=0).T
        output[i] = x[i,0,-1] + quantiles
    return output.clip(0)


def local_innovation(x, outcomes, reference, *, origins_s=None):
    """The retained local-innovation forecast, with one outcome of prior mass."""
    return empirical_quantiles(x,outcomes,reference,prior_mass=1.,origins_s=origins_s)


def prepare_prior(selected):
    condition = np.concatenate([mark(d[0]) for d in selected])
    residual = np.concatenate([y - x[:,0,-1,None] for x,y,_,_ in selected])
    return {i:residual[condition == i] if np.any(condition == i) else residual for i in range(3)}


def chronos_predict(model, x):
    # Direct peak targets use trailing historical maxima, aligned to the
    # future endpoint where that trailing maximum is the desired peak.
    data = x.astype(np.float32)
    charge = data[:,0]
    peaks = [sliding_window_view(np.pad(charge, ((0,0),(h-1,0)), mode="edge"),h,axis=1).max(2)
             for h in HORIZONS]
    data = np.concatenate((data, np.stack(peaks,axis=1)),axis=1)
    v, _ = model.predict_quantiles(list(data),prediction_length=20,quantile_levels=list(Q),
                                  batch_size=160,cross_learning=False)
    all_forecasts = np.stack([r.cpu().numpy() for r in v])
    return np.stack([all_forecasts[:,column,h-1] for column,h in ((0,4),(5,4),(0,20),(6,20))],
                    axis=1).clip(0)


def peak_max(x):
    samples = x[:,0,:]
    # Google Peak-Max paper uses long histories and node-level targets.
    # These are the same N-sigma / RC-like equations on one short sandbox history.
    q80 = np.quantile(samples,.8,axis=1)
    n_sigma = samples.mean(1)[:,None] + np.array([0.,1.2815515655,1.6448536270])[None,:] * samples.std(1)[:,None]
    estimates = np.maximum(q80[:,None],n_sigma)
    return np.broadcast_to(estimates[:,None,:],(len(x),len(TARGETS),len(Q))).copy()


def score(y, p):
    delta = y[:,:,None] - p
    under = np.maximum(delta,0)
    excess = np.maximum(-delta,0)
    loss = np.asarray(Q)*under + (1.-np.asarray(Q))*excess
    return {target:dict(n=len(p), median_mae_mib=float(np.mean(abs(delta[:,j,0]))),
        **{str(q):dict(pinball_mib=float(loss[:,j,i].mean()),
                       mean_shortfall_mib=float(under[:,j,i].mean()),
                       p95_shortfall_mib=float(np.quantile(under[:,j,i],.95)),
                       above_by_4mib=float((under[:,j,i]>QUANTUM_MIB).mean()),
                       mean_excess_mib=float(excess[:,j,i].mean()))
           for i,q in enumerate(Q)}) for j,target in enumerate(TARGETS)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures", type=Path)
    p.add_argument("--legacy-panel", action="store_true")
    p.add_argument("--fixed-app-runs", type=Path)
    p.add_argument("--fixed-app-prefix", default="fullssd-reworkapp")
    p.add_argument("--cache", type=Path,required=True)
    p.add_argument("--output", type=Path,required=True)
    p.add_argument("--traces", type=Path,required=True)
    a=p.parse_args()
    from chronos import Chronos2Pipeline
    import torch

    torch.set_num_threads(4)
    a.cache.mkdir(parents=True,exist_ok=True)
    model = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=CHRONOS_REVISION,
                                            device_map="cpu", local_files_only=True)
    seeds = (7319,9137) if a.legacy_panel else SEEDS
    files = {c:[a.captures/c/f"{seed}.log" for seed in seeds] for c in DEVELOPMENT+HOLDOUT}
    apps = ("interpreter","terminal","browser") if a.fixed_app_runs else ()
    files.update({app:[a.fixed_app_runs/f"{a.fixed_app_prefix}-{app}-ample/slot-0/guest-out/result.json"] for app in apps})
    data={case:[forecast_data(collect(path)) for path in paths] for case,paths in files.items()}
    results = {}
    with gzip.open(a.traces,"wt",encoding="utf-8") as trace:
        for case, items in data.items():
            prior = prepare_prior([x for k in DEVELOPMENT if k != case for x in data[k]])
            scores = {}
            for run, item in enumerate(items):
                x,y,boundary,times = item
                key = hashlib.sha256(x.tobytes()).hexdigest()
                cache = a.cache / f"{key}.npy"
                if cache.is_file():
                    chronos = np.load(cache)
                else:
                    chronos = chronos_predict(model,x)
                    np.save(cache, chronos)
                prediction = {"conditional-innovation":empirical_quantiles(x,item,prior),
                              "conditional-local-update":empirical_quantiles(x,item,prior,prior_mass=1.),
                              "Chronos-2-direct-quantiles":chronos,
                              "Google-Peak-Max-short":peak_max(x)}
                trace.write(json.dumps(dict(case=case,run=run,origins_s=times.tolist(),
                    action_boundary=boundary.tolist(), actual_mib=y.tolist(),
                    predicted={k:v.tolist() for k,v in prediction.items()}),
                    separators=(",",":"),allow_nan=False)+"\n")
                for k,v in prediction.items():
                    scores.setdefault(k,[]).append(v)
            actual = np.concatenate([item[1] for item in items])
            near = np.concatenate([item[2] for item in items])
            results[case] = {k:dict(total=score(actual,np.concatenate(rows)),
                action_boundary=score(actual[near],np.concatenate(rows)[near]) if near.any() else {})
                for k,rows in scores.items()}
            print("memory",case,flush=True)
    candidates = ("conditional-innovation","conditional-local-update")
    baselines = ("Chronos-2-direct-quantiles","Google-Peak-Max-short")
    def loss(case, name, scope):
        return results[case][name][scope]["5s_peak"]["0.9"]["pinball_mib"]
    selected = min(candidates,key=lambda name: np.mean([loss(case,name,scope)
                   for case in DEVELOPMENT for scope in ("total","action_boundary")]))
    gate = {f"{case}/{scope}/{base}":loss(case,selected,scope) <= loss(case,base,scope)
            for case in HOLDOUT+apps for scope in ("total","action_boundary") for base in baselines
            if "5s_peak" in results[case][base][scope]}
    a.output.write_text(json.dumps(dict(targets=TARGETS,quantiles=Q,quantum_mib=QUANTUM_MIB,results=results,
        source_revision=CHRONOS_REVISION,selected=selected,gate=gate,
        eligible_for_integration=bool(gate) and all(gate.values())),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
