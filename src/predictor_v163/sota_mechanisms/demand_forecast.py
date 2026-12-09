"""Forecast demand using comparable local memory states and matured outcomes."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cold_boundaries import PROJECTS, SEEDS
from forecast_capacity import Q, QUANTUM_MIB, chronos_predict, local_innovation, peak_max, prepare_prior, score
from score_profile import CHRONOS_REVISION, DEVELOPMENT, HOLDOUT, collect, forecast_data

BASELINES = ("Chronos-2", "Peak-Max", "previous-innovation")
MODELS = ("conditional-footprint", "matured-expert-mixture", "matured-calibration")
PRIMARY_SCOPES = ("all", "pre-action")
PRIMARY_TARGETS = ("1s_peak", "5s_peak")


def context(x):
    charge = x[:,0,-1]
    level = np.log2(np.maximum(QUANTUM_MIB, charge) / QUANTUM_MIB)
    # Grow/steady/shrink is tied to the real allocation quantum, while
    # log-space capacity separates working sets by their memory scale.
    change = x[:,0,-1] - x[:,0,-5]
    direction = np.digitize(change,(-QUANTUM_MIB,QUANTUM_MIB))
    local_span = np.ptp(x[:,0,:],axis=1)
    is_expanding = x[:,1,-1] - x[:,1,-5] >= QUANTUM_MIB
    transient = (x[:,4,-4:].mean(1) >= .1) | is_expanding
    return level, direction, np.log2(1 + local_span/QUANTUM_MIB), transient


def residuals(item):
    x, y, _, _ = item
    actual_scale = np.maximum(QUANTUM_MIB,x[:,0,-1,None])
    return y-x[:,0,-1,None], actual_scale


def normalized_prior(data):
    states = [context(x) for x, *_ in data]
    scale,direction,span,heat = [np.concatenate(v) for v in zip(*states)]
    changes = np.concatenate([d / level for d, level in map(residuals,data)])
    return tuple((scale[direction == d],span[direction == d],heat[direction == d],changes[direction == d])
                 for d in range(3))


def weighted_quantiles(values, weights):
    return np.quantile(values,Q,axis=0,weights=weights,method="inverted_cdf").T


def forecast(item, reference):
    x, _, _, ticks = item
    level, direction, span, hot = context(x)
    changes, scale = residuals(item)
    output = np.empty((len(x),4,len(Q)))
    local_forecast = np.empty_like(output)
    next_ready = 0
    for i, now in enumerate(ticks):
        while next_ready < i and ticks[next_ready] + 5 <= now + 1e-8:
            next_ready += 1
        cluster = direction[i]
        amp, rough, busy, cohort = reference[cluster]
        if not len(cohort):
            raise ValueError(f"no training outcome for direction {cluster}")
        distance = (abs(level[i]-amp) + abs(span[i]-rough) + (busy != hot[i]))
        # Cold-start prior transfers the relative innovation. A workload with
        # 50 MiB resident must not inherit a 300 MiB absolute reserve.
        global_weight = (1.+distance)**-2
        global_weight /= global_weight.sum()
        global_values = cohort * scale[i]
        lo = max(0,next_ready-64)
        use = np.arange(lo,next_ready)
        use = use[direction[use] == cluster]
        distance = abs(level[i]-level[use]) + abs(span[i]-span[use]) + (hot[i]!=hot[use])
        local_weight = (1.+distance)**-2
        q0 = weighted_quantiles(global_values,global_weight)
        q1 = weighted_quantiles(np.concatenate((global_values,changes[use])),
                                np.concatenate((global_weight,local_weight))) if len(use) else q0
        output[i] = x[i,0,-1]+q1
        local_forecast[i] = x[i,0,-1]+q0
    return output.clip(0), local_forecast.clip(0)


def mix_experts(item, experts):
    """Update weights with normalized pinball loss after the target matures."""
    x,y,_,times = item
    values = np.stack(experts,axis=1)
    n = len(experts)
    losses = np.asarray(Q) * np.maximum(y[:,None,:,None]-values,0)
    losses += (1-np.asarray(Q))*np.maximum(values-y[:,None,:,None],0)
    loss_scale = np.maximum(QUANTUM_MIB,x[:,0,-1])
    loss = losses.mean(3)/loss_scale[:,None,None]
    forecasts = np.empty_like(experts[0],dtype=float)
    cursor=0
    for i, now in enumerate(times):
        while cursor < i and times[cursor]+5 <= now+1e-8:
            cursor+=1
        history=loss[max(0,cursor-64):cursor]
        # Exponential weights over the most recent mature horizon. Stationary
        # persistence and size-conditioned innovations cover different risks.
        cumulative=history.clip(0,1).sum(0)
        rate=np.sqrt(2*np.log(n)/max(1,len(history)))
        relative=-rate*(cumulative-cumulative.min(0))
        weight=np.exp(relative)
        weight/=weight.sum(0)
        forecasts[i]=(weight[:,:,None]*values[i]).sum(0)
    return forecasts


def calibrated_capacity(item, prediction):
    """Calibrate horizon-specific residuals in nonoverlapping completed windows."""
    _, y, _, times = item
    out = prediction.copy()
    # One empirical observation in the tail needs about 1/(1-q) blocks.
    strength = np.rint(1/(1-np.asarray(Q))).astype(int)
    for j,horizon in enumerate((1.,1.,5.,5.)):
        probe = []
        for i,t in enumerate(times):
            if not probe or t >= times[probe[-1]] + horizon - 1e-8:
                probe.append(i)
        ends = times[probe] + horizon
        errors = y[probe,j,None]-prediction[probe,j]
        for i,now in enumerate(times):
            ready = np.searchsorted(ends,now+1e-8,side="right")
            recent = errors[max(0,ready-64):ready]
            n = len(recent)
            if n:
                offset = np.diag(np.quantile(recent,Q,axis=0))
                out[i,j] += np.where(n >= strength,n/(n+strength)*offset,0)
    return np.sort(out.clip(0),axis=2)


def gate(results, evaluation, selected, baselines=BASELINES):
    rows = {}
    for case in evaluation:
        for scope in PRIMARY_SCOPES:
            for target in PRIMARY_TARGETS:
                for base in baselines:
                    candidate = results[case][selected].get(scope,{}).get(target)
                    other = results[case][base].get(scope,{}).get(target)
                    if not candidate or not other:
                        outcome = "undefined"
                    else:
                        delta = other["0.9"]["pinball_mib"]-candidate["0.9"]["pinball_mib"]
                        outcome = "win" if delta>1e-12 else "loss" if delta< -1e-12 else "tie"
                    rows["/".join((case,scope,target,base))] = outcome
    comparable = sum(v!="undefined" for v in rows.values())
    wins = sum(v=="win" for v in rows.values())
    return dict(outcomes=rows, comparable=comparable, wins=wins, ties=sum(v=="tie" for v in rows.values()),
                losses=sum(v=="loss" for v in rows.values()), eligible=comparable > 0 and wins*10 >= comparable*9)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("captures",type=Path)
    p.add_argument("--dense-apps",type=Path)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--traces",type=Path,required=True)
    p.add_argument("--historical", action="store_true")
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--freeze",type=Path,help="development-only score used to freeze the candidate")
    a = p.parse_args()
    import torch
    from chronos import Chronos2Pipeline

    torch.set_num_threads(4)
    a.cache.mkdir(parents=True,exist_ok=True)
    model = Chronos2Pipeline.from_pretrained("amazon/chronos-2",revision=CHRONOS_REVISION,
                                            device_map="cpu",local_files_only=True)
    projects = DEVELOPMENT if a.development_only else PROJECTS
    seeds = (16057,27941) if a.historical else SEEDS
    files = {c:[a.captures/c/f"{seed}.log" for seed in seeds] for c in projects}
    apps = ("interpreter","terminal","browser") if a.dense_apps and not a.development_only else ()
    files.update({app:[a.dense_apps/f"fullssd-designapp-{app}-ample/slot-0/guest-out/result.json"]
                  for app in apps})
    data = {c:[forecast_data(collect(p)) for p in paths] for c,paths in files.items()}
    results = {}
    with gzip.open(a.traces,"wt") as fp:
        for case, runs in data.items():
            training = [run for name in DEVELOPMENT if name != case for run in data[name]]
            rel = normalized_prior(training)
            empirical = prepare_prior(training)
            combined = defaultdict(list)
            for run, item in enumerate(runs):
                x,y,b,t = item
                key = hashlib.sha256(x.tobytes()).hexdigest()
                cache = a.cache / f"{key}.npy"
                if cache.is_file():
                    chronos = np.load(cache)
                else:
                    chronos = chronos_predict(model,x)
                    np.save(cache,chronos)
                memory, cold_start = forecast(item,rel)
                past_peak=peak_max(x)
                previous=local_innovation(x,item,empirical)
                predictions = {MODELS[0]:memory, "normalized-prior-only":cold_start, "Chronos-2":chronos,
                               "Peak-Max":past_peak, "previous-innovation":previous,
                               MODELS[1]:mix_experts(item,(memory,previous,past_peak)),
                               MODELS[2]:calibrated_capacity(item,previous)}
                for k,v in predictions.items():
                    combined[k].append(v)
                fp.write(json.dumps(dict(case=case,run=run,guest_origin_s=t.tolist(), pre_action=b.tolist(),
                    actual=y.tolist(),forecasts={k:v.tolist() for k,v in predictions.items()}),
                    separators=(",",":"),allow_nan=False)+"\n")
            actual = np.concatenate([r[1] for r in runs])
            near = np.concatenate([r[2] for r in runs])
            results[case] = {}
            for name, values in combined.items():
                p = np.concatenate(values)
                results[case][name] = {"all":score(actual,p), "pre-action":score(actual[near],p[near]) if near.any() else {}}
            print("forecast",case,flush=True)
    dev = {name:float(np.mean([results[c][name][scope][target]["0.9"]["pinball_mib"]
                              for c in DEVELOPMENT for scope in PRIMARY_SCOPES for target in PRIMARY_TARGETS]))
           for name in MODELS}
    selected = min(dev,key=dev.get)
    if a.freeze:
        receipt=json.loads(a.freeze.read_text())
        if not receipt.get("development_only") or receipt["selected"] not in MODELS:
            raise ValueError("candidate freeze requires development-only results")
        selected=receipt["selected"]
    rated = gate(results, () if a.development_only else HOLDOUT+apps, selected)
    a.output.write_text(json.dumps(dict(results=results,gate=rated,quantiles=Q,source_revision=CHRONOS_REVISION,
                                       development_only=a.development_only,development_loss=dev,selected=selected),
                                   indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
