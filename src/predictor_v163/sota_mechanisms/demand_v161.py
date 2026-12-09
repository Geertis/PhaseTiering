"""v1.6.1 retains the previous innovation estimator and tests causal challengers."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cold_boundaries import PROJECTS, SEEDS
from cold_lifecycle import VALIDATION_SEEDS
from demand_forecast import PRIMARY_SCOPES, PRIMARY_TARGETS, calibrated_capacity, gate
from forecast_capacity import Q, chronos_predict, local_innovation, mark, peak_max, prepare_prior, score
from score_profile import CHRONOS_REVISION, DEVELOPMENT, HOLDOUT, collect, forecast_data

RETAINED = "previous-innovation"
REJECTED = "matured-calibration"
CHALLENGERS = ("horizon-maturity","process-exposure")


def process_signal(x):
    # A child process may appear before it charges resident pages.
    return x[:,3,-1] > x[:,3,-5]


def process_prior(runs):
    states = np.concatenate([mark(item[0]) for item in runs])
    processes = np.concatenate([process_signal(item[0]) for item in runs])
    residual = np.vstack([y-x[:,0,-1,None] for x,y,_,_ in runs])
    return {(mode,awake):residual[(states==mode)&(processes==awake)]
            for mode in range(3) for awake in (False,True)}


def forecast_with_maturity(item, prior, extra=None):
    """Use only outcomes that have matured for the requested horizon."""
    x,y,_,t = item
    charge=x[:,0,-1]
    states=mark(x)
    children=process_signal(x)
    residual=y-charge[:,None]
    out=np.empty((*y.shape,len(Q)))
    for j,horizon in enumerate((1.,1.,5.,5.)):
        for i,now in enumerate(t):
            ready=int(np.searchsorted(t,now-horizon+1e-8,side="right"))
            eligible=np.arange(max(0,ready-64), ready)
            nearby=eligible[states[eligible]==states[i]]
            parent=prior[states[i]][:,j]
            if extra is not None:
                matching=nearby[children[nearby]==children[i]]
                specific=extra[states[i],children[i]][:,j]
                # At least one expected observation in the P90 tail before
                # splitting by a rare process-growth event.
                if len(specific)>=10:
                    nearby,parent=matching,specific
            if len(nearby):
                values=np.r_[parent,residual[nearby,j]]
                weights=np.r_[np.full(len(parent),1/len(parent)),np.ones(len(nearby))]
                change=np.quantile(values,Q,weights=weights,method="inverted_cdf")
            else:
                change=np.quantile(parent,Q)
            out[i,j] = charge[i]+change
    return out.clip(0)


def evaluate(item, prior, lifecycle):
    x,y,_,_ = item
    retained = local_innovation(x,item,prior)
    return {RETAINED:retained, REJECTED:calibrated_capacity(item,retained),
            CHALLENGERS[0]:forecast_with_maturity(item,prior),
            CHALLENGERS[1]:forecast_with_maturity(item,prior,lifecycle),"Peak-Max":peak_max(x)}


def mean_loss(results,cases,method):
    return float(np.mean([results[c][method][scope][target]["0.9"]["pinball_mib"]
        for c in cases for scope in PRIMARY_SCOPES for target in PRIMARY_TARGETS]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path)
    p.add_argument("--validation",type=Path)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--dense-apps",type=Path)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--traces",type=Path,required=True)
    a=p.parse_args()
    if (a.validation is None) != (a.freeze is None):
        p.error("validation requires the development selection")
    if a.freeze:
        frozen = json.loads(a.freeze.read_text())
        if not frozen["development_only"] or frozen["challenger"] not in CHALLENGERS:
            raise ValueError("invalid development selection")
    a.cache.mkdir(parents=True,exist_ok=True)
    training={c:[forecast_data(collect(a.training/c/f"{s}.log")) for s in SEEDS] for c in DEVELOPMENT}
    tests=training if a.validation is None else {
        c:[forecast_data(collect(a.validation/c/f"{s}.log")) for s in VALIDATION_SEEDS] for c in PROJECTS}
    apps=("interpreter","terminal","browser") if a.dense_apps else ()
    if apps and a.validation is None:
        p.error("dense applications belong to validation")
    tests.update({c:[forecast_data(collect(a.dense_apps/f"fullssd-designapp-{c}-ample/slot-0/guest-out/result.json"))]
                  for c in apps})
    model=None
    result={}
    with gzip.open(a.traces,"wt",encoding="utf-8") as stream:
        for case,runs in tests.items():
            folds=[run for c,items in training.items() if case != c for run in items]
            prior=prepare_prior(folds)
            context=process_prior(folds)
            outputs=[]
            for n,item in enumerate(runs):
                x,y,b,t=item
                prediction=evaluate(item,prior,context)
                key=hashlib.sha256(x.tobytes()).hexdigest()
                cache=a.cache/f"{key}.npy"
                if not cache.is_file():
                    if model is None:
                        import torch
                        from chronos import Chronos2Pipeline

                        torch.set_num_threads(4)
                        model=Chronos2Pipeline.from_pretrained("amazon/chronos-2",revision=CHRONOS_REVISION,
                                                              device_map="cpu",local_files_only=True)
                    np.save(cache,chronos_predict(model,x))
                prediction["Chronos-2"]=np.load(cache)
                outputs.append(prediction)
                stream.write(json.dumps(dict(case=case,run=n,origins_s=t.tolist(),pre_action=b.tolist(),
                    actual_mib=y.tolist(),forecasts={k:v.tolist() for k,v in prediction.items()}),
                    separators=(",",":"),allow_nan=False)+"\n")
            actual=np.concatenate([r[1] for r in runs])
            near=np.concatenate([r[2] for r in runs])
            result[case]={}
            for name in outputs[0]:
                values=np.concatenate([d[name] for d in outputs])
                result[case][name]={"all":score(actual,values),
                                    "pre-action":score(actual[near],values[near]) if near.any() else {}}
            print(case,flush=True)
    gates = {}
    if a.validation:
        gates[RETAINED]=gate(result,HOLDOUT+apps,RETAINED,("Chronos-2","Peak-Max"))
        gates.update({name:gate(result,HOLDOUT+apps,name) for name in (*CHALLENGERS,REJECTED)})
    # The incumbent remains selected. Separate prediction evidence must
    # establish superiority before a challenger replaces it.
    averages = {name:mean_loss(result,DEVELOPMENT,name) for name in next(iter(result.values()))}
    chosen = frozen["challenger"] if a.freeze else min(CHALLENGERS,key=averages.get)
    a.output.write_text(json.dumps(dict(version="1.6.1",retained=RETAINED,challenger=chosen,
        results=result,gate=gates,development_only=a.validation is None,development_mean=averages),
        indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
