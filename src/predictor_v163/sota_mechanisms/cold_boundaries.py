"""Replay cold-page decisions using within-call and cross-call access evidence."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from cold_reuse import ReuseRisk, chronolru, metrics
from score_cold_panel import BUDGETS, DEVELOPMENT, HOLDOUT, MISSING, histogram_policy, load

PROJECTS = DEVELOPMENT + HOLDOUT
SEEDS = (51031, 51047)
METHOD = "action-exposure"
BASELINES = ("Memtis", "Jenga", "Chrono-inactive-LRU", "v1.5")
COLD_METRICS = ("cold_precision", "cold_recall", "false_cold", "f1")
PRIMARY_DOMAINS = ("ALL", "RESUME", "RELEASE")
# Width of prior support equal to one hashed 2 MiB PTE block.
PRIOR_PAGES = 32.


def domain(frame):
    if frame.origin == "start":
        return 0  # scheduled start; dispatch has not run
    if frame.origin == "end":
        return 1  # recently returned; the next invocation is unknown
    return 2 if frame.phase else 3


def signals(frame):
    p = frame.pages
    age, scan, _, _, count, owner, _, flags, _, observed, scans = p[:, :11].T
    origin = np.where(age < MISSING, age, observed).astype(float)
    quiet = np.maximum(0, origin - scan)
    seen = np.select((scans < 2, age == MISSING, count >= 2), (0,1,3), default=2)
    quiet_band = np.digitize(quiet, (225,450,900,1800,3600))
    young_owner = owner < 900
    visits, hits, action_gap, block_quiet = p[:, 13:17].T
    # Multiple touches from one invocation are a single cross-invocation hit.
    # An unvisited page has a separate evidence state.
    across = np.select((visits == 0, hits == 0, hits == 1, 2.*hits < visits),
                       (0,1,2,3), default=4)
    last_action = np.digitize(action_gap, (2,5,9,MISSING))
    local_freq = np.digitize(count / np.maximum(1., scans), (.125,.5))
    return (seen.astype(int), quiet_band, young_owner.astype(int), local_freq, across,
            last_action, np.full(len(p),domain(frame),dtype=int), (block_quiet>=2).astype(int),
            (flags & 8 != 0).astype(int))


DIMENSIONS = (4,6,2,3,5,5,4,2,2)
LEVELS = ((0,), (0,1,2), (0,1,2,3,6), (0,1,2,3,4,6), (0,1,2,3,4,5,6,7,8))


class ActionRisk:
    def __init__(self, runs):
        self.tables = [np.zeros(tuple(DIMENSIONS[i] for i in level)+(3,)) for level in LEVELS]
        for run in runs:
            volumes = defaultdict(int)
            for f in run:
                volumes[(domain(f),f.call)] += 1
            for frame in run:
                x = signals(frame)
                # Repeated windows in one invocation are not independent
                # evidence of cross-invocation reuse.
                total = PRIOR_PAGES / volumes[(domain(frame),frame.call)]
                w = np.full(len(frame.pages),total/len(frame.pages))
                y = frame.pages[:,8].astype(int)
                for table, level in zip(self.tables, LEVELS):
                    key = tuple(x[i] for i in level)+(y,)
                    table += np.bincount(np.ravel_multi_index(key,table.shape),w,
                                         minlength=table.size).reshape(table.shape)

    def predict(self, frame):
        x = signals(frame)
        prior = np.full((len(frame.pages),3),1./3)
        out = {}
        for depth, (table, level) in enumerate(zip(self.tables,LEVELS)):
            local = table[tuple(x[i] for i in level)]
            prior = (local + PRIOR_PAGES * prior) / (local.sum(1, keepdims=True) + PRIOR_PAGES)
            if depth >= 2:
                name = ("within-action", METHOD, "action-exposure-full")[depth-2]
                out[name] = prior[:,1] + .25 * prior[:,2]
            if depth == 3:
                # The yield-only ablation ranks by expected durable bytes:
                # both a hot page and a disappearing page yield zero.
                out["action-exposure-yield"] = 1. - prior[:,0]
        # Seeing a page in only one invocation cannot establish a recurrence
        # across invocations. Wide training cannot supply that missing evidence.
        has_replication = frame.pages[:,13] >= 2
        out["observed-cross-call"] = np.where(has_replication,out[METHOD],out["within-action"])
        # A confirmed edge is the time when inter-invocation retention matters.
        out["observed-boundary-reuse"] = (out["observed-cross-call"] if frame.origin in ("start","end")
                                         else out["within-action"])
        return out


def scopes(frame):
    phase = "ACTION" if frame.phase else "WAIT"
    names = ["ALL", phase]
    if frame.origin in ("start","end"):
        names.append("RESUME" if frame.origin == "start" else "RELEASE")
    elif frame.crossed:
        names.append("CROSSED_PERIODIC")
    else:
        names.append("STABLE_" + phase)
    if frame.crossed:
        names.append("FUTURE_CROSSING")
    return names


def compare(runs, model, incumbent, budgets=BUDGETS, protect_young=True):
    counts = defaultdict(lambda: np.zeros(7,dtype=np.int64))
    diagnostics = defaultdict(lambda: np.zeros(6, dtype=np.int64))
    owner_cohorts = defaultdict(lambda: np.zeros((3,3),dtype=np.int64))
    active_calls = defaultdict(lambda: np.zeros(4,dtype=np.int64))
    for frames in runs:
        for f in frames:
            pages = f.pages
            labels = pages[:,8].astype(int)
            flags = pages[:,7]
            allowed = (flags & 2 == 0) if protect_young else np.ones(len(pages),dtype=bool)
            tie = np.random.default_rng(f.window).random(len(labels))
            rank = {
                "Memtis":histogram_policy(pages[:, :9],.75,4)[1],
                "Jenga":histogram_policy(pages[:, :9],.75,6)[1],
                "Chrono-inactive-LRU":chronolru(f),
                "v1.5":np.where(flags & 4,0.,1.),
            }
            if model:
                rank.update(model.predict(f))
            if incumbent:
                rank["previous-reuse"] = incumbent.ranks(f)["reuse-pooled"]
            ordering = {k:np.lexsort((tie,np.where(allowed,v,np.inf))) for k,v in rank.items()}
            general = [int((labels==1).sum()),int((labels==0).sum())]
            scope = scopes(f)
            if f.phase:
                active_calls[f.call] += (general[1],general[0],int((labels==2).sum()),1)
            owners = np.select((pages[:,5] == MISSING, pages[:,5] < 900), (2,0), default=1)
            counts_by_owner = np.bincount(owners*3+labels,minlength=9).reshape(3,3)
            for name in scope:
                diagnostics[name] += [len(pages),*general,int((labels==2).sum()),
                                      int(((labels==0)&allowed).sum()),1]
                owner_cohorts[name] += counts_by_owner
            for b in budgets:
                budget = min(int(b*len(pages)),int(allowed.sum()))
                oracle_n = min(budget,int(((labels==0)&allowed).sum()))
                row = (0,oracle_n,0,*general,budget,1)
                for name in scope:
                    counts[(str(b),name,"observed-label-upper-bound")] += row
                for k, order in ordering.items():
                    take = order[:budget]
                    take = take[allowed[take] & np.isfinite(rank[k][take])]
                    cold,hot,lost = np.bincount(labels[take],minlength=3)
                    for name in scope:
                        counts[(str(b),name,k)] += (hot,cold,lost,*general,budget,1)
    out = {}
    for (b,name,method), count in counts.items():
        out.setdefault(b,{}).setdefault(name,{})[method] = metrics(count)
    detail = {k:dict(zip(("pages","hot","cold","lost","allowed_cold","windows"),map(int,v)),
                     owner_cohorts=dict(zip(("under_900ms","over_900ms","unknown"),
                                            owner_cohorts[k].tolist())))
              for k,v in diagnostics.items()}
    detail["active_calls"]=[dict(call=key,cold=int(v[0]),hot=int(v[1]),lost=int(v[2]),windows=int(v[3]))
                            for key,v in sorted(active_calls.items(), key=lambda pair:int(pair[1][2]),reverse=True)]
    return out, detail


def head_to_head(results, method=METHOD):
    states = {}
    for project, data in results.items():
        operating = data["0.25"]
        for subset in PRIMARY_DOMAINS:
            if subset not in operating:
                raise ValueError(f"{project} lacks {subset} sampling")
            rows = operating[subset]
            for base in BASELINES:
                for metric in COLD_METRICS:
                    ours, other = rows[method][metric], rows[base][metric]
                    if ours is None or other is None:
                        result = "undefined"
                    else:
                        delta = ours-other if metric != "false_cold" else other-ours
                        result = "win" if delta > 1e-12 else "loss" if delta < -1e-12 else "tie"
                    states["/".join((project,subset,base,metric))] = result
    comparable = sum(v!="undefined" for v in states.values())
    wins = sum(v=="win" for v in states.values())
    return dict(outcomes=states, comparable=comparable, wins=wins,
                ties=sum(v=="tie" for v in states.values()), losses=sum(v=="loss" for v in states.values()),
                eligible=comparable > 0 and wins*10 >= comparable*9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--old-audit", type=Path)
    parser.add_argument("--method", choices=(METHOD,"observed-cross-call","observed-boundary-reuse"),default=METHOD)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    seeds = (16057,27941) if args.old_audit else SEEDS
    data = {c:[load((args.old_audit or args.capture)/c/f"{s}.log") for s in seeds] for c in PROJECTS}
    results, diagnostics, sensitivity = {}, {}, {}
    for case, traces in data.items():
        training = [run for c,runs in data.items() if c != case for run in runs]
        model = None if args.old_audit else ActionRisk(training)
        prior = ReuseRisk(frame for run in training for frame in run)
        results[case], diagnostics[case] = compare(traces,model,prior)
        if model:
            sensitivity[case], _ = compare(traces,model,prior,budgets=(.25,),protect_young=False)
        print("cold",case,flush=True)
    output = dict(results=results, sensitivity=sensitivity, diagnostics=diagnostics)
    if not args.old_audit:
        output["primary_method"] = args.method
        output["gate"] = head_to_head(results,args.method)
        output["other_candidate_gates"] = {method:head_to_head(results,method)
                                            for method in (METHOD,"observed-cross-call","observed-boundary-reuse")
                                            if method != args.method}
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
