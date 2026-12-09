"""Test call-relative mapping lifetime separately from conditional page reuse."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from cold_boundaries import ActionRisk, METHOD, PROJECTS, SEEDS, compare, head_to_head
from cold_reuse import ReuseRisk
from score_cold_panel import MISSING, load

VALIDATION_SEEDS = (62113,62137)
DEADLINE_MS = 900.
MODELS = ("call-lifecycle", "call-lifecycle-yield", "call-lifecycle-native-floor")


def lifecycle_features(frame):
    """Only use mappings and access evidence known at the reclaim decision."""
    page = frame.pages
    hit, scan, delay, prev_delay, count, owner, smooth, flags, _, first, scans = page[:, :11].T
    observed = first < MISSING
    seen = scan < MISSING
    has_hit = hit < MISSING
    have_clock = frame.phase_age_s is not None
    age_ms = frame.phase_age_s * 1000 if have_clock else 0.
    has_owner = owner < MISSING
    new_owner = has_owner & have_clock & (owner <= age_ms)
    old_mapping = observed & have_clock & (first > age_ms)
    recent_mapping = observed & have_clock & ~old_mapping
    quiet = np.maximum(0., np.where(has_hit,hit,np.where(observed,first,0)).astype(float)
                       - np.where(seen,scan,0))
    coverage = np.where(seen, np.log1p(scans),0.)
    hit_rate = (count+.5)/(scans.astype(float)+1.)
    visit, used, action_gap, quiet_passes = page[:,13:17].T
    repeat = (used >= 2) & (visit >= 2)
    inactive = flags & 8 != 0
    native = flags & 4 != 0
    eligible = flags & 2 == 0
    fresh_share = recent_mapping[eligible].mean() if eligible.any() else 0.
    unknown_share = (~seen[eligible]).mean() if eligible.any() else 0.
    call_duration = np.full(len(page),np.log1p(age_ms/DEADLINE_MS))
    return np.column_stack((observed, has_hit, has_owner, new_owner, old_mapping, recent_mapping,
        np.log1p(np.where(has_owner,owner,0)/DEADLINE_MS), np.log1p(np.where(observed,first,0)/DEADLINE_MS),
        coverage, hit_rate, np.log1p(quiet/DEADLINE_MS), repeat,
        (used+.5)/(visit.astype(float)+1.), np.log1p(np.where(action_gap<MISSING,action_gap,0)),
        np.log1p(quiet_passes), np.log1p(smooth), inactive, call_duration, native,
        new_owner*call_duration, old_mapping*call_duration, recent_mapping*call_duration,
        recent_mapping*fresh_share, (~seen)*unknown_share,
        np.log1p(np.where(delay<MISSING,delay,0)/DEADLINE_MS),
        np.log1p(np.where(prev_delay<MISSING,prev_delay,0)/DEADLINE_MS)))


class CallLifecycle:
    """Factor the competing outcome into survival and if-survived hotness."""

    def __init__(self, runs):
        self.prior = ActionRisk(runs)
        variables, labels, weights = [], [], []
        for run in runs:
            for frame in run:
                if not frame.phase or frame.origin != "periodic":
                    continue
                flags = frame.pages[:,7]
                eligible = flags & 2 == 0
                if not eligible.any():
                    continue
                variables.append(lifecycle_features(frame)[eligible])
                labels.append(frame.pages[eligible,8])
                # Approximate equal evidence per PTE sample frame. Repeated
                # snapshots from a steady tool show time-at-risk, not new calls.
                weights.append(np.full(int(eligible.sum()),32./eligible.sum()))
        x, y, w = map(np.concatenate,(variables,labels,weights))
        self.survival = LogisticRegression(max_iter=350).fit(x,y != 2,sample_weight=w)
        keep = y != 2
        self.reuse = LogisticRegression(max_iter=350).fit(x[keep],y[keep] == 1,sample_weight=w[keep])

    def predict(self, frame):
        ranks = self.prior.predict(frame)
        if frame.phase and frame.origin == "periodic":
            x = lifecycle_features(frame)
            survival = self.survival.predict_proba(x)[:,1]
            hot_if_survival = self.reuse.predict_proba(x)[:,1]
            hot = survival * hot_if_survival
            lost = 1 - survival
            cost = hot + .25 * lost
            yield_loss = hot + lost
            native = frame.pages[:,7] & 4 != 0
            # A page already accepted by the native v1.5 age gate keeps
            # priority where its history is directly observed. The model
            # ranks within that set and supplies a rank for other candidates.
            values = (cost,yield_loss,cost + (~native))
        else:
            values = (ranks[METHOD],) * len(MODELS)
        ranks.update(zip(MODELS,values))
        return ranks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("training",type=Path)
    p.add_argument("--validation",type=Path)
    p.add_argument("--freeze",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if (a.validation is None) != (a.freeze is None):
        p.error("validation requires the preselected development result")
    inputs = {c:[a.training/c/f"{s}.log" for s in SEEDS] for c in PROJECTS}
    fingerprints = {}
    for paths in inputs.values():
        for path in paths:
            with path.open("rb") as stream:
                fingerprints[str(path.relative_to(a.training))] = hashlib.file_digest(stream,"sha256").hexdigest()
    if a.freeze:
        frozen=json.loads(a.freeze.read_text())
        if (not frozen["development_only"] or frozen["selected"] not in MODELS
                or frozen["training_sha256"] != fingerprints):
            raise ValueError("invalid development selection")
    original = {c:[load(path) for path in paths] for c,paths in inputs.items()}
    check = ({c:[load(a.validation/c/f"{s}.log") for s in VALIDATION_SEEDS] for c in PROJECTS}
             if a.validation else original)
    results, details = {}, {}
    for c, runs in check.items():
        training = [r for project, job in original.items() if project != c for r in job]
        results[c], details[c] = compare(runs,CallLifecycle(training),ReuseRisk(f for r in training for f in r))
        print(c,flush=True)
    methods = {name:head_to_head(results,name) for name in (METHOD,*MODELS)}
    # Use stable ACTION to choose between the explanatory models. The
    # endpoint decision is already preserved by construction.
    d = {name:float(np.mean([r["0.25"]["STABLE_ACTION"][name]["f1"]
                              for r in results.values() if "STABLE_ACTION" in r["0.25"]]))
         for name in MODELS}
    chosen=frozen["selected"] if a.freeze else max(d,key=d.get)
    a.output.write_text(json.dumps(dict(version="1.5.1",training_sha256=fingerprints,
        results=results,detail=details,gate=methods,
        mean_stable_action_f1=d,selected=chosen,development_only=a.validation is None),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
