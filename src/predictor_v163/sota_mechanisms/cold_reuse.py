"""Compare discrete, censored reuse-risk estimates against paper decision rules."""

import argparse
import json
from pathlib import Path

import numpy as np

from score_cold_panel import BUDGETS, Chrono, DEVELOPMENT, HOLDOUT, MISSING, histogram_policy, load

SEEDS = (16057, 27941)
DOMAINS = ("ACTION", "WAIT")


def evidence(frame, horizon=.9):
    age, scan, cit, previous, hits, owner, _, flags, _, observed, scans = frame.pages[:, :11].T
    # A scan interval can only certify quiet before that scan. First mapping
    # contact provides a lower bound for a never-hit but repeatedly seen page.
    origin = np.where(age < MISSING, age, observed).astype(float)
    quiet = np.maximum(0, origin - scan)
    quantum = 1000 * horizon
    quiet_band = np.digitize(quiet, quantum * np.array([.25, .5, 1., 2., 4.]))
    proof = np.select((scans < 2, age == MISSING, (cit != MISSING) & (previous != MISSING)),
                      (0, 1, 3), default=2)
    frequency = np.digitize((hits + .5) / (scans.astype(float) + 1.), (.10, .30, .60))
    owner_band = np.digitize(owner, quantum * np.array([1., 4.]))
    last_interval = np.maximum(cit, previous).astype(float)
    short_reuse = (proof == 3) & (last_interval <= quantum)
    return (proof, quiet_band, frequency, owner_band, short_reuse.astype(int),
            np.full(len(age), frame.phase, dtype=int), (flags & 8 != 0).astype(int))


# Store counts at each nested resolution. Shrink by one sampled PMD (512/16)
# so a rare phase/page combination borrows evidence from its parent.
LEVELS = ((0, 1), (0, 1, 2), (0, 1, 2, 3, 4), (0, 1, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5, 6))
SHAPE = (4, 6, 4, 3, 2, 2, 2)


class ReuseRisk:
    def __init__(self, frames):
        self.counts = [np.zeros(tuple(SHAPE[i] for i in level) + (3,)) for level in LEVELS]
        for frame in frames:
            signals = evidence(frame)
            labels = frame.pages[:, 8].astype(int)
            # Average per window, scaling back to one sampled PMD. This gives
            # long-lived windows weight without letting 1 GiB dominate a tool.
            weights = np.full(len(labels), 32. / len(labels))
            for level, counts in zip(LEVELS, self.counts):
                indices = tuple(signals[i] for i in level) + (labels,)
                counts += np.bincount(np.ravel_multi_index(indices, counts.shape),
                                      weights, minlength=counts.size).reshape(counts.shape)

    def ranks(self, frame):
        signals = evidence(frame)
        parent = np.tile(np.full(3, 1. / 3), (len(frame.pages), 1))
        ranks = {}
        for depth, (level, counts) in enumerate(zip(LEVELS, self.counts)):
            local = counts[tuple(signals[i] for i in level)]
            parent = (local + 32. * parent) / (local.sum(1, keepdims=True) + 32.)
            # Unit loss for a wasted slot, distinct from the cost of a hot
            # migration. The ranking at each operating weight is frozen.
            if depth in (2, 4):
                name = "reuse-pooled" if depth == 2 else "reuse-phase"
                ranks[name] = parent[:, 1] + .25 * parent[:, 2]
                ranks[name + "-durable"] = parent[:, 1] + .75 * parent[:, 2]
        pages = frame.pages
        known = pages[:, 1] < MISSING
        cool_bin = np.where(known, np.floor(np.log2(1. + pages[:, 6])), 16)
        ranks["frequency-guard"] = cool_bin + .999 * ranks["reuse-pooled"]
        # Native reclaim eligibility is a separate observation about survival
        # under prior accesses. Keep it primary when frequency is saturated.
        inactive = pages[:, 7] & 8 != 0
        ranks["inactive-frequency-guard"] = (~inactive) * 17 + ranks["frequency-guard"]
        return ranks


def chronolru(frame):
    pages = frame.pages
    if pages.shape[1] < 11:
        raise ValueError("Chrono demotion requires the classic LRU panel")
    inactive = pages[:, 7] & 8 != 0
    if pages.shape[1] >= 13:
        rank = pages[:,11].astype(np.uint32) + (pages[:,12].astype(np.uint32) << 16)
        return np.where(rank > 0, rank, np.inf)
    age, observed = pages[:, 0], pages[:, 9]
    # Among known classic inactive-anon folios, use the shared probe's last
    # reference clock as an LRU-order proxy. Unknowns remain last in the list.
    proxy = np.where(age < MISSING, age, np.where(observed < MISSING, observed, 0))
    return np.where(inactive, -proxy.astype(float), np.inf)


def metrics(count):
    hot, cold, lost, all_hot, all_cold, capacity, windows = (int(x) for x in count)
    issued = hot + cold + lost
    return dict(hot=hot, cold=cold, lost=lost, issued=issued, eligible_budget=capacity, windows=windows,
                hot_per_issued=hot/issued if issued else None, cold_per_budget=cold/capacity if capacity else None,
                false_cold=hot/all_hot if all_hot else None, cold_recall=cold/all_cold if all_cold else None,
                cold_precision=cold/(hot+cold) if hot+cold else None,
                f1=2*cold/(cold+hot+all_cold) if cold+hot+all_cold else None)


def score(runs, model):
    out = {str(b): {p: {} for p in ("ALL", *DOMAINS, "BOUNDARY", "STABLE")} for b in BUDGETS}
    samples = []
    for frames in runs:
        chronology = {b: Chrono() for b in BUDGETS}
        for frame in frames:
            pages = frame.pages
            labels = pages[:, 8].astype(int)
            flags = pages[:, 7]
            young = flags & 2 != 0
            tie = np.random.default_rng(frame.window).random(len(labels))
            scores = model.ranks(frame)
            scores["Chrono-inactive-LRU"] = chronolru(frame)
            scores["v1.5"] = np.where(flags & 4, 0., 1.)
            scores["Jenga"] = histogram_policy(pages[:, :9], .75, 6)[1]
            scores["Memtis"] = histogram_policy(pages[:, :9], .75, 4)[1]
            samples.append(dict(call=frame.call, action=frame.phase, crossed=frame.crossed,
                                decision_s=frame.decision_s))
            phase = "ACTION" if frame.phase else "WAIT"
            scopes = ("ALL", phase, "BOUNDARY" if frame.crossed else "STABLE")
            for b in BUDGETS:
                limit = min(int(b * len(pages)), int((~young).sum()))
                scores["CIT-promotion-adapter"] = chronology[b].observe(pages[:, :9], 1-b)[1]
                for name, values in scores.items():
                    rank = np.where(young, np.inf, values)
                    idx = np.lexsort((tie, rank))[:limit]
                    chosen = labels[idx[np.isfinite(rank[idx])]]
                    cold, hot, lost = np.bincount(chosen, minlength=3)
                    row = np.array((hot, cold, lost, (labels == 1).sum(), (labels == 0).sum(), limit, 1))
                    for scope in scopes:
                        value = out[str(b)][scope].setdefault(name, np.zeros(7, dtype=np.int64))
                        value += row
    return {budget: {phase: {method: metrics(c) for method,c in group.items()}
                     for phase,group in groups.items()} for budget,groups in out.items()}, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--lru-validation", type=Path)
    args = parser.parse_args()
    projects = DEVELOPMENT if args.development_only or args.lru_validation else DEVELOPMENT + HOLDOUT
    runs = {case: [load(args.captures / case / f"{s}.log") for s in SEEDS] for case in projects}
    if args.lru_validation:
        runs.update({case:[load(args.lru_validation / case / f"{s}.log") for s in (37123,48221)]
                     for case in HOLDOUT})
    folds = {}
    sampling = {}
    for case in DEVELOPMENT:
        model = ReuseRisk(frame for name in DEVELOPMENT if name != case
                          for run in runs[name] for frame in run)
        folds[case], sampling[case] = score(runs[case], model)
        print("cold development", case, flush=True)
    choices = ("reuse-pooled", "reuse-phase", "reuse-pooled-durable", "reuse-phase-durable",
               "frequency-guard", "inactive-frequency-guard")
    # Use the equal-project average with an explicit unit for reclaim yield
    # and false-cold damage. Paper and candidate thresholds stay unchanged.
    development_loss = {name: float(np.mean([
        row["0.25"][phase][name]["false_cold"] - row["0.25"][phase][name]["cold_per_budget"]
        for row in folds.values() for phase in DOMAINS
    ])) for name in choices}
    candidate = min(choices, key=development_loss.get)
    holdout = {}
    gate = {}
    if not args.development_only:
        model = ReuseRisk(frame for name in DEVELOPMENT for run in runs[name] for frame in run)
        for case in HOLDOUT:
            holdout[case], sampling[case] = score(runs[case], model)
            print("cold held-out", case, flush=True)
        for case, result in holdout.items():
            for phase in DOMAINS:
                matched = result["0.25"][phase]
                for baseline in ("Memtis", "Jenga", "Chrono-inactive-LRU", "v1.5"):
                    new, old = matched[candidate], matched[baseline]
                    gate[f"{case}/{phase}/{baseline}"] = (
                        new["false_cold"] <= old["false_cold"] and
                        new["cold_per_budget"] >= old["cold_per_budget"])
    args.output.write_text(json.dumps(dict(development=folds, holdout=holdout, chosen=candidate,
        development_loss=development_loss, sampling=sampling, gate=gate,
        eligible_for_integration=bool(gate) and all(gate.values())), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
