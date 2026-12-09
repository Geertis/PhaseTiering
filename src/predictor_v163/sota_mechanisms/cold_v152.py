"""Rank cold-page yield and refault risk with decision-time boundary evidence."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from cold_boundaries import PROJECTS, SEEDS, compare, domain, head_to_head
from cold_lifecycle import CallLifecycle, lifecycle_features
from score_cold_panel import MISSING, load

VALIDATION_SEEDS = (73331, 73351)
OLD_VALIDATION_SEEDS = (62113, 62137)
INCUMBENT = "call-lifecycle-native-floor"
CANDIDATES = ("boundary-yield", "boundary-balanced", "boundary-refault", "boundary-joint")


def evidence(frame):
    page = frame.pages
    flags = page[:, 7]
    allowed = flags & 2 == 0
    hit_age, scan_age, delay, prev_delay, count, owner, smooth = page[:, :7].T
    first_seen, scans = page[:, 9:11].T
    # Competing pages in the same frame share the same budget. Ratios and
    # reference clocks preserve their evidence when workloads differ in age.
    lru = page[:, 11].astype(np.uint32) + (page[:, 12].astype(np.uint32) << 16)
    observation = scan_age < MISSING
    known = hit_age < MISSING
    groups = np.column_stack((observation, known, flags & 4 != 0, lru > 0, count > 0))
    prevalence = groups[allowed].mean(0) if allowed.any() else np.zeros(groups.shape[1])
    age = np.where(known, hit_age, np.where(first_seen < MISSING, first_seen, np.nan))
    # Native LRU order can reveal an otherwise unobserved history. Use its
    # percentile in the sample rather than the node-wide traversal index.
    ranked = np.sort(lru[lru > 0])
    lru_rank = np.where(lru > 0, np.searchsorted(ranked, lru) / max(1, len(ranked)), np.nan)
    clock = [np.where(c < MISSING, np.log1p(c), np.nan)
             for c in (hit_age, scan_age, owner, delay, prev_delay, first_seen)]
    return np.column_stack((lifecycle_features(frame), groups, *clock, lru_rank, age,
                            np.log1p(count), np.log1p(scans), smooth,
                            np.broadcast_to(prevalence, groups.shape),
                            np.full(len(page), np.log1p(len(page))),
                            np.full(len(page), domain(frame)))).astype(np.float32)


class BoundaryRisk:
    """Estimate separate cold, hot and mapping-loss probabilities per snapshot."""

    def __init__(self, runs):
        self.incumbent = CallLifecycle(runs)
        features, outcomes, weights, states = [], [], [], []
        for run in runs:
            n_by_call = Counter((domain(f), f.call) for f in run)
            for frame in run:
                allowed = frame.pages[:, 7] & 2 == 0
                if not allowed.any():
                    continue
                phase = domain(frame)
                features.append(evidence(frame)[allowed])
                outcomes.append(frame.pages[allowed, 8])
                states.append(np.full(allowed.sum(), phase))
                # A long command contributes repeated correlated page scans.
                # Keep some exposure weight without counting them as independent calls.
                budget_weight = 256 / np.sqrt(n_by_call[phase, frame.call])
                weights.append(np.full(allowed.sum(), budget_weight / allowed.sum()))
        x, y, w, d = map(np.concatenate, (features, outcomes, weights, states))
        self.joint = self.fit(x, y, w)
        self.by_state = {}
        for phase in range(4):
            include = d == phase
            self.by_state[phase] = self.fit(x[include], y[include], w[include])

    @staticmethod
    def fit(x, y, w):
        return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, learning_rate=.09,
                                              min_samples_leaf=80, l2_regularization=3.,
                                              early_stopping=False).fit(x, y, sample_weight=w)

    @staticmethod
    def probabilities(model, x):
        p = np.zeros((len(x), 3))
        p[:, model.classes_] = model.predict_proba(x)
        return p

    def predict(self, frame):
        # Preserve the exact v1.5.1 outputs on the common input for comparison.
        old = self.incumbent.predict(frame)[INCUMBENT]
        x = evidence(frame)
        pooled = self.probabilities(self.joint, x)
        _, hot, lost = (.5 * (pooled + self.probabilities(self.by_state[domain(frame)], x))).T
        return {INCUMBENT: old, CANDIDATES[0]: hot + lost, CANDIDATES[1]: hot + .5 * lost,
                CANDIDATES[2]: hot + .25 * lost, CANDIDATES[3]: pooled[:, 1] + .5 * pooled[:, 2]}


def fingerprints(captures):
    result = {}
    for index, (root, seeds) in enumerate(captures):
        for project in PROJECTS:
            for seed in seeds:
                relative = Path(project) / f"{seed}.log"
                with (root / relative).open("rb") as stream:
                    result[f"{index}/{relative}"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def read_runs(root, seeds):
    return {p: [load(root / p / f"{s}.log") for s in seeds] for p in PROJECTS}


def evaluate_fold(job):
    project, training, check = job
    with threadpool_limits(limits=4):
        results, detail = compare(check, BoundaryRisk(training), None)
    print(project, flush=True)
    return project, results, detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("--recheck", type=Path, required=True, help="previous validation, now development")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="independent leave-one-project-out folds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.validation) != bool(args.freeze):
        parser.error("validation requires the development freeze")
    key = fingerprints(((args.training, SEEDS), (args.recheck, OLD_VALIDATION_SEEDS)))
    selected = None
    if args.freeze:
        frozen = json.loads(args.freeze.read_text())
        if (not frozen["development_only"] or frozen["training_sha256"] != key
                or frozen["selected"] not in CANDIDATES):
            parser.error("invalid development freeze")
        selected = frozen["selected"]
    original = read_runs(args.training, SEEDS)
    recheck = read_runs(args.recheck, OLD_VALIDATION_SEEDS)
    validation = read_runs(args.validation, VALIDATION_SEEDS) if args.validation else recheck
    jobs = [(project, [run for p in PROJECTS if p != project for run in original[p] + recheck[p]], check)
            for project, check in validation.items()]
    if args.workers == 1:
        folds = list(map(evaluate_fold, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            folds = list(pool.map(evaluate_fold, jobs))
    results = {project: result for project, result, _ in folds}
    details = {project: detail for project, _, detail in folds}
    gates = {name: head_to_head(results, name) for name in (*CANDIDATES, INCUMBENT)}
    if selected is None:
        selected = max(CANDIDATES, key=lambda name: (gates[name]["wins"], -gates[name]["losses"]))
    args.output.write_text(json.dumps(dict(version="1.5.2", selected=selected, training_sha256=key,
        evaluation_sha256=fingerprints(((args.validation or args.recheck,
                                        VALIDATION_SEEDS if args.validation else OLD_VALIDATION_SEEDS),)),
        development_only=args.validation is None, results=results, detail=details, gate=gates),
        indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
