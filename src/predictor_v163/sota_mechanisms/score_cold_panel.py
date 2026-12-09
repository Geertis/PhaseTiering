"""Score page-tiering paper mechanisms on a common sampled access stream."""

import argparse
import base64
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "native_cold/guest_selector"))
from agent_score import read_replay

MISSING = 65535
DEVELOPMENT = ("dask", "numba", "pydicom", "streamlink")
HOLDOUT = ("xonsh", "github3")
BUDGETS = (.10, .25, .50)
CANDIDATES = ("recency", "lifecycle", "phase", "action-balanced", "frequency-first", "frequency-mix")
SURVIVAL_CANDIDATES = ("survival", "survival-frequency")
PAPERS = ("Memtis", "Jenga", "Chrono")


@dataclass
class Frame:
    phase: bool
    pages: np.ndarray
    window: int
    call: str | None = None
    crossed: bool = False
    decision_s: float | None = None
    origin: str = "periodic"
    phase_age_s: float | None = None


def load(path):
    plan = json.loads(path.with_name("plan.json").read_text())
    _, frames = read_replay(path, plan)
    raw = {}
    with path.open() as stream:
        for line in stream:
            if line.startswith(("AUDIT_PANEL ", "AUDIT_PANEL_V2 ", "AUDIT_PANEL_V3 ", "AUDIT_PANEL_V4 ")):
                tag, key, data = line.split()
                if int(key) in raw:
                    raise ValueError(f"duplicate panel window in {path}")
                width = {"AUDIT_PANEL":9, "AUDIT_PANEL_V2":11, "AUDIT_PANEL_V3":13, "AUDIT_PANEL_V4":17}[tag]
                raw[int(key)] = np.frombuffer(zlib.decompress(base64.b64decode(data, validate=True)),
                                             dtype="<u2").reshape(-1, width)
    result = []
    for frame in frames:
        pages = raw[frame["index"]]
        flags, label = pages[:, 7:9].T
        if (flags > (15 if pages.shape[1] >= 11 else 7)).any() or (label > 2).any() or (pages[:, 6] > pages[:, 4]).any():
            raise ValueError(f"invalid panel metadata in {path} window {frame['index']}")
        selected = flags & 4 != 0
        expected = (
            (selected & (label == 0)).sum(), (selected & (label == 1)).sum(),
            (~selected & (label == 0)).sum(), (~selected & (label == 1)).sum(),
            (label == 2).sum(),
        )
        if list(expected) != [frame["raw_" + name] for name in ("tp","fp","fn","tn","censored")]:
            raise ValueError(f"panel and kernel truth counts differ in {path} window {frame['index']}")
        phase = frame.get("prediction_phase") or {}
        decision = frame.get("decision_ns")
        start_ns = phase.get("time_ns")
        phase_age = (decision - start_ns)/1e9 if decision is not None and start_ns is not None else None
        result.append(Frame(bool(frame["active"]), pages, frame["index"], phase.get("id"),
                            bool(frame["transitions"]), decision / 1e9 if decision else None,
                            frame.get("origin", "periodic"), phase_age if phase_age is None or phase_age >= 0 else None))
    return result


def histogram_policy(pages, fast_fraction, count_column):
    """Fit logarithmic bins to capacity, keeping the original warm class."""
    scan, accesses, flags = pages[:, (1,count_column,7)].T
    bins = np.floor(np.log2(1. + accesses)).astype(int).clip(0, 15)
    observed = scan != MISSING
    sizes = np.bincount(bins[observed], minlength=16)
    capacity = int(len(pages)*fast_fraction)
    size, hot = 0, 16
    for level in range(15, -1, -1):
        if size + sizes[level] > capacity:
            break
        size += sizes[level]
        hot = level
    warm = hot if size > .9*capacity else hot-1
    # Preserve the paper's warm bin. Unobserved pages have no frequency rank.
    native = observed & (bins < warm) & (flags & 2 == 0)
    ranking = np.where(observed, bins, 16.).astype(float)
    return native, ranking


class Chrono:
    """Chrono §§3.1–3.2 two-round filter and feedback on the admission rate."""

    def __init__(self):
        self.threshold = 1000.

    def observe(self, pages, fraction):
        age, scan, first, second, _, _, _, flags, _ = pages.T
        measured = (first < MISSING) & (second < MISSING)
        observed = scan < MISSING
        cit = np.maximum(first, second)
        # Both rearm-to-access observations must pass, with the first-round
        # candidate filtered again at the second observation.
        hot = measured & (cit <= self.threshold)
        # A quiet completed observation provides independent demotion evidence.
        quiet = np.where(observed & (age < MISSING), np.maximum(0., age.astype(float)-scan), 0.)
        cold = observed & (~hot) & ((quiet >= self.threshold) | measured) & (flags & 2 == 0)
        ranking = np.where(
            observed & ~hot & (quiet >= self.threshold), -2.-np.log1p(quiet),
            np.where(measured & ~hot, -1.-np.log1p(cit)/100., 0.),
        )
        ranking[hot] = 1. + 1./cit[hot]
        # Paper semi-auto closes a feedback loop on the measured enqueue rate.
        # The shadow experiment supplies its rate target as a share of the panel.
        measured_fraction = hot.sum()/len(pages)
        if measured_fraction > 1.1*fraction:
            self.threshold = max(1., min(.9*self.threshold, self.threshold-1))
        elif measured_fraction < .2*fraction:
            self.threshold = min(2000., max(1.5*self.threshold, self.threshold+10))
        elif measured_fraction < .9*fraction:
            self.threshold = min(2000., max(1.1*self.threshold, self.threshold+1))
        return cold, ranking


def features(frame, variant):
    age, scan, first, second, hits, owner, _, flags, _ = frame.pages[:, :9].T
    result = [np.log1p(age), np.log1p(scan), np.log1p(hits), (flags & 2 != 0)]
    if variant != "recency":
        result.extend((np.log1p(first), np.log1p(second), np.log1p(owner),
                       (flags & 1 != 0), np.log1p(age.astype(float)/(first+1.))))
    if variant in ("phase", "action-balanced"):
        result.append(np.full(len(age), frame.phase))
    return np.column_stack(result)


def train(frames, variant):
    data, truth, weights = [], [], []
    rng = np.random.default_rng(1784)
    for frame in frames:
        labels = frame.pages[:, 8]
        valid = np.arange(len(labels)) if variant == "survival" else np.flatnonzero(labels < 2)
        if not len(valid):
            continue
        take = rng.choice(valid, min(1000, len(valid)), replace=False)
        data.append(features(frame, variant)[take])
        truth.append(labels[take] if variant == "survival" else labels[take] == 1)
        weights.append(np.full(len(take), (4. if variant == "action-balanced" and frame.phase else 1.)/len(take)))
    model = HistGradientBoostingClassifier(max_iter=95, max_leaf_nodes=12,
        learning_rate=.10, l2_regularization=.15, early_stopping=False, random_state=1784)
    model.fit(np.vstack(data), np.concatenate(truth), sample_weight=np.concatenate(weights))
    return model


def train_models(frames, variants):
    models = {}
    for name in variants:
        base = "recency" if name in ("frequency-first", "frequency-mix") else name.removesuffix("-frequency")
        if base not in models:
            models[base] = train(frames, base)
        models[name] = models[base]
    return {name:models[name] for name in variants}


def counts(selected, labels):
    return np.bincount((selected.astype(int)*2 + labels)[labels < 2], minlength=4)


def values(c):
    fn, tn, tp, fp = (int(v) for v in c)
    ratio = lambda a,b: a/b if b else None
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), false_cold_rate=ratio(fp,fp+tn),
                f1=ratio(2*tp,2*tp+fp+fn), selected=tp+fp)


def score(runs, models):
    totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    windows = defaultdict(int)
    exposure = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for frames in runs:
        chrono = {b: Chrono() for b in BUDGETS}
        for frame in frames:
            pages = frame.pages[:, :9]
            labels = pages[:, -1]
            phase = "ACTION" if frame.phase else "WAIT"
            rng = np.random.default_rng(frame.window)
            tie = rng.random(len(labels))
            s = pages[:, -2]
            young = s & 2 != 0
            existing = s & 4 != 0
            new_ranks = {}
            for name, model in models.items():
                if name in ("frequency-first", "frequency-mix"):
                    risk = model.predict_proba(features(frame,"recency"))[:,1]
                    buckets = np.where(pages[:,1] < MISSING, np.floor(np.log2(1.+pages[:,6])), 16.)
                    scale = .99 if name == "frequency-first" else 4.
                    new_ranks[name] = buckets+scale*risk
                elif name in SURVIVAL_CANDIDATES:
                    probability = model.predict_proba(features(frame, "survival"))
                    # A hot page risks a refault. A disappearing page yields no
                    # durable headroom and can waste a migration slot.
                    outcome = dict(zip(model.classes_, probability.T))
                    risk = np.zeros(len(labels)) + outcome.get(1, 0.) + .5 * outcome.get(2, 0.)
                    if name == "survival-frequency":
                        buckets = np.where(pages[:,1] < MISSING, np.floor(np.log2(1.+pages[:,6])), 16.)
                        risk = buckets + .99 * risk
                    new_ranks[name] = risk
                else:
                    new_ranks[name] = model.predict_proba(features(frame,name))[:,1]
            # Kernel eligibility guard is applied identically for ranked selections.
            # Ties use the same deterministic random ordering across all methods.
            for scope in ("ALL", phase):
                windows[scope] += 1
                exposure[scope] += (len(pages), (pages[:,1] < MISSING).sum(),
                                    ((pages[:,2] < MISSING) & (pages[:,3] < MISSING)).sum())
                totals[(scope, "native", "v1.5")] += counts(existing, labels)
            for budget in BUDGETS:
                md, mr = histogram_policy(pages, 1-budget, 4)
                jd, jr = histogram_policy(pages, 1-budget, 6)
                cd, cr = chrono[budget].observe(pages, 1-budget)
                for scope in ("ALL", phase):
                    totals[(scope, str(budget), "Memtis-threshold")] += counts(md, labels)
                    totals[(scope, str(budget), "Jenga-threshold")] += counts(jd, labels)
                    totals[(scope, str(budget), "Chrono-two-round")] += counts(cd, labels)
                for name, rank in {"Memtis":mr, "Jenga":jr, "Chrono":cr,
                                   "v1.5":np.where(existing,0.,1.), **new_ranks}.items():
                    rank = np.where(young, np.inf, rank)
                    first = np.lexsort((tie, rank))[:int(budget*len(labels))]
                    chosen = np.zeros(len(labels), dtype=bool)
                    chosen[first[np.isfinite(rank[first])]] = True
                    for scope in ("ALL", phase):
                        totals[(scope, str(budget), name)] += counts(chosen, labels)
    out = {scope: {"windows": n, "scores": {}, "exposure": dict(zip(
        ("sampled_pages", "seen_pte", "two_intervals"), map(int, exposure[scope])))}
        for scope,n in windows.items()}
    for (scope, budget, name), c in totals.items():
        out[scope]["scores"].setdefault(budget, {})[name] = values(c)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--development-results", type=Path)
    parser.add_argument("--explore-survival", action="store_true",
                        help="score survival-aware risks on development data only")
    args = parser.parse_args()
    if args.explore_survival and (not args.development_only or args.development_results):
        parser.error("--explore-survival requires a fresh --development-only run")
    variants = ("frequency-first", *SURVIVAL_CANDIDATES) if args.explore_survival else CANDIDATES
    data = {case: [load(args.work/case/f"{seed}.log") for seed in (7319,9137)]
            for case in DEVELOPMENT}
    fingerprints = {}
    for case in DEVELOPMENT:
        for seed in (7319,9137):
            path = args.work/case/f"{seed}.log"
            with path.open("rb") as stream:
                fingerprints[f"{case}/{seed}"] = hashlib.file_digest(stream,"sha256").hexdigest()
    if args.development_results:
        frozen = json.loads(args.development_results.read_text())
        result = {key:frozen[key] for key in ("development", "development_loss", "frozen_candidate", "development_fingerprints")}
        if (set(result["development"]) != set(DEVELOPMENT) or result["frozen_candidate"] not in CANDIDATES or
                result["development_fingerprints"] != fingerprints):
            raise ValueError("development artifact does not match the frozen protocol")
    else:
        dev = {}
        for case in DEVELOPMENT:
            training = [frame for other in DEVELOPMENT if other != case for run in data[other] for frame in run]
            dev[case] = score(data[case], train_models(training, variants))
            print("development cold", case, flush=True)
        # Give equal weight to projects at the primary ACTION operating point.
        loss = {n: np.mean([r["ACTION"]["scores"]["0.25"][n]["false_cold_rate"] for r in dev.values()
                           if "ACTION" in r and r["ACTION"]["scores"]["0.25"][n]["false_cold_rate"] is not None])
                for n in variants}
        result = dict(development=dev, development_loss=loss, development_fingerprints=fingerprints)
        if not args.explore_survival:
            result["frozen_candidate"] = min(loss, key=loss.get)
    if not args.development_only:
        chosen = result["frozen_candidate"]
        training = [frame for case in DEVELOPMENT for run in data[case] for frame in run]
        models = train_models(training, (chosen,))
        holdout = {case: score([load(args.work/case/f"{seed}.log") for seed in (7319,9137)], models)
                   for case in HOLDOUT}
        gate = {}
        advantage = dict.fromkeys(PAPERS, False)
        for case, result_case in holdout.items():
            for phase in ("ACTION", "WAIT"):
                scores = result_case.get(phase, {}).get("scores", {}).get("0.25", {})
                candidate = scores.get(chosen, {})
                for paper in PAPERS:
                    base = scores.get(paper, {})
                    paired = all(candidate.get(k) is not None and base.get(k) is not None
                                 for k in ("precision", "recall", "false_cold_rate"))
                    gate[f"{case}/{phase}/{paper}"] = bool(paired and
                        candidate["precision"] >= base["precision"] and candidate["recall"] >= base["recall"] and
                        candidate["false_cold_rate"] <= base["false_cold_rate"])
                    if paired and candidate["false_cold_rate"] < base["false_cold_rate"]:
                        advantage[paper] = True
        result.update(holdout=holdout, gate=gate, advantage=advantage,
                      eligible_for_integration=all(gate.values()) and all(advantage.values()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
