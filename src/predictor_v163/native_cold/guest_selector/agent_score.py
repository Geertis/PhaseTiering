"""Summarize weighted cold-page classification by case, phase and replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median, quantiles

FIELDS = ("tp", "fp", "fn", "tn")
CASES = ("dask", "numba", "pydicom", "streamlink")
SEEDS = (7319, 9137)


def rows(log, name):
    prefix = name + " "
    return [json.loads(line[len(prefix):]) for line in log.splitlines() if line.startswith(prefix)]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def working_set_error(windows):
    errors = []
    for window in windows:
        hot = window["tn"] + window["fp"]
        if hot:
            estimated_hot = window["tn"] + window["fn"]
            errors.append(abs(estimated_hot - hot) / hot)
    return dict(
        windows=len(errors),
        median_relative_error=median(errors) if errors else None,
        p95_relative_error=quantiles(errors, n=100, method="inclusive")[94]
        if len(errors) > 1 else (errors[0] if errors else None),
    )


def measure(windows):
    counts = {key: sum(w[key] for w in windows) for key in FIELDS}
    tp, fp, fn, tn = (counts[key] for key in FIELDS)
    total = sum(counts.values())
    population = sum(w["population"] for w in windows)
    covered = sum(w["covered"] for w in windows)
    censored = sum(w["censored"] for w in windows)
    censored_predictions = sum(w["censored_predicted"] for w in windows)
    diagnostic = {}
    if any("fn_uncovered" in w for w in windows):
        diagnostic["fn_split"] = {key: sum(w[key] for w in windows)
                                  for key in ("fn_uncovered", "fn_young", "fn_aging")}
        shadow = {key: sum(w[f"shadow_{key}"] for w in windows) for key in FIELDS}
        stp, sfp, sfn = (shadow[key] for key in ("tp", "fp", "fn"))
        diagnostic["shadow_v14_rule"] = dict(
            **shadow, precision=ratio(stp, stp + sfp), recall=ratio(stp, stp + sfn),
            f1=ratio(2 * stp, 2 * stp + sfp + sfn),
        )
    return dict(
        **counts, **diagnostic, windows=len(windows), empty_prediction_windows=sum(not w["matched"] for w in windows),
        labeled_page_windows=total, population=population, history_covered=covered,
        history_coverage=ratio(covered, population), predicted_share=ratio(tp + fp, total),
        label_cold_share=ratio(tp + fn, total),
        precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        censored=censored, censored_predictions=censored_predictions,
        sampled_page_windows=sum(w["raw_" + key] for w in windows for key in FIELDS),
        censored_share=ratio(censored, total + censored),
        precision_if_censored_predictions_hot=ratio(tp, tp + fp + censored_predictions),
        precision_if_censored_predictions_cold=ratio(
            tp + censored_predictions, tp + fp + censored_predictions
        ),
        recall_if_all_censored_cold=ratio(tp + censored_predictions, tp + fn + censored),
        unmatched_queue=sum(w["queue"] - w["matched"] for w in windows),
        hot_pages=fp + tn,
        labeled_working_set_error=working_set_error(windows),
        raw={key: sum(w["raw_" + key] for w in windows) for key in (*FIELDS, "censored")},
    )


def phase_breakdown(windows):
    return {name: measure([w for w in windows if bool(w["active"]) == active])
            for name, active in (("ACTIVE", True), ("WAIT", False))}


def boundary_breakdown(windows):
    return {name: measure([w for w in windows if bool(w["transitions"]) == crossed])
            for name, crossed in (("stable", False), ("crossed", True))}


def tool_breakdown(windows):
    """Attribute each prediction to the runtime call known when it was made."""
    active_by_call = defaultdict(list)
    boundaries = defaultdict(list)
    stable_wait = []
    active_by_population = defaultdict(list)
    for window in windows:
        phase = window.get("prediction_phase") or {}
        final = window.get("final_phase") or {}
        if window["active"]:
            if phase.get("id") is not None:
                active_by_call[phase["id"]].append(window)
            population = window["population"]
            bucket = ("<10000" if population < 10_000 else
                      "10000-99999" if population < 100_000 else ">=100000")
            active_by_population[bucket].append(window)
        if not window["active"] and not window["transitions"]:
            stable_wait.append(window)
        if window["transitions"]:
            start = "ACTIVE" if window["active"] else "WAIT"
            stop = "ACTIVE" if final.get("active") else "WAIT"
            transitions = "multiple" if window["transitions"] > 1 else "one"
            boundaries[f"{start}->{stop} ({transitions})"].append(window)
    return dict(
        active_by_call={key: measure(value) for key, value in sorted(active_by_call.items())},
        phase_boundaries={key: measure(value) for key, value in sorted(boundaries.items())},
        active_by_population={key: measure(value) for key, value in sorted(active_by_population.items())},
        stable_wait=measure(stable_wait),
    )


def read_replay(path, plan, active_only=False):
    log = path.read_text(errors="replace")
    lines = log.splitlines()
    if (lines.count("AUDIT_GUEST_OK") != 1 or
            "AUDIT_GUEST_LIMITS max max 1" not in lines or
            any(marker in log for marker in (
                "AUDIT_GUEST_ERROR", "AUDIT_OUTER_ERROR", "Oops:", "BUG:", "Kernel panic",
            ))):
        raise ValueError(f"incomplete or unisolated Guest audit: {path}")
    if plan["topology"] == "nested" and lines.count("AUDIT_OUTER_DONE") != 1:
        raise ValueError(f"incomplete outer Guest: {path}")
    windows = rows(log, "AUDIT_WINDOW")
    done, = rows(log, "AUDIT_OBSERVER_DONE")
    replay, = rows(log, "AUDIT_REPLAY")
    peak, = [int(line.split()[1]) for line in lines if line.startswith("AUDIT_GUEST_PEAK ")]
    if (len(windows) != done["windows"] or done["errors"] or
            any(done["stats"][key] for key in ("calls", "isolated", "submitted", "reclaimed")) or
            replay["phase_runtime_errors"] or
            replay["executed_calls"] != replay["checked_original_outcomes"]):
        raise ValueError(f"unexpected action or missing replay integrity record: {path}")
    accepted, excluded = [], []
    for index, window in enumerate(windows, 1):
        if (window["index"] != index or window["covered"] > window["population"] or
                window["matched"] > window["queue"] or
                (not window.get("agent") and window["tp"] + window["fp"] +
                 window["censored_predicted"] != window["matched"]) or
                (window.get("agent") and
                 window["raw_tp"] + window["raw_fp"] + window["raw_censored_predicted"] >
                 window["matched"])):
            raise ValueError(f"invalid audit counters at window {index}: {path}")
        if "fn_uncovered" in window and (
            sum(window[key] for key in ("fn_uncovered", "fn_young", "fn_aging")) != window["fn"]
            or (window.get("agent") and
                sum(window[f"shadow_{key}"] for key in FIELDS) != sum(window[key] for key in FIELDS))
        ):
            raise ValueError(f"invalid mechanism counters at window {index}: {path}")
        if any(window["pressure"].get(key, 0) for key in ("high", "max", "oom", "oom_kill")):
            raise ValueError(f"capacity pressure reached at window {index}: {path}")
        if window["overflow"]:
            excluded.append([index, "overflow"])
        elif not 880_000_000 <= window["window_ns"] <= 970_000_000:
            excluded.append([index, "future_window_duration"])
        elif window["arm_ns"] > 80_000_000 or window["read_ns"] > 80_000_000:
            excluded.append([index, "boundary_scan_duration"])
        elif not sum(window[key] for key in FIELDS):
            excluded.append([index, "no_labels"])
        elif active_only and not window["active"]:
            excluded.append([index, "left_active_before_prediction"])
        else:
            accepted.append(window)
    if not accepted and not active_only:
        raise ValueError(f"no valid windows: {path}")
    stats = done["stats"]
    data = dict(replay, peak_bytes=peak, phase_messages=done["phase_messages"],
                mglru_aging_passes=done.get("mglru_aging_passes", 0),
                mglru_aging_cpu_ns=done.get("mglru_aging_cpu_ns", 0),
                counters=stats,
                selector_cpu_one_vcpu_pct=100 * sum(
                    stats.get(key, 0) for key in ("scan_cpu_ns", "select_cpu_ns", "action_cpu_ns")
                ) / (1e9 * replay["e2e_s"]),
                accepted_windows=len(accepted), excluded_windows=excluded,
                boundary_crossing_windows=sum(w["transitions"] > 0 for w in accepted),
                arm_ms_max=max(w["arm_ns"] for w in accepted) / 1e6 if accepted else None,
                read_ms_max=max(w["read_ns"] for w in accepted) / 1e6 if accepted else None,
                arm_ms_median=median(w["arm_ns"] for w in accepted) / 1e6 if accepted else None,
                read_ms_median=median(w["read_ns"] for w in accepted) / 1e6 if accepted else None,
                by_phase=phase_breakdown(accepted),
                by_boundary=boundary_breakdown(accepted),
                **measure(accepted))
    return data, accepted


def score(work, cases, seeds, active_only):
    result = {}
    campaign = []
    for case in cases:
        plan = json.loads((work / case / "plan.json").read_text())
        all_windows = []
        runs = {}
        for seed in seeds:
            label = f"{seed}-active" if active_only else str(seed)
            runs[seed], windows = read_replay(work / case / f"{label}.log", plan, active_only)
            all_windows.extend(windows)
        campaign.extend(all_windows)
        result[case] = dict(plan=plan, runs=runs, by_phase=phase_breakdown(all_windows),
                            by_boundary=boundary_breakdown(all_windows),
                            **tool_breakdown(all_windows), **measure(all_windows))
    return dict(cases=result, all_cases=measure(campaign), by_phase=phase_breakdown(campaign),
                by_boundary=boundary_breakdown(campaign))


def table(report):
    def pct(value):
        return "—" if value is None else f"{100 * value:.2f}%"

    def line(name, row):
        f1 = "—" if row["f1"] is None else f"{row['f1']:.3f}"
        return (f"| {name} | {row['windows']} | {row['labeled_page_windows']:,} | "
                f"{pct(row['precision'])} | {pct(row['recall'])} | {f1} | "
                f"{pct(row['history_coverage'])} | {pct(row['censored_share'])} |")

    print("| 负载 | 窗口 | 加权页次 | 精确率 | 召回率 | F1 | 历史覆盖率 | 失访比例 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, data in report["cases"].items():
        print(line(name, data))
    print(line("合并", report["all_cases"]))
    print()
    print("| 阶段或窗口类型 | 窗口 | 加权页次 | 精确率 | 召回率 | F1 | 历史覆盖率 | 失访比例 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, data in report["by_phase"].items():
        print(line(name, data))
    for name, data in report["by_boundary"].items():
        print(line({"stable": "未跨阶段", "crossed": "跨阶段"}[name], data))


def replay_table(report):
    print("| 负载 | 种子 | 工具调用 | 与原轨迹不符 | 窗口纳入／排除 | 峰值内存（GiB） |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for case, data in report["cases"].items():
        for seed, row in data["runs"].items():
            print(f"| {case} | {seed} | {row['executed_calls']} | {row['outcome_mismatches']} | "
                  f"{row['accepted_windows']}／{len(row['excluded_windows'])} | "
                  f"{row['peak_bytes'] / (1 << 30):.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--active-only", action="store_true")
    args = parser.parse_args()
    report = score(args.work, args.cases, args.seeds, args.active_only)
    if args.table:
        table(report)
        print()
        replay_table(report)
    else:
        print(json.dumps(report, indent=2))
