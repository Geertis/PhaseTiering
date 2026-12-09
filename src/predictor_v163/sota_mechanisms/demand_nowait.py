"""Forecast demand on unmodified dispatch clocks using completed-tool footprints."""

import numpy as np

from demand_v162 import distance, history, memory_state, phase_clock, phase_distance, TARGET_SECONDS
from forecast_capacity import Q, QUANTUM_MIB


def completed_marks(trace, origins):
    """Encode the last completed tool using memory samples at or before completion."""
    starts, ends = trace.requests.T
    order = np.argsort(ends, kind="stable")
    starts, ends = starts[order], ends[order]
    before = np.searchsorted(trace.ticks, starts, side="right") - 1
    after = np.searchsorted(trace.ticks, ends, side="right") - 1
    marks = np.zeros((len(ends) + 1, 5))
    for i, (first, last) in enumerate(zip(before, after), start=1):
        if first < 0 or last < first or not trace.valid[first:last + 1].all():
            continue
        values = trace.values[first:last + 1, 0]
        growth = values[-1] - values[0]
        swing = values.max() - values.min()
        marks[i] = (1., np.log1p(ends[i - 1] - starts[i - 1]), np.sign(growth),
                    np.log1p(abs(growth) / QUANTUM_MIB), np.log1p(swing / QUANTUM_MIB))
    completed = np.searchsorted(ends, origins, side="right")
    since = np.where(completed > 0, origins - ends[np.maximum(0, completed - 1)], 32.)
    return np.column_stack((np.log1p(since),
                            marks[completed], marks[np.maximum(0, completed - 1)]))


def match_completed(query, previous):
    # With missing cgroup observations the service chronology still carries age.
    return (abs(query[0] - previous[:, 0])
            + .5 * abs(query[1:6] - previous[:, 1:6]).sum(1)
            + .25 * abs(query[6:] - previous[:, 6:]).sum(1))


def renewal_forecasts(trace, item, pooled_states, reference, local=None):
    """Compare memory/phase states with and without completed-tool footprints."""
    x, y, _, times = item
    states = memory_state(x)
    charges = x[:, 0, -1]
    phases = phase_clock(trace.requests, times)
    past, old_states, old_phase, marks, valid, _ = history(trace) if local is None else local
    features = completed_marks(trace, times)
    old_features = completed_marks(trace, past)
    methods = ("completed-tool", "completed-tool-sharp", "current-charge")
    result = {name: np.empty((*y.shape, len(Q))) for name in methods}
    result["current-charge"][:] = charges[:, None, None]
    for i, now in enumerate(times):
        pool_gap = distance(states[i], pooled_states)
        count = min(len(pooled_states), 128)
        closest = np.argpartition(pool_gap, count - 1)[:count]
        global_weights = (1 + pool_gap[closest]) ** -2
        global_weights /= global_weights.sum()
        for j, horizon in enumerate(TARGET_SECONDS):
            start = np.searchsorted(past, now - horizon - 256., side="left")
            end = np.searchsorted(past, now - horizon + 1e-8, side="right")
            selected = np.arange(start, end)[valid[start:end, j]]
            memory_gap = distance(states[i], old_states[selected])
            rhythm_gap = phase_distance(phases[i], old_phase[selected])
            previous_gap = match_completed(features[i], old_features[selected])
            values = np.r_[reference[closest, j], marks[selected, j]]
            # Tighter recurrence is useful after several repeated commands.
            # The broader conditional distribution transfers better between tools.
            for name, sharpness, prior in (("completed-tool", 1., .25),
                                            ("completed-tool-sharp", 2., .125)):
                local_weights = .25 * (1 + .75 * memory_gap + rhythm_gap + sharpness * previous_gap) ** -2
                weights = np.r_[prior * global_weights, local_weights]
                mark = np.quantile(values, Q, weights=weights, method="inverted_cdf")
                result[name][i, j] = np.maximum(0., charges[i] + mark)
    return result


def state_coordinate(kind, x, clock):
    """Continuous regime coordinate computed entirely from the current prefix."""
    charge = x[:, 0]
    volatility = np.log2(1 + np.ptp(charge, axis=1) / QUANTUM_MIB) / 5
    age = np.log2(1 + clock[:, 1]) / 4
    scale = (np.log2(np.maximum(charge[:, -1], QUANTUM_MIB)) - 5) / 4
    choices = {"phase": age, "volatility": volatility, "scale": scale,
               "rhythm": (age + volatility) / 2, "footprint": (scale + volatility) / 2}
    if kind == "static":
        return np.zeros(len(charge))
    return np.clip(choices[kind], 0, 1)


def mix_forecasts(x, clock, predictions, settings):
    """Run the same trained mixture regardless of workload or scoring scope."""
    output = np.zeros_like(next(iter(predictions.values())))
    spread = np.sqrt(np.log1p(np.ptp(x[:, 0], axis=1) / QUANTUM_MIB))
    for horizon, columns in (("1", slice(0, 2)), ("3", slice(2, 4))):
        model = settings[horizon]
        experts = model["experts"]
        coefficients = np.asarray(model["weights"])
        regimes = 1 if model["gate"] == "static" else 2
        size = len(experts) * regimes
        weights = coefficients[:size].reshape(regimes, len(experts))
        if not np.allclose(weights.sum(1), 1.) or (weights < 0).any():
            raise ValueError("mixture weights must form a convex combination in every regime")
        values = np.stack([predictions[name][:, columns] for name in experts], axis=1)
        blend = np.einsum("neqk,e->nqk", values, weights[0])
        g = state_coordinate(model["gate"], x, clock)
        if regimes == 2:
            other = np.einsum("neqk,e->nqk", values, weights[1])
            blend += g[:, None, None] * (other - blend)
        bias = coefficients[size:]
        if len(bias):
            calibration = bias[0] + bias[1] * spread
            if len(bias) == 3:
                calibration += bias[2] * g
            blend += calibration[:, None, None]
        output[:, columns] = np.maximum(0., blend)
    return output
