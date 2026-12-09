"""Serve a frozen peak forecast from the observed prefix of one Guest."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sota_mechanisms"))
from demand_nowait import mix_forecasts, renewal_forecasts
from demand_v162 import (DEVELOPMENT, RETAINED, SEEDS, dense_forecasts, fingerprint, history,
                         inputs, memory_state, phase_clock)
from forecast_capacity import chronos_predict, local_innovation, peak_max, prepare_prior
from score_nowait import CALIBRATED
from score_profile import (CHRONOS_REVISION, FORECAST_CONTEXT, HORIZONS, STEP, Trace,
                           collect, forecast_data, sample_grid, windows)

MIB = 1 << 20
PROFILE_VERSIONS = ("v1.6.3", "v1.8.1")


class Tail:
    """Read complete records only, including across concurrent appends."""
    def __init__(self, path):
        self.path = path
        self.file = None

    def read(self):
        if self.file is None:
            try:
                self.file = self.path.open("rb")
            except FileNotFoundError:
                return
        while True:
            offset = self.file.tell()
            row = self.file.readline()
            if not row.endswith(b"\n"):
                self.file.seek(offset)
                return
            yield row


class Observations:
    def __init__(self):
        self.clock = None
        self.requests = {}
        self.times = []
        self.values = []
        self.cpu = 0

    def event(self, row):
        if not row.startswith(b"PT_PROFILE "):
            return
        _, action, *fields = row.split()
        if action == b"clock":
            if self.clock is not None:
                raise ValueError("replay clock was reset inside a run")
            self.clock = float(fields[0])
            return
        request, when = int(fields[0]), float(fields[1])
        if action == b"start":
            self.requests[request] = (when, np.inf)
        elif action == b"end":
            self.requests[request] = (self.requests[request][0], when)

    def sample(self, row):
        data = json.loads(row)
        stamp = data["time_s"]
        cpu = next(int(line.split()[1]) for line in data["cpu_stat"].splitlines()
                   if line.startswith("usage_usec "))
        rate = max(0., (cpu - self.cpu) / (1e6 * (stamp - self.times[-1]))) if self.times else 0.
        self.times.append(stamp)
        self.cpu = cpu
        sizes = {}
        for line in data["memory_numa_stat"].splitlines():
            category, *nodes = line.split()
            if category in ("anon", "file"):
                sizes[category] = sum(int(n.split("=")[1]) for n in nodes) / MIB
        self.values.append([data["memory_current"] / MIB, sizes["anon"], sizes["file"],
                            len(data["pids"]), rate])

    def latest(self, previous):
        if self.clock is None or not self.requests or not self.times:
            return None
        second = int(self.times[-1] - self.clock)
        if second <= previous or second * 4 < FORECAST_CONTEXT - 1:
            return None
        end = self.clock + second
        requests = np.asarray([(start, finish if finish <= end else np.inf)
                               for start, finish in self.requests.values() if start <= end])
        if not len(requests):
            return None
        ticks = self.clock + np.arange(second * 4 + 1) * STEP
        values, valid = sample_grid(np.asarray(self.times), np.asarray(self.values), ticks)
        trace = Trace(ticks, values, valid, np.zeros(len(ticks), dtype=bool), requests)
        if not valid[-FORECAST_CONTEXT:].all():
            return None
        _, context = windows(trace, FORECAST_CONTEXT)
        return second, trace, (context[-1:], np.zeros((1, 4)), np.zeros(1, dtype=bool), ticks[-1:])


class FrozenProfile:
    def __init__(self, freeze, prior, version="v1.8.1"):
        if version not in PROFILE_VERSIONS:
            raise ValueError(f"unsupported peak forecast: {version}")
        training = inputs(prior, SEEDS, DEVELOPMENT)
        frozen = json.loads(freeze.read_text())
        self.version = version
        self.selected = frozen["selected"]
        if version == "v1.6.3":
            if frozen["version"] != "1.6.3" or not frozen["development_only"]:
                raise ValueError("expected the development-only v1.6.3 freeze")
            prior_hashes = frozen["development_sha256"]["prior"]
            self.settings = {self.selected: frozen["calibrations"][self.selected]}
        else:
            if frozen["version"] != version:
                raise ValueError(f"expected the {version} freeze")
            prior_hashes = frozen["legacy_sha256"]
            self.settings = frozen["models"][self.selected]
        if prior_hashes != fingerprint(training):
            raise ValueError(f"training inputs differ from the {version} freeze")
        self.training = [forecast_data(collect(path)) for path in training.values()]
        self.states = np.concatenate([memory_state(x) for x, *_ in self.training])
        self.reference = np.concatenate([y - x[:, 0, -1, None] for x, y, _, _ in self.training])
        self.innovations = prepare_prior(self.training)
        if version == "v1.6.3":
            return

        import torch
        from chronos import Chronos2Pipeline

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.model = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision=CHRONOS_REVISION,
                                                      device_map="cpu", local_files_only=True)
        chronos_predict(self.model, self.training[0][0][:1])

    def predict(self, trace, item):
        # Innovation uses the same once-per-second samples as offline scoring.
        # The dense and completed-tool experts use the 250 ms mature history.
        x, _, _, origins = item
        outcomes = (forecast_data(trace) if len(trace.ticks) >= FORECAST_CONTEXT + max(HORIZONS)
                    else (x[:0], np.empty((0, 4)), np.empty(0, dtype=bool), origins[:0]))
        retained = local_innovation(x, outcomes, self.innovations, origins_s=origins)
        clock = phase_clock(trace.requests, origins)
        matured = history(trace)
        if self.version == "v1.6.3":
            predictions = dense_forecasts(item, clock, matured, self.reference, self.states,
                                          retained, self.settings)
            return predictions[self.selected][0, [1, 3], 1]
        basis = {RETAINED: retained, "Peak-Max": peak_max(x),
                 "Chronos-2": chronos_predict(self.model, x)}
        basis.update(dense_forecasts(item, clock, matured, self.reference, self.states, retained, CALIBRATED))
        basis.update(renewal_forecasts(trace, item, self.states, self.reference, matured))
        return mix_forecasts(x, clock, basis, self.settings)[0, [1, 3], 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    profile = FrozenProfile(args.freeze, args.prior)
    out = args.result
    samples = Tail(out / "measurement/samples.jsonl")
    events = Tail(out / "measurement/workload.log")
    seen = Observations()
    previous = -1
    (out / "predictor-ready").touch()
    with (out / "predictions.jsonl").open("w", buffering=1) as ledger:
        while True:
            for row in events.read():
                seen.event(row)
            for row in samples.read():
                seen.sample(row)
            state = seen.latest(previous)
            if state is not None:
                previous, trace, item = state
                start = time.monotonic()
                cpu = time.process_time_ns()
                peak1, peak5 = profile.predict(trace, item)
                result = dict(version="v1.8.1", sandbox="agent", origin_s=float(trace.ticks[-1]),
                              charge_mib=float(item[0][0, 0, -1]), peak_1s_p90_mib=float(peak1),
                              peak_5s_p90_mib=float(peak5), inference_s=time.monotonic() - start,
                              cpu_ns=time.process_time_ns() - cpu)
                data = json.dumps(result, allow_nan=False) + "\n"
                temp = out / ".profile.tmp"
                temp.write_text(data)
                temp.replace(out / "agent.json")
                ledger.write(data)
            time.sleep(.05)


if __name__ == "__main__":
    main()
