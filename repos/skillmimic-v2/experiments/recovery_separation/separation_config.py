"""Calibrate a causal wrist–book separation alarm, then freeze a fresh replay split."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE.parent / "recovery_ppo"))
from pilot_config import (DEFAULT_TIMING, DONOR_NAME, MAX_HARM, MIN_GAIN, MIN_LATE, MIN_MATCH,
                          atomic_json, atomic_npz, checked_path, checksum, read_json)
from timing_runner import build_replication, read_completed, simulation_inputs
from protocol import START_FRAME, START_MAX


ARMS = ("fix6", "immediate", "separation")
DROP_WINDOW = 20
CALIBRATION_KEYS = ("wrist_d", "reachable", "floor", "pulse_steps", "early_signals", "wait_steps")


def earlier_switches(trace, rule):
    """Return control steps, using only the observations available before that action."""
    baseline = np.where(trace["early_signals"] >= 0, trace["early_signals"], trace["wait_steps"])
    decided = np.full_like(baseline, -1)
    wrist = trace["wrist_d"]
    width = rule["window"]
    pulse = trace["pulse_steps"]
    for observed in range(width, min(len(wrist), START_MAX - START_FRAME + 1)):
        step = observed + 1
        distance = wrist[observed]
        sample = wrist[observed-width:observed+1]
        hit = ((decided < 0) & (pulse >= 0) & (observed - width >= pulse - 1)
               & ((baseline < 0) | (step < baseline)) & trace["reachable"][observed]
               & (distance >= rule["distance_m"]) & (distance - sample[0] >= rule["gain_m"])
               & (np.diff(sample, axis=0) > 0).all(axis=0))
        decided[hit] = step
    return baseline, decided


def calibrate(traces):
    candidates = []
    for width, gain, distance in product((2, 3), (0.035, 0.055), (0.20, 0.24)):
        rule = dict(window=width, gain_m=gain, distance_m=distance)
        earlier = new = drops = 0
        leads = []
        for trace in traces:
            baseline, proposed = earlier_switches(trace, rule)
            for slot in np.flatnonzero(proposed >= 0):
                step = int(proposed[slot])
                drops += bool(trace["floor"][step:step+DROP_WINDOW, slot].any())
                if baseline[slot] >= 0:
                    earlier += 1
                    leads.append(int(baseline[slot] - step))
                else:
                    new += 1
        triggered = earlier + new
        fraction = drops / triggered if triggered else 0.0
        candidates.append(dict(rule=rule, earlier=earlier, new=new, drops=drops, triggered=triggered,
                               drop_fraction=fraction, median_advance=float(np.median(leads)) if leads else None))
    chosen = max(candidates, key=lambda item: (
        item["triggered"] >= 24 and item["drop_fraction"] >= 0.75,
        item["drops"], item["earlier"], item["drop_fraction"]))
    return dict(selected=chosen, candidates=candidates, development_episodes=sum(len(t["pulse_steps"]) for t in traces))


def build_plan(development, smoke):
    saved = read_json(development / "manifest.json")
    if saved["profile"] != "main" or "replication" not in saved:
        raise ValueError("Select a completed main recovery-timing replication.")
    replica = build_replication(Path(saved["replication"]["source_run"]), smoke=False)
    for key in ("jobs", "replication", "checkpoint_sha256", "geometry", "matching_limits"):
        if saved[key] != replica[key]:
            raise ValueError(f"The development experiment's {key} differs from its frozen inputs.")
    if simulation_inputs(saved) != simulation_inputs(replica):
        raise ValueError("Simulation inputs differ from the completed development experiment.")
    completed = read_completed(development, saved)
    if len(completed) != len(saved["jobs"]):
        raise ValueError("The development replication is incomplete.")
    sources = [stage for stage in completed.values() if stage["job"]["arm"] == "fix6"]
    traces = []
    for stage in sources:
        path = checked_path(development / stage["trace"], stage["trace_sha256"])
        with np.load(path, allow_pickle=False) as data:
            traces.append({key: data[key] for key in CALIBRATION_KEYS})
    design = calibrate(traces)
    seeds = (70101,) if smoke else range(70001, 70021)
    if set(seeds) & {stage["job"]["seed"] for stage in sources}:
        raise ValueError("Development and evaluation seeds overlap.")
    jobs = [dict(name=f"test_{seed}_{arm}", seed=seed, groups=32, split="test", cell="stress", arm=arm)
            for seed in seeds for arm in ARMS]
    inputs = dict(replica["inputs"])
    inputs.update({str(path.relative_to(REPO)): checksum(path) for path in HERE.glob("separation_*.py")})
    return dict(profile="smoke" if smoke else "main", jobs=jobs, inputs=inputs, design=design,
                development_run=str(development),
                development_traces={stage["trace"]: stage["trace_sha256"] for stage in sources},
                checkpoints=replica["checkpoints"], checkpoint_sha256=replica["checkpoint_sha256"],
                geometry=replica["geometry"], recipes=replica["replication"]["design"]["recipes"],
                train_seed=replica["train_seed"])
