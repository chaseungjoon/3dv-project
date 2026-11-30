"""Develop stable and unstable impulse cases, then freeze conditions for paired evaluation."""
from itertools import product
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "terminal_handoff_replay"))
from replay_config import DONOR_NAME, FULL_HORIZON, MATCH_LIMITS, atomic_json, atomic_npz, checksum, match_mask, position_drift
from protocol import LAST_IMPULSE_FRAME, READY_STEPS, START_MAX, START_MIN


ARMS = ("fix6", "sham", "wait", "early")
FRAMES = (82, 92, 102)
SPEEDS = (4.0, 8.0, 12.0, 16.0, 24.0)
PUSH_STEPS = 8
DIRECTIONS = (0, 90, 180, 270)
LATE_STEPS = 12
RECOVERY_WINDOW = 60
REACH_WRIST = 0.38
REACH_HEIGHT = 0.06
ROOT_MIN = 0.55
MIN_CASES = 30
MIN_STABILITY_RETURNS = 5
MIN_EFFECT = 0.10
FLOOR = 0.15


def jobs(smoke):
    dev = (65101,) if smoke else tuple(range(65001, 65007))
    heldout = (66101,) if smoke else tuple(range(66001, 66009))
    calibration_size = len(calibration_grid()) * len(DIRECTIONS)
    return [dict(name=f"dev_{seed}_fix6", split="dev", cell="stress", seed=seed, groups=calibration_size, arm="fix6")
            for seed in dev] + [
        dict(name=f"test_{seed}_{arm}", split="test", cell="stress", seed=seed, groups=32, arm=arm)
        for seed in heldout for arm in ARMS
    ]


def reference_name(job):
    return f"{job['split']}_{job['seed']}_fix6"


def calibration_grid():
    return [(f, d) for f, d in product(FRAMES, SPEEDS)]


def assign_doses(job, recipes):
    rng = np.random.default_rng(job["seed"])
    combinations = [(f, speed, direction) for (f, speed), direction in product(recipes, DIRECTIONS)]
    chosen = np.asarray(combinations)[np.arange(job["groups"]) % len(combinations)]
    chosen = rng.permutation(chosen, axis=0)
    # Vary the heading slightly in each source episode.
    heading = chosen[:, 2] + rng.uniform(-10.0, 10.0, size=job["groups"])
    return chosen[:, 0].astype(np.int64), chosen[:, 1], np.deg2rad(heading)


def reachable(wrist_d, book_z, root_z, alive, desk_top):
    return (wrist_d <= REACH_WRIST) & (book_z >= desk_top + REACH_HEIGHT) & (root_z >= ROOT_MIN) & alive


def advance(frame, step, pulse_steps, wait_steps, early_signals, stable_count, unstable_count, desired):
    """Choose events from source observations. Step values refer to the next control action."""
    inside = START_MIN <= frame <= START_MAX
    shot = ((pulse_steps < 0) & (frame >= desired) & (stable_count >= READY_STEPS)
            & inside & (frame + PUSH_STEPS - 1 <= LAST_IMPULSE_FRAME))
    after_pulse = (pulse_steps >= 0) & (step >= pulse_steps + PUSH_STEPS - 1)
    wait = inside & after_pulse & (wait_steps < 0) & (stable_count >= READY_STEPS)
    early = inside & after_pulse & (wait_steps < 0) & (early_signals < 0) & (unstable_count >= READY_STEPS)
    return shot, wait, early


def late_case(early_step, stable_step):
    return early_step is not None and (stable_step is None or stable_step - early_step > LATE_STEPS)


def select_recipes(rows):
    grouped = {
        (frame, speed): dict(frame=frame, delta_v=speed, starts=0, applied=0, late=0, hard=0)
        for frame, speed in calibration_grid()
    }
    for row in rows:
        cell = grouped[row["requested_pulse_frame"], row["delta_v"]]
        cell["starts"] += 1
        cell["applied"] += row["impulse_step"] is not None
        cell["late"] += row["late_reachable"]
        cell["hard"] += row["hard_before_signal"]
    ranked = [cell for cell in grouped.values() if cell["applied"]]
    ranked.sort(key=lambda c: (-c["late"] / c["starts"], c["hard"] / c["applied"], -c["applied"],
                               c["delta_v"], c["frame"]))
    chosen = [[c["frame"], c["delta_v"]] for c in ranked[:3]]
    if not chosen:
        # Preserve an inspectable holdout even if every development slot missed the impulse gate.
        chosen = [[FRAMES[0], speed] for speed in SPEEDS[:3]]
    # Report achieved development support separately from the untouched evaluation split.
    return dict(recipes=chosen, calibration=list(grouped.values()), dev_late=sum(c["late"] for c in ranked))
