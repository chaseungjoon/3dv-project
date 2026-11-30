"""Fixed protocol for switching from Fix6 to the terminal policy."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "terminal_ab"))
from core import START_MIN, START_MAX, FULL_HORIZON, HOLD_STEPS, atomic_json, atomic_npz, checksum

ARMS = ("fix6", "sham", "handoff")
CELLS = ("clean", "impulse")
START_FRAME = 2
READY_STEPS = 3
POSITION_LIMIT = 0.18
WRIST_LIMIT = 0.27
LIFT_ABOVE_DESK = 0.15
UPRIGHT_HEIGHT = 0.55
LAST_IMPULSE_FRAME = START_MAX - READY_STEPS - 4
EARLY_WINDOW = 20
DELTA_V = (0.35, 0.70)
DONOR_NAME = "terminal_ab_20261130_031138_560836"


def jobs(smoke):
    seeds = (61001,) if smoke else tuple(range(62001, 62007))
    return [dict(name=f"{cell}_{seed}", cell=cell, seed=seed, groups=32)
            for cell in CELLS for seed in seeds]


def stable_hold(book_error, wrist_distance, book_height, root_height, alive, desk_top):
    return ((book_error <= POSITION_LIMIT) & (wrist_distance <= WRIST_LIMIT)
            & (book_height >= desk_top + LIFT_ABOVE_DESK) & (root_height >= UPRIGHT_HEIGHT) & alive)


def handoff_events(frame, streak, previous_switch, impulse_step, impulse_condition):
    """Use the original episode until the first eligible handoff after any scheduled impulse."""
    ready = (streak >= READY_STEPS) & (previous_switch < 0)
    if not START_MIN <= frame <= START_MAX:
        return ready & False, ready & False
    if not impulse_condition:
        return ready, ready & False
    inject = ready & (impulse_step < 0) & (frame <= LAST_IMPULSE_FRAME)
    return ready & (impulse_step >= 0), inject
