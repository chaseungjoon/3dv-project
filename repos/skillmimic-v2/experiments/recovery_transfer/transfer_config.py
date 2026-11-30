"""Freeze the original moderate-force band and a factorial set of new timings and headings."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE.parent / "recovery_moderate"))
from moderate_config import ARMS, DONOR_NAME, atomic_json, build_plan as build_moderate_plan, checksum
from timing_protocol import DIRECTIONS, FRAMES
from timing_runner import read_completed


DEFAULT_SOURCE = REPO / "experiments/runs/fix6_recovery_moderate" / DONOR_NAME / "v1/main"
NOVEL_FRAMES = (87, 97)
HEADING_SHIFT = 45
MIN_SIGNAL_SEEDS = 8


def build_plan(source, smoke):
    previous = json.loads((source / "manifest.json").read_text())
    if previous["profile"] != "main" or "transfer_design" in previous:
        raise ValueError("Select the original full moderate-perturbation experiment.")
    completed = read_completed(source, previous)
    if len(completed) != len(previous["jobs"]):
        raise ValueError("The source moderate-perturbation experiment is incomplete.")
    original_file = source / "design.json"
    original = json.loads(original_file.read_text())
    if not original["selected"]["supported"]:
        raise ValueError("The source run did not establish an intermediate perturbation band.")
    recipes = original["recipes"]
    frames = {frame for frame, _ in recipes}
    doses = sorted({dose for _, dose in recipes})
    if len(frames) != 1 or len(recipes) != 3 or len(doses) != 3 or set(NOVEL_FRAMES).intersection(FRAMES):
        raise ValueError("Expected three source doses at a single frame and distinct new requested timings.")
    anchor_frame = frames.pop()
    if not NOVEL_FRAMES[0] < anchor_frame < NOVEL_FRAMES[-1]:
        raise ValueError("The source frame must lie between the two new requested frames.")

    plan = build_moderate_plan(Path(previous["training_run"]), smoke)
    for key in ("checkpoint_sha256", "geometry", "matching_limits"):
        if plan[key] != previous[key]:
            raise ValueError(f"The new evaluation differs from the original run's {key}.")
    if plan["inputs"] != previous["inputs"]:
        raise ValueError("Simulator or shared evaluation files differ from the original run.")
    seeds = (72101,) if smoke else range(72001, 72017)
    if set(seeds).intersection({job["seed"] for job in previous["jobs"]} | {previous["train_seed"]}):
        raise ValueError("Transfer evaluation seeds must be new.")
    recipes = list(product(sorted((anchor_frame, *NOVEL_FRAMES)), doses))
    headings = list(DIRECTIONS) + [direction + HEADING_SHIFT for direction in DIRECTIONS]
    design = dict(recipes=[list(cell) for cell in recipes], anchor_frame=anchor_frame,
                  new_frames=list(NOVEL_FRAMES), headings=headings, heading_shift=HEADING_SHIFT,
                  source_run=str(source), source_design_sha256=checksum(original_file))
    plan["transfer_design"] = design
    plan["jobs"] = [dict(name=f"test_{seed}_{arm}", split="test", cell="transfer", seed=seed,
                         groups=len(recipes)*len(headings), arm=arm) for seed in seeds for arm in ARMS]
    plan["inputs"].update({str(path.relative_to(REPO)): checksum(path) for path in HERE.glob("transfer_*.py")})
    return plan


def shift_headings(frames, doses, angles, shift):
    """Shift one of the two randomized copies of each original cell to a diagonal heading."""
    step = 2 * shift
    cardinal = np.rint(np.rad2deg(angles) / step).astype(int)
    repeated = Counter()
    offsets = np.zeros_like(angles)
    for slot, key in enumerate(zip(frames, doses, cardinal)):
        if repeated[key] == 0:
            offsets[slot] = np.deg2rad(shift)
        repeated[key] += 1
    if set(repeated.values()) != {2}:
        raise ValueError("Each requested frame, dose and original direction must be assigned exactly twice.")
    return offsets
