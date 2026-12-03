"""Run the unchanged terminal A/B worker with late bank frames allowed and, for arm C, one reward change.

Usage (called by ts_run.py): ts_train.py --out <train/policy folder> --job train_terminal|eval_terminal_post
"""
import argparse
import json
import math
from pathlib import Path
import sys

import ts_config as C
import core


def terminal_bonus_no_slow(book, wrist_distance, root_height, phase, streak, endpoint, rotations, min_height,
                           weight):
    """core.terminal_bonus with one change: the 10-step streak counts held, close steps at any book speed."""
    import torch

    distance = (book[:, :3] - endpoint).norm(dim=-1)
    dot = (book[:, 3:7] @ rotations.T).abs().amax(dim=-1).clamp(0, 1)
    held = ((wrist_distance <= 0.30) & (book[:, 2] >= min_height) & (root_height >= 0.50))
    active = held & (phase >= core.REWARD_START)
    close = (distance <= 0.10) & (dot >= math.cos(math.radians(30) / 2))
    settled = active & close
    streak = torch.where(settled, (streak + 1).clamp(max=core.HOLD_STEPS), 0)
    proximity = (-distance.square() / 0.30**2).exp()
    angle = (2 * dot.acos()).abs()
    alignment = (-angle.square() / math.radians(55)**2).exp()
    reward = 0.55 * proximity + 0.20 * proximity * alignment + 0.25 * (streak / core.HOLD_STEPS)
    return torch.where(active, reward * weight, torch.zeros_like(reward)), streak


REWARDS = {"b": core.terminal_bonus, "no_slow": terminal_bonus_no_slow}


def announced(name):
    """Log once from inside the training process that the chosen reward is the one task.py calls."""
    function, seen = REWARDS[name], []

    def bonus(*args, **kwargs):
        if not seen:
            seen.append(True)
            print(f"[terminal-start] terminal reward in use: {name} ({function.__name__})", flush=True)
        return function(*args, **kwargs)

    return bonus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args, _ = parser.parse_known_args()
    manifest = json.loads((args.out / "manifest.json").read_text())
    if manifest["late_max"] != C.LATE_MAX:
        raise ValueError("The training folder was written for a different frame limit.")
    # task.py imports these names from core when the worker installs the task, after this point.
    core.START_MAX = C.LATE_MAX
    core.terminal_bonus = announced(manifest["reward"])
    sys.argv = [str(C.HERE.parent / "terminal_ab/worker.py")] + sys.argv[1:]
    import worker
    worker.main()


if __name__ == "__main__":
    main()
