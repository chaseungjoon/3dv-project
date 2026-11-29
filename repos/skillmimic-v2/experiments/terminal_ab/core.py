"""Shared low-level settings and snapshot validation for the terminal A/B."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TASK_NAME = "SkillMimicParahomeTerminalAB"
SOURCE_EPOCH = 3000
PPO_HORIZON = 32
TRAIN_HORIZON = 112
FULL_HORIZON = 300
START_MIN = 82
START_MAX = 117
REWARD_START = 105
MAIN_ADDITION = 0.60
HOLD_STEPS = 10
ARMS = ("fix6", "control", "terminal")
SNAPSHOT_KEYS = ("frame", "seed", "env_id", "root", "book", "dof_pos", "dof_vel", "obs", "history")


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def atomic_npz(path, data):
    path = Path(path)
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bank(path):
    with np.load(path, allow_pickle=False) as f:
        result = {key: f[key] for key in SNAPSHOT_KEYS}
    n = len(result["frame"])
    expected = {"frame": (), "seed": (), "env_id": (), "root": (13,), "book": (13,),
                "dof_pos": (180,), "dof_vel": (180,), "obs": (1031,), "history": (60, 394)}
    for key, tail in expected.items():
        if result[key].shape != (n, *tail) or not np.isfinite(result[key]).all():
            raise ValueError(f"Invalid {key} in snapshot bank {path}: {result[key].shape}")
    if not n or not np.issubdtype(result["frame"].dtype, np.integer):
        raise ValueError(f"Empty or nonintegral snapshot bank {path}.")
    if not np.all((result["frame"] >= START_MIN) & (result["frame"] <= START_MAX)):
        raise ValueError(f"Invalid snapshot phase in {path}.")
    if len(set(zip(result["seed"], result["env_id"]))) != n:
        raise ValueError(f"Repeated source episodes in snapshot bank {path}.")
    return result


def snapshot_schedule(env_ids, counts, order):
    """Give each slot one deterministic traversal of the frozen bank per cycle."""
    return order[(env_ids + counts) % len(order)]


def extend_reference(clip, starts, steps, joint_size):
    """Keep the final pose after the recorded clip and clear its velocity targets."""
    last_frame = len(clip) - 1
    absolute = starts[:, None] + steps
    reference = clip[absolute.clamp(max=last_frame)]
    tail = (absolute > last_frame)[..., None]
    reference[..., 6 + joint_size:6 + 2 * joint_size].masked_fill_(tail, 0)
    reference[..., 13 + 2 * joint_size:16 + 2 * joint_size].masked_fill_(tail, 0)
    return reference


def terminal_bonus(book, wrist_distance, root_height, phase, streak, endpoint, rotations, min_height, weight):
    """Return shaped reward and settled streak using post-physics tensors."""
    import math
    import torch

    distance = (book[:, :3] - endpoint).norm(dim=-1)
    dot = (book[:, 3:7] @ rotations.T).abs().amax(dim=-1).clamp(0, 1)
    held = ((wrist_distance <= 0.30) & (book[:, 2] >= min_height) & (root_height >= 0.50))
    active = held & (phase >= REWARD_START)
    close = (distance <= 0.10) & (dot >= math.cos(math.radians(30) / 2))
    slow = ((book[:, 7:10].norm(dim=-1) <= 0.20) & (book[:, 10:13].norm(dim=-1) <= 1.2))
    settled = active & close & slow
    streak = torch.where(settled, (streak + 1).clamp(max=HOLD_STEPS), 0)
    proximity = (-distance.square() / 0.30**2).exp()
    angle = (2 * dot.acos()).abs()
    alignment = (-angle.square() / math.radians(55)**2).exp()
    reward = 0.55 * proximity + 0.20 * proximity * alignment + 0.25 * (streak / HOLD_STEPS)
    return torch.where(active, reward * weight, torch.zeros_like(reward)), streak
