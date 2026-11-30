"""Same-slot replay protocol shared by the evaluator and offline report."""
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "terminal_handoff"))
from protocol import ARMS, CELLS, DONOR_NAME, FULL_HORIZON, atomic_json, atomic_npz, checksum


# Physical tolerances come from the recoverability pilot. Phase should be identical.
MATCH_LIMITS = dict(book_m=0.025, root_m=0.025, book_speed_m_s=0.30, book_rotation_rad=np.deg2rad(12).item(),
                    dof_rms_rad=0.04, history_rms=0.06, phase_error=1e-5)


def jobs(smoke):
    seeds = (63101,) if smoke else tuple(range(63001, 63007))
    return [dict(name=f"{cell}_{seed}_{arm}", cell=cell, seed=seed, groups=32, arm=arm)
            for cell in CELLS for seed in seeds for arm in ARMS]


def stem(job):
    return f"{job['cell']}_{job['seed']}"


def checkpoint_path(out, job):
    return out / (job["name"] + ".json")


def position_drift(reference, replay):
    result = {
        "book_m": np.linalg.norm(replay["book"][:, :3] - reference["book"][:, :3], axis=-1),
        "root_m": np.linalg.norm(replay["root"][:, :3] - reference["root"][:, :3], axis=-1),
        "book_speed_m_s": np.linalg.norm(replay["book"][:, 7:10] - reference["book"][:, 7:10], axis=-1),
        "dof_rms_rad": np.sqrt(np.mean((replay["dof"] - reference["dof"]) ** 2, axis=-1)),
        "history_rms": np.sqrt(np.mean((replay["history"] - reference["history"]) ** 2, axis=(-2, -1))),
        "phase_error": np.max(np.abs(replay["phase"] - reference["phase"]), axis=-1),
    }
    ref_quat = reference["book"][:, 3:7]
    new_quat = replay["book"][:, 3:7]
    denom = np.linalg.norm(ref_quat, axis=-1) * np.linalg.norm(new_quat, axis=-1)
    dot = np.abs((ref_quat * new_quat).sum(-1)) / np.maximum(denom, 1e-10)
    result["book_rotation_rad"] = 2 * np.arccos(dot.clip(0, 1))
    return result


def match_mask(drift, alive, usable):
    result = alive & usable
    for name, limit in MATCH_LIMITS.items():
        result &= np.isfinite(drift[name]) & (drift[name] <= limit)
    return result
