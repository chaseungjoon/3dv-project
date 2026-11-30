"""Review the completed PPO pilot and freeze its held-out replay inputs."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE.parent / "recovery_ppo"))
from pilot_config import (BASELINES, DONOR_NAME, MAX_HARM, MIN_GAIN, MIN_LATE, MIN_MATCH, SOURCE_EPOCH,
                          atomic_json, atomic_npz, baseline_receipt, checked_path, checksum, make_plan, read_json)
from pilot import load_completed


DEFAULT_PILOT = REPO / "experiments/runs/fix6_recovery_ppo" / DONOR_NAME / "v1/main"
DELAYS = {"b0": 0, "ppo5": 5, "ppo10": 10}


def build_plan(pilot, smoke):
    recorded = read_json(pilot / "manifest.json")
    if recorded["profile"] != "main":
        raise ValueError("Select a completed main recovery PPO run.")
    expected = make_plan(Path(recorded["timing_run"]), False, recorded["extra_epochs"], recorded["train_envs"])
    if expected != recorded:
        raise ValueError("The completed PPO run does not match the current frozen replay inputs.")
    completed = load_completed(pilot, recorded)
    if len(completed) != len(recorded["jobs"]):
        raise ValueError("The recovery PPO run is incomplete.")
    trained = completed["train_recovery"]
    if trained["epoch"] != SOURCE_EPOCH + recorded["extra_epochs"]:
        raise ValueError("The recovery checkpoint did not reach its planned epoch.")
    checkpoint = checked_path(pilot / trained["file"], trained["sha256"])
    holdout = [job for job in recorded["jobs"] if job["kind"] == "evaluate" and job["arm"] == "control"]
    if smoke:
        holdout = holdout[:1]
    jobs = [dict(name=f"test_{job['seed']}_{arm}", seed=job["seed"], groups=job["groups"],
                 cell=job["cell"], split=job["split"], arm=arm, delay=delay)
            for job in holdout for arm, delay in DELAYS.items()]
    inputs = dict(recorded["inputs"])
    inputs.update({str(path.relative_to(REPO)): checksum(path) for path in HERE.glob("short_*.py")})
    return dict(profile="smoke" if smoke else "main", jobs=jobs, inputs=inputs, pilot_run=str(pilot),
                timing_run=recorded["timing_run"], recipes=recorded["recipes"], geometry=recorded["geometry"],
                train_seed=recorded["train_seed"], receipts=recorded["receipts"],
                checkpoints=dict(recorded["checkpoints"], recovery=str(checkpoint)),
                checkpoint_sha256=dict(recorded["checkpoint_sha256"], recovery=trained["sha256"]),
                recovery_epoch=trained["epoch"])
