"""Frozen inputs and schedule for the recovery PPO pilot."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.append(str(HERE.parent / "recovery_timing"))
from timing_protocol import DONOR_NAME, RECOVERY_WINDOW, atomic_json, atomic_npz, checksum
from timing_runner import build_replication, read_completed, simulation_inputs
from core import PPO_HORIZON, SOURCE_EPOCH


TRAIN_ARMS = ("control", "recovery")
BASELINES = ("fix6", "sham", "wait", "early")
DEFAULT_TIMING = (REPO / "experiments/runs/fix6_recovery_timing" / DONOR_NAME / "v1/replication/main")
TASK = "SkillMimicParahomeRecoveryPPO"
TRAIN_SEED = 69001
WEIGHT = 0.60
MIN_LATE = 60
MIN_MATCH = 0.90
MIN_GAIN = 0.05
MAX_HARM = 0.05


def make_plan(timing, smoke, epochs, envs):
    source = read_json(timing / "manifest.json")
    replication = source.get("replication")
    if source["profile"] != "main" or not replication:
        raise ValueError("Select a completed main recovery-timing replication run.")
    current = build_replication(Path(replication["source_run"]), smoke=False)
    for key in ("jobs", "replication", "checkpoint_sha256", "geometry", "matching_limits"):
        if source[key] != current[key]:
            raise ValueError(f"The evaluation source differs from its frozen {key}.")
    if simulation_inputs(source) != simulation_inputs(current):
        raise ValueError("Simulator inputs differ from the recorded timing replication.")
    completed = read_completed(timing, source)
    if len(completed) != len(source["jobs"]):
        raise ValueError("The timing replication is incomplete.")

    sources = [job for job in source["jobs"] if job["arm"] == "fix6"]
    if smoke:
        sources = sources[:1]
    capture_seeds = (68101,) if smoke else tuple(range(68001, 68007))
    if set(capture_seeds) & {job["seed"] for job in source["jobs"]}:
        raise ValueError("Training capture seeds overlap evaluation seeds.")
    captures = [dict(name=f"capture_{seed}", kind="capture", seed=seed, groups=96 if smoke else 128,
                     split="train", cell="stress", arm="fix6") for seed in capture_seeds]
    jobs = captures + [dict(name="train_bank", kind="bank")]
    jobs += [dict(name=f"train_{arm}", kind="train", arm=arm) for arm in TRAIN_ARMS]
    jobs += [dict(name=f"eval_{job['seed']}_{arm}", kind="evaluate", seed=job["seed"],
                  groups=job["groups"], cell=job["cell"], split=job["split"], arm=arm)
             for job in sources for arm in TRAIN_ARMS]

    receipts = {}
    for job in sources:
        for arm in BASELINES:
            name = f"test_{job['seed']}_{arm}"
            receipts[name] = checksum(timing / (name + ".json"))
    inputs = dict(current["inputs"])
    inputs.update({str(path.relative_to(REPO)): checksum(path) for path in HERE.glob("*.py")
                   if path.name != "test_cpu.py"})
    return dict(profile="smoke" if smoke else "main", inputs=inputs, jobs=jobs, timing_run=str(timing),
                receipts=receipts, geometry=source["geometry"], checkpoints=current["checkpoints"],
                checkpoint_sha256=source["checkpoint_sha256"], recipes=replication["design"]["recipes"],
                train_seed=TRAIN_SEED, train_envs=envs, extra_epochs=epochs,
                minibatch=min(16384, envs * PPO_HORIZON), reward_weight=WEIGHT,
                horizon=RECOVERY_WINDOW, minimum_bank=4 if smoke else 60)


def read_json(path):
    return json.loads(path.read_text())


def checked_path(path, digest):
    if checksum(path) != digest:
        raise ValueError(f"Frozen artifact changed in {path}.")
    return path


def baseline_receipt(manifest, seed, arm):
    name = f"test_{seed}_{arm}"
    path = Path(manifest["timing_run"]) / (name + ".json")
    return read_json(checked_path(path, manifest["receipts"][name]))


def completed_job(out, job):
    path = out / (job["name"] + ".json")
    if not path.is_file():
        return None
    data = read_json(path)
    if data["job"] != job or not (out / data["file"]).is_file():
        raise ValueError(f"Incomplete or inconsistent stage {path}.")
    return data
