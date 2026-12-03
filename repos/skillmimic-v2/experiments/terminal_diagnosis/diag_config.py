"""Freeze the step-1 terminal diagnosis: re-score saved D0 traces and re-run them to record missing states."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery_retrain"))
import retrain_config as R  # noqa: E402  (also puts recovery_switching and terminal_ab on the path)
from retrain_config import REPO, atomic_json, checksum  # noqa: E402,F401

RUNS = REPO / "experiments/runs"
SOURCE = R.DEFAULT_OUT / "main"
DEFAULT_OUT = RUNS / "fix6_terminal_diagnosis/v1"
# Policies that receive the D0 handoff. F never switches and is scored from its saved traces only.
STATE_POLICIES = ("B0",) + tuple(f"{arm}_s{seed}" for seed in R.TRAIN_SEEDS for arm in R.ARMS)
SMOKE_JOBS = (("control_s51001", 75001), ("B0", 75001))
FROZEN = ("diag_config.py", "diag_sim.py")
# Extra signals the saved traces lack: full book state (pos, quat, lin vel, ang vel) and root state.
STATE_FIELDS = ("book_state", "root_state")


def source_receipt(policy, seed):
    return SOURCE / f"d0_{policy}_{seed}.json"


def build_plan(smoke):
    source = json.loads((SOURCE / "manifest.json").read_text())
    if source["profile"] != "main":
        raise ValueError("Use the completed main retraining run as the source.")
    pairs = list(SMOKE_JOBS) if smoke else [(p, s) for p in STATE_POLICIES for s in source["protocol"]["eval_seeds"]]
    jobs = []
    for policy, seed in pairs:
        receipt = json.loads(source_receipt(policy, seed).read_text())
        jobs.append(dict(name=f"state_{policy}_{seed}", kind="state", policy=policy, seed=seed,
                         groups=receipt["job"]["groups"], source=receipt["job"]["name"],
                         source_trace_sha256=receipt["trace_sha256"]))
    files = [HERE / name for name in FROZEN]
    return dict(
        profile="smoke" if smoke else "main",
        question="Is the final-success spread across training seeds caused before or after the book first "
                 "reaches the goal position?",
        source=str(SOURCE.relative_to(REPO)), source_manifest_sha256=checksum(SOURCE / "manifest.json"),
        inputs={str(path.relative_to(REPO)): checksum(path) for path in files},
        state_fields=list(STATE_FIELDS), jobs=jobs,
        rules=dict(
            sources="the funnel, streak and break analysis uses the saved retraining traces; the closed loop is not "
                    "bitwise reproducible, so a repeat of every D0 job (same code, seed and checkpoint) is an "
                    "independent replicate that also records book velocity and root state",
            funnel="start -> real pick-up -> D0 handoff -> held 10 steps after handoff -> position (0.10 m) -> "
                   "position and direction (30 deg) together -> 10 consecutive steps",
            first_break="the first condition that fails right after the longest goal streak: position, direction, "
                        "grip, ended (fall or floor) or budget",
            threshold_sensitivity="direction thresholds 20-40 deg are a secondary analysis; 30 deg stays primary",
        ))


def freeze(out, plan):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.json"
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved != plan:
            changed = sorted(key for key in plan.keys() | saved.keys() if saved.get(key) != plan.get(key))
            raise ValueError(f"Frozen inputs changed ({', '.join(changed)}). Restore them or use a new --out.")
    elif any(out.iterdir()):
        raise ValueError("Use an empty output directory.")
    else:
        atomic_json(path, plan)


def receipt_path(out, job):
    return out / f"{job['name']}.json"
