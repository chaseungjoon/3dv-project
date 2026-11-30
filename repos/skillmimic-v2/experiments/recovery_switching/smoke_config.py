"""Freeze the original moderate perturbations and the stage-0 checks."""
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recovery_transfer"))
from transfer_config import DEFAULT_SOURCE, REPO, atomic_json, build_plan as build_transfer_plan, checksum
from timing_protocol import DIRECTIONS, FLOOR, FULL_HORIZON, PUSH_STEPS, REACH_HEIGHT, REACH_WRIST, ROOT_MIN
from protocol import (HOLD_STEPS, LAST_IMPULSE_FRAME, LIFT_ABOVE_DESK, POSITION_LIMIT, READY_STEPS,
                      START_FRAME, START_MAX, START_MIN, UPRIGHT_HEIGHT, WRIST_LIMIT)


DEFAULT_OUT = REPO / "experiments/runs/fix6_recovery_switching/stage0_v1"
SEED = 72201
ARMS = ("fix6", "repeat", "sham", "wait", "early")
ACTION_SEED_OFFSET = 1_000_000  # ReplayRun seeds the per-device Gaussian generator this way.
EXTRA_MATCH_LIMITS = {
    "root_speed_m_s": 0.30,
    "root_rotation_rad": 0.20943951023931956,
    "root_angular_speed_rad_s": 1.0,
    "book_angular_speed_rad_s": 1.0,
    "dof_speed_rms_rad_s": 0.50,
    "progress_error_steps": 0,
    "start_frame_error": 0,
    "motion_id_error": 0,
}
OUTCOME_FIELDS = ("terminal_success", "hit_floor", "fell", "lift")
EVENT_FIELDS = ("impulse_step", "first_unstable_step", "wait_step")


def build_plan(source):
    # This also verifies the completed moderate run, original code inputs and both policy hashes.
    plan = build_transfer_plan(source, smoke=True)
    design = plan.pop("transfer_design")
    recipes = [recipe for recipe in design["recipes"] if recipe[0] == design["anchor_frame"]]
    groups = len(DIRECTIONS) * len(recipes) * 4
    if not 32 <= groups <= 64:
        raise ValueError(f"Expected 32–64 starts for stage 0, found {groups}.")
    plan.update(profile="stage0", jobs=[dict(name=arm, arm=arm, seed=SEED, groups=groups,
                                             split="smoke", cell="moderate") for arm in ARMS])
    plan["protocol"] = dict(
        source_run=design["source_run"], source_design_sha256=design["source_design_sha256"],
        start_frame=START_FRAME, horizon=FULL_HORIZON, evaluation_seed=SEED,
        action_seed=SEED + ACTION_SEED_OFFSET, sampling="normalized actor mean + Gaussian policy noise",
        recipes=recipes, directions_deg=list(DIRECTIONS), heading_jitter_deg=10, pulse_steps=PUSH_STEPS,
        last_impulse_frame=LAST_IMPULSE_FRAME, signal_window_frames=[START_MIN, START_MAX],
        ready_steps=READY_STEPS, stable_hold=dict(path_m=POSITION_LIMIT, wrist_m=WRIST_LIMIT,
                                                above_desk_m=LIFT_ABOVE_DESK, root_height_m=UPRIGHT_HEIGHT),
        reachable=dict(wrist_m=REACH_WRIST, above_desk_m=REACH_HEIGHT, root_height_m=ROOT_MIN),
        success=dict(position_m=0.10, rotation_deg=30, hold_steps=HOLD_STEPS, wrist_m=0.30,
                     above_desk_m=0.05, rotation="goal or existing book symmetry"),
        floor_book_height_m=FLOOR, extra_match_limits=EXTRA_MATCH_LIMITS,
        same_input_action_atol=1e-6, max_success_difference=0.05,
    )
    plan["inputs"].update({str(path.relative_to(REPO)): checksum(path) for path in HERE.glob("smoke_*.py")})
    return plan
