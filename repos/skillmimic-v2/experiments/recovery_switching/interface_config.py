"""Freeze the switching-interface check for the existing B before any rollout."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "terminal_handoff"))
from protocol import (HOLD_STEPS, LIFT_ABOVE_DESK, POSITION_LIMIT, READY_STEPS, REPO, START_FRAME,
                      UPRIGHT_HEIGHT, WRIST_LIMIT, atomic_json, atomic_npz, checksum)
from core import FULL_HORIZON, START_MAX, START_MIN, TRAIN_HORIZON
sys.path.append(str(HERE.parent / "recovery_timing"))
from timing_protocol import FLOOR


DONOR = REPO / "experiments/runs/fix6_terminal_ab/terminal_ab_20261130_031138_560836"
CONFIRM = REPO / "experiments/runs/fix6_recovery_switching/stage2_confirm_v1/main"
DEFAULT_OUT = REPO / "experiments/runs/fix6_recovery_switching/stage4_interface_v1"
SEEDS = tuple(range(72501, 72507))
SMOKE_SEED = 72500
BANK_SEEDS = (42011, 42012, 42013, 42014)  # the original held-out evaluation seeds of B
# Fixed switch steps after frame 2. Fix6 first holds near step 56, keeps a stable hold near step 81,
# carries until about step 165 and falls between steps 164 and 208 (normal-start replay cell).
FIXED_STAGES = {"S40": 40, "S70": 70, "S95": 95, "S115": 115, "S140": 140, "S165": 165}
CAPTURE_STAGE = "capture"
STAGES = (*FIXED_STAGES, CAPTURE_STAGE)
SLOTS_PER_STAGE = 20
SMOKE_SLOTS_PER_STAGE = 2
BRANCH_ARMS = ("S", "B")
ACTION_SEED_OFFSET = 1_000_000
SHAM_ATOL = 1e-6
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 82501
# Pairing diagnostics reuse the switching runs' matching limits for the physical state at the switch.
PAIRING_FIELDS = ("book_m", "book_rotation_rad", "book_speed_m_s", "book_angular_speed_rad_s", "root_m",
                  "root_rotation_rad", "root_speed_m_s", "root_angular_speed_rad_s", "dof_rms_rad",
                  "dof_speed_rms_rad_s", "history_rms")
LOCAL_INPUTS = ("interface_config.py", "interface_sim.py", "interface_run.py", "interface_report.py")


def stage_layout(seed, per_stage):
    order = np.random.default_rng(seed).permutation(np.repeat(np.arange(len(STAGES)), per_stage))
    return [STAGES[i] for i in order]


def capture_desired(seed, slots):
    # Same per-episode draw range as the B snapshot bank (frames 82-117).
    return np.random.default_rng(seed + 7).integers(START_MIN, START_MAX + 1, slots).tolist()


def build_plan(smoke):
    confirm = json.loads((CONFIRM / "manifest.json").read_text())
    donor = json.loads((DONOR / "manifest.json").read_text())
    checkpoints = dict(fix6=confirm["checkpoints"]["fix6"], terminal=confirm["checkpoints"]["terminal"])
    for name, path in checkpoints.items():
        if checksum(path) != confirm["checkpoint_sha256"][name]:
            raise ValueError(f"The {name} checkpoint changed since the confirmation run.")
    if checkpoints["fix6"] != donor["checkpoint"]:
        raise ValueError("The B training run started from a different Fix6 checkpoint.")
    capture = json.loads((DONOR / "capture_test.json").read_text())
    bank = DONOR / "capture_test.npz"
    if checksum(bank) != capture["sha256"]:
        raise ValueError("The held-out post-grasp bank changed.")
    donor_eval = {arm: DONOR / f"eval_{arm}_post.json" for arm in ("fix6", "terminal")}
    per_stage = SMOKE_SLOTS_PER_STAGE if smoke else SLOTS_PER_STAGE
    seeds = (SMOKE_SEED,) if smoke else SEEDS
    bank_seeds = BANK_SEEDS[:1] if smoke else BANK_SEEDS
    slots = per_stage * len(STAGES)
    jobs = [dict(name=f"bank_{path}_{arm}", kind="bank", path=path, arm=arm, seeds=list(bank_seeds))
            for path in ("rollout", "policy") for arm in ("fix6", "B")]
    for seed in seeds:
        jobs.append(dict(name=f"seed_{seed}_F", kind="source", arm="F", seed=seed, groups=slots))
        jobs.extend(dict(name=f"seed_{seed}_{arm}", kind="branch", arm=arm, seed=seed, groups=slots)
                    for arm in BRANCH_ARMS)
    layouts = {str(seed): stage_layout(seed, per_stage) for seed in seeds}
    desired = {str(seed): capture_desired(seed, slots) for seed in seeds}
    protocol = dict(
        profile="smoke" if smoke else "main",
        purpose="interface check of the existing B before the T_loss pilot; development seeds only",
        post_grasp=dict(bank=str(bank.relative_to(REPO)), states=len(json.loads(donor_eval["terminal"].read_text())["rows"])
                        // len(BANK_SEEDS), seeds=list(bank_seeds), steps=TRAIN_HORIZON,
                        paths=dict(rollout="original evaluator: player loaded with the arm, player.get_action",
                                   policy="switching runtime: player loaded with Fix6, Policy wrapper, seeded noise")),
        runtime=dict(start_frame=START_FRAME, steps=FULL_HORIZON, seeds=list(seeds), slots_per_seed=slots,
                     slots_per_stage=per_stage, stages=dict(FIXED_STAGES, capture="first stable-hold streak of "
                     f"{READY_STEPS} at or after a frame drawn from [{START_MIN}, {START_MAX}]"),
                     prefix="closed-loop Fix6 with the same seed and action noise in every arm; GPU PhysX "
                            "contact forces are not reproducible across runs, so arms are not bitwise paired",
                     arms=dict(F="Fix6 for all 300 steps", S="Fix6, then a separately loaded Fix6 copy (Sham)",
                               B="Fix6, then B"), primary_contrast="B - S", perturbation=None),
        stable_hold=dict(path_m=POSITION_LIMIT, wrist_m=WRIST_LIMIT, above_desk_m=LIFT_ABOVE_DESK,
                         root_height_m=UPRIGHT_HEIGHT),
        success=dict(position_m=0.10, rotation_deg=30, hold_steps=HOLD_STEPS, wrist_m=0.30, above_desk_m=0.05),
        action_seed_offset=ACTION_SEED_OFFSET, sham_atol=SHAM_ATOL,
        pairing_limits={key: confirm["matching_limits"][key] for key in PAIRING_FIELDS},
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, cluster="evaluation seed"),
    )
    inputs = {str((HERE / name).relative_to(REPO)): checksum(HERE / name) for name in LOCAL_INPUTS}
    return dict(profile=protocol["profile"], protocol=protocol, jobs=jobs, checkpoints=checkpoints,
                checkpoint_sha256={k: confirm["checkpoint_sha256"][k] for k in checkpoints},
                train_seed=donor["train_seed"], geometry=confirm["geometry"], bank_geometry=capture["geometry"],
                bank=str(bank), bank_sha256=capture["sha256"], env_sha256=sorted(set(confirm["env_sha256"])),
                donor_bank_env_sha256=checksum(DONOR / "eval_terminal_post_env.yaml"),
                donor_eval={arm: dict(path=str(path), sha256=checksum(path)) for arm, path in donor_eval.items()},
                matching_limits={key: confirm["matching_limits"][key] for key in PAIRING_FIELDS},
                layouts=layouts, capture_desired=desired, inputs=inputs)
