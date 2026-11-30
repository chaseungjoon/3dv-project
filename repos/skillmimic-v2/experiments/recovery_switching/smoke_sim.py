"""Run one stage-0 arm with the original timing simulator in a fresh process."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from smoke_config import FULL_HORIZON, HOLD_STEPS, START_FRAME, atomic_json, checksum
from timing_sim import L, RO, TASK_NAME, TimingRun, atomic_npz, goal_masks, install_task, make_env_config
from timing_protocol import position_drift
from replay_sim import extract_state


class SmokeRun(TimingRun):
    def observe_state(self, obs):
        state = super().observe_state(obs)
        task = self.task
        return dict(state, dof_velocity=task._dof_vel, progress=task.progress_buf,
                    start_frame=task._motion_data.envid2sframe, motion_id=task._motion_data.envid2motid)


def load_receipt(out, arm):
    return json.loads((out / f"{arm}.json").read_text())


def load_trace(out, receipt):
    path = out / receipt["trace"]
    if checksum(path) != receipt["trace_sha256"]:
        raise ValueError(f"Trace contents changed in {path}.")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def first_event(mask):
    steps = np.flatnonzero(mask)
    return int(steps[0]) if len(steps) else None


def score_events(arrays, geometry, rows, arm):
    goal, _, _ = goal_masks(arrays["book"], arrays["rot"], arrays["wrist_d"], arrays["alive"], geometry)
    streak = np.lib.stride_tricks.sliding_window_view(goal, HOLD_STEPS, axis=0).all(axis=-1)
    for slot, row in enumerate(rows):
        first_success = first_event(streak[:, slot])
        success_step = None if first_success is None else first_success + HOLD_STEPS - 1
        fall_step = first_event(arrays["fell"][:, slot])
        floor_step = first_event(arrays["floor"][:, slot])
        lift_step = first_event(arrays["lift"][:, slot])
        end_step = first_event(~arrays["alive"][:, slot])
        switch = row["switch_step"]
        snapshot = "wait" if arm == "wait" else "early"
        handoff = switch if switch is not None and arrays[f"{snapshot}_alive"][slot] else None
        if (success_step is not None) != row["terminal_success"]:
            raise ValueError(f"Success streak and timing score disagree at slot {slot}.")
        row.update(arm=arm, episode_id=f"{row['seed']}:{slot:03}", success_step=success_step,
                   first_floor_step=floor_step, first_fall_step=fall_step, first_lift_step=lift_step,
                   episode_end_step=FULL_HORIZON - 1 if end_step is None else end_step,
                   handoff_step=handoff, start_frame=int(arrays["initial_start_frame"][slot]),
                   applied_frame=None if row["impulse_step"] is None else START_FRAME + row["impulse_step"])
    return rows


def snapshot_errors(reference, replay, tag):
    original = extract_state(reference, tag)
    observed = extract_state(replay, tag)
    errors = position_drift(original, observed)
    original_root, observed_root = original["root"], observed["root"]
    a, b = original_root[:, 3:7], observed_root[:, 3:7]
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    rotation_dot = np.abs((a * b).sum(-1)) / np.maximum(norm, 1e-10)
    errors.update(
        root_rotation_rad=2 * np.arccos(rotation_dot.clip(0, 1)),
        root_speed_m_s=np.linalg.norm(original_root[:, 7:10] - observed_root[:, 7:10], axis=-1),
        root_angular_speed_rad_s=np.linalg.norm(original_root[:, 10:13] - observed_root[:, 10:13], axis=-1),
        book_angular_speed_rad_s=np.linalg.norm(original["book"][:, 10:13] - observed["book"][:, 10:13], axis=-1),
        dof_speed_rms_rad_s=np.sqrt(np.mean((reference[f"{tag}_dof_velocity"] -
                                            replay[f"{tag}_dof_velocity"]) ** 2, axis=-1)),
        progress_error_steps=np.abs(reference[f"{tag}_progress"] - replay[f"{tag}_progress"]),
        start_frame_error=np.abs(reference[f"{tag}_start_frame"] - replay[f"{tag}_start_frame"]),
        motion_id_error=np.abs(reference[f"{tag}_motion_id"] - replay[f"{tag}_motion_id"]),
    )
    return errors


def state_matches(reference, replay, base_rows, rows, limits, arm):
    checks = []
    tags = ("initial", "early", "wait") if arm in ("repeat", "wait") else ("initial", "early")
    for tag in tags:
        errors = snapshot_errors(reference, replay, tag)
        for slot, (base, row) in enumerate(zip(base_rows, rows)):
            base_step, replay_step = 0, 0
            if tag == "wait":
                base_step, replay_step = base["wait_step"], row["wait_step"]
            elif tag == "early":
                base_step = base["first_unstable_step"] if base["first_unstable_step"] is not None else base["wait_step"]
                replay_step = row["first_unstable_step"] if row["first_unstable_step"] is not None else row["wait_step"]
            if base_step is None:
                continue
            drift = {key: float(values[slot]) if np.isfinite(values[slot]) else None for key, values in errors.items()}
            if base_step != replay_step:
                reasons = ["different_snapshot_step"]
            elif tag != "initial" and not (reference[f"{tag}_alive"][slot] and replay[f"{tag}_alive"][slot]):
                reasons = ["not_alive_at_snapshot"]
            else:
                reasons = [key for key, value in drift.items() if value is None or value > limits[key]]
            if tag != "initial" and reasons and reasons[0] in ("different_snapshot_step", "not_alive_at_snapshot"):
                drift = dict.fromkeys(drift)
            checks.append(dict(episode_id=base["episode_id"], env=slot, arm=arm, snapshot=tag, step=base_step,
                               replay_step=replay_step, matched=not reasons, reason=";".join(reasons), **drift))
    return checks


def evaluate(out, plan, job, camera=None):
    arm = job["arm"]
    base = None if arm == "fix6" else load_receipt(out, "fix6")
    reference = None if base is None else load_trace(out, base)
    # Repeat runs Fix6 afresh. The other arms replay the recorded prefix in the same slots.
    fresh = arm in ("fix6", "repeat")
    timing_job = dict(job, arm="fix6") if fresh else job
    iteration = L.load("fix-6")
    install_task(iteration)
    cfg = make_env_config(out, job, plan, iteration, None, plan["geometry"], 0.0)
    env = RO.Env("fix-6", job["groups"], horizon=FULL_HORIZON, start_frame=START_FRAME, seed=job["seed"],
                 cameras=camera, first_checkpoint=plan["checkpoints"]["fix6"],
                 overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    run = SmokeRun(env, plan, timing_job, None if fresh else reference, plan["protocol"]["recipes"])
    if camera is not None:
        camera.record(env.player)
    with env.torch.inference_mode():
        arrays, sham_error = run.run()
    rows = score_events(arrays, run.geometry, run.score(arrays), arm)
    limits = {**plan["matching_limits"], **plan["protocol"]["extra_match_limits"]}
    matches = [] if base is None else state_matches(reference, arrays, base["rows"], rows, limits, arm)
    return dict(job=job, rows=rows, state_matches=matches, control_dt_s=float(env.task.dt),
                reference_sha256=None if base is None else base["trace_sha256"],
                sham_action_max_difference=sham_error), arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    out = args.out
    plan = json.loads((out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.job)
    start = time.monotonic()
    result, arrays = evaluate(out, plan, job)
    trace = out / f"{args.job}.npz"
    atomic_npz(trace, arrays)
    result.update(trace=trace.name, trace_sha256=checksum(trace), elapsed_seconds=time.monotonic() - start)
    atomic_json(out / f"{args.job}.json", result)


if __name__ == "__main__":
    main()
