"""GPU worker: capture real D0 switch states, or evaluate one policy in the closed-loop D0 system."""
import argparse
import json
from pathlib import Path

import numpy as np

import retrain_config as C
from confirm_config import cases_from_source
from confirm_sim import SourceRun, make_env
from delay_sim import TRACE_FIELDS, score_rows
from simulate import Policy
from timing_sim import atomic_npz
import timing_sim


class CaptureRun(SourceRun):
    def observe_state(self, obs):
        return dict(super().observe_state(obs), obs=obs)


class SwitchingPolicy:
    """Fix6 until each slot's own D0 step, then the evaluated policy. Both read the same noise."""

    def __init__(self, original, alternate, events):
        self.original, self.alternate, self.events = original, alternate, events
        self.step = 0
        self.switched_steps = 0

    def action(self, obs, noise):
        import torch
        action = self.original.action(obs, noise)
        if self.alternate is not None and self.events:
            signal, wait = self.events["signal"], self.events["wait"]
            early = torch.where(signal >= 0, signal, wait)
            switched = (early >= 0) & (self.step >= early)
            if switched.any():
                self.switched_steps += 1
                action = torch.where(switched[:, None], self.alternate.action(obs, noise), action)
        self.step += 1
        return action


def capture_events():
    """Keep references to the live event tensors that the source loop updates in place."""
    events = {}
    original = timing_sim.advance

    def wrapped(frame, step, pulses, wait, signal, *rest):
        events.update(wait=wait, signal=signal)
        return original(frame, step, pulses, wait, signal, *rest)

    timing_sim.advance = wrapped
    return events


def capture(out, plan, job):
    env = make_env(out, plan, job)
    with env.torch.inference_mode():
        run = CaptureRun(env, plan, dict(job, arm="fix6", split="retrain", cell="capture"), None, plan["design"])
        arrays, _ = run.run()
        length = float(env.task._motion_data.motion_lengths[0])
    cases = cases_from_source(plan, run.score(arrays))
    keep = np.array([case["decision_kind"] == "signal" for case in cases]) & arrays["early_alive"]
    ids = np.flatnonzero(keep)
    # Match the B bank convention: the frame is the phase in the observation the policy acts on.
    # That phase trails the start frame plus progress by one control step.
    obs = arrays["early_obs"][ids]
    frame = np.rint(obs[:, -1] * length).astype(np.int64)
    progress = (arrays["early_start_frame"] + arrays["early_progress"]).astype(np.int64)[ids]
    if len(ids) and (np.abs(obs[:, -1] * length - frame).max() > 1e-3 or np.any(progress - frame != 1)):
        raise ValueError("Snapshot phase and observation phase disagree.")
    data = dict(frame=frame, seed=np.full(len(ids), job["seed"], dtype=np.int64), env_id=ids.astype(np.int64),
                root=arrays["early_root"][ids], book=arrays["early_book"][ids], dof_pos=arrays["early_dof"][ids],
                dof_vel=arrays["early_dof_velocity"][ids], obs=obs, history=arrays["early_history"][ids],
                switch_step=np.array([cases[i]["first_unstable_step"] for i in ids], dtype=np.int64))
    path = out / f"{job['name']}.npz"
    atomic_npz(path, data)
    kinds = {kind: sum(case["decision_kind"] == kind for case in cases) for kind in ("signal", "stable_first", "no_decision")}
    C.atomic_json(out / f"{job['name']}.json", dict(job=job, file=path.name, sha256=C.checksum(path),
                  states=int(len(ids)), kinds=kinds, frames=[int(frame.min()), int(frame.max())] if len(ids) else None))


def evaluate(out, plan, job):
    events = capture_events()
    env = make_env(out, plan, job)
    checkpoint = C.policy_checkpoint(out, plan, job["policy"])
    with env.torch.inference_mode():
        run = SourceRun(env, plan, dict(job, arm="fix6", split="retrain", cell="d0"), None, plan["design"])
        alternate = None if checkpoint is None else Policy(env, checkpoint)
        run.original = SwitchingPolicy(run.original, alternate, events)
        arrays, _ = run.run()
    cases = cases_from_source(plan, run.score(arrays))
    arm = "F" if checkpoint is None else "D0"
    rows = score_rows(cases, arm, run.geometry, arrays, rng_offset=plan["rng_offset"])
    for row in rows:
        row.pop("book_state_at_switch", None)
        row.pop("root_state_at_switch", None)
        row.update(policy=job["policy"], floor=row["first_floor_step"] is not None,
                   fall=row["first_fall_step"] is not None, grip_loss=row["first_grip_loss_step"] is not None)
    if checkpoint is not None and not run.original.switched_steps and any(r["handoff_step"] is not None for r in rows):
        raise RuntimeError("Planned handoffs were scored but the evaluated policy never acted.")
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, {key: arrays[key] for key in (*TRACE_FIELDS, "pulse_steps", "wait_steps", "early_signals")})
    C.atomic_json(out / f"{job['name']}.json", dict(job=job, checkpoint=checkpoint, rows=rows, trace=trace.name,
                  trace_sha256=C.checksum(trace), switched_steps=run.original.switched_steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    {"capture": capture, "d0": evaluate}[job["kind"]](args.out, plan, job)


if __name__ == "__main__":
    main()
