"""Send the recorded Fix6 actions and force pulses through the original simulator."""
import argparse
import json
from pathlib import Path

import numpy as np

from smoke_config import FULL_HORIZON, PUSH_STEPS, START_FRAME, atomic_json, checksum
from smoke_sim import SmokeRun, load_trace, score_events
from timing_sim import L, RO, TASK_NAME, atomic_npz, install_task, make_env_config


class FixedInputRun(SmokeRun):
    def __init__(self, env, plan, job, source):
        # TimingRun uses a negative wait step to keep applying its recorded actions.
        # Keep the original first decision step as a snapshot, without a policy switch.
        decision = np.where(source["early_signals"] >= 0, source["early_signals"], source["wait_steps"])
        playback = dict(source, early_signals=decision, wait_steps=np.full_like(source["wait_steps"], -1))
        checkpoints = dict(plan["checkpoints"], terminal=plan["checkpoints"]["fix6"])
        super().__init__(env, dict(plan, checkpoints=checkpoints), dict(job, arm="wait"), playback,
                         plan["protocol"]["recipes"])
        self.original = self.alternate = None  # A policy call during playback must fail.
        self.input_step = 0
        self.applied_actions = self.torch.empty_like(self.recorded_actions)
        self.applied_force_steps = self.torch.zeros((FULL_HORIZON, env.num_envs), device=self.device,
                                                    dtype=self.torch.bool)

    def shot(self, mask):
        self.applied_force_steps[self.input_step].copy_(mask)
        return super().shot(mask)

    def run(self):
        env_step = self.player.env_step

        def check_action(env, action):
            self.applied_actions[self.input_step].copy_(action)
            self.input_step += 1
            return env_step(env, action)

        self.player.env_step = check_action
        try:
            arrays, _ = super().run()
        finally:
            self.player.env_step = env_step
        steps = np.arange(FULL_HORIZON)[:, None]
        pulses = self.recorded["pulse_steps"][None, :]
        expected_forces = (pulses >= 0) & (steps >= pulses) & (steps < pulses + PUSH_STEPS)
        applied_forces = self.applied_force_steps.cpu().numpy()
        if (self.input_step != FULL_HORIZON
                or not np.array_equal(self.applied_actions.cpu().numpy(), self.recorded["actions"])
                or not np.array_equal(applied_forces, expected_forces)
                or not np.array_equal(arrays["force"], self.recorded["force"])):
            raise RuntimeError("The applied inputs did not cover the recorded action and force sequence.")
        arrays["applied_force_steps"] = applied_forces
        return arrays


def evaluate(out, plan, source):
    job = plan["job"]
    iteration = L.load("fix-6")
    install_task(iteration)
    cfg = make_env_config(out, job, plan, iteration, None, plan["geometry"], 0.0)
    if checksum(cfg) != plan["source_env_sha256"]:
        raise ValueError("The generated environment differs from the original Fix6 rollout.")
    env = RO.Env("fix-6", job["groups"], horizon=FULL_HORIZON, start_frame=START_FRAME, seed=job["seed"],
                 first_checkpoint=plan["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    with env.torch.inference_mode():
        run = FixedInputRun(env, plan, job, source)
        arrays = run.run()
    rows = score_events(arrays, run.geometry, run.score(arrays), job["arm"])
    # These are source event times. The playback did not detect a signal or schedule an intervention.
    arrays.update(wait_steps=source["wait_steps"], early_signals=source["early_signals"])
    fields = ("episode_id", "env", "handoff_step", "success_step", "first_floor_step", "first_fall_step")
    rows = [{key: row[key] for key in fields} for row in rows]
    return arrays, dict(rows=rows, action_steps_checked=run.input_step, control_dt_s=float(env.task.dt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    plan = json.loads((out / "manifest.json").read_text())
    reference_dir = Path(plan["source_dir"])
    source = load_trace(reference_dir, plan["source_trace"])
    arrays, receipt = evaluate(out, plan, source)
    trace = out / "playback.npz"
    atomic_npz(trace, arrays)
    receipt.update(trace=trace.name, trace_sha256=checksum(trace), reference_sha256=plan["source_trace"]["trace_sha256"])
    atomic_json(out / "playback.json", receipt)


if __name__ == "__main__":
    main()
