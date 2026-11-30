"""Replay the same Fix6 prefix and use live policies after the intervention."""
import argparse
from pathlib import Path
import time

import numpy as np

from short_config import atomic_json, atomic_npz, baseline_receipt, checked_path, checksum, read_json
from core import FULL_HORIZON
from pilot_worker import make_replay_env
from simulate import Policy
from timing_sim import TimingRun


class FixedLengthHandoff:
    def __init__(self, run, delay, checkpoint):
        self.run = run
        self.b = run.alternate
        self.recovery = Policy(run.env, checkpoint)
        torch = run.torch
        signal, wait = (torch.as_tensor(run.recorded[key], device=run.device)
                        for key in ("early_signals", "wait_steps"))
        decision = torch.where(signal >= 0, signal, wait)
        self.step = int(decision[decision >= 0].min()) if (decision >= 0).any() else FULL_HORIZON
        self.start_recovery = signal
        self.b_step = torch.where(signal >= 0, signal + delay, wait)

    def action(self, obs, noise):
        step = self.step
        self.step += 1
        # Keep B active after the scheduled handoff even if the book drops. The original
        # scorer still ends the chance of task success at the first drop or fall.
        recovering = (self.start_recovery >= 0) & (step >= self.start_recovery) & (step < self.b_step)
        terminal = self.b.action(obs, noise)
        if not recovering.any():
            return terminal
        return self.run.torch.where(recovering[:, None], self.recovery.action(obs, noise), terminal)


def event_times(floor, fell):
    events = {}
    for key, values in (("floor_step", floor), ("fall_step", fell)):
        indices = np.flatnonzero(values)
        events[key] = int(indices[0]) if indices.size else None
    floor_at, fall_at = events["floor_step"], events["fall_step"]
    events["fall_before_floor"] = fall_at is not None and (floor_at is None or fall_at < floor_at)
    events["fall_after_floor"] = fall_at is not None and floor_at is not None and fall_at > floor_at
    events["fall_with_floor"] = fall_at is not None and fall_at == floor_at
    return events


def evaluate(out, manifest, job):
    source = baseline_receipt(manifest, job["seed"], "fix6")
    path = Path(manifest["timing_run"]) / source["trace"]
    with np.load(checked_path(path, source["trace_sha256"]), allow_pickle=False) as data:
        recorded = {key: data[key] for key in data.files}
    env = make_replay_env(out, manifest, job)
    with env.torch.inference_mode():
        run = TimingRun(env, manifest, dict(job, arm="early"), recorded, manifest["recipes"])
        if job["delay"]:
            run.alternate = FixedLengthHandoff(run, job["delay"], manifest["checkpoints"]["recovery"])
        arrays, _ = run.run()
        rows = run.score(arrays)

    schedule = ("env", "seed", "impulse_step", "first_unstable_step", "wait_step", "late_reachable")
    for i, (row, reference) in enumerate(zip(rows, source["rows"])):
        if any(row[key] != reference[key] for key in schedule):
            raise RuntimeError(f"The frozen replay schedule changed for {job['name']} slot {i}.")
        signal = row["first_unstable_step"]
        b_step = signal + job["delay"] if signal is not None else row["wait_step"]
        row.update(arm=job["arm"], b_handoff_step=b_step, ppo_steps=job["delay"] if signal is not None else 0,
                   alive_at_b=bool(arrays["alive"][b_step - 1, i]) if b_step is not None else None,
                   **event_times(arrays["floor"][:, i], arrays["fell"][:, i]))
    arrays["b_step"] = np.array([row["b_handoff_step"] if row["b_handoff_step"] is not None else -1 for row in rows])
    trace = out / (job["name"] + ".npz")
    atomic_npz(trace, arrays)
    return dict(file=trace.name, sha256=checksum(trace), source_sha256=source["trace_sha256"], rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    plan = read_json(args.out / "manifest.json")
    job = next(job for job in plan["jobs"] if job["name"] == args.job)
    data = evaluate(args.out, plan, job)
    atomic_json(args.out / (job["name"] + ".json"), dict(data, job=job, elapsed_seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
