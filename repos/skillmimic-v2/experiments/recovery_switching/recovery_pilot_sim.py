"""Use the frozen recovery policy for five steps before B on the moderate transfer cases."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from confirm_config import HERE, atomic_json, checksum
from confirm_sim import BranchRun, extend_matches, make_env, source_data
from delay_sim import TRACE_FIELDS, compare_prefix, score_rows
from timing_sim import atomic_npz

sys.path.append(str(HERE.parent / "recovery_short_handoff"))
from short_sim import FixedLengthHandoff


def evaluate(out, plan, job):
    original, source = source_data(Path(plan["source"]), job["seed"])
    if original["trace_sha256"] != plan["references"][job["name"]]:
        raise ValueError("The original Fix6 recording changed.")
    cases = original["cases"]
    length = plan["protocol"]["recovery_steps"]
    env = make_env(out, plan, job)
    with env.torch.inference_mode():
        run = BranchRun(env, plan, dict(job, arm="early"), source, plan["design"]["recipes"])
        handoff = FixedLengthHandoff(run, length, plan["checkpoints"]["recovery"])
        env_step = env.player.env_step

        class CheckedHandoff:
            step = 0

            def action(self, obs, noise):
                if handoff.step != self.step:
                    raise ValueError(f"Recovery policy was called at step {self.step}, expected {handoff.step}.")
                return handoff.action(obs, noise)

            def step_env(self, player_env, action):
                self.step += 1
                return env_step(player_env, action)

        run.alternate = CheckedHandoff()
        env.player.env_step = run.alternate.step_env
        arrays, _ = run.run_branch(cases, "D0")
    rows = score_rows(cases, "D0", run.geometry, arrays, arrays["switch_steps"], plan["rng_offset"])
    compare_prefix(plan, source, arrays, rows)
    extend_matches(plan, source, arrays, rows)
    for row in rows:
        first, death = row["handoff_step"], row["episode_end_step"]
        recovery = first is not None and row["decision_kind"] == "signal"
        b_step = first + length if recovery else first
        # The step at which termination is observed has already applied its policy action.
        switched_to_b = b_step is not None and b_step < plan["protocol"]["horizon"] and (death is None or death >= b_step)
        executed = min(length, min(death + 1 if death is not None else plan["protocol"]["horizon"], b_step) - first) if recovery else 0
        row.update(arm=job["arm"], recovery_actions=executed, b_handoff_step=b_step if switched_to_b else None,
                   planned_b_step=b_step)
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, {key: arrays[key] for key in (*TRACE_FIELDS, "switch_steps", "switch_state")})
    atomic_json(out / f"{job['name']}.json", dict(job=job, cases=cases, rows=rows, trace=trace.name,
                trace_sha256=checksum(trace), source_sha256=original["trace_sha256"], control_dt_s=float(env.task.dt)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    if args.retry:
        retry = dict(job, name=f"{job['name']}_retry")
        plan["references"][retry["name"]] = plan["references"][job["name"]]
        job = retry
    evaluate(args.out, plan, job)


if __name__ == "__main__":
    main()
