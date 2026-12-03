"""GPU worker: repeat one saved D0 job and also record the full book and root states at every step.

The closed loop is not bitwise reproducible (saved runs already differ by step ~7 before any handoff),
so the repeat is an independent replicate of the same protocol, not a replay of the saved trace."""
import argparse
import json
from pathlib import Path

import numpy as np

import diag_config as C
import retrain_config as R
from confirm_config import cases_from_source
from confirm_sim import SourceRun, make_env
from delay_sim import TRACE_FIELDS, score_rows
from retrain_sim import SwitchingPolicy, capture_events
from simulate import Policy
from timing_sim import atomic_npz

SAVED_FIELDS = (*TRACE_FIELDS, "pulse_steps", "wait_steps", "early_signals")


def record_states(run, store):
    """Append the post-step book and root states after every policy step of the closed loop."""
    task, player = run.task, run.player
    step = player.env_step

    def recording(env, action):
        result = step(env, action)
        store["book_state"].append(task._target_states.clone())
        store["root_state"].append(task._humanoid_root_states.clone())
        return result

    player.env_step = recording


def evaluate(out, plan, job):
    source_plan = json.loads((C.SOURCE / "manifest.json").read_text())
    source_job = next(item for item in source_plan["jobs"] if item["name"] == job["source"])
    receipt = json.loads(C.source_receipt(job["policy"], job["seed"]).read_text())
    saved_path = C.SOURCE / receipt["trace"]
    if C.checksum(saved_path) != job["source_trace_sha256"]:
        raise ValueError(f"The saved trace {saved_path.name} changed.")
    events = capture_events()
    env = make_env(out, source_plan, dict(source_job, name=job["name"]))
    checkpoint = R.policy_checkpoint(C.SOURCE, source_plan, job["policy"])
    if checkpoint != receipt["checkpoint"]:
        raise ValueError(f"{job['policy']} resolves to a different checkpoint than the saved run.")
    store = {key: [] for key in C.STATE_FIELDS}
    with env.torch.inference_mode():
        run = SourceRun(env, source_plan, dict(source_job, arm="fix6", split="retrain", cell="d0"), None,
                        source_plan["design"])
        run.original = SwitchingPolicy(run.original, Policy(env, checkpoint), events)
        record_states(run, store)
        arrays, _ = run.run()
    cases = cases_from_source(source_plan, run.score(arrays))
    states = {key: env.torch.stack(values).cpu().numpy() for key, values in store.items()}
    if any(len(values) != arrays["alive"].shape[0] for values in store.values()):
        raise RuntimeError("The state recorder missed policy steps.")

    rows = score_rows(cases, "D0", run.geometry, arrays, rng_offset=source_plan["rng_offset"])
    for row in rows:
        row.pop("book_state_at_switch", None)
        row.pop("root_state_at_switch", None)
        row.update(policy=job["policy"])
    if not run.original.switched_steps and any(row["handoff_step"] is not None for row in rows):
        raise RuntimeError("Planned handoffs were scored but the evaluated policy never acted.")
    with np.load(saved_path, allow_pickle=False) as saved:
        differs = np.zeros(arrays["alive"].shape, dtype=bool)
        for key in TRACE_FIELDS:
            different = saved[key] != arrays[key]
            differs |= different.reshape(*differs.shape, -1).any(axis=-1)
        drift = np.linalg.norm(saved["book"] - arrays["book"], axis=-1)
    first_difference = [int(np.flatnonzero(column)[0]) if column.any() else None for column in differs.T]
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, dict(states, **{key: arrays[key] for key in SAVED_FIELDS}))
    C.atomic_json(out / f"{job['name']}.json", dict(
        job=job, checkpoint=checkpoint, rows=rows, trace=trace.name, trace_sha256=C.checksum(trace),
        switched_steps=run.original.switched_steps, first_difference_step=first_difference,
        book_drift_m_at_step_50=float(drift[50].max()), control_dt_s=float(env.task.dt)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    evaluate(args.out, plan, job)


if __name__ == "__main__":
    main()
