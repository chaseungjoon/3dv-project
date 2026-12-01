"""Retest selected held-out slots with new post-handoff noise and the original Fix6 prefix."""
import argparse
import json
from pathlib import Path

import numpy as np

from confirm_config import FULL_HORIZON, atomic_json, checksum
from confirm_sim import BranchRun, extend_matches, make_env, source_data
from delay_sim import TRACE_FIELDS, compare_prefix, score_rows
from timing_sim import atomic_npz


def evaluate(out, plan, job):
    source_receipt, trace = source_data(Path(plan["source"]), job["seed"])
    if source_receipt["trace_sha256"] != job["source_sha256"]:
        raise ValueError("Original Fix6 recording changed.")
    selected = set(job["slots"])
    cases = source_receipt["cases"]
    # All other slots keep their recorded Fix6 inputs for the full episode.
    masked = [case if case["env"] in selected else dict(case, first_unstable_step=None, wait_step=None)
              for case in cases]
    env = make_env(out, plan, job)
    with env.torch.inference_mode():
        run = BranchRun(env, plan, dict(job, arm="early"), trace, plan["design"]["recipes"])
        run.noise.manual_seed(job["action_seed"])
        arrays, _ = run.run_branch(masked, job["arm"])
    observed = arrays["switch_steps"]
    if any(observed[case["env"]] != -1 for case in cases if case["env"] not in selected):
        raise ValueError("A slot outside the selected cohort switched policies.")
    rows = score_rows([case for case in cases if case["env"] in selected], job["arm"],
                      run.geometry, arrays, observed)
    compare_prefix(plan, trace, arrays, rows)
    extend_matches(plan, trace, arrays, rows)
    for row in rows:
        row.update(action_seed=job["action_seed"], repeat=job["repeat"])
        if row["episode_end_step"] is not None and row["episode_end_step"] >= FULL_HORIZON:
            raise ValueError("Episode exceeded the frozen horizon.")
    path = out / f"{job['name']}.npz"
    slots = job["slots"]
    atomic_npz(path, {key: arrays[key][:, slots] for key in TRACE_FIELDS})
    atomic_json(out / f"{job['name']}.json", dict(job=job, rows=rows, trace=path.name, trace_sha256=checksum(path)))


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
