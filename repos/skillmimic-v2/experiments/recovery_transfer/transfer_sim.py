"""Run an unchanged timing rollout with balanced original and diagonal headings."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from transfer_config import atomic_json, checksum, shift_headings
from moderate_config import EARLY_HORIZON, atomic_npz, reference_name
from timing_sim import FULL_HORIZON, L, RO, START_FRAME, TASK_NAME, TimingRun, install_task, make_env_config


class TransferRun(TimingRun):
    def __init__(self, env, manifest, job, recorded, design):
        super().__init__(env, manifest, job, recorded, design["recipes"])
        if recorded is None:
            offsets = shift_headings(self.desired, self.delta, self.angles, design["heading_shift"])
            self.angles += offsets
            cosine, sine = self.tensor(np.cos(offsets)), self.tensor(np.sin(offsets))
            x, y = self.force.unbind(dim=1)
            self.force = self.torch.stack((x * cosine - y * sine, x * sine + y * cosine), dim=1)


def evaluate(out, plan, job):
    design_path = out / "design.json"
    design = json.loads(design_path.read_text())
    if design != plan["transfer_design"]:
        raise ValueError("The frozen transfer design differs from the manifest.")
    reference = reference_sha = None
    if job["arm"] != "fix6":
        receipt = json.loads((out / (reference_name(job) + ".json")).read_text())
        trace = out / receipt["trace"]
        reference_sha = checksum(trace)
        if reference_sha != receipt["trace_sha256"]:
            raise RuntimeError("Recorded Fix6 trace changed.")
        with np.load(trace, allow_pickle=False) as data:
            reference = {key: data[key] for key in data.files}

    iteration = L.load("fix-6")
    install_task(iteration)
    cfg = make_env_config(out, job, plan, iteration, None, plan["geometry"], 0.0)
    env = RO.Env("fix-6", job["groups"], horizon=FULL_HORIZON, start_frame=START_FRAME, seed=job["seed"],
                 first_checkpoint=plan["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    with env.torch.inference_mode():
        run = TransferRun(env, plan, job, reference, design)
        arrays, sham_error = run.run()
    if sham_error > 1e-6:
        raise RuntimeError(f"Same-input Fix6 actions differ by {sham_error}.")

    rows = run.score(arrays)
    for slot, row in enumerate(rows):
        pulse = row["impulse_step"]
        if pulse is None:
            hard = False
        else:
            window = slice(pulse, row["impulse_end_step"] + EARLY_HORIZON)
            hard = bool((arrays["floor"][window, slot] | arrays["fell"][window, slot]).any())
        row["hard_within_60_after_push"] = hard
    trace = out / (job["name"] + ".npz")
    atomic_npz(trace, arrays)
    return dict(job=job, trace=trace.name, rows=rows, trace_sha256=checksum(trace), prefix_sha256=reference_sha,
                design_sha256=checksum(design_path), sham_action_max_difference=sham_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.job)
    result = evaluate(args.out, plan, job)
    result["elapsed_seconds"] = time.monotonic() - start
    atomic_json(args.out / (args.job + ".json"), result)


if __name__ == "__main__":
    main()
