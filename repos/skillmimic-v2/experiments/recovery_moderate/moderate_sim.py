"""Run one Fix6 calibration or matched replay batch using the original timing simulator."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from moderate_config import DEV_GRID, EARLY_HORIZON, atomic_json, atomic_npz, checksum, reference_name
from timing_sim import FULL_HORIZON, L, RO, START_FRAME, TASK_NAME, TimingRun, install_task, make_env_config


def evaluate(out, manifest, job):
    reference = reference_sha = design_sha = None
    if job["split"] == "dev":
        recipes = DEV_GRID
    else:
        design = out / "design.json"
        recipes = json.loads(design.read_text())["recipes"]
        design_sha = checksum(design)
    if job["arm"] != "fix6":
        meta = json.loads((out / (reference_name(job) + ".json")).read_text())
        path = out / meta["trace"]
        reference_sha = checksum(path)
        if reference_sha != meta["trace_sha256"]:
            raise RuntimeError("Recorded Fix6 trace changed.")
        with np.load(path, allow_pickle=False) as result:
            reference = {key: result[key] for key in result.files}
    iteration = L.load("fix-6")
    install_task(iteration)
    cfg = make_env_config(out, job, manifest, iteration, None, manifest["geometry"], 0.0)
    env = RO.Env("fix-6", job["groups"], horizon=FULL_HORIZON, start_frame=START_FRAME, seed=job["seed"],
                 first_checkpoint=manifest["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    with env.torch.inference_mode():
        run = TimingRun(env, manifest, job, reference, recipes)
        arrays, sham_error = run.run()
    if sham_error > 1e-6:
        raise RuntimeError(f"Same-input Fix6 actions differ by {sham_error}.")
    rows = run.score(arrays)
    for slot, row in enumerate(rows):
        pulse = row["impulse_step"]
        if pulse is None:
            floor = fell = False
        else:
            window = slice(pulse, row["impulse_end_step"] + EARLY_HORIZON)
            floor = bool(arrays["floor"][window, slot].any())
            fell = bool(arrays["fell"][window, slot].any())
        row.update(floor_within_60_after_push=floor, fall_within_60_after_push=fell,
                   hard_within_60_after_push=floor or fell)
    path = out / (job["name"] + ".npz")
    atomic_npz(path, arrays)
    return dict(job=job, trace=path.name, rows=rows, trace_sha256=checksum(path), prefix_sha256=reference_sha,
                design_sha256=design_sha, sham_action_max_difference=sham_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in manifest["jobs"] if job["name"] == args.job)
    item = evaluate(args.out, manifest, job)
    item["elapsed_seconds"] = time.monotonic() - start
    atomic_json(args.out / (job["name"] + ".json"), item)


if __name__ == "__main__":
    main()
