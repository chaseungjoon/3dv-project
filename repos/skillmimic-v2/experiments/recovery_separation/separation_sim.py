"""Record a fresh Fix6 source and replay matched baseline and alarm branches."""
import argparse
from pathlib import Path
import time

import numpy as np

from separation_config import DROP_WINDOW, atomic_json, atomic_npz, checked_path, checksum, earlier_switches, read_json
from core import FULL_HORIZON
from pilot_worker import make_replay_env
from replay_sim import extract_state
from timing_protocol import PUSH_STEPS, match_mask, position_drift
from timing_sim import TimingRun


class RecordedUntilB:
    """Allow the baseline to keep taking the exact source actions at an earlier audit point."""
    def __init__(self, run, common, baseline):
        self.run, self.b = run, run.alternate
        self.step = int(common[common >= 0].min()) if (common >= 0).any() else FULL_HORIZON
        self.baseline = run.torch.as_tensor(baseline, device=run.device)

    def action(self, obs, noise):
        step = self.step
        self.step += 1
        active = (self.baseline >= 0) & (step >= self.baseline)
        source = self.run.recorded_actions[step]
        return self.run.torch.where(active[:, None], self.b.action(obs, noise), source) if active.any() else source


def read_trace(out, seed, arm):
    meta = read_json(out / f"test_{seed}_{arm}.json")
    with np.load(checked_path(out / meta["file"], meta["sha256"]), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return meta, arrays


def source_agreement(reference, replay, common):
    slots = np.arange(len(common))
    observed = (common - 1).clip(min=0)
    book = reference["book"][observed, slots]
    wrist = reference["wrist_d"][observed, slots]
    book_error = np.linalg.norm(book - replay["early_book"][:, :3], axis=-1)
    wrist_error = np.abs(wrist - replay["wrist_d"][observed, slots])
    return ((common >= 0) & reference["alive"][observed, slots] & replay["early_alive"]
            & (book_error <= 0.025) & (wrist_error <= 0.025))


def evaluate(out, plan, job):
    arm = job["arm"]
    source = None
    if arm != "fix6":
        source, reference = read_trace(out, job["seed"], "fix6")
        baseline, proposed = earlier_switches(reference, plan["design"]["selected"]["rule"])
        common = np.where(proposed >= 0, proposed, baseline)
    env = make_replay_env(out, plan, job)
    with env.torch.inference_mode():
        if source is None:
            run = TimingRun(env, plan, job, None, plan["recipes"])
        else:
            schedule = dict(reference, early_signals=common)
            run = TimingRun(env, plan, dict(job, arm="early"), schedule, plan["recipes"])
            if arm == "immediate":
                run.alternate = RecordedUntilB(run, common, baseline)
        arrays, _ = run.run()

    if source is None:
        baseline, proposed = earlier_switches(arrays, plan["design"]["selected"]["rule"])
        common = np.where(proposed >= 0, proposed, baseline)
        metrics = run.score(arrays)
        matches = common >= 0
    else:
        # Keep the original signal and stability definition for scoring across the branches.
        metrics = run.score(dict(arrays, early_signals=reference["early_signals"]))
        matches = source_agreement(reference, arrays, common)
    source_matches = matches.copy()
    before_sha = None
    if arm == "separation":
        before, prior = read_trace(out, job["seed"], "immediate")
        if before["source_sha256"] != source["sha256"]:
            raise ValueError("The baseline and separation branches require the same Fix6 trace.")
        drift = position_drift(extract_state(prior, "early"), extract_state(arrays, "early"))
        matches &= match_mask(drift, prior["early_alive"], arrays["early_alive"])
        matches &= np.asarray([row["source_match"] for row in before["rows"]], dtype=bool)
        before_sha = before["sha256"]

    rows = []
    for slot, row in enumerate(metrics):
        start = int(common[slot]) if common[slot] >= 0 else None
        first_floor = np.flatnonzero(arrays["floor"][:, slot])
        first_fall = np.flatnonzero(arrays["fell"][:, slot])
        floor = int(first_floor[0]) if first_floor.size else None
        fall = int(first_fall[0]) if first_fall.size else None
        switch = common[slot] if arm == "separation" else baseline[slot] if arm == "immediate" else -1
        result = {key: row[key] for key in ("env", "seed", "cell", "late_reachable", "impulse_step", "delta_v",
                                            "direction_deg", "terminal_success", "hit_floor", "fell",
                                            "position_reached", "stable_within_60")}
        result.update(arm=arm, baseline_step=int(baseline[slot]) if baseline[slot] >= 0 else None,
                      common_step=start, alarm_step=int(proposed[slot]) if proposed[slot] >= 0 else None,
                      b_step=int(switch) if switch >= 0 else None, source_match=bool(source_matches[slot]),
                      matched=bool(matches[slot]), floor_step=floor, fall_step=fall,
                      floor_within_20=bool(start is not None and floor is not None and start <= floor < start+DROP_WINDOW),
                      fall_before_floor=bool(fall is not None and (floor is None or fall < floor)))
        rows.append(result)
    trace = out / (job["name"] + ".npz")
    atomic_npz(trace, arrays)
    return dict(file=trace.name, sha256=checksum(trace), rows=rows,
                source_sha256=source["sha256"] if source else None, baseline_sha256=before_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    plan = read_json(args.out / "manifest.json")
    job = next(job for job in plan["jobs"] if job["name"] == args.job)
    data = evaluate(args.out, plan, job)
    atomic_json(args.out / (args.job + ".json"), dict(data, job=job, elapsed_seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
