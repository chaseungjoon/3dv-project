"""Intervene at the frozen wrist alarm or the original decision in the same slots."""
import argparse
from pathlib import Path

import numpy as np

from confirm_config import atomic_json, checksum
from confirm_sim import BranchRun, extend_matches, make_env, source_data
from delay_config import schedule
from delay_sim import compare_prefix, score_rows
from grip_warning_analysis import warning_masks
from recovery_trace_analysis import read_json
from smoke_sim import load_trace
from timing_sim import atomic_npz


def score_pairs(plan, baseline, observed, rows, original, alarms, checked_alarms):
    audit_rows = [dict(row, decision_kind="signal" if row["common_step"] is not None else "no_decision") for row in rows]
    compare_prefix(plan, baseline, observed, audit_rows)
    extend_matches(plan, baseline, observed, audit_rows)
    same_window = 0.025
    for row, audit, requested, replayed, base in zip(rows, audit_rows, alarms, checked_alarms, original["rows"]):
        slot, common = row["env"], row["common_step"]
        reasons = audit["match_reasons"]
        if common is not None:
            previous = common-1
            book_error = np.linalg.norm(observed["book"][previous, slot]-baseline["book"][previous, slot])
            wrist_error = abs(float(observed["wrist_d"][previous, slot]-baseline["wrist_d"][previous, slot]))
            if not np.isfinite(book_error) or book_error > same_window:
                reasons.append("common_post_step_book_m")
            if not np.isfinite(wrist_error) or wrist_error > same_window:
                reasons.append("common_post_step_wrist_m")
        if int(requested) != int(replayed):
            reasons.append("warning_changed_in_replay")
        if base["observed_warning_step"] != row["alarm_step"]:
            reasons.append("warning_changed_in_baseline")
        for key, value in audit.items():
            if key.startswith(("initial_", "early_")) or key == "first_prefix_difference_step":
                row[key] = value
        row.update(match_reasons=reasons, matched_at_decision=not reasons)


def evaluate(out, plan, job):
    seed, arm = job["seed"], job["arm"]
    original, source = source_data(Path(plan["source"]), seed)
    if original["trace_sha256"] != plan["references"][str(seed)]:
        raise ValueError("The original Fix6 trace changed.")
    dt = plan["protocol"]["control_dt_s"]
    rule = plan["protocol"]["rule"]
    desk = plan["geometry"]["desk_top"]
    alarms = warning_masks(source, desk, dt, [rule])[0][0]
    expected = plan["expected_warnings"][str(seed)]
    if alarms.tolist() != expected:
        raise ValueError("Recomputing the frozen signal did not reproduce the reference alarm positions.")
    source_cases = original["cases"]
    original_steps = [schedule(case, "D0") for case in source_cases]
    common = [int(alarm) if alarm >= 0 else old for alarm,old in zip(alarms, original_steps)]
    # Capture the same decision point in both branches, even if only the alert arm switches there.
    snapshot_steps = np.where(alarms >= 0, alarms, source["early_signals"])
    playback = dict(source, early_signals=snapshot_steps)
    cases = source_cases
    if arm == "alarm":
        cases = [dict(case, first_unstable_step=int(alarm), decision_kind="signal") if alarm >= 0 else case
                 for case,alarm in zip(source_cases, alarms)]

    env = make_env(out, plan, job)
    if float(env.task.dt) != dt:
        raise ValueError("Replay timestep differs from the alarm computation.")
    with env.torch.inference_mode():
        run = BranchRun(env, plan, dict(job, arm="early"), playback, plan["design"]["recipes"])
        arrays, _ = run.run_branch(cases, "D0")
    rows = score_rows(cases, "D0", run.geometry, arrays, arrays["switch_steps"], plan["rng_offset"])
    observed_inputs = dict(source, **{key:arrays[key] for key in ("book", "wrist_d", "alive", "reachable")})
    # Only observations through the planned alarm establish whether that alarm actually fired on time.
    original_decisions = observed_inputs["early_signals"]
    observed_inputs["early_signals"] = np.where(alarms >= 0, alarms+1, original_decisions)
    checked = warning_masks(observed_inputs, desk, dt, [rule])[0][0]
    for row, base, alarm, rechecked, old, moment in zip(rows, source_cases, alarms, checked, original_steps, common):
        row.update(arm=arm, original_signal_step=base["first_unstable_step"],
                   alarm_step=None if alarm<0 else int(alarm), observed_warning_step=None if rechecked<0 else int(rechecked),
                   original_switch_step=old, common_step=moment)
    reference_sha = None
    if arm == "alarm":
        meta = read_json(out / f"seed_{seed}_D0.json")
        if meta["source_sha256"] != original["trace_sha256"]:
            raise ValueError("Compared arms do not use the same recorded inputs.")
        saved = load_trace(out, meta)
        score_pairs(plan, saved, arrays, rows, meta, alarms, checked)
        reference_sha = meta["trace_sha256"]

    path = out / f"{job['name']}.npz"
    atomic_npz(path, arrays)
    atomic_json(out / f"{job['name']}.json", dict(job=job, rows=rows, cases=source_cases, trace=path.name,
                trace_sha256=checksum(path), source_sha256=original["trace_sha256"], baseline_sha256=reference_sha,
                control_dt_s=float(env.task.dt)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    plan = read_json(args.out / "manifest.json")
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    if args.retry:
        job = dict(job, name=f"{job['name']}_retry")
    evaluate(args.out, plan, job)


if __name__ == "__main__":
    main()
