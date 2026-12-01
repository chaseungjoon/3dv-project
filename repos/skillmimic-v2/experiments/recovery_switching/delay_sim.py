"""Replay recorded Fix6 actions and force in each original slot until a scheduled handoff."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from delay_config import ARMS, FULL_HORIZON, LEGACY_D0, START_FRAME, atomic_json, checksum, load_source, schedule
from replay_sim import extract_state
from smoke_sim import first_event
from timing_protocol import FLOOR, PUSH_STEPS, position_drift
from timing_sim import (L, RO, TASK_NAME, TimingRun, atomic_npz, goal_masks, install_task, make_env_config,
                        reachable, stable_hold)
from protocol import HOLD_STEPS, READY_STEPS


TRACE_FIELDS = ("book", "rot", "wrist_d", "stable", "reachable", "alive", "fell", "floor", "lift", "tracking_error")


class DelayRun(TimingRun):
    def run_branch(self, cases, arm):
        torch, task, player = self.torch, self.task, self.player
        seed, n = self.job["seed"], self.env.num_envs
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        obs = player.env_reset()["obs"]
        player.get_batch_size(obs, 1)
        initial = {key: value.clone() for key, value in self.observe_state(obs).items()}
        decision = {key: torch.zeros_like(value) for key, value in initial.items()}
        decision_alive = torch.zeros(n, device=self.device, dtype=torch.bool)
        alive = torch.ones_like(decision_alive)
        has_lifted = torch.zeros_like(alive)
        switched = torch.zeros_like(alive)
        pulses, wait, signal = (torch.as_tensor(self.recorded[key], device=self.device)
                                for key in ("pulse_steps", "wait_steps", "early_signals"))
        decision_steps = torch.where(signal >= 0, signal, wait)
        planned = [schedule(case, arm) for case in cases]
        switch_steps = torch.tensor([-1 if step is None else step for step in planned], device=self.device)
        actual = torch.full_like(switch_steps, -1)
        switch_state = torch.zeros((n, 26), device=self.device)
        trace = {key: [] for key in TRACE_FIELDS}
        sham_error = torch.zeros((), device=self.device)
        for step in range(FULL_HORIZON):
            noise = torch.randn((n, task.num_actions), device=self.device, generator=self.noise)
            ids = decision_steps == step
            if ids.any():
                for key, value in self.observe_state(obs).items():
                    decision[key][ids] = value[ids]
                decision_alive[ids] = alive[ids]
            handoff = (switch_steps == step) & alive
            if handoff.any():
                actual[handoff] = step
                states = torch.cat((task._target_states, task._humanoid_root_states), dim=-1)
                switch_state[handoff] = states[handoff]
                switched |= handoff

            action = self.recorded_actions[step]
            if switched.any():
                alternate = self.alternate.action(obs, noise)
                if arm == "S" and handoff.any():
                    error = (alternate - self.original.action(obs, noise)).abs().max()
                    sham_error = torch.maximum(sham_error, error)
                action = torch.where(switched[:, None], alternate, action)
            apply = (pulses >= 0) & (pulses <= step) & (step < pulses + PUSH_STEPS)
            if apply.any():
                self.shot(apply)
            raw, _, _, info = player.env_step(player.env, action)
            obs = player.obs_to_torch(raw)["obs"]
            frame = START_FRAME + step
            ref = self.ref[min(frame, self.env.clip_frames - 1)]
            book, root = task._target_states[:, :3], task._humanoid_root_states[:, :3]
            wrist = (task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :] - book[:, None, :]).norm(dim=-1).amin(-1)
            fell = info["terminate"].bool()
            floor = has_lifted & (book[:, 2] < FLOOR)
            alive &= ~fell & ~floor
            has_lifted |= alive & (wrist <= 0.30) & (book[:, 2] >= self.geometry["desk_top"] + 0.05)
            lift = alive & (wrist <= self.env.hold_thr) & (book[:, 2] >= self.env.obj_z0 + 0.5 * self.env.ref_lift)
            error = (book - ref).norm(dim=-1)
            ready = stable_hold(error, wrist, book[:, 2], root[:, 2], alive, self.geometry["desk_top"])
            near = reachable(wrist, book[:, 2], root[:, 2], alive, self.geometry["desk_top"])
            for key, value in zip(TRACE_FIELDS, (book, task._target_states[:, 3:7], wrist, ready, near, alive,
                                                fell, floor, lift, error)):
                trace[key].append(value.clone())

        arrays = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
        for tag, snapshot in (("initial", initial), ("early", decision)):
            arrays.update({f"{tag}_{key}": value.cpu().numpy() for key, value in snapshot.items()})
        arrays.update(early_alive=decision_alive.cpu().numpy(), switch_steps=actual.cpu().numpy(),
                      switch_state=switch_state.cpu().numpy())
        return arrays, float(sham_error)


def score_rows(cases, arm, geometry, arrays, actual=None, rng_offset=1_000_000):
    goal, _, _ = goal_masks(arrays["book"], arrays["rot"], arrays["wrist_d"], arrays["alive"], geometry)
    streak = np.lib.stride_tricks.sliding_window_view(goal, HOLD_STEPS, axis=0).all(axis=-1)
    held = (arrays["wrist_d"] <= 0.30) & (arrays["book"][..., 2] >= geometry["desk_top"] + 0.05)
    rows = []
    for case in cases:
        i = case["env"]
        success = first_event(streak[:, i])
        signal, planned = case["first_unstable_step"], schedule(case, arm)
        death = first_event(~arrays["alive"][:, i])
        handoff = planned if planned is not None and planned < FULL_HORIZON and (death is None or death >= planned) else None
        if actual is not None and int(actual[i]) != (-1 if handoff is None else handoff):
            raise ValueError(f"The recorded switch disagrees with the schedule for {case['episode_id']} {arm}.")
        end = FULL_HORIZON if death is None else death + 1
        floor, fall = (first_event(arrays[key][:end, i]) for key in ("floor", "fell"))
        # A loss is READY_STEPS consecutive frames outside the existing hold criterion after being held.
        loss = None
        if signal is not None and end - signal >= READY_STEPS:
            was_held = np.logical_or.accumulate(held[:end, i] & arrays["alive"][:end, i])
            lost = was_held & ~held[:end, i]
            start = first_event(np.lib.stride_tricks.sliding_window_view(lost[signal:], READY_STEPS).all(axis=-1))
            if start is not None:
                loss = signal + start + READY_STEPS - 1
        events = dict(floor=floor, fall=fall, grip_loss=loss)
        row = dict(case, arm=arm, action_seed=case["seed"] + rng_offset, planned_switch_step=planned,
                   handoff_step=handoff, terminal_success=success is not None,
                   success_step=None if success is None else success + HOLD_STEPS - 1,
                   episode_end_step=death,
                   failed_before_switch=planned is not None and death is not None and death < planned)
        for name, step in events.items():
            row[f"first_{name}_step"] = step
            row[f"{name}_phase"] = (None if step is None or signal is None else
                                   "before_signal" if step < signal else
                                   "after_switch" if handoff is not None and step >= handoff else
                                   "while_waiting" if planned is not None else "without_switch")
        if handoff is not None:
            if actual is None:
                tag = "wait" if arm == "W" else "early"
                book, root = arrays[f"{tag}_book"][i], arrays[f"{tag}_root"][i]
            else:
                book, root = np.split(arrays["switch_state"][i], 2)
            row.update(book_state_at_switch=book.tolist(), root_state_at_switch=root.tolist())
        rows.append(row)
    return rows


def compare_prefix(plan, reference, arrays, rows):
    metrics = {tag: position_drift(extract_state(reference, tag), extract_state(arrays, tag))
               for tag in ("initial", "early")}
    differs = np.zeros_like(arrays["alive"])
    for key in TRACE_FIELDS:
        different = arrays[key] != reference[key]
        differs |= different.reshape(*differs.shape, -1).any(axis=-1)
    for row in rows:
        i = row["env"]
        available = ("initial",) if row["decision_kind"] == "no_decision" else ("initial", "early")
        reasons = []
        for tag in available:
            if tag == "early" and not (arrays["early_alive"][i] and reference["early_alive"][i]):
                reasons.append("decision_not_alive")
            for metric, values in metrics[tag].items():
                value = float(values[i])
                if not np.isfinite(value) or value > plan["matching_limits"][metric]:
                    reasons.append(f"{tag}_{metric}")
        limit = FULL_HORIZON if row["handoff_step"] is None else row["handoff_step"]
        row.update(match_reasons=reasons, matched_at_decision=not reasons,
                   first_prefix_difference_step=first_event(differs[:limit, i]))


def evaluate(out, plan, job):
    seed, arm = job["seed"], job["arm"]
    _, reference = load_source(plan, seed, "fix6")
    cases = [case for case in plan["cases"] if case["seed"] == seed]
    if [case["env"] for case in cases] != list(range(job["groups"])):
        raise ValueError("The cases do not cover the original simulator slot layout.")
    for key, field in (("early_signals", "first_unstable_step"), ("wait_steps", "wait_step"),
                       ("pulse_steps", "impulse_step")):
        if reference[key].tolist() != [-1 if case[field] is None else case[field] for case in cases]:
            raise ValueError(f"The frozen source metadata differs from the recorded {key}.")
    start = time.monotonic()
    iteration = L.load("fix-6")
    install_task(iteration)
    cfg = make_env_config(out, job, plan, iteration, None, plan["geometry"], 0.0)
    if checksum(cfg) != plan["env_sha256"][str(seed)]:
        raise ValueError("The environment config differs from the source Fix6 slots.")
    env = RO.Env("fix-6", job["groups"], horizon=FULL_HORIZON, start_frame=START_FRAME, seed=seed,
                 first_checkpoint=plan["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    # Pass the original arm names to preserve the policy and checkpoint setup in TimingRun.
    with env.torch.inference_mode():
        timing_job = dict(job, arm="sham" if arm == "S" else "early", split="test", cell="transfer")
        run = DelayRun(env, plan, timing_job, reference, plan["design"]["recipes"])
        if arm == LEGACY_D0:
            arrays, sham_error = run.run()
        else:
            arrays, sham_error = run.run_branch(cases, arm)
    if sham_error > 1e-6:
        raise RuntimeError(f"The same-input Fix6 action changed by {sham_error}.")
    rows = score_rows(cases, arm, run.geometry, arrays, arrays.get("switch_steps"), plan["rng_offset"])
    if arm == LEGACY_D0:
        # Run the original scorer against the exact same trajectory as the new scorer.
        legacy_rows = run.score(arrays)
        if any(row["terminal_success"] != legacy_row["terminal_success"]
               or row["planned_switch_step"] != legacy_row["switch_step"]
               for row, legacy_row in zip(rows, legacy_rows)):
            raise ValueError("Stage 2 and the original scorer disagree on the same trace.")
    compare_prefix(plan, reference, arrays, rows)
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, {key: arrays[key] for key in (*TRACE_FIELDS, "switch_state", "switch_steps") if key in arrays})
    atomic_json(out / f"{job['name']}.json", dict(job=job, rows=rows, trace_sha256=checksum(trace),
                source_sha256=plan["baselines"][str(seed)]["fix6"]["trace_sha256"],
                control_dt_s=float(env.task.dt), sham_error=sham_error, elapsed_seconds=time.monotonic() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("job")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.job)
    if job["arm"] not in (*ARMS, LEGACY_D0):
        raise ValueError(f"Unknown arm {job['arm']}.")
    evaluate(args.out, plan, job)


if __name__ == "__main__":
    main()
