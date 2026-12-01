"""Replay original Fix6 failures and hand them to B at a frozen step before the original hold loss."""
import argparse
import json
from pathlib import Path

import numpy as np

from confirm_config import FULL_HORIZON, atomic_json, checksum
from confirm_sim import BranchRun, make_env, source_data
from delay_sim import TRACE_FIELDS
from loss_lead_config import KEPT_WINDOW, LEADS, WINDOW, loss_onset, raw_held
from smoke_sim import first_event
from timing_protocol import PUSH_STEPS
from timing_sim import HOLD_STEPS, atomic_npz, goal_masks


class LeadRun(BranchRun):
    """Record every applied action, force step, B output and the input B sees at selected steps."""

    def __init__(self, env, plan, job, trace, captures):
        super().__init__(env, plan, dict(job, arm="early"), trace, plan["design"]["recipes"])
        torch, n = self.torch, env.num_envs
        self.slots = torch.as_tensor(job["slots"], device=self.device)
        self.captures = captures
        self.step = 0
        self.applied = torch.zeros((FULL_HORIZON, len(job["slots"]), self.task.num_actions), device=self.device)
        self.b_output = torch.full_like(self.applied, float("nan"))
        self.force_steps = torch.zeros((FULL_HORIZON, n), device=self.device, dtype=torch.bool)
        self.obs = {}
        self.history = {}
        self.input_mismatch = 0.0

    def shot(self, mask):
        self.force_steps[self.step].copy_(mask)
        return super().shot(mask)

    def branch(self, cases, arm):
        player, task = self.player, self.task
        env_step, policy = player.env_step, self.alternate.action

        def tapped_policy(obs, noise):
            action = policy(obs, noise)
            self.b_output[self.step] = action[self.slots]
            self.input_mismatch = max(self.input_mismatch, float((obs - task.obs_buf).abs().max()))
            return action

        def tapped_step(env, action):
            for slot in self.captures.get(self.step, ()):
                self.obs[(slot, self.step)] = task.obs_buf[slot].clone()
                self.history[(slot, self.step)] = task._hist_obs_batch[slot].clone()
            self.applied[self.step] = action[self.slots]
            self.step += 1
            return env_step(env, action)

        player.env_step, self.alternate.action = tapped_step, tapped_policy
        try:
            arrays, _ = self.run_branch(cases, arm)
        finally:
            player.env_step, self.alternate.action = env_step, policy
        if self.step != FULL_HORIZON:
            raise RuntimeError("The rollout did not cover the frozen horizon.")
        return arrays


def obs_groups(task, label_dim):
    width = int(task.obs_buf.shape[1])
    humanoid = int(task._compute_humanoid_obs().shape[1])
    contact = 3 * len(task._contact_body_ids)
    return dict(body=(0, humanoid - contact), contact=(humanoid - contact, humanoid),
                object=(humanoid, width - 9 - label_dim), label=(width - 9 - label_dim, width - 9),
                hist3=(width - 9, width - 6), phase=(width - 6, width))


def phase(step, pulse):
    return "before" if step < pulse else "during" if step < pulse + PUSH_STEPS else "after"


def metrics(arrays, geometry, column, state, switch):
    """Outcomes before death + 1. Measurement starts where any arm can first differ from the original."""
    pulse, loss = state["pulse_step"], state["loss_step"]
    alive = arrays["alive"][:, column]
    death = first_event(~alive)
    end = FULL_HORIZON if death is None else death + 1
    goal, carry, _ = goal_masks(arrays["book"][:end, column], arrays["rot"][:end, column],
                                arrays["wrist_d"][:end, column], alive[:end], geometry)
    streak = first_event(np.lib.stride_tricks.sliding_window_view(goal, HOLD_STEPS).all(axis=-1)) \
        if end >= HOLD_STEPS else None
    held = raw_held(arrays, column, geometry["desk_top"])[:end]
    start = min(pulse, loss - max(LEADS))
    window_loss = loss_onset(held, pulse, end, min(pulse + PUSH_STEPS + WINDOW, FULL_HORIZON))
    any_loss = loss_onset(held, pulse, end)
    distance = np.linalg.norm(arrays["book"][start:end, column] - np.asarray(geometry["endpoint"]), axis=-1)
    distance = distance[held[start:]]
    best = float(distance.min()) if len(distance) else None
    floor, fall = (first_event(arrays[key][:end, column]) for key in ("floor", "fell"))
    return dict(terminal_success=streak is not None,
                success_step=None if streak is None else int(streak + HOLD_STEPS - 1),
                end_step=death, floor_step=floor, fall_step=fall, floor=floor is not None, fall=fall is not None,
                loss_in_window_step=window_loss, loss_step_any=any_loss,
                loss_delay=None if any_loss is None else any_loss - loss,
                kept_hold=any_loss is None or any_loss >= loss + KEPT_WINDOW,
                min_endpoint_distance_held=best, reached_endpoint=best is not None and best <= .10,
                goal_steps=int(goal[start:].sum()), carry_steps=int(carry[start:].sum()),
                b_steps=None if switch is None else end - switch)


def evaluate(out, plan, job):
    source_receipt, source = source_data(Path(plan["source"]), job["seed"])
    if source_receipt["trace_sha256"] != job["source_sha256"]:
        raise ValueError("Original Fix6 recording changed.")
    states = {state["env"]: state for state in plan["states"] if state["seed"] == job["seed"]}
    if sorted(states) != job["slots"]:
        raise ValueError("Job slots differ from the frozen states.")
    arm = job["arm"]
    planned = {slot: None if arm == "F" else state["switch_steps"][arm] for slot, state in states.items()}
    cases = []
    for case in source_receipt["cases"]:
        slot = case["env"]
        if slot not in states or arm in ("F", "D0"):
            cases.append(case if slot in states else dict(case, first_unstable_step=None, wait_step=None))
        else:
            cases.append(dict(case, first_unstable_step=planned[slot], wait_step=None))
    if arm == "F":
        steps = [(slot, step) for slot, state in states.items() for name, step in state["switch_steps"].items()
                 if step is not None and name in plan["arms"]]
    else:
        steps = [(slot, step) for slot, step in planned.items() if step is not None]
    captures = {}
    for slot, step in steps:
        captures.setdefault(step, set()).add(slot)

    env = make_env(out, plan, job)
    torch = env.torch
    with torch.inference_mode():
        run = LeadRun(env, plan, job, source, captures)
        run.noise.manual_seed(job["action_seed"])
        arrays = run.branch(cases, "F" if arm == "F" else "D0")
        label_dim = int(run.task.hoi_data_label_batch.shape[1])
        groups = obs_groups(run.task, label_dim)
        applied, b_output = run.applied.cpu().numpy(), run.b_output.cpu().numpy()
        force_steps = run.force_steps.cpu().numpy()
        captured = {key: value.cpu().numpy() for key, value in run.obs.items()}
        history = {key: value.cpu().numpy() for key, value in run.history.items()}
        force_tensor_matches = bool(np.array_equal(run.force.cpu().numpy(), source["force"]))
        input_mismatch = run.input_mismatch
        rms = run.alternate.normalizer
        scale = (rms.running_var.float() + rms.epsilon).sqrt().cpu().numpy()

    steps_axis = np.arange(FULL_HORIZON)[:, None]
    pulses = source["pulse_steps"][None, :]
    expected_force = (pulses >= 0) & (steps_axis >= pulses) & (steps_axis < pulses + PUSH_STEPS)
    checks = dict(force_steps_match=bool(np.array_equal(force_steps, expected_force)),
                  force_values_match=force_tensor_matches, policy_input_is_obs_buf_max_diff=input_mismatch,
                  outside_cohort_switches=int(sum(arrays["switch_steps"][slot] != -1
                                                  for slot in range(len(arrays["switch_steps"]))
                                                  if slot not in states)))
    if arm == "F":
        differs = np.zeros(arrays["alive"].shape[1], dtype=bool)
        for key in TRACE_FIELDS:
            differs |= (arrays[key] != source[key]).reshape(FULL_HORIZON, len(differs), -1).any(axis=(0, 2))
        checks["full_trace_differing_slots"] = int(differs.sum())
    reference = None
    if arm != "F":
        reference_receipt = json.loads((out / f"seed_{job['seed']}_F.json").read_text())
        path = out / reference_receipt["snapshot"]
        if checksum(path) != reference_receipt["snapshot_sha256"]:
            raise ValueError("The F snapshot changed.")
        with np.load(path) as stored:
            reference = {(int(s), int(t)): (stored["obs"][i], stored["history"][i])
                         for i, (s, t) in enumerate(zip(stored["slot"], stored["step"]))}

    rows = []
    for column, slot in enumerate(job["slots"]):
        state, step = states[slot], planned[slot]
        actual = int(arrays["switch_steps"][slot])
        source_death = first_event(~source["alive"][:, slot])
        if step is None or actual == -1:
            if step is not None and not (source_death is not None and source_death < step):
                raise ValueError(f"Missing switch for {state['episode_id']} {arm}.")
            switch = None
        else:
            if actual != step:
                raise ValueError(f"Switch step differs for {state['episode_id']} {arm}.")
            switch = step
        limit = FULL_HORIZON if switch is None else switch
        recorded = source["actions"][:, slot]
        action_ok = bool(np.array_equal(applied[:limit, column], recorded[:limit]))
        if switch is not None:
            action_ok &= bool(np.array_equal(applied[switch:, column], b_output[switch:, column]))
        differs = np.zeros(FULL_HORIZON, dtype=bool)
        for key in TRACE_FIELDS:
            differs |= (arrays[key][:, slot] != source[key][:, slot]).reshape(FULL_HORIZON, -1).any(axis=1)
        row = dict(episode_id=state["episode_id"], seed=job["seed"], env=slot, arm=arm, repeat=job["repeat"],
                   action_seed=job["action_seed"], condition=state["condition"], delta_v=state["delta_v"],
                   direction_deg=state["direction_deg"], decision_kind=state["decision_kind"],
                   pulse_step=state["pulse_step"], loss_step=state["loss_step"], planned_switch_step=step,
                   switch_step=switch, lead=None if step is None else state["loss_step"] - step,
                   switch_phase=None if step is None else phase(step, state["pulse_step"]),
                   failed_before_switch=step is not None and switch is None, actions_match=action_ok,
                   prefix_first_difference_step=first_event(differs[:limit]),
                   post_switch_first_difference_step=None if switch is None else
                   (lambda found: None if found is None else switch + found)(first_event(differs[switch:])))
        row.update(metrics(arrays, plan["geometry"], slot, state, switch))
        if reference is not None and switch is not None:
            ref_obs, ref_history = reference[(slot, switch)]
            obs = captured[(slot, switch)]
            for name, (lo, hi) in groups.items():
                gap = np.abs(obs[lo:hi] - ref_obs[lo:hi])
                row[f"obs_diff_{name}"] = float(gap.max())
                row[f"obs_zdiff_{name}"] = float((gap / scale[lo:hi]).max())
            row["history_diff"] = float(np.abs(history[(slot, switch)] - ref_history).max())
        rows.append(row)

    receipt = dict(job=job, rows=rows, checks=checks, obs_groups=groups)
    path = out / f"{job['name']}.npz"
    atomic_npz(path, {key: arrays[key][:, job["slots"]] for key in TRACE_FIELDS})
    receipt.update(trace=path.name, trace_sha256=checksum(path))
    if arm == "F":
        keys = sorted(captured)
        snapshot = out / f"{job['name']}_snapshot.npz"
        atomic_npz(snapshot, dict(slot=np.array([k[0] for k in keys]), step=np.array([k[1] for k in keys]),
                                  obs=np.stack([captured[k] for k in keys]),
                                  history=np.stack([history[k] for k in keys])))
        receipt.update(snapshot=snapshot.name, snapshot_sha256=checksum(snapshot))
    atomic_json(out / f"{job['name']}.json", receipt)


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
