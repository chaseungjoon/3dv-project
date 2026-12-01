"""One Isaac Gym simulation per process for the B switching-interface check."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from interface_config import (ACTION_SEED_OFFSET, CAPTURE_STAGE, FIXED_STAGES, FLOOR, FULL_HORIZON, HOLD_STEPS,
                              READY_STEPS, START_FRAME, START_MAX, START_MIN, TRAIN_HORIZON,
                              atomic_json, atomic_npz, checksum)
from protocol import stable_hold
from simulate import Policy, install_task, make_env_config, L, RO, TASK_NAME, end_streak, goal_masks


TRACE_FIELDS = ("book", "rot", "wrist_d", "alive", "fell", "floor", "held", "stable")


def finite(value):
    """JSON receipts reject non-finite floats: NaN marks a slot without a value, inf stays readable."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None if np.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def first_event(mask):
    steps = np.flatnonzero(mask)
    return int(steps[0]) if len(steps) else None


def make_env(out, plan, job, bank):
    iteration = L.load("fix-6")
    install_task(iteration)
    geometry = plan["bank_geometry"] if bank else plan["geometry"]
    cfg = make_env_config(out, job, plan, iteration, plan["bank"] if bank else None, geometry, 0.0)
    digest = checksum(cfg)
    if (digest != plan["donor_bank_env_sha256"]) if bank else (digest not in plan["env_sha256"]):
        raise ValueError(f"{job['name']}: environment settings differ from the original B evaluation or switching runs.")
    if bank:
        checkpoint = plan["checkpoints"]["terminal" if job["path"] == "rollout" and job["arm"] == "B" else "fix6"]
        count, horizon, seed = None, TRAIN_HORIZON, job["seeds"][0]
        with np.load(plan["bank"], allow_pickle=False) as data:
            count = len(data["frame"])
    else:
        checkpoint, count, horizon, seed = plan["checkpoints"]["fix6"], job["groups"], FULL_HORIZON, job["seed"]
    env = RO.Env("fix-6", count, start_frame=START_FRAME, horizon=horizon, seed=seed, first_checkpoint=checkpoint,
                 overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    return env, checkpoint, digest


class ActionTap:
    """Record the action passed to the simulator and the tensor that reaches the PD targets."""

    def __init__(self, env, horizon):
        torch, task, player = env.torch, env.task, env.player
        shape = (horizon, env.num_envs, task.num_actions)
        self.passed = torch.zeros(shape, device=task.device)
        self.used = torch.zeros(shape, device=task.device)
        self.calls = 0
        self.task = task
        inner = player.env_step

        def step(player_env, action):
            result = inner(player_env, action)
            if self.calls < horizon:
                self.passed[self.calls].copy_(action)
                self.used[self.calls].copy_(task.actions)
            self.calls += 1
            return result

        player.env_step = step


def interface_settings(env):
    task, player = env.task, env.player
    cfg = task.cfg["env"]
    low, high = player.actions_low, player.actions_high
    return dict(
        obs_dim=int(task.obs_buf.shape[1]), label_dim=int(task.hoi_data_label_batch.shape[1]),
        num_actions=int(task.num_actions), history_length=int(task.history_length),
        history_row=int(task._hist_obs_batch.shape[2]), history_layout_fix=bool(cfg.get("histLayoutFix", False)),
        clip_length=int(env.clip_frames), control_dt_s=float(task.dt),
        control_frequency_inv=int(task.control_freq_inv), sim_dt_s=float(task.sim_params.dt),
        pd_control=bool(task._pd_control), power_scale=float(task.power_scale),
        player_clip_actions=bool(player.clip_actions), actions_low=[float(low.min()), float(low.max())],
        actions_high=[float(high.min()), float(high.max())], env_clip_actions=float(player.env.clip_actions),
        env_clip_obs=float(player.env.clip_obs), normalize_input=bool(player.normalize_input),
        rnn=bool(player.is_rnn), action_randomization=bool(task.dr_randomizations.get("actions")),
        observation_randomization=bool(task.dr_randomizations.get("observations")),
    )


def normalizer_summary(fix6, terminal):
    a, b = fix6.normalizer, terminal.normalizer
    scale = (a.running_var.float() + a.epsilon).sqrt()
    shift = ((b.running_mean - a.running_mean).float() / scale).abs()
    ratio = ((b.running_var.float() + b.epsilon) / (a.running_var.float() + a.epsilon)).sqrt()
    return dict(fix6_count=float(a.count), terminal_count=float(b.count), epsilon=float(a.epsilon),
                mean_shift_in_fix6_sd=dict(median=float(shift.median()), max=float(shift.max())),
                sd_ratio_terminal_over_fix6=dict(min=float(ratio.min()), median=float(ratio.median()),
                                                 max=float(ratio.max())))


def probe(policy, obs, noise, label_dim):
    """Normalized-input range and action saturation for one policy on the same observation."""
    rms = policy.normalizer
    z = ((obs - rms.running_mean.float()) / (rms.running_var.float() + rms.epsilon).sqrt()).abs()
    width = obs.shape[1]
    cut = width - 9 - label_dim
    groups = dict(state=slice(0, cut), label=slice(cut, width - 9), history=slice(width - 9, width - 6),
                  phase=slice(width - 6, width))
    out = {}
    for name, part in groups.items():
        out[f"z_mean_{name}"] = z[:, part].mean(1)
        out[f"z_max_{name}"] = z[:, part].amax(1)
        out[f"z_over5_{name}"] = (z[:, part] > 5).float().mean(1)
    mu, logstd = policy.model.a2c_network.eval_actor(policy.normalizer(obs))
    sigma = logstd.exp().expand_as(mu)
    sample = mu + sigma * noise
    out.update(mu_abs=mu.abs().mean(1), mu_over1=(mu.abs() > 1).float().mean(1),
               sample_over1=(sample.abs() > 1).float().mean(1), sigma=sigma.mean(1))
    return out


def seed_all(torch, seed):
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)


def bank_rows(trace, geometry, bank, seed):
    obj, rot, wrist, alive = trace["obj"], trace["obj_rot"], trace["wrist_d"], trace["alive"]
    valid = np.logical_and.accumulate(alive & (obj[..., 2] >= 0.15), axis=0)
    functional, carry, _ = goal_masks(obj, rot, wrist, valid, geometry)
    delta = np.linalg.norm(obj - np.asarray(geometry["endpoint"]), axis=-1)
    held = (wrist <= 0.30) & (obj[..., 2] >= geometry["desk_top"] + 0.05)
    strict, carried = end_streak(functional, HOLD_STEPS), end_streak(carry, 5)
    reached = (held & valid & (delta <= 0.10)).any(axis=0)
    return [dict(env=e, seed=seed, terminal_success=bool(strict[e]), carry=bool(carried[e]),
                 position_reached=bool(reached[e]), fell=bool(trace["fall_t"][e] >= 0),
                 snapshot_seed=int(bank["seed"][e]), snapshot_env=int(bank["env_id"][e]),
                 snapshot_phase=int(bank["frame"][e])) for e in range(obj.shape[1])]


def policy_rollout(env, policy, seed):
    """The same per-step bookkeeping as rollout.Env.rollout, with the switching-runtime Policy wrapper."""
    torch, task, player = env.torch, env.task, env.player
    seed_all(torch, seed)
    generator = torch.Generator(device=task.device).manual_seed(seed + ACTION_SEED_OFFSET)
    obs = player.env_reset()["obs"]
    player.get_batch_size(obs, 1)
    first_obs = obs.clone()
    n = env.num_envs
    alive = torch.ones(n, dtype=torch.bool, device=task.device)
    fall_t = torch.full((n,), -1, dtype=torch.long, device=task.device)
    keys = ("obj", "obj_rot", "wrist_d", "alive")
    trace = {key: [] for key in keys}
    for t in range(env.horizon):
        noise = torch.randn((n, task.num_actions), device=task.device, generator=generator)
        if t == 0:
            first_noise = noise.clone()
        action = policy.action(obs, noise)
        raw, _, done, info = player.env_step(player.env, action)
        obs = player.obs_to_torch(raw)["obs"]
        book = task._target_states[:, :3].clone()
        wrists = task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :]
        fell = info["terminate"].bool() & alive
        fall_t[fell] = t
        for key, value in zip(keys, (book, task._target_states[:, 3:7].clone(),
                                     (wrists - book[:, None, :]).norm(dim=-1).amin(-1), alive & ~fell)):
            trace[key].append(value)
        alive = alive & ~fell & ~(done.to(task.device).bool() & (t < env.horizon - 1))
    out = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
    out["fall_t"] = fall_t.cpu().numpy()
    return out, first_obs, first_noise


def evaluate_bank(out, plan, job):
    env, checkpoint, env_digest = make_env(out, plan, job, bank=True)
    torch, task = env.torch, env.task
    with np.load(plan["bank"], allow_pickle=False) as data:
        bank = {key: data[key] for key in ("seed", "env_id", "frame", "obs")}
    rows, restores, interface = [], [], dict(settings=interface_settings(env))
    label_dim = interface["settings"]["label_dim"]
    interface["settings"]["obs_groups"] = {name: list(span) for name, span in obs_groups(task, label_dim).items()}
    tap = ActionTap(env, TRAIN_HORIZON * len(job["seeds"]))
    with torch.inference_mode():
        if job["path"] == "policy":
            fix6 = Policy(env, plan["checkpoints"]["fix6"], original=True)
            terminal = Policy(env, plan["checkpoints"]["terminal"])
            policy = fix6 if job["arm"] == "fix6" else terminal
            counts = [float(p.normalizer.count) for p in (fix6, terminal)]
            interface["normalizer"] = normalizer_summary(fix6, terminal)
        for seed in job["seeds"]:
            start = tap.calls
            if job["path"] == "rollout":
                trace, _ = env.rollout(checkpoint, seed)
            else:
                trace, first_obs, first_noise = policy_rollout(env, policy, seed)
                bank_obs = torch.as_tensor(bank["obs"], device=task.device)
                if seed == job["seeds"][0]:
                    interface["bank_probe"] = {
                        name: {key: value.cpu().numpy().tolist() for key, value in
                               probe(p, first_obs, first_noise, label_dim).items()}
                        for name, p in (("fix6", fix6), ("terminal", terminal))}
                    interface["restored_obs_max_error"] = float((first_obs - bank_obs).abs().max())
                    phase = first_obs[:, -6:]
                    interface["phase_max_error"] = float((phase - torch.as_tensor(
                        bank["frame"], device=task.device)[:, None] / env.clip_frames).abs().max())
            if tap.calls - start != TRAIN_HORIZON:
                raise RuntimeError(f"Expected {TRAIN_HORIZON} simulator steps, observed {tap.calls - start}.")
            restore = task._last_restore
            if not restore:
                raise RuntimeError("The post-grasp states were not restored.")
            restores.append(dict(seed=seed, restore_error=restore))
            seed_rows = bank_rows(trace, plan["bank_geometry"], bank, seed)
            rows.extend(seed_rows)
            print(f"[interface] {job['name']} seed {seed}: success "
                  f"{sum(r['terminal_success'] for r in seed_rows)}/{len(seed_rows)}", flush=True)
        if job["path"] == "policy":
            interface["normalizer_count_unchanged"] = counts == [float(p.normalizer.count) for p in (fix6, terminal)]
        clipped = tap.passed.clamp(-player_clip(env), player_clip(env))
        interface["used_equals_clamped_passed_max"] = float((tap.used - clipped).abs().max())
        interface["passed_over_env_clip_fraction"] = float((tap.passed.abs() > player_clip(env)).float().mean())
        interface["simulator_steps"] = tap.calls
    return dict(rows=rows, restore_checks=restores, checkpoint=checkpoint, env_sha256=env_digest,
                interface=interface)


def player_clip(env):
    return float(env.player.env.clip_actions)


class RuntimeRun:
    """Run Fix6 closed loop from a normal start; branches switch at their own assigned step."""

    def __init__(self, env, plan, job):
        self.env, self.torch, self.task, self.player = env, env.torch, env.task, env.player
        self.plan, self.job = plan, job
        self.device = self.task.device
        self.geometry = plan["geometry"]
        self.original = Policy(env, plan["checkpoints"]["fix6"], original=True)
        self.alternate = None
        if job["kind"] == "branch":
            self.alternate = Policy(env, plan["checkpoints"]["fix6" if job["arm"] == "S" else "terminal"])
        self.ref = self.torch.as_tensor(env.ref_obj_path, dtype=self.torch.float32, device=self.device)
        self.noise = self.torch.Generator(device=self.device).manual_seed(job["seed"] + ACTION_SEED_OFFSET)
        self.label_dim = int(self.task.hoi_data_label_batch.shape[1])

    def snapshot(self, obs):
        task = self.task
        return dict(book=task._target_states, root=task._humanoid_root_states, dof_pos=task._dof_pos,
                    dof_vel=task._dof_vel, history=task._hist_obs_batch, obs=obs)

    def run(self, tap):
        torch, task, player = self.torch, self.task, self.player
        n, seed = self.env.num_envs, self.job["seed"]
        switching = self.alternate is not None
        seed_all(torch, seed)
        obs = player.env_reset()["obs"]
        player.get_batch_size(obs, 1)
        geometry = self.geometry
        alive = torch.ones(n, dtype=torch.bool, device=self.device)
        has_lifted = torch.zeros_like(alive)
        streak = torch.zeros(n, dtype=torch.long, device=self.device)
        desired = torch.as_tensor(self.plan["capture_desired"][str(seed)], device=self.device)
        layout = self.plan["layouts"][str(seed)]
        is_capture = torch.tensor([stage == CAPTURE_STAGE for stage in layout], device=self.device)
        fixed = torch.tensor([FIXED_STAGES.get(stage, -1) for stage in layout], device=self.device)
        capture_steps = torch.full((n,), -1, dtype=torch.long, device=self.device)
        initial = {key: value.clone() for key, value in self.snapshot(obs).items()}
        at_switch = {key: torch.zeros_like(value) for key, value in initial.items()}
        actual = torch.full((n,), -1, dtype=torch.long, device=self.device)
        switched = torch.zeros_like(alive)
        intended = torch.zeros((FULL_HORIZON, n, task.num_actions), device=self.device)
        alternate_used = torch.zeros((FULL_HORIZON, n), dtype=torch.bool, device=self.device)
        probes = {}
        checks = dict(sham_max_difference=0.0, history_fifo_max_error=0.0)
        jumps = torch.full((n,), float("nan"), device=self.device)
        fix6_calls = torch.zeros(n, dtype=torch.long, device=self.device)
        alternate_calls = torch.zeros(n, dtype=torch.long, device=self.device)
        trace = {key: [] for key in TRACE_FIELDS}
        for step in range(FULL_HORIZON):
            noise = torch.randn((n, task.num_actions), device=self.device, generator=self.noise)
            # The capture stage follows B's bank rule on this run's own trajectory.
            planned = torch.where(is_capture, capture_steps, fixed)
            handoff = (planned == step) & alive
            if handoff.any():
                actual[handoff] = step
                for key, value in self.snapshot(obs).items():
                    at_switch[key][handoff] = value[handoff]
            fix6 = self.original.action(obs, noise)
            action = fix6
            if switching:
                if handoff.any():
                    for name, policy in (("fix6", self.original), ("next", self.alternate)):
                        for key, value in probe(policy, obs, noise, self.label_dim).items():
                            probes.setdefault(f"{name}_{key}", torch.full((n,), float("nan"), device=self.device))
                            probes[f"{name}_{key}"][handoff] = value[handoff]
                switched |= handoff
                if switched.any():
                    alternate = self.alternate.action(obs, noise)
                    if handoff.any():
                        if self.job["arm"] == "S":
                            checks["sham_max_difference"] = max(
                                checks["sham_max_difference"], float((alternate[handoff] - fix6[handoff]).abs().max()))
                        jumps[handoff] = (alternate[handoff] - fix6[handoff]).abs().mean(1)
                    action = torch.where(switched[:, None], alternate, fix6)
                    alternate_used[step] = switched
            fix6_calls += ~switched
            alternate_calls += switched
            intended[step] = action
            history = task._hist_obs_batch.clone()
            raw, _, _, info = player.env_step(player.env, action)
            obs = player.obs_to_torch(raw)["obs"]
            checks["history_fifo_max_error"] = max(checks["history_fifo_max_error"], float(
                (task._hist_obs_batch[:, :-1] - history[:, 1:]).abs().max()))
            frame = START_FRAME + step
            ref = self.ref[min(frame, self.env.clip_frames - 1)]
            book, root = task._target_states[:, :3], task._humanoid_root_states[:, :3]
            wrist = (task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :] - book[:, None, :]).norm(dim=-1).amin(-1)
            fell = info["terminate"].bool()
            floor = has_lifted & (book[:, 2] < FLOOR)
            alive &= ~fell & ~floor
            held = alive & (wrist <= 0.30) & (book[:, 2] >= geometry["desk_top"] + 0.05)
            has_lifted |= held
            ready = stable_hold((book - ref).norm(dim=-1), wrist, book[:, 2], root[:, 2], alive, geometry["desk_top"])
            if START_MIN - 2 <= frame <= START_MAX:
                # The snapshot-bank rule of B: three eligible steps and a frame at or after the drawn one.
                streak = torch.where(ready, streak + 1, 0)
                take = (streak >= READY_STEPS) & (frame >= desired) & (capture_steps < 0)
                capture_steps[take] = step + 1
            for key, value in zip(TRACE_FIELDS, (book, task._target_states[:, 3:7], wrist, alive, fell, floor,
                                                held, ready)):
                trace[key].append(value.clone())

        arrays = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
        arrays.update({f"initial_{key}": value.cpu().numpy() for key, value in initial.items()})
        arrays.update({f"switch_{key}": value.cpu().numpy() for key, value in at_switch.items()})
        arrays.update(switch_steps=actual.cpu().numpy(), capture_steps=capture_steps.cpu().numpy())
        steps = torch.arange(FULL_HORIZON, device=self.device)[:, None]
        after = (actual[None] >= 0) & (steps >= actual[None]) if switching else torch.zeros_like(alternate_used)
        clip = float(player.env.clip_actions)
        # tap.used is the action tensor the task turned into PD targets after the vector-env clamp.
        chosen = (tap.used - intended.clamp(-clip, clip)).abs().amax(-1)
        expected = torch.where(actual >= 0, FULL_HORIZON - actual, 0) if switching else torch.zeros_like(actual)
        checks.update(
            next_policy_only_after_switch=bool(torch.equal(after, alternate_used)),
            applied_equals_chosen_max_difference=float(chosen.max()),
            used_equals_clamped_passed_max=float((tap.used - tap.passed.clamp(-clip, clip)).abs().max()),
            passed_over_env_clip_fraction=float((tap.passed.abs() > clip).float().mean()),
            simulator_steps=tap.calls,
            policy_calls_match_applied_steps=bool(torch.equal(alternate_calls, expected)
                                                  and torch.equal(fix6_calls, FULL_HORIZON - expected)),
        )
        per_slot = dict(
            fix6_calls=fix6_calls.cpu().numpy().tolist(), next_calls=alternate_calls.cpu().numpy().tolist(),
            action_jump=jumps.cpu().numpy().tolist(),
            switch_phase=at_switch["obs"][:, -1].cpu().numpy().tolist(),
            probes={key: value.cpu().numpy().tolist() for key, value in probes.items()},
        )
        return arrays, dict(checks=checks, per_slot=per_slot)


def score(plan, job, arrays, switch_steps, layout):
    geometry = plan["geometry"]
    goal, carry, _ = goal_masks(arrays["book"], arrays["rot"], arrays["wrist_d"], arrays["alive"], geometry)
    streak = np.lib.stride_tricks.sliding_window_view(goal, HOLD_STEPS, axis=0).all(axis=-1)
    held, alive = arrays["held"], arrays["alive"]
    dist = np.linalg.norm(arrays["book"] - np.asarray(geometry["endpoint"]), axis=-1)
    rows = []
    for i, switch in enumerate(switch_steps):
        death = first_event(~alive[:, i])
        end = FULL_HORIZON if death is None else death + 1
        begin = None if switch < 0 else int(switch)
        alive_at_switch = begin is not None and (begin == 0 or bool(alive[begin - 1, i]))
        success = first_event(streak[:, i])
        row = dict(seed=job["seed"], env=i, arm=job["arm"], stage=layout[i], switch_step=begin,
                   switch_frame=None if begin is None else START_FRAME + begin - 1,
                   alive_at_switch=alive_at_switch, terminal_success=success is not None,
                   success_step=None if success is None else success + HOLD_STEPS - 1, episode_end_step=death,
                   first_fall_step=first_event(arrays["fell"][:end, i]),
                   first_floor_step=first_event(arrays["floor"][:end, i]),
                   held_at_switch=None if not alive_at_switch else bool(begin > 0 and held[begin - 1, i]))
        if alive_at_switch:
            window = streak[begin:, i]
            started = first_event(window)
            row.update(
                success_before_switch=success is not None and success < begin,
                success_after_switch=started is not None,
                success_within_112=started is not None and started + HOLD_STEPS - 1 < TRAIN_HORIZON,
                fall_after_switch=bool(arrays["fell"][begin:end, i].any()),
                floor_after_switch=bool(arrays["floor"][begin:end, i].any()),
                end_within_112=death is not None and death < begin + TRAIN_HORIZON,
                carry_after_switch=bool(end_streak(carry[begin:end, i], 5)),
                reached_after_switch=bool((held[begin:end, i] & (dist[begin:end, i] <= 0.10)).any()),
                steps_alive_after_switch=end - begin if death is not None else FULL_HORIZON - begin,
            )
            was_held = np.logical_or.accumulate(held[:end, i])
            lost = was_held & ~held[:end, i]
            if end - begin >= READY_STEPS:
                start = first_event(np.lib.stride_tricks.sliding_window_view(lost[begin:], READY_STEPS).all(-1))
                row["grip_loss_after_switch"] = start is not None
            else:
                row["grip_loss_after_switch"] = False
        rows.append(row)
    return rows


def quaternion_angle(a, b):
    dot = np.abs((a * b).sum(-1)) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-10)
    return 2 * np.arccos(dot.clip(0, 1))


def pairing_errors(source, arrays, tag, groups):
    """Distances between two runs of the same slot, in the units of the switching matching limits."""
    get = lambda key: (source[f"{tag}_{key}"].astype(np.float64), arrays[f"{tag}_{key}"].astype(np.float64))
    errors = {}
    for name in ("book", "root"):
        a, b = get(name)
        errors[f"{name}_m"] = np.linalg.norm(a[:, :3] - b[:, :3], axis=-1)
        errors[f"{name}_rotation_rad"] = quaternion_angle(a[:, 3:7], b[:, 3:7])
        errors[f"{name}_speed_m_s"] = np.linalg.norm(a[:, 7:10] - b[:, 7:10], axis=-1)
        errors[f"{name}_angular_speed_rad_s"] = np.linalg.norm(a[:, 10:13] - b[:, 10:13], axis=-1)
    for key, name in (("dof_pos", "dof_rms_rad"), ("dof_vel", "dof_speed_rms_rad_s"), ("history", "history_rms")):
        a, b = get(key)
        errors[name] = np.sqrt(((a - b) ** 2).reshape(len(a), -1).mean(1))
    a, b = get("obs")
    for name, (begin, end) in groups.items():
        errors[f"obs_{name}_max"] = np.abs(a[:, begin:end] - b[:, begin:end]).max(1)
    a, b = get("book")
    exact = np.abs(a - b).reshape(len(a), -1).max(1) == 0
    for key in ("root", "dof_pos", "dof_vel", "history"):
        a, b = get(key)
        exact &= np.abs(a - b).reshape(len(a), -1).max(1) == 0
    errors["physics_identical"] = exact
    return errors


def obs_groups(task, label_dim):
    width = int(task.obs_buf.shape[1])
    humanoid = int(task._compute_humanoid_obs().shape[1])
    contact = 3 * len(task._contact_body_ids)
    return dict(body=(0, humanoid - contact), contact=(humanoid - contact, humanoid),
                object=(humanoid, width - 9 - label_dim), label=(width - 9 - label_dim, width - 9),
                history=(width - 9, width - 6), phase=(width - 6, width))


def evaluate_runtime(out, plan, job):
    env, _, env_digest = make_env(out, plan, job, bank=False)
    torch = env.torch
    source, source_sha = None, None
    if job["kind"] == "branch":
        receipt = json.loads((out / f"seed_{job['seed']}_F.json").read_text())
        path = out / receipt["trace"]
        source_sha = checksum(path)
        if source_sha != receipt["trace_sha256"]:
            raise RuntimeError("The Fix6 reference run changed.")
        with np.load(path, allow_pickle=False) as data:
            source = {key: data[key] for key in data.files}
    tap = ActionTap(env, FULL_HORIZON)
    with torch.inference_mode():
        run = RuntimeRun(env, plan, job)
        settings = interface_settings(env)
        groups = obs_groups(env.task, run.label_dim)
        arrays, log = run.run(tap)
        if job["kind"] == "branch":
            log["normalizer"] = normalizer_summary(run.original, run.alternate)
    if tap.calls != FULL_HORIZON:
        raise RuntimeError("Incomplete simulator steps.")
    settings["obs_groups"] = {name: list(span) for name, span in groups.items()}
    layout = plan["layouts"][str(job["seed"])]
    rows = score(plan, job, arrays, arrays["switch_steps"], layout)
    if job["kind"] == "branch":
        initial = pairing_errors(source, arrays, "initial", groups)
        at_switch = pairing_errors(source, arrays, "switch", groups)
        limits = plan["matching_limits"]
        differs = np.zeros(source["alive"].shape, dtype=bool)
        for key in TRACE_FIELDS:
            differs |= (source[key] != arrays[key]).reshape(*differs.shape, -1).any(-1)
        for i, row in enumerate(rows):
            own, reference = arrays["switch_steps"][i], source["switch_steps"][i]
            row["reference_switch_step"] = int(reference) if reference >= 0 else None
            row["initial_state_identical"] = bool(initial["physics_identical"][i] and all(
                initial[f"obs_{name}_max"][i] == 0 for name in groups))
            row["first_difference_from_reference"] = first_event(differs[:, i])
            comparable = own >= 0 and own == reference
            row["pairing_at_switch"] = ({key: float(values[i]) for key, values in at_switch.items()}
                                        if comparable else None)
            row["matched_reference_at_switch"] = (all(at_switch[key][i] <= limit for key, limit in limits.items())
                                                  if comparable else None)
        arrays = {key: arrays[key] for key in (*TRACE_FIELDS, "switch_steps", "capture_steps")}
    log["settings"] = settings
    log["env_sha256"] = env_digest
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, arrays)
    return dict(rows=rows, trace=trace.name, trace_sha256=checksum(trace), source_sha256=source_sha, interface=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    begin = time.monotonic()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    result = evaluate_bank(args.out, plan, job) if job["kind"] == "bank" else evaluate_runtime(args.out, plan, job)
    atomic_json(args.out / f"{job['name']}.json",
                finite(dict(job=job, elapsed_seconds=time.monotonic() - begin, **result)))


if __name__ == "__main__":
    main()
