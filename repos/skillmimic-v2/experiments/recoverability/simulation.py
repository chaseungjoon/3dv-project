"""GPU workers for nominal rollouts and matched-prefix recovery trials."""
import math
import random

import numpy as np

from mvp import ARM_NAMES, HORIZON, atomic_json
import metrics as MX
import rollout as RO
from evaluate import score


RECOVERY_STEPS = 60
ANCHOR_FRAMES = tuple(range(70, 141, 5))


def end_streak(mask, length):
    if len(mask) < length:
        return np.zeros(mask.shape[1:], dtype=bool)
    windows = np.lib.stride_tricks.sliding_window_view(mask, length, axis=0)
    return windows.all(axis=-1).any(axis=0)


def goal_geometry(env):
    ref = env.md.hoi_data_dict[0]
    pos = env.ref_obj_path
    rot = ref["obj_rot"].cpu().numpy()
    wrist = ref["body_pos"][-1, [RO.WRIST_R, RO.WRIST_L]].cpu().numpy()
    box = RO.consts(env)["box"]
    thin_axis = box[1] - box[0]
    thin_axis /= np.linalg.norm(thin_axis)
    # XYZW product with a 180-degree rotation about the book's thin local axis.
    symmetry = np.r_[rot[-1, 3] * thin_axis + np.cross(rot[-1, :3], thin_axis),
                     -np.dot(rot[-1, :3], thin_axis)]
    desk = env.task.cfg["env"]["staticBoxes"]["desk"]
    relative = pos[-1, :2] - np.asarray(desk["center"])
    yaw = np.deg2rad(desk["yawDeg"])
    desk_xy = np.array([np.cos(yaw) * relative[0] + np.sin(yaw) * relative[1],
                        -np.sin(yaw) * relative[0] + np.cos(yaw) * relative[1]])
    final_wrist = float(np.linalg.norm(wrist - pos[-1], axis=-1).min())
    if (pos[-1, 2] < desk["top"] + 0.10 or final_wrist > 0.32
            or np.all(np.abs(desk_xy) <= np.asarray(desk["size"][:2]) / 2)):
        raise ValueError("Expected a held-book endpoint beyond the desk. Inspect the motion before scoring.")
    direction = pos[-1, :2] - pos[85, :2]
    distance = np.linalg.norm(direction)
    return {
        "endpoint": pos[-1].tolist(), "endpoint_rotation": rot[-1].tolist(),
        "endpoint_rotation_symmetric": symmetry.tolist(), "reference_wrist_distance": final_wrist,
        "desk_top": desk["top"], "carry_start": pos[85, :2].tolist(),
        "carry_direction": (direction / distance).tolist(), "carry_distance": float(distance),
        "reference_frame": len(pos) - 1,
    }


def goal_masks(book, rotation, wrist_distance, alive, geometry):
    endpoint = np.asarray(geometry["endpoint"])
    near_hand = wrist_distance <= 0.30
    held = alive & near_hand & (book[..., 2] >= geometry["desk_top"] + 0.05)
    goal = np.linalg.norm(book - endpoint, axis=-1) <= 0.10
    alignment = np.maximum(np.abs(rotation @ geometry["endpoint_rotation"]),
                           np.abs(rotation @ geometry["endpoint_rotation_symmetric"]))
    functional = held & goal & (alignment >= math.cos(math.radians(30) / 2))
    travel = book[..., :2] - geometry["carry_start"]
    forward = travel @ geometry["carry_direction"]
    lateral = travel - forward[..., None] * geometry["carry_direction"]
    carry = held & (forward >= 0.80 * geometry["carry_distance"]) & (np.linalg.norm(lateral, axis=-1) <= 0.25)
    return functional, carry, forward


def nominal_worker(env, ckpt, job, smoke):
    n = job["groups"]
    is_baseline = job["kind"] == "baseline"
    geometry = goal_geometry(env)
    results, bank = [], {}
    ev = RO.L.protocol()["eval"]
    cells = ev["final"] if is_baseline else [dict(cell="reference", seeds=[job["seed"]], perturb=False)]
    for cell in cells:
        seeds = cell["seeds"][:1] if smoke else cell["seeds"]
        for seed in seeds:
            trace, info = env.rollout(str(ckpt), seed, cell["perturb"])
            scored, _ = score(env, trace, info, dict(cell=cell["cell"], seed=seed))
            func, carry, forward = goal_masks(trace["obj"], trace["obj_rot"], trace["wrist_d"],
                                              trace["alive"], geometry)
            stable = ((np.linalg.norm(trace["obj"] - trace["ref_obj"], axis=-1) <= 0.12)
                      & trace["alive"] & (trace["obj"][..., 2] >= geometry["desk_top"] + 0.15)
                      & (trace["wrist_d"] <= 0.30))
            stable[2:] &= stable[:-2] & stable[1:-1]
            stable[:2] = False
            for e, item in enumerate(scored["episodes"]):
                anchors = np.flatnonzero(stable[:, e] & (trace["ref_frame"][:, e] >= 78)
                                         & (trace["ref_frame"][:, e] <= 111))
                first = int(anchors[0]) if len(anchors) else -1
                row = {key: item[key] for key in ("task_success", "paper_success", "lift_success", "fell_in_clip",
                                                  "task_progress", "mode", "first_bad")}
                row.update(cell=cell["cell"], seed=seed, env=e,
                           functional=bool(end_streak(func[:, e], 10)), carry=bool(end_streak(carry[:, e], 5)),
                           real_anchor_step=first,
                           real_anchor_functional=bool(end_streak(func[first + 1:, e], 10)) if first >= 0 else None,
                           real_anchor_carry=bool(end_streak(carry[first + 1:, e], 5)) if first >= 0 else None)
                results.append(row)
            if is_baseline and not cell["perturb"]:
                for frame in ANCHOR_FRAMES:
                    t = frame - env.start_frame
                    for e in np.flatnonzero(stable[t]):
                        error = float(np.linalg.norm(trace["obj"][t, e] - trace["ref_obj"][t, e]))
                        if frame in bank and bank[frame]["tracking_error"] <= error:
                            continue
                        book = trace["obj"][t, e]
                        wr, wl = trace["wrist_r"][t, e], trace["wrist_l"][t, e]
                        wrist = wr if np.linalg.norm(wr - book) <= np.linalg.norm(wl - book) else wl
                        future = slice(t, t + RECOVERY_STEPS)
                        future_book = trace["obj"][future, e]
                        right = trace["wrist_r"][future, e] - future_book
                        left = trace["wrist_l"][future, e] - future_book
                        wrist_track = np.where((np.linalg.norm(right, axis=-1) <= np.linalg.norm(left, axis=-1))[:, None],
                                               right, left)
                        track = np.column_stack((future_book, trace["obj_rot"][future, e], wrist_track,
                                                 trace["root"][future, e], trace["alive"][future, e],
                                                 trace["wrist_d"][future, e] <= 0.30))
                        bank[frame] = dict(frame=frame, book=book.tolist(), rotation=trace["obj_rot"][t, e].tolist(),
                                           wrist=(wrist - book).tolist(), root=trace["root"][t, e].tolist(),
                                           tracking_error=error, seed=seed, env=int(e), track=track.tolist())
            print(f"[nominal] {cell['cell']} seed {seed}: {n} episodes")
    return dict(rows=results, bank=list(bank.values()), geometry=geometry)


class PairedRollouts:
    def __init__(self, env, ckpt, job, baseline):
        from isaacgym import gymapi, gymtorch
        from rl_games.algos_torch.players import rescale_actions

        self.env, self.task, self.player, self.torch = env, env.task, env.player, env.torch
        self.gymapi, self.gymtorch, self.rescale_actions = gymapi, gymtorch, rescale_actions
        self.groups, self.trials, self.arms = job["groups"], job["trials"], len(ARM_NAMES)
        self.n = env.num_envs
        self.dev = self.task.device
        self.geometry = baseline["geometry"]
        self.impulse = job["mode"] == "impulse"
        self.split = job["split"]
        self.rng = np.random.default_rng(job["seed"])
        self.noise = self.torch.Generator(device=self.dev).manual_seed(job["seed"] + 1_000_000)
        self.bank = sorted(baseline["bank"], key=lambda anchor: anchor["frame"])
        if not self.bank:
            raise RuntimeError("No physically held anchors were found in the clean nominal rollouts.")
        self.frames = self.tensor([a["frame"] for a in self.bank]).long()
        self.anchor_book = self.tensor([a["book"] for a in self.bank])
        self.anchor_rot = self.tensor([a["rotation"] for a in self.bank])
        self.anchor_wrist = self.tensor([a["wrist"] for a in self.bank])
        self.anchor_root = self.tensor([a["root"] for a in self.bank])
        self.anchor_track = self.tensor([anchor["track"] for anchor in self.bank])
        self.indices = self.torch.arange(self.n, device=self.dev).view(self.groups, self.trials, self.arms)
        self.sources = self.indices[:, 0, 0]
        self.player.restore(str(ckpt))
        if self.player.is_rnn:
            raise RuntimeError("This suite expects the feed-forward Fix6 policy.")
        self.job = job

    def tensor(self, values):
        return self.torch.as_tensor(values, dtype=self.torch.float32, device=self.dev)

    def group(self, values):
        return values.view(self.groups, self.trials, self.arms, *values.shape[1:])

    def sample(self, obs, phase):
        torch, player = self.torch, self.player
        policy_obs = obs["obs"].clone()
        policy_obs[:, -6:] = phase[:, None] / self.env.clip_frames
        prediction = player.model(dict(is_train=False, prev_actions=None,
                                       obs=player._preproc_obs(policy_obs), rnn_states=None))
        mu = self.group(prediction["mus"])
        sigma = self.group(prediction["sigmas"])
        noise = torch.randn((self.groups, self.trials, 1, mu.shape[-1]), device=self.dev, generator=self.noise)
        action = (mu + sigma * noise).reshape(self.n, -1)
        if player.clip_actions:
            action = self.rescale_actions(player.actions_low, player.actions_high, action.clamp(-1, 1))
        return action

    def drift(self, env_ids, observed):
        torch, task = self.torch, self.task
        values = {
            "book_m": (task._target_states[:, :3], "norm", 0.025),
            "root_m": (task._humanoid_root_states[:, :3], "norm", 0.025),
            "book_velocity_m_s": (task._target_states[:, 7:10], "norm", 0.30),
            "book_quat_rad": (task._target_states[:, 3:7], "quat", math.radians(12)),
            "root_quat_rad": (task._humanoid_root_states[:, 3:7], "quat", math.radians(12)),
            "joint_rad_rms": (task._dof_pos, "rms", 0.04),
            "joint_velocity_rad_s_rms": (task._dof_vel, "rms", 1.5),
            "history_rms": (task._hist_obs_batch.flatten(1), "rms", 0.06),
        }
        normalized = self.player._preproc_obs(observed)
        contact_start = 15 * task.num_bodies - 2
        contact_end = contact_start + 3 * len(task._contact_body_ids)
        without_contact = torch.cat((normalized[:, :contact_start], normalized[:, contact_end:]), dim=-1)
        values["policy_obs_rms_without_contact"] = (without_contact, "rms", 0.25)
        # Instantaneous contact forces can differ substantially between otherwise matched replicas.
        # Record their drift and use the duplicate continuation to measure its effect on outcomes.
        values["policy_contact_obs_rms"] = (normalized[:, contact_start:contact_end], "rms", float("inf"))
        stats = {}
        passed = torch.ones(len(env_ids), dtype=torch.bool, device=self.dev)
        for name, (value, kind, tolerance) in values.items():
            bundle = self.group(value)[env_ids].flatten(1, 2)
            anchor = bundle[:, :1]
            delta = bundle - anchor
            if kind == "quat":
                distance = 2 * (bundle * anchor).sum(-1).abs().clamp(0, 1).acos()
            elif kind == "rms":
                distance = delta.square().mean(-1).sqrt()
            else:
                distance = delta.norm(dim=-1)
            maximum = distance.amax(-1)
            passed &= maximum <= tolerance
            stats[name] = maximum.cpu().numpy()
        return passed, stats

    def candidate_ids(self, phase):
        # Current candidate is nearest in reference time, with earlier/later at least five frames away.
        torch = self.torch
        dist = (self.frames[None, :] - phase[:, None]).abs()
        cur = dist.argmin(-1)
        rel = self.frames[None, :] - self.frames[cur, None]
        allowed = torch.stack((torch.ones_like(rel, dtype=torch.bool), rel <= -5, rel >= 5), dim=1)
        scores = dist[:, None, :].expand_as(allowed).masked_fill(~allowed, 1000)
        return scores.argmin(-1), allowed.any(-1)

    def features(self, group_id, ids, phase, step):
        task, torch = self.task, self.torch
        src = self.sources[group_id]
        book = task._target_states[src]
        root = task._humanoid_root_states[src]
        wrists = task._rigid_body_pos[src, [RO.WRIST_R, RO.WRIST_L]]
        hand = (wrists - book[:3]).norm(dim=-1).argmin()
        hand_velocity = task._rigid_body_vel[src, [RO.WRIST_R, RO.WRIST_L]][hand]
        targets = self.anchor_book[ids]
        travel = targets - book[:3]
        distance = travel.norm(dim=-1)
        rotation = 2 * (book[3:7] * self.anchor_rot[ids]).sum(-1).abs().clamp(0, 1).acos()
        wrist_error = (wrists[hand] - book[:3] - self.anchor_wrist[ids]).norm(dim=-1)
        rel_v = (hand_velocity - book[7:10]).norm()
        target_features = torch.column_stack((
            distance, rotation, (self.frames[ids] - phase) / 30,
            (travel * book[7:10]).sum(-1) / distance.clamp_min(0.01),
            wrist_error, (root[:3] - self.anchor_root[ids]).norm(dim=-1),
        )).cpu().tolist()
        state = [np.linalg.norm(book[:3].cpu().numpy() - self.env.ref_obj_path[min(phase, self.env.clip_frames - 1)]),
                 (HORIZON - step) / HORIZON, phase / self.env.clip_frames, float(book[7:10].norm()),
                 float(book[10:13].norm()), float(rel_v), float(root[2]), float(root[7:10].norm()),
                 float((wrists[hand] - book[:3]).norm())]
        return list(map(float, state)), target_features

    def push(self, group_ids, delta, angles):
        torch, task = self.torch, self.task
        nbody = task._rigid_body_state.shape[0] // self.n
        forces = torch.zeros((self.n, nbody, 3), device=self.dev)
        ids = self.indices[group_ids].flatten()
        rigid_body_props = task.gym.get_actor_rigid_body_properties(task.envs[0], task._target_handles[0])
        dt = task.sim_params.dt * task.control_freq_inv
        magnitude = delta[group_ids] * rigid_body_props[0].mass / dt
        xy = torch.stack((angles[group_ids].cos(), angles[group_ids].sin()), dim=-1) * magnitude[:, None]
        forces[ids, task.num_bodies, :2] = xy.repeat_interleave(self.trials * self.arms, dim=0)
        applied = task.gym.apply_rigid_body_force_tensors(task.sim, self.gymtorch.unwrap_tensor(forces), None,
                                                        self.gymapi.ENV_SPACE)
        if not applied:
            raise RuntimeError("Isaac Gym rejected the controlled impulse.")

    def restore_before_impulse(self, groups):
        """Rebuild matched pre-impulse starts, then check observed state at the later trigger."""
        task, torch = self.task, self.torch
        replicas = self.indices[groups].flatten()
        sources = self.sources[groups].repeat_interleave(self.trials * self.arms)
        for field in (task._humanoid_root_states, task._target_states, task._dof_pos, task._dof_vel,
                      task._hist_obs_batch, task._hist_obs):
            field[replicas] = field[sources]
        actors = torch.cat((task._humanoid_actor_ids[replicas], task._tar_actor_ids[replicas])).contiguous()
        bodies = task._humanoid_actor_ids[replicas].contiguous()
        restored_root = task.gym.set_actor_root_state_tensor_indexed(
            task.sim, self.gymtorch.unwrap_tensor(task._root_states),
            self.gymtorch.unwrap_tensor(actors), actors.numel())
        restored_dof = task.gym.set_dof_state_tensor_indexed(
            task.sim, self.gymtorch.unwrap_tensor(task._dof_state),
            self.gymtorch.unwrap_tensor(bodies), bodies.numel())
        if not (restored_root and restored_dof):
            raise RuntimeError("Isaac Gym could not reconstruct the pre-impulse tensor state.")
        return replicas

    def run(self):
        torch, task, env, player = self.torch, self.task, self.env, self.player
        torch.manual_seed(self.job["seed"])
        np.random.seed(self.job["seed"])
        random.seed(self.job["seed"])
        if self.job.get("initial_perturb"):
            env.set_perturb(self.job["seed"])
            env._perturb = tuple(value[self.sources].repeat_interleave(self.trials * self.arms, dim=0)
                                 for value in env._perturb)
        obs = player.env_reset()
        player.get_batch_size(obs["obs"], 1)
        shape = (self.groups, self.trials, self.arms)
        fired = torch.zeros(self.groups, dtype=torch.bool, device=self.dev)
        pushed = torch.zeros_like(fired)
        streak = torch.zeros_like(fired, dtype=torch.long)
        alive = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        had_lift = torch.zeros_like(alive)
        phase_target = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
        target_id = torch.zeros_like(phase_target)
        trigger_step = torch.full_like(phase_target, HORIZON)
        hit_step = torch.full_like(phase_target, -1)
        handoff_streak = torch.zeros_like(phase_target)
        branch_meta = [{} for _ in range(self.groups)]
        snapshot_fields = {
            "snapshot_root": task._humanoid_root_states,
            "snapshot_book": task._target_states,
            "snapshot_dof_position": task._dof_pos,
            "snapshot_dof_velocity": task._dof_vel,
            "snapshot_history": task._hist_obs_batch,
        }
        snapshots = {name: np.zeros((self.groups, *value.shape[1:]), dtype=np.float32)
                     for name, value in snapshot_fields.items()}
        impulse_step = torch.full_like(streak, -1)
        split_test = self.split == "test"
        phase_schedule = (96, 116) if split_test else (88, 108)
        delta_schedule = (0.15, 0.40, 0.75, 1.00) if split_test else (0.10, 0.25, 0.60, 0.90)
        times = []
        delta_values = []
        # Counterbalance phase and strength even in the small smoke run.
        combinations = list((phase, strength) for phase in phase_schedule for strength in delta_schedule)
        order = self.rng.permutation(len(combinations))
        for i in range(self.groups):
            phase, strength = combinations[order[i % len(order)]]
            times.append(phase)
            delta_values.append(strength)
        push_at = self.tensor(times)
        delta = self.tensor(delta_values)
        angles = self.tensor(self.rng.uniform(0, 2 * np.pi, self.groups))
        traces = {key: [] for key in ("book", "rot", "root", "wrist_d", "alive", "phase")}
        floor = MX.FLOOR_Z
        for step in range(HORIZON):
            native_phase = env.start_frame + max(0, step - 1)
            raw_obs = obs["obs"]
            if step in (0, 80) and not torch.allclose(raw_obs[:, -6:], self.tensor(native_phase / env.clip_frames),
                                                       atol=1e-5, rtol=0):
                raise RuntimeError(f"Fix6 phase observation no longer matches the expected clock at step {step}.")
            is_active = phase_target >= 0
            age = (step - trigger_step - 1).clamp_min(0)
            reached = hit_step >= 0
            in_recovery = is_active & ~reached & (age < RECOVERY_STEPS)
            phase = torch.full_like(phase_target, native_phase)
            phase = torch.where(in_recovery | (is_active & reached), phase_target + age, phase)
            action = self.sample(obs, phase)
            # All replicas see the exact same action prefix. Branches use common random numbers within each trial.
            shared = action[self.sources, None, None, :].expand_as(self.group(action))
            action = torch.where(fired[:, None, None, None], self.group(action), shared).reshape_as(action)
            if self.impulse and native_phase in phase_schedule:
                book = task._target_states[self.sources, :3]
                ref = self.tensor(env.ref_obj_path[native_phase])
                hold_before = had_lift[self.sources] & alive[self.sources] & ((book - ref).norm(dim=-1) <= 0.15)
                ids = torch.nonzero((push_at == native_phase) & ~pushed & hold_before).flatten()
                if ids.numel():
                    replicas = self.restore_before_impulse(ids)
                    alive[replicas] = True
                    had_lift[replicas] = True
                    self.push(ids, delta, angles)
                    pushed[ids] = True
                    impulse_step[ids] = step
            obs_raw, _, _, info = player.env_step(player.env, action)
            obs = player.obs_to_torch(obs_raw)
            book = task._target_states[:, :3]
            root = task._humanoid_root_states[:, :3]
            rotation = task._target_states[:, 3:7]
            wr = task._rigid_body_pos[:, RO.WRIST_R] - book
            wl = task._rigid_body_pos[:, RO.WRIST_L] - book
            wrist = torch.minimum(wr.norm(dim=-1), wl.norm(dim=-1))
            alive &= ~info["terminate"].bool()
            # A ground drop after lift is an absorbing failure for this post-grasp task.
            alive &= ~(had_lift & (book[:, 2] < floor))
            held = alive & (book[:, 2] >= self.geometry["desk_top"] + 0.14) & (wrist <= 0.30)
            had_lift |= held
            for key, value in zip(traces, (book, rotation, root, wrist, alive, phase)):
                traces[key].append(value.clone())

            # E1 branches only use the first three-consecutive-step held deviation.
            if 70 <= native_phase <= 125:
                ref = self.tensor(env.ref_obj_path[native_phase])
                deviated = (book[self.sources] - ref).norm(dim=-1) > 0.10
                armed = pushed & (step - impulse_step <= 18) if self.impulse else torch.ones_like(pushed)
                slipped = (had_lift[self.sources] & alive[self.sources] & (wrist[self.sources] > 0.30)
                           & (wrist[self.sources] <= 0.40) & (book[self.sources, 2] > self.geometry["desk_top"] + 0.08))
                failure = ((held[self.sources] & deviated) | slipped) & armed & ~fired
                streak = torch.where(failure, streak + 1, 0)
                ids = torch.nonzero(streak == 3).flatten()
                if ids.numel():
                    matches, drift = self.drift(ids, obs["obs"])
                    candidates, valid = self.candidate_ids(torch.full_like(ids, native_phase))
                    valid &= matches[:, None]
                    valid &= self.group(alive)[ids].flatten(1).all(-1, keepdim=True)
                    valid &= ((self.env.clip_frames - self.frames[candidates] + 10) <= HORIZON - step - 1)
                    ids_list = ids.cpu().tolist()
                    for name, value in snapshot_fields.items():
                        snapshots[name][ids_list] = value[self.sources[ids]].cpu().numpy()
                    for i, gid in enumerate(ids_list):
                        state, target = self.features(gid, candidates[i], native_phase, step)
                        frame_lo = max(70, native_phase - 20)
                        frame_hi = min(env.clip_frames, native_phase + 21)
                        nearby = self.tensor(env.ref_obj_path[frame_lo:frame_hi])
                        distance = (nearby - book[self.sources[gid]]).norm(dim=-1)
                        phase_offset = int(distance.argmin()) + frame_lo - native_phase
                        mode = "off_path"
                        if distance.min() <= 0.10 and abs(phase_offset) > 4:
                            mode = "lead" if phase_offset > 0 else "lag"
                        if slipped[gid]:
                            mode = "slip_proxy"
                        branch_meta[gid] = dict(
                            trigger_step=step, phase=native_phase, match=bool(matches[i]),
                            all_alive=bool(self.group(alive)[gid].all()),
                            failure_type=mode, nearest_phase_offset=phase_offset,
                            drift={name: float(values[i]) for name, values in drift.items()},
                            candidates=self.frames[candidates[i]].cpu().tolist(), valid=valid[i].cpu().tolist(),
                            state=state, target=target)
                    idx = self.indices[ids, :, 1:4]
                    selected = candidates[:, None, :].expand_as(idx)
                    active = valid[:, None, :].expand_as(idx)
                    target_id[idx] = selected
                    phase_target[idx] = torch.where(active, self.frames[selected], -1)
                    trigger_step[self.indices[ids]] = step
                    fired[ids] = True

            active = in_recovery & alive
            expected = self.anchor_track[target_id, age.clamp_max(RECOVERY_STEPS - 1)]
            obj_error = (book - expected[:, :3]).norm(dim=-1)
            wrist_target = expected[:, 7:10]
            wrist_error = torch.minimum((wr - wrist_target).norm(dim=-1), (wl - wrist_target).norm(dim=-1))
            rot_match = (rotation * expected[:, 3:7]).sum(-1).abs() >= math.cos(math.radians(45) / 2)
            root_match = (root - expected[:, 10:13]).norm(dim=-1) <= 0.35
            close = (active & held & (obj_error <= 0.10) & (wrist_error <= 0.12) & rot_match & root_match
                     & expected[:, 13].bool() & expected[:, 14].bool())
            handoff_streak = torch.where(close, handoff_streak + 1, 0)
            hit_step = torch.where(handoff_streak == 5, step, hit_step)
            if step in (49, 124, 199, 299):
                print(f"[paired] {self.job['name']} step {step + 1}/{HORIZON}, triggers {int(fired.sum())}, "
                      f"accepted {sum(row.get('match', False) and row.get('all_alive', False) for row in branch_meta)}")
        arrays = {key: torch.stack(values).cpu().numpy().reshape((HORIZON, *shape, *values[0].shape[1:]))
                  for key, values in traces.items()}
        arrays.update(snapshots)
        return self.summarize(arrays, branch_meta, hit_step.cpu().numpy().reshape(shape),
                              pushed.cpu().numpy(), times, delta_values, angles.cpu().numpy()), arrays

    def summarize(self, arr, branches, handoff, pushed, times, delta, angles):
        func, carry, forward = goal_masks(arr["book"], arr["rot"], arr["wrist_d"], arr["alive"], self.geometry)
        rows = []
        for i, branch in enumerate(branches):
            row = dict(group=i, trigger_step=-1)
            row.update(branch)
            row.update(injected=bool(pushed[i]), initial_perturb=bool(self.job.get("initial_perturb")),
                       intended_impulse_phase=times[i] if self.impulse else None,
                       intended_delta_v=delta[i] if self.impulse else None, impulse_angle=float(angles[i]),
                       arm_results={})
            t = row["trigger_step"]
            for arm, name in enumerate(ARM_NAMES):
                success = func[:, i, :, arm]
                carried = carry[:, i, :, arm]
                travel = forward[:, i, :, arm]
                end = handoff[i, :, arm]
                outcome = dict(functional=end_streak(success, 10).tolist(), carry=end_streak(carried, 5).tolist(),
                               hit_step=end.tolist(), dead=(~arr["alive"][-1, i, :, arm]).tolist())
                if t >= 0:
                    # Count endpoint successes after the intervention, after handoff for phase-targeted arms.
                    begin = np.maximum(t + 1, end + 1)
                    allowed = np.arange(HORIZON)[:, None] >= begin
                    if 1 <= arm <= 3:
                        allowed &= end >= 0
                    displacement = travel - travel[t]
                    outcome.update(post_functional=end_streak(success & allowed, 10).tolist(),
                                   post_carry=end_streak(carried & allowed & (displacement >= 0.12), 5).tolist())
                row["arm_results"][name] = outcome
            rows.append(row)
        return rows


def run_worker(ckpt, out, job, smoke):
    import json

    paired = job["kind"] == "paired"
    num_envs = job["groups"] * (job["trials"] * len(ARM_NAMES) if paired else 1)
    env = RO.Env("fix-6", num_envs, "stoch", HORIZON, start_frame=job.get("start", 2),
                 seed=job["seed"], first_checkpoint=str(ckpt))
    if paired:
        baseline = json.loads((out / "baseline.json").read_text())
        simulation = PairedRollouts(env, ckpt, job, baseline)
        with env.torch.no_grad():
            rows, arrays = simulation.run()
        path = out / (job["name"] + ".npz")
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **arrays)
        temp.replace(path)
        result = dict(rows=rows)
    else:
        result = nominal_worker(env, ckpt, job, smoke)
    atomic_json(out / (job["name"] + ".json"), dict(job=job, **result))
