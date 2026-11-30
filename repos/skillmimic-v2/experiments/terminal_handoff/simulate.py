"""One seed and perturbation condition with three parallel, paired policy rollouts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from protocol import (ARMS, DELTA_V, EARLY_WINDOW, FULL_HORIZON, HOLD_STEPS, REPO, READY_STEPS,
                      START_FRAME, atomic_json, atomic_npz, handoff_events, stable_hold)

sys.path.insert(0, str(REPO / "environment_iteration/src"))
from worker import install_task, make_env_config
import iterlib as L
import rollout as RO
from core import TASK_NAME
from simulation import end_streak, goal_geometry, goal_masks


class Policy:
    """Keep a checkpoint's actor and input normalizers together during a handoff."""
    def __init__(self, env, checkpoint, original=False):
        self.player = env.player
        self.model = self.player.model if original else deepcopy(self.player.model)
        self.normalizer = self.player.running_mean_std if original else deepcopy(self.player.running_mean_std)
        if original:
            self.player.restore(checkpoint)
        else:
            data = env.torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.model.load_state_dict(data["model"])
            self.normalizer.load_state_dict(data["running_mean_std"])
        self.model.eval()
        self.normalizer.eval()

    def action(self, obs, noise):
        from rl_games.algos_torch.players import rescale_actions

        mu, logstd = self.model.a2c_network.eval_actor(self.normalizer(obs))
        action = mu + logstd.exp() * noise
        if self.player.clip_actions:
            return rescale_actions(self.player.actions_low, self.player.actions_high, action.clamp(-1, 1))
        return action


class PairedRun:
    def __init__(self, env, checkpoints, job):
        from isaacgym import gymapi, gymtorch
        self.env, self.torch = env, env.torch
        self.task, self.player = env.task, env.player
        self.gymapi, self.gymtorch = gymapi, gymtorch
        self.job = job
        self.geometry = goal_geometry(env)
        self.device = self.task.device
        self.groups, self.arms = job["groups"], len(ARMS)
        rng = np.random.default_rng(job["seed"])
        # Balance physical simulator slots across the three arms within each seed.
        slots = np.arange(env.num_envs).reshape(self.groups, self.arms)
        slots = rng.permuted(slots, axis=1)
        self.indices = self.torch.as_tensor(slots, device=self.device)
        self.flat_indices = self.indices.flatten()
        self.slot_ids = slots
        self.src = self.indices[:, 0]
        if self.player.is_rnn or not self.player.normalize_input:
            raise RuntimeError("Expected the feed-forward Fix6 player with input normalization.")
        self.original = Policy(env, checkpoints["fix6"], original=True)
        self.sham = Policy(env, checkpoints["fix6"])
        self.terminal = Policy(env, checkpoints["terminal"])
        self.ref = self.torch.as_tensor(env.ref_obj_path, device=self.device)
        values = np.resize(np.array(DELTA_V), self.groups)
        self.delta_values = rng.permutation(values)
        self.angles = rng.uniform(0, 2 * np.pi, self.groups)
        props = self.task.gym.get_actor_rigid_body_properties(self.task.envs[0], self.task._target_handles[0])
        dt = self.task.dt
        force = (self.delta_values * props[0].mass / dt)[:, None] * np.column_stack(
            (np.cos(self.angles), np.sin(self.angles)))
        self.force = self.torch.as_tensor(force, device=self.device, dtype=self.torch.float32)
        self.noise = self.torch.Generator(device=self.device).manual_seed(job["seed"] + 1_000_000)

    def impulse(self, mask):
        torch, task = self.torch, self.task
        forces = torch.zeros((self.env.num_envs, task._rigid_body_state.shape[0] // self.env.num_envs, 3),
                             device=self.device)
        ids = self.indices[mask].flatten()
        forces[ids, task.num_bodies, :2] = self.force[mask].repeat_interleave(self.arms, dim=0)
        ok = task.gym.apply_rigid_body_force_tensors(task.sim, self.gymtorch.unwrap_tensor(forces), None,
                                                    self.gymapi.ENV_SPACE)
        if not ok:
            raise RuntimeError("Isaac Gym rejected the scheduled external force.")

    def run(self):
        torch, task, player = self.torch, self.task, self.player
        seed = self.job["seed"]
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        obs = player.env_reset()
        player.get_batch_size(obs["obs"], 1)
        alive = torch.ones(self.env.num_envs, device=self.device, dtype=torch.bool)
        held_before = torch.zeros_like(alive)
        streak = torch.zeros(self.groups, device=self.device, dtype=torch.long)
        handoff_step = torch.full_like(streak, -1)
        impulse_step = torch.full_like(streak, -1)
        pending_force = torch.zeros_like(streak, dtype=torch.bool)
        drift_book = torch.zeros(self.groups, device=self.device)
        drift_root = torch.zeros_like(drift_book)
        drift_history = torch.zeros_like(drift_book)
        drift_angle = torch.zeros_like(drift_book)
        drift_dof = torch.zeros_like(drift_book)
        sham_difference = torch.zeros((), device=self.device)
        trace = {key: [] for key in ("book", "rot", "wrist_d", "alive", "fell", "lift", "off_path")}
        for step in range(FULL_HORIZON):
            raw = obs["obs"]
            common_noise = torch.randn((self.groups, task.num_actions), device=self.device, generator=self.noise)
            actions = self.original.action(raw[self.flat_indices], common_noise.repeat_interleave(self.arms, dim=0)).reshape(
                self.groups, self.arms, -1)
            did_switch = handoff_step >= 0
            # Consistent action prefix, identical Gaussian draws even after the policies diverge.
            actions = torch.where(did_switch[:, None, None], actions, actions[:, :1, :])
            if did_switch.any():
                for arm, policy in ((1, self.sham), (2, self.terminal)):
                    actions[did_switch, arm] = policy.action(raw[self.indices[did_switch, arm]], common_noise[did_switch])
                newly_switched = handoff_step == step
                if newly_switched.any():
                    sham_obs = raw[self.indices[newly_switched, 1]]
                    noise = common_noise[newly_switched]
                    difference = (self.original.action(sham_obs, noise) - self.sham.action(sham_obs, noise)).abs().max()
                    sham_difference = torch.maximum(sham_difference, difference)
            if pending_force.any():
                self.impulse(pending_force)
            actions = actions.reshape(self.env.num_envs, -1)
            by_slot = torch.empty_like(actions)
            by_slot[self.flat_indices] = actions
            obs_raw, _, _, info = player.env_step(player.env, by_slot)
            obs = player.obs_to_torch(obs_raw)
            frame = self.env.start_frame + step
            ref = self.ref[min(frame, self.env.clip_frames - 1)]
            book = task._target_states[:, :3]
            rot = task._target_states[:, 3:7]
            root = task._humanoid_root_states[:, :3]
            wrist = (task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :] - book[:, None, :]).norm(dim=-1).amin(dim=-1)
            fell = info["terminate"].bool()
            alive &= ~fell & ~(held_before & (book[:, 2] < 0.15))
            held_before |= alive & (wrist <= 0.30) & (book[:, 2] >= self.geometry["desk_top"] + 0.05)
            lift = alive & (wrist <= self.env.hold_thr) & (book[:, 2] >= self.env.obj_z0 + 0.5 * self.env.ref_lift)
            error = (book - ref).norm(dim=-1)
            ready = stable_hold(error, wrist, book[:, 2], root[:, 2], alive, self.geometry["desk_top"])
            streak = torch.where(ready[self.src], streak + 1, 0)
            switch, pulse = handoff_events(frame, streak, handoff_step, impulse_step, self.job["cell"] == "impulse")
            if switch.any():
                ids = self.indices[switch]
                # Only compare sensor state; the switch itself never writes to simulator or history tensors.
                drift_book[switch] = (book[ids] - book[ids[:, :1]]).norm(dim=-1).amax(dim=-1)
                drift_root[switch] = (root[ids] - root[ids[:, :1]]).norm(dim=-1).amax(dim=-1)
                dot = (rot[ids] * rot[ids[:, :1]]).sum(dim=-1).abs().clamp(0, 1)
                drift_angle[switch] = (2 * dot.acos()).amax(dim=-1)
                drift_dof[switch] = (task._dof_pos[ids] - task._dof_pos[ids[:, :1]]).square().mean(-1).sqrt().amax(-1)
                history = task._hist_obs_batch
                drift_history[switch] = (history[ids] - history[ids[:, :1]]).square().mean((2, 3)).sqrt().amax(-1)
                handoff_step[switch] = step + 1
            impulse_step[pulse] = step + 1
            pending_force = pulse
            streak[pulse] = 0
            for key, value in zip(trace, (book, rot, wrist, alive, fell, lift, error > 0.10)):
                trace[key].append(value[self.indices])
            if (step + 1) % 75 == 0:
                print(f"[handoff] {step + 1}/{FULL_HORIZON}, paired starts {self.groups}, "
                      f"handoffs {int((handoff_step >= 0).sum())}, impulses {int((impulse_step >= 0).sum())}", flush=True)
        arrays = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
        arrays.update(handoff_step=handoff_step.cpu().numpy(), impulse_step=impulse_step.cpu().numpy(),
                      drift_book=drift_book.cpu().numpy(), drift_root=drift_root.cpu().numpy(),
                      drift_angle=drift_angle.cpu().numpy(), drift_dof=drift_dof.cpu().numpy(),
                      drift_history=drift_history.cpu().numpy())
        return self.scoring(arrays), arrays, float(sham_difference)

    def scoring(self, trace):
        geom = self.geometry
        functional, carry, _ = goal_masks(trace["book"], trace["rot"], trace["wrist_d"], trace["alive"], geom)
        holding = (trace["alive"] & (trace["wrist_d"] <= 0.30)
                   & (trace["book"][..., 2] >= geom["desk_top"] + 0.05))
        dist = np.linalg.norm(trace["book"] - geom["endpoint"], axis=-1)
        reached = (holding & (dist <= 0.10)).any(axis=0)
        success = end_streak(functional, HOLD_STEPS)
        carried = end_streak(carry, 5)
        loss = np.logical_or(~holding, trace["off_path"])
        rows = []
        for i, (handoff, pulse) in enumerate(zip(trace["handoff_step"], trace["impulse_step"])):
            disruption = pulse >= 0 and end_streak(loss[pulse:pulse + EARLY_WINDOW, i, 0], READY_STEPS).item()
            for arm, name in enumerate(ARMS):
                window = slice(handoff, handoff + EARLY_WINDOW)
                grip_loss = (
                    end_streak(~holding[window, i, arm], READY_STEPS).item() if handoff >= 0 else None
                )
                falls = trace["fell"][window, i, arm].any().item() if handoff >= 0 else None
                after = end_streak(functional[handoff:, i, arm], HOLD_STEPS).item() if handoff >= 0 else None
                rows.append(dict(
                    seed=self.job["seed"], env=i, simulator_slot=int(self.slot_ids[i, arm]), cell=self.job["cell"], arm=name,
                    switch_step=None if handoff < 0 else int(handoff),
                    impulse_step=None if pulse < 0 else int(pulse),
                    impulse_delta_v=None if pulse < 0 else float(self.delta_values[i]),
                    impulse_direction_rad=None if pulse < 0 else float(self.angles[i]),
                    disrupted=bool(disruption), terminal_success=bool(success[i, arm]), carry=bool(carried[i, arm]),
                    lift=trace["lift"][:, i, arm].any().item(), position_reached=bool(reached[i, arm]),
                    post_switch_success=after, early_grip_loss=grip_loss, early_fall=falls,
                    book_drift=None if handoff < 0 else float(trace["drift_book"][i]),
                    root_drift=None if handoff < 0 else float(trace["drift_root"][i]),
                    book_angle_drift=None if handoff < 0 else float(trace["drift_angle"][i]),
                    dof_drift=None if handoff < 0 else float(trace["drift_dof"][i]),
                    history_drift=None if handoff < 0 else float(trace["drift_history"][i]),
                ))
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    manifest = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in manifest["jobs"] if job["name"] == args.job)
    start = time.monotonic()
    it = L.load("fix-6")
    install_task(it)
    cfg = make_env_config(args.out, job, manifest, it, None, manifest["geometry"], 0.0)
    c = manifest["checkpoints"]
    env = RO.Env("fix-6", job["groups"] * len(ARMS), horizon=FULL_HORIZON, start_frame=START_FRAME,
                 seed=job["seed"], first_checkpoint=c["fix6"],
                 overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    with env.torch.inference_mode():
        rows, arrays, sham_difference = PairedRun(env, c, job).run()
    if sham_difference > 1e-6:
        raise RuntimeError(f"The identity-switch action changed by {sham_difference}.")
    raw = args.out / (args.job + ".npz")
    atomic_npz(raw, arrays)
    atomic_json(args.out / (args.job + ".json"), dict(job=job, rows=rows, trace=raw.name,
                elapsed_seconds=time.monotonic() - start, sham_action_max_difference=sham_difference))


if __name__ == "__main__":
    main()
