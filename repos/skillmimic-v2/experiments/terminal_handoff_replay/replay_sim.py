"""Record Fix6, or replay its exact action prefix in the original simulator slots."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from replay_config import FULL_HORIZON, REPO, atomic_json, atomic_npz, checksum, match_mask, position_drift, stem
from simulate import Policy, install_task, make_env_config, L, RO, TASK_NAME, end_streak, goal_geometry, goal_masks
from protocol import DELTA_V, EARLY_WINDOW, HOLD_STEPS, READY_STEPS, START_FRAME, handoff_events, stable_hold


class ReplayRun:
    def __init__(self, env, manifest, job, recorded):
        from isaacgym import gymapi, gymtorch

        self.env, self.torch = env, env.torch
        self.task, self.player = env.task, env.player
        self.gymapi, self.gymtorch = gymapi, gymtorch
        self.device = self.task.device
        self.job = job
        self.recorded = recorded
        self.geometry = goal_geometry(env)
        if self.player.is_rnn or not self.player.normalize_input:
            raise RuntimeError("Expected the original feed-forward Fix6 actor and input normalization.")
        paths = manifest["checkpoints"]
        self.original = Policy(env, paths["fix6"], original=True)
        self.alternate = None
        if recorded is not None:
            path = paths["fix6"] if job["arm"] == "sham" else paths["terminal"]
            self.alternate = Policy(env, path)
        self.ref = self.tensor(env.ref_obj_path)
        self.noise = self.torch.Generator(device=self.device).manual_seed(job["seed"] + 1_000_000)
        if recorded is None:
            rng = np.random.default_rng(job["seed"])
            self.delta = rng.permutation(np.resize(np.array(DELTA_V), env.num_envs))
            self.angles = rng.uniform(0, 2 * np.pi, env.num_envs)
            body = self.task.gym.get_actor_rigid_body_properties(self.task.envs[0], self.task._target_handles[0])
            # Persist the actual two force components used by Fix6 to replay them exactly.
            self.force = self.tensor(self.delta[:, None] * body[0].mass / self.task.dt
                                     * np.column_stack((np.cos(self.angles), np.sin(self.angles))))
        else:
            self.delta, self.angles = recorded["delta"], recorded["angles"]
            self.force = self.tensor(recorded["force"])
            self.recorded_actions = self.tensor(recorded["actions"])

    def tensor(self, values):
        return self.torch.as_tensor(values, dtype=self.torch.float32, device=self.device)

    def shot(self, mask):
        torch, task = self.torch, self.task
        forces = torch.zeros((self.env.num_envs, task._rigid_body_state.shape[0] // self.env.num_envs, 3),
                             device=self.device)
        forces[mask, task.num_bodies, :2] = self.force[mask]
        if not task.gym.apply_rigid_body_force_tensors(task.sim, self.gymtorch.unwrap_tensor(forces), None,
                                                      self.gymapi.ENV_SPACE):
            raise RuntimeError("Isaac Gym rejected the recorded book force.")

    def observe_state(self, obs):
        return dict(book=self.task._target_states, root=self.task._humanoid_root_states,
                    dof=self.task._dof_pos, history=self.task._hist_obs_batch, phase=obs[:, -6:])

    def run(self):
        torch, task, player = self.torch, self.task, self.player
        seed, n = self.job["seed"], self.env.num_envs
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        obs = player.env_reset()["obs"]
        player.get_batch_size(obs, 1)
        initial = {key: value.clone() for key, value in self.observe_state(obs).items()}
        at_switch = {key: torch.zeros_like(value) for key, value in initial.items()}
        alive = torch.ones(n, device=self.device, dtype=torch.bool)
        alive_at_switch = torch.zeros_like(alive)
        held_before = torch.zeros_like(alive)
        streak = torch.zeros(n, device=self.device, dtype=torch.long)
        if self.recorded is None:
            switch_steps = torch.full_like(streak, -1)
            pulse_steps = torch.full_like(streak, -1)
        else:
            switch_steps = torch.as_tensor(self.recorded["switch_steps"], device=self.device)
            pulse_steps = torch.as_tensor(self.recorded["pulse_steps"], device=self.device)
        sham_error = torch.zeros((), device=self.device)
        trace = {key: [] for key in ("book", "rot", "wrist_d", "alive", "fell", "lift", "off_path")}
        action_trace = []
        for step in range(FULL_HORIZON):
            noise = torch.randn((n, task.num_actions), device=self.device, generator=self.noise)
            handoff = step == switch_steps
            if handoff.any():
                for key, value in self.observe_state(obs).items():
                    at_switch[key][handoff] = value[handoff]
                alive_at_switch[handoff] = alive[handoff]
            if self.recorded is None:
                action = self.original.action(obs, noise)
                action_trace.append(action)
            else:
                switched = (switch_steps >= 0) & (step >= switch_steps)
                action = self.recorded_actions[step]
                if switched.any():
                    # The exact same 32-slot batch shape as Fix6 also controls matrix-kernel rounding.
                    alternate = self.alternate.action(obs, noise)
                    if self.job["arm"] == "sham" and handoff.any():
                        original = self.original.action(obs, noise)
                        sham_error = torch.maximum(sham_error, (alternate[handoff] - original[handoff]).abs().max())
                    action = torch.where(switched[:, None], alternate, action)
            apply = step == pulse_steps
            if apply.any():
                self.shot(apply)
            raw, _, _, info = player.env_step(player.env, action)
            obs = player.obs_to_torch(raw)["obs"]
            frame = self.env.start_frame + step
            ref = self.ref[min(frame, self.env.clip_frames - 1)]
            book = task._target_states[:, :3]
            root = task._humanoid_root_states[:, :3]
            wrist = (task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :] - book[:, None, :]).norm(dim=-1).amin(-1)
            fell = info["terminate"].bool()
            alive &= ~fell & ~(held_before & (book[:, 2] < 0.15))
            held_before |= alive & (wrist <= 0.30) & (book[:, 2] >= self.geometry["desk_top"] + 0.05)
            lift = alive & (wrist <= self.env.hold_thr) & (book[:, 2] >= self.env.obj_z0 + 0.5 * self.env.ref_lift)
            error = (book - ref).norm(dim=-1)
            if self.recorded is None:
                ready = stable_hold(error, wrist, book[:, 2], root[:, 2], alive, self.geometry["desk_top"])
                streak = torch.where(ready, streak + 1, 0)
                handoff, pulse = handoff_events(frame, streak, switch_steps, pulse_steps, self.job["cell"] == "impulse")
                switch_steps[handoff] = step + 1
                pulse_steps[pulse] = step + 1
                streak[pulse] = 0
            for key, value in zip(trace, (book, task._target_states[:, 3:7], wrist, alive, fell, lift, error > 0.10)):
                trace[key].append(value.clone())
        arrays = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
        arrays.update(switch_steps=switch_steps.cpu().numpy(), pulse_steps=pulse_steps.cpu().numpy(),
                      delta=self.delta, angles=self.angles, force=self.force.cpu().numpy(),
                      alive_at_switch=alive_at_switch.cpu().numpy())
        arrays.update({"initial_" + key: value.cpu().numpy() for key, value in initial.items()})
        arrays.update({"switch_" + key: value.cpu().numpy() for key, value in at_switch.items()})
        if self.recorded is None:
            arrays["actions"] = torch.stack(action_trace).cpu().numpy()
        return arrays, float(sham_error)

    def score(self, arrays):
        geometry = self.geometry
        terminal, carry, _ = goal_masks(arrays["book"], arrays["rot"], arrays["wrist_d"], arrays["alive"], geometry)
        wrist = arrays["wrist_d"] <= 0.30
        held = wrist & arrays["alive"] & (arrays["book"][..., 2] >= geometry["desk_top"] + 0.05)
        dist = np.linalg.norm(arrays["book"] - geometry["endpoint"], axis=-1)
        reached = (held & (dist <= 0.10)).any(axis=0)
        success = end_streak(terminal, HOLD_STEPS)
        carried = end_streak(carry, 5)
        lifted = arrays["lift"].any(axis=0)
        disrupted = (~held) | arrays["off_path"]
        switches, pulses = arrays["switch_steps"], arrays["pulse_steps"]
        switch_drift, initial_drift, matched = self.compare_states(arrays)
        rows = []
        for i, (switch, pulse) in enumerate(zip(switches, pulses)):
            window = slice(switch, switch + EARLY_WINDOW)
            rows.append(dict(
                cell=self.job["cell"], seed=self.job["seed"], env=i, arm=self.job["arm"],
                switch_step=None if switch < 0 else int(switch),
                impulse_step=None if pulse < 0 else int(pulse),
                impulse_delta_v=None if pulse < 0 else float(self.delta[i]),
                disrupted=bool(pulse >= 0 and end_streak(disrupted[pulse:pulse + EARLY_WINDOW, i], READY_STEPS)),
                terminal_success=bool(success[i]), carry=bool(carried[i]), lift=bool(lifted[i]),
                position_reached=bool(reached[i]),
                post_switch_success=bool(end_streak(terminal[switch:, i], HOLD_STEPS)) if switch >= 0 else None,
                early_grip_loss=bool(end_streak(~held[window, i], READY_STEPS)) if switch >= 0 else None,
                early_fall=bool(arrays["fell"][window, i].any()) if switch >= 0 else None,
                book_drift=float(switch_drift["book_m"][i]) if switch >= 0 else None,
                root_drift=float(switch_drift["root_m"][i]) if switch >= 0 else None,
                book_angle_drift=float(switch_drift["book_rotation_rad"][i]) if switch >= 0 else None,
                dof_drift=float(switch_drift["dof_rms_rad"][i]) if switch >= 0 else None,
                history_drift=float(switch_drift["history_rms"][i]) if switch >= 0 else None,
                book_speed_drift=float(switch_drift["book_speed_m_s"][i]) if switch >= 0 else None,
                phase_drift=float(switch_drift["phase_error"][i]) if switch >= 0 else None,
                initial_book_drift=float(initial_drift["book_m"][i]),
                initial_root_drift=float(initial_drift["root_m"][i]),
                matched_pre_switch=bool(matched[i]) if switch >= 0 else None,
                alive_at_switch=bool(arrays["alive_at_switch"][i]) if switch >= 0 else None,
            ))
        return rows

    def compare_states(self, arrays):
        if self.recorded is None:
            zeros = {key: np.zeros(self.env.num_envs) for key in position_drift(
                extract_state(arrays, "initial"), extract_state(arrays, "initial"))}
            return zeros, zeros, arrays["alive_at_switch"]
        initial = position_drift(extract_state(self.recorded, "initial"), extract_state(arrays, "initial"))
        switch = position_drift(extract_state(self.recorded, "switch"), extract_state(arrays, "switch"))
        usable = (arrays["switch_steps"] >= 0) & self.recorded["alive_at_switch"]
        return switch, initial, match_mask(switch, arrays["alive_at_switch"], usable)


def extract_state(arrays, when):
    return {key: arrays[f"{when}_{key}"] for key in ("book", "root", "dof", "history", "phase")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in manifest["jobs"] if job["name"] == args.job)
    reference = None
    reference_sha = None
    if job["arm"] != "fix6":
        name = stem(job) + "_fix6"
        meta = json.loads((args.out / (name + ".json")).read_text())
        path = args.out / meta["trace"]
        reference_sha = checksum(path)
        if reference_sha != meta["trace_sha256"]:
            raise RuntimeError(f"Fix6 prefix data changed in {path}.")
        with np.load(path, allow_pickle=False) as saved:
            reference = {key: saved[key] for key in saved.files}
    it = L.load("fix-6")
    install_task(it)
    cfg = make_env_config(args.out, job, manifest, it, None, manifest["geometry"], 0.0)
    env = RO.Env("fix-6", job["groups"], start_frame=START_FRAME, horizon=FULL_HORIZON, seed=job["seed"],
                 first_checkpoint=manifest["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    cfg_obj = ReplayRun(env, manifest, job, reference)
    with env.torch.inference_mode():
        arrays, sham_error = cfg_obj.run()
    if sham_error > 1e-6:
        raise RuntimeError(f"The same-input Fix6 action changed by {sham_error}.")
    rows = cfg_obj.score(arrays)
    print(f"[same-slot] {job['name']} successes {sum(row['terminal_success'] for row in rows)}/{len(rows)}", flush=True)
    path = args.out / (args.job + ".npz")
    atomic_npz(path, arrays)
    atomic_json(args.out / (args.job + ".json"), dict(job=job, rows=rows, trace=path.name,
                trace_sha256=checksum(path), prefix_sha256=reference_sha,
                elapsed_seconds=time.monotonic() - start, sham_action_max_difference=sham_error))


if __name__ == "__main__":
    main()
