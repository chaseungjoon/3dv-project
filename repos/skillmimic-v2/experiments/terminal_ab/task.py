"""Private Fix6 subclass for matched post-grasp resets and terminal stabilization."""
import math

import numpy as np
import torch

from tasks.own_start import SkillMimicParahomeIterOwnStart

from core import extend_reference, load_bank, snapshot_schedule, terminal_bonus


class SkillMimicParahomeTerminalAB(SkillMimicParahomeIterOwnStart):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        settings = cfg["env"]["terminalAB"]
        self._ready_for_terminal = False
        self._bank = None
        self._weight = float(settings["weight"])
        if not math.isfinite(self._weight) or self._weight < 0:
            raise ValueError("Terminal reward weight must be finite and nonnegative.")
        super().__init__(cfg, sim_params, physics_engine, device_type, device_id, headless)
        self._steps = torch.arange(self.max_episode_length, device=self.device)
        self._reset_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._settled = torch.zeros_like(self._reset_count)
        self._current_rows = torch.zeros_like(self._reset_count)
        self._bonus_samples = torch.zeros((), dtype=torch.long, device=self.device)
        self._bonus_sum = torch.zeros((), device=self.device)
        self._initial_restore = None
        self._last_restore = None
        self._clip = self._motion_data.hoi_data_dict[0]
        self._wrist_ids = torch.tensor([10, 33], device=self.device)
        self._endpoint = torch.tensor(settings["endpoint"], device=self.device, dtype=torch.float32)
        self._rotations = torch.tensor(settings["rotations"], device=self.device, dtype=torch.float32)
        self._min_height = float(settings["desk_top"]) + 0.05
        if settings.get("bank"):
            bank = load_bank(settings["bank"])
            self._bank = {key: torch.as_tensor(bank[key], device=self.device) for key in
                          ("frame", "root", "book", "dof_pos", "dof_vel", "obs", "history")}
            self._order = torch.as_tensor(np.random.default_rng(settings["seed"]).permutation(len(bank["frame"])),
                                          device=self.device)
            if self.isTest and len(self._order) != self.num_envs:
                raise ValueError("The paired evaluator uses one environment per held-out snapshot.")
        self._ready_for_terminal = True

    def _reset_state_init(self, env_ids):
        if not self._ready_for_terminal:
            return super()._reset_state_init(env_ids)
        if self._bank is None:
            super()._reset_state_init(env_ids)
            start = self._motion_data.envid2sframe[env_ids]
        else:
            rows = env_ids if self.isTest else snapshot_schedule(env_ids, self._reset_count[env_ids], self._order)
            self._reset_count[env_ids] += 1
            self._current_rows[env_ids] = rows
            start = self._bank["frame"][rows]
            self.motion_ids = torch.zeros_like(start)
            self.motion_times = start.to(self.motion_times_total.dtype)
            self.hoi_data_label_batch[env_ids] = 0
            self.hoi_data_label_batch[env_ids, int(self._motion_data.motion_class[0])] = 1
            root, book = self._bank["root"][rows], self._bank["book"][rows]
            self.init_root_pos[env_ids], self.init_root_rot[env_ids] = root[:, :3], root[:, 3:7]
            self.init_root_pos_vel[env_ids], self.init_root_rot_vel[env_ids] = root[:, 7:10], root[:, 10:13]
            self.init_obj_pos[env_ids], self.init_obj_rot[env_ids] = book[:, :3], book[:, 3:7]
            self.init_obj_pos_vel[env_ids], self.init_obj_rot_vel[env_ids] = book[:, 7:10], book[:, 10:13]
            self.init_dof_pos[env_ids], self.init_dof_pos_vel[env_ids] = (
                self._bank["dof_pos"][rows], self._bank["dof_vel"][rows])
            self.buffer_steps[env_ids] = 0
            self._motion_data.envid2motid[env_ids] = 0
            self._motion_data.envid2sframe[env_ids] = start
        self._settled[env_ids] = 0
        # Real time keeps advancing. Policy phase and the imitation reference hold at the last real frame.
        self.hoi_data_batch[env_ids] = extend_reference(self._clip["hoi_data"], start, self._steps,
                                                       self._dof_obs_size)
        self._motion_data.envid2episode_lengths[env_ids] = self.max_episode_length

    def after_reset_actors(self, env_ids):
        if self._bank is None:
            return super().after_reset_actors(env_ids)
        self.motion_ids_total[env_ids] = 0
        self.motion_times_total[env_ids] = self.motion_times
        rows = self._current_rows[env_ids]
        self._hist_obs_batch[env_ids] = self._bank["history"][rows]

    def _reset_envs(self, env_ids):
        super()._reset_envs(env_ids)
        if self._bank is None or not len(env_ids):
            return
        rows = self._current_rows[env_ids]
        # Isaac Gym cannot reconstruct the first rigid-body observation without a physics step.
        # Feed the observation measured on the actual source rollout for that first action.
        self.obs_buf[env_ids] = self._bank["obs"][rows]
        self._hist_obs_batch[env_ids] = self._bank["history"][rows]
        if self._initial_restore is None or self.isTest:
            errors = {
                "root": (self._humanoid_root_states[env_ids] - self._bank["root"][rows]).abs().max(),
                "book": (self._target_states[env_ids] - self._bank["book"][rows]).abs().max(),
                "dof_pos": (self._dof_pos[env_ids] - self._bank["dof_pos"][rows]).abs().max(),
                "dof_vel": (self._dof_vel[env_ids] - self._bank["dof_vel"][rows]).abs().max(),
                "history": (self._hist_obs_batch[env_ids] - self._bank["history"][rows]).abs().max(),
                "obs": (self.obs_buf[env_ids] - self._bank["obs"][rows]).abs().max(),
                "phase": (self._motion_data.envid2sframe[env_ids] - self._bank["frame"][rows]).abs().max(),
            }
            self._last_restore = {key: float(error) for key, error in errors.items()}
            if any(not math.isfinite(error) or error > 1e-4 for error in self._last_restore.values()):
                raise RuntimeError(f"Matched snapshot restore failed: {self._last_restore}")
            if self._initial_restore is None:
                self._initial_restore = self._last_restore
                print(f"[terminal-ab] restored {len(env_ids)} snapshots: {self._initial_restore}", flush=True)

    def _extra_obs(self, obs, env_ids, ts):
        md = self._motion_data
        length = md.motion_lengths[0]
        phase = torch.minimum(ts + md.envid2sframe[env_ids], length - 1) / length
        return torch.cat((obs, phase[:, None].expand(-1, 6).to(obs.dtype)), dim=-1)

    def _compute_reward(self):
        super()._compute_reward()
        if self._bank is None or self.isTest:
            return
        # The legacy first imitation reward can still read tensors from before the reset.
        # Both arms discard it, then use the unchanged Fix6 imitation terms.
        first = self.progress_buf == 0
        self.rew_buf.masked_fill_(first, 0)
        if self._weight:
            book = self._target_states
            wrists = self._rigid_body_pos[:, self._wrist_ids, :]
            wrist_distance = (wrists - book[:, None, :3]).norm(dim=-1).amin(dim=-1)
            phase = self._motion_data.envid2sframe + self.progress_buf
            bonus, self._settled = terminal_bonus(
                book, wrist_distance, self._humanoid_root_states[:, 2], phase, self._settled,
                self._endpoint, self._rotations, self._min_height, self._weight)
            self._settled.masked_fill_(first, 0)
            bonus.masked_fill_(first, 0)
            self.rew_buf.add_(bonus)
            self._bonus_samples.add_((bonus > 0).sum())
            self._bonus_sum.add_(bonus.sum())

    def _compute_reset(self):
        super()._compute_reset()
        if self._bank is not None and not self.isTest:
            dropped = (self._target_states[:, 2] < 0.15) & (self.progress_buf > 1)
            self._terminate_buf.masked_fill_(dropped, 1)
            self.reset_buf.masked_fill_(dropped, 1)

    def get_train_state(self):
        state = super().get_train_state()
        state["terminal_ab_reset_count"] = self._reset_count.cpu().clone()
        state["terminal_ab_bonus_samples"] = int(self._bonus_samples)
        state["terminal_ab_bonus_sum"] = float(self._bonus_sum)
        return state

    def set_train_state(self, state):
        super().set_train_state(state)
        if "terminal_ab_reset_count" in state:
            self._reset_count.copy_(state["terminal_ab_reset_count"])
        else:
            self._reset_count.zero_()
        self._bonus_samples.fill_(state.get("terminal_ab_bonus_samples", 0))
        self._bonus_sum.fill_(state.get("terminal_ab_bonus_sum", 0.0))
