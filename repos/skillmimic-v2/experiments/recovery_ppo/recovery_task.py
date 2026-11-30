"""Fix6 matched resets with a phase-tracking recovery reward."""
import torch

from protocol import LIFT_ABOVE_DESK, POSITION_LIMIT, READY_STEPS, WRIST_LIMIT, stable_hold
from task import SkillMimicParahomeTerminalAB
from tasks.own_start import SkillMimicParahomeIterOwnStart


class SkillMimicParahomeRecoveryPPO(SkillMimicParahomeTerminalAB):
    def __init__(self, cfg, sim_params, physics_engine, device_type, device_id, headless):
        super().__init__(cfg, sim_params, physics_engine, device_type, device_id, headless)
        self._target_path = self._clip["obj_pos"]
        self._desk = float(cfg["env"]["terminalAB"]["desk_top"])
        self._recovered = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

    def _reset_state_init(self, env_ids):
        super()._reset_state_init(env_ids)
        if self._ready_for_terminal:
            self._recovered[env_ids] = False

    def _compute_reward(self):
        if not self._weight:
            return super()._compute_reward()
        SkillMimicParahomeIterOwnStart._compute_reward(self)
        first = self.progress_buf == 0
        self.rew_buf.masked_fill_(first, 0)
        phase = (self._motion_data.envid2sframe + self.progress_buf).clamp(max=len(self._target_path) - 1)
        book = self._target_states[:, :3]
        wrists = self._rigid_body_pos[:, self._wrist_ids, :]
        wrist = (wrists - book[:, None, :]).norm(dim=-1).amin(dim=-1)
        distance = (book - self._target_path[phase]).norm(dim=-1)
        height = self._humanoid_root_states[:, 2]
        alive = (~first) & (book[:, 2] >= 0.15) & (height >= 0.55)
        stable = stable_hold(distance, wrist, book[:, 2], height, alive, self._desk)
        self._settled = torch.where(stable, (self._settled + 1).clamp(max=READY_STEPS), 0)
        acquired = (self._settled >= READY_STEPS) & ~self._recovered
        self._recovered |= acquired

        tracking = torch.exp(-0.5 * (distance / POSITION_LIMIT).square())
        grasp = torch.exp(-0.5 * (wrist / WRIST_LIMIT).square())
        lifted = ((book[:, 2] - self._desk) / LIFT_ABOVE_DESK).clamp(0, 1)
        bonus = self._weight * torch.where(alive, 0.65 * tracking * grasp * lifted + 0.35 * acquired, 0)
        self.rew_buf.add_(bonus)
        self._bonus_samples.add_((bonus > 0).sum())
        self._bonus_sum.add_(bonus.sum())
