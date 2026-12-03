"""GPU worker: capture near-goal states in the closed-loop D0 system, or evaluate one policy in it."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import ts_config as C
from confirm_sim import SourceRun, make_env
from retrain_sim import SwitchingPolicy, capture_events, evaluate
from simulate import Policy
from timing_sim import RO, atomic_npz

STATE_KEYS = ("root", "book", "dof_pos", "dof_vel", "obs", "history")
META_KEYS = ("step", "distance", "direction_deg", "book_speed", "book_spin", "eligible_steps")


class NearGoalSampler:
    """After each policy step keep one uniformly random eligible state per slot (reservoir sampling)."""

    def __init__(self, env, switching, events, geometry, seed):
        import torch
        self.torch, self.task, self.player = torch, env.task, env.player
        self.switching, self.events, self.geometry = switching, events, geometry
        n, device = env.num_envs, env.task.device
        self.alive = torch.ones(n, dtype=torch.bool, device=device)
        self.lifted = torch.zeros_like(self.alive)
        self.finished = torch.zeros_like(self.alive)
        self.handed = torch.zeros_like(self.alive)
        self.streak = torch.zeros(n, dtype=torch.long, device=device)
        self.count = torch.zeros_like(self.streak)
        self.store = None
        self.meta = {key: torch.full((n,), float("nan"), device=device) for key in META_KEYS}
        self.endpoint = torch.tensor(geometry["endpoint"], device=device, dtype=torch.float32)
        self.rotations = torch.tensor([geometry["endpoint_rotation"], geometry["endpoint_rotation_symmetric"]],
                                      device=device, dtype=torch.float32)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)
        step = self.player.env_step

        def sampling(player_env, action):
            result = step(player_env, action)
            self.observe(result)
            return result

        self.player.env_step = sampling

    def switched(self):
        torch = self.torch
        if not self.events:
            return torch.zeros_like(self.alive)
        step = self.switching.step - 1
        early = torch.where(self.events["signal"] >= 0, self.events["signal"], self.events["wait"])
        return (early >= 0) & (step >= early)

    def observe(self, result):
        torch, task = self.torch, self.task
        raw, _, _, info = result
        obs = self.player.obs_to_torch(raw)["obs"]
        book, root = task._target_states, task._humanoid_root_states
        wrist = (task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :] - book[:, None, :3]).norm(dim=-1).amin(-1)
        fell = info["terminate"].bool()
        floor = self.lifted & (book[:, 2] < C.FLOOR)
        self.alive &= ~fell & ~floor
        desk = self.geometry["desk_top"] + 0.05
        self.lifted |= self.alive & (wrist <= 0.30) & (book[:, 2] >= desk)
        switched = self.switched()
        self.handed |= switched & self.alive
        # Success follows the evaluation mask (recoverability goal_masks); the pelvis height only limits eligibility.
        carried = self.alive & (wrist <= 0.30) & (book[:, 2] >= desk)
        held = carried & (root[:, 2] >= 0.50)
        distance = (book[:, :3] - self.endpoint).norm(dim=-1)
        dot = (book[:, 3:7] @ self.rotations.T).abs().amax(dim=-1).clamp(0, 1)
        goal = carried & (distance <= 0.10) & (dot >= math.cos(math.radians(30) / 2))
        self.streak = torch.where(goal, self.streak + 1, 0)
        self.finished |= self.streak >= 10
        eligible = switched & held & (distance <= C.NEAR_GOAL_M) & ~self.finished
        self.count += eligible.long()
        draw = torch.rand(len(eligible), device=eligible.device, generator=self.generator)
        take = eligible & (draw * self.count < 1)
        state = dict(root=root, book=book, dof_pos=task._dof_pos, dof_vel=task._dof_vel, obs=obs,
                     history=task._hist_obs_batch)
        if self.store is None:
            self.store = {key: torch.zeros_like(value) for key, value in state.items()}
        if not take.any():
            return
        for key, value in state.items():
            self.store[key][take] = value[take]
        meta = dict(step=torch.full_like(distance, self.switching.step - 1), distance=distance,
                    direction_deg=2 * torch.rad2deg(dot.acos()), book_speed=book[:, 7:10].norm(dim=-1),
                    book_spin=book[:, 10:13].norm(dim=-1))
        for key, value in meta.items():
            self.meta[key][take] = value[take]

    def result(self):
        ids = self.torch.nonzero(self.count > 0).flatten()
        self.meta["eligible_steps"] = self.count.float()
        data = {key: value[ids].cpu().numpy() for key, value in self.store.items()}
        meta = {key: value[ids].cpu().numpy() for key, value in self.meta.items()}
        return ids.cpu().numpy(), data, meta, int(self.handed.sum())


def capture(out, plan, job):
    events = capture_events()
    env = make_env(out, plan, job)
    checkpoint = C.capture_checkpoint(job["policy"])
    with env.torch.inference_mode():
        run = SourceRun(env, plan, dict(job, arm="fix6", split="retrain", cell="capture"), None, plan["design"])
        run.original = SwitchingPolicy(run.original, Policy(env, checkpoint), events)
        sampler = NearGoalSampler(env, run.original, events, plan["geometry"], job["seed"])
        run.run()
        length = float(env.task._motion_data.motion_lengths[0])
    ids, data, meta, handed = sampler.result()
    phase = data["obs"][:, -1] * length
    frame = np.rint(phase).astype(np.int64)
    if len(frame) and (np.abs(phase - frame).max() > 1e-3 or frame.max() > C.LATE_MAX):
        raise ValueError("The observation phase is not a clip frame.")
    data.update(frame=frame, seed=np.full(len(ids), job["seed"], dtype=np.int64), env_id=ids.astype(np.int64),
                **{f"meta_{key}": value for key, value in meta.items()})
    path = out / f"{job['name']}.npz"
    atomic_npz(path, data)
    quantile = lambda values: [float(q) for q in np.percentile(values, (10, 50, 90))] if len(values) else None
    C.atomic_json(out / f"{job['name']}.json", dict(
        job=job, checkpoint=checkpoint, file=path.name, sha256=C.checksum(path), states=int(len(ids)),
        handoffs=handed, switched_steps=run.original.switched_steps,
        frames=[int(frame.min()), int(frame.max())] if len(frame) else None, late_frames=int((frame == C.LATE_MAX).sum()),
        quantiles_10_50_90={key: quantile(meta[key]) for key in META_KEYS}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    {"capture": capture, "d0": evaluate}[job["kind"]](args.out, plan, job)


if __name__ == "__main__":
    main()
