"""GPU worker: collect E1/E2 restart candidates in the closed-loop D0 system, evaluate one policy in it, or
evaluate it under unseen perturbation frames, doses and headings (experiment 2)."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import tb_config as C
from confirm_config import cases_from_source
from confirm_sim import SourceRun, make_env
from delay_sim import TRACE_FIELDS, score_rows
from retrain_sim import SwitchingPolicy, capture_events, evaluate
from simulate import Policy
from timing_sim import RO, atomic_npz

STATE_KEYS = ("root", "book", "dof_pos", "dof_vel", "obs", "history")
META_KEYS = ("step", "distance", "direction_deg", "book_speed", "book_spin", "root_z")
STAGES = ("e1", "e2")


class StageSampler:
    """Keep the first E1 (position) and first E2 (position + direction) state of each slot after its handoff."""

    def __init__(self, env, switching, events, geometry):
        import torch
        self.torch, self.task, self.player = torch, env.task, env.player
        self.switching, self.events, self.geometry = switching, events, geometry
        n, device = env.num_envs, env.task.device
        self.alive = torch.ones(n, dtype=torch.bool, device=device)
        self.lifted = torch.zeros_like(self.alive)
        self.have = {stage: torch.zeros_like(self.alive) for stage in STAGES}
        self.store = {stage: None for stage in STAGES}
        self.meta = {stage: {key: torch.full((n,), float("nan"), device=device) for key in META_KEYS}
                     for stage in STAGES}
        self.endpoint = torch.tensor(geometry["endpoint"], device=device, dtype=torch.float32)
        self.rotations = torch.tensor([geometry["endpoint_rotation"], geometry["endpoint_rotation_symmetric"]],
                                      device=device, dtype=torch.float32)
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
        self.alive &= ~fell & ~(self.lifted & (book[:, 2] < C.TS.FLOOR))
        desk = self.geometry["desk_top"] + 0.05
        carried = self.alive & (wrist <= 0.30) & (book[:, 2] >= desk)
        self.lifted |= carried
        distance = (book[:, :3] - self.endpoint).norm(dim=-1)
        dot = (book[:, 3:7] @ self.rotations.T).abs().amax(dim=-1).clamp(0, 1)
        position = self.switched() & carried & (root[:, 2] >= C.ROOT_MIN) & (distance <= C.POSITION_M)
        direction = dot >= math.cos(math.radians(C.DIRECTION_DEG) / 2)
        state = dict(root=root, book=book, dof_pos=task._dof_pos, dof_vel=task._dof_vel, obs=obs,
                     history=task._hist_obs_batch)
        meta = dict(step=torch.full_like(distance, self.switching.step - 1), distance=distance,
                    direction_deg=2 * torch.rad2deg(dot.acos()), book_speed=book[:, 7:10].norm(dim=-1),
                    book_spin=book[:, 10:13].norm(dim=-1), root_z=root[:, 2])
        for stage, mask in (("e1", position), ("e2", position & direction)):
            if self.store[stage] is None:
                self.store[stage] = {key: torch.zeros_like(value) for key, value in state.items()}
            take = mask & ~self.have[stage]
            if not take.any():
                continue
            self.have[stage] |= take
            for key, value in state.items():
                self.store[stage][key][take] = value[take]
            for key, value in meta.items():
                self.meta[stage][key][take] = value[take]

    def result(self):
        out = {}
        for stage in STAGES:
            ids = self.torch.nonzero(self.have[stage]).flatten()
            data = {key: value[ids].cpu().numpy() for key, value in self.store[stage].items()}
            data.update({f"meta_{key}": value[ids].cpu().numpy() for key, value in self.meta[stage].items()})
            data["env_id"] = ids.cpu().numpy().astype(np.int64)
            out[stage] = data
        return out


def scored(plan, run, arrays, job, design=None):
    cases = cases_from_source(dict(plan, design=design or plan["design"]), run.score(arrays))
    rows = score_rows(cases, "D0", run.geometry, arrays, rng_offset=plan["rng_offset"])
    for row in rows:
        row.pop("book_state_at_switch", None)
        row.pop("root_state_at_switch", None)
        row.update(policy=job["policy"], floor=row["first_floor_step"] is not None,
                   fall=row["first_fall_step"] is not None, grip_loss=row["first_grip_loss_step"] is not None)
    return rows


def save_eval(out, job, checkpoint, rows, arrays, switched_steps, **extra):
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, {key: arrays[key] for key in (*TRACE_FIELDS, "pulse_steps", "wait_steps", "early_signals")})
    C.atomic_json(out / f"{job['name']}.json", dict(job=job, checkpoint=checkpoint, rows=rows, trace=trace.name,
                  trace_sha256=C.checksum(trace), switched_steps=switched_steps, **extra))


def collect(out, plan, job):
    events = capture_events()
    env = make_env(out, plan, job)
    checkpoint = C.policy_checkpoint(out, job["policy"])
    with env.torch.inference_mode():
        run = SourceRun(env, plan, dict(job, arm="fix6", split="retrain", cell="collect"), None, plan["design"])
        run.original = SwitchingPolicy(run.original, Policy(env, checkpoint), events)
        sampler = StageSampler(env, run.original, events, plan["geometry"])
        arrays, _ = run.run()
        length = float(env.task._motion_data.motion_lengths[0])
    rows = scored(plan, run, arrays, job)
    states = sampler.result()
    payload, counts = {}, {}
    for stage, data in states.items():
        phase = data["obs"][:, -1] * length
        frame = np.rint(phase).astype(np.int64)
        if len(frame) and (np.abs(phase - frame).max() > 1e-3 or frame.max() > C.LATE_MAX):
            raise ValueError("The observation phase is not a clip frame.")
        data.update(frame=frame, seed=np.full(len(frame), job["seed"], dtype=np.int64))
        payload.update({f"{stage}_{key}": value for key, value in data.items()})
        counts[stage] = int(len(frame))
    states_path = out / f"{job['name']}_states.npz"
    atomic_npz(states_path, payload)
    save_eval(out, job, checkpoint, rows, arrays, run.original.switched_steps, states=states_path.name,
              states_sha256=C.checksum(states_path), counts=counts)


class UnseenRun(SourceRun):
    """The stage-2 source loop with every push heading turned by a further fixed angle."""

    def __init__(self, env, manifest, job, recorded, design):
        super().__init__(env, manifest, job, recorded, design)
        extra = math.radians(design["extra_heading_deg"])
        self.angles = self.angles + extra
        x, y = self.force.unbind(dim=1)
        self.force = self.torch.stack((x * math.cos(extra) - y * math.sin(extra),
                                       x * math.sin(extra) + y * math.cos(extra)), dim=1)


def unseen(out, plan, job):
    events = capture_events()
    env = make_env(out, plan, job)
    checkpoint = C.policy_checkpoint(out, job["policy"])
    design = plan["unseen_design"]
    with env.torch.inference_mode():
        run = UnseenRun(env, plan, dict(job, arm="fix6", split="retrain", cell="unseen"), None, design)
        run.original = SwitchingPolicy(run.original, Policy(env, checkpoint), events)
        arrays, _ = run.run()
    rows = scored(plan, run, arrays, job, design)
    if not run.original.switched_steps and any(r["handoff_step"] is not None for r in rows):
        raise RuntimeError("Planned handoffs were scored but the evaluated policy never acted.")
    save_eval(out, job, checkpoint, rows, arrays, run.original.switched_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    {"collect": collect, "d0": evaluate, "unseen": unseen}[job["kind"]](args.out, plan, job)


if __name__ == "__main__":
    main()
