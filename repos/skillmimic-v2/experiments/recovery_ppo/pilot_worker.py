"""Run one capture, training, or paired evaluation stage."""
import argparse
import os
from pathlib import Path
import random
import time

import numpy as np

from pilot_config import (PPO_HORIZON, SOURCE_EPOCH, TASK, atomic_json, atomic_npz, baseline_receipt, checked_path,
                          checksum, completed_job, read_json)
from core import FULL_HORIZON, SNAPSHOT_KEYS, TASK_NAME, load_bank
from protocol import READY_STEPS, START_FRAME, stable_hold
from simulate import L, RO, Policy, install_task, make_env_config
from timing_sim import TimingRun
from worker import checkpoint_candidates, load_checkpoint_cpu
import launch


class CaptureRun(TimingRun):
    def observe_state(self, obs):
        state = super().observe_state(obs)
        state.update(obs=obs, dof_vel=self.task._dof_vel)
        return state


def make_replay_env(out, manifest, job):
    it = L.load("fix-6")
    install_task(it)
    cfg = make_env_config(out, job, manifest, it, None, manifest["geometry"], 0.0)
    return RO.Env("fix-6", job["groups"], horizon=FULL_HORIZON, start_frame=START_FRAME, seed=job["seed"],
                  first_checkpoint=manifest["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))


def capture(out, manifest, job):
    env = make_replay_env(out, manifest, job)
    with env.torch.inference_mode():
        run = CaptureRun(env, manifest, job, None, manifest["recipes"])
        arrays, _ = run.run()
    rows = run.score(arrays)
    late = np.array([r["late_reachable"] for r in rows]) & arrays["early_alive"]
    anchor = ~late & (arrays["wait_steps"] >= 0) & arrays["wait_alive"]
    keep = np.flatnonzero(late | anchor)
    anchors = anchor[keep]
    data = {}
    for key in ("book", "root", "dof", "dof_vel", "history", "obs"):
        values = arrays[f"early_{key}"][keep]
        values[anchors] = arrays[f"wait_{key}"][keep[anchors]]
        data[key] = values
    data["dof_pos"] = data.pop("dof")
    data["frame"] = np.rint(data["obs"][:, -1] * env.clip_frames).astype(np.int64)
    data.update(seed=np.full(len(keep), job["seed"], dtype=np.int64), env_id=keep, is_late=late[keep])
    path = out / (job["name"] + ".npz")
    atomic_npz(path, data)
    print(f"[recovery-ppo] captured {late.sum()} late and {anchor.sum()} stable starts", flush=True)
    return dict(file=path.name, sha256=checksum(path), late=int(late.sum()), stable=int(anchor.sum()))


def bank(out, manifest, job):
    pieces = []
    for item in manifest["jobs"]:
        if item["kind"] == "capture":
            saved = completed_job(out, item)
            with np.load(checked_path(out / saved["file"], saved["sha256"]), allow_pickle=False) as data:
                pieces.append({key: data[key] for key in (*SNAPSHOT_KEYS, "is_late")})
    data = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    late = np.flatnonzero(data["is_late"])
    stable = np.flatnonzero(~data["is_late"])
    if len(late) < manifest["minimum_bank"] or len(stable) < len(late) // 4:
        raise RuntimeError(f"Insufficient starts for the paired reset bank: {len(late)} late, {len(stable)} stable.")
    rng = np.random.default_rng(manifest["train_seed"])
    indices = np.concatenate((late, rng.choice(stable, size=len(late) // 4, replace=False)))
    path = out / (job["name"] + ".npz")
    atomic_npz(path, {key: values[indices] for key, values in data.items()})
    load_bank(path)
    return dict(file=path.name, sha256=checksum(path), late=len(late), stable=len(indices) - len(late),
                seeds=sorted(int(seed) for seed in np.unique(data["seed"][indices])))


def train(out, manifest, job):
    it = L.load("fix-6")
    launch.prepare(it)  # Isaac Gym must be loaded before PyTorch and the task subclass.
    import torch
    import utils.parse_task as parse
    from learning import skillmimic_agent
    from recovery_task import SkillMimicParahomeRecoveryPPO

    setattr(parse, TASK, SkillMimicParahomeRecoveryPPO)
    arm = job["arm"]
    bank_info = read_json(out / "train_bank.json")
    path = checked_path(out / bank_info["file"], bank_info["sha256"])
    weight = manifest["reward_weight"] if arm == "recovery" else 0.0
    cfg = make_env_config(out, job, manifest, it, path, manifest["geometry"], weight)
    source = Path(manifest["checkpoints"]["fix6"])
    state = load_checkpoint_cpu(source)
    fields = ("model", "epoch", "frame", "optimizer", "rng_state", "env_state", "running_mean_std")
    if any(state.get(key) is None for key in fields) or int(state["epoch"]) != SOURCE_EPOCH:
        raise RuntimeError("Fix6 epoch 3000 must contain its complete training state.")
    source_frames = int(state["frame"])
    del state
    target = SOURCE_EPOCH + manifest["extra_epochs"]
    directory = out / "training" / arm / "nn"
    loaded_epoch, resume = SOURCE_EPOCH, source
    for candidate in checkpoint_candidates(directory, arm):
        state = load_checkpoint_cpu(candidate)
        epoch = int(state["epoch"])
        if not SOURCE_EPOCH < epoch <= target:
            raise RuntimeError(f"Unexpected checkpoint epoch {epoch} in {candidate}.")
        if epoch > loaded_epoch:
            loaded_epoch, resume = epoch, candidate
        del state

    if loaded_epoch < target:
        class PilotAgent(skillmimic_agent.SkillMimicAgent):
            def restore_full_state(self, filename):
                super().restore_full_state(filename)
                if self.epoch_num != loaded_epoch:
                    raise RuntimeError(f"Expected to resume from epoch {loaded_epoch}.")
                if resume == source:
                    seed = manifest["train_seed"]
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)

            def _get_mean_rewards(self):
                if not self.game_rewards.current_size:
                    return np.full(self.value_size, -np.inf)
                return super()._get_mean_rewards()

        skillmimic_agent.SkillMimicAgent = PilotAgent
        os.environ["SMV2_RUN_NAME"] = arm
        argv = ["skillmimic/run.py"] + L.base_args(dict(it, task=TASK, cfg_env=str(cfg))) + [
            "--experiment", arm, "--num_envs", str(manifest["train_envs"]), "--episode_length", str(manifest["horizon"]),
            "--max_epochs", str(target - 1), "--seed", str(manifest["train_seed"]),
            "--output_path", str(out / "training") + "/", "--resume_from", str(resume), "--headless",
            "--horizon_length", str(PPO_HORIZON), "--minibatch_size", str(manifest["minibatch"]),
        ]
        print(f"[recovery-ppo] {arm} restoring epoch {loaded_epoch}, target {target}", flush=True)
        launch.run_main(argv)
        resume = directory / (arm + ".pth")
    state = load_checkpoint_cpu(resume)
    added = int(state["frame"]) - source_frames
    expected = manifest["extra_epochs"] * manifest["train_envs"] * PPO_HORIZON
    env_state = state["env_state"]
    resets = env_state["terminal_ab_reset_count"]
    samples, bonus = env_state["terminal_ab_bonus_samples"], env_state["terminal_ab_bonus_sum"]
    if int(state["epoch"]) != target or added != expected or resets.numel() != manifest["train_envs"] or not resets.min() > 0:
        raise RuntimeError(f"{arm} did not finish the planned PPO budget and reset schedule.")
    if (weight and (samples <= 0 or not bonus > 0)) or (not weight and (samples != 0 or bonus != 0)):
        raise RuntimeError(f"Invalid reward audit for {arm}: {samples} positive samples, sum {bonus}.")
    return dict(file=str(resume.relative_to(out)), sha256=checksum(resume), epoch=target, transitions=added,
                resets=int(resets.sum()), bonus_samples=samples, bonus_sum=bonus, weight=weight,
                bank_sha256=bank_info["sha256"], segment_epochs=target - loaded_epoch)


class RecoveryHandoff:
    """Use the trained actor from the original instability signal until stability or the time limit."""
    def __init__(self, run, path, horizon):
        self.run, self.horizon = run, horizon
        self.recovery = Policy(run.env, str(path))
        self.terminal = run.alternate
        torch = run.torch
        self.signal, wait = (torch.as_tensor(run.recorded[k], device=run.device)
                             for k in ("early_signals", "wait_steps"))
        decision = torch.where(self.signal >= 0, self.signal, wait)
        self.step = int(decision[decision >= 0].min()) if (decision >= 0).any() else FULL_HORIZON
        self.count = torch.zeros_like(self.signal)
        self.alive = torch.ones_like(self.signal, dtype=torch.bool)
        self.b_step = torch.where(self.signal < 0, wait, -1)
        self.recovered_at = torch.full_like(self.signal, -1)

    def action(self, obs, noise):
        run, torch, step = self.run, self.run.torch, self.step
        task = run.task
        book = task._target_states[:, :3]
        frame = min(START_FRAME + step - 1, run.env.clip_frames - 1)
        error = (book - run.ref[frame]).norm(dim=-1)
        wrist = (task._rigid_body_pos[:, [RO.WRIST_R, RO.WRIST_L], :] - book[:, None, :]).norm(dim=-1).amin(-1)
        self.alive &= ~task._terminate_buf.bool() & (book[:, 2] >= 0.15)
        active = (self.signal >= 0) & (step > self.signal) & (self.b_step < 0)
        stable = stable_hold(error, wrist, book[:, 2], task._humanoid_root_states[:, 2], self.alive,
                             run.geometry["desk_top"])
        self.count = torch.where(active & stable, self.count + 1, 0)
        recovered = active & (self.count >= READY_STEPS)
        timeout = active & self.alive & (step - self.signal >= self.horizon)
        self.recovered_at[recovered] = step
        self.b_step[recovered | timeout] = step
        use_b = (self.b_step >= 0) & (step >= self.b_step)
        use_recovery = (self.signal >= 0) & (step >= self.signal) & (step - self.signal < self.horizon) & ~use_b
        actions = run.recorded_actions[step]
        self.step += 1
        if use_b.any():
            actions = torch.where(use_b[:, None], self.terminal.action(obs, noise), actions)
        if use_recovery.any():
            actions = torch.where(use_recovery[:, None], self.recovery.action(obs, noise), actions)
        return actions


def evaluate(out, manifest, job):
    source = baseline_receipt(manifest, job["seed"], "fix6")
    raw = checked_path(Path(manifest["timing_run"]) / source["trace"], source["trace_sha256"])
    with np.load(raw, allow_pickle=False) as data:
        recorded = {key: data[key] for key in data.files}
    training = read_json(out / ("train_" + job["arm"] + ".json"))
    checkpoint = checked_path(out / training["file"], training["sha256"])
    env = make_replay_env(out, manifest, job)
    with env.torch.inference_mode():
        # Same prefix, simulator slots, force and Gaussian samples as the existing early-B arm.
        run = TimingRun(env, manifest, dict(job, arm="early"), recorded, manifest["recipes"])
        routing = run.alternate = RecoveryHandoff(run, checkpoint, manifest["horizon"])
        arrays, _ = run.run()
        rows = run.score(arrays)
        arrays["b_step"] = routing.b_step.cpu().numpy()
        arrays["recovered_at"] = routing.recovered_at.cpu().numpy()
    for row, original, b, recovered in zip(rows, source["rows"], arrays["b_step"], arrays["recovered_at"]):
        for key in ("env", "seed", "first_unstable_step", "wait_step", "late_reachable", "impulse_step"):
            if row[key] != original[key]:
                raise RuntimeError(f"Replay schedule changed for {job['name']} slot {row['env']}.")
        row.update(arm=job["arm"], b_handoff_step=int(b) if b >= 0 else None, controller_recovered=bool(recovered >= 0))
    path = out / (job["name"] + ".npz")
    atomic_npz(path, arrays)
    return dict(file=path.name, sha256=checksum(path), source_sha256=source["trace_sha256"], rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = read_json(args.out / "manifest.json")
    job = next(job for job in manifest["jobs"] if job["name"] == args.job)
    handler = {"capture": capture, "bank": bank, "train": train, "evaluate": evaluate}[job["kind"]]
    data = handler(args.out, manifest, job)
    atomic_json(args.out / (args.job + ".json"), dict(data, job=job, elapsed_seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
