"""One Isaac Gym simulation per process. Called by the terminal A/B runner."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from core import (ARMS, FULL_HORIZON, HERE, HOLD_STEPS, PPO_HORIZON, REPO, SOURCE_EPOCH, START_MAX, START_MIN,
                  TASK_NAME, TRAIN_HORIZON, atomic_json, atomic_npz, checksum, load_bank)

sys.path.insert(0, str(REPO / "environment_iteration/src"))
sys.path.append(str(HERE.parent / "recoverability"))
import iterlib as L
import launch
import rollout as RO
from evaluate import score
from simulation import end_streak, goal_geometry, goal_masks


def capture(out, manifest, job):
    ckpt = manifest["checkpoint"]
    count = job["envs"]
    env = RO.Env("fix-6", count, horizon=180, start_frame=2, seed=job["seeds"][0], first_checkpoint=ckpt)
    task, torch = env.task, env.torch
    geometry = goal_geometry(env)
    parts = []
    for seed in job["seeds"]:
        rng = np.random.default_rng(seed)
        desired = torch.as_tensor(rng.integers(START_MIN, START_MAX + 1, count), device=task.device)
        kept = torch.zeros(count, dtype=torch.bool, device=task.device)
        recent = torch.zeros(count, dtype=torch.long, device=task.device)

        def capture_frame(step, trace):
            frame = env.start_frame + step
            if frame < START_MIN - 2 or frame > START_MAX:
                return
            # Save one real post-grasp state per episode. Book proximity, height, and pose tracking
            # must satisfy these bounds for three consecutive control steps.
            book_error = (trace["obj"] - trace["ref_obj"]).norm(dim=-1)
            eligible = ((book_error <= 0.18) & (trace["wrist_d"] <= 0.27) &
                        (trace["obj"][:, 2] >= geometry["desk_top"] + 0.15) &
                        (trace["root"][:, 2] >= 0.55) & trace["alive"])
            recent[:] = torch.where(eligible, recent + 1, 0)
            ids = torch.nonzero((recent >= 3) & (frame >= desired) & ~kept).flatten()
            if ids.numel() == 0:
                return
            kept[ids] = True
            n = ids.numel()
            parts.append(dict(
                frame=np.full(n, frame, dtype=np.int64), seed=np.full(n, seed, dtype=np.int64),
                env_id=ids.cpu().numpy(),
                root=task._humanoid_root_states[ids].cpu().numpy(),
                book=task._target_states[ids].cpu().numpy(),
                dof_pos=task._dof_pos[ids].cpu().numpy(),
                dof_vel=task._dof_vel[ids].cpu().numpy(),
                obs=task.obs_buf[ids].cpu().numpy(),
                history=task._hist_obs_batch[ids].cpu().numpy(),
            ))

        env.rollout(ckpt, seed, on_frame=capture_frame)
        print(f"[terminal-ab] capture seed {seed}: {int(kept.sum())}/{count}", flush=True)
    if not parts:
        raise RuntimeError(f"No held snapshots in {job['name']}.")
    data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    if len(data["frame"]) < job["minimum"]:
        raise RuntimeError(f"{job['name']} captured {len(data['frame'])}; minimum is {job['minimum']}.")
    path = out / (job["name"] + ".npz")
    atomic_npz(path, data)
    load_bank(path)
    return dict(path=str(path), sha256=checksum(path), count=len(data["frame"]), geometry=geometry,
                frames=dict(min=int(data["frame"].min()), max=int(data["frame"].max())),
                seeds=job["seeds"])


def bank_data(out, split):
    meta = json.loads((out / f"capture_{split}.json").read_text())
    path = out / f"capture_{split}.npz"
    if checksum(path) != meta["sha256"]:
        raise RuntimeError(f"Snapshot bank hash does not match {path}.")
    return path, meta, load_bank(path)


def install_task(it):
    launch.prepare(it)
    import utils.parse_task as parse
    from task import SkillMimicParahomeTerminalAB
    setattr(parse, TASK_NAME, SkillMimicParahomeTerminalAB)


def make_env_config(out, job, manifest, it, bank, geometry, weight):
    import yaml

    cfg = yaml.safe_load((REPO / it["cfg_env"]).read_text())
    common = cfg["env"]
    # Both training branches use this frozen snapshot sampler and allow deviations while the book is held.
    common.update(ownStartProb=0.0, atsSampler=False, state_init_random_prob=0.0, objTerminationDist=0.0)
    common["terminalAB"] = {
        "bank": str(bank) if bank else None, "seed": manifest["train_seed"], "weight": weight,
        "endpoint": geometry["endpoint"], "desk_top": geometry["desk_top"],
        "rotations": [geometry["endpoint_rotation"], geometry["endpoint_rotation_symmetric"]],
    }
    path = out / (job["name"] + "_env.yaml")
    payload = yaml.safe_dump(cfg, sort_keys=False)
    if path.is_file() and path.read_text() != payload:
        raise RuntimeError(f"The frozen environment settings changed for {job['name']}.")
    path.write_text(payload)
    return path


def load_checkpoint_cpu(path):
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def checkpoint_candidates(directory, arm):
    final = directory / f"{arm}.pth"
    numbered = sorted(directory.glob(f"{arm}_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].pth"), reverse=True)
    return ([final] if final.is_file() else []) + numbered[:1]


def train(out, manifest, job):
    it = L.load("fix-6")
    install_task(it)
    import torch
    from learning import skillmimic_agent

    bank, meta, _ = bank_data(out, "train")
    arm = job["arm"]
    weight = manifest["reward_weight"] if arm == "terminal" else 0.0
    cfg = make_env_config(out, job, manifest, it, bank, meta["geometry"], weight)
    target = SOURCE_EPOCH + manifest["extra_epochs"]
    branch_dir = out / "training" / arm
    checkpoint_dir = branch_dir / "nn"
    source = Path(manifest["checkpoint"])
    source_data = load_checkpoint_cpu(source)
    required = ("model", "epoch", "frame", "optimizer", "rng_state", "env_state", "running_mean_std")
    if any(source_data.get(key) is None for key in required) or int(source_data["epoch"]) != SOURCE_EPOCH:
        raise RuntimeError("Expected a complete training state from Fix6 epoch 3000.")
    source_frames = int(source_data["frame"])
    del source_data

    loaded_epoch, resume = SOURCE_EPOCH, source
    for candidate in checkpoint_candidates(checkpoint_dir, arm):
        try:
            state = load_checkpoint_cpu(candidate)
            epoch = int(state["epoch"])
        except (OSError, KeyError, RuntimeError, EOFError) as error:
            print(f"[terminal-ab] skipped invalid checkpoint {candidate}: {error}", flush=True)
            continue
        if not SOURCE_EPOCH < epoch <= target:
            raise RuntimeError(f"Checkpoint epoch {epoch} outside this experiment in {candidate}.")
        if epoch >= loaded_epoch:
            loaded_epoch, resume = epoch, candidate
        del state

    started = time.monotonic()
    if loaded_epoch < target:
        original = skillmimic_agent.SkillMimicAgent

        class BranchAgent(original):
            def restore_full_state(self, filename):
                super().restore_full_state(filename)
                if int(self.epoch_num) != loaded_epoch:
                    raise RuntimeError(f"Expected to resume at epoch {loaded_epoch}.")
                if resume == source:
                    seed = manifest["train_seed"]
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)

            def _get_mean_rewards(self):
                # The longer episodes may leave the reward meter empty for several epochs.
                # The upstream best-checkpoint code expects a reward vector immediately.
                if not self.game_rewards.current_size:
                    return np.full(self.value_size, -np.inf)
                return super()._get_mean_rewards()

        skillmimic_agent.SkillMimicAgent = BranchAgent
        os.environ["SMV2_RUN_NAME"] = arm
        # CommonAgent trains the epoch equal to max_epochs + 1 before it exits.
        argv = ["skillmimic/run.py"] + L.base_args(dict(it, task=TASK_NAME, cfg_env=str(cfg))) + [
            "--experiment", arm, "--num_envs", str(manifest["train_envs"]), "--episode_length", str(TRAIN_HORIZON),
            "--max_epochs", str(target - 1), "--seed", str(manifest["train_seed"]),
            "--output_path", str(branch_dir.parent) + "/", "--resume_from", str(resume), "--headless",
            "--horizon_length", str(PPO_HORIZON), "--minibatch_size", str(manifest["minibatch"]),
        ]
        print("[terminal-ab] training", " ".join(argv), flush=True)
        try:
            launch.run_main(argv)
        finally:
            skillmimic_agent.SkillMimicAgent = original
        resume = checkpoint_dir / f"{arm}.pth"
    state = load_checkpoint_cpu(resume)
    epoch, frames = int(state["epoch"]), int(state["frame"])
    expected_frames = source_frames + manifest["extra_epochs"] * manifest["train_envs"] * PPO_HORIZON
    if epoch != target or frames != expected_frames:
        raise RuntimeError(f"{arm} reached epoch/frame {epoch}/{frames}, expected {target}/{expected_frames}.")
    if "terminal_ab_reset_count" not in state.get("env_state", {}):
        raise RuntimeError("Branch checkpoint has no post-grasp reset audit.")
    resets = state["env_state"]["terminal_ab_reset_count"]
    if resets.numel() != manifest["train_envs"] or int(resets.min()) <= 0:
        raise RuntimeError("The branch did not use the matched snapshot sampler.")
    bonus_samples = state["env_state"]["terminal_ab_bonus_samples"]
    bonus_sum = state["env_state"]["terminal_ab_bonus_sum"]
    if (weight == 0 and (bonus_samples != 0 or bonus_sum != 0)) or (weight > 0 and not bonus_sum > 0):
        raise RuntimeError(f"Unexpected reward audit for {arm}: {bonus_samples} samples, sum {bonus_sum}.")
    return dict(arm=arm, checkpoint=str(resume), sha256=checksum(resume), epoch=epoch, frame=frames,
                added_transitions=frames - source_frames, weight=weight, bank_sha256=meta["sha256"],
                resets=int(resets.sum()), elapsed_seconds=time.monotonic() - started,
                segment_epochs=target - loaded_epoch, bonus_samples=bonus_samples, bonus_sum=bonus_sum)


def evaluate(out, manifest, job):
    arm, condition = job["arm"], job["condition"]
    it = L.load("fix-6")
    install_task(it)
    if arm == "fix6":
        ckpt = manifest["checkpoint"]
    else:
        audit = json.loads((out / f"train_{arm}.json").read_text())
        ckpt = audit["checkpoint"]
        if checksum(ckpt) != audit["sha256"]:
            raise RuntimeError(f"Checkpoint changed since {arm} completed.")
    bank_path, meta, heldout = bank_data(out, "test")
    capture_train = json.loads((out / "capture_train.json").read_text())
    if set(meta["seeds"]) & set(capture_train["seeds"]):
        raise RuntimeError("Train and held-out capture seeds must differ.")
    geometry = meta["geometry"]
    paired = condition == "post_grasp"
    cfg = make_env_config(out, job, manifest, it, bank_path if paired else None, geometry, weight=0.0)
    num_envs = len(heldout["frame"]) if paired else job["envs"]
    horizon = TRAIN_HORIZON if paired else FULL_HORIZON
    env = RO.Env("fix-6", num_envs, horizon=horizon, start_frame=2, seed=job["seeds"][0], first_checkpoint=ckpt,
                 overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    rows, drift = [], []
    cases = (False,) if paired else (False, True)
    for perturb in cases:
        cell = condition if not perturb else "full_perturbed"
        for seed in job["seeds"]:
            trace, info = env.rollout(ckpt, seed, perturb=perturb)
            valid = trace["alive"] & (
                trace["obj"][..., 2] >= 0.15)  # count only before a floor drop after grasp
            if paired:
                valid = np.logical_and.accumulate(valid, axis=0)
            functional, carry, _ = goal_masks(trace["obj"], trace["obj_rot"], trace["wrist_d"], valid, geometry)
            delta = np.linalg.norm(trace["obj"] - np.asarray(geometry["endpoint"]), axis=-1)
            held = (trace["wrist_d"] <= 0.30) & (trace["obj"][..., 2] >= geometry["desk_top"] + 0.05)
            strict = end_streak(functional, HOLD_STEPS)
            carry_success = end_streak(carry, 5)
            positional = (held & valid & (delta <= 0.10)).any(axis=0)
            v1, _ = score(env, trace, info, dict(cell=cell, seed=seed)) if not paired else (None, None)
            for e in range(num_envs):
                row = dict(
                    env=e, seed=seed, cell=cell, terminal_success=bool(strict[e]), carry=bool(carry_success[e]),
                    position_reached=bool(positional[e]), fell=bool(trace["fall_t"][e] >= 0),
                    best_distance=float(delta[:, e][held[:, e] & valid[:, e]].min()) if
                    (held[:, e] & valid[:, e]).any() else None,
                )
                if paired:
                    row.update(snapshot_seed=int(heldout["seed"][e]), snapshot_env=int(heldout["env_id"][e]),
                               snapshot_phase=int(heldout["frame"][e]))
                else:
                    row.update(lift=bool(v1["episodes"][e]["lift_success"]),
                               v1_strict=bool(v1["episodes"][e]["task_success"]))
                rows.append(row)
            if paired:
                restored = env.task._last_restore
                if not restored:
                    raise RuntimeError("The paired test did not restore its held-out states.")
                drift.append(dict(seed=seed, restore_error=restored))
            print(f"[terminal-ab] {arm} {cell} seed {seed}: terminal success {strict.sum()}/{num_envs}", flush=True)
    return dict(rows=rows, arm=arm, checkpoint=ckpt, bank_sha256=meta["sha256"] if paired else None,
                restore_checks=drift)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--job", required=True)
    args = p.parse_args()
    manifest = json.loads((args.out / "manifest.json").read_text())
    job = next(stage for stage in manifest["jobs"] if stage["name"] == args.job)
    begin = time.monotonic()
    dispatch = {"capture": capture, "train": train, "evaluate": evaluate}
    result = dispatch[job["kind"]](args.out, manifest, job)
    atomic_json(args.out / (job["name"] + ".json"),
                dict(job=job, total_seconds=time.monotonic() - begin, **result))


if __name__ == "__main__":
    main()
