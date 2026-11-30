"""Record source interventions and replay early and delayed policy changes in the same slots."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np

from timing_protocol import (FULL_HORIZON, FLOOR, PUSH_STEPS, RECOVERY_WINDOW, advance, assign_doses, atomic_json, atomic_npz,
                             calibration_grid, checksum, late_case, match_mask, position_drift, reachable, reference_name)
from replay_sim import ReplayRun, extract_state, goal_masks, end_streak
from simulate import install_task, make_env_config, L, RO, TASK_NAME
from protocol import EARLY_WINDOW, HOLD_STEPS, READY_STEPS, START_FRAME, stable_hold


class TimingRun(ReplayRun):
    def __init__(self, env, manifest, job, recorded, recipes):
        super().__init__(env, manifest, job, recorded)
        if recorded is None:
            self.desired, self.delta, self.angles = assign_doses(job, recipes)
            body = self.task.gym.get_actor_rigid_body_properties(self.task.envs[0], self.task._target_handles[0])
            # Angles are relative to the carry direction, so ±90° is transverse to the carry.
            direction = np.asarray(self.geometry["carry_direction"])
            angles = self.angles + np.arctan2(direction[1], direction[0])
            self.force = self.tensor(self.delta[:, None] * body[0].mass / (self.task.dt * PUSH_STEPS)
                                     * np.column_stack((np.cos(angles), np.sin(angles))))
        else:
            self.desired = recorded["desired"]
        self.desired_tensor = self.torch.as_tensor(self.desired, device=self.device)

    def run(self):
        torch, task, player = self.torch, self.task, self.player
        seed, n = self.job["seed"], self.env.num_envs
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        obs = player.env_reset()["obs"]
        player.get_batch_size(obs, 1)
        initial = {key: value.clone() for key, value in self.observe_state(obs).items()}
        when = ("early", "wait")
        snapshots = {tag: {key: torch.zeros_like(value) for key, value in initial.items()} for tag in when}
        snapshot_alive = {tag: torch.zeros(n, device=self.device, dtype=torch.bool) for tag in when}
        alive = torch.ones_like(snapshot_alive["early"])
        has_lifted = torch.zeros_like(alive)
        stable_count = torch.zeros(n, device=self.device, dtype=torch.long)
        unstable_count = torch.zeros_like(stable_count)
        keys = ("pulse_steps", "wait_steps", "early_signals")
        if self.recorded is None:
            scheduled = {key: torch.full_like(stable_count, -1) for key in keys}
        else:
            scheduled = {key: torch.as_tensor(self.recorded[key], device=self.device) for key in keys}
        pulses, wait, signal = (scheduled[key] for key in keys)
        # If the source stabilizes before a persistent abnormal signal, use the existing wait rule.
        sham_error = torch.zeros((), device=self.device)
        trace = {key: [] for key in ("book", "rot", "wrist_d", "stable", "reachable", "alive", "fell", "floor", "lift",
                                     "tracking_error")}
        actions = []
        for step in range(FULL_HORIZON):
            noise = torch.randn((n, task.num_actions), device=self.device, generator=self.noise)
            early = torch.where(signal >= 0, signal, wait)
            compare_at = {"early": early, "wait": wait}
            for tag, times in compare_at.items():
                ids = times == step
                if ids.any():
                    for key, value in self.observe_state(obs).items():
                        snapshots[tag][key][ids] = value[ids]
                    snapshot_alive[tag][ids] = alive[ids]
            if self.recorded is None:
                action = self.original.action(obs, noise)
                actions.append(action)
            else:
                switch = wait if self.job["arm"] == "wait" else early
                switched = (switch >= 0) & (step >= switch)
                action = self.recorded_actions[step]
                if switched.any():
                    alternate = self.alternate.action(obs, noise)
                    if self.job["arm"] == "sham" and (switch == step).any():
                        original = self.original.action(obs, noise)
                        sham_error = torch.maximum(sham_error, (alternate - original).abs().max())
                    action = torch.where(switched[:, None], alternate, action)
            apply = (pulses >= 0) & (pulses <= step) & (step < pulses + PUSH_STEPS)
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
            floor = has_lifted & (book[:, 2] < FLOOR)
            alive &= ~fell & ~floor
            has_lifted |= alive & (wrist <= 0.30) & (book[:, 2] >= self.geometry["desk_top"] + 0.05)
            lift = alive & (wrist <= self.env.hold_thr) & (book[:, 2] >= self.env.obj_z0 + 0.5 * self.env.ref_lift)
            error = (book - ref).norm(dim=-1)
            ready = stable_hold(error, wrist, book[:, 2], root[:, 2], alive, self.geometry["desk_top"])
            near = reachable(wrist, book[:, 2], root[:, 2], alive, self.geometry["desk_top"])
            active_push = (pulses >= 0) & (step < pulses + PUSH_STEPS - 1)
            stable_count = torch.where(ready & ~active_push, stable_count + 1, 0)
            unstable_count = torch.where(near & ~ready & (pulses >= 0) & (step >= pulses), unstable_count + 1, 0)
            if self.recorded is None:
                shot, go_wait, go_early = advance(
                    frame, step, pulses, wait, signal, stable_count, unstable_count, self.desired_tensor)
                pulses[shot] = step + 1
                stable_count[shot] = 0
                wait[go_wait] = step + 1
                signal[go_early] = step + 1
            for key, value in zip(trace, (book, task._target_states[:, 3:7], wrist, ready, near, alive,
                                          fell, floor, lift, error)):
                trace[key].append(value.clone())
        arrays = {key: torch.stack(values).cpu().numpy() for key, values in trace.items()}
        arrays.update({key: value.cpu().numpy() for key, value in scheduled.items()})
        arrays.update(desired=self.desired, delta=self.delta, angles=self.angles, force=self.force.cpu().numpy())
        arrays.update({"initial_" + key: value.cpu().numpy() for key, value in initial.items()})
        for tag in when:
            arrays.update({f"{tag}_{key}": value.cpu().numpy() for key, value in snapshots[tag].items()})
            arrays[f"{tag}_alive"] = snapshot_alive[tag].cpu().numpy()
        if self.recorded is None:
            arrays["actions"] = torch.stack(actions).cpu().numpy()
        return arrays, float(sham_error)

    def match(self, arrays, arm):
        if self.recorded is None:
            return np.ones(self.env.num_envs, dtype=bool), np.zeros(self.env.num_envs), np.zeros(self.env.num_envs)
        tag = "wait" if arm == "wait" else "early"
        drift = position_drift(extract_state(self.recorded, tag), extract_state(arrays, tag))
        ok = match_mask(drift, arrays[tag+"_alive"], self.recorded[tag+"_alive"])
        if arm == "wait":
            # The wait policy still follows the recorded prefix when the early policy first diverges.
            earlier = position_drift(extract_state(self.recorded, "early"), extract_state(arrays, "early"))
            ok_at_early = match_mask(earlier, arrays["early_alive"], self.recorded["early_alive"])
            has_wait = arrays["wait_steps"] >= 0
            ok = np.where(has_wait, ok & ok_at_early, ok_at_early)
            drift["book_m"] = np.where(has_wait, np.maximum(drift["book_m"], earlier["book_m"]), earlier["book_m"])
            drift["root_m"] = np.where(has_wait, np.maximum(drift["root_m"], earlier["root_m"]), earlier["root_m"])
        return ok, drift["book_m"], drift["root_m"]

    def score(self, arrays):
        geometry, arm = self.geometry, self.job["arm"]
        terminal, carry, _ = goal_masks(arrays["book"], arrays["rot"], arrays["wrist_d"], arrays["alive"], geometry)
        held = arrays["alive"] & (arrays["wrist_d"] <= 0.30) & (arrays["book"][..., 2] >= geometry["desk_top"] + 0.05)
        reached = (held & (np.linalg.norm(arrays["book"] - geometry["endpoint"], axis=-1) <= 0.10)).any(axis=0)
        success = end_streak(terminal, HOLD_STEPS)
        carried = end_streak(carry, 5)
        matched, book_drift, root_drift = self.match(arrays, arm)
        rows = []
        source_stability = arrays["stable"] if self.recorded is None else self.recorded["stable"]
        for i, (pulse, wait, signal) in enumerate(zip(arrays["pulse_steps"], arrays["wait_steps"], arrays["early_signals"])):
            pulse, wait, signal = (int(step) if step >= 0 else None for step in (pulse, wait, signal))
            early = signal if signal is not None else wait
            switch = {"fix6": None, "sham": early, "wait": wait, "early": early}[arm]
            late = late_case(signal, first_stable(source_stability[:, i], signal))
            early_window = slice(switch, switch + EARLY_WINDOW) if switch is not None else None
            end_of_push = None if pulse is None else pulse + PUSH_STEPS
            regain_from = signal if signal is not None else end_of_push
            regain = first_stable(arrays["stable"][:, i], regain_from)
            hard = arrays["fell"][:, i] | arrays["floor"][:, i]
            hard_before_signal = pulse is not None and bool(
                hard[pulse:min(early if early is not None else FULL_HORIZON, pulse+RECOVERY_WINDOW)].any())
            rows.append(dict(
                cell=self.job["cell"], split=self.job["split"], seed=self.job["seed"], env=i, arm=arm,
                requested_pulse_frame=int(self.desired[i]), impulse_step=pulse, impulse_end_step=end_of_push,
                delta_v=float(self.delta[i]),
                direction_deg=float(np.rad2deg(self.angles[i])), first_unstable_step=signal,
                wait_step=wait, switch_step=switch, late_reachable=late, hard_before_signal=hard_before_signal,
                stable_reentry_step=regain, stable_within_60=(regain is not None),
                steps_to_stability=None if regain is None else regain-regain_from,
                steps_left_at_signal=None if signal is None else FULL_HORIZON-signal,
                terminal_success=bool(success[i]), carry=bool(carried[i]), position_reached=bool(reached[i]),
                lift=bool(arrays["lift"][:, i].any()), fell=bool(arrays["fell"][:, i].any()),
                hit_floor=bool(arrays["floor"][:, i].any()),
                early_grip_loss=None if early_window is None else bool(end_streak(~held[early_window, i], READY_STEPS)),
                early_fall=None if early_window is None else bool(arrays["fell"][early_window, i].any()),
                matched_at_decision=bool(matched[i]) if early is not None else None,
                book_drift_m=float(book_drift[i]) if early is not None else None,
                root_drift_m=float(root_drift[i]) if early is not None else None,
            ))
        return rows


def first_stable(ready, start):
    if start is None:
        return None
    until = ready[start:start+RECOVERY_WINDOW]
    if len(until) < READY_STEPS:
        return None
    found = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(until, READY_STEPS).all(axis=-1))
    return int(found[0]) + start + READY_STEPS if len(found) else None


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
    design_sha = None
    if job["split"] == "dev":
        recipes = calibration_grid()
    else:
        design_path = args.out / "design.json"
        recipes = json.loads(design_path.read_text())["recipes"]
        design_sha = checksum(design_path)
    if job["arm"] != "fix6":
        meta = json.loads((args.out / (reference_name(job) + ".json")).read_text())
        path = args.out / meta["trace"]
        reference_sha = checksum(path)
        if reference_sha != meta["trace_sha256"]:
            raise RuntimeError("Recorded Fix6 actions changed since the source run.")
        with np.load(path, allow_pickle=False) as data:
            reference = {key: data[key] for key in data.files}
    it = L.load("fix-6")
    install_task(it)
    cfg = make_env_config(args.out, job, manifest, it, None, manifest["geometry"], 0.0)
    env = RO.Env("fix-6", job["groups"], start_frame=START_FRAME, horizon=FULL_HORIZON, seed=job["seed"],
                 first_checkpoint=manifest["checkpoints"]["fix6"], overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))
    run = TimingRun(env, manifest, job, reference, recipes)
    with env.torch.inference_mode():
        arrays, sham_error = run.run()
    if sham_error > 1e-6:
        raise RuntimeError(f"Same-input Fix6 action mismatch: {sham_error}.")
    rows = run.score(arrays)
    print(f"[recovery timing] {job['name']} impulses {sum(r['impulse_step'] is not None for r in rows)}, "
          f"late reachable {sum(r['late_reachable'] for r in rows)}, final success "
          f"{sum(r['terminal_success'] for r in rows)}/{len(rows)}", flush=True)
    path = args.out / (job["name"] + ".npz")
    atomic_npz(path, arrays)
    atomic_json(args.out / (job["name"] + ".json"), dict(
        job=job, trace=path.name, rows=rows, trace_sha256=checksum(path), prefix_sha256=reference_sha,
        design_sha256=design_sha, sham_action_max_difference=sham_error, elapsed_seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
