"""GPU worker: evaluate one policy in the closed-loop D0 system (moderate push or no push), or record camera
clips of one policy in that system."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import rf_config as C
from confirm_config import cases_from_source
from confirm_sim import SourceRun, make_env
from delay_sim import TRACE_FIELDS, score_rows
from retrain_sim import SwitchingPolicy, capture_events
from simulate import Policy
from smoke_video import SmokeCameras
from timing_sim import atomic_npz


class VelocityLog:
    """Simulator book velocity after every control step, to check the finite differences used on old traces."""

    def __init__(self, env):
        self.values = []
        step = env.player.env_step

        def logged(player_env, action):
            result = step(player_env, action)
            self.values.append(env.task._target_states[:, 7:13].clone())
            return result

        env.player.env_step = logged

    def array(self):
        import torch
        return torch.stack(self.values).cpu().numpy()


class ClipCameras(SmokeCameras):
    """Two views per recorded slot with the controller, goal distance, angle and book speed written on each frame."""

    def record(self, env, switching, events, label, geometry):
        import cv2
        import torch
        from render import Writer

        task, step = env.task, 0
        endpoint = torch.tensor(geometry["endpoint"], device=task.device, dtype=torch.float32)
        rotations = torch.tensor([geometry["endpoint_rotation"], geometry["endpoint_rotation_symmetric"]],
                                 device=task.device, dtype=torch.float32)
        for slot in self.slots:
            self.writers[slot] = Writer(str(self.out / f"{label}_slot{slot:03}.partial.mp4"), (2 * self.W, self.H),
                                        fps=1.0 / task.dt)
        env_step = env.player.env_step

        def capture(*args, **kwargs):
            nonlocal step
            result = env_step(*args, **kwargs)
            book = task._target_states
            distance = (book[:, :3] - endpoint).norm(dim=-1)
            dot = (book[:, 3:7] @ rotations.T).abs().amax(dim=-1).clamp(0, 1)
            angle = 2 * torch.rad2deg(dot.acos())
            speed = book[:, 7:10].norm(dim=-1)
            if events and switching.alternate is not None:
                early = torch.where(events["signal"] >= 0, events["signal"], events["wait"])
                active = (early >= 0) & (step >= early)
            else:
                active = torch.zeros_like(distance, dtype=torch.bool)
            for slot, views in self.capture({"obj": book[:, :3]}).items():
                frame = np.hstack([image for image, _, _ in views])
                text = (f"{label} | {'B' if active[slot] else 'Fix6'} | slot {slot:03} | step {step:03} | "
                        f"d {100 * distance[slot]:.0f} cm | {angle[slot]:.0f} deg | v {speed[slot]:.2f} m/s")
                cv2.rectangle(frame, (0, 0), (2 * self.W, 23), (24, 24, 24), -1)
                cv2.putText(frame, text, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
                self.writers[slot].add(frame)
            step += 1
            return result

        env.player.env_step = capture


def rollout(out, plan, job, camera=None):
    events = capture_events()
    env = make_env(out, plan, job, camera=camera)
    checkpoint = C.checkpoint(out, plan, job["policy"])
    with env.torch.inference_mode():
        run = SourceRun(env, plan, dict(job, arm="fix6", split="retrain", cell="d0"), None, plan["design"])
        if job["condition"] == "normal":
            # Same pulse schedule and handoff rule; the push itself carries no force.
            run.force = run.force * 0
            run.delta = run.delta * 0
        alternate = None if checkpoint is None else Policy(env, checkpoint)
        run.original = SwitchingPolicy(run.original, alternate, events)
        if camera is not None:
            camera.record(env, run.original, events, job["name"][len("video_"):], plan["geometry"])
        velocity = VelocityLog(env)
        arrays, _ = run.run()
        arrays["book_velocity"] = velocity.array()
        dt = float(env.task.dt)
    cases = cases_from_source(plan, run.score(arrays))
    rows = score_rows(cases, "F" if checkpoint is None else "D0", run.geometry, arrays, rng_offset=plan["rng_offset"])
    for row in rows:
        row.pop("book_state_at_switch", None)
        row.pop("root_state_at_switch", None)
        row.update(policy=job["policy"], push=job["condition"], floor=row["first_floor_step"] is not None,
                   fall=row["first_fall_step"] is not None, grip_loss=row["first_grip_loss_step"] is not None)
    if checkpoint is not None and not run.original.switched_steps and any(r["handoff_step"] is not None for r in rows):
        raise RuntimeError("Planned handoffs were scored but the evaluated policy never acted.")
    return checkpoint, arrays, rows, run.original.switched_steps, dt


def evaluate(out, plan, job):
    checkpoint, arrays, rows, switched, dt = rollout(out, plan, job)
    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, {key: arrays[key] for key in (*TRACE_FIELDS, "pulse_steps", "wait_steps", "early_signals",
                                                    "book_velocity")})
    C.atomic_json(out / f"{job['name']}.json", dict(job=job, checkpoint=checkpoint, rows=rows, trace=trace.name,
                  trace_sha256=C.checksum(trace), switched_steps=switched, dt=dt))


def contact_sheet(clip, steps, path):
    """One row per chosen step from an encoded clip."""
    import cv2
    capture = cv2.VideoCapture(str(clip))
    frames = []
    for step in steps:
        capture.set(cv2.CAP_PROP_POS_FRAMES, step)
        ok, image = capture.read()
        if ok:
            frames.append(image)
    capture.release()
    if frames:
        cv2.imwrite(str(path), np.vstack(frames))
    return len(frames)


def video(out, plan, job):
    folder = out / "videos"
    folder.mkdir(exist_ok=True)
    cameras = ClipCameras(job["slots"], folder)
    try:
        checkpoint, arrays, rows, _, dt = rollout(out, plan, job, camera=cameras)
    finally:
        cameras.close()
    label = job["name"][len("video_"):]
    clips = []
    for slot in job["slots"]:
        partial, clip = folder / f"{label}_slot{slot:03}.partial.mp4", folder / f"{label}_slot{slot:03}.mp4"
        if not partial.is_file() or not partial.stat().st_size:
            raise ValueError(f"The camera did not produce {partial}.")
        partial.replace(clip)
        row = next(row for row in rows if row["env"] == slot)
        handoff, success = row["handoff_step"], row["success_step"]
        last = arrays["book"].shape[0] - 1 if row["episode_end_step"] is None else int(row["episode_end_step"])
        if success is not None:
            steps = [handoff, success - 9, success, min(success + 40, last), last]
        else:
            distance = np.linalg.norm(arrays["book"][:, slot] - np.asarray(plan["geometry"]["endpoint"]), axis=-1)
            closest = int(np.argmin(distance[: last + 1]))
            steps = [handoff, closest, last]
        steps = [int(s) for s in steps if s is not None]
        sheet = folder / f"{label}_slot{slot:03}.png"
        contact_sheet(clip, steps, sheet)
        speed = np.linalg.norm(arrays["book_velocity"][:, slot, :3], axis=-1)
        clips.append(dict(slot=slot, clip=str(clip.relative_to(out)), sheet=str(sheet.relative_to(out)),
                          sheet_steps=steps, handoff_step=handoff, success_step=success,
                          terminal_success=row["terminal_success"], floor=row["floor"], fall=row["fall"],
                          episode_end_step=last,
                          success_window_speed=None if success is None else
                          [float(v) for v in speed[success - 9: success + 1]]))
    C.atomic_json(out / f"{job['name']}.json", dict(job=job, checkpoint=checkpoint, dt=dt, clips=clips,
                  success=float(np.mean([row["terminal_success"] for row in rows]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    {"eval": evaluate, "video": video}[job["kind"]](args.out, plan, job)


if __name__ == "__main__":
    main()
