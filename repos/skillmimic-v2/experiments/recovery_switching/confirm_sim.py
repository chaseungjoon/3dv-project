"""Record new Fix6 sources, branch in the same slots, and replay selected recorded inputs with cameras."""
import argparse
import json
from pathlib import Path

import numpy as np

from confirm_config import atomic_json, cases_from_source, checksum
from delay_config import FULL_HORIZON, START_FRAME
from delay_sim import DelayRun, TRACE_FIELDS, compare_prefix, score_rows
from smoke_sim import SmokeRun, load_trace, snapshot_errors
from smoke_video import SmokeCameras, VIDEO_EVENTS
from timing_sim import L, RO, TASK_NAME, atomic_npz, install_task, make_env_config
from transfer_sim import TransferRun


class SourceRun(TransferRun, SmokeRun):
    pass


class BranchRun(DelayRun, SmokeRun):
    pass


def make_env(out, plan, job, camera=None):
    iteration = L.load("fix-6")
    install_task(iteration)
    cfg = make_env_config(out, job, plan, iteration, None, plan["geometry"], 0.0)
    if checksum(cfg) not in plan["env_sha256"]:
        raise ValueError("Confirmation environment differs from development.")
    return RO.Env("fix-6", job["groups"], start_frame=START_FRAME, horizon=FULL_HORIZON,
                  seed=job["seed"], first_checkpoint=plan["checkpoints"]["fix6"], cameras=camera,
                  overrides=dict(task=TASK_NAME, cfg_env=str(cfg)))


def extend_matches(plan, source, branch, rows):
    checked = set(plan["matching_limits"]) - {"book_m", "root_m", "book_speed_m_s", "book_rotation_rad",
                                                "dof_rms_rad", "history_rms", "phase_error"}
    for tag in ("initial", "early"):
        metrics = snapshot_errors(source, branch, tag)
        for row in rows:
            if tag == "early" and row["decision_kind"] == "no_decision":
                continue
            i = row["env"]
            for field, values in metrics.items():
                value = float(values[i])
                row[f"{tag}_{field}"] = value if np.isfinite(value) else None
                if field in checked and (not np.isfinite(value) or value > plan["matching_limits"][field]):
                    row["match_reasons"].append(f"{tag}_{field}")
            row["matched_at_decision"] = not row["match_reasons"]


def source_data(out, seed):
    receipt = json.loads((out / f"seed_{seed}_F.json").read_text())
    return receipt, load_trace(out, receipt)


def evaluate(out, plan, job):
    env = make_env(out, plan, job)
    seed, arm = job["seed"], job["arm"]
    source_sha = None
    with env.torch.inference_mode():
        if arm == "F":
            run = SourceRun(env, plan, dict(job, arm="fix6"), None, plan["design"])
            arrays, _ = run.run()
            cases = cases_from_source(plan, run.score(arrays))
            rows = score_rows(cases, arm, run.geometry, arrays, rng_offset=plan["rng_offset"])
        else:
            receipt, source = source_data(out, seed)
            source_sha = receipt["trace_sha256"]
            cases = receipt["cases"]
            run = BranchRun(env, plan, dict(job, arm="early"), source, plan["design"]["recipes"])
            actions = env.torch.empty_like(run.recorded_actions)
            step = 0
            env_step = env.player.env_step

            def capture_action(player_env, action):
                nonlocal step
                actions[step].copy_(action)
                step += 1
                return env_step(player_env, action)

            env.player.env_step = capture_action
            arrays, _ = run.run_branch(cases, arm)
            if step != FULL_HORIZON:
                raise ValueError("The action recording is incomplete.")
            rows = score_rows(cases, arm, run.geometry, arrays, arrays["switch_steps"], plan["rng_offset"])
            compare_prefix(plan, source, arrays, rows)
            extend_matches(plan, source, arrays, rows)
            arrays = {key: arrays[key] for key in (*TRACE_FIELDS, "switch_state", "switch_steps")}
            arrays["actions"] = actions.cpu().numpy()

    trace = out / f"{job['name']}.npz"
    atomic_npz(trace, arrays)
    atomic_json(out / f"{job['name']}.json", dict(job=job, cases=cases, rows=rows, trace=trace.name,
                trace_sha256=checksum(trace), source_sha256=source_sha, control_dt_s=float(env.task.dt)))


class ConfirmCameras(SmokeCameras):
    def record_branch(self, player, arm, rows):
        import cv2
        from render import Writer

        prefix = f"seed_{rows[0]['seed']}_{arm}"
        steps = {row["env"]: row["handoff_step"] for row in rows}
        step = 0
        env_step = player.env_step
        for slot in self.slots:
            self.writers[slot] = Writer(str(self.out / f"{prefix}_slot{slot:03}.partial.mp4"),
                                        (2*self.W, self.H), fps=1.0/self.env.task.dt)

        def capture(*args, **kwargs):
            nonlocal step
            result = env_step(*args, **kwargs)
            for slot, views in self.capture({"obj": self.env.task._target_states[:, :3]}).items():
                frame = np.hstack([image for image, _, _ in views])
                active = "B" if steps[slot] is not None and step >= steps[slot] else "Fix6"
                cv2.rectangle(frame, (0, 0), (304, 23), (24, 24, 24), -1)
                cv2.putText(frame, f"{arm} | {active} | slot {slot:03} | step {step:03}", (7, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
                self.writers[slot].add(frame)
            step += 1
            return result

        player.env_step = capture


def video(out, plan, name):
    spec = json.loads((out / "video_plan.json").read_text())[name]
    headless = json.loads((out / f"{spec['receipt']}.json").read_text())
    seed, arm = headless["job"]["seed"], headless["job"]["arm"]
    source_receipt, source = source_data(out, seed)
    if headless["source_sha256"] != source_receipt["trace_sha256"]:
        raise ValueError("The video source does not match the selected rollout.")
    baseline = load_trace(out, headless)
    slots = spec["slots"]
    folder = out / "videos"
    folder.mkdir(exist_ok=True)
    cameras = ConfirmCameras(slots, folder)
    job = dict(headless["job"], name=name, arm="early")
    env = make_env(out, plan, job, camera=cameras)
    try:
        cameras.record_branch(env.player, arm, [headless["rows"][slot] for slot in slots])
        with env.torch.inference_mode():
            run = BranchRun(env, plan, job, dict(source, actions=baseline["actions"]), plan["design"]["recipes"])
            arrays, _ = run.run_branch(headless["cases"], "F")
    finally:
        cameras.close()

    observed = score_rows(headless["cases"], arm, run.geometry, dict(source, **arrays), rng_offset=plan["rng_offset"])
    clips = []
    for slot in slots:
        stem = f"seed_{seed}_{arm}_slot{slot:03}"
        partial = folder / f"{stem}.partial.mp4"
        clip = folder / f"{stem}.mp4"
        if not partial.is_file() or not partial.stat().st_size:
            raise ValueError(f"Camera did not produce {partial}.")
        partial.replace(clip)
        expected = {event: headless["rows"][slot][event] for event in VIDEO_EVENTS}
        actual = {event: observed[slot][event] for event in VIDEO_EVENTS}
        steps = [row["episode_end_step"] for row in (headless["rows"][slot], observed[slot])]
        limit = min(FULL_HORIZON if step is None else step + 1 for step in steps)
        distance = np.linalg.norm(arrays["book"][:limit, slot] - baseline["book"][:limit, slot], axis=-1)
        clips.append(dict(path=str(clip.relative_to(out)), sha256=checksum(clip), arm=arm,
                          episode_id=headless["rows"][slot]["episode_id"], headless=expected,
                          camera=actual, events_match=expected == actual, max_book_distance_m=float(distance.max())))
    atomic_json(out / f"{name}.json", dict(spec=spec, headless_sha256=headless["trace_sha256"], clips=clips))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.out / "manifest.json").read_text())
    if args.video:
        return video(args.out, plan, args.name)
    job = next(job for job in plan["jobs"] if job["name"] == args.name)
    if args.retry:
        job = dict(job, name=f"{job['name']}_retry")
    evaluate(args.out, plan, job)


if __name__ == "__main__":
    main()
