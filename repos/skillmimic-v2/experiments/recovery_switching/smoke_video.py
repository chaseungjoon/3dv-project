"""Capture evidence from an isolated camera replay of the immediate-B arm."""
import argparse
import json
from pathlib import Path

import numpy as np

from smoke_config import atomic_json, checksum
from smoke_sim import evaluate, load_receipt
from render import Cameras, Writer


VIDEO_EVENTS = ("success_step", "first_floor_step", "first_fall_step", "handoff_step")


class SmokeCameras(Cameras):
    def __init__(self, slots, out):
        super().__init__(width=320, height=240)
        self.slots, self.out = slots, out
        self.writers = {}

    def install(self, task_cls):
        plain = task_cls._build_env
        super().install(task_cls)
        with_cameras = task_cls._build_env

        def build(task, env_id, env_ptr, asset):
            builder = with_cameras if env_id in self.slots else plain
            builder(task, env_id, env_ptr, asset)

        task_cls._build_env = build

    def record(self, player):
        import cv2

        step = 0
        env_step = player.env_step
        for slot in self.slots:
            path = self.out / f"early_slot{slot:03}.partial.mp4"
            self.writers[slot] = Writer(str(path), (2 * self.W, self.H), fps=1.0 / self.env.task.dt)

        def capture(*args, **kwargs):
            nonlocal step
            result = env_step(*args, **kwargs)
            images = self.capture({"obj": self.env.task._target_states[:, :3]})
            for slot, views in images.items():
                frame = np.hstack([image for image, _, _ in views])
                cv2.rectangle(frame, (0, 0), (280, 22), (24, 24, 24), -1)
                cv2.putText(frame, f"Immediate B | slot {slot:03} | step {step:03}", (7, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                self.writers[slot].add(frame)
            step += 1
            return result

        player.env_step = capture

    def close(self):
        for writer in self.writers.values():
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    plan = json.loads((out / "manifest.json").read_text())
    headless = load_receipt(out, "early")
    source_rows = headless["rows"]
    selection = {event: next((row["env"] for row in source_rows if row[event] is not None), None)
                 for event in VIDEO_EVENTS}
    slots = sorted({slot for slot in selection.values() if slot is not None} or {0})
    video_dir = out / "videos"
    video_dir.mkdir(exist_ok=True)
    cameras = SmokeCameras(slots, video_dir)
    try:
        result, _ = evaluate(out, plan, dict(headless["job"], name="camera_early"), camera=cameras)
    finally:
        cameras.close()

    clips = []
    for slot in slots:
        partial = video_dir / f"early_slot{slot:03}.partial.mp4"
        path = video_dir / f"early_slot{slot:03}.mp4"
        if not partial.is_file() or partial.stat().st_size == 0:
            raise RuntimeError(f"Video writer produced no frames in {partial}.")
        partial.replace(path)
        expected = {key: source_rows[slot][key] for key in VIDEO_EVENTS}
        observed = {key: result["rows"][slot][key] for key in VIDEO_EVENTS}
        clips.append(dict(episode_id=source_rows[slot]["episode_id"], path=str(path.relative_to(out)),
                          sha256=checksum(path), headless=expected, camera=observed, exact_match=expected == observed))
    atomic_json(out / "video_receipt.json", dict(selection=selection, clips=clips, control_dt_s=result["control_dt_s"],
                                                headless_trace_sha256=headless["trace_sha256"]))


if __name__ == "__main__":
    main()
