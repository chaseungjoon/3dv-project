"""CPU tests for matching tolerances and prefix-preserving resume."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from replay_config import ARMS, atomic_json, checkpoint_path, jobs, match_mask, position_drift, stem
from replay_runner import execute, read_completed


class MatchingTest(unittest.TestCase):
    def test_equal_slots_match_quaternion_sign_and_phase(self):
        state = {
            "book": np.zeros((3, 13)), "root": np.zeros((3, 13)), "dof": np.zeros((3, 4)),
            "history": np.zeros((3, 2, 8)), "phase": np.zeros((3, 6)),
        }
        state["book"][:, 6] = 1
        replay = {name: value.copy() for name, value in state.items()}
        replay["book"][0, 6] = -1
        replay["book"][1, 0] = 0.027
        replay["phase"][2, :] = 0.1
        drift = position_drift(state, replay)
        self.assertEqual(drift["book_rotation_rad"].tolist(), [0, 0, 0])
        good = np.array([True, True, True])
        self.assertEqual(match_mask(drift, good, good).tolist(), [True, False, False])
        self.assertFalse(match_mask(drift, np.zeros(3, dtype=bool), good).any())

    def test_all_seed_groups_record_fix6_before_replays(self):
        plan = jobs(False)
        self.assertEqual(len(plan), 36)
        self.assertEqual({job["seed"] for job in plan} & {job["seed"] for job in jobs(True)}, set())
        for start in range(0, len(plan), len(ARMS)):
            group = plan[start:start+len(ARMS)]
            self.assertEqual(tuple(job["arm"] for job in group), ARMS)
            self.assertEqual(len({stem(job) for job in group}), 1)


class ResumeTest(unittest.TestCase):
    @staticmethod
    def fake(out, job):
        trace = out / (job["name"] + ".npz")
        trace.touch()
        rows = []
        for i in range(job["groups"]):
            rows.append(dict(
                cell=job["cell"], seed=job["seed"], env=i, arm=job["arm"], terminal_success=job["arm"] == "handoff",
                carry=True, lift=True, position_reached=True, post_switch_success=job["arm"] == "handoff",
                early_grip_loss=False, early_fall=False, switch_step=85, impulse_step=None, disrupted=False,
                book_drift=0., root_drift=0., book_speed_drift=0., book_angle_drift=0.,
                dof_drift=0., history_drift=0., phase_drift=0., initial_book_drift=0., initial_root_drift=0.,
                matched_pre_switch=True, alive_at_switch=True,
            ))
        atomic_json(checkpoint_path(out, job), dict(
            job=job, rows=rows, trace=trace.name, trace_sha256=job["name"],
            prefix_sha256=None if job["arm"] == "fix6" else stem(job)+"_fix6",
            elapsed_seconds=1.0, sham_action_max_difference=0.0,
        ))

    def test_interrupt_resumes_only_missing_arm_with_saved_prefix(self):
        plan = jobs(True)
        manifest = dict(jobs=plan, profile="smoke", git_commit="first")
        calls = []
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            out = Path(folder)

            def stop_in_sham(out, name):
                calls.append(name)
                if name == plan[1]["name"]:
                    raise KeyboardInterrupt
                self.fake(out, plan[0])

            self.assertEqual(execute(out, manifest, worker=stop_in_sham), 130)
            saved_prefix = checkpoint_path(out, plan[0]).read_bytes()
            self.assertEqual(len(read_completed(out, manifest)), 1)

            def finish(out, name):
                calls.append(name)
                self.fake(out, next(job for job in plan if job["name"] == name))

            self.assertEqual(execute(out, dict(manifest, git_commit="second"), worker=finish), 0)
            self.assertEqual(calls, [j["name"] for j in plan[:2]] + [j["name"] for j in plan[1:]])
            self.assertEqual(checkpoint_path(out, plan[0]).read_bytes(), saved_prefix)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["stages_done"], 6)
            self.assertEqual(summary["metrics"]["clean"]["matching"]["matched_n"], 32)

    def test_mismatched_recorded_actions_are_rejected_on_resume(self):
        plan = jobs(True)
        manifest = dict(jobs=plan, profile="smoke")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for job in plan[:2]:
                self.fake(out, job)
            path = checkpoint_path(out, plan[1])
            item = json.loads(path.read_text())
            item["prefix_sha256"] = "different recorded prefix"
            atomic_json(path, item)
            with self.assertRaisesRegex(ValueError, "Invalid or unmatched"):
                read_completed(out, manifest)
