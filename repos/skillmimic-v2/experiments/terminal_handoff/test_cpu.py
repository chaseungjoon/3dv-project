"""CPU regression tests for resume and policy-switch gating."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from protocol import ARMS, START_MAX, START_MIN, atomic_json, handoff_events, jobs, stable_hold
from runner import execute, read_completed, run_identity


class HandoffTest(unittest.TestCase):
    def test_three_stable_frames_and_phase_range(self):
        intact = stable_hold(np.array([0.17, 0.19, 0.13, 0.17]), np.array([0.26, 0.25, 0.28, 0.26]),
                             np.array([0.95]*4), np.array([0.75]*4), np.array([True, True, True, False]), 0.716)
        self.assertEqual(intact.tolist(), [True, False, False, False])
        streak = np.array([3, 2, 4])
        switched = np.array([-1, -1, 91])
        prior = np.array([-1, -1, -1])
        for frame in (START_MIN - 1, START_MAX + 1):
            switch, pulse = handoff_events(frame, streak, switched, prior, False)
            self.assertFalse(switch.any() or pulse.any())
        switch, pulse = handoff_events(START_MIN, streak, switched, prior, False)
        self.assertEqual(switch.tolist(), [True, False, False])
        self.assertFalse(pulse.any())

    def test_impulse_precedes_first_eligible_switch(self):
        streak = np.array([3, 2, 3])
        previous = np.array([-1, -1, -1])
        impact = np.array([-1, 70, 70])
        switch, pulse = handoff_events(START_MIN + 1, streak, previous, impact, True)
        self.assertEqual(switch.tolist(), [False, False, True])
        self.assertEqual(pulse.tolist(), [True, False, False])


class ResumeTest(unittest.TestCase):
    @staticmethod
    def fake_result(out, job):
        name = job["name"]
        rows = []
        for env in range(job["groups"]):
            for arm in ARMS:
                rows.append(dict(
                    seed=job["seed"], env=env, arm=arm, cell=job["cell"],
                    switch_step=85, impulse_step=None, disrupted=False, terminal_success=arm == "handoff",
                    post_switch_success=arm == "handoff", early_grip_loss=False, early_fall=False,
                    lift=True, carry=True, position_reached=True, book_drift=0.0, root_drift=0.0,
                    book_angle_drift=0.0, dof_drift=0.0, history_drift=0.0,
                ))
        trace = out / (name + ".npz")
        trace.touch()
        atomic_json(out / (name + ".json"), dict(job=job, rows=rows, trace=trace.name, elapsed_seconds=1,
                                                sham_action_max_difference=0))

    def test_an_identical_invocation_reuses_the_completed_batch(self):
        planned = jobs(True)
        definition = dict(profile="smoke", git_commit="first", jobs=planned)
        called = []
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()),                 contextlib.redirect_stderr(io.StringIO()):
            out = Path(temp)
            def interrupt(out, name):
                called.append(name)
                if name == planned[1]["name"]:
                    raise KeyboardInterrupt
                self.fake_result(out, planned[0])
            self.assertEqual(execute(out, definition, worker=interrupt), 130)
            self.assertEqual(len(read_completed(out, definition)), 1)
            previously_saved = (out / (planned[0]["name"] + ".json")).read_bytes()

            def finish(out, name):
                called.append(name)
                self.fake_result(out, planned[1])

            newer_metadata = dict(definition, git_commit="second")
            self.assertEqual(run_identity(definition), run_identity(newer_metadata))
            self.assertEqual(execute(out, newer_metadata, worker=finish), 0)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["stages_done"], 2)
            self.assertEqual(summary["decision"], "축소 실행 검증 완료")
            self.assertEqual(len(called), 3)
            self.assertEqual(called, [planned[0]["name"], planned[1]["name"], planned[1]["name"]])
            self.assertEqual((out / (planned[0]["name"] + ".json")).read_bytes(), previously_saved)

    def test_test_seeds_are_disjoint_from_smoke(self):
        self.assertEqual(len(jobs(False)), 12)
        self.assertTrue({job["seed"] for job in jobs(False)}.isdisjoint({job["seed"] for job in jobs(True)}))
