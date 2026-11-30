import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from timing_protocol import (MIN_CASES, PUSH_STEPS, advance, assign_doses, atomic_json, calibration_grid, checksum,
                             jobs, late_case, reference_name)
from timing_report import decide
from timing_runner import REPORTING_INPUTS, execute, read_completed


class TimingTest(unittest.TestCase):
    def test_only_consider_handoff_after_push(self):
        pulses = np.array([-1, 79, 79])
        wait = signals = np.array([-1, -1, -1])
        stable, unstable = np.array([3, 3, 0]), np.array([0, 0, 3])
        desired = np.array([82, 82, 82])
        ending = 79 + PUSH_STEPS - 1
        before = advance(ending + 1, ending - 1, pulses, wait, signals, stable, unstable, desired)
        self.assertEqual([x.tolist() for x in before], [[True, False, False], [False]*3, [False]*3])
        after = advance(ending + 2, ending, pulses, wait, signals, stable, unstable, desired)
        self.assertEqual([x.tolist() for x in after], [[True, False, False], [False, True, False],
                                                     [False, False, True]])
        self.assertFalse(late_case(90, 102))
        self.assertTrue(late_case(90, 103))
        self.assertTrue(late_case(90, None))
        self.assertFalse(late_case(None, None))

    def test_development_crosses_the_grid_and_holdout_uses_new_seeds(self):
        stages = jobs(False)
        dev = {job["seed"] for job in stages if job["split"] == "dev"}
        holdout = {job["seed"] for job in stages if job["split"] == "test"}
        self.assertFalse(dev & holdout)
        frames, speeds, _ = assign_doses(stages[0], calibration_grid())
        self.assertEqual(set(zip(frames, speeds)), set(calibration_grid()))
        for frame, speed in calibration_grid():
            self.assertEqual(np.count_nonzero((frames == frame) & (speeds == speed)), 4)

    def test_training_requires_unresolved_cases_that_reenter_stability(self):
        support = dict(dev_late=40, heldout_late=40, late_match_rate=1.0, switch_match_rate=1.0,
                       unresolved_late=35, unresolved_returns=0)
        neutral = dict(terminal_success=dict(delta=0.0, low=-0.03, high=0.03),
                       hit_floor=dict(delta=0.0), fell=dict(delta=0.0))
        comparisons = {name: dict(neutral) for name in ("early_vs_fix6", "sham_vs_fix6", "early_vs_wait")}
        effects = {group: dict(comparisons) for group in ("all", "late")}
        self.assertIn("재안정화 근거가 부족", decide("main", True, support, effects))
        support["unresolved_returns"] = 6
        self.assertIn("소규모 복구 PPO", decide("main", True, support, effects))
        gain = dict(neutral, terminal_success=dict(delta=0.18, low=0.07, high=0.30))
        effects["late"].update(early_vs_wait=gain, early_vs_fix6=gain)
        self.assertIn("조기 인계가 개선됨", decide("main", True, support, effects))
        effects["all"]["early_vs_fix6"] = dict(neutral, hit_floor=dict(delta=0.12))
        self.assertNotIn("조기 인계가 개선됨", decide("main", True, support, effects))

    def test_interrupt_resume_and_frozen_schedule(self):
        inputs = {name: "original" for name in REPORTING_INPUTS}
        plan = dict(jobs=jobs(True), profile="smoke", git_commit="first revision", inputs=inputs)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            by_name = {job["name"]: job for job in plan["jobs"]}
            interrupted = plan["jobs"][2]["name"]
            visits = []

            def worker(folder, name):
                visits.append(name)
                job = by_name[name]
                design = folder / "design.json"
                if job["split"] == "test":
                    self.assertTrue(design.is_file())
                if name == interrupted and visits.count(name) == 1:
                    raise KeyboardInterrupt
                trace = folder / (name + ".npz")
                trace.write_bytes(name.encode())
                ref = None if job["arm"] == "fix6" else checksum(folder / (reference_name(job) + ".npz"))
                rows = [
                    dict(env=i, seed=job["seed"], split=job["split"], cell=job["cell"], arm=job["arm"],
                         requested_pulse_frame=82, delta_v=8.0, impulse_step=81, impulse_end_step=89,
                         first_unstable_step=89, wait_step=None, direction_deg=0.0, hard_before_signal=False,
                         late_reachable=True, switch_step=89 if job["arm"] in ("sham", "early") else None,
                         matched_at_decision=True, steps_to_stability=None, early_grip_loss=None, early_fall=None,
                         terminal_success=False, stable_within_60=False, position_reached=False,
                         hit_floor=False, fell=False)
                    for i in range(job["groups"])]
                atomic_json(folder / (name + ".json"), dict(job=job, trace=trace.name, trace_sha256=checksum(trace),
                            prefix_sha256=ref, design_sha256=checksum(design) if design.is_file() else None,
                            rows=rows, elapsed_seconds=1.0))

            self.assertEqual(execute(out, plan, worker), 130)
            digest = checksum(out / "design.json")
            updated_inputs = dict.fromkeys(inputs, "updated")
            self.assertEqual(execute(out, dict(plan, git_commit="report update", inputs=updated_inputs), worker), 0)
            self.assertEqual(visits.count(plan["jobs"][0]["name"]), 1)
            self.assertEqual(visits.count(plan["jobs"][1]["name"]), 1)
            self.assertEqual(visits.count(interrupted), 2)
            self.assertEqual(checksum(out / "design.json"), digest)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["stages_done"], 5)
            self.assertGreaterEqual(summary["support"]["heldout_late"], MIN_CASES)
            self.assertEqual(summary["effects"]["late"]["early_vs_wait"]["terminal_success"]["delta"], 0.0)
            broken = out / (interrupted + ".json")
            bad = json.loads(broken.read_text())
            bad["rows"][0]["first_unstable_step"] += 1
            atomic_json(broken, bad)
            with self.assertRaisesRegex(ValueError, "Inconsistent result"):
                read_completed(out, plan)

    def test_replication_uses_source_design_before_the_first_test_batch(self):
        design = dict(recipes=[[102, 16.0], [92, 12.0], [82, 16.0]], dev_late=53, calibration=[])
        replication = dict(source_run="original", source_design_sha256="frozen", design=design)
        heldout = [job for job in jobs(True) if job["split"] == "test"]
        plan = dict(jobs=heldout, profile="smoke", replication=replication)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)

            def worker(folder, name):
                self.assertEqual(name, heldout[0]["name"])
                self.assertEqual(json.loads((folder / "design.json").read_text()), design)
                raise KeyboardInterrupt

            self.assertEqual(execute(out, plan, worker), 130)
            self.assertEqual(execute(out, plan, worker), 130)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["support"]["dev_late"], 53)
            self.assertEqual(summary["support"]["heldout_total"], 0)
            self.assertEqual(summary["replication"]["source_design_sha256"], "frozen")
            atomic_json(out / "design.json", dict(design, recipes=[[82, 4.0]]))
            with self.assertRaisesRegex(ValueError, "frozen design"):
                execute(out, plan, worker)


if __name__ == "__main__":
    unittest.main()
