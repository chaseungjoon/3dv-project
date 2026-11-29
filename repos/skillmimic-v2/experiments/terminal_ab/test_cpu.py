"""Offline checks for the terminal reward, snapshot bank and paired analysis."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core import HOLD_STEPS, atomic_json, atomic_npz, extend_reference, load_bank, snapshot_schedule, terminal_bonus
from report import decide, paired_difference, write_report
from run import create_manifest, job_plan


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.endpoint = torch.tensor([0.3, 1.3, 0.95])
        self.rotations = torch.tensor([[0.0, 0, 0, 1], [0.0, 0, 1, 0]])
        self.book = torch.zeros(6, 13)
        self.book[:, :3] = self.endpoint
        self.book[:, 6] = 1
        self.book[1, 3:7] = torch.tensor([0, 0, -1., 0])
        self.book[2, 7] = 0.5
        self.book[3, 0] += 0.4
        self.book[4, 2] = 0.10
        self.wrist = torch.tensor([0.12, 0.12, 0.12, 0.12, 0.12, 0.45])
        self.root = torch.full((6,), 0.8)
        self.phase = torch.full((6,), 145)

    def bonus(self, phase=None, root=None, weight=0.6):
        return terminal_bonus(self.book, self.wrist, self.root if root is None else root,
                              self.phase if phase is None else phase,
                              torch.full((6,), HOLD_STEPS - 1), self.endpoint, self.rotations, 0.76, weight)

    def test_correct_pose_symmetry_speed_and_grasp(self):
        reward, streak = self.bonus()
        self.assertAlmostEqual(float(reward[0]), 0.6, places=5)
        self.assertEqual(reward[0].item(), reward[1].item())
        self.assertEqual(streak.tolist(), [10, 10, 0, 0, 0, 0])
        self.assertGreater(float(reward[0]), float(reward[2]))
        self.assertGreater(float(reward[2]), float(reward[3]))
        self.assertEqual(reward[4:].tolist(), [0, 0])

    def test_zero_weight_early_phase_and_fallen(self):
        self.assertEqual(self.bonus(weight=0)[0].sum().item(), 0)
        self.assertEqual(self.bonus(phase=torch.full((6,), 90))[0].sum().item(), 0)
        self.assertEqual(self.bonus(root=torch.full((6,), 0.2))[0].sum().item(), 0)


class DatasetTest(unittest.TestCase):
    def test_reference_holds_last_pose_and_zeros_only_extended_velocities(self):
        clip = torch.arange(3 * 22).view(3, 22)
        ref = extend_reference(clip, torch.tensor([1, 2]), torch.arange(3), 2)
        self.assertTrue(torch.equal(ref[0, :2], clip[1:]))
        self.assertTrue(torch.equal(ref[0, 2], ref[1, 1]))
        expected = clip[-1].clone()
        expected[8:10] = 0
        expected[17:20] = 0
        self.assertTrue(torch.equal(ref[1, 1], expected))

    def test_schedule_is_repeatable_and_cycles_through_bank(self):
        env = np.arange(12)
        order = np.array([5, 3, 6, 4, 1, 2, 0])
        seen = np.stack([snapshot_schedule(env, np.full(12, step), order) for step in range(7)])
        np.testing.assert_array_equal(np.sort(seen, axis=0), np.tile(np.arange(7)[:, None], (1, 12)))
        np.testing.assert_array_equal(seen[0], snapshot_schedule(env, np.full(12, 7), order))

    def test_bank_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bank.npz"
            data = dict(frame=np.array([86, 100]), seed=np.array([2, 2]), env_id=np.array([0, 1]),
                        root=np.zeros((2, 13)), book=np.zeros((2, 13)), dof_pos=np.zeros((2, 180)),
                        dof_vel=np.zeros((2, 180)), obs=np.zeros((2, 1031)), history=np.zeros((2, 60, 394)))
            atomic_npz(path, data)
            self.assertEqual(load_bank(path)["frame"].tolist(), [86, 100])
            data["env_id"][:] = 0
            atomic_npz(path, data)
            with self.assertRaisesRegex(ValueError, "Repeated source episodes"):
                load_bank(path)

    def test_split_seeds_and_source(self):
        stages = job_plan(False)
        train, heldout = stages[:2]
        self.assertFalse(set(train["seeds"]) & set(heldout["seeds"]))
        manifest = create_manifest(Namespace(smoke=False, seed=51001, epochs=200, train_envs=1024))
        self.assertEqual(manifest["transitions_per_arm"], 6_553_600)
        state = torch.load(manifest["checkpoint"], map_location="cpu", weights_only=False)
        self.assertEqual(state["epoch"], 3000)
        self.assertEqual(state["frame"], 196_608_000)
        self.assertIn("optimizer", state)


class ReportTest(unittest.TestCase):
    def test_paired_keys_and_clustered_gain(self):
        rows = [dict(cell="post_grasp", env=i, snapshot_env=i, snapshot_seed=1, seed=seed, terminal_success=False)
                for i in range(12) for seed in (20, 21, 22)]
        effect = paired_difference(rows, [dict(row, terminal_success=True) for row in rows], "terminal_success")
        self.assertEqual(effect, dict(delta=1.0, low=1.0, high=1.0, n_clusters=12))
        with self.assertRaises(ValueError):
            paired_difference(rows, rows[:-1], "terminal_success")
        self.assertIn("개선 관찰", decide("main", True, dict(
            post_grasp={"terminal_success": effect},
            full_clean={key: {"delta": 0} for key in ("lift", "carry", "terminal_success")})))

    def test_incomplete_report_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            jobs = job_plan(True)
            atomic_json(out / "manifest.json", dict(jobs=jobs, profile="smoke", train_seed=1))
            for name in ("control", "terminal"):
                job = next(job for job in jobs if job["name"] == f"train_{name}")
                atomic_json(out / f"train_{name}.json", dict(
                    job=job, added_transitions=4096, bank_sha256="same", total_seconds=5,
                    segment_epochs=1, elapsed_seconds=5))
            write_report(out)
            result = json.loads((out / "summary.json").read_text())
            self.assertEqual(result["stages_done"], 2)
            self.assertEqual(result["verdict"], "평가 진행 중")
            self.assertIn("REPORT.md", {path.name for path in out.iterdir()})


if __name__ == "__main__":
    unittest.main()
