import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from pilot_worker import RecoveryHandoff


class HandoffTest(unittest.TestCase):
    def test_stability_wait_fallback_timeout_and_failure_have_distinct_routes(self):
        book = torch.tensor([[0.0, 0.0, 1.0]] * 4)
        root = torch.tensor([[0.0, 0.0, 0.9]] * 4)
        wrists = torch.tensor([[[0.0, 0.0, 1.0]]] * 4).expand(-1, 34, -1).clone()
        wrists[1, :, 0] = 0.5
        wrists[3, :, 0] = 0.5
        task = SimpleNamespace(_target_states=book, _humanoid_root_states=root, _rigid_body_pos=wrists,
                               _terminate_buf=torch.zeros(4, dtype=torch.long))
        policy = lambda value: SimpleNamespace(action=lambda obs, noise: torch.full_like(obs, value))
        run = SimpleNamespace(env=SimpleNamespace(clip_frames=150), torch=torch, device="cpu", task=task,
                              ref=book[0].expand(150, -1), geometry={"desk_top": 0.7},
                              recorded={"early_signals": [2, 2, -1, 2], "wait_steps": [7, -1, 3, -1]},
                              alternate=policy(2), recorded_actions=torch.full((10, 4, 1), 3.0))
        with patch("pilot_worker.Policy", return_value=policy(1)):
            router = RecoveryHandoff(run, "checkpoint", horizon=6)
        outputs = {}
        for step in range(2, 9):
            if step == 4:
                task._terminate_buf[3] = 1
            outputs[step] = router.action(torch.zeros(4, 1), None).flatten().tolist()
        self.assertEqual(outputs[2], [1, 1, 3, 1])
        self.assertEqual(outputs[3], [1, 1, 2, 1])
        self.assertEqual(outputs[5], [2, 1, 2, 1])
        self.assertEqual(outputs[8], [2, 2, 2, 3])
        self.assertEqual(router.b_step.tolist(), [5, 8, 3, -1])
        self.assertEqual(router.recovered_at.tolist(), [5, -1, -1, -1])


if __name__ == "__main__":
    unittest.main()
