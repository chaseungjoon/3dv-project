from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from short_sim import FixedLengthHandoff, event_times


class ShortHandoffTest(unittest.TestCase):
    def test_fixed_delay_and_wait_fallback(self):
        def actor(action):
            return SimpleNamespace(action=lambda obs, noise: torch.full_like(obs, action))

        for delay in (5, 10):
            with self.subTest(delay=delay):
                run = SimpleNamespace(torch=torch, device="cpu", env=None, alternate=actor(2),
                                      recorded={"early_signals": [3, -1, 5], "wait_steps": [8, 2, -1]})
                with patch("short_sim.Policy", return_value=actor(1)):
                    router = FixedLengthHandoff(run, delay, "policy")
                self.assertEqual(router.b_step.tolist(), [3 + delay, 2, 5 + delay])
                actions = {t: router.action(torch.zeros(3, 1), None).flatten().tolist()
                           for t in range(2, 6 + delay)}
                self.assertEqual(actions[2], [2, 2, 2])
                self.assertEqual(actions[3], [1, 2, 2])
                self.assertEqual(actions[3 + delay - 1], [1, 2, 1])
                self.assertEqual(actions[3 + delay], [2, 2, 1])
                self.assertEqual(actions[5 + delay], [2, 2, 2])

    def test_event_order_uses_first_occurrence_only(self):
        early = np.array([False, True, False, True])
        late = np.array([False, False, True, True])
        none = np.zeros(4, dtype=bool)
        self.assertTrue(event_times(late, early)["fall_before_floor"])
        self.assertTrue(event_times(none, early)["fall_before_floor"])
        self.assertTrue(event_times(early, late)["fall_after_floor"])
        self.assertTrue(event_times(early, early)["fall_with_floor"])
        self.assertFalse(event_times(early, none)["fall_with_floor"])


if __name__ == "__main__":
    unittest.main()
