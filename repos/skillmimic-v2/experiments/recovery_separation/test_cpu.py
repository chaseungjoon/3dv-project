import unittest

import numpy as np

from separation_config import earlier_switches


class SeparationAlarmTest(unittest.TestCase):
    def test_step_causality_and_original_handoff(self):
        rule = dict(window=2, gain_m=0.035, distance_m=0.20)
        distance = np.array([.14, .14, .15, .17, .20, .25, .23, .26, .35])
        wrist = np.repeat(distance[:, None], 6, axis=1)
        reachable = np.ones_like(wrist, dtype=bool)
        reachable[:, 3] = False
        trace = dict(wrist_d=wrist, reachable=reachable, pulse_steps=np.array([2, 2, 2, 2, 6, -1]),
                     early_signals=np.array([7, 5, -1, -1, -1, -1]),
                     wait_steps=np.full(6, -1, dtype=int))
        baseline, proposed = earlier_switches(trace, rule)
        self.assertEqual(baseline.tolist(), [7, 5, -1, -1, -1, -1])
        self.assertEqual(proposed.tolist(), [5, -1, 5, -1, 9, -1])
        trace["wrist_d"] = wrist[:5]
        trace["reachable"] = reachable[:5]
        _, without_future = earlier_switches(trace, rule)
        self.assertEqual(without_future[:4].tolist(), proposed[:4].tolist())

    def test_nonmonotone_distance_does_not_trigger(self):
        rule = dict(window=2, gain_m=.035, distance_m=.20)
        distance = np.array([[.16], [.14], [.23]])
        trace = dict(wrist_d=distance, reachable=np.ones_like(distance, dtype=bool),
                     pulse_steps=np.array([1]), early_signals=np.array([-1]), wait_steps=np.array([-1]))
        _, proposed = earlier_switches(trace, rule)
        self.assertEqual(proposed.tolist(), [-1])


if __name__ == "__main__":
    unittest.main()
