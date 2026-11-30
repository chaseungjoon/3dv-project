import unittest

from moderate_config import select_band


class ModerateCalibrationTest(unittest.TestCase):
    def test_prefers_a_band_with_both_recovery_outcomes_and_fewer_hard_failures(self):
        rows = []
        for frame, hard in ((82, 16), (92, 3)):
            for dose in (6.0, 8.0, 10.0, 12.0, 14.0):
                signals = 8 if dose in (8.0, 10.0, 12.0) else 0
                rows.extend(dict(requested_pulse_frame=frame, delta_v=dose, impulse_step=87,
                                 first_unstable_step=96 if i < signals else None,
                                 stable_within_60=i < signals // 2,
                                 hard_within_60_after_push=i >= 24-hard)
                            for i in range(24))
        design = select_band(rows)
        self.assertEqual(design["recipes"], [[92, 8.0], [92, 10.0], [92, 12.0]])
        self.assertTrue(design["selected"]["supported"])
        self.assertEqual(design["selected"]["regained"], 12)
        self.assertEqual(design["selected"]["nonreturns"], 12)

    def test_empty_calibration_marks_fallback_as_unsupported(self):
        design = select_band([])
        self.assertFalse(design["selected"]["supported"])
        self.assertEqual(design["selected"]["applied"], 0)


if __name__ == "__main__":
    unittest.main()
