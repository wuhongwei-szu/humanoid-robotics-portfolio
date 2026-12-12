"""Counterexamples for the no-lookahead prefix and repetition checks."""
import unittest

import numpy as np

from audit_turn_repeats import compare_prefix, compare_repetition, verify_reference


class DiagnosticTests(unittest.TestCase):
    def test_next_observation_is_never_part_of_the_prefix(self):
        a = np.array([[0, 0], [2.5, 0], [3, 0]], dtype=float)
        b = np.array([[0, 0], [2.51, 0], [2.85, .1]], dtype=float)
        # The first action that aims past the turn sees the state at t=1.
        row = compare_prefix(a, b, [2], "ccw")
        self.assertEqual(row["first_preview_step"], 2)
        self.assertEqual(row["compared_steps"], 1)
        self.assertAlmostEqual(row["peak_gap_m"], .01)
        self.assertEqual(row["peak_gap_step"], 1)

    def test_no_lookahead_compares_only_available_poses(self):
        short = np.array([[0, 0], [.1, 0]], dtype=float)
        long = np.array([[0, 0], [.1, .11], [.2, .11]], dtype=float)
        for a, b in ((short, long), (long, short)):
            row = compare_prefix(a, b, [], "cw")
            self.assertIsNone(row["first_preview_step"])
            self.assertEqual(row["compared_steps"], 1)
            self.assertAlmostEqual(row["peak_gap_m"], .11)

    def test_immediate_reset_has_no_comparable_action(self):
        row = compare_prefix(np.zeros((1, 2)), np.zeros((1, 2)), [], "cw")
        self.assertEqual(row["compared_steps"], 0)
        self.assertIsNone(row["peak_gap_m"])
        self.assertIsNone(row["peak_gap_step"])

    def test_same_mode_stops_at_the_shorter_recording(self):
        a = np.zeros((3, 2))
        b = np.array([[.01, 0], [.007, .008], [.02, 0], [99, 0]])
        for first, second in ((a, b), (b, a)):
            result = compare_repetition(first, second)
            self.assertEqual(result["repeat_steps"], 3)
            self.assertEqual(result["repeat_first_over_cm"], 2)
            self.assertAlmostEqual(result["repeat_peak_m"], .02)
        identical = compare_repetition(b, b)
        self.assertIsNone(identical["repeat_first_over_cm"])
        self.assertEqual(identical["repeat_peak_m"], 0)
        self.assertIsNone(compare_repetition(a[:0], b)["repeat_peak_m"])

    def test_repeated_state_must_match_original(self):
        row = {"seed": 4005, "direction": "ccw", "initial_sha256": "a" * 64}
        verify_reference([row], [row.copy()])
        for change in ({"seed": 4015}, {"direction": "cw"}, {"initial_sha256": "b" * 64}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "reference"):
                verify_reference([row], [{**row, **change}])


if __name__ == "__main__":
    unittest.main()
