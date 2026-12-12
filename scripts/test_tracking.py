"""Keep timing, contact transitions and published frame windows explicit."""

import csv
from pathlib import Path
import unittest

import numpy as np

from g1_tracking import angular_error, multiply, orientation_timing, right_transition


RESULTS = Path(__file__).resolve().parents[1] / "evidence" / "tracking"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class TrackingTests(unittest.TestCase):
    def test_unloaded_right_interval_requires_contacts_on_both_sides(self):
        supported = [True, True]
        left = [True, False]
        right = [False, True]
        self.assertEqual(right_transition(np.array([supported, left, left, supported])), (1, 3))
        for sequence in ([supported]*4, [left, supported], [right, supported], [supported, left]):
            with self.subTest(sequence=sequence), self.assertRaises(ValueError):
                right_transition(np.array(sequence))

    def test_g1_quaternion_product_is_scalar_first(self):
        half = np.sqrt(.5)
        q = np.array([[half, 0, 0, half], [0., 0, 1., 0]])
        np.testing.assert_allclose(multiply(q, q * [1, -1, -1, -1]), [[1, 0, 0, 0]] * 2)
        np.testing.assert_allclose(multiply(q[:1], q[:1]), [[0, 0, 0, 1]])

    def test_orientation_distinguishes_metric_cache_from_post_action_pose(self):
        base = np.array([[1., 0, 0, 0]])
        quarter = np.array([[.5**.5, 0., 0., .5**.5]])
        np.testing.assert_allclose(angular_error(base, -base), [0.])
        np.testing.assert_allclose(angular_error(base, -quarter), [90.])
        robot = np.vstack((base, base))
        reference = np.vstack((base, -quarter, base))
        steps = np.array([1, 2])
        angles = orientation_timing(robot, reference, steps, [0., np.pi / 2])
        self.assertEqual(angles["cached"], dict(video_index=1, reference_index=1, degrees=90.))
        self.assertEqual(angles["synchronized"], dict(video_index=0, reference_index=1, degrees=90.))
        with self.assertRaisesRegex(ValueError, "pre-update"):
            orientation_timing(robot, reference, steps, [np.pi / 2, 0.])

    def test_g1_summary_covers_post_action_frames(self):
        phases = read("g1_phases.csv")
        self.assertEqual([p["phase"] for p in phases],
                         ["all", "first_second", "right_le_1N", "both_gt_1N_tail", "last_second"])
        for p in phases:
            self.assertEqual(int(p["end"]) - int(p["start"]) + 1, int(p["samples"]))
            shares = [float(p[k]) for k in ("midpoint_pct", "spacing_pct", "direction_pct")]
            self.assertAlmostEqual(sum(shares), 100., delta=2e-5)
        self.assertEqual((phases[0]["start"], phases[0]["end"]), ("41", "276"))
        self.assertEqual((phases[3]["samples"], phases[3]["both_gt_1N"]), ("64", "64"))
        self.assertEqual(phases[-1]["start"], "227")

    def test_reference_turn_and_height_peaks_use_different_windows(self):
        records = read("tracking_windows.csv")
        self.assertEqual(len(records), 8)
        for r in records:
            start, end = int(r["first_frame"]), int(r["last_frame"])
            if r["window"] == "all":
                self.assertEqual(end+1, 1054 if r["action"] == "celebration" else 1190)
            else:
                self.assertEqual(end-start, 49 if r["window"] == "worst_xy_50_frames" else 50)
            for k in ("xy", "base_3d", "base_abs_z", "yaw_error", "body"):
                self.assertTrue(start <= int(r[k+"_peak_frame"]) <= end)
        endpoints = read("tracking_endpoints.csv")
        self.assertEqual(len(endpoints), 8)
        for r in endpoints:
            self.assertLessEqual(abs(int(r["nearby_peak_frame"])-int(r["ref_peak_frame"])), 25)
            self.assertLessEqual(float(r["actual_at_ref_peak_m"]), float(r["nearby_peak_z_m"]))
            self.assertLessEqual(float(r["nearby_peak_z_m"]), float(r["actual_peak_z_m"]))
