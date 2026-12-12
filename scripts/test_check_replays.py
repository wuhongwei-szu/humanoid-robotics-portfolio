"""Regression checks for the published three runs and the live reducer."""
import json
import unittest
from copy import deepcopy

import numpy as np

import check_replays as replay
from eval_t800_steering import COMMANDS, summarize_commands, summarize_segment


def load(stem):
    report = json.loads((replay.EVIDENCE / f"{stem}_metrics.json").read_bytes())
    with np.load(replay.EVIDENCE / f"{stem}_rollout.npz", allow_pickle=False) as archive:
        return report, dict(archive)


def rows(data, start, count):
    return [{key: values[i] for key, values in data.items()} for i in range(start, start + count)]


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.data = load("steering")

    def test_offline_metrics_and_live_row_reductions_match_every_published_block(self):
        for stem, (block, commands) in replay.PROTOCOLS.items():
            report, data = load(stem)
            self.assertEqual(len(replay.verify(stem, report, data)), report["requested_steps"])
            live = summarize_commands(commands, block, rows(data, 0, len(data["step"])))
            self.assertEqual(len(live), len(report["segments"]))
            for expected, actual in zip(report["segments"], live):
                self.assertEqual(set(expected), set(actual))
                for key in expected:
                    if key == "segment":
                        self.assertEqual(actual[key], expected[key])
                    else:
                        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-10)

    def test_foot_speed_export_retains_old_values_and_masks_unloaded_feet(self):
        for stem in replay.RUNS.values():
            data = load(stem)[1]
            basic = replay.read_run(stem)
            enriched = replay.read_run(stem, foot_speeds=True)
            self.assertEqual(set(basic), {"hz", "command", "measured", "left", "right"})
            self.assertEqual(basic, {k: enriched[k] for k in basic})
            np.testing.assert_allclose(enriched["horizontal"],
                                       np.linalg.norm(data["velocity"], axis=1), atol=5.1e-5)
            np.testing.assert_allclose(np.hypot(enriched["lateral"], enriched["measured"]),
                                       enriched["horizontal"], atol=.00013)
            points = data["target_dir"]
            sideways = np.column_stack((-points[:,1], points[:,0]))
            np.testing.assert_allclose(enriched["lateral"], (data["velocity"] * sideways).sum(axis=1),
                                       atol=5.1e-5)
            for i, side in enumerate(("left", "right")):
                expected = data["foot_speed_xy"][:, i]
                active = data["foot_contact"][:, i]
                actual = enriched[side + "_speed"]
                np.testing.assert_array_equal([v is not None for v in actual], active)
                np.testing.assert_allclose([v for v in actual if v is not None], expected[active], atol=5.1e-5)

    def test_repeated_names_and_partial_final_command_are_not_pooled(self):
        first = rows(self.data, 0, 3)
        latter = rows(self.data, 4, 2)
        output = summarize_commands([COMMANDS[0]] * 3, 3, first + latter)
        self.assertEqual(len(output), 2)
        self.assertNotEqual(output[0]["mean_projected_speed"], output[1]["mean_projected_speed"])
        self.assertEqual(output[1], summarize_segment("forward_0.5", 0.5, latter))

    def test_nonfinite_input_and_numeric_contact_flags_fail(self):
        for key in ("foot_height", "velocity", "face_dot", "command_speed", "torso_roll_deg"):
            broken = self.data[key].copy()
            broken.flat[1] = np.nan
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                replay.verify("steering", self.report, {**self.data, key: broken})
        with self.assertRaisesRegex(ValueError, "Boolean"):
            replay.verify("steering", self.report, {**self.data, "foot_contact": self.data["foot_contact"].astype(int)})

    def test_command_schedule_and_metric_drift_are_detected(self):
        with self.assertRaisesRegex(ValueError, "segment order|target_dir"):
            replay.verify("steering_clockwise", self.report, self.data)
        for field in ("torso_pitch_mean_deg", "foot_separation_command_p95_m", "mean_velocity_error",
                      "mean_face_dot", "both_feet_contact_fraction"):
            report = deepcopy(self.report)
            report["segments"][-1][field] += 0.01
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replay.verify("steering", report, self.data)
        invalid = self.data["command_speed"].copy()
        invalid[201] = 1.0
        with self.assertRaises(ValueError):
            replay.verify("steering", self.report, {**self.data, "command_speed": invalid})

    def test_omitted_steps_and_termination_are_not_continuous(self):
        for key in ("done", "step"):
            broken = self.data[key].copy()
            broken[30] = True if key == "done" else 29
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify("steering", self.report, {**self.data, key: broken})

    def test_slip_on_an_unloaded_foot_is_undefined(self):
        samples = rows(self.data, 0, 8)
        for sample in samples:
            sample["foot_contact"] = [False, True]
        result = summarize_segment("forward_0.5", 0.5, samples)
        self.assertIsNone(result["foot_contact_slip_mean_mps"][0])
        self.assertIsNotNone(result["foot_contact_slip_mean_mps"][1])


if __name__ == "__main__":
    unittest.main()
