"""CPU regression checks using only the public replay files and small in-memory counterexamples."""

import csv
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_replays as replay
import summarize_steering_panel as panel


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((replay.EVIDENCE / "steering_metrics.json").read_bytes())
        cls.data = panel.read_npz(replay.EVIDENCE / "steering_rollout.npz")
        cls.states = panel.read_npz(replay.EVIDENCE / "steering_policy_states.npz")

    def test_plan_and_partial_export(self):
        plan = {panel.label(*k): panel.options(*k) for k in panel.schedules()}
        expected = {(s, d, t) for s in (42, *range(1001, 1006)) for d in ("straight", "ccw", "cw")
                    for t in ((50,) if s == 42 or d == "straight" else (50, 75))}
        self.assertEqual(set(panel.schedules()), expected)
        self.assertEqual(len(plan), 28)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            folder = root / "ccw-r50-s42"
            folder.mkdir(parents=True)
            for dest, src in zip(panel.FILES, ("metrics.json", "rollout.npz", "policy_states.npz")):
                shutil.copyfile(replay.EVIDENCE / f"steering_{src}", folder / dest)
            (root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing evidence"):
                panel.audit_panel(root)
            runs, rows = panel.audit_panel(root, partial=True)
            self.assertEqual([r["status"] for r in runs].count("missing"), 27)
            self.assertGreater(runs[1]["yaw_change_deg"], 250)
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(r["straight_gait_limits"] is None for r in rows))
            tails = [r for r in rows if r["window"] == "tail100"]
            self.assertEqual([r["start"] for r in tails], [500, 700, 900])
            np.testing.assert_allclose([r["projected_mps"] for r in tails],
                                       [self.data["velocity"][500:600, 1].mean(),
                                        -self.data["velocity"][700:800, 0].mean(),
                                        -self.data["velocity"][900:1000, 1].mean()])
            out = str(Path(tmp) / "summary")
            logs = []
            for args in ([str(root), "--partial", "--output-dir", out], [out, "--from-csv"]):
                with patch("sys.argv", ["summary", *args]), redirect_stdout(io.StringIO()) as log:
                    panel.main()
                    logs.append(log.getvalue())
            self.assertEqual(logs[0], logs[1])
            self.assertNotIn("model_36991", (Path(out) / "runs.csv").read_text(encoding="utf-8"))
            table = Path(out) / "windows.csv"
            lines = table.read_text(encoding="utf-8").splitlines()
            table.write_text("\n".join(lines + [lines[-1]]) + "\n", encoding="utf-8")
            with patch("sys.argv", ["summary", out, "--from-csv"]), self.assertRaisesRegex(ValueError, "windows"):
                panel.main()
            plan["ccw-r50-s42"] = plan["cw-r50-s42"]
            (root / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Plan differs"):
                panel.audit_panel(root, partial=True)

    def test_public_windows_reject_invalid_geometry_and_denominators(self):
        directory = replay.EVIDENCE / "steering_panel"
        def read(name):
            with (directory / name).open(encoding="utf8", newline="") as stream:
                return list(csv.DictReader(stream))
        runs, rows = read("runs.csv"), read("windows.csv")
        panel.check_csv(runs, rows)
        for change in ({"projected_mps": "nan"}, {"single_steps": "501"}, {"height_corr": "-2"},
                       {"slip_r_mps": ""}, {"contact_l": "0"}, {"straight_gait_limits": "False"},
                       {"target_mps": "0.5"}, {"bias_mps": "0.314"}):
            with self.subTest(change=change), patch.dict(rows[0], change), self.assertRaises(ValueError):
                panel.check_csv(runs, rows)

    def test_wrong_seed_and_relabelled_ramp_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "protocol"):
            replay.verify_trial("steering", self.report, self.data, seed=1001, ramp=50)
        with self.assertRaisesRegex(ValueError, "command_speed"):
            replay.verify_trial("steering", dict(self.report, transition_steps=75), self.data, seed=42, ramp=75)

    def test_75_step_speed_ramp_in_a_truncated_second_block(self):
        data = {k: v[:275].copy() for k, v in self.data.items()}
        data["command_speed"][200:] = np.linspace(.5, 1., 76)[1:]
        data["velocity_error"] = np.hypot(data["velocity"][:, 0] - data["command_speed"], data["velocity"][:, 1])
        block = panel.summarize_columns("forward_1.0", 1., {k: v[200:] for k, v in data.items()})
        report = dict(self.report, transition_steps=75, seed=1003, continuous_steps_before_first_termination=275,
                      first_termination=dict(step=275, terms=["base_too_low"]),
                      segments=[self.report["segments"][0], block])
        speed = replay.verify_trial("steering", report, data, seed=1003, ramp=75)
        np.testing.assert_array_equal(speed, data["velocity"][:, 0])

    def test_first_failure_keeps_only_the_real_prefix(self):
        for n in (0, 200, 550):
            data = {k: v[:n] if n else np.array([]) for k, v in self.data.items()}
            states = {k: (v[:n] if n else np.array([])) if v.ndim == 2 else v for k, v in self.states.items()}
            segments = self.report["segments"][:n//200]
            if n % 200:
                values = {k: v[n//200*200:] for k, v in data.items()}
                segments.append(panel.summarize_columns("left_0.75", .75, values))
            report = dict(self.report, segments=segments, continuous_steps_before_first_termination=n,
                          first_termination=dict(step=n, terms=["base_too_low"]))
            with patch.object(panel, "read_npz", side_effect=[data, states]), \
                    patch.object(Path, "read_bytes", return_value=json.dumps(report).encode()):
                run, rows, pose = panel.audit_trial(Path("."), 42, "ccw", 50)
            self.assertEqual(run["first_stop_step"], n)
            self.assertEqual(pose is None, n == 0)
            self.assertFalse(any(r["window"] == "tail100" for r in rows))
            if n == 550:
                self.assertEqual((rows[-1]["window"], rows[-1]["end_exclusive"]), ("prefix", 550))
            with self.assertRaises(ValueError):
                replay.verify("steering", report, data)
            report["first_termination"]["step"] += 1
            with self.assertRaisesRegex(ValueError, "termination"):
                replay.verify_trial("steering", report, data, seed=42, ramp=50)

    def test_pose_sign_equivalence_and_misaligned_states(self):
        pose, _ = panel.check_states(self.states, self.data, 42)
        flipped = (pose[0], -pose[1], pose[2])
        np.testing.assert_array_equal(panel.pose_delta(pose, flipped), [0, 0, 0])
        with self.assertRaisesRegex(ValueError, "state heading"):
            wrong = dict(self.states, root_quat_wxyz=self.states["root_quat_wxyz"][::-1])
            panel.check_states(wrong, self.data, 42)

    def test_same_seed_and_between_seed_pose_comparisons_are_distinct(self):
        pose, _ = panel.check_states(self.states, self.data, 42)
        poses = {(42, "ccw", 50): pose, (1001, "ccw", 50): pose, (1001, "ccw", 75): pose,
                 (1002, "ccw", 50): (*pose[:2], pose[2]+.125), (1003, "cw", 50): pose}
        runs = [dict(zip(panel.KEYS, key)) for key in poses]
        panel.compare_starts(runs, poses)
        self.assertNotIn("nearest_seed", runs[0])
        self.assertEqual(runs[1]["nearest_seed"], 1002)
        self.assertAlmostEqual(runs[1]["nearest_joint_max_delta_rad"], .125)
        self.assertEqual(runs[2]["paired_joint_max_delta_rad"], 0)
        self.assertNotIn("nearest_seed", runs[2])
        self.assertNotIn("nearest_seed", runs[4])

    def test_contacts_and_limits_are_window_specific(self):
        d = panel.read_npz(replay.EVIDENCE / "steering_fixed075_rollout.npz")
        args = (d, d["projected_speed"], 0, 500, ("forward_0.75", 0, .75), "full")
        row = panel.window(*args, straight=True)
        self.assertTrue(row["straight_gait_limits"])
        self.assertEqual((row["single_steps"], row["double_steps"], row["flight_steps"]), (448, 49, 3))
        self.assertAlmostEqual(row["slip_l_mps"], .088346, places=6)
        self.assertIsNone(panel.window(*args, straight=False)["straight_gait_limits"])
        d["foot_contact"][:, 0] = False
        row = panel.window(*args, straight=True)
        self.assertIsNone(row["slip_l_mps"])
        self.assertIsNone(row["straight_gait_limits"])

    def test_pairing_excludes_control_incomplete_and_opposite_directions(self):
        rows = [dict(seed=s, direction=d, ramp=r, window="tail100", start=start,
                     segment="turn", straight_gait_limits=None,
                     projected_mps=.75+b, bias_mps=b, projected_mae_mps=.2, velocity_error_mps=.25,
                     single_steps=90, double_steps=10, contact_l=c, contact_r=0, slip_l_mps=v, slip_r_mps=None)
                for s, d, r in ((42, "ccw", 50), (1001, "ccw", 50), (1001, "ccw", 75),
                                (1002, "ccw", 50), (1002, "cw", 75), (1003, "ccw", 75))
                for start, b, c, v in ((500, -.1, 60, .1), (700, .1, 40, .2), (900, 0, 0, None))
                if s != 1003 or start < 900]
        values = panel.grouped_turns(rows, "ccw")
        self.assertEqual(set(values), {(1001, 50), (1001, 75), (1002, 50)})
        one = values[1001, 50]
        self.assertAlmostEqual(one["bias_mps"], 0)
        self.assertAlmostEqual(one["mean_abs_segment_bias_mps"], .2/3)
        self.assertAlmostEqual(one["slip_l_mps"], .14)
        self.assertIsNone(one["slip_r_mps"])
        with redirect_stdout(io.StringIO()) as log:
            panel.describe([], rows)
        self.assertIn("ccw matched seeds 1 / 5 [1001]", log.getvalue())
        self.assertIn("cw matched seeds 0 / 5", log.getvalue())


if __name__ == "__main__":
    unittest.main()
