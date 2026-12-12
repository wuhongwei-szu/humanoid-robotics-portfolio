"""Exercise the CLI contract with compact, self-contained motion and rollout fixtures."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import validate_motion_npz as motion
import validate_rollout as rollout


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.archive = Path(workspace.name) / "replay.npz"
        self.record = self.archive.with_suffix(".json")
        self.m = {
            "fps": np.array([50]),
            "joint_pos": np.zeros((3, 2)),
            "body_pos_w": np.zeros((3, 2, 3)),
            "body_quat_w": np.tile([1.0, 0.0, 0.0, 0.0], (3, 2, 1)),
        }
        self.r = {
            "done": np.zeros(200, dtype=bool),
            "termination_anchor_pos": np.zeros(200, dtype=bool),
            "anchor_error_z": np.zeros(200),
            "anchor_error_ori": np.zeros(200),
            "episode_step": np.arange(200),
            "motion_step_before_action": np.arange(40, 240),
            "requested_start_frame": 40,
            "training_events_enabled": False,
        }

    def run_command(self, command, payload, *options):
        if payload is not None:
            np.savez(self.archive, **payload)
        with contextlib.redirect_stdout(io.StringIO()) as buffer:
            rc = command([str(self.archive), *map(str, options)])
        report = json.loads(buffer.getvalue(), parse_constant=self.fail)
        self.assertEqual(rc, 0 if report["pass"] else 1)
        return report

    def test_thresholds_and_json_record(self):
        self.r["anchor_error_z"][5] = 0.30
        report = self.run_command(rollout.main, self.r, "--out", self.record)
        self.assertEqual(report, json.loads(self.record.read_text(encoding="utf8")))
        self.assertFalse(report["gates"]["anchor_z_limit"])
        self.assertFalse(report["pass"])
        self.assertTrue(self.run_command(rollout.main, self.r, "--max-anchor-z-m", 0.31)["pass"])
        self.r["anchor_error_z"][5] = 0.0
        self.r["anchor_error_ori"][5] = np.pi / 2
        self.assertFalse(self.run_command(rollout.main, self.r, "--max-anchor-ori-deg", 90)["pass"])

    def test_done_or_any_term_interrupts_the_run_even_when_flags_disagree(self):
        for field in ("done", "termination_anchor_pos"):
            with self.subTest(field=field):
                signal = np.zeros(200, dtype=bool)
                signal[19] = True
                report = self.run_command(rollout.main, {**self.r, field: signal})
                self.assertEqual(200, report["frames"])
                self.assertFalse(report["gates"]["minimum_continuous_frames"])
                self.assertFalse(report["gates"]["no_termination"])
                self.assertFalse(report["pass"])

    def test_late_stop_does_not_pass_no_termination(self):
        self.r["done"][-1] = True
        report = self.run_command(rollout.main, self.r, "--min-frames", 199)
        self.assertTrue(report["gates"]["minimum_continuous_frames"])
        self.assertFalse(report["pass"])

    def test_rollout_evidence_must_be_present_and_aligned(self):
        for key in ("done", "termination_anchor_pos", "anchor_error_z", "anchor_error_ori"):
            for value in (None, np.zeros(199), np.zeros((200, 1)), np.full(200, np.nan)):
                record = self.r.copy()
                record.pop(key)
                if value is not None:
                    record[key] = value
                with self.subTest(key=key, shape=np.shape(value)):
                    self.assertFalse(self.run_command(rollout.main, record)["pass"])

    def test_contradictory_metadata_is_rejected(self):
        for key, value in (
            ("requested_start_frame", -1),
            ("requested_start_frame", 39),
            ("training_events_enabled", True),
            ("episode_step", np.arange(200) % 50),
            ("motion_step_before_action", 40 + np.arange(200) % 50),
            ("done", np.full(200, -1)),
            ("anchor_error_z", np.full(200, -0.4)),
        ):
            with self.subTest(key=key):
                self.assertFalse(self.run_command(rollout.main, {**self.r, key: value})["pass"])

    def test_joint_and_body_bounds_are_inclusive_and_cover_non_root_bodies(self):
        self.m["joint_pos"][1, 0] = 0.5
        self.m["body_pos_w"][1, 1, 1] = 0.2
        self.assertTrue(self.run_command(motion.main, self.m)["pass"])
        self.assertFalse(self.run_command(motion.main, self.m, "--max-root-step-m", 0.1)["pass"])
        self.assertFalse(self.run_command(motion.main, self.m, "--max-joint-step-rad", 0.4)["pass"])

    def test_integer_jump_cannot_wrap(self):
        self.m["joint_pos"] = np.array([[255], [0], [1]], dtype=np.uint8)
        report = self.run_command(motion.main, self.m, "--max-joint-step-rad", 2)
        self.assertEqual(report["max_joint_step_rad"], 255)
        self.assertFalse(report["pass"])

    def test_no_pass_without_comparable_frames(self):
        self.assertFalse(self.run_command(motion.main, {})["pass"])
        for key, value in (
            ("joint_pos", np.zeros((0, 2))),
            ("joint_pos", np.zeros((1, 2))),
            ("joint_pos", np.zeros((2, 2))),
            ("joint_vel", np.zeros((3, 1))),
            ("body_quat_w", np.zeros((3, 2, 4))),
            ("body_pos_w", np.zeros((3, 2, 4))),
            ("fps", 0),
            ("body_lin_vel_w", np.full((3, 2, 3), np.inf)),
        ):
            with self.subTest(key=key):
                self.assertFalse(self.run_command(motion.main, {**self.m, key: value})["pass"])

    def test_invalid_input_and_output_alias_return_json_without_destroying_the_input(self):
        with self.archive.open("wb") as file:
            np.save(file, np.ones(3))
        self.assertFalse(self.run_command(rollout.main, None)["pass"])
        self.archive.write_bytes(b"corrupt")
        self.assertFalse(self.run_command(rollout.main, None)["pass"])
        np.savez(self.archive, **self.r)
        before = self.archive.read_bytes()
        self.assertFalse(self.run_command(rollout.main, None, "--out", self.archive)["pass"])
        self.assertEqual(before, self.archive.read_bytes())


if __name__ == "__main__":
    unittest.main()
