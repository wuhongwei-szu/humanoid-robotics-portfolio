"""Offline start-panel checks. The only time series used here is the public straight replay."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import summarize_starts as starts


def summary(name, n=750, speed=.75, slip=.1):
    row = dict.fromkeys(starts.FIELDS, "")
    row.update(condition=name, initial_sha256="a"*64, requested_steps="500" if name.startswith("reference") else "750",
               continuous_steps=str(n))
    if n < int(row["requested_steps"]):
        row.update(first_stop_step=str(n), stop_terms="base_too_low")
    elif n == 750:
        row.update(projected_mps=str(speed), bias_mps=str(speed-.75), projected_mae_mps=".15",
                   velocity_error_mps=".20", single_steps="450", height_corr="-.8",
                   slip_l_mps=str(slip), slip_r_mps=".10", clearance_l_m=".09", clearance_r_m=".09",
                   straight_gait_limits=str(slip < .11))
    return row


class StartTests(unittest.TestCase):
    def test_pair_order_and_all_four_cells(self):
        rows = []
        for name in starts.start_plan():
            mode, seed = name.split("-s")
            # 2001 direct only, 2002 ramp only, 2003 neither. Both finish the rest.
            stopped = seed == "2003" or name in ("ramp-s2001", "direct-s2002")
            speed = 2. if seed in ("2001", "2002") else (.7 if mode == "direct" else .8)
            rows.append(summary(name, 749 if stopped else 750, speed, .11 if name == "ramp-s2004" else .10))
        done, gait, common, means = starts.contrast(rows)
        self.assertEqual(done, [17, 1, 1, 1])
        self.assertEqual(gait, [16, 2, 1, 1])
        self.assertEqual(common, list(map(str, range(2004, 2021))))
        np.testing.assert_allclose(means["projected_mps"], [.7, .8, .1])
        for invalid in (rows[:-1], rows[::-1], [rows[1], *rows[1:]], rows + [summary("direct-s1004")]):
            with self.assertRaises(ValueError):
                starts.contrast(invalid)

    def test_no_reference_or_partial_run_in_hold_means(self):
        rows = [summary("reference-s1004", 500), summary("direct-s1004", 58), summary("ramp-s1004")]
        self.assertEqual(starts.contrast(rows), ([0, 0, 1, 0], [0, 0, 1, 0], [], {}))
        for idx, changes in ((0, {"projected_mps": ".75"}), (1, {"first_stop_step": "57"}),
                             (1, {"bias_mps": "0"}), (2, {"initial_sha256": "b"*64}),
                             (2, {"single_steps": "200"}), (2, {"slip_l_mps": "nan"}),
                             (2, {"height_corr": ".2"}), (2, {"clearance_r_m": ".08"})):
            broken = [r.copy() for r in rows]
            broken[idx].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                starts.validate(broken)

    def test_initial_arrays_and_exact_match(self):
        state = dict(qpos=[0.]*32, qvel=[0.]*31)
        for bad in ({"qpos": [0]*31}, {"qvel": [np.nan]*31}):
            with self.assertRaises(ValueError):
                starts.initial_state({"initial_state": {**state, **bad}})
        a = starts.initial_state({"initial_state": state})
        b = a.copy()
        b[-1] = 1e-12
        plan = starts.start_plan(check=True)
        with patch.object(Path, "read_bytes", return_value=json.dumps(plan).encode()), \
             patch.object(Path, "iterdir", return_value=map(Path, plan)), patch.object(Path, "is_dir", return_value=True), \
             patch.object(starts, "trial", side_effect=[({}, a), ({}, a), ({}, b)]):
            with self.assertRaisesRegex(ValueError, "qpos/qvel"):
                starts.audit(Path("."))

    def test_only_verified_contacts_can_name_the_feet(self):
        stop = dict(step=58, terms=["self_collision"])
        point = dict(index=0, body_names=["robot/LINK_FOOT_R", "robot/LINK_FOOT_L"])
        diag = dict(**stop, status="matched", phase="record_pre_reset", overflow=0,
                    found=1, nacon=3, capacity=256, contacts=[point])
        self.assertEqual(starts.contact_pairs(dict(**stop, contact_diagnostic=diag)), "LINK_FOOT_L+LINK_FOOT_R")
        for bad in (dict(step=57), dict(terms=[]), dict(status="overflow"), dict(found=2),
                    dict(contacts=[dict(point, index=3)]), dict(contacts=[dict(point, body_names=["x", "y"])])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                starts.contact_pairs(dict(**stop, contact_diagnostic={**diag, **bad}))

    def test_exact_final_500_and_schedule_check(self):
        # Prepend 250 synthetic samples to the published 500 steps and change only the lead-in speed.
        data = starts.steering.read_npz(starts.replay.EVIDENCE / "steering_fixed075_rollout.npz")
        d = {k: np.concatenate([v[:250], v]) for k, v in data.items()}
        d["step"] = np.arange(750)
        d["velocity"][:250] = 0
        d["projected_speed"][:250] = 0
        d["velocity_error"][:250] = .75
        metrics = [starts.steering.summarize_columns("forward_0.75", .75, {k: v[i:i+50] for k, v in d.items()})
                   for i in range(0, 750, 50)]
        report = dict(requested_steps=750, continuous_steps_before_first_termination=750, step_dt=.02,
                      seed=1004, steps_per_command=50, transition_steps=50, first_termination=None,
                      command_observation_refreshed_before_policy=True, command_observation_max_error=0.,
                      random_command_resampling_disabled=True, prior_ee_contract="walk12", checkpoint=starts.steering.MODEL,
                      prior_ee_body_names=starts.WALK12_EE_BODY_NAMES, segments=metrics,
                      initial_state=dict(qpos=[0.]*32, qvel=[0.]*31))
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "read_bytes", return_value=json.dumps(report).encode()), \
             patch.object(starts.steering, "check_states"), patch.object(starts.steering, "read_npz", return_value=d):
            plan = starts.start_plan(check=True)
            row, _ = starts.trial(Path("direct-s1004"), plan["direct-s1004"])
            self.assertAlmostEqual(row["projected_mps"], .738443, places=6)
            self.assertEqual(row["single_steps"], 448)
            self.assertTrue(row["straight_gait_limits"])
            with self.assertRaisesRegex(ValueError, "segment order"):
                starts.trial(Path("ramp-s1004"), plan["ramp-s1004"])


if __name__ == "__main__":
    unittest.main()
