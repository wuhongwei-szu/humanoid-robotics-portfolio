"""CPU tests. Synthetic positions drive the live controller; velocity is deliberately zero."""

from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import audit_routes as audit
from waypoints import Square


def fixture(route, positions, seed=42, terminated=False):
    origin = (6., -5.)
    tracker = Square(route, origin)
    angles = []
    n = len(positions)
    world = np.asarray(positions).reshape(n, 2) + origin
    for pos in world:
        angle = tracker.command()
        tracker.observe(pos, angle)
        angles.append((math.cos(angle), math.sin(angle)))
    stop = dict(step=n, terms=["base_too_low"]) if terminated else None
    d = {k: np.zeros(n) for k in audit.replay.SCALARS}
    d.update({k: np.zeros((n, 2)) for k in audit.replay.VECTORS})
    d.update(step=np.arange(n), segment=np.full(n, route), target_dir=np.asarray(angles),
             foot_contact=np.zeros((n, 2), bool), done=np.zeros(n, bool), foot_pos_xy=np.zeros((n, 2, 2)),
             command_speed=np.full(n, .75), velocity_error=np.full(n, .75))
    if n:
        d["face_dot"] = d["target_dir"][:, 0].copy()
    else:
        d = {k: np.array([]) for k in d}
    s = dict(checkpoint=np.asarray(audit.MODEL), seed=np.asarray(seed), root_quaternion_order=np.asarray("wxyz"),
             joint_names=np.array([f"J{i:02d}_TEST" for i in range(25)]),
             joint_pos=np.zeros((n, 25)) if n else np.array([]),
             root_pos=np.column_stack((world, np.ones(n))) if n else np.array([]),
             root_quat_wxyz=np.tile([1., 0, 0, 0], (n, 1)) if n else np.array([]))
    r = dict(seed=seed, checkpoint=audit.MODEL, prior_ee_contract="walk12",
             prior_ee_body_names=audit.WALK12_EE_BODY_NAMES, requested_steps=1000,
             steps_per_command=1000, step_dt=.02, transition_steps=50, continuous_steps_before_first_termination=n,
             first_termination=stop, random_command_resampling_disabled=True, command_observation_max_error=0.,
             command_observation_refreshed_before_policy=True, square=tracker.report(terminated),
             initial_state=dict(qpos=[*origin, *([0.]*30)], qvel=[seed / 10000., *([0.]*30)]),
             segments=[audit.summarize_columns(route, .75, d)] if n else [])
    return seed, route, r, d, s


def points(direction):
    y = 3 if direction == "ccw" else -3
    return [(0., 0.), (3., 0.), (3., y), (2., y), (1., y), (0., y), (0., 0.)]


class RouteAuditTests(unittest.TestCase):
    def test_relative_positions_and_all_entries_survive_decimation(self):
        for mode in audit.MODES:
            for direction in audit.DIRECTIONS:
                row, run, _ = audit.verify(*fixture(f"{mode}-{direction}", points(direction)))
                self.assertEqual(row["finish_s"], .14)
                self.assertEqual(run["visits"], [2, 3, 6, 7])
                self.assertEqual([p[0] for p in run["trace"]], [0, 2, 3, 5, 6, 7])
                self.assertEqual(run["trace"][1], [2, 3000, 0])
                self.assertIsNone(row["closest_next_m"])

    def test_feedback_rejects_future_position_and_bad_visit_order(self):
        args = fixture("feedback-ccw", points("ccw"))
        _, _, r, d, s = args
        # Move the second command to the heading issued just after reaching the first corner.
        d["target_dir"][1] = d["target_dir"][2]
        d["face_dot"][1] = d["target_dir"][1, 0]
        with self.assertRaisesRegex(ValueError, "pre-action"):
            audit.verify(*args)
        args = fixture("feedback-ccw", points("ccw"))
        args[2]["square"]["visits"][0] += 1
        with self.assertRaisesRegex(ValueError, "visits"):
            audit.verify(*args)
        visits, distance, at = audit.score([(0, 0), (0, 3), (3, 3), (3, .4), (3, 1)], "ccw")
        self.assertEqual((visits, distance, at), ([3], 2., 4))

    def test_zero_valid_steps_and_no_reset_frames(self):
        row, run, _ = audit.verify(*fixture("feedback-cw", [], terminated=True))
        self.assertEqual((row["status"], row["closest_next_m"], run["trace"]), ("terminated", 3., [[0, 0, 0]]))
        args = fixture("timed-cw", [(3, 0), (2, 0)], terminated=True)
        args[3]["done"][-1] = True
        with self.assertRaisesRegex(ValueError, "Reset frame"):
            audit.verify(*args)
        args[3]["done"][-1] = False
        args[2]["first_termination"]["step"] = 1
        with self.assertRaisesRegex(ValueError, "termination"):
            audit.verify(*args)

    def test_timeout_and_prevent_extra_pose_after_finish(self):
        row, _, _ = audit.verify(*fixture("timed-ccw", [(0, 0)]*1000))
        self.assertEqual((row["status"], row["visited"], row["finish_s"]), ("timeout", 0, None))
        args = fixture("timed-ccw", [*points("ccw")[:-1], (0., 1.), (0., 0.)])
        args[4]["root_pos"][-2] = args[4]["root_pos"][-1]
        with self.assertRaisesRegex(ValueError, "fourth"):
            audit.verify(*args)

    def test_panel_round_trip_and_pairing(self):
        plan = audit.square_plan(check=True)
        for names in (list(plan)[:-1], list(plan)[::-1], [*plan, *plan]):
            with self.assertRaises(ValueError):
                audit.plan_for(names)
        rows, runs = [], []
        for name in plan:
            route, seed = name.split("-s")
            failed = name == "timed-cw-s42"
            row, run, _ = audit.verify(*fixture(route, [] if failed else points(route.split("-")[1]), int(seed), failed))
            rows.append(row)
            runs.append(run)
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "public"
            audit.export(dest, rows, runs)
            self.assertEqual(audit.read_export(dest), runs)
            with self.assertRaises(FileExistsError):
                audit.export(dest, rows, runs)
            with redirect_stdout(StringIO()) as printed:
                audit.describe(runs)
            self.assertIn("ccw/cw timed 1/2, feedback 2/2", printed.getvalue())
            other = [dict(row, initial_sha256=rows[0]["initial_sha256"]) for row in rows]
            audit.export(dest.parent / "duplicate", other, runs)
            with self.assertRaisesRegex(ValueError, "Different seeds"):
                audit.read_export(dest.parent / "duplicate")
            runs[0]["trace"].pop(1)
            audit.export(dest.parent / "broken", rows, runs)
            with self.assertRaisesRegex(ValueError, "trace"):
                audit.read_export(dest.parent / "broken")

    def test_paired_summary_conditions_on_completing_both_routes(self):
        rows = []
        for seed, times in enumerate([(10, 12), (14, 13), (16, 18), (None, 7)]):
            for mode, duration in zip(("feedback", "preview"), times):
                rows.append(dict(seed=str(seed), direction="ccw", mode=mode,
                                 status="finished" if duration else "timeout",
                                 finish_s=duration, outside_max_m=0.5))
        result = audit.paired_summary(rows)
        self.assertEqual(result["paired_finishes"], 3)
        self.assertEqual(result["feedback"]["timeout"], 1)
        self.assertEqual(result["preview"]["finished"], 4)
        self.assertEqual(result["finish_s"], {"feedback": 14., "preview": 13., "median_paired_delta": 2.})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit.paired_summary(rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.paired_summary([*rows, rows[0]])

    def test_outside_distance_is_to_the_closed_square(self):
        for direction, sign in (("cw", -1), ("ccw", 1)):
            positions = [(0, 0), (1.5, 1.5*sign), (3.3, sign*3.4), (.5, -sign*1.1)]
            np.testing.assert_allclose(audit.outside(positions, direction), [0., 0., .5, 1.1])
            row, run, _ = audit.verify(*fixture("preview-"+direction,
                                                [(2.40, 0.), (2.70, 0.), (3.3, 3.4*sign)],
                                                terminated=True))
            self.assertEqual(run["visits"], [2])
            self.assertEqual(row["preview_commands"], 1)
            self.assertAlmostEqual(row["outside_max_m"], .5)
            self.assertEqual(row["outside_step"], 3)

    def test_path_shape_penalizes_inside_cuts_and_outside_detours(self):
        # The interior sample is 1 m from the bottom edge. The exterior one
        # is 0.5 m from the nearest endpoint of two finite segments.
        for direction, sign in (("ccw", 1), ("cw", -1)):
            xy = np.array([[3, 0], [3, 3], [0, 3], [1.5, 1], [3.3, 3.4], [0, 0]]) * [1, sign]
            mean, worst = audit.path_shape(xy, direction)
            self.assertAlmostEqual(mean, .25)
            self.assertEqual(worst, 0)
            xy[1] = [3, 2.8 * sign]
            self.assertAlmostEqual(audit.path_shape(xy, direction)[1], .2)

    def test_shape_summary_uses_uniform_samples_and_common_completions(self):
        route = dict(seed=4001, direction="ccw", mode="feedback", status="finished",
                     trace=[[0, 0, 0], [5, 3000, 0], [10, 3000, 3000],
                            [15, 0, 3000], [20, 0, 0]])
        other = dict(route, mode="preview", trace=[p.copy() for p in route["trace"]])
        other["trace"][2] = [10, 3000, 2800]
        other["trace"].insert(3, [11, 3000, 3000])
        rows = [route, other, dict(route, seed=4002), dict(other, seed=4002, status="timeout")]
        result = audit.shape_summary(rows)
        self.assertEqual(result["paired_finishes"], 1)
        self.assertEqual(result["hz"], 10)
        self.assertAlmostEqual(result["worst_corner_m"]["median_paired_delta"], .2)
        self.assertAlmostEqual(result["mean_edge_m"]["median_paired_delta"], 0, places=12)
        self.assertEqual(audit.shape_summary(rows[2:])["paired_finishes"], 0)

    def test_diagnostic_repeats_keep_the_exact_original_arguments(self):
        from run_steering_panel import turn_repeat_plan

        original = audit.square_plan(preview=True)
        repeated = turn_repeat_plan()
        self.assertEqual(len(repeated), 18)
        self.assertFalse(original.keys() & repeated.keys())
        for key, args in repeated.items():
            self.assertEqual(args, original[key.split("-", 1)[1]])
        targets = {"cw-s4013", "ccw-s4005", "ccw-s4015"}
        for k in range(1, 4):
            self.assertEqual({key[3:] for key in repeated if key.startswith(f"r{k}-")},
                             {mode + "-" + name for name in targets for mode in ("feedback", "preview")})
        for case in targets:
            order = [key.split("-")[1] for key in repeated if key.endswith(case)]
            self.assertEqual(order[:2], order[4:6])
            self.assertEqual(order[:2], order[2:4][::-1])

    def test_preview_rule_uses_heldout_starts_and_all_three_conditions(self):
        rows = []
        for name in audit.square_plan(preview=True):
            method, direction, seed = name.split("-")
            rows.append(dict(mode=method, direction=direction, seed=int(seed[1:]),
                             status="finished", finish_s=17., outside_max_m=.3 if method == "preview" else .4))
        self.assertNotIn("preview_candidate", audit.paired_summary(rows[:-4]))
        selected = audit.paired_summary(rows)
        self.assertTrue(selected["preview_candidate"])
        self.assertEqual(selected["both_directions"], {"feedback": 20, "preview": 20})
        # Loss of one of the two directions is a loss for that initial state.
        example = next(r for r in rows if r["mode"] == "preview")
        baseline = next(r for r in rows if r["mode"] == "feedback" and r["seed"] == example["seed"])
        example["status"] = "timeout"
        self.assertFalse(audit.paired_summary(rows)["preview_candidate"])
        baseline["status"] = "timeout"
        self.assertTrue(audit.paired_summary(rows)["preview_candidate"])
        example["status"] = "terminated"
        self.assertFalse(audit.paired_summary(rows)["preview_candidate"])
        for row in rows:
            row.update(status="finished", outside_max_m=.3)
        self.assertFalse(audit.paired_summary(rows)["preview_candidate"])
        for row in rows:
            row["status"] = "timeout"
        self.assertFalse(audit.paired_summary(rows)["preview_candidate"])

    def test_preview_cannot_relabel_a_feedback_route(self):
        args = list(fixture("feedback-cw", [(2.40, 0.), (2.70, 0.)], terminated=True))
        args[1] = "preview-cw"
        args[2]["square"]["mode"] = "preview"
        args[3]["segment"] = np.full(2, "preview-cw")
        with self.assertRaisesRegex(ValueError, "pre-action"):
            audit.verify(*args)

    def test_pre_action_state_must_match_in_all_four_conditions(self):
        plan = audit.square_plan(check=True)
        states = [np.zeros(63) for _ in plan]
        states[3][-1] = 1e-12
        with patch.object(Path, "read_bytes", side_effect=[json.dumps(plan).encode()] + [b"{}"]*4), \
             patch.object(Path, "iterdir", return_value=map(Path, plan)), patch.object(Path, "is_dir", return_value=True), \
             patch.object(Path, "is_file", return_value=True), patch.object(audit, "read_npz"), \
             patch.object(audit, "verify", side_effect=[({}, {}, s) for s in states]):
            with self.assertRaisesRegex(ValueError, "qpos/qvel"):
                audit.audit(Path("."))


if __name__ == "__main__":
    unittest.main()
