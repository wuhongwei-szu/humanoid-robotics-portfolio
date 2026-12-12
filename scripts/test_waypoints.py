"""Tests of the route tracker without the simulator, weights or a GPU."""
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from waypoints import (HZ, LIMIT, MAX_STEP, PREVIEW_ROUTES, RADIUS, ROUTES, SIDE, SPEED, Square,
                       aim_index, corners, timed_heading)
from eval_t800_steering import COMMANDS, command_at, select_commands
from run_steering_panel import square_plan


def follow(route, speed):
    tracker = Square(route, (5., -2.))
    x, y = tracker.origin
    for _ in range(LIMIT):
        angle = tracker.command()
        if abs(angle - tracker.heading) > MAX_STEP + 1e-9:
            raise ValueError("Turn rate exceeded")
        x += speed/HZ * math.cos(angle)
        y += speed/HZ * math.sin(angle)
        if tracker.observe((x, y), angle):
            break
    return tracker


class RouteTests(unittest.TestCase):
    def test_all_routes_visit_four_targets_with_an_ideal_velocity_source(self):
        for route in ROUTES:
            with self.subTest(route=route):
                tracker = follow(route, SPEED)
                self.assertEqual(tracker.report(False)["status"], "finished")
                self.assertEqual(len(tracker.visits), 4)
                self.assertLessEqual(math.hypot(*tracker.xy), RADIUS)
                with self.assertRaises(ValueError):
                    tracker.command()

    def test_time_schedule_and_localization_are_distinct(self):
        for direction in ("ccw", "cw"):
            timed = follow("timed-"+direction, .65)
            adaptive = follow("feedback-"+direction, .65)
            self.assertEqual(timed.report(False)["status"], "timeout")
            self.assertEqual(adaptive.report(False)["status"], "finished")
        for i in range(LIMIT):
            self.assertAlmostEqual(timed_heading(i, "ccw"), -timed_heading(i, "cw"))

    def test_no_shortcuts_or_credit_for_an_autoreset(self):
        tracker = Square("feedback-cw", (0., 0.))
        self.assertEqual(tracker.report(True)["steps"], 0)
        for point in ((0., 0.), (0., -SIDE), (SIDE, -SIDE), (SIDE, .401)):
            self.assertFalse(tracker.observe(point, tracker.command()))
        self.assertEqual(tracker.visits, [])
        tracker.observe((SIDE, RADIUS), tracker.command())
        self.assertEqual(tracker.visits, [5])
        self.assertEqual(tracker.report(True)["status"], "terminated")
        with self.assertRaises(ValueError):
            tracker.report(False)
        with self.assertRaises(ValueError):
            tracker.observe((math.nan, 0), .2)

    def test_evaluation_seeds_are_disjoint_and_complete(self):
        test = square_plan(check=True)
        batch = square_plan()
        self.assertEqual((len(test), len(batch)), (8, 40))
        self.assertEqual(set(batch), {f"{route}-s{seed}" for seed in range(3001, 3011) for route in ROUTES})
        self.assertFalse(set(test) & set(batch))

    def test_preview_changes_heading_but_never_marks_a_visit_early(self):
        for direction, sign in (("cw", -1), ("ccw", 1)):
            tracker = Square("preview-" + direction, (0., 0.))
            tracker.observe((2.36, 0.), tracker.command())
            self.assertAlmostEqual(tracker.command(), sign * MAX_STEP)
            self.assertEqual(tracker.visits, [])
            # Missed the circle. The next target cannot be credited out of order.
            tracker.observe((3., 3. * sign), tracker.command())
            self.assertEqual(tracker.visits, [])
            self.assertAlmostEqual(tracker.command(), 0.)
            goals = corners(direction)
            self.assertEqual(aim_index("preview", goals, 1, (3.01, 2.5 * sign)), 2)
            self.assertEqual(aim_index("preview", goals, 1, (3.32, 2.5 * sign)), 1)
            self.assertEqual(aim_index("preview", goals, 2, (-.6, 3. * sign)), 2)
            self.assertEqual(aim_index("preview", goals, 2, (.6, 3. * sign)), 3)
            self.assertEqual(aim_index("preview", goals, 3, (.1, .6 * sign)), 3)
            self.assertEqual(aim_index("feedback", goals, 0, (2.25, 0.)), 0)
            for speed in (.55, .60, .65, .70, .75, .80, .85, .90, 1.0):
                with self.subTest(direction=direction, speed=speed):
                    self.assertEqual(follow("preview-"+direction, speed).report(False)["status"], "finished")

    def test_preview_is_a_separate_matched_experiment(self):
        pilot = square_plan(check=True, preview=True)
        validation = square_plan(preview=True)
        self.assertEqual((len(pilot), len(validation)), (8, 80))
        self.assertEqual(set(validation), {f"{r}-s{s}" for s in range(4001, 4021) for r in PREVIEW_ROUTES})
        self.assertFalse(set(validation) & (set(pilot) | set(square_plan())))

    def test_legacy_schedule_and_optional_start(self):
        self.assertEqual(select_commands(None), COMMANDS)
        self.assertEqual(len(COMMANDS), 5)
        for i, cmd in enumerate(COMMANDS):
            name, angle, speed = command_at(COMMANDS, (i + 1) * 200 - 1, 200, 50)
            self.assertEqual(name, cmd[0])
            self.assertAlmostEqual(math.remainder(angle-cmd[1], 2*math.pi), 0.)
            self.assertAlmostEqual(speed, cmd[2])
        staged = select_commands(["forward_0.5"]*4+["forward_0.75"]*11)
        self.assertEqual(command_at(staged, 200, 50, 50)[2], .505)
        self.assertEqual(command_at(staged, 249, 50, 50)[2], .75)
