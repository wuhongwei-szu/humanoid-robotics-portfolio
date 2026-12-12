"""Verify ordered T800 waypoint trials from full poses and export a small, relative XY replay."""

import argparse
from bisect import bisect_right
import csv
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
from statistics import median

import numpy as np

import check_replays as replay
from summarize_starts import TERMS, contact_pairs, initial_state
from summarize_steering_panel import FILES, MODEL, check_states, read_npz
from eval_t800_steering import summarize_columns
from prior_contract import WALK12_EE_BODY_NAMES
from run_steering_panel import square_plan
from waypoints import (DIRECTIONS, HZ, LEG, LIMIT, MAX_STEP, MODES, PREVIEW_MODES, RADIUS, RAMP,
                       SIDE, SPEED, aim_index, corners, timed_heading)


HEADER = dict(hz=HZ, side_mm=round(1000*SIDE), radius_mm=round(1000*RADIUS), limit=LIMIT)
PUBLIC = ("seed", "direction", "mode", "status", "steps", "visits", "trace")
FIELDS = (*PUBLIC[:5], "valid_s", "finish_s", "visited", "visit_steps", "next_goal", "closest_next_m",
          "closest_step", "end_home_m", "stop_terms", "body_pairs", "initial_sha256",
          "outside_max_m", "outside_step", "preview_commands")


def score(xy, direction):
    """xy[0] is the origin. Search for each entry strictly after the preceding one."""
    visits = []
    for goal in corners(direction):
        first = visits[-1] if visits else 0
        distances = [math.dist(p, goal) for p in xy[first:]]
        hit = next((i for i, d in enumerate(distances) if i and d <= RADIUS), None)
        if hit is None:
            # Include the pose at target activation, even when no action has survived yet.
            return visits, min(distances), first + int(np.argmin(distances))
        visits.append(first+hit)
    return visits, None, None


def outside(xy, direction):
    """Distance to the closed square. An interior point contributes zero."""
    xy = np.asarray(xy, dtype=float)
    reflected = xy * np.array([1, 1 if direction == "ccw" else -1])
    return np.linalg.norm(reflected - np.clip(reflected, 0., SIDE), axis=-1)


def targets_in_order(xy, visits, mode, direction):
    targets = corners(direction)
    for i, pos in enumerate(xy[:-1]):
        index = bisect_right(visits, i)
        yield index, aim_index(mode, targets, index, pos)


def commands(xy, visits, mode, direction):
    """The action for observation i+1 must use pose i, never the pose it produces."""
    angle = 0.
    targets = corners(direction)
    for i, (_, target) in enumerate(targets_in_order(xy, visits, mode, direction)):
        if mode == "timed":
            angle = timed_heading(i, direction)
        else:
            pos = xy[i]
            gx, gy = targets[target]
            delta = math.remainder(math.atan2(gy-pos[1], gx-pos[0])-angle, math.tau)
            angle += max(-MAX_STEP, min(MAX_STEP, delta))
        yield math.cos(angle), math.sin(angle)


def check_samples(data, report, route, headings):
    n = len(headings)
    if not n:
        if report["segments"] or any(data[k].shape != (0,) for k in replay.SCALARS | replay.VECTORS | {"foot_pos_xy"}):
            raise ValueError("Expected no samples on first-step termination")
        return
    replay.check_layout(data, n)
    if data["done"].any() or not np.all(data["segment"] == route) or len(report["segments"]) != 1:
        raise ValueError("Reset frame or unexpected segment")
    replay.close(data["command_speed"], np.full(n, SPEED), "command speed")
    replay.close(data["target_dir"], headings, "pre-action direction")
    replay.close(data["projected_speed"], np.sum(data["velocity"] * data["target_dir"], axis=1), "projection")
    replay.close(data["velocity_error"], np.linalg.norm(data["velocity"]-SPEED*data["target_dir"], axis=1), "error")
    saved = report["segments"][0]
    for key, value in summarize_columns(route, SPEED, data).items():
        if key == "segment" or (key == "foot_contact_slip_mean_mps" and None in value):
            if saved[key] != value:
                raise ValueError(f"Unexpected {key}")
        else:
            replay.close(saved[key], value, key)


def sample_steps(n, visits):
    return sorted({*range(0, n+1, 5), *visits, n})


def verify(seed, route, report, data, states):
    mode, direction = route.split("-")
    start = initial_state(report)
    n = report["continuous_steps_before_first_termination"]
    stop = report["first_termination"]
    if (type(n) is not int or not 0 <= n <= LIMIT or report["seed"] != seed
            or report["requested_steps"] != LIMIT or report["steps_per_command"] != LIMIT
            or report["step_dt"] != 1/HZ or report["transition_steps"] != RAMP
            or PureWindowsPath(report["checkpoint"]).name != MODEL or report["prior_ee_contract"] != "walk12"
            or tuple(report["prior_ee_body_names"]) != WALK12_EE_BODY_NAMES
            or report["random_command_resampling_disabled"] is not True
            or report["command_observation_refreshed_before_policy"] is not True
            or report["command_observation_max_error"] != 0 or len(data["step"]) != n):
        raise ValueError("Wrong route protocol or sample count")
    terms = [] if stop is None else stop["terms"]
    if stop is not None and (type(stop["step"]) is not int or stop["step"] != n or n == LIMIT
                             or not isinstance(terms, list)
                             or not terms or not set(terms) <= TERMS or len(set(terms)) != len(terms)):
        raise ValueError("Invalid first termination")
    check_states(states, data, seed)
    xy = np.zeros((n+1, 2))
    if n:
        xy[1:] = states["root_pos"][:, :2].astype(float) - start[:2]
    visits, closest, at = score(xy, direction)
    if len(visits) == 4:
        if visits[-1] != n or stop is not None:
            raise ValueError("A finished route must end on its fourth entry")
        status = "finished"
    elif stop is not None:
        status = "terminated"
    elif n == LIMIT:
        status = "timeout"
    else:
        raise ValueError("Premature end without termination")
    expected = dict(mode=mode, direction=direction, side_m=SIDE, radius_m=RADIUS, hz=HZ, limit=LIMIT,
                    nominal_speed_mps=SPEED, nominal_leg_steps=LEG, quarter_turn_steps=RAMP,
                    origin_xy_m=start[:2].tolist(), localization="sim_root_xy", steps=n, status=status, visits=visits)
    if report["square"] != expected:
        raise ValueError("Reported route metadata, visits or outcome differ from raw poses")
    check_samples(data, report, route, list(commands(xy, visits, mode, direction)))
    trace = [[i, *map(round, 1000*xy[i])] for i in sample_steps(n, visits)]
    excursions = outside(xy, direction)
    peak = int(np.argmax(excursions))
    lead = sum(current != aim for current, aim in targets_in_order(xy, visits, mode, direction))
    core = dict(seed=seed, direction=direction, mode=mode, status=status, steps=n)
    row = dict(**core, valid_s=n/HZ, finish_s=n/HZ if status == "finished" else None, visited=len(visits),
               visit_steps="|".join(map(str, visits)), next_goal=len(visits)+1 if closest is not None else None,
               closest_next_m=closest, closest_step=at, end_home_m=math.hypot(*xy[-1]),
               stop_terms="|".join(terms), body_pairs=contact_pairs(stop) if "self_collision" in terms else "",
               initial_sha256=hashlib.sha256(start.tobytes()).hexdigest(),
               outside_max_m=float(excursions[peak]), outside_step=peak, preview_commands=lead)
    return row, dict(**core, visits=visits, trace=trace), start


def plan_for(names):
    for preview in (False, True):
        for pilot in (True, False):
            plan = square_plan(check=pilot, preview=preview)
            if list(plan) == names:
                return plan
    raise ValueError("Expected all pilot or evaluation runs once, in plan order")


def audit(root, *, expected_plan=None):
    items = json.loads((root / "plan.json").read_bytes(), object_pairs_hook=list)
    plan = plan_for([name for name, _ in items]) if expected_plan is None else expected_plan
    if items != list(plan.items()) or {p.name for p in root.iterdir() if p.is_dir()} != plan.keys():
        raise ValueError("Plan flags or trial directories differ")
    starts, rows, runs = {}, [], []
    for name, flags in items:
        folder = root / name
        if not all((folder / f).is_file() for f in FILES):
            raise ValueError(f"Missing evidence for {name}")
        seed = int(flags[flags.index("--seed")+1])
        route = flags[flags.index("--square")+1]
        row, run, start = verify(seed, route, json.loads((folder / "metrics.json").read_bytes()),
                                 read_npz(folder / "rollout_metrics.npz"), read_npz(folder / "policy_states.npz"))
        if not np.array_equal(starts.setdefault(seed, start), start):
            raise ValueError(f"Unmatched pre-action qpos/qvel for seed {seed}")
        rows.append(row)
        runs.append(run)
    if len({tuple(pose) for pose in starts.values()}) != len(starts):
        raise ValueError("Different seeds share a pre-action state")
    return rows, runs


def export(dest, rows, runs):
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "routes.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "routes.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(dict(**HEADER, runs=runs), stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def read_export(root):
    """Check compact replay consistency. Only the raw mode can verify every control step."""
    payload = json.loads((root / "routes.json").read_bytes())
    runs = payload.pop("runs")
    with (root / "routes.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if payload != HEADER or reader.fieldnames != list(FIELDS) or len(rows) != len(runs):
        raise ValueError("Wrong replay header or coverage")
    plan_for([f"{r['mode']}-{r['direction']}-s{r['seed']}" for r in runs])
    starts = {}
    for row, run in zip(rows, runs):
        n, visits, trace = run["steps"], run["visits"], run["trace"]
        seed, digest = run["seed"], row["initial_sha256"]
        if (set(run) != set(PUBLIC) or any(str(run[k]) != row[k] for k in PUBLIC[:5])
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or starts.setdefault(seed, digest) != digest or type(seed) is not int
                or type(n) is not int or not 0 <= n <= LIMIT or len(visits) > 4
                or visits != sorted(set(visits)) or any(type(t) is not int or not 1 <= t <= n for t in visits)
                or row["visit_steps"] != "|".join(map(str, visits)) or int(row["visited"]) != len(visits)
                or float(row["valid_s"]) != n/HZ):
            raise ValueError("Inconsistent paired trial")
        finished = len(visits) == 4
        status = "finished" if finished else ("timeout" if n == LIMIT else "terminated")
        if (status != run["status"] or bool(row["stop_terms"]) != (status == "terminated")
                or (row["stop_terms"] and not set(row["stop_terms"].split("|")) <= TERMS)
                or bool(row["body_pairs"]) != ("self_collision" in row["stop_terms"])
                or (finished and (visits[-1] != n or float(row["finish_s"]) != n/HZ))
                or (not finished and (row["finish_s"] or int(row["next_goal"]) != len(visits)+1))):
            raise ValueError("Inconsistent outcome")
        if (not trace or trace[0] != [0, 0, 0] or [p[0] for p in trace] != sample_steps(n, visits)
                or any(len(p) != 3 or any(type(v) is not int for v in p) for p in trace)):
            raise ValueError("Invalid trace samples")
        # Millimetre rounding may move a boundary point by up to sqrt(0.5) mm.
        goals = corners(run["direction"])
        for t, x, y in trace:
            k = bisect_right(visits, t-1)
            dist = math.dist((x/1000, y/1000), goals[k])
            if (t in visits and dist > RADIUS+.000708) or (t not in visits and dist < RADIUS-.000708):
                raise ValueError("Trace and ordered visits disagree")
        lead = int(row["preview_commands"])
        if not 0 <= lead <= n or (lead and run["mode"] != "preview"):
            raise ValueError("Invalid preview command count")
        peak, margin = int(row["outside_step"]), float(row["outside_max_m"])
        offsets = outside(np.asarray(trace)[:, 1:] / 1000., run["direction"])
        observed = {p[0]: value for p, value in zip(trace, offsets)}
        if (not 0 <= peak <= n or not 0 <= margin < math.inf or margin + .000708 < max(offsets)
                or (peak in observed and abs(observed[peak] - margin) > .000708)):
            raise ValueError("Wrong maximum excursion")
        if not math.isclose(math.hypot(*trace[-1][1:])/1000, float(row["end_home_m"]), abs_tol=.000708):
            raise ValueError("Wrong final distance")
        if finished:
            if row["next_goal"] or row["closest_next_m"] or row["closest_step"]:
                raise ValueError("No pending goal after completion")
        else:
            first = visits[-1] if visits else 0
            at, best = int(row["closest_step"]), float(row["closest_next_m"])
            sampled = {t: math.dist((x/1000, y/1000), goals[len(visits)]) for t,x,y in trace if t >= first}
            if (not first <= at <= n or not RADIUS < best <= min(sampled.values()) + .000708
                    or (at in sampled and abs(sampled[at]-best) > .000708)):
                raise ValueError("Wrong closest approach")
    if len(set(starts.values())) != len(starts):
        raise ValueError("Different seeds share a pre-action state")
    return runs


def completed_pairs(runs, modes, directions):
    """Count each initial state once, requiring completion in all requested directions."""
    success = {(r["seed"], r["direction"], r["mode"]): r["status"] == "finished" for r in runs}
    seeds = {r["seed"] for r in runs}
    flags = [tuple(all(success[seed, d, mode] for d in directions) for mode in modes) for seed in seeds]
    return tuple(flags.count(key) for key in ((True, True), (True, False), (False, True), (False, False)))


def describe(runs):
    seeds = {r["seed"] for r in runs}
    modes = PREVIEW_MODES if any(r["mode"] == "preview" for r in runs) else MODES
    print("Pilot" if len(seeds) == 2 else "Evaluation", len(seeds), "matched initial states")
    for dirs in (DIRECTIONS[:1], DIRECTIONS[1:], DIRECTIONS):
        both, a, b, neither = completed_pairs(runs, modes, dirs)
        print("/".join(dirs), f"{modes[0]} {both+a}/{len(seeds)}, {modes[1]} {both+b}/{len(seeds)}",
              f"both {both}, {modes[0]} only {a}, {modes[1]} only {b}, neither {neither}")


def match_runs(rows):
    """Key each comparison by start and direction, independent of plan order."""
    modes = PREVIEW_MODES if any(r["mode"] == "preview" for r in rows) else MODES
    pairs = {}
    for row in rows:
        pair = pairs.setdefault((int(row["seed"]), row["direction"]), {})
        if row["mode"] in pair:
            raise ValueError("Duplicate direction and start within a method")
        pair[row["mode"]] = row
    if any(set(pair) != set(modes) for pair in pairs.values()):
        raise ValueError("Incomplete comparison")
    return modes, pairs


def path_shape(xy, direction):
    """Mean distance to the four finite sides, and the least closely visited turn."""
    points = np.asarray(xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite XY samples")
    goals = np.asarray(corners(direction), dtype=float)
    begin = np.roll(goals, 1, axis=0)
    delta = goals - begin
    u = np.clip(((points[:, None] - begin) * delta).sum(axis=2) / (delta * delta).sum(axis=1), 0., 1.)
    offsets = points[:, None] - (begin + u[:, :, None] * delta)
    nearest = np.linalg.norm(offsets, axis=2).min(axis=1)
    approach = np.linalg.norm(points[:, None] - goals[:3], axis=2).min(axis=0)
    return float(nearest.mean()), float(approach.max())


def recorded_xy(folder):
    """Read all valid post-action samples after the full panel audit."""
    origin = initial_state(json.loads((folder / "metrics.json").read_bytes()))[:2]
    with np.load(folder / "policy_states.npz", allow_pickle=False) as states:
        return states["root_pos"].astype(float).reshape(-1, 3)[:, :2] - origin


def shape_summary(runs, raw=None):
    """Secondary diagnostics for validated runs. Never use them to pick a candidate."""
    modes, pairs = match_runs(runs)
    matched = [p for p in pairs.values() if all(r["status"] == "finished" for r in p.values())]
    report = {"hz": HZ if raw is not None else HZ // 5, "paired_finishes": len(matched)}
    if not matched:
        return report

    def measure(run):
        direction = run["direction"]
        if raw is None:
            # Extra samples at visits and the last event must not overweight corners.
            xy = np.asarray([(x, y) for t, x, y in run["trace"] if t and t % 5 == 0]) / 1000
        else:
            folder = raw / f"{run['mode']}-{direction}-s{run['seed']}"
            xy = recorded_xy(folder)
        return path_shape(xy, direction)

    scores = np.array([[measure(p[m]) for m in modes] for p in matched])
    for i, key in enumerate(("mean_edge_m", "worst_corner_m")):
        before, after = scores[:, :, i].T
        report[key] = {
            modes[0]: float(median(before)), modes[1]: float(median(after)),
            "median_paired_delta": float(median(after - before)),
            "second_lower": int((after < before).sum()), "second_higher": int((after > before).sum()),
        }
    return report


def paired_summary(rows):
    """Condition duration and excursion differences on completing both matched runs."""
    modes, pairs = match_runs(rows)
    matched = [p for p in pairs.values() if all(r["status"] == "finished" for r in p.values())]
    summary = {"paired_finishes": len(matched), "routes_per_method": len(pairs)}
    for mode in modes:
        group = [p[mode] for p in pairs.values()]
        summary[mode] = {k: sum(r["status"] == k for r in group) for k in ("finished", "timeout", "terminated")}
    for key in ("finish_s", "outside_max_m"):
        if matched:
            left, right = ([float(p[m][key]) for p in matched] for m in modes)
            summary[key] = {modes[0]: median(left), modes[1]: median(right),
                            "median_paired_delta": median(y - x for x, y in zip(left, right))}
    # Apply the pre-specified comparison only to the entire fresh panel, never to pilot runs.
    names = {f"{r['mode']}-{r['direction']}-s{r['seed']}" for r in rows}
    if modes == PREVIEW_MODES and names == square_plan(preview=True).keys():
        both, feedback_only, preview_only, _ = completed_pairs(rows, modes, DIRECTIONS)
        summary["both_directions"] = {"feedback": both + feedback_only, "preview": both + preview_only}
        summary["preview_candidate"] = (
            preview_only >= feedback_only
            and summary["preview"]["terminated"] <= summary["feedback"]["terminated"]
            and bool(matched) and summary["outside_max_m"]["median_paired_delta"] < 0
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raw panel, or a public export with --from-export")
    parser.add_argument("--path-shape", action="store_true",
                        help="Also compare the entire square boundary and three turn centers on shared completions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output-dir", type=Path, help="New directory for routes.csv and routes.json")
    mode.add_argument("--from-export", action="store_true")
    args = parser.parse_args()
    if args.from_export:
        runs = read_export(args.source)
        with (args.source / "routes.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows, runs = audit(args.source)
        if args.output_dir:
            export(args.output_dir, rows, runs)
    describe(runs)
    print(json.dumps(paired_summary(rows), allow_nan=False))
    if args.path_shape:
        print(json.dumps(shape_summary(runs, None if args.from_export else args.source), allow_nan=False))


if __name__ == "__main__":
    main()
