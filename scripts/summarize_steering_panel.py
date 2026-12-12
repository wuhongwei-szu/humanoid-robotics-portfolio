"""Audit T800 panel exports on CPU and summarize matched 50/75-step transitions."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path, PureWindowsPath

import numpy as np

import check_replays as replay
from eval_t800_steering import summarize_columns
from prior_contract import WALK12_EE_BODY_NAMES
from run_steering_panel import SEEDS, label, options, schedules


FILES = ("metrics.json", "rollout_metrics.npz", "policy_states.npz")
MODEL = "model_36991.pt"
POSE_FIELDS = ("root_delta_m", "rotation_delta_deg", "joint_max_delta_rad")
PAIR_FIELDS = tuple("paired_" + k for k in POSE_FIELDS)
KEYS = ("seed", "direction", "ramp")
RUN_FIELDS = (*KEYS, "status", "requested_steps", "continuous_steps", "first_stop_step",
              "stop_terms", "actor_max_error", "yaw_change_deg", "pose_reference", *POSE_FIELDS,
              *PAIR_FIELDS, "nearest_seed", "nearest_joint_max_delta_rad")
WINDOW_FIELDS = (*KEYS, "segment", "window", "start", "end_exclusive", "target_mps", "mean_command_mps",
                 "projected_mps", "bias_mps", "projected_mae_mps", "velocity_error_mps",
                 "single_steps", "double_steps", "flight_steps", "contact_l", "contact_r",
                 "slip_l_mps", "slip_r_mps", "clearance_l_m", "clearance_r_m", "height_corr",
                 "straight_gait_limits")


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def check_states(states, data, seed):
    """Validate state alignment against the recorded heading, then retain only pose 0 and yaw change."""
    n = len(data["step"])
    names = states["joint_names"].tolist()
    if (states["seed"].item() != seed or states["checkpoint"].item() != MODEL
            or states["root_quaternion_order"].item() != "wxyz" or len(names) != 25
            or any(not name.startswith(f"J{i:02d}_") for i, name in enumerate(names))):
        raise ValueError("Unexpected state metadata")
    for key, width in (("joint_pos", 25), ("root_pos", 3), ("root_quat_wxyz", 4)):
        arr = states[key]
        if arr.shape != ((n, width) if n else (0,)) or not np.isfinite(arr).all():
            raise ValueError(f"Unexpected state column: {key}")
    if not n:
        return None, None
    q = states["root_quat_wxyz"].astype(float)
    norms = np.linalg.norm(q, axis=1)
    replay.close(norms, np.ones(n), "root quaternion norm")
    q /= norms[:, None]
    w, x, y, z = q.T
    yaw = np.unwrap(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))
    facing = np.column_stack((np.cos(yaw), np.sin(yaw)))
    replay.close((facing * data["target_dir"]).sum(axis=1), data["face_dot"], "state heading")
    pose = (states["root_pos"][0].astype(float), q[0], states["joint_pos"][0].astype(float))
    return pose, float(np.degrees(yaw[-1] - yaw[0]))


def pose_delta(a, b):
    """Quaternion signs are interchangeable. Compare only runs with the same first command."""
    angle = 4 * np.arcsin(np.clip(min(np.linalg.norm(a[1] - b[1]), np.linalg.norm(a[1] + b[1])) / 2, 0, 1))
    return np.linalg.norm(a[0] - b[0]), np.degrees(angle), np.max(np.abs(a[2] - b[2]))


def compare_starts(runs, poses):
    """Compare post-step 0 poses within each first command, within pairs and across new seeds."""
    refs = {}
    for run in runs:
        key = seed, direction, ramp = tuple(run[k] for k in KEYS)
        if key not in poses:
            continue
        p = poses[key]
        ref = refs.setdefault(direction == "straight", key)
        run["pose_reference"] = label(*ref)
        run.update(zip(POSE_FIELDS, pose_delta(poses[ref], p)))
        if seed in SEEDS:
            if ramp == 75 and (seed, direction, 50) in poses:
                run.update(zip(PAIR_FIELDS, pose_delta(poses[seed, direction, 50], p)))
            peers = [(pose_delta(p, poses[s, direction, ramp])[2], s) for s in SEEDS
                     if s != seed and (s, direction, ramp) in poses]
            if peers:
                run["nearest_joint_max_delta_rad"], run["nearest_seed"] = min(peers)


def gait_limits(single, count, corr, slip, clearance):
    """The historical fixed-walk limits. No speed threshold is implied."""
    if corr is None or any(v is None for v in slip):
        return None
    return single / count > .4 and corr < .2 and max(slip) < .11 and min(clearance) > .08


def validate_window(r):
    """Reconcile the shared denominators before reducing a public CSV."""
    length = int(r["end_exclusive"]) - int(r["start"])
    counts = [int(r[k]) for k in ("single_steps", "double_steps", "flight_steps", "contact_l", "contact_r")]
    single, both, flight, left, right = counts
    if (length < 1 or min(counts) < 0 or single + both + flight != length
            or left + right != single + 2*both or min(left, right) < both):
        raise ValueError("Inconsistent contact counts")
    slip = [float(r[k]) if r[k] else None for k in ("slip_l_mps", "slip_r_mps")]
    if any(bool(n) != (v is not None) for n, v in zip((left, right), slip)):
        raise ValueError("Inconsistent slip and contact counts")
    clear = [float(r[k]) for k in ("clearance_l_m", "clearance_r_m")]
    corr = float(r["height_corr"]) if r["height_corr"] else None
    target = float(r["target_mps"])
    proj, bias = float(r["projected_mps"]), float(r["bias_mps"])
    measures = [float(r[k]) for k in ("mean_command_mps", "projected_mae_mps", "velocity_error_mps")]
    values = [*measures, *clear, *(v for v in slip if v is not None)]
    if (not np.isfinite([*values, target, proj, bias]).all() or min(values) < 0
            or (corr is not None and not -1 <= corr <= 1)
            or not np.isclose(proj-target, bias, rtol=0, atol=1e-12)):
        raise ValueError("Invalid window measurements")
    expected = None
    if r["direction"] == "straight" and r["window"] == "full":
        expected = gait_limits(single, length, corr, slip, clear)
    if r["straight_gait_limits"] != (str(expected) if expected is not None else ""):
        raise ValueError("Inconsistent fixed-walk result")


def window(data, speed, start, end, command, kind, straight):
    name, _, target = command
    span = slice(start, end)
    values = {k: v[span] for k, v in data.items()}
    stats = summarize_columns(name, target, values)
    contact = values["foot_contact"]
    single = int((contact[:, 0] != contact[:, 1]).sum())
    both = int(contact.all(axis=1).sum())
    slip = stats["foot_contact_slip_mean_mps"]
    clear = stats["foot_clearance_p95_m"]
    height = values["foot_height"]
    corr = float(np.corrcoef(height.T)[0, 1]) if (np.ptp(height, axis=0) > 0).all() else None
    # Only the four historical numerical gait limits apply. Speed has no specified pass band.
    gait = None
    if straight and kind == "full":
        gait = gait_limits(single, end-start, corr, slip, clear)
    projected = float(speed[span].mean())
    return dict(segment=name, window=kind, start=start, end_exclusive=end, target_mps=target,
                mean_command_mps=values["command_speed"].mean(),
                projected_mps=projected, bias_mps=projected-target,
                projected_mae_mps=np.abs(speed[span] - values["command_speed"]).mean(),
                velocity_error_mps=stats["mean_velocity_error"], single_steps=single,
                double_steps=both, flight_steps=end-start-single-both, contact_l=contact[:, 0].sum(),
                contact_r=contact[:, 1].sum(), slip_l_mps=slip[0], slip_r_mps=slip[1],
                clearance_l_m=clear[0], clearance_r_m=clear[1], height_corr=corr,
                straight_gait_limits=gait)


def spans(direction, count):
    block, commands = replay.PROTOCOLS[replay.RUNS[direction]]
    for i, command in enumerate(commands):
        start, end = i*block, (i+1)*block
        if start >= count:
            break
        # A truncated block never supplies a tail, even if it has at least 100 samples.
        if end > count:
            yield command, "prefix", start, count
            break
        yield command, "full", start, end
        if command[2] == .75:
            yield command, "tail100", end-100, end


def audit_trial(folder, seed, direction, ramp):
    report = json.loads((folder / FILES[0]).read_bytes())
    if (PureWindowsPath(report["checkpoint"]).name != MODEL or report["prior_ee_contract"] != "walk12"
            or tuple(report["prior_ee_body_names"]) != WALK12_EE_BODY_NAMES):
        raise ValueError("Unexpected model or prior contract")
    stem = replay.RUNS[direction]
    data = read_npz(folder / FILES[1])
    speed = replay.verify_trial(stem, report, data, seed=seed, ramp=ramp)
    pose, yaw_change = check_states(read_npz(folder / FILES[2]), data, seed)
    stop = report["first_termination"]
    terms = stop["terms"] if stop else []
    if any(not re.fullmatch(r"[A-Za-z_]\w*", term) for term in terms):
        raise ValueError("Unexpected termination term")
    key = dict(seed=seed, direction=direction, ramp=ramp)
    run = dict(**key, status="terminated" if stop else "complete", requested_steps=report["requested_steps"],
               continuous_steps=len(speed), first_stop_step=stop["step"] if stop else None,
               stop_terms="|".join(terms), actor_max_error=report["command_observation_max_error"],
               yaw_change_deg=yaw_change)
    rows = [{**key, **window(data, speed, lo, hi, command, kind, direction == "straight")}
            for command, kind, lo, hi in spans(direction, len(speed))]
    return run, rows, pose


def audit_panel(root, partial=False):
    plan = json.loads((root / "plan.json").read_bytes(), object_pairs_hook=list)
    expected = {label(*k): options(*k) for k in schedules()}
    if len(expected) != 28 or plan != list(expected.items()):
        raise ValueError("Plan differs from the 28 expected conditions")
    extra = {d.name for d in root.iterdir() if d.is_dir()} - expected.keys()
    if extra:
        raise ValueError("Unexpected trial directories")
    runs, rows, poses = [], [], {}
    for seed, direction, ramp in schedules():
        name = label(seed, direction, ramp)
        folder = root / name
        if not all((folder / f).is_file() for f in FILES):
            if not partial:
                raise ValueError(f"Missing evidence for {name}")
            runs.append(dict(seed=seed, direction=direction, ramp=ramp, status="missing",
                             requested_steps=500 if direction == "straight" else 1000))
            continue
        run, windows, pose = audit_trial(folder, seed, direction, ramp)
        if pose is not None:
            poses[seed, direction, ramp] = pose
        runs.append(run)
        rows.extend(windows)
    compare_starts(runs, poses)
    return runs, rows


def check_csv(runs, rows):
    """Guard the matched denominator against missing or repeated CSV rows."""
    def key(r):
        return int(r["seed"]), r["direction"], int(r["ramp"])
    if Counter(map(key, runs)) != Counter(schedules()):
        raise ValueError("Expected each of the 28 conditions once")
    wanted = []
    for run in runs:
        _, direction, _ = key(run)
        n = int(run["continuous_steps"] or 0)
        total = 500 if direction == "straight" else 1000
        status = run["status"]
        if (int(run["requested_steps"]) != total or not 0 <= n <= total
                or (status == "complete" and (n != total or run["first_stop_step"]))
                or (status == "terminated" and (n >= total or int(run["first_stop_step"]) != n))
                or (status == "missing" and run["continuous_steps"])
                or status not in ("complete", "terminated", "missing")):
            raise ValueError("Inconsistent run status")
        if status != "missing" and (float(run["actor_max_error"]) != 0
                                         or bool(run["stop_terms"]) != (status == "terminated")):
            raise ValueError("Inconsistent command or stop status")
        wanted.extend((key(run), cmd[0], kind, a, b, cmd[2]) for cmd, kind, a, b in spans(direction, n))
    found = [(key(r), r["segment"], r["window"], int(r["start"]), int(r["end_exclusive"]),
              float(r["target_mps"])) for r in rows]
    if Counter(found) != Counter(wanted):
        raise ValueError("CSV windows differ from the recorded continuous prefixes")
    for r in rows:
        validate_window(r)


def grouped_turns(rows, direction):
    """One observation per seed and ramp, requiring all three scheduled turn tails."""
    groups = {}
    for r in rows:
        if r["direction"] == direction and r["window"] == "tail100" and int(r["seed"]) in SEEDS:
            groups.setdefault((int(r["seed"]), int(r["ramp"])), []).append(r)
    output = {}
    for key, turns in groups.items():
        if sorted(int(t["start"]) for t in turns) != [500, 700, 900]:
            continue
        def mean(field):
            return np.mean([float(t[field]) for t in turns])
        def slip(side):
            counts = [int(t[f"contact_{side}"]) for t in turns]
            return (sum(n * float(t[f"slip_{side}_mps"]) for n, t in zip(counts, turns) if n) / sum(counts)
                    if sum(counts) else None)
        output[key] = dict(projected_mps=mean("projected_mps"), bias_mps=mean("bias_mps"),
                           mean_abs_segment_bias_mps=np.mean([abs(float(t["bias_mps"])) for t in turns]),
                           projected_mae_mps=mean("projected_mae_mps"), velocity_error_mps=mean("velocity_error_mps"),
                           single_pct=mean("single_steps"), double_pct=mean("double_steps"),
                           slip_l_mps=slip("l"), slip_r_mps=slip("r"))
    return output


def describe(runs, rows):
    print("Coverage", dict(Counter(r["status"] for r in runs)), "of", len(runs))
    for ref in sorted({r["pose_reference"] for r in runs if r.get("pose_reference")}):
        subset = [r for r in runs if r.get("pose_reference") == ref]
        print("First exported pose vs", ref, "n =", len(subset),
              {k: max(float(r[k]) for r in subset) for k in POSE_FIELDS})
    pairs = [r for r in runs if r.get(PAIR_FIELDS[0]) not in (None, "")]
    if pairs:
        print("First pose max within 50/75 pairs, n =", len(pairs),
              {k: max(float(r[k]) for r in pairs) for k in PAIR_FIELDS})
    peers = [float(r["nearest_joint_max_delta_rad"]) for r in runs
             if r.get("nearest_joint_max_delta_rad") not in (None, "")]
    if peers:
        print("Minimum across supplemental seeds within a condition, max joint difference (rad):", min(peers))
    for r in runs:
        if r["status"] == "terminated":
            print("First stop", label(*(r[k] for k in KEYS)), r["first_stop_step"], r["stop_terms"])
    for r in rows:
        control = int(r["seed"]) == 42 and r["direction"] != "straight" and r["window"] == "tail100"
        if control or (r["direction"] == "straight" and r["window"] in ("full", "tail100")):
            gait = r["straight_gait_limits"]
            print(label(*(r[k] for k in KEYS)), r["segment"], r["window"],
                  f"projected {float(r['projected_mps']):.6f} m/s",
                  f"straight gait limits={gait}" if gait not in ("", None) else "")
    for direction in ("ccw", "cw"):
        values = grouped_turns(rows, direction)
        seeds = [s for s in SEEDS if (s, 50) in values and (s, 75) in values]
        print(direction, "matched seeds", len(seeds), "/", len(SEEDS), seeds, "r50, r75, paired r75-r50")
        if not seeds:
            continue
        for s in seeds:
            a, b = values[s, 50], values[s, 75]
            print(f"  seed {s} projected {a['projected_mps']:.6f} -> {b['projected_mps']:.6f} m/s, "
                  f"mean abs segment bias {a['mean_abs_segment_bias_mps']:.6f} -> "
                  f"{b['mean_abs_segment_bias_mps']:.6f} m/s")
        for metric in values[seeds[0], 50]:
            x = np.array([[values[s, ramp][metric] for ramp in (50, 75)] for s in seeds], dtype=float)
            x = x[np.isfinite(x).all(axis=1)]
            if len(x):
                print(f"  {metric} n={len(x)}  {x[:,0].mean():.6f}  {x[:,1].mean():.6f}  "
                      f"{(x[:,1]-x[:,0]).mean():+.6f}")
            else:
                print(f"  {metric} n=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path, help="Raw panel directory, or the two CSVs' directory with --from-csv")
    parser.add_argument("--partial", action="store_true", help="Explicitly mark missing trials while a panel is running")
    parser.add_argument("--output-dir", type=Path, help="New directory for runs.csv and windows.csv")
    parser.add_argument("--from-csv", action="store_true", help="Recompute contrasts only, without raw trajectory checks")
    args = parser.parse_args()
    if args.from_csv:
        if args.partial or args.output_dir:
            parser.error("--from-csv only reads exported summaries")
        def read(name, columns):
            with (args.panel / name).open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                if reader.fieldnames != list(columns) or any(None in r or None in r.values() for r in rows):
                    raise ValueError(f"Malformed summary: {name}")
                return rows
        runs, rows = read("runs.csv", RUN_FIELDS), read("windows.csv", WINDOW_FIELDS)
        check_csv(runs, rows)
    else:
        runs, rows = audit_panel(args.panel, args.partial)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=False)
            for name, fields, records in (("runs.csv", RUN_FIELDS, runs), ("windows.csv", WINDOW_FIELDS, rows)):
                with (args.output_dir / name).open("x", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fields, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(records)
    describe(runs, rows)


if __name__ == "__main__":
    main()
