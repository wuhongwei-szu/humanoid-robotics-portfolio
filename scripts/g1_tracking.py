"""Diagnose one G1 fixed-start trace. No model loading or simulator required.

python g1_tracking.py rollout_model4493_perframe_start40_contact_cpu.npz motion.npz
Add --csv for the phase table. All intervals are inclusive post-action motion steps.
Use --fixed-windows for a second trace without assuming the same contact transitions.
"""
import argparse
import csv
import json
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def multiply(a, b):
    """Quaternion product, scalar component first (Isaac Lab)."""
    return np.column_stack((a[:, 0]*b[:, 0] - (a[:, 1:]*b[:, 1:]).sum(1),
                            a[:, :1]*b[:, 1:] + b[:, :1]*a[:, 1:] + np.cross(a[:, 1:], b[:, 1:])))


def angular_error(robot, reference):
    """Unsigned shortest rotation in degrees. The sign of a quaternion is immaterial."""
    q = multiply(robot, reference * [1, -1, -1, -1])
    return np.degrees(2 * np.arctan2(norm(q[:, 1:]), np.abs(q[:, 0])))


def orientation_timing(robot, reference, steps, cache_radians):
    """Compare the stored command metric with both reference phases."""
    before = angular_error(robot, reference[steps - 1])
    after = angular_error(robot, reference[steps])
    cached = np.degrees(np.asarray(cache_radians, dtype=float))
    require(cached.shape == steps.shape, "Expected one orientation metric per action")
    residual = float(np.max(np.abs(before - cached)))
    require(residual < 1e-3, "Original G1 metric does not match the pre-update reference")

    def peak(values, offset):
        i = int(np.argmax(values))
        return dict(video_index=i, reference_index=int(steps[i]) + offset, degrees=round(float(values[i]), 5))

    return dict(cached=peak(cached, -1), synchronized=peak(after, 0),
                max_cache_check_deg=residual,
                max_phase_difference_deg=float(np.max(np.abs(cached - after))))


def torso(p, q, joints, names, bodies, reference=None):
    """G1 main.urdf chain from pelvis to torso. Verify each reference link."""
    p, q = p.astype(float), q.astype(float)
    for name, axis, child in [("yaw", 2, "waist_yaw_link"), ("roll", 0, "waist_roll_link"),
                              ("pitch", 1, "torso_link")]:
        if name == "roll":
            offset = np.array([-0.0039635, 0., 0.044])
            cross = 2 * np.cross(q[:, 1:], offset)
            p = p + offset + q[:, :1]*cross + np.cross(q[:, 1:], cross)
        half = joints[:, names.index(f"waist_{name}_joint")].astype(float) / 2
        inc = np.zeros_like(q)
        inc[:, 0], inc[:, axis+1] = np.cos(half), np.sin(half)
        q = multiply(q, inc)
        if reference is not None:
            index = bodies.index(child)
            goal = reference["body_quat_w"][:, index]
            require(np.max(np.minimum(norm(q - goal), norm(q + goal))) < 1e-5,
                    f"Joint order or rotation mismatch at {child}")
            require(norm(p - reference["body_pos_w"][:, index]).max() < 1e-5,
                    f"URDF position mismatch at {child}")
    return p, q


def right_transition(on):
    """Return the unloaded interval before the final bilateral-contact phase."""
    last_gap = np.flatnonzero(~on.all(1))
    require(last_gap.size and last_gap[-1] < len(on) - 1, "Missing bilateral-contact tail")
    end = int(last_gap[-1]) + 1
    right_support = np.flatnonzero(on[:end, 1])
    require(right_support.size and right_support[-1] < end - 1, "No terminal right-foot transition")
    return int(right_support[-1]) + 1, end


def compute(r, m, *, fixed_windows=False):
    t = r["motion_step"]
    fps = 50
    require(m["fps"].item() == fps and np.array_equal(t, np.arange(41, 277)) and
            np.array_equal(r["motion_step_before_action"], t - 1) and
            r["requested_start_frame"].item() == 40 and not r["done"].any() and
            r["seed"].item() == 42 and not r["training_events_enabled"].item(),
            "Expected a contiguous fixed-start export")
    names, bodies = r["joint_names"].tolist(), r["body_names"].tolist()
    feet = r["foot_names"].tolist()
    require(feet == ["left_ankle_roll_link", "right_ankle_roll_link"], "Unexpected foot order")
    cols = [bodies.index(name) for name in feet]
    ankle = r["foot_body_pos"].astype(float)
    target = m["body_pos_w"][t][:, cols].astype(float)
    err_z = r["ee_error_z"].astype(float)
    require(abs(abs(target[:, :, 2]-ankle[:, :, 2])-err_z[:, :2]).max() < 1e-6,
            "Reference ankle heights do not match post-action frames")
    pelvis = bodies.index("pelvis")
    rp, rq = torso(m["body_pos_w"][:, pelvis], m["body_quat_w"][:, pelvis],
                   m["joint_pos"], names, bodies, m)
    sp, sq = torso(r["root_pos"], r["root_quat"], r["joint_pos"], names, bodies)
    logged_torso = m["body_quat_w"][:, bodies.index("torso_link")].astype(float)
    require(abs(norm(rp[t] - sp) - r["anchor_error_3d"]).max() < 1e-5,
            "Torso origins disagree with the exporter")

    # MotionCommand._update_command aligns torso XY and applies the yaw component
    # of q_robot * inverse(q_reference). It keeps the reference torso height.
    w, x, y, z = multiply(sq, rq[t] * [1, -1, -1, -1]).T
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
    goal = np.einsum("bij,bkj->bki", rot, target[:, :, :2] - rp[t, None, :2])
    actual = ankle[:, :, :2] - sp[:, None, :2]
    delta = goal - actual
    err_xy = np.sqrt(np.maximum(0., r["ee_error_3d"].astype(float)**2 - err_z**2))
    discrepancy = float(abs(norm(delta) - err_xy[:, :2]).max())
    require(discrepancy < 1e-5, "Ankle errors disagree with the stored export")

    # For each pair, mean squared error = midpoint^2 + (length gap/2)^2
    # + length_ref * length_sim * sin(angle/2)^2. No fit or tunable weights.
    a, b = goal[:, 1]-goal[:, 0], actual[:, 1]-actual[:, 0]
    la, lb = norm(a), norm(b)
    require(np.all(la > 0) and np.all(lb > 0), "Coincident ankles do not define an axis")
    angle = np.arccos(np.clip((a*b).sum(1) / (la*lb), -1, 1))
    parts = np.column_stack((norm(delta.mean(1))**2, ((la-lb)/2)**2,
                             la*lb*np.sin(angle/2)**2))
    require(np.allclose(parts.sum(1), np.mean(norm(delta)**2, axis=1), atol=1e-12, rtol=0),
            "Squared-error identity failed")
    force = norm(r["foot_contact_force"].astype(float))
    require(np.isfinite(force).all(), "Missing foot forces")
    on = force > 1.0
    both = on.all(1)

    def ground_turn(points):
        # Net heading change of the left-to-right ankle line in its own world XY.
        line = points[:, 1, :2] - points[:, 0, :2]
        angle = np.unwrap(np.arctan2(line[:, 1], line[:, 0]))
        return np.degrees(angle[-1] - angle[0])

    def phase(label, i, j):
        block = slice(i, j)
        require(parts[block].sum() > 0, "Zero error cannot be apportioned")
        shares = 100 * parts[block].sum(0) / parts[block].sum()
        def displacement(points):
            return 100 * norm(points[j-1, 1, :2] - points[i, 1, :2])
        fields = dict(phase=label, start=int(t[i]), end=int(t[j-1]), samples=j-i,
                      both_gt_1N=int(both[block].sum()),
                      ankle_xy_mean_cm=100*err_xy[block, :2].mean(),
                      wrist_xy_mean_cm=100*err_xy[block, 2:].mean(),
                      ankle_xy_rms_cm=100*np.sqrt(parts[block].sum(1).mean()),
                      ankle_axis_deg=np.degrees(angle[block]).mean(),
                      midpoint_pct=shares[0], spacing_pct=shares[1], direction_pct=shares[2],
                      ref_right_net_xy_cm=displacement(target), sim_right_net_xy_cm=displacement(ankle),
                      ref_world_axis_turn_deg=ground_turn(target[block]),
                      sim_world_axis_turn_deg=ground_turn(ankle[block]))
        return {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in fields.items()}

    # Matched windows do not imply matched contact states in a second recording.
    n = len(t)
    if fixed_windows:
        i, j = map(int, np.searchsorted(t, [203, 213]))
        transition = [phase("fixed_203_212", i, j), phase("fixed_213_276", j, n)]
    else:
        begin, end = right_transition(on)
        transition = [phase("right_le_1N", begin, end), phase("both_gt_1N_tail", end, n)]
    windows = np.convolve(err_xy[:, :2].mean(1), np.ones(fps)/fps, mode="valid")
    worst = int(windows.argmax())
    peak = int(abs(la-lb).argmax())
    return {
        "frames": "after action, reference frame indices inclusive",
        "orientation": orientation_timing(sq, logged_torso, t, r["anchor_error_ori"]),
        "ankle_checks": int(err_xy[:, :2].size), "max_reconstruction_error_m": discrepancy,
        "foot_samples_gt_1N": on.sum(0).tolist(),
        "one_second_windows": len(windows), "worst_mean_ankle_xy": [int(t[worst]), int(t[worst+fps-1])],
        "largest_spacing_gap": {"frame": int(t[peak]), "reference_cm": round(100*la[peak], 5),
                                "sim_cm": round(100*lb[peak], 5), "gap_cm": round(100*abs(la[peak]-lb[peak]), 5)},
        "phases": [phase("all", 0, n), phase("first_second", 0, fps),
                   *transition, phase("last_second", n-fps, n)]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout")
    parser.add_argument("motion")
    parser.add_argument("--csv", action="store_true")
    parser.add_argument("--fixed-windows", action="store_true",
                        help="Compare the original 203–212 and 213–276 time spans across traces")
    args = parser.parse_args()
    with np.load(args.rollout, allow_pickle=False) as r, np.load(args.motion, allow_pickle=False) as m:
        result = compute(r, m, fixed_windows=args.fixed_windows)
    if args.csv:
        rows = result["phases"]
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
