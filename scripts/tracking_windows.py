"""Recompute fixed-start T800 tracking diagnostics from exported poses, without simulation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


# Only the selected, reviewed exports. The older 5999 file also contains 1,190 frames.
EXPORTS = {
    "celebration": ("model_19999.pt", 1054, "9a1df53d5cdcbb201a59bffe7055926b568d277d609910fd851cdd5bde90df3f"),
    "taunt": ("model_7996.pt", 1190, "d9a808ee21fe300bff9e5019d2fdaa42fa72d86c86c95dde1098904a1d7fb60a"),
}
BODIES = ("BASE", "HIP_ROLL_L", "KNEE_PITCH_L", "ANKLE_ROLL_L", "HIP_ROLL_R", "KNEE_PITCH_R",
          "ANKLE_ROLL_R", "WAIST_YAW", "SHOULDER_ROLL_L", "ELBOW_YAW_L", "WRIST_END_L",
          "SHOULDER_ROLL_R", "ELBOW_YAW_R", "WRIST_END_R", "HEAD_YAW")


def load_npz(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong evidence hash: {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def quat(q):
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def heading(rotation):
    x = rotation.as_matrix()[:, :, 0]
    return np.unwrap(np.arctan2(x[:, 1], x[:, 0]))


def positions(urdf, base, rotation, joints, names):
    """T800 SDK kinematics only. Fixed-foot displacements cannot establish contact."""
    pos, rot = {"LINK_BASE": base}, {"LINK_BASE": rotation}
    for joint in urdf.findall("joint"):
        parent, child = (joint.find(k).get("link") for k in ("parent", "child"))
        origin = joint.find("origin")
        offset = np.fromstring(origin.get("xyz"), sep=" ")
        pos[child] = pos[parent] + rot[parent].apply(offset)
        rot[child] = rot[parent] * Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            angle = joints[:, names.index(joint.get("name"))]
            rot[child] = rot[child] * Rotation.from_rotvec(angle[:, None] * (axis / np.linalg.norm(axis)))
    return pos


def body_errors(urdf, state, motion):
    """Mirror the original 15-body error with reference XY/yaw aligned to the robot."""
    p = state["root_pos"].astype(float)
    q = quat(state["root_quat"])
    p0 = motion["body_pos_w"][:, 0].astype(float)
    q0 = quat(motion["body_quat_w"][:, 0])
    names = state["joint_names"].tolist()
    robot = positions(urdf, p, q, state["joint_pos"].astype(float), names)
    reference = positions(urdf, p0, q0, motion["joint_pos"].astype(float), names)
    # Motion archives have no body labels. Require a unique trajectory match for each link.
    columns, residuals = {}, []
    for name in BODIES:
        distance = np.linalg.norm(motion["body_pos_w"] - reference["LINK_" + name][:, None, :], axis=-1)
        matches = np.flatnonzero(distance.max(axis=0) < 3e-6)
        if len(matches) != 1:
            raise ValueError(f"Expected one reference trajectory for {name}")
        columns[name] = int(matches[0])
        residuals.append(distance[:, matches[0]].max())
    if len(set(columns.values())) != len(columns) or columns["BASE"] != 0:
        raise ValueError("Ambiguous body mapping")
    # One yaw per frame, with an explicit axis even on SciPy versions that
    # support a batch of rotations with more than one leading dimension.
    align = Rotation.from_euler("z", heading(q * q0.inv())[:, None])
    origin = np.column_stack((p[:, :2], p0[:, 2]))
    errors, heights = {}, {}
    for name, col in columns.items():
        target = origin + align.apply(motion["body_pos_w"][:, col] - p0)
        actual = robot["LINK_" + name]
        errors[name] = np.linalg.norm(target - actual, axis=1)
        heights[name] = (target[:, 2], actual[:, 2])
    recomputed = np.mean(list(errors.values()), axis=0)
    np.testing.assert_allclose(recomputed, state["error_body_pos"], atol=3e-6, rtol=0)
    print(f"Max reference FK residual {max(residuals):.3g} m, "
          f"max difference vs saved body error {np.max(np.abs(state['error_body_pos'] - recomputed)):.3g} m")
    return errors, heights


def audit(name, state_path, restored, evidence, urdf):
    model, n, digest = EXPORTS[name]
    selected = json.loads((evidence / "selected_models.json").read_bytes())[name]
    acceptance = json.loads((evidence / f"{name}_acceptance.json").read_bytes())
    state = load_npz(state_path, digest)
    motion = load_npz(restored / selected["motion"], selected["motion_sha256"])
    if not (state["checkpoint"].item() == model == acceptance["checkpoint"] == Path(selected["checkpoint"]).name
            and state["motion_file"].item() == acceptance["motion"] == Path(selected["motion"]).name
            and state["seed"].item() == acceptance["seed"] == 42 and motion["fps"].item() == 50
            and acceptance["control_dt"] == .02 and acceptance["start_frame"] == 0
            and n == acceptance["continuous_frames_before_first_termination"] == acceptance["requested_frames"]
            and acceptance["first_termination"] is None and not acceptance["failure_resets_disabled"]
            and not state["failure_resets_disabled"].size and not state["done"].any()
            and np.array_equal(state["motion_frame"], np.arange(n))
            and np.array_equal(state["joint_names"], motion["joint_names"])):
        raise ValueError(f"Wrong model, motion or coverage for {name}")
    for key in ("error_anchor_pos", "error_anchor_rot", "error_body_pos", "error_joint_pos"):
        np.testing.assert_allclose([state[key].mean(), state[key].max()],
                                   [acceptance["error_mean"][key], acceptance["error_max"][key]], atol=1e-8, rtol=0)

    delta = state["root_pos"].astype(float) - motion["body_pos_w"][:, 0]
    q, q0 = quat(state["root_quat"]), quat(motion["body_quat_w"][:, 0])
    xyz, xy = np.linalg.norm(delta, axis=1), np.linalg.norm(delta[:, :2], axis=1)
    yaw, ref = np.degrees(heading(q)), np.degrees(heading(q0))
    yaw_error = np.abs((yaw - ref + 180) % 360 - 180)
    joint_error = np.linalg.norm(state["joint_pos"].astype(float) - motion["joint_pos"], axis=1)
    for key, values in (("error_anchor_pos", xyz), ("error_anchor_rot", (q * q0.inv()).magnitude()),
                        ("error_joint_pos", joint_error)):
        np.testing.assert_allclose(values, state[key], atol=1e-6, rtol=0)
    print(model, n, "frames")
    errors, heights = body_errors(urdf, state, motion)
    body = state["error_body_pos"]
    # A 1 s displacement uses endpoints 50 intervals apart, with 51 samples including both.
    turn = int(np.abs(ref[50:] - ref[:-50]).argmax())
    worst = int(np.convolve(xy, np.ones(50), mode="valid").argmax())
    windows = [("all", 0, n-1), ("largest_reference_turn_1s", turn, turn+50),
               ("following_1s", turn+50, turn+100), ("worst_xy_50_frames", worst, worst+49)]
    rows = []
    for label, a, b in windows:
        s = slice(a, b+1)
        row = dict(action=name, checkpoint=model, window=label, first_frame=a, last_frame=b,
                   reference_turn_deg=ref[b]-ref[a], policy_turn_deg=yaw[b]-yaw[a],
                   xy_start_m=xy[a], xy_end_m=xy[b], xy_mean_m=xy[s].mean(),
                   yaw_error_end_deg=yaw_error[b], body_mean_m=body[s].mean())
        for field, values, unit in (("xy", xy, "m"), ("base_3d", xyz, "m"), ("base_abs_z", np.abs(delta[:, 2]), "m"),
                                    ("yaw_error", yaw_error, "deg"), ("body", body, "m")):
            row[f"{field}_max_{unit}"] = values[s].max()
            row[f"{field}_peak_frame"] = a + values[s].argmax()
        rows.append(row)
    endpoints = []
    for link in ("ANKLE_ROLL_L", "ANKLE_ROLL_R", "WRIST_END_L", "WRIST_END_R"):
        target, actual = heights[link]
        peak = int(target.argmax())
        lo, hi = max(0, peak-25), min(n, peak+26)
        near = lo + actual[lo:hi].argmax()
        worst_z = int(np.abs(target-actual).argmax())
        err = errors[link]
        endpoints.append(dict(action=name, checkpoint=model, link="LINK_" + link,
                              ref_peak_frame=peak, ref_peak_z_m=target[peak], actual_at_ref_peak_m=actual[peak],
                              nearby_peak_frame=near, nearby_peak_z_m=actual[near],
                              actual_peak_frame=actual.argmax(), actual_peak_z_m=actual.max(),
                              max_abs_z_error_frame=worst_z, max_abs_z_error_m=abs(target[worst_z]-actual[worst_z]),
                              ref_z_at_error_m=target[worst_z], actual_z_at_error_m=actual[worst_z],
                              aligned_3d_mean_m=err.mean(), aligned_3d_max_m=err.max(), aligned_3d_peak_frame=err.argmax()))
    return rows, endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored", type=Path, required=True, help="Unpacked robotics-artifacts root")
    parser.add_argument("--evidence", type=Path, default=Path("evidence"), help="Portfolio evidence directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh directory for two aggregate CSVs")
    args = parser.parse_args()
    sdk = args.restored / "source/engineai_robotics_native_sdk/assets/resource/robot/t800/urdf/serial_t800.urdf"
    if hashlib.sha256(sdk.read_bytes()).hexdigest() != "58044bae66d3a5f2993f555548300926765832f5fcb6f2c3bfd80330c51a235c":
        raise ValueError("Unexpected T800 SDK geometry")
    urdf = ET.parse(sdk)
    sources = {"celebration": args.restored / "evaluation/tracking/celebration_19999_retained_terms_seed42_v2.npz",
               "taunt": args.evidence / "taunt_policy_states.npz"}
    tables = [audit(name, path, args.restored, args.evidence, urdf) for name, path in sources.items()]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, groups in zip(("tracking_windows.csv", "tracking_endpoints.csv"), zip(*tables)):
        with (args.output_dir / filename).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(groups[0][0]), lineterminator="\n")
            writer.writeheader()
            for group in groups:
                for row in group:
                    writer.writerow({k: f"{v:.7f}" if isinstance(v, (np.floating, float)) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
