"""Recompute the public T800 playback metrics without a simulator or policy weights."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from eval_t800_steering import COMMANDS, interpolate_command, summarize_columns  # noqa: E402


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
RUNS = {"straight": "steering_fixed075", "ccw": "steering", "cw": "steering_clockwise"}


# Pin the three published protocols. A label swap must not silently exchange
# the two turn directions, even when the JSON and NPZ are swapped together.
PROTOCOLS = {
    "steering_fixed075": (500, (("forward_0.75", 0.0, 0.75),)),
    "steering": (200, COMMANDS),
    "steering_clockwise": (200, COMMANDS[:2] + COMMANDS[2:][::-1]),
}
VECTORS = {"velocity", "target_dir", "foot_height", "foot_speed_xy", "foot_contact"}
SCALARS = {"step", "segment", "done", "command_speed", "projected_speed", "velocity_error",
           "face_dot", "torso_roll_deg", "torso_pitch_deg"}


def close(actual, expected, label):
    a, b = np.asarray(actual), np.asarray(expected)
    if (a.shape != b.shape or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or not np.allclose(a, b, atol=1e-6, rtol=1e-7)):
        raise ValueError(f"Metric mismatch: {label}")


def check_layout(data, count):
    for key in SCALARS | VECTORS | {"foot_pos_xy"}:
        shape = (count, 2, 2) if key == "foot_pos_xy" else (count, 2) if key in VECTORS else (count,)
        if key not in data or data[key].shape != shape:
            raise ValueError(f"Missing or incorrectly shaped column: {key}")
        values = data[key]
        if key in {"foot_contact", "done"}:
            if values.dtype.kind != "b":
                raise ValueError(f"Expected Boolean masks: {key}")
        elif key == "segment":
            if values.dtype.kind != "U":
                raise ValueError("Expected string labels")
        elif values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"Expected finite numbers: {key}")
    if data["step"].dtype.kind not in "iu" or not np.array_equal(data["step"], np.arange(count)):
        raise ValueError("Non-contiguous step indices")


def verify_trial(stem, report, data, *, seed, ramp, protocol=None):
    """Check the exact continuous prefix. The evaluator omits the auto-reset frame."""
    block, commands = PROTOCOLS[stem] if protocol is None else protocol
    total = block * len(commands)
    count = report["continuous_steps_before_first_termination"]
    if (report["requested_steps"] != total or type(count) is not int or not 0 <= count <= total
            or report["step_dt"] != 0.02 or report["steps_per_command"] != block
            or len(report["segments"]) != (count + block - 1) // block or report["transition_steps"] != ramp
            or report["seed"] != seed or report["random_command_resampling_disabled"] is not True
            or report["command_observation_refreshed_before_policy"] is not True
            or report["command_observation_max_error"] != 0.0):
        raise ValueError(f"Unexpected replay protocol: {stem}")
    stop = report["first_termination"]
    if count == total:
        if stop is not None:
            raise ValueError("Termination after a complete rollout")
    elif (not isinstance(stop, dict) or type(stop.get("step")) is not int or stop["step"] != count
          or not isinstance(stop.get("terms"), list) or not all(isinstance(t, str) for t in stop["terms"])):
        raise ValueError("Invalid first termination or missing tail")
    if not count:
        # A termination on the first step yields np.asarray([]) even for vectors.
        if any(data[key].shape != (0,) for key in SCALARS | VECTORS | {"foot_pos_xy"}):
            raise ValueError("Expected empty rollout")
        return np.empty(0)
    check_layout(data, count)
    if data["done"].any():
        raise ValueError(f"{stem} contains a termination")
    speed = np.sum(data["velocity"] * data["target_dir"], axis=1)
    error = np.linalg.norm(data["velocity"] - data["command_speed"][:, None] * data["target_dir"], axis=1)
    close(speed, data["projected_speed"], "projected_speed")
    close(error, data["velocity_error"], "velocity_error")
    for i, (name, angle, target) in enumerate(commands[:len(report["segments"])]):
        start = commands[max(i - 1, 0)]
        span = slice(i * block, (i + 1) * block)
        segment = report["segments"][i]
        if segment["segment"] != name or not np.all(data["segment"][span] == name):
            raise ValueError(f"Unexpected segment order at {i} of {stem}")
        angles, speeds = zip(*(interpolate_command(start[1], start[2], angle, target, step, ramp)
                              for step in range(min(block, count - i * block))))
        directions = [[math.cos(a), math.sin(a)] for a in angles]
        close(data["command_speed"][span], speeds, f"{name}.command_speed")
        close(data["target_dir"][span], directions, f"{name}.target_dir")

        # Live metrics use float32 device projections. Recompute in float64
        # for comparison, then replay the exact recorded reductions as well.
        values = {key: data[key][span] for key in SCALARS | VECTORS | {"foot_pos_xy"}}
        for key, actual in summarize_columns(name, target, values).items():
            if key == "segment":
                continue
            if key == "foot_contact_slip_mean_mps" and None in actual:
                if actual != segment[key]:
                    raise ValueError(f"Missing-contact mismatch in {name}")
            else:
                close(actual, segment[key], f"{name}.{key}")
    return speed


def verify(stem, report, data):
    if report["first_termination"] is not None:
        raise ValueError(f"{stem} contains a termination")
    return verify_trial(stem, report, data, seed=42, ramp=50)


def read_run(stem, *, foot_speeds=False):
    report = json.loads((EVIDENCE / f"{stem}_metrics.json").read_bytes())
    with np.load(EVIDENCE / f"{stem}_rollout.npz", allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    speed = verify(stem, report, data)
    contacts = data["foot_contact"]
    count = len(speed)
    support = np.count_nonzero(contacts[:, 0] != contacts[:, 1])
    print(f"{stem}: {count} steps, projected {speed.mean():.6f} m/s, single support {support}/{count}")
    result = {
        "hz": round(1 / report["step_dt"]),
        "command": data["command_speed"].round(4).tolist(),
        "measured": speed.round(4).tolist(),
        "left": contacts[:, 0].astype(int).tolist(),
        "right": contacts[:, 1].astype(int).tolist(),
    }
    if foot_speeds:
        result["horizontal"] = np.linalg.norm(data["velocity"], axis=1).round(4).tolist()
        # Positive is left relative to the command heading. Avoid the sign ambiguity
        # of deriving this from just the horizontal and projected speed magnitudes.
        dx, dy = data["target_dir"].T
        vx, vy = data["velocity"].T
        result["lateral"] = (dx * vy - dy * vx).round(4).tolist()
        for i, side in enumerate(("left", "right")):
            result[side + "_speed"] = [
                round(float(v), 4) if loaded else None
                for v, loaded in zip(data["foot_speed_xy"][:, i], contacts[:, i])
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Optional compact JSON for the public video player")
    parser.add_argument("--foot-speeds", action="store_true",
                        help="Include horizontal speed and foot-site speeds during contact")
    args = parser.parse_args()
    runs = {name: read_run(stem, foot_speeds=args.foot_speeds) for name, stem in RUNS.items()}
    if args.export:
        args.export.write_text(json.dumps(runs, separators=(",", ":"), allow_nan=False) + "\n",
                               encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
