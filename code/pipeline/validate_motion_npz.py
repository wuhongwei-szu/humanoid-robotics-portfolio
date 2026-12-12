#!/usr/bin/env python3
"""Check alignment, finite values and step sizes in a BeyondMimic reference motion."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from npz_checks import array, check_file


def _step(values):
    # np.diff on a small integer dtype can wrap and hide a large jump.
    if values.dtype.kind in "iu":
        values = values.astype(np.float64)
    return np.diff(values, axis=0)


def validate(data, *, max_joint_step_rad=0.5, max_root_step_m=0.2):
    limits = (max_joint_step_rad, max_root_step_m)
    if not np.isfinite(limits).all() or min(limits) < 0:
        raise ValueError("step limits must be finite and nonnegative")

    joints = array(data, "joint_pos", (None, None))
    if len(joints) < 2:
        raise ValueError("step checks require at least two frames")
    positions = array(data, "body_pos_w", (len(joints), None, 3))
    quats = array(data, "body_quat_w", (*positions.shape[:2], 4))
    if not np.any(quats, axis=-1).all():
        raise ValueError("body_quat_w contains a zero quaternion")

    shapes = {
        "joint_vel": joints.shape,
        "body_lin_vel_w": positions.shape,
        "body_ang_vel_w": positions.shape,
    }
    for key in data.files:
        if key in ("joint_pos", "body_pos_w", "body_quat_w"):
            continue
        if key in shapes:
            array(data, key, shapes[key])
            continue
        value = data[key]
        if not isinstance(value, np.ndarray):
            raise TypeError(f"{key} is not a NumPy array")
        if key == "fps":
            if (
                value.dtype.kind not in "iuf"
                or value.size != 1
                or not np.isfinite(value.item())
                or value.item() <= 0
            ):
                raise ValueError("fps must be a positive finite number")
        elif value.dtype.kind not in "US" and (
            value.dtype.kind not in "biuf" or not np.isfinite(value).all()
        ):
            raise ValueError(f"invalid numeric values in {key}")

    joint_step = float(np.abs(_step(joints)).max())
    body_step = float(np.linalg.norm(_step(positions), axis=-1).max())
    return {
        "keys": list(data.files),
        "joint_pos_shape": list(joints.shape),
        "body_pos_w_shape": list(positions.shape),
        "body_quat_w_shape": list(quats.shape),
        "max_joint_step_rad": joint_step,
        "max_body_step_m": body_step,
        "finite": True,
        "pass": joint_step <= max_joint_step_rad and body_step <= max_root_step_m,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--max-joint-step-rad", type=float, default=0.5)
    parser.add_argument(
        "--max-root-step-m",
        type=float,
        default=0.2,
        help="legacy name for the maximum step of any body, in metres",
    )
    args = parser.parse_args(argv)
    return check_file(
        args.npz,
        partial(
            validate,
            max_joint_step_rad=args.max_joint_step_rad,
            max_root_step_m=args.max_root_step_m,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
