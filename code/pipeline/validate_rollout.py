#!/usr/bin/env python3
"""Check continuous, fixed-start tracking in an exported G1 rollout."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from npz_checks import array, check_file


def first_true(values: np.ndarray) -> int | None:
    indices = np.flatnonzero(values)
    return int(indices[0]) if len(indices) else None


def _check_metadata(data, frames, first_stop):
    if (
        "training_events_enabled" in data.files
        and array(data, "training_events_enabled", (), flag=True).item()
    ):
        raise ValueError("training randomization was enabled during evaluation")
    requested = None
    if "requested_start_frame" in data.files:
        requested = array(data, "requested_start_frame", ()).item()
        if not isinstance(requested, int) or requested < 0:
            raise ValueError("requested_start_frame is not a fixed frame")
    for name, start in (("episode_step", 0), ("motion_step_before_action", requested)):
        if name not in data.files:
            continue
        steps = array(data, name, (frames,))
        if steps.dtype.kind not in "iu" or steps[0] < 0:
            raise ValueError(f"{name} requires nonnegative integers")
        if start is not None and steps[0] != start:
            raise ValueError(f"{name} must start at {start}")
        gap = first_true(steps[:first_stop] != int(steps[0]) + np.arange(first_stop))
        if gap is not None:
            raise ValueError(f"{name} is discontinuous at frame {gap}")


def validate(data, *, min_frames=200, max_anchor_z_m=0.30, max_anchor_ori_deg=30.0):
    limits = (min_frames, max_anchor_z_m, max_anchor_ori_deg)
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("thresholds must be positive and finite")

    done = array(data, "done", (None,), flag=True)
    frames = len(done)
    terms = {
        key.removeprefix("termination_"): first_true(array(data, key, (frames,), flag=True))
        for key in data.files
        if key.startswith("termination_")
    }
    if not terms or "" in terms:
        raise ValueError("at least one named termination_* trace is required")
    z = array(data, "anchor_error_z", (frames,))
    orientation = array(data, "anchor_error_ori", (frames,))
    if (z < 0).any() or (orientation < 0).any():
        raise ValueError("anchor errors must be nonnegative magnitudes")

    first_done = first_true(done)
    first_stop = min((i for i in (first_done, *terms.values()) if i is not None), default=frames)
    _check_metadata(data, frames, first_stop)

    max_z = float(z.max())
    max_ori = float(np.degrees(orientation.max()))
    gates = {
        "minimum_continuous_frames": first_stop >= min_frames,
        "anchor_z_limit": max_z < max_anchor_z_m,
        "anchor_orientation_limit": max_ori < max_anchor_ori_deg,
        "no_termination": first_stop == frames,
    }
    return {
        "frames": frames,
        "first_done_frame": first_done,
        "first_termination_frame": terms,
        "max_anchor_error_z_m": max_z,
        "max_anchor_error_ori_deg": max_ori,
        "gates": gates,
        "pass": all(gates.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--min-frames", type=int, default=200)
    parser.add_argument("--max-anchor-z-m", type=float, default=0.30)
    parser.add_argument("--max-anchor-ori-deg", type=float, default=30.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    return check_file(
        args.npz,
        partial(
            validate,
            min_frames=args.min_frames,
            max_anchor_z_m=args.max_anchor_z_m,
            max_anchor_ori_deg=args.max_anchor_ori_deg,
        ),
        args.out,
    )


if __name__ == "__main__":
    raise SystemExit(main())
