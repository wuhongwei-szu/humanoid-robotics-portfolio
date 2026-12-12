"""Recompute the public T800 playback metrics without a simulator or policy weights."""

import argparse
import json
from pathlib import Path

import numpy as np


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
RUNS = {"straight": "steering_fixed075", "ccw": "steering", "cw": "steering_clockwise"}


def read_run(stem):
    report = json.loads((EVIDENCE / f"{stem}_metrics.json").read_bytes())
    with np.load(EVIDENCE / f"{stem}_rollout.npz", allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}

    count = report["requested_steps"]
    np.testing.assert_array_equal(data["step"], np.arange(count))
    if report["first_termination"] is not None or data["done"].any():
        raise ValueError(f"{stem} contains a termination")
    if report["step_dt"] != 0.02 or data["foot_contact"].shape != (count, 2):
        raise ValueError(f"Unexpected time base or contact layout in {stem}")

    # Project measured XY velocity onto the current command, including turns.
    speed = np.sum(data["velocity"] * data["target_dir"], axis=1)
    contacts = data["foot_contact"]
    np.testing.assert_allclose(speed, data["projected_speed"], atol=1e-6)
    block = report["steps_per_command"]
    if block * len(report["segments"]) != count:
        raise ValueError(f"Incomplete segment coverage in {stem}")
    for i, segment in enumerate(report["segments"]):
        span = slice(i * block, (i + 1) * block)
        if not np.all(data["segment"][span] == segment["segment"]):
            raise ValueError(f"Unexpected command order at segment {i} of {stem}")
        np.testing.assert_allclose(speed[span].mean(), segment["mean_projected_speed"], atol=1e-6)
        slip = [data["foot_speed_xy"][span, foot][contacts[span, foot]].mean() for foot in (0, 1)]
        np.testing.assert_allclose(slip, segment["foot_contact_slip_mean_mps"], atol=1e-6)

    support = np.count_nonzero(contacts[:, 0] != contacts[:, 1])
    print(f"{stem}: {count} steps, projected {speed.mean():.6f} m/s, single support {support}/{count}")
    return {
        "hz": round(1 / report["step_dt"]),
        "command": data["command_speed"].round(4).tolist(),
        "measured": speed.round(4).tolist(),
        "left": contacts[:, 0].astype(int).tolist(),
        "right": contacts[:, 1].astype(int).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Optional compact JSON for the public video player")
    args = parser.parse_args()
    runs = {name: read_run(stem) for name, stem in RUNS.items()}
    if args.export:
        args.export.write_text(json.dumps(runs, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
