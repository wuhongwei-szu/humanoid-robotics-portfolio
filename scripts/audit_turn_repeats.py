"""Check T800 repeatability and differences before the first preview action."""
import argparse
import csv
from pathlib import Path

import numpy as np

from audit_routes import audit, recorded_xy, targets_in_order
from run_steering_panel import square_plan, turn_repeat_plan


def compare_prefix(feedback, preview, visits, direction):
    """XY includes the common origin. Action i reads pose i-1, then creates pose i."""
    first = next((step for step, (goal, aim) in enumerate(
        targets_in_order(preview, visits, "preview", direction), 1) if goal != aim), None)
    stop = min(len(feedback), len(preview), first if first is not None else len(preview))
    delta = np.linalg.norm(preview[1:stop] - feedback[1:stop], axis=1)
    return dict(first_preview_step=first, compared_steps=len(delta),
                peak_gap_m=float(delta.max()) if len(delta) else None,
                peak_gap_step=int(delta.argmax()) + 1 if len(delta) else None)


def compare_repetition(first, second):
    """Same controller at equal action indices. Inputs exclude the pre-action state."""
    n = min(len(first), len(second))
    delta = np.linalg.norm(first[:n] - second[:n], axis=1)
    over = np.flatnonzero(delta > .01)
    return dict(repeat_steps=n, repeat_first_over_cm=int(over[0])+1 if len(over) else None,
                repeat_peak_m=float(delta.max()) if n else None)


def verify_reference(reference, repeats):
    states = {(r["seed"], r["direction"]): r["initial_sha256"] for r in reference}
    for row in repeats:
        key = row["seed"], row["direction"]
        if states.get(key) != row["initial_sha256"]:
            raise ValueError(f"Repeat has no matching reference state for {key}")


def pairs(root, *, reference_root=None):
    """The primary sample and the selected repeats must never share a denominator."""
    repeat = reference_root is not None
    plan = turn_repeat_plan() if repeat else square_plan(preview=True)
    rows, runs = audit(root, expected_plan=plan)
    groups = {}
    for name, row, run in zip(plan, rows, runs, strict=True):
        group = name.split("-", 1)[0] if repeat else "original"
        key = group, row["seed"], row["direction"]
        xy = np.vstack(([0., 0.], recorded_xy(root / name)))
        groups.setdefault(key, {})[row["mode"]] = row, run["visits"], xy

    output = []
    metrics = ("status", "valid_s", "visit_steps", "closest_next_m", "stop_terms")
    for (group, seed, direction), pair in sorted(groups.items()):
        row = dict(run=group, seed=seed, direction=direction)
        for mode in ("feedback", "preview"):
            record = pair[mode][0]
            row.update({mode + "_" + field: record[field] for field in metrics})
            if repeat:
                reference = recorded_xy(reference_root / f"{mode}-{direction}-s{seed}")
                changes = compare_repetition(reference, pair[mode][2][1:])
                row.update({mode + "_" + field: value for field, value in changes.items()})
        row.update(compare_prefix(pair["feedback"][2], pair["preview"][2], pair["preview"][1], direction))
        row["initial_sha256"] = pair["feedback"][0]["initial_sha256"]
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raw turn-repeats panel")
    parser.add_argument("--reference", type=Path, required=True, help="Original 80-run previews panel")
    parser.add_argument("--output-dir", type=Path, required=True, help="Must be a new directory")
    args = parser.parse_args()
    original = pairs(args.reference)
    repeated = pairs(args.source, reference_root=args.reference)
    verify_reference(original, repeated)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("original.csv", original), ("repeated.csv", repeated)):
        with (args.output_dir / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(filename, len(rows), "paired routes")


if __name__ == "__main__":
    main()
