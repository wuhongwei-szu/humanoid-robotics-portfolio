"""Run the selected T800 policy on fixed schedules. Each rollout has a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from eval_t800_steering import COMMANDS

POLICY = "83339b27e66a6081f6029d23d63e4d9481a25ca9e80929a962a7a15a19285f19"
PRIOR = "7ca68544fc274d70801309e89ad55c3e98d8cdc6908102710d08653eab18aa40"
SEEDS = (1001, 1002, 1003, 1004, 1005)
SEGMENTS = {
    "ccw": COMMANDS,
    "cw": COMMANDS[:2] + COMMANDS[2:][::-1],
}


def schedules():
    """Seed 42 is the historical control. Do not pool it with the new trials."""
    for seed in (42, *SEEDS):
        yield seed, "straight", 50
        # Balance the execution order of the two ramps across replicates.
        ramps = (50,) if seed == 42 else ((50, 75) if seed % 2 else (75, 50))
        for ramp in ramps:
            for direction in SEGMENTS:
                yield seed, direction, ramp


def label(seed, direction, ramp):
    return f"{direction}-r{ramp}-s{seed}"


def options(seed, direction, ramp):
    straight = direction == "straight"
    schedule = (["--fixed-forward-speed", "0.75"] if straight else
                ["--segments", *[item[0] for item in SEGMENTS[direction]]])
    return [
        "--task-id", "Smp-Steering-Natural-T800", "--prior-ee-contract", "walk12",
        "--seed", str(seed), "--transition-steps", str(ramp),
        "--steps-per-command", "500" if straight else "200", "--no-video", *schedule,
    ]


def start_plan(check=False):
    """Compare a fixed start with a 4 s lead-in and 1 s ramp, then hold for 10 s.

    Seed 1004 motivated this check. Its original 500 steps and the paired 750-step
    trials are kept out of the new evaluation on twenty untouched seeds.
    """
    plan = {}
    for seed in ((1004,) if check else range(2001, 2021)):
        common = ["--task-id", "Smp-Steering-Natural-T800", "--prior-ee-contract", "walk12",
                  "--seed", str(seed), "--transition-steps", "50", "--no-video", "--diagnostics"]
        if check:
            plan[f"reference-s{seed}"] = [*common, "--steps-per-command", "500", "--fixed-forward-speed", "0.75"]
        for mode in (("direct", "ramp") if check or seed % 2 else ("ramp", "direct")):
            # Same 15 x 50-step blocks and resampling horizon in both groups.
            first = "forward_0.5" if mode == "ramp" else "forward_0.75"
            plan[f"{mode}-s{seed}"] = [*common, "--steps-per-command", "50", "--segments",
                                       *([first] * 4), *(["forward_0.75"] * 11)]
    return plan


def square_plan(check=False, *, preview=False):
    """Two directions and two steering methods from each matched initial state."""
    from waypoints import PREVIEW_ROUTES, ROUTES

    if preview:
        routes = PREVIEW_ROUTES
        seeds = (3001, 3004) if check else range(4001, 4021)
    else:
        routes = ROUTES
        seeds = (42, 1002) if check else range(3001, 3011)
    plan = {}
    for i, seed in enumerate(seeds):
        # Vary the execution order, never the set of four conditions.
        offset = i % len(routes)
        for route in routes[offset:] + routes[:offset]:
            plan[f"{route}-s{seed}"] = [
                "--task-id", "Smp-Steering-Natural-T800", "--prior-ee-contract", "walk12",
                "--seed", str(seed), "--square", route, "--no-video",
            ]
    return plan


def turn_repeat_plan():
    """A diagnostic rerun of three prior cases. Never add these to the primary panel."""
    original = square_plan(preview=True)
    cases = ("cw-s4013", "ccw-s4005", "ccw-s4015")
    plan = {}
    for repeat in range(3):
        ordered = cases[repeat:] + cases[:repeat]
        for case in ordered:
            methods = ("feedback", "preview")
            if (repeat + cases.index(case)) % 2:
                methods = methods[::-1]
            for method in methods:
                key = method + "-" + case
                plan[f"r{repeat+1}-{key}"] = original[key].copy()
    return plan


def check_source(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected file for the 36991 / walk12 evaluation: {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--panel", choices=("turns", "start-check", "starts", "square-check", "squares",
                                        "preview-check", "previews", "turn-repeats"),
                        default="turns", help="Run a predeclared schedule. Check seeds are never evaluation seeds.")
    parser.add_argument("--list", action="store_true", help="Show the schedule without a simulator")
    args = parser.parse_args()
    if args.panel == "turn-repeats":
        plan = turn_repeat_plan()
    elif args.panel.startswith(("square", "preview")):
        plan = square_plan(check=args.panel.endswith("-check"), preview=args.panel.startswith("preview"))
    elif args.panel.startswith("start"):
        plan = start_plan(check=args.panel == "start-check")
    else:
        plan = {label(*run): options(*run) for run in schedules()}
    if args.list:
        print(json.dumps(plan, indent=2))
        return
    if not args.checkpoint or not args.output_dir or not os.environ.get("SMP_T800_PRIOR"):
        parser.error("Supply --checkpoint, --output-dir and SMP_T800_PRIOR")
    check_source(args.checkpoint, POLICY)
    check_source(Path(os.environ["SMP_T800_PRIOR"]), PRIOR)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    evaluator = Path(__file__).with_name("eval_t800_steering.py")
    for index, (name, flags) in enumerate(plan.items(), 1):
        target = args.output_dir / name
        print(f"{index}/{len(plan)} {name}", flush=True)
        command = [
            sys.executable, "-B", str(evaluator), "--checkpoint", str(args.checkpoint),
            "--output-dir", str(target), *flags,
        ]
        with (args.output_dir / (name + ".log")).open("xb") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        report = json.loads((target / "metrics.json").read_bytes())
        print(report["continuous_steps_before_first_termination"], "of", report["requested_steps"],
              "continuous steps", report.get("square", {}).get("visits", ""),
              (report["first_termination"] or {}).get("terms", []), flush=True)


if __name__ == "__main__":
    main()
