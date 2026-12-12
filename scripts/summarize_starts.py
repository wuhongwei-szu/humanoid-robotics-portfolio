"""Audit one T800 start panel or recompute paired contrasts from its compact public CSV."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re

import numpy as np

import check_replays as replay
import summarize_steering_panel as steering
from eval_t800_steering import select_commands
from prior_contract import WALK12_EE_BODY_NAMES
from run_steering_panel import start_plan


MEASURES = ("projected_mps", "bias_mps", "projected_mae_mps", "velocity_error_mps", "single_steps",
            "height_corr", "slip_l_mps", "slip_r_mps", "clearance_l_m", "clearance_r_m")
FIELDS = ("condition", "initial_sha256", "requested_steps", "continuous_steps", "first_stop_step",
          "stop_terms", "contact_status", "contact_points", "body_pairs", *MEASURES, "straight_gait_limits")
TERMS = {"self_collision", "base_too_low", "time_out"}


def plan_for(names):
    for check in (True, False):
        plan = start_plan(check=check)
        if names == list(plan):
            return plan
    raise ValueError("Expected all conditions once, in plan order (pilot or 20 new pairs)")


def initial_state(report):
    parts = []
    for key, width in (("qpos", 32), ("qvel", 31)):
        values = np.asarray(report["initial_state"][key])
        if values.shape != (width,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"Invalid initial {key}")
        parts.append(values)
    return np.concatenate(parts).astype("<f8")


def contact_pairs(stop):
    """Keep one pair per matched point. Never infer the body pair from the stop label."""
    diag = stop.get("contact_diagnostic") or {}
    contacts = diag.get("contacts", [])
    if (diag.get("status") != "matched" or diag.get("step") != stop["step"]
            or diag.get("terms") != stop["terms"] or diag.get("phase") != "record_pre_reset"
            or diag.get("overflow") != 0 or not contacts or type(diag.get("found")) not in (float, int)
            or diag["found"] != len(contacts)
            or len({c["index"] for c in contacts}) != len(contacts)):
        raise ValueError("Unverified pre-reset self-contact")
    pairs = []
    for c in contacts:
        names = c["body_names"]
        if (not 0 <= c["index"] < diag["nacon"] <= diag["capacity"] or len(names) != 2
                or any(not re.fullmatch(r"robot/LINK_[A-Z0-9_]+", name) for name in names)):
            raise ValueError("Invalid contact point")
        pairs.append("+".join(sorted(name.removeprefix("robot/") for name in names)))
    return "|".join(sorted(pairs))


def trial(folder, flags):
    name = folder.name
    if not all((folder / f).is_file() for f in steering.FILES):
        raise ValueError(f"Missing trial evidence for {name}")
    report = json.loads((folder / "metrics.json").read_bytes())
    if (PureWindowsPath(report["checkpoint"]).name != steering.MODEL or report["prior_ee_contract"] != "walk12"
            or tuple(report["prior_ee_body_names"]) != WALK12_EE_BODY_NAMES):
        raise ValueError(f"Wrong model or prior in {name}")
    seed = int(flags[flags.index("--seed")+1])
    block = int(flags[flags.index("--steps-per-command")+1])
    commands = (select_commands(flags[flags.index("--segments")+1:]) if "--segments" in flags else
                select_commands(None, float(flags[flags.index("--fixed-forward-speed")+1])))
    data = steering.read_npz(folder / "rollout_metrics.npz")
    v = replay.verify_trial(name, report, data, seed=seed, ramp=50, protocol=(block, commands))
    steering.check_states(steering.read_npz(folder / "policy_states.npz"), data, seed)
    state = initial_state(report)
    row = dict(condition=name, initial_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
               requested_steps=report["requested_steps"], continuous_steps=len(v))
    stop = report["first_termination"]
    if stop is not None:
        row.update(first_stop_step=stop["step"], stop_terms="|".join(stop["terms"]))
        if "self_collision" in stop["terms"]:
            pairs = contact_pairs(stop)
            row.update(contact_status="matched", contact_points=len(pairs.split("|")), body_pairs=pairs)
    elif len(v) == 750:
        # Recompute once over the contiguous 500 samples. Per-block quantiles do not compose.
        stats = steering.window(data, v, 250, 750, commands[-1], "full", straight=True)
        row.update({k: stats[k] for k in (*MEASURES, "straight_gait_limits")})
    return row, state


def audit(root):
    # object_pairs_hook preserves repeated JSON keys so they cannot overwrite a condition.
    items = json.loads((root / "plan.json").read_bytes(), object_pairs_hook=list)
    plan = plan_for([k for k, _ in items])
    if items != list(plan.items()) or {p.name for p in root.iterdir() if p.is_dir()} != plan.keys():
        raise ValueError("Schedule or trial directories differ from plan")
    starts, rows = {}, []
    for name, flags in items:
        row, state = trial(root / name, flags)
        seed = name.split("-s")[1]
        if not np.array_equal(starts.setdefault(seed, state), state):
            raise ValueError(f"Mismatched pre-command qpos/qvel for seed {seed}")
        rows.append({k: "" if row.get(k) is None else str(row[k]) for k in FIELDS})
    return rows


def validate(rows):
    """Recheck order, matching, outcomes and the gait cutoffs without the private trajectories."""
    plan_for([r["condition"] for r in rows])
    starts = {}
    for r in rows:
        mode, seed = r["condition"].split("-s")
        digest = r["initial_sha256"]
        if not re.fullmatch("[a-f0-9]{64}", digest) or starts.setdefault(seed, digest) != digest:
            raise ValueError(f"Unmatched initial state for {seed}")
        total, n = int(r["requested_steps"]), int(r["continuous_steps"])
        if total != (500 if mode == "reference" else 750) or not 0 <= n <= total:
            raise ValueError("Unexpected horizon")
        terms = r["stop_terms"].split("|") if r["stop_terms"] else []
        if (bool(terms) != (n < total) or not set(terms) <= TERMS or len(set(terms)) != len(terms)
                or r["first_stop_step"] != (str(n) if terms else "")):
            raise ValueError("Inconsistent first termination")
        pairs = r["body_pairs"].split("|") if r["body_pairs"] else []
        if (bool(pairs) != ("self_collision" in terms) or r["contact_status"] != ("matched" if pairs else "")
                or r["contact_points"] != (str(len(pairs)) if pairs else "")
                or any(not re.fullmatch(r"LINK_[A-Z0-9_]+\+LINK_[A-Z0-9_]+", pair) for pair in pairs)):
            raise ValueError("Inconsistent contact summary")
        if n != 750:
            if any(r[k] for k in (*MEASURES, "straight_gait_limits")):
                raise ValueError("Unexpected hold metrics for incomplete or reference trial")
            continue
        m = {k: float(r[k]) for k in MEASURES}
        if (not all(map(math.isfinite, m.values())) or not 0 <= int(r["single_steps"]) <= 500
                or any(v < 0 for k, v in m.items() if k not in ("projected_mps", "bias_mps", "height_corr"))
                or not -1 <= m["height_corr"] <= 1
                or not math.isclose(m["projected_mps"]-.75, m["bias_mps"], abs_tol=1e-12)):
            raise ValueError("Invalid 500-step metrics")
        gait = steering.gait_limits(m["single_steps"], 500, m["height_corr"],
                                      (m["slip_l_mps"], m["slip_r_mps"]),
                                      (m["clearance_l_m"], m["clearance_r_m"]))
        if r["straight_gait_limits"] != str(gait):
            raise ValueError("Inconsistent gait outcome")


def contrast(rows):
    validate(rows)
    by_name = {r["condition"]: r for r in rows}
    pairs = [(a, by_name[name.replace("direct-", "ramp-")])
             for name, a in by_name.items() if name.startswith("direct-")]
    def complete(r):
        return int(r["continuous_steps"]) == 750

    def gait(r):
        return complete(r) and r["straight_gait_limits"] == "True"

    def cells(test):
        flags = [(test(a), test(b)) for a, b in pairs]
        return [flags.count(k) for k in ((True, True), (True, False), (False, True), (False, False))]
    common = [(a, b) for a, b in pairs if complete(a) and complete(b)]
    means = {}
    if common:
        for field in MEASURES:
            values = np.array([[float(a[field]), float(b[field])] for a, b in common])
            means[field] = (*values.mean(axis=0), (values[:, 1]-values[:, 0]).mean())
    return cells(complete), cells(gait), [a["condition"].split("-s")[1] for a, _ in common], means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Raw panel directory, or one --from-csv file")
    parser.add_argument("--csv", type=Path, help="Write a new compact CSV after raw verification")
    parser.add_argument("--from-csv", action="store_true", help="Recompute contrasts only")
    args = parser.parse_args()
    if args.from_csv:
        if args.csv:
            parser.error("Use --csv only with raw evidence")
        with args.source.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if reader.fieldnames != list(FIELDS) or any(None in r or None in r.values() for r in rows):
                raise ValueError("Malformed CSV")
    else:
        rows = audit(args.source)
    finished, gait, common, means = contrast(rows)
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("Diagnostic seed 1004 only" if len(rows) == 3 else "Evaluation seeds 2001-2020")
    for r in rows:
        if r["stop_terms"] or r["condition"].startswith("reference-"):
            print(r["condition"], f"{r['continuous_steps']}/{r['requested_steps']}", r["stop_terms"], r["body_pairs"])
        elif len(rows) == 3:
            print(r["condition"], "750/750, final 500 steps", f"{float(r['projected_mps']):.6f} m/s,",
                  f"single support {r['single_steps']}/500, gait limits={r['straight_gait_limits']}")
    for name, (both, direct, ramp, neither) in (("complete", finished), ("complete + gait", gait)):
        n = both + direct + ramp + neither
        print(f"{name}: direct {both+direct}/{n}, ramp {both+ramp}/{n}. "
              f"Both {both}, direct only {direct}, ramp only {ramp}, neither {neither}")
    if not common:
        print("No pair has two complete 500-step tails")
        return
    print(f"Steps [250,750), both complete n={len(common)}: {','.join(common)}")
    for k, (a, b, diff) in means.items():
        print(f"{k}: direct {a:.6f}, ramp {b:.6f}, ramp-direct {diff:+.6f}")


if __name__ == "__main__":
    main()
