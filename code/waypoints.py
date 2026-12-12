"""World-XY waypoint experiment for the existing 50 Hz walking policy.

Only the steering command changes. No future states, policy resets or contacts
are used to choose a direction. The simulated root position supplies localization.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

HZ = 50
LIMIT = 1000
SPEED = 0.75
SIDE = 3.0
RADIUS = 0.40
RAMP = 50
LEG = round(HZ * SIDE / SPEED)
MAX_STEP = math.pi / (2 * RAMP)
DIRECTIONS = ("ccw", "cw")
MODES = ("timed", "feedback")
ROUTES = tuple(f"{mode}-{direction}" for mode in MODES for direction in DIRECTIONS)
PREVIEW_MODES = ("feedback", "preview")
PREVIEW_ROUTES = tuple(f"{mode}-{direction}" for mode in PREVIEW_MODES for direction in DIRECTIONS)
LOOKAHEAD = 0.65  # metres from the next goal, selected with the ideal velocity fixture
MAX_CROSS_TRACK = 0.30


def corners(direction):
    if direction not in DIRECTIONS:
        raise ValueError("Choose ccw or cw")
    y = SIDE if direction == "ccw" else -SIDE
    return ((SIDE, 0.0), (SIDE, y), (0.0, y), (0.0, 0.0))


def timed_heading(step: int, direction: str) -> float:
    # Center a one-second turn at each nominal corner. Use the middle of
    # the next 20 ms interval to avoid a half-tick bias in the planned arc.
    if direction not in DIRECTIONS or not 0 <= step < LIMIT:
        raise ValueError("Unknown direction or invalid schedule index")
    turns = sum(max(0.0, min(1.0, (step + .5 - i * LEG) / RAMP + .5)) for i in (1, 2, 3))
    return (1 if direction == "ccw" else -1) * math.pi / 2 * turns


def aim_index(mode, targets, index, xy):
    """Steer toward a future leg without changing how actual visits are scored."""
    if mode != "preview" or index >= len(targets) - 1:
        return index
    goal = targets[index]
    previous = targets[index - 1]  # The fourth point is the starting position.
    along, across = (0, 1) if goal[0] != previous[0] else (1, 0)
    ahead = (goal[along] - xy[along]) * (goal[along] - previous[along]) > 0
    if (ahead and abs(goal[across] - xy[across]) <= MAX_CROSS_TRACK
            and math.dist(xy, goal) <= LOOKAHEAD):
        return index + 1
    return index


@dataclass
class Square:
    route: str
    origin: tuple[float, float]
    visits: list[int] = field(default_factory=list, init=False)
    step: int = field(default=0, init=False)
    heading: float = field(default=0.0, init=False)
    xy: tuple[float, float] = field(default=(0.0, 0.0), init=False)

    def __post_init__(self):
        if self.route not in ROUTES + PREVIEW_ROUTES or len(self.origin) != 2 or not all(map(math.isfinite, self.origin)):
            raise ValueError("Invalid route or initial XY")
        self.mode, self.direction = self.route.split("-")
        self.targets = corners(self.direction)

    def command(self) -> float:
        """Heading before the next action, using only the current state."""
        if self.step >= LIMIT or len(self.visits) == 4:
            raise ValueError("This route has ended")
        if self.mode == "timed":
            return timed_heading(self.step, self.direction)
        goal = self.targets[aim_index(self.mode, self.targets, len(self.visits), self.xy)]
        angle = math.atan2(goal[1] - self.xy[1], goal[0] - self.xy[0])
        delta = math.remainder(angle - self.heading, math.tau)
        return self.heading + min(MAX_STEP, max(-MAX_STEP, delta))

    def observe(self, position, heading: float) -> bool:
        """Score one non-terminal physical step. The start does not count as a visit."""
        if self.step >= LIMIT or len(self.visits) == 4:
            raise ValueError("Unexpected state after route end")
        if len(position) != 2 or not all(map(math.isfinite, (*position, heading))):
            raise ValueError("Expected finite position and heading")
        self.xy = (float(position[0]) - self.origin[0], float(position[1]) - self.origin[1])
        self.step += 1
        self.heading = heading
        if math.dist(self.xy, self.targets[len(self.visits)]) <= RADIUS:
            self.visits.append(self.step)
        return len(self.visits) == 4

    def report(self, terminated: bool):
        finished = len(self.visits) == 4
        if (finished and terminated) or (not finished and not terminated and self.step != LIMIT):
            raise ValueError("Inconsistent square outcome")
        return dict(mode=self.mode, direction=self.direction, side_m=SIDE, radius_m=RADIUS,
                    hz=HZ, limit=LIMIT, nominal_speed_mps=SPEED, nominal_leg_steps=LEG,
                    quarter_turn_steps=RAMP, origin_xy_m=list(self.origin), visits=list(self.visits),
                    localization="sim_root_xy", steps=self.step,
                    status="finished" if finished else ("terminated" if terminated else "timeout"))
