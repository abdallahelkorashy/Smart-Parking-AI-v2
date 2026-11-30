"""Generates the scenario files in scenarios/ (deterministic, seeded)."""
from __future__ import annotations

import random
import sys
from typing import List

from .dwell import DwellModel
from .garage import MultiGrid


def floor_map(w: int = 24, rows: int = 10, entrance: bool = True, ramp_cols=()) -> List[str]:
    """Lane rows at 1,4,7,.. ; space bands between; connectors at col 1, mid, w-2."""
    g = [["#"] * w for _ in range(rows)]
    lane_rows = list(range(1, rows - 1, 3))
    for r in range(1, rows - 1):
        for c in range(1, w - 1):
            g[r][c] = "." if r in lane_rows else "P"
    for r in range(1, rows - 1):
        for c in (1, w // 2, w - 2):
            g[r][c] = "."
    if entrance:
        g[1][1] = "E"
    return g


def to_lines(g) -> List[str]:
    return ["".join(r) for r in g]


def write(path: str, floors, spawns, pre, events, doors=None, dwell=(14, 70), seed=0, header=""):
    out = []
    if header:
        out += [f"# {header}"] if False else []
    for i, f in enumerate(floors):
        out.append(f"floor {i}")
        out += f
        out.append("")
    if dwell:
        out.append(f"dwell {dwell[0]} {dwell[1]}")
    out.append(f"seed {seed}")
    for k, (f, r, c) in (doors or {}).items():
        out.append(f"door {k} {f} {r} {c}")
    for t, d in spawns:
        out.append(f"spawn {t} {d}")
    for spot, leave, at in pre:
        out.append(f"pre {spot[0]} {spot[1]} {spot[2]} {leave} {at}")
    for t, k, p in events:
        out.append(f"event {t} {k} {p[0]} {p[1]} {p[2]}")
    open(path, "w").write("\n".join(out) + "\n")


def fill(floors, ratio_fn, seed, dwell=(14, 70), min_remaining=0):
    """Pre-park spaces; ratio_fn(spot, rel_cost) gives the fill probability.
    Remaining time is drawn from the dwell model (conditioned on a random age)."""
    from .garage import space_costs
    rng = random.Random(seed)
    grid = MultiGrid(floors)
    model = DwellModel(grid, *dwell)
    pre = []
    for s in grid.spaces():
        if rng.random() > ratio_fn(s, model.costs[s] / model.maxc):
            continue
        total = model.sample(s, rng)
        age = rng.randint(0, total - 1)
        rem = total - age
        if rem < min_remaining:
            rem = min_remaining + rng.randint(0, 120)   # spread, so departures do not all land on one tick
        pre.append((s, rem, -age))
    return pre


def garage_02(path="scenarios/garage_02_busy.txt"):
    f = [to_lines(floor_map(32, 13))]
    spawns = [(t, -1) for t in range(0, 80, 4)]
    pre = fill(f, lambda s, x: 1.0 if x < 0.5 else 0.7, 7, dwell=(300, 400), min_remaining=150)
    events = [(8, "block", (0, 4, 8)), (30, "unblock", (0, 4, 8)),
              (14, "take", (0, 2, 4)), (22, "take", (0, 5, 12)), (40, "block", (0, 7, 22)), (55, "unblock", (0, 7, 22))]
    write(path, f, spawns, pre, events, dwell=(300, 400), seed=3)


def garage_03(path="scenarios/garage_03_multifloor.txt"):
    floors = [floor_map(20, 10, entrance=(fl == 0)) for fl in range(3)]
    # ramp 0<->1 at (8,18), ramp 1<->2 at (1,18)
    floors[0][8][18] = "R"; floors[1][8][18] = "R"
    floors[1][1][18] = "R"; floors[2][1][18] = "R"
    f = [to_lines(g) for g in floors]
    spawns = [(t, -1) for t in range(0, 96, 4)]
    pre = fill(f, lambda s, x: {0: 1.0, 1: 0.9, 2: 0.5}[s[0]], 11, dwell=(250, 350), min_remaining=150)
    events = [(10, "block", (0, 4, 6)), (30, "unblock", (0, 4, 6)), (18, "take", (1, 2, 4)),
              (45, "block", (1, 5, 12)), (60, "unblock", (1, 5, 12))]
    write(path, f, spawns, pre, events, dwell=(250, 350), seed=4)


def random_busy(seed: int, cars: int = 14, w: int = 48, rows: int = 13, fill_ratio: float = 0.85):
    """A crowded garage where spots near the entrance are short-stay: used to measure the
    prediction layer over many different random garages and arrival streams."""
    from .engine import Scenario
    f = [to_lines(floor_map(w, rows))]
    rng = random.Random(1000 + seed)
    pre = fill(f, lambda s, x: 1.0 if x < 0.55 else fill_ratio, 5000 + seed, dwell=(14, 70))
    spawns = [(2 * i + rng.randint(0, 1), -1) for i in range(cars)]
    return Scenario(f, spawns=sorted(spawns), pre=pre, events=[], dwell=(14, 70), seed=seed, name=f"rand{seed}")


def random_static(seed: int):
    """Random single-floor garage with a random fill level and random arrival stream (robustness test)."""
    from .engine import Scenario
    rng = random.Random(77000 + seed)
    f = [to_lines(floor_map(rng.choice([24, 28, 32]), rng.choice([10, 13])))]
    near_fill, far_fill = rng.uniform(0.9, 1.0), rng.uniform(0.6, 0.85)
    pre = fill(f, lambda s, x: near_fill if x < 0.5 else far_fill, 9000 + seed, dwell=(300, 400), min_remaining=150)
    n = rng.randint(14, 20)
    spawns = sorted((int(i * rng.uniform(3, 5)), -1) for i in range(n))
    return Scenario(f, spawns=spawns, pre=pre, events=[], dwell=(300, 400), seed=seed, name=f"static{seed}")


def garage_04(path="scenarios/garage_04_prediction.txt"):
    s = random_busy(3)
    write(path, s.floors, s.spawns, s.pre, [], dwell=s.dwell, seed=s.seed)


def garage_05(path="scenarios/garage_05_ga_batches.txt"):
    """Three floors, three waves of 8 cars, each car heading to one of three destinations."""
    floors = [floor_map(20, 10, entrance=(fl == 0)) for fl in range(3)]
    floors[0][8][18] = "R"; floors[1][8][18] = "R"
    floors[1][1][18] = "R"; floors[2][1][18] = "R"
    f = [to_lines(g) for g in floors]
    rng = random.Random(21)
    spawns = [(t, rng.choice([0, 1, 2])) for t in (0, 30, 60) for _ in range(8)]
    pre = fill(f, lambda s, x: {0: 0.75, 1: 0.6, 2: 0.45}[s[0]], 31, dwell=(60, 140), min_remaining=100)
    doors = {0: (0, 5, 10), 1: (1, 8, 3), 2: (2, 1, 9)}
    events = [(12, "block", (0, 4, 6)), (40, "unblock", (0, 4, 6))]
    write(path, f, spawns, pre, events, doors=doors, dwell=(60, 140), seed=5)


if __name__ == "__main__":
    garage_02()
    garage_03()
    garage_04()
    garage_05()
