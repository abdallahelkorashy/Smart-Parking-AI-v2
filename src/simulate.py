"""Smart Parking AI simulation: animated garage, moving cars, live re-routing.

Usage:
    python -m src.simulate --scenario scenarios/garage_01.txt --algorithm astar --render
    python -m src.simulate --scenario scenarios/garage_01.txt --compare
"""

from __future__ import annotations

import argparse
import csv
import importlib
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .grid import Grid, Position
from .problem import ParkingProblem

ALGORITHMS = ("bfs", "ucs", "greedy", "astar")
CAR_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]


# ---------------------------------------------------------------- scenario
@dataclass
class Event:
    tick: int
    kind: str      # "take" (outside car grabs a space) or "block" (aisle blocked)
    pos: Position


@dataclass
class Scenario:
    grid: Grid
    spawn_ticks: List[int]
    events: List[Event]


def load_scenario(path: str) -> Scenario:
    with open(path) as f:
        raw = [l.rstrip("\n") for l in f]
    map_lines, i = [], 0
    while i < len(raw) and raw[i].strip():
        map_lines.append(raw[i])
        i += 1
    spawns, events = [], []
    for line in raw[i:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "spawn":
            spawns.append(int(parts[1]))
        elif parts[0] == "event":
            events.append(Event(int(parts[1]), parts[2], (int(parts[3]), int(parts[4]))))
    return Scenario(Grid.from_lines(map_lines), spawns, events)


# ------------------------------------------------------------------- cars
@dataclass
class Car:
    cid: int
    pos: Position
    target: Optional[Position] = None
    path: List[Position] = field(default_factory=list)  # remaining cells incl. pos
    parked: bool = False
    driven_cost: float = 0.0

    @property
    def moving(self) -> bool:
        return not self.parked and self.target is not None


@dataclass
class Metrics:
    algorithm: str
    searches: int = 0
    replans: int = 0
    cells_explored: int = 0
    plan_time_ms: float = 0.0
    replan_time_ms: float = 0.0
    total_driven_cost: float = 0.0
    cars_parked: int = 0
    ticks: int = 0
    notes: str = ""


def _search(problem: ParkingProblem, algorithm: str):
    mod = importlib.import_module(f"src.search.{algorithm}")
    start = time.perf_counter()
    result = mod.search(problem)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return result, elapsed_ms


def _route(grid: Grid, car: Car, algorithm: str, metrics: Metrics, is_replan: bool) -> bool:
    """Route a car to the nearest free space. Returns False when no space/route."""
    target = grid.nearest_free_space(car.pos)
    if target is None:
        metrics.notes = "garage full"
        return False
    problem = ParkingProblem(grid, car.pos, target)
    result, ms = _search(problem, algorithm)
    metrics.searches += 1
    metrics.cells_explored += result.cells_explored
    if is_replan:
        metrics.replans += 1
        metrics.replan_time_ms += ms
    else:
        metrics.plan_time_ms += ms
    if result.path is None:
        metrics.notes = f"no route to space at {target}"
        return False
    car.target = target
    car.path = result.path
    return True


# ------------------------------------------------------------- simulation
def run_simulation(scenario: Scenario, algorithm: str,
                   render_prefix: Optional[str] = None) -> Metrics:
    grid = scenario.grid
    metrics = Metrics(algorithm)
    cars: List[Car] = []
    pending_spawns = list(scenario.spawn_ticks)
    events = {e.tick: e for e in scenario.events}
    occupied_now: Dict[Position, Car] = {}

    tick = 0
    while True:
        metrics.ticks = tick
        # 1. scheduled events: space taken by an outside car / aisle blocked
        if tick in events:
            ev = events[tick]
            if ev.kind == "take":
                grid.occupy(ev.pos)
            elif ev.kind == "block":
                grid.block(ev.pos)
            # every car whose plan is now invalid re-routes
            for car in cars:
                if car.parked or car.target is None:
                    continue
                target_gone = grid.cell(car.target).occupied
                path_hit = any(grid.cell(p).blocked for p in car.path[1:])
                if target_gone or path_hit:
                    if not _route(grid, car, algorithm, metrics, is_replan=True):
                        car.target = None  # waits at current cell

        # 2. spawn cars at the entrance
        while pending_spawns and pending_spawns[0] <= tick:
            pending_spawns.pop(0)
            car = Car(cid=len(cars), pos=grid.entrance)
            cars.append(car)
            if not _route(grid, car, algorithm, metrics, is_replan=False):
                car.target = None  # garage full: waits

        # 3. move every active car one cell
        occupied_now = {c.pos: c for c in cars if not c.parked}
        for car in cars:
            if car.parked or car.target is None or len(car.path) < 2:
                continue
            nxt = car.path[1]
            if grid.cell(nxt).blocked or grid.cell(car.target).occupied:
                if not _route(grid, car, algorithm, metrics, is_replan=True):
                    car.target = None
                    continue
                nxt = car.path[1] if len(car.path) > 1 else None
                if nxt is None:
                    continue
            if nxt in occupied_now and occupied_now[nxt] is not car:
                continue  # another car there: wait one tick
            car.pos = nxt
            car.path = car.path[1:]
            car.driven_cost += grid.cell(nxt).step_cost
            if car.pos == car.target:
                grid.occupy(car.pos)
                car.parked = True

        if render_prefix:
            render_frame(grid, cars, metrics, tick, f"{render_prefix}_{tick:03d}.png")

        # 4. done?
        if not pending_spawns and all(c.parked or c.target is None for c in cars):
            break
        tick += 1
        if tick > 500:
            metrics.notes = "tick limit reached"
            break

    metrics.total_driven_cost = sum(c.driven_cost for c in cars)
    metrics.cars_parked = sum(1 for c in cars if c.parked)
    return metrics


# -------------------------------------------------------------- rendering
def render_frame(grid: Grid, cars: List[Car], metrics: Metrics,
                 tick: int, out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    fig, (ax, ax_side) = plt.subplots(
        1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [3, 1]})
    colors = {"#": "#264653", ".": "#e9ecef", "n": "#f4a261", "E": "#90e0a0"}
    for (r, c), cell in grid.cells.items():
        face = colors.get(cell.kind.value, "#e9ecef")
        if cell.kind.value == "P":
            face = "#d62828" if cell.occupied else "#8ecae6"
        if cell.blocked:
            face = "#6c1717"
        ax.add_patch(Rectangle((c, grid.rows - 1 - r), 1, 1,
                               facecolor=face, edgecolor="#adb5bd", lw=0.5))
    for i, car in enumerate(cars):
        color = CAR_COLORS[car.cid % len(CAR_COLORS)]
        if not car.parked and car.path:
            xs = [c + 0.5 for (r, c) in car.path]
            ys = [grid.rows - 1 - r + 0.5 for (r, c) in car.path]
            ax.plot(xs, ys, color=color, lw=2, alpha=0.7)
        r, c = car.pos
        ax.add_patch(Circle((c + 0.5, grid.rows - 1 - r + 0.5), 0.34,
                            facecolor=color, edgecolor="black", zorder=5))
        ax.text(c + 0.5, grid.rows - 1 - r + 0.5, str(car.cid), ha="center",
                va="center", color="white", fontsize=8, weight="bold", zorder=6)
    ax.set_xlim(0, grid.cols)
    ax.set_ylim(0, grid.rows)
    ax.set_aspect("equal")
    ax.set_title(f"Smart Parking AI - {metrics.algorithm} - tick {tick}")
    ax.axis("off")

    ax_side.axis("off")
    ax_side.set_title("Live metrics", loc="left")
    parked_now = sum(1 for c in cars if c.parked)
    driven_now = sum(c.driven_cost for c in cars)
    lines = [
        f"algorithm:      {metrics.algorithm}",
        f"cars parked:    {parked_now}",
        f"searches:       {metrics.searches}",
        f"re-routes:      {metrics.replans}",
        f"cells explored: {metrics.cells_explored}",
        f"driven cost:    {driven_now:.0f}",
        f"plan time:      {metrics.plan_time_ms:.1f} ms",
        f"re-plan time:   {metrics.replan_time_ms:.1f} ms",
        "",
        "legend:",
        "green  entrance   blue   free space",
        "red    occupied    orange narrow",
        "dark   wall/blocked",
    ]
    ax_side.text(0.02, 0.95, "\n".join(lines), va="top", family="monospace",
                 fontsize=9)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=90, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------- comparison
def compare(scenario_path: str, out_dir: str = "results") -> List[Metrics]:
    os.makedirs(out_dir, exist_ok=True)
    all_metrics = []
    for algo in ALGORITHMS:
        scenario = load_scenario(scenario_path)  # fresh garage each run
        m = run_simulation(scenario, algo)
        all_metrics.append(m)
        print(f"{algo:8s} explored={m.cells_explored:4d} cost={m.total_driven_cost:5.1f} "
              f"plan={m.plan_time_ms:6.2f}ms replan={m.replan_time_ms:6.2f}ms "
              f"reroutes={m.replans} parked={m.cars_parked} {m.notes}")

    csv_path = os.path.join(out_dir, "comparison.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "cells_explored", "total_driven_cost",
                    "plan_time_ms", "replan_time_ms", "replans", "cars_parked"])
        for m in all_metrics:
            w.writerow([m.algorithm, m.cells_explored, f"{m.total_driven_cost:.1f}",
                        f"{m.plan_time_ms:.2f}", f"{m.replan_time_ms:.2f}",
                        m.replans, m.cars_parked])
    _plot(all_metrics, os.path.join(out_dir, "comparison.png"))
    return all_metrics


def _plot(all_metrics: List[Metrics], out_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [m.algorithm for m in all_metrics]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [
        ("Cells explored (lower = less work)", [m.cells_explored for m in all_metrics]),
        ("Total driven cost (lower = shorter)", [m.total_driven_cost for m in all_metrics]),
        ("Re-planning time ms (lower = faster)", [m.replan_time_ms for m in all_metrics]),
    ]
    for ax, (title, values) in zip(axes, panels):
        bars = ax.bar(names, values, color=["#4361ee", "#7209b7", "#f72585", "#2a9d8f"])
        ax.set_title(title, fontsize=10)
        ax.bar_label(bars, fmt="%.1f")
    fig.suptitle("Search algorithms on the same garage scenario", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Parking AI simulation")
    parser.add_argument("--scenario", default="scenarios/garage_01.txt")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="astar")
    parser.add_argument("--render", action="store_true",
                        help="save one PNG frame per tick under results/frames/")
    parser.add_argument("--compare", action="store_true",
                        help="run all four algorithms on the scenario and plot the comparison")
    args = parser.parse_args()

    if args.compare:
        compare(args.scenario)
        return

    scenario = load_scenario(args.scenario)
    prefix = f"results/frames/{args.algorithm}" if args.render else None
    m = run_simulation(scenario, args.algorithm, render_prefix=prefix)
    print(f"algorithm={m.algorithm} parked={m.cars_parked} ticks={m.ticks} "
          f"explored={m.cells_explored} cost={m.total_driven_cost:.1f} "
          f"reroutes={m.replans} plan={m.plan_time_ms:.2f}ms "
          f"replan={m.replan_time_ms:.2f}ms {m.notes}")


if __name__ == "__main__":
    main()
