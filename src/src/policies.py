"""Driver policies: the naive human baseline and the AI guidance system."""
from __future__ import annotations

import importlib
import random
import time
from collections import deque
from typing import Dict, List, Optional

from .garage import MultiProblem, route_cells, space_costs
from .grid import CellType

PATIENCE = 8      # ticks the AI waits next to a "soon free" spot before giving up
WAIT_WINDOW = 6   # slack added to the prediction horizon


class NaivePolicy:
    """Drives like a person: no map, no global search, sees only nearby spaces.

    * drives straight along lanes, picks unvisited turns first, avoids re-visiting cells;
    * the moment a free space is visible (within VIS cells) it drives to it;
    * dead end / full aisle -> turns around (backtracks).
    """
    name = "naive"
    VIS = 2

    def attach(self, sim) -> None:
        self.rng = random.Random(sim.rng.random())

    def heat(self, sim):
        return {}

    def assign_queue(self, sim, queue) -> None:
        pass

    def _local_path(self, sim, start, goal) -> Optional[List[tuple]]:
        g = sim.grid
        prev = {start: None}
        dq = deque([start])
        while dq:
            u = dq.popleft()
            if u == goal:
                break
            if abs(u[1] - start[1]) + abs(u[2] - start[2]) > self.VIS + 2:
                continue
            for v in g.neighbors(u, goal):
                if v not in prev:
                    prev[v] = u
                    dq.append(v)
        if goal not in prev:
            return None
        path, n = [], goal
        while n is not None:
            path.append(n)
            n = prev[n]
        return path[::-1]

    def next_cell(self, sim, car):
        g = sim.grid
        if car.target is not None and g.cell(car.target).occupied:
            car.target, car.path = None, []
        if car.target is None:
            seen = [s for s in g.free_spaces() if s[0] == car.pos[0]
                    and abs(s[1] - car.pos[1]) + abs(s[2] - car.pos[2]) <= self.VIS]
            seen.sort(key=lambda s: (abs(s[1] - car.pos[1]) + abs(s[2] - car.pos[2]), s))
            for s in seen:
                p = self._local_path(sim, car.pos, s)
                if p:
                    car.target, car.path = s, p
                    break
        if car.target is not None:
            if len(car.path) < 2 or car.path[0] != car.pos:
                p = self._local_path(sim, car.pos, car.target)
                if not p:
                    car.target, car.path = None, []
                else:
                    car.path = p
            if car.target is not None and len(car.path) > 1:
                if g.cell(car.path[1]).blocked:
                    car.target, car.path = None, []
                else:
                    return car.path[1]
        # explore
        opts = g.neighbors(car.pos)
        if not opts:
            return None

        def score(n):
            d = (n[1] - car.pos[1], n[2] - car.pos[2])
            rev = car.last_dir is not None and d == (-car.last_dir[0], -car.last_dir[1])
            straight = car.last_dir is not None and d == car.last_dir
            return (car.visits.get(n, 0), 1 if rev else 0, 0 if straight else 1, self.rng.random())
        return min(opts, key=score)


class AIPolicy:
    """Search + assignment: pick the cheapest space by true route cost, route with the
    chosen search algorithm, reserve it, and re-plan live when the garage changes."""

    def __init__(self, algorithm: str = "astar", predictor=None, ga: bool = False,
                 name: str = "ai") -> None:
        self.algorithm = algorithm
        self.predictor = predictor
        self.ga = ga
        self.name = name

    def attach(self, sim) -> None:
        self.mod = importlib.import_module(f"src.search.{self.algorithm}")

    # ------------------------------------------------------------ helpers
    def _taken(self, sim, car) -> set:
        return {s for s, cid in sim.reserved.items() if cid != car.cid}

    def _route(self, sim, car, replan: bool) -> bool:
        problem = MultiProblem(sim.grid, car.pos, car.target)
        t0 = time.perf_counter()
        res = self.mod.search(problem)
        sim.stats.plan_ms += (time.perf_counter() - t0) * 1000
        sim.stats.searches += 1
        sim.stats.replans += 1 if replan else 0
        sim.stats.cells_explored += res.cells_explored
        if res.path is None:
            return False
        car.path = res.path
        return True

    def choose(self, sim, car, taken=None):
        g = sim.grid
        costs, _, _ = space_costs(g, car.pos if car.pos else g.entrance)
        taken = self._taken(sim, car) if taken is None else taken
        free = [(c, s) for s, c in costs.items()
                if not g.cell(s).occupied and s not in taken and s not in car.banned]
        best_free = min(free) if free else None
        pick = (best_free[1], "free") if best_free else (None, "free")
        if self.predictor is not None:
            dbest = best_free[0] if best_free else 45.0
            best_exp = dbest if best_free else float("inf")
            for s, c in costs.items():
                occ = sim.occupant.get(s)
                if occ is None or s in taken or s in car.banned or occ.leave is None:
                    continue
                p = self.predictor.p_free(s, sim.t - occ.parked_at, c + WAIT_WINDOW)
                exp = p * (c + WAIT_WINDOW / 2) + (1 - p) * (c + WAIT_WINDOW + dbest)
                if exp < best_exp - 1e-9:
                    best_exp, pick = exp, (s, "soon")
        return pick

    def _assign(self, sim, car, replan=False, taken=None) -> bool:
        spot, kind = self.choose(sim, car, taken)
        if spot is None:
            car.target, car.path = None, []
            return False
        old = car.target
        if old is not None and sim.reserved.get(old) == car.cid:
            del sim.reserved[old]
        car.target, car.kind = spot, kind
        sim.reserved[spot] = car.cid
        if kind == "soon":
            sim.stats.soon_picks += 1
        if not self._route(sim, car, replan):
            sim.reserved.pop(spot, None)
            car.banned.add(spot)
            car.target, car.path = None, []
            return False
        return True

    def assign_queue(self, sim, queue) -> None:
        todo = [c for c in queue if c.target is None]
        if not todo:
            return
        if self.ga and len(todo) > 1:
            from .ga import ga_assign_batch
            ga_assign_batch(sim, self, todo)
        for car in todo:
            if car.target is None:
                car.pos = sim.grid.entrance
                self._assign(sim, car)
                car.pos = None

    def heat(self, sim):
        if self.predictor is None:
            return {}
        return {s: self.predictor.p_free(s, sim.t - c.parked_at, 15)
                for s, c in sim.occupant.items() if c.leave is not None}

    def next_cell(self, sim, car):
        g = sim.grid
        if car.target is None:
            self._assign(sim, car, replan=True)
            if car.target is None:
                return None
        tgt = g.cell(car.target)
        if car.kind == "free" and tgt.occupied:           # someone took it: re-assign
            self._assign(sim, car, replan=True)
            if car.target is None:
                return None
            tgt = g.cell(car.target)
        if not car.path or car.path[0] != car.pos or any(g.cell(p).blocked for p in car.path[1:]):
            if not self._route(sim, car, True):          # no route: try another spot
                car.banned.add(car.target)
                sim.reserved.pop(car.target, None)
                car.target = None
                return None
        if len(car.path) < 2:
            return None
        nxt = car.path[1]
        if nxt == car.target and tgt.occupied:           # waiting beside a soon-free spot
            car.soon_wait += 1
            if car.soon_wait > PATIENCE:
                car.banned.add(car.target)
                sim.reserved.pop(car.target, None)
                car.target, car.soon_wait, car.kind = None, 0, "free"
            return None
        return nxt
