"""Simulation engine: one garage scenario, one driver policy, a full per-tick history.

The same Scenario (map, arrival schedule, pre-parked cars, incidents, dwell model)
is replayed with different policies, so side-by-side runs are directly comparable.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .dwell import DwellModel
from .garage import MultiGrid
from .grid import CellType

KEYWORDS = {"spawn", "event", "pre", "door", "dwell", "seed", "floor"}
DIRS = {(-1, 0): "U", (1, 0): "D", (0, -1): "L", (0, 1): "R"}


@dataclass
class Scenario:
    floors: List[List[str]]
    spawns: List[Tuple[int, int]] = field(default_factory=list)       # (tick, door id or -1)
    pre: List[Tuple[tuple, int, int]] = field(default_factory=list)   # (spot, leave_tick, parked_at)
    events: List[Tuple[int, str, tuple]] = field(default_factory=list)
    doors: Dict[int, tuple] = field(default_factory=dict)
    dwell: Optional[Tuple[float, float]] = None
    seed: int = 0
    name: str = ""

    def build(self) -> MultiGrid:
        return MultiGrid(self.floors)


def load_scenario(path: str) -> Scenario:
    raw = [l.rstrip("\n") for l in open(path)]
    floors: List[List[str]] = []
    cur: Optional[List[str]] = None
    scn = Scenario(floors)
    scn.name = path.split("/")[-1].rsplit(".", 1)[0]
    for line in raw:
        parts = line.split()
        if parts and parts[0] in KEYWORDS:
            k = parts[0]
            if k == "floor":
                cur = []
                floors.append(cur)
            elif k == "spawn":
                scn.spawns.append((int(parts[1]), int(parts[2]) if len(parts) > 2 else -1))
            elif k == "door":
                scn.doors[int(parts[1])] = tuple(map(int, parts[2:5]))
            elif k == "dwell":
                scn.dwell = (float(parts[1]), float(parts[2]))
            elif k == "seed":
                scn.seed = int(parts[1])
            elif k == "pre":
                scn.pre.append(((int(parts[1]), int(parts[2]), int(parts[3])), int(parts[4]), int(parts[5])))
            elif k == "event":
                n = list(map(int, parts[3:]))
                pos = tuple(n) if len(n) == 3 else (0, n[0], n[1])
                scn.events.append((int(parts[1]), parts[2], pos))
            continue
        if not line.strip():
            cur = None if floors else cur
            continue
        if cur is None:
            cur = []
            floors.append(cur)
        cur.append(line)
    scn.spawns.sort()
    return scn


@dataclass
class Car:
    cid: int
    arrive: int
    door: int = -1
    pos: Optional[tuple] = None
    state: str = "queued"          # queued | driving | parked | left
    target: Optional[tuple] = None
    kind: str = "free"             # free | soon (waiting for a spot that is predicted to free)
    path: List[tuple] = field(default_factory=list)
    cooldown: int = 0
    wait: int = 0
    soon_wait: int = 0
    banned: set = field(default_factory=set)
    visits: Dict[tuple, int] = field(default_factory=dict)
    last_dir: Optional[tuple] = None
    parked_at: Optional[int] = None
    leave: Optional[int] = None
    dist: float = 0.0
    turns: int = 0
    backtracks: int = 0
    spot: Optional[tuple] = None
    pre: bool = False
    walk: float = 0.0


@dataclass
class Stats:
    searches: int = 0
    replans: int = 0
    cells_explored: int = 0
    plan_ms: float = 0.0
    soon_picks: int = 0
    soon_hits: int = 0


class Sim:
    def __init__(self, scn: Scenario, policy, seed: int = 0, max_ticks: int = 700) -> None:
        self.scn = scn
        self.grid = scn.build()
        self.policy = policy
        self.rng = random.Random(seed)
        self.max_ticks = max_ticks
        self.dwell = DwellModel(self.grid, *scn.dwell) if scn.dwell else None
        self.cars: List[Car] = []        # counted cars (arrivals)
        self.pre_cars: List[Car] = []
        self.outsiders: List[Car] = []
        self.occupant: Dict[tuple, Car] = {}
        self.reserved: Dict[tuple, int] = {}
        self.queue: List[Car] = []
        self.stats = Stats()
        self.ga_log: List[dict] = []
        self.t = 0
        self.history: List[dict] = []
        self.occupancy: List[int] = []
        policy.attach(self)
        for spot, leave, parked_at in scn.pre:
            c = Car(-1 - len(self.pre_cars), parked_at, pos=spot, state="parked", pre=True)
            c.spot, c.leave, c.parked_at = spot, leave, parked_at
            self.grid.occupy(spot)
            self.occupant[spot] = c
            self.pre_cars.append(c)
        self.pending = list(scn.spawns)
        self.events = sorted(scn.events, key=lambda e: e[0])

    # ------------------------------------------------------------ helpers
    def car_at(self, pos) -> Optional[Car]:
        for c in self.cars:
            if c.state == "driving" and c.pos == pos:
                return c
        return None

    def _dwell_for(self, spot, cid: int) -> int:
        if self.dwell is None:
            return 10 ** 6
        return self.dwell.sample(spot, random.Random(self.scn.seed * 100003 + cid * 7919 + 13))

    def _park(self, car: Car, spot) -> None:
        self.grid.occupy(spot)
        car.state, car.pos, car.spot, car.parked_at = "parked", spot, spot, self.t
        car.leave = self.t + self._dwell_for(spot, car.cid)
        d = self.scn.doors.get(car.door)
        if d is not None:
            car.walk = abs(spot[1] - d[1]) + abs(spot[2] - d[2]) + 8.0 * abs(spot[0] - d[0])
        self.occupant[spot] = car
        self.reserved.pop(spot, None)
        if car.kind == "soon":
            self.stats.soon_hits += 1

    # --------------------------------------------------------------- tick
    def step(self) -> None:
        g, t = self.grid, self.t
        # 1. departures
        for spot, car in list(self.occupant.items()):
            if car.leave is not None and car.leave <= t:
                g.release(spot)
                car.state = "left"
                del self.occupant[spot]
        # 2. incidents
        for ev in [e for e in self.events if e[0] == t]:
            _, kind, pos = ev
            if kind == "take" and not g.cell(pos).occupied:
                oc = Car(-1000 - len(self.outsiders), t, pos=pos, state="parked", pre=True)
                oc.spot, oc.parked_at = pos, t
                oc.leave = t + self._dwell_for(pos, 5000 + len(self.outsiders))
                g.occupy(pos)
                self.occupant[pos] = oc
                self.outsiders.append(oc)
            elif kind == "block":
                g.block(pos)
            elif kind == "unblock":
                g.unblock(pos)
        # 3. arrivals join the gate queue
        while self.pending and self.pending[0][0] <= t:
            tick, door = self.pending.pop(0)
            car = Car(len(self.cars), tick, door)
            self.cars.append(car)
            self.queue.append(car)
        self.policy.assign_queue(self, [c for c in self.queue])
        # 4. gate: one car per tick if the entrance cell is free
        if self.queue and self.car_at(g.entrance) is None:
            car = self.queue.pop(0)
            car.state, car.pos = "driving", g.entrance
            car.visits[car.pos] = 1
        # 5. movement
        driving = [c for c in self.cars if c.state == "driving"]
        intent = {}
        for car in driving:
            if car.cooldown > 0:
                continue
            intent[car.cid] = self.policy.next_cell(self, car)
        for car in driving:
            if car.cooldown > 0:
                car.cooldown -= 1
                continue
            nxt = intent.get(car.cid)
            if nxt is None:
                car.wait += 1
                continue
            cell = g.cell(nxt)
            if cell.kind is CellType.SPACE:
                if cell.occupied:
                    car.wait += 1
                    continue
                self._move_stats(car, nxt)
                self._park(car, nxt)
                continue
            other = self.car_at(nxt)
            if other is not None and other is not car:
                swap = other.cooldown == 0 and intent.get(other.cid) == car.pos
                if not swap:
                    car.wait += 1
                    continue
                other.pos = car.pos
                other.cooldown = max(0, int(g.cell(other.pos).step_cost) - 1)
                self._move_stats(other, other.pos)
            self._move_stats(car, nxt)
            car.pos = nxt
            car.cooldown = int(cell.step_cost) - 1
            if car.path and len(car.path) > 1 and car.path[1] == nxt:
                car.path = car.path[1:]
        self.history.append(self.snapshot())
        self.occupancy.append(sum(1 for c in g.cells.values() if c.kind is CellType.SPACE and c.occupied))
        self.t += 1

    def _move_stats(self, car: Car, nxt) -> None:
        d = (nxt[1] - car.pos[1], nxt[2] - car.pos[2])
        if nxt[0] == car.pos[0] and d != (0, 0):
            if car.last_dir is not None and d != car.last_dir:
                if d == (-car.last_dir[0], -car.last_dir[1]):
                    car.backtracks += 1
                else:
                    car.turns += 1
            car.last_dir = d
        if nxt[0] != car.pos[0]:
            car.last_dir = None  # a ramp climb is not a turn or a U-turn
        car.dist += self.grid.cell(nxt).step_cost
        car.visits[nxt] = car.visits.get(nxt, 0) + 1

    def done(self) -> bool:
        return not self.pending and all(c.state in ("parked", "left") for c in self.cars)

    def run(self) -> "Sim":
        while self.t < self.max_ticks:
            self.step()
            if self.done():
                break
        return self

    # ----------------------------------------------------------- snapshot
    def snapshot(self) -> dict:
        g = self.grid
        cars = []
        for c in self.cars + self.pre_cars + self.outsiders:
            if c.state in ("driving", "parked") and c.pos is not None:
                cars.append((c.cid, c.pos, c.state, tuple(c.path) if c.state == "driving" else (), c.pre))
        rows = []
        for c in self.cars:
            ttp = (c.parked_at - c.arrive) if c.parked_at is not None else (self.t - c.arrive if c.arrive <= self.t else 0)
            rows.append((c.cid, ttp, c.parked_at is not None, c.dist, c.turns, c.backtracks, c.arrive <= self.t))
        snap = dict(t=self.t, cars=cars, rows=rows,
                    occupied=frozenset(p for p, cell in g.cells.items() if cell.occupied),
                    blocked=frozenset(p for p, cell in g.cells.items() if cell.blocked),
                    heat=self.policy.heat(self), targets={c.cid: c.target for c in self.cars if c.state == "driving"})
        return snap

    # ------------------------------------------------------------ summary
    def summary(self) -> dict:
        done = [c for c in self.cars if c.parked_at is not None]
        n = max(1, len(done))
        return dict(
            cars=len(self.cars), parked=len(done), ticks=self.t,
            avg_ttp=sum(c.parked_at - c.arrive for c in done) / n,
            total_ttp=sum(c.parked_at - c.arrive for c in done),
            total_dist=sum(c.dist for c in done), avg_dist=sum(c.dist for c in done) / n,
            avg_walk=sum(c.walk for c in done) / n,
            turns=sum(c.turns for c in done), backtracks=sum(c.backtracks for c in done),
            searches=self.stats.searches, replans=self.stats.replans,
            cells_explored=self.stats.cells_explored, plan_ms=self.stats.plan_ms)
