"""Genetic-algorithm allocation: assign a batch of arriving cars to free spaces.

Chromosome : list with one gene per car = index of the space that car is sent to
             (all genes distinct, so no two cars get the same space).
Fitness    : we minimise  cost = W_DRIVE * driving distance
                               + W_CONG  * congestion (pairs of cars sharing lane cells)
                               + W_WALK  * walking distance (space -> the car's destination door)
             and report fitness = -cost (higher is better), so the curve rises.
Start      : a random population (the nearest-first answer is NOT injected, so the curve shows real search).
Operators  : tournament selection, crossover that keeps genes distinct, swap / re-pick
             mutation, elitism.
"""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .garage import route_cells, space_costs

W_DRIVE, W_CONG, W_WALK = 1.0, 1.5, 1.5
STAIRS = 8.0   # walking cost of one floor change


@dataclass
class Instance:
    spots: List[tuple]
    drive: List[float]
    cells: List[frozenset]               # lane cells on the route to each spot
    doors: List[tuple]                   # destination of each car

    def walk(self, car_i: int, spot_j: int) -> float:
        s, d = self.spots[spot_j], self.doors[car_i]
        return abs(s[1] - d[1]) + abs(s[2] - d[2]) + STAIRS * abs(s[0] - d[0])


def make_instance(grid, free: Sequence[tuple], doors: Sequence[tuple], start=None) -> Instance:
    start = start or grid.entrance
    costs, access, parent = space_costs(grid, start)
    spots = [s for s in free if s in costs]
    drive = [costs[s] for s in spots]
    cells = []
    for s in spots:
        cs = route_cells(parent, start, access[s])
        cells.append(frozenset(cs[1:]))   # the gate cell itself is shared by everyone
    return Instance(spots, drive, cells, list(doors))


def components(inst: Instance, genes: Sequence[int]) -> Tuple[float, float, float]:
    drive = sum(inst.drive[g] for g in genes)
    load = Counter()
    for g in genes:
        load.update(inst.cells[g])
    cong = sum(v * (v - 1) / 2 for v in load.values())
    walk = sum(inst.walk(i, g) for i, g in enumerate(genes))
    return drive, cong, walk


def cost(inst: Instance, genes: Sequence[int]) -> float:
    d, c, w = components(inst, genes)
    return W_DRIVE * d + W_CONG * c + W_WALK * w


def greedy_nearest(inst: Instance) -> List[int]:
    """Baseline: cars in arrival order, each takes the cheapest-to-reach free space."""
    order = sorted(range(len(inst.spots)), key=lambda j: inst.drive[j])
    return order[:len(inst.doors)]


@dataclass
class GAResult:
    genes: List[int]
    best_cost: float
    history_best: List[float] = field(default_factory=list)   # fitness = -cost
    history_avg: List[float] = field(default_factory=list)


def run_ga(inst: Instance, pop_size: int = 80, generations: int = 100, seed: int = 0,
           p_cross: float = 0.9, p_mut: float = 0.25, elite: int = 2, seed_greedy: bool = False) -> GAResult:
    rng = random.Random(seed)
    n, m = len(inst.doors), len(inst.spots)
    if n > m:
        raise ValueError("more cars than free spaces")
    greedy = greedy_nearest(inst)

    def random_ind():
        return rng.sample(range(m), n)

    pop = [random_ind() for _ in range(pop_size - 1)] + [list(greedy) if seed_greedy else random_ind()]
    res = GAResult([], float("inf"))

    def tournament(costs, k=3):
        idx = min(rng.sample(range(pop_size), k), key=lambda i: costs[i])
        return pop[idx]

    def crossover(a, b):
        child, used = [-1] * n, set()
        for i in range(n):
            g = a[i] if rng.random() < 0.5 else b[i]
            if g not in used:
                child[i] = g
                used.add(g)
        free = [x for x in rng.sample(range(m), m) if x not in used]
        for i in range(n):
            if child[i] < 0:
                child[i] = free.pop()
        return child

    def mutate(ind):
        if rng.random() < 0.5 and n > 1:
            i, j = rng.sample(range(n), 2)
            ind[i], ind[j] = ind[j], ind[i]
        else:
            i = rng.randrange(n)
            used = set(ind)
            for _ in range(10):
                g = rng.randrange(m)
                if g not in used:
                    ind[i] = g
                    break
        return ind

    for gen in range(generations):
        costs = [cost(inst, ind) for ind in pop]
        order = sorted(range(pop_size), key=lambda i: costs[i])
        res.history_best.append(-costs[order[0]])
        res.history_avg.append(-sum(costs) / pop_size)
        if costs[order[0]] < res.best_cost:
            res.best_cost, res.genes = costs[order[0]], list(pop[order[0]])
        nxt = [list(pop[i]) for i in order[:elite]]
        while len(nxt) < pop_size:
            a, b = tournament(costs), tournament(costs)
            child = crossover(a, b) if rng.random() < p_cross else list(a)
            if rng.random() < p_mut:
                child = mutate(child)
            nxt.append(child)
        pop = nxt
    return res


def assign_spaces(cars: Sequence[tuple], free: Sequence[tuple], grid=None, doors=None,
                  generations: int = 100, seed: int = 0) -> Dict[int, tuple]:
    """Public entry point: map car index -> space. `cars` is only used for its length when
    `doors` (one destination per car) is not given."""
    inst = make_instance(grid, free, doors or [grid.entrance] * len(cars))
    res = run_ga(inst, generations=generations, seed=seed)
    return {i: inst.spots[g] for i, g in enumerate(res.genes)}


def ga_assign_batch(sim, policy, cars) -> None:
    """Used by the AI policy: assign every waiting car in one GA run."""
    g = sim.grid
    taken = set(sim.reserved)
    free = [s for s in g.free_spaces() if s not in taken]
    if len(free) < len(cars):
        return
    doors = [sim.scn.doors.get(c.door, g.entrance) for c in cars]
    inst = make_instance(g, free, doors)
    res = run_ga(inst, seed=sim.scn.seed + len(sim.cars))
    greedy = greedy_nearest(inst)
    sim.ga_log.append(dict(tick=sim.t, cars=len(cars), best=res.history_best, avg=res.history_avg,
                           ga_cost=res.best_cost, greedy_cost=cost(inst, greedy),
                           ga_parts=components(inst, res.genes), greedy_parts=components(inst, greedy)))
    for car, gene in zip(cars, res.genes):
        car.target, car.kind = inst.spots[gene], "free"
        sim.reserved[car.target] = car.cid
        car.pos = g.entrance
        if not policy._route(sim, car, False):
            sim.reserved.pop(car.target, None)
            car.banned.add(car.target)
            car.target, car.path = None, []
        car.pos = None
