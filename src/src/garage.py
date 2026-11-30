"""Multi-floor garage: positions are (floor, row, col). Single floor = floor 0.

Ramp cells ('R') link the same (row, col) on adjacent floors and cost 4 per step,
so search trades a longer walk on one floor against a ramp climb.
Everything the search algorithms need goes through the same Problem interface.
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

from .grid import Cell, CellType, Grid
from .problem import ParkingProblem

Pos3 = Tuple[int, int, int]
RAMP_COST = 4.0
INF = float("inf")


class MultiGrid(Grid):
    def __init__(self, floors: List[List[str]]) -> None:
        super().__init__(len(floors[0]), max(len(l) for l in floors[0]))
        self.floors = len(floors)
        for f, lines in enumerate(floors):
            for r, line in enumerate(lines):
                for c, ch in enumerate(line):
                    self.cells[(f, r, c)] = Cell((f, r, c), CellType(ch))

    def neighbors(self, pos: Pos3, goal: Optional[Pos3] = None) -> List[Pos3]:
        f, r, c = pos
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (f, r + dr, c + dc)
            cell = self.cells.get(nxt)
            if cell is None or not cell.drivable:
                continue
            if cell.kind is CellType.SPACE and nxt != goal:
                continue
            out.append(nxt)
        if self.cells[pos].kind is CellType.RAMP:
            for df in (-1, 1):
                nxt = (f + df, r, c)
                cell = self.cells.get(nxt)
                if cell is not None and cell.kind is CellType.RAMP and cell.drivable:
                    out.append(nxt)
        return out

    def adjacent_spaces(self, pos: Pos3) -> List[Pos3]:
        f, r, c = pos
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            n = (f, r + dr, c + dc)
            cell = self.cells.get(n)
            if cell is not None and cell.kind is CellType.SPACE:
                out.append(n)
        return out

    @staticmethod
    def manhattan(a: Pos3, b: Pos3) -> float:
        return abs(a[1] - b[1]) + abs(a[2] - b[2]) + RAMP_COST * abs(a[0] - b[0])

    def spaces(self) -> List[Pos3]:
        return sorted(p for p, c in self.cells.items() if c.kind is CellType.SPACE)


class MultiProblem(ParkingProblem):
    """Same interface as ParkingProblem; an action is simply the next cell."""

    def actions(self, state):
        return self.grid.neighbors(state, goal=self.goal)

    def result(self, state, action):
        return action

    def heuristic(self, state):
        # lateral steps cost >= 1, every floor change costs 4: admissible
        return self.grid.manhattan(state, self.goal)


def dijkstra(grid: MultiGrid, start: Pos3) -> Tuple[Dict[Pos3, float], Dict[Pos3, Pos3]]:
    dist = {start: 0.0}
    parent: Dict[Pos3, Pos3] = {}
    heap = [(0.0, start)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v in grid.neighbors(u):
            nd = d + grid.cell(v).step_cost
            if nd < dist.get(v, INF):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, parent


def space_costs(grid: MultiGrid, start: Pos3):
    """Cost and lane-cell route to every space (a space is entered from an adjacent lane cell)."""
    dist, parent = dijkstra(grid, start)
    best: Dict[Pos3, float] = {}
    access: Dict[Pos3, Pos3] = {}
    for t, d in dist.items():
        for s in grid.adjacent_spaces(t):
            if d + 1 < best.get(s, INF):
                best[s] = d + 1
                access[s] = t
    return best, access, parent


def route_cells(parent: Dict[Pos3, Pos3], start: Pos3, end: Pos3) -> List[Pos3]:
    path = [end]
    while path[-1] != start:
        path.append(parent[path[-1]])
    path.reverse()
    return path
